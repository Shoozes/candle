"""Export tiny CPU tensors using the exact pinned HF and vLLM implementations."""

import argparse
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from intake import publish_bytes
from ngram_oracle import hash_windows, read_pinned, windows_by_segments


HF_SHA = "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
VLLM_SHA = "61e3f8f6e2449f0cf7e25f2ae706350862378c91416e118e56fb10dd6eab69cb"
VLLM_BLOB = "a6a5bb3be46b12dba95270a4f6c07e9119a72fca"
TOKENS = [6, 4, 1, 7, 3, 5, 2]
SPLITS = [3, 1, 3]
HASH = {
    "ngram_size": 2,
    "heads_per_ngram": 2,
    "layer_multipliers": [3, 5],
    "head_vocab_sizes": [5, 5],
    "head_offsets": [0, 5],
}
EOS = 1
CONFIG = SimpleNamespace(
    hidden_size=3, hc_count=2, hc_lowrank=2, rms_norm_eps=1e-6,
    ple_embed_dim=4, ngram_size=2, ple_conv_kernel_size=3,
)


def pinned_objects(raw, names, scope):
    tree = ast.parse(raw)
    selected = [node for node in tree.body if getattr(node, "name", None) in names]
    if {node.name for node in selected} != set(names):
        raise ValueError("Missing pinned reference definition")
    for node in selected:
        if node.name != "HyperConnectionConfig":
            node.decorator_list = []
        if isinstance(node, ast.ClassDef) and node.name.startswith("Qwen4"):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
    preamble = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=preamble + selected, type_ignores=[]), "<pinned>", "exec"), scope)


def values(shape, seed):
    count = math.prod(shape)
    return (torch.tensor([((i * 11 + seed * 7) % 37) - 18 for i in range(count)],
                         device="cpu", dtype=torch.float32) / 32).reshape(shape)


TABLE = values((12, 2), 13).to(torch.bfloat16)


class TinyEmbedding(nn.Module):
    def __init__(self, config, width, layer, ordinal):
        super().__init__()
        self.table = TABLE

    def forward(self, input_ids, cache, **kwargs):
        history = cache.tokens if cache is not None else []
        tokens = input_ids[0].tolist()
        windows = windows_by_segments(history + tokens, HASH["ngram_size"], EOS)
        ids = hash_windows(windows[-len(tokens):], HASH)
        if cache is not None:
            cache.tokens.extend(tokens)
        return self.table[torch.tensor([ids], device="cpu")].flatten(-2)


class TinyCache:
    def __init__(self):
        self.tokens = []
        self.history = None

    def update_conv_state(self, hidden, layer, *, state_idx, conv_kernel_size):
        assert layer == 1 and state_idx == 1 and conv_kernel_size == 4
        if self.history is None:
            self.history = hidden.new_zeros((*hidden.shape[:-1], conv_kernel_size))
        combined = torch.cat((self.history, hidden), dim=-1)
        self.history = combined[:, :, -conv_kernel_size:].clone()
        return combined


def flat(tensor):
    return tensor.detach().float().flatten().tolist()


def load_parameters(module, tensors):
    for name, tensor in module.named_parameters():
        tensor.copy_(tensors[name])


def evaluate(hf, vllm, dtype, hidden, block, source_weights, mix_weights, reset_splits):
    channels = CONFIG.hc_count * CONFIG.hidden_size
    ple = hf["Qwen4MoeTextPLELayer"](CONFIG, 1, 0).to(dtype=dtype)
    ple.ple_embedding.table = TABLE.to(dtype=dtype)
    load_parameters(ple, source_weights)
    mix = hf["Qwen4MoeTextGatedResidual"](CONFIG).to(dtype=dtype)
    load_parameters(mix, mix_weights)
    config = vllm["HyperConnectionConfig"](
        hc_count=CONFIG.hc_count, hidden_size=CONFIG.hidden_size,
        params_dtype=dtype, hc_lowrank=CONFIG.hc_lowrank,
        rms_norm_eps=CONFIG.rms_norm_eps, hc_per_branch_norm=True,
    )
    cross = vllm["GatedResidual"](config)
    load_parameters(cross, mix_weights)
    block, hidden = block.to(dtype), hidden.to(dtype)
    mixed, residual, weights = mix(hidden)
    result = residual + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    cross_mixed, cross_residual = cross.mix(hidden)
    torch.testing.assert_close(cross_mixed, mixed, rtol=0, atol=0)
    torch.testing.assert_close(cross.combine(block, cross_residual), result, rtol=0, atol=0)
    direct = hf["Qwen4MoeTextRMSNormGated"](channels, CONFIG.rms_norm_eps).to(dtype=dtype)
    direct.weight.copy_(mix.hc_norm.weight)
    direct_gate = values((len(TOKENS), channels), 8).to(dtype)

    observed = {}
    def capture(name):
        def hook(module, args, out):
            if name == "conv_norm":
                observed["gated"] = flat(args[0])
            observed[name] = flat(out)
        return hook

    for name, module in {
        "embeddings": ple.ple_embedding, "key": ple.key_proj, "key_norm": ple.norm_key,
        "query_norm": ple.norm_query, "value": ple.value_proj, "conv_norm": ple.norm_conv,
    }.items():
        module.register_forward_hook(capture(name))
    short_conv = ple._short_conv

    def traced_conv(*args, **kwargs):
        result = short_conv(*args, **kwargs)
        observed["conv"] = flat(result)
        return result

    ple._short_conv = traced_conv
    ids = torch.tensor([TOKENS], device="cpu")

    def sequence(splits, cache):
        results = []
        start = 0
        for count in splits:
            end = start + count
            out = ple(hidden[None, start:end], ids[:, start:end], cache)
            results.append({**observed, "output": flat(out)})
            start = end
        return results

    full = sequence([len(TOKENS)], None)
    cached = sequence(SPLITS, TinyCache())
    reset = sequence(reset_splits, TinyCache())
    return {
        "norm": flat(mix.hc_norm(hidden)), "direct_gate": flat(direct_gate),
        "direct_norm": flat(direct(hidden, direct_gate)),
        "mixed": flat(mixed), "injection": flat(weights), "combined": flat(result),
        "full": full, "cached": cached, "reset": reset,
    }


@torch.no_grad()
def generate(hf_path, vllm_path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = {
        "torch": torch, "nn": nn, "F": F, "math": math, "ACT2FN": {"silu": F.silu},
        "Qwen4MoeTextNGramEmbedding": TinyEmbedding,
    }
    hf_names = {
        "Qwen4MoeTextRMSNorm", "Qwen4MoeTextRMSNormGated", "Qwen4MoeTextGatedResidual",
        "Qwen4MoeTextPLELayer", "causal_conv1d_fn", "apply_mask_to_padding_states",
    }
    pinned_objects(read_pinned(hf_path, HF_SHA), hf_names, scope)
    from dataclasses import dataclass
    cross = {**scope, "__name__": __name__, "dataclass": dataclass}
    cross_names = {
        "HyperConnectionConfig", "GroupedGemmaRMSNorm", "HyperConnectionBase", "GatedResidual",
    }
    raw = read_pinned(vllm_path, VLLM_SHA, VLLM_BLOB)
    pinned_objects(raw, cross_names, cross)
    channels = CONFIG.hidden_size * CONFIG.hc_count
    tensor_shapes = {
        "key_proj.weight": (channels, CONFIG.ple_embed_dim),
        "value_proj.weight": (CONFIG.hidden_size, CONFIG.ple_embed_dim),
        "norm_key.weight": (channels,), "norm_query.weight": (channels,),
        "norm_conv.weight": (channels,), "conv1d.weight": (channels, 1, 3),
    }
    mix_shapes = {
        "hc_norm.weight": (channels,), "input_mix_weight_down.weight": (CONFIG.hc_lowrank, channels),
        "input_mix_weight_up.weight": (channels, CONFIG.hc_lowrank),
        "block_inject_weight.weight": (CONFIG.hc_count, channels),
    }
    weights = {name: values(shape, i + 1) for i, (name, shape) in enumerate(tensor_shapes.items())}
    mix = {name: values(shape, i + 9) for i, (name, shape) in enumerate(mix_shapes.items())}
    hidden = values((len(TOKENS), channels), 15)
    block = values((len(TOKENS), CONFIG.hidden_size), 16)
    reset_splits = [2, 1]
    return {
        "reference": {"hf_sha256": HF_SHA, "vllm_git_blob": VLLM_BLOB, "torch": str(torch.__version__)},
        "tokens": TOKENS, "cached_splits": SPLITS, "reset_splits": reset_splits,
        "table": flat(TABLE), "hidden": flat(hidden), "block": flat(block),
        "weights": {name: flat(tensor) for name, tensor in weights.items()},
        "mix_weights": {name: flat(tensor) for name, tensor in mix.items()},
        **{name: evaluate(scope, cross, dtype, hidden, block, weights, mix, reset_splits)
           for name, dtype in [("f32", torch.float32), ("bf16", torch.bfloat16)]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-source", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = generate(args.hf_source, args.vllm_source)
    publish_bytes(args.output, (json.dumps(fixture, indent=2) + "\n").encode())
