"""Replay the pinned CPU QSA indexer on synthetic FP32 and BF16 tensors."""

import argparse
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from gdn_oracle import CACHE_BLOB, CACHE_SHA, definitions, execute
from intake import ROOT, load_lock, publish_bytes
from moe_oracle import SOURCE_BLOB, SOURCE_REVISION, SOURCE_SHA, flat, values
from ngram_oracle import read_pinned

TOKENS, HIDDEN, BUDGET = 15, 5, 8
CACHED = [3, 1, 6, 4, 1]
RESET = [2, 1, 1]


def pinned_scope(source, cache_source):
    nodes = definitions(read_pinned(source, SOURCE_SHA, SOURCE_BLOB), {
        "Qwen4MoeTextQSAIndexer", "Qwen4MoeTextRMSNorm", "Qwen4MoeTextRotaryEmbedding",
        "apply_rotary_pos_emb", "rotate_half", "prepare_compression_groups",
        "select_compression_indices", "select_topk_indices",
    })
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "forward":
                    method.decorator_list = []
    scope = {"torch": torch, "nn": nn, "F": F, "math": math}
    execute(nodes, scope)

    compressed = definitions(read_pinned(cache_source, CACHE_SHA, CACHE_BLOB), {"DynamicCompressedLayer"})[0]
    methods = [node for node in compressed.body if getattr(node, "name", None) == "update_compressed_states"]
    if len(methods) != 1:
        raise ValueError("Missing pinned QSA cache update")
    cache = ast.parse(
        "class FixtureCache:\n"
        "    def __init__(self): self.reset()\n"
        "    def reset(self):\n"
        "        self.compressed_states = {}\n"
        "        self.compression_tails = {}\n"
        "        self.record_past = False\n"
        "    def get_compression_tail(self, layer_idx):\n"
        "        return self.compression_tails.get('indexer')\n"
    ).body[0]
    pinned_update = methods[0]
    # The public Cache facade consumes layer_idx, then calls this layer method.
    pinned_update.name = "_update_compressed_states"
    cache.body.extend(methods)
    cache.body.append(ast.parse(
        "def update_compressed_states(self, states, layer_idx, *args, **kwargs):\n"
        "    assert layer_idx == 0\n"
        "    return self._update_compressed_states(states, *args, **kwargs)\n"
    ).body[0])
    execute([cache], scope)
    return scope


def trace(scope, geometry, inputs, weights, config, dtype, detailed):
    rotary_config = dict(config["rope_parameters"])
    rotary_config["partial_rotary_factor"] = geometry["rotary_width"] / config["head_dim"]
    heads, width, group = (geometry[k] for k in ("query_heads", "head_width", "group_size"))
    args = SimpleNamespace(
        hidden_size=HIDDEN, indexer_n_heads=heads, indexer_kv_heads=1, indexer_head_dim=width,
        indexer_budget=BUDGET, indexer_compress_ratio=group, rms_norm_eps=config["rms_norm_eps"],
        head_dim=config["head_dim"], max_position_embeddings=config["max_position_embeddings"],
        rope_parameters=rotary_config,
    )
    indexer = scope["Qwen4MoeTextQSAIndexer"](args, 0).to(dtype)
    for name, parameter in indexer.named_parameters():
        parameter.copy_(weights[name])
    inputs = inputs.to(dtype).unsqueeze(0)
    positions = torch.arange(TOKENS).reshape(1, 1, -1)
    cos, sin = scope["Qwen4MoeTextRotaryEmbedding"](args)(inputs, positions)

    original_select = scope["select_compression_indices"]
    original_groups = scope["prepare_compression_groups"]
    original_rope = scope["apply_rotary_pos_emb"]
    observed = {}
    context = 0
    new_groups = 0
    rotary_calls = 0

    def select(scores, counts, *a, **kw):
        begin = scores.shape[-2]
        visible = (counts[0, -begin:] // group).tolist()
        observed["scores"] = [
            flat(scores[0, i, :n]) for i, n in enumerate(visible) if n
        ]
        return original_select(scores, counts, *a, **kw)

    def groups(states, counts, *a, **kw):
        pools, tail = original_groups(states, counts, *a, **kw)
        if detailed:
            observed["raw_keys"] = flat(states[..., :width])
            if new_groups:
                observed["mean_f32"] = flat(pools[:, :new_groups, :, :width].float().mean(dim=2))
        return pools, tail

    def rope(x, *a, **kw):
        nonlocal rotary_calls
        result = original_rope(x, *a, **kw)
        if detailed:
            if rotary_calls == 0:
                observed["query"] = flat(result)
            elif new_groups:
                observed["new_pooled"] = flat(result[:, :new_groups])
        rotary_calls += 1
        return result

    def norm_hook(module, args, result):
        if detailed and new_groups:
            observed["mean_cast"] = flat(args[0][:, :new_groups])
            observed["key_norm"] = flat(result[:, :new_groups])

    def chunks(splits, cache):
        nonlocal context, new_groups, rotary_calls
        context = 0
        for length in splits:
            observed.clear()
            rotary_calls = 0
            end = context + length
            new_groups = end // group - context // group
            counts = torch.arange(end + 1).unsqueeze(0)
            ids = indexer(
                inputs[:, context:end], (cos[:, context:end], sin[:, context:end]), counts, cache,
            )
            after = dict(observed, ids=ids.squeeze(0).tolist())
            if detailed:
                after["tail"] = flat(cache.get_compression_tail(0)[:, :end % group])
                after["cache"] = flat(cache.compressed_states["indexer"][:, :end // group])
            yield after
            context = end

    scope.update(select_compression_indices=select, prepare_compression_groups=groups,
                 apply_rotary_pos_emb=rope)
    hook = indexer.k_layernorm.register_forward_hook(norm_hook)
    try:
        cache = scope["FixtureCache"]()
        full = list(chunks([TOKENS], cache))
        cache.reset()
        cached = list(chunks(CACHED, cache))
        cache.reset()
        reset = list(chunks(RESET, cache))
        assert full[0]["ids"] == [row for chunk in cached for row in chunk["ids"]]
        assert full[0]["ids"][:sum(RESET)] == [row for chunk in reset for row in chunk["ids"]]
        assert full[0]["ids"][-1][-3:] == [12, 13, 14]
        assert len(set(full[0]["ids"][-1][:-3])) == BUDGET
        return {"rope": {"cos": flat(cos), "sin": flat(sin)},
                "full": full, "cached": cached, "reset": reset}
    finally:
        hook.remove()
        scope.update(select_compression_indices=original_select,
                     prepare_compression_groups=original_groups, apply_rotary_pos_emb=original_rope)


@torch.no_grad()
def generate(source, cache_source):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = pinned_scope(source, cache_source)
    lock = load_lock()
    raw = read_pinned(ROOT / "tests/fixtures/qwen4/checkpoint-config.json",
                      lock["artifacts"]["checkpoint/config.json"]["sha256"])
    config = json.loads(raw)["text_config"]
    assert config["indexer_kv_heads"] == 1
    heads, group = config["indexer_n_heads"], config["indexer_compress_ratio"]
    rotary = config["head_dim"] * config["rope_parameters"]["partial_rotary_factor"]
    assert rotary.is_integer()
    inputs = values((TOKENS, HIDDEN), 9)
    cases = {}
    for name, width, rotary_width in (
        ("diagnostic", 8, 4), ("target", config["indexer_head_dim"], int(rotary)),
    ):
        shapes = {"index_qk_proj.weight": ((heads + 1) * width, HIDDEN),
                  "q_layernorm.weight": (width,), "k_layernorm.weight": (width,)}
        weights = {key: values(shape, i + 2) / 2 for i, (key, shape) in enumerate(shapes.items())}
        geometry = {"hidden": HIDDEN, "query_heads": heads, "head_width": width,
                    "rotary_width": rotary_width, "group_size": group, "token_budget": BUDGET,
                    "max_tokens": TOKENS, "rms_epsilon": config["rms_norm_eps"]}
        cases[name] = {
            "config": geometry, "weights": {key: flat(weight) for key, weight in weights.items()},
            **{mode: trace(scope, geometry, inputs, weights, config, dtype, name == "diagnostic")
               for mode, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16))},
        }
    return {"reference": {"revision": SOURCE_REVISION, "model_blob": SOURCE_BLOB,
                          "model_sha256": SOURCE_SHA, "cache_blob": CACHE_BLOB,
                          "cache_sha256": CACHE_SHA, "pytorch": str(torch.__version__)},
            "input": flat(inputs), "cached_splits": CACHED, "reset_splits": RESET, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = generate(args.source, args.cache_source)
    publish_bytes(args.output, (json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n").encode())
