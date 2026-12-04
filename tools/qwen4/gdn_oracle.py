"""Export tiny CPU Gated DeltaNet tensors from the pinned HF implementation."""

import argparse
import ast
from abc import ABC, abstractmethod
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from intake import publish_bytes
from moe_oracle import SOURCE_BLOB, SOURCE_REVISION, SOURCE_SHA, flat, values
from ngram_oracle import read_pinned

CACHE_SHA = "ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f"
CACHE_BLOB = "cb1507ceb467f36065cd9a86c7fba11c92927a3b"
HIDDEN, KEY_HEADS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH, KERNEL = 5, 2, 4, 3, 2, 4
TOKENS = 9
SPLITS = [3, 1, 4, 1]
RESET_SPLITS = [2, 1]


def definitions(raw, names):
    nodes = [node for node in ast.parse(raw).body if getattr(node, "name", None) in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError("Missing pinned GDN or cache definition")
    return nodes


def execute(nodes, scope):
    preamble = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=preamble + nodes, type_ignores=[]), "<pinned GDN>", "exec"), scope)


def pinned_scope(source, cache_source):
    raw = read_pinned(source, SOURCE_SHA, SOURCE_BLOB)
    nodes = definitions(raw, {
        "Qwen4MoeTextGatedDeltaNet", "Qwen4MoeTextRMSNormGated",
        "apply_mask_to_padding_states", "causal_conv1d_update", "causal_conv1d_fn",
        "causal_conv1d_forward", "l2norm", "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    })
    for node in nodes:
        node.decorator_list = []
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
    scope = {
        "torch": torch, "nn": nn, "F": F, "ACT2FN": {"sigmoid": torch.sigmoid, "silu": F.silu},
        "is_torchdynamo_exporting": lambda: False,
        # Static CUDA addresses are irrelevant to CPU cache operations.
        "is_torchdynamo_compiling": lambda: True,
        "ABC": ABC, "abstractmethod": abstractmethod,
    }
    execute(nodes, scope)

    raw_cache = read_pinned(cache_source, CACHE_SHA, CACHE_BLOB)
    nodes = definitions(raw_cache, {"LinearAttentionCacheLayerMixin", "LinearAttentionLayer", "Cache"})
    original = next(node for node in nodes if node.name == "Cache")
    names = {
        "get_conv_state", "update_conv_state", "get_recurrent_state", "update_recurrent_state",
        "is_recording_past", "get_recurrent_states_to_keep", "increase_count",
    }
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise ValueError("Missing pinned cache front-end method")
    wrapper = ast.parse(
        "class FixtureCache:\n"
        "    def __init__(self): self.layers = [LinearAttentionLayer()]\n"
        "    def reset(self): self.layers[0].reset()\n"
    ).body[0]
    wrapper.body.extend(methods)
    execute([node for node in nodes if node is not original] + [wrapper], scope)
    return scope


def trace(scope, inputs, weights, dtype):
    def module(gate):
        config = SimpleNamespace(
            hidden_size=HIDDEN, linear_num_key_heads=KEY_HEADS, linear_num_value_heads=VALUE_HEADS,
            linear_key_head_dim=KEY_WIDTH, linear_value_head_dim=VALUE_WIDTH,
            linear_conv_kernel_dim=KERNEL, hidden_act="silu", rms_norm_eps=1e-6,
            output_gate_type=gate, layer_types=["linear_attention"],
        )
        target = scope["Qwen4MoeTextGatedDeltaNet"](config, 0).to(dtype)
        for name, param in target.named_parameters():
            param.copy_(weights[name])
        return target

    originals = {name: scope[name] for name in (
        "causal_conv1d_forward", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
    )}
    observed = {}

    def wrap_conv(*args, **kwargs):
        result = originals["causal_conv1d_forward"](*args, **kwargs)
        observed["shortconv"] = flat(result.transpose(1, 2))
        return result

    def wrap_scan(name):
        def wrapped(query, key, value, *, g, beta, **kwargs):
            observed["query_f32"] = flat(
                scope["l2norm"](query.float()).repeat_interleave(VALUE_HEADS // KEY_HEADS, dim=2)
                / (KEY_WIDTH ** 0.5)
            )
            observed["key_f32"] = flat(
                scope["l2norm"](key.float()).repeat_interleave(VALUE_HEADS // KEY_HEADS, dim=2)
            )
            observed["beta"] = flat(beta)
            observed["log_decay"] = flat(g)
            result = originals[name](query, key, value, g=g, beta=beta, **kwargs)
            observed["attention"] = flat(result[0])
            return result
        return wrapped

    scope["causal_conv1d_forward"] = wrap_conv
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        scope[name] = wrap_scan(name)

    def hook(name):
        def record(_, _args, output):
            observed[name] = flat(output)
        return record

    try:
        layer = module("sigmoid")
        for name, target in [
            ("qkv", layer.in_proj_qkv), ("z", layer.in_proj_z), ("gated_norm", layer.norm)
        ]:
            target.register_forward_hook(hook(name))
        inputs = inputs.to(dtype).unsqueeze(0)

        def sequence(splits, cache):
            start, steps = 0, []
            for count in splits:
                end = start + count
                output = layer(inputs[:, start:end], cache)
                current = cache.layers[0]
                steps.append({
                    **observed, "output": flat(output),
                    "conv_state": flat(current.conv_states[0].transpose(1, 2)),
                    "recurrent_state": flat(current.recurrent_states[0]),
                })
                start = end
            return steps

        full = sequence([TOKENS], scope["FixtureCache"]())
        assert flat(layer(inputs)) == full[0]["output"]
        cache = scope["FixtureCache"]()
        cached = sequence(SPLITS, cache)
        cache.reset()
        reset = sequence(RESET_SPLITS, cache)
        silu_output = flat(module("silu")(inputs[:, :3]))
        assert silu_output != cached[0]["output"]
        return {"full": full, "cached": cached, "reset": reset, "silu_output": silu_output}
    finally:
        scope.update(originals)


@torch.no_grad()
def generate(source, cache_source):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = pinned_scope(source, cache_source)
    qkv = 2 * KEY_HEADS * KEY_WIDTH + VALUE_HEADS * VALUE_WIDTH
    shapes = {
        "in_proj_qkv.weight": (qkv, HIDDEN), "in_proj_z.weight": (VALUE_HEADS * VALUE_WIDTH, HIDDEN),
        "in_proj_b.weight": (VALUE_HEADS, HIDDEN), "in_proj_a.weight": (VALUE_HEADS, HIDDEN),
        "conv1d.weight": (qkv, 1, KERNEL), "out_proj.weight": (HIDDEN, VALUE_HEADS * VALUE_WIDTH),
    }
    weights = {key: values(shape, i + 1) for i, (key, shape) in enumerate(shapes.items())}
    weights["A_log"] = torch.tensor([-.5, .25, .5625, -1.125])
    weights["dt_bias"] = torch.tensor([-1., .25, 1.5, -2.25])
    weights["norm.weight"] = torch.tensor([.875, -.4375])
    inputs = values((TOKENS, HIDDEN), 9)
    return {
        "reference": {
            "revision": SOURCE_REVISION, "model_blob": SOURCE_BLOB, "model_sha256": SOURCE_SHA,
            "cache_blob": CACHE_BLOB, "cache_sha256": CACHE_SHA, "pytorch": str(torch.__version__),
        },
        "config": {
            "tokens": TOKENS, "hidden": HIDDEN, "key_heads": KEY_HEADS, "value_heads": VALUE_HEADS,
            "key_width": KEY_WIDTH, "value_width": VALUE_WIDTH, "kernel": KERNEL,
            "cached_splits": SPLITS, "reset_splits": RESET_SPLITS,
        },
        "input": flat(inputs), "weights": {key: flat(weight) for key, weight in weights.items()},
        **{name: trace(scope, inputs, weights, dtype)
           for name, dtype in [("f32", torch.float32), ("bf16", torch.bfloat16)]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = generate(args.source, args.cache_source)
    publish_bytes(args.output, (json.dumps(fixture, indent=2) + "\n").encode())
