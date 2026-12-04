"""Selected CPU attention reference using the pinned publisher projections and eager attention."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from gdn_oracle import definitions, execute
from intake import publish_bytes
from moe_oracle import SOURCE_BLOB, SOURCE_REVISION, SOURCE_SHA, flat
from ngram_oracle import read_pinned
from qsa_oracle import CACHED, RESET, TOKENS, pinned_scope

HIDDEN = 5
ATTENTION = dict(num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                 indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                 indexer_budget=8, indexer_compress_ratio=4, attention_bias=False,
                 attention_dropout=0., rms_norm_eps=1e-6, _attn_implementation="eager",
                 max_position_embeddings=TOKENS,
                 rope_parameters={"rope_type": "default", "rope_theta": 1e7,
                                  "partial_rotary_factor": .25})


def seeded(shape, seed, scale=1):
    count = 1
    for dim in shape:
        count *= dim
    indices = torch.arange(count, dtype=torch.int64) + seed
    numerators = ((indices * 1664525 + 1013904223) >> 13) % 257 - 128
    return (numerators.float() * (scale / 1024)).reshape(shape)


def samples(tensor):
    values = flat(tensor)
    return [*values[::257], values[-1]]


def eager_mask(config, topk_indices, query_states, kv_length):
    # Independent dense mask oracle. The Rust implementation gathers only the
    # selected K/V rows and never multiplies against the discarded values.
    visible = query_states.new_full((*topk_indices.shape[:2], kv_length), float("-inf"))
    for batch, sequence in enumerate(topk_indices.tolist()):
        for query, selected in enumerate(sequence):
            visible[batch, query, [i for i in selected if i >= 0]] = 0
    return visible.unsqueeze(1)


def attention_scope(source, cache_source):
    scope = pinned_scope(source, cache_source)
    nodes = definitions(read_pinned(source, SOURCE_SHA, SOURCE_BLOB),
                        {"Qwen4MoeTextAttention", "eager_attention_forward", "repeat_kv"})
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    method.decorator_list = []
    scope["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, eager: eager)
    scope["build_attention_mask_from_topk"] = eager_mask
    execute(nodes, scope)
    return scope


def new_attention_cache(scope):
    cache = scope["FixtureCache"]()
    cache.key = cache.value = None

    def update(key, value, layer_id, **kwargs):
        assert layer_id == 0
        cache.key = key if cache.key is None else torch.cat((cache.key, key), dim=2)
        cache.value = value if cache.value is None else torch.cat((cache.value, value), dim=2)
        return cache.key, cache.value

    cache.update = update
    return cache


def test_trace(scope, dtype):
    config = SimpleNamespace(hidden_size=HIDDEN, **ATTENTION)
    layer = scope["Qwen4MoeTextAttention"](config, 0).to(dtype).eval()
    for i, (name, param) in enumerate(layer.named_parameters()):
        # Keep the wide output projection in a comparable range to the small
        # hidden projections. The excluded values remain distinct.
        scale = {"v_proj.weight": 8, "o_proj.weight": 1 / 64}.get(name, 1)
        param.copy_(seeded(param.shape, 101 + i * 211, scale))
    inputs = seeded((1, TOKENS, HIDDEN), 1701, 8).to(dtype)
    rope = scope["Qwen4MoeTextRotaryEmbedding"](config)(inputs, torch.arange(TOKENS)[None, None, :])
    original_mask = scope["build_attention_mask_from_topk"]
    original_eager = scope["eager_attention_forward"]
    observed = {}

    def mask(config, topk_indices, query_states, kv_length):
        observed["selected_ids"] = topk_indices[0].tolist()
        return original_mask(config, topk_indices, query_states, kv_length)

    def eager(module, query, key, value, mask, **kwargs):
        context, scores = original_eager(module, query, key, value, mask, **kwargs)
        dense, _ = original_eager(module, query, key, value, None, **kwargs)
        observed.update(query=samples(query.transpose(1, 2)), keys=samples(key.transpose(1, 2)),
                        values=samples(value.transpose(1, 2)), context=samples(context),
                        indiscriminate_delta=float((dense[:, -1].float() - context[:, -1].float()).abs().max()))
        return context, scores

    scope.update(build_attention_mask_from_topk=mask, eager_attention_forward=eager)
    handle = layer.o_proj.register_forward_pre_hook(
        lambda module, args: observed.update(gated=samples(args[0])))
    try:
        def sequence(chunks):
            cache = new_attention_cache(scope)
            offset = 0
            steps = []
            for count in chunks:
                end = offset + count
                observed.clear()
                output, _ = layer(inputs[:, offset:end], tuple(p[:, offset:end] for p in rope),
                                  torch.arange(end + 1)[None, :], cache)
                steps.append({"output": flat(output), **observed})
                offset = end
            return steps
        full = sequence([TOKENS])
        cached = sequence(CACHED)
        reset = sequence(RESET)
        assert full[0]["indiscriminate_delta"] > 0.001, full[0]["indiscriminate_delta"]
        assert full[0]["selected_ids"] == [row for chunk in cached for row in chunk["selected_ids"]]
        return {"cos": flat(rope[0]), "sin": flat(rope[1]), "full": full, "cached": cached, "reset": reset}
    finally:
        handle.remove()
        scope.update(build_attention_mask_from_topk=original_mask, eager_attention_forward=original_eager)


@torch.no_grad()
def generate(source, cache_source):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = attention_scope(source, cache_source)
    return {"reference": {"revision": SOURCE_REVISION, "model_sha256": SOURCE_SHA,
                          "torch": str(torch.__version__)}, "cached_splits": CACHED,
            "reset_splits": RESET, "f32": test_trace(scope, torch.float32),
            "bf16": test_trace(scope, torch.bfloat16)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cache-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    fixture = generate(args.source, args.cache_source)
    publish_bytes(args.output, (json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n").encode())
