#!/usr/bin/env python3
"""Prepare a bounded released-weight CPU attention trace from pinned Transformers."""

import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save

from attention_oracle import attention_scope, new_attention_cache
from gdn_probe import authenticated_ranges, publish_binary
from intake import load_lock, publish_json_files, require, verified_checkpoint
from moe_oracle import SOURCE_REVISION, SOURCE_SHA
from qsa_oracle import CACHE_SHA, CACHED, TOKENS

LAYER = 39
SELECTING_BUDGET = 8
MAX_WEIGHT_BYTES = 65 * 1024**2
MAX_TRACE_BYTES = 12 * 1024**2
NAMES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight",
    "indexer.index_qk_proj.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight",
)


def reference_trace(scope, text, weights, hidden):
    result = {"input": hidden.squeeze(0)}
    witness = {}
    original_mask = scope["build_attention_mask_from_topk"]
    original_eager = scope["eager_attention_forward"]

    for profile, budget in (("released", text["indexer_budget"]), ("selecting", SELECTING_BUDGET)):
        cfg = SimpleNamespace(**{**text, "indexer_budget": budget, "_attn_implementation": "eager"})
        layer = scope["Qwen4MoeTextAttention"](cfg, 0).to(torch.bfloat16).eval()
        require(dict(layer.named_parameters()).keys() == weights.keys(), "Pinned attention parameter set changed")
        for name, parameter in layer.named_parameters():
            parameter.copy_(weights[name])
        positions = torch.arange(TOKENS)[None, None, :]
        rope = scope["Qwen4MoeTextRotaryEmbedding"](cfg)(hidden, positions)
        if profile == "released":
            result["cos"], result["sin"] = (value.squeeze(0).contiguous() for value in rope)
        observed = {}
        delta = 0.0

        def mask(config, topk_indices, query_states, kv_length):
            observed["ids"] = topk_indices[0].to(torch.int32)
            return original_mask(config, topk_indices, query_states, kv_length)

        def eager(module, query, key, value, mask, **kwargs):
            nonlocal delta
            context, scores = original_eager(module, query, key, value, mask, **kwargs)
            observed["query"] = query.transpose(1, 2).squeeze(0)
            observed["keys"] = key.transpose(1, 2).squeeze(0)
            observed["values"] = value.transpose(1, 2).squeeze(0)
            observed["context"] = context.reshape(context.shape[1], -1)
            if profile == "selecting" and key.shape[-2] == TOKENS and query.shape[-2] == TOKENS:
                dense, _ = original_eager(module, query, key, value, None, **kwargs)
                delta = float((context[:, -1].float() - dense[:, -1].float()).abs().max())
            return context, scores

        def norm_hook(name):
            def record(_, _args, output):
                observed[name] = output.squeeze(0)
            return record

        handles = [layer.q_norm.register_forward_hook(norm_hook("query_norm")),
                   layer.k_norm.register_forward_hook(norm_hook("key_norm"))]
        handles.append(layer.o_proj.register_forward_pre_hook(
            lambda _, args: observed.update(gated=args[0].squeeze(0))))
        scope.update(build_attention_mask_from_topk=mask, eager_attention_forward=eager)
        try:
            for mode, chunks in (("full", [TOKENS]), ("cached", CACHED), ("reset", [TOKENS])):
                cache = new_attention_cache(scope)
                start = 0
                for index, count in enumerate(chunks):
                    observed.clear()
                    end = start + count
                    logits, _ = layer(hidden[:, start:end], tuple(item[:, start:end] for item in rope),
                                      torch.arange(end + 1)[None, :], cache)
                    if end // cfg.indexer_compress_ratio:
                        observed["pooled"] = cache.compressed_states["indexer"][0, :end // cfg.indexer_compress_ratio]
                    if end % cfg.indexer_compress_ratio:
                        observed["tail"] = cache.get_compression_tail(0)[0, :end % cfg.indexer_compress_ratio]
                    observed["output"] = logits.squeeze(0)
                    for name, value in observed.items():
                        require(not value.is_floating_point() or torch.isfinite(value).all().item(),
                                f"Non-finite attention reference: {profile}.{mode}.{index}.{name}")
                        result[f"{profile}.{mode}.{index}.{name}"] = value.contiguous().clone()
                    start = end
            full_ids = result[f"{profile}.full.0.ids"][-1]
            visible = int((full_ids >= 0).sum())
            require(visible == (11 if profile == "selecting" else TOKENS),
                    f"Unexpected last-row visible selection for {profile}: {visible}")
            witness[profile] = {"budget": budget, "visible_last": visible}
            if profile == "selecting":
                require(delta > 0.001, "Selected attention lacks a distinct unmasked control")
                witness[profile]["unmasked_context_max_abs"] = delta
        finally:
            scope.update(build_attention_mask_from_topk=original_mask, eager_attention_forward=original_eager)
            for handle in handles:
                handle.remove()
    return result, witness


@torch.no_grad()
def prepare(input_dir, shard_dir, source, cache_source, output_dir):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = attention_scope(source, cache_source)
    lock = load_lock()
    audit, _, config, tensors = verified_checkpoint(input_dir, lock)
    text = dict(config["text_config"])
    text["rms_norm_eps"] = float(text["rms_norm_eps"])
    text["attention_dropout"] = float(text.get("attention_dropout", 0))
    text["rope_parameters"]["partial_rotary_factor"] = float(text["rope_parameters"]["partial_rotary_factor"])
    require(text["layer_types"][LAYER] == "full_attention", "Pinned layer type is not indexed attention")
    names = {name: tensors[f"model.language_model.layers.{LAYER}.self_attn.{name}"] for name in NAMES}
    ranges = {
        name: {
            "file": row["file"], "shape": row["shape"], "file_start": row["file_data_offset"],
            "file_end_exclusive": row["file_data_offset"] + row["elements"] * 2,
        }
        for name, row in names.items()
    }
    require(all(row["dtype"] == "BF16" for row in names.values()), "Pinned weights must be BF16")
    pins = {name: lock["safetensors_files"][name] for name in sorted({row["file"] for row in ranges.values()})}
    weights = {}
    for file, pin in pins.items():
        selected = {name: row for name, row in ranges.items() if row["file"] == file}
        for name, data in authenticated_ranges(shard_dir / file, pin, selected).items():
            ranges[name]["sha256"] = sha256(data).hexdigest()
            weights[name] = torch.frombuffer(data, dtype=torch.bfloat16).reshape(selected[name]["shape"])
    width = text["hidden_size"]
    x = ((torch.arange(TOKENS * width).reshape(1, TOKENS, width) % 251 - 125) / 128).to(torch.bfloat16)
    traces, witness = reference_trace(scope, text, weights, x)
    weight_hash = publish_binary(output_dir / "weights.safetensors", save(weights), MAX_WEIGHT_BYTES)
    trace_hash = publish_binary(output_dir / "trace.safetensors", save(traces), MAX_TRACE_BYTES)
    fields = ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
              "indexer_n_heads", "indexer_head_dim", "indexer_compress_ratio", "rms_norm_eps")
    publish_json_files(output_dir, {"probe.json": {
        "schema": "candle.qwen4.released_attention_cpu.v1", "layer": LAYER, "tokens": TOKENS,
        "revision": audit["revision"], "source_lock_sha256": audit["source_lock_sha256"],
        "transformers_commit": SOURCE_REVISION, "model_source_sha256": SOURCE_SHA,
        "cache_source_sha256": CACHE_SHA, "torch": str(torch.__version__),
        "geometry": {key: text[key] for key in fields}, "profiles": witness, "cached_splits": CACHED,
        "source_shards": pins, "source_ranges": ranges,
        "weight_sha256": weight_hash, "trace_sha256": trace_hash,
    }})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("input-dir", "shard-dir", "source", "cache-source", "output-dir"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input_dir, args.shard_dir, args.source, args.cache_source, args.output_dir)
