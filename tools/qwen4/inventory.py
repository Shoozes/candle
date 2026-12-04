#!/usr/bin/env python3
"""Map the pinned Qwen4 checkpoint and plan the first bounded CPU GDN probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from intake import (
    DTYPE_BYTES, PLE_PREFIX, load_lock, publish_bytes, require, verified_checkpoint,
)

TEXT = "model.language_model."
MIXER = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
MIX_COMBINE = (*MIXER, "block_inject_weight.weight")
INDEXED = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
    "q_norm.weight", "k_norm.weight", "indexer.index_qk_proj.weight",
    "indexer.q_layernorm.weight", "indexer.k_layernorm.weight",
)
MOE = (
    "experts.down_proj", "experts.gate_up_proj", "gate.weight",
    "shared_expert.down_proj.weight", "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight", "shared_expert_gate.weight",
)
PLE = (
    "conv1d.weight", "key_proj.weight", "value_proj.weight",
    "norm_conv.weight", "norm_key.weight", "norm_query.weight",
)
BF16_RETAINED = frozenset((
    "token_embedding", "lm_head", "final_mix", "gdn", "selected_attention", "qsa_indexer",
    "attn_residual", "mlp_residual", "routed_experts", "expert_router", "shared_expert",
    "ple_projection", "ple_table",
))
GIB = 1024**3
MIB = 1024**2


def gdn_shapes(config: dict) -> dict:
    hidden = config["hidden_size"]
    values = config["linear_num_value_heads"]
    value_width = config["linear_value_head_dim"]
    v = values * value_width
    conv = 2 * config["linear_num_key_heads"] * config["linear_key_head_dim"] + v
    return {
        "A_log": [values], "dt_bias": [values], "norm.weight": [value_width],
        "conv1d.weight": [conv, 1, config["linear_conv_kernel_dim"]],
        "in_proj_a.weight": [values, hidden], "in_proj_b.weight": [values, hidden],
        "in_proj_qkv.weight": [conv, hidden], "in_proj_z.weight": [v, hidden],
        "out_proj.weight": [hidden, v],
    }


def text_roles(config: dict, constant_names: dict) -> dict[str, str]:
    roles = {TEXT + "embed_tokens.weight": "token_embedding", "lm_head.weight": "lm_head"}
    roles.update({TEXT + "hyper_connection_mixer." + suffix: "final_mix" for suffix in MIXER})
    layers = config["layer_types"]
    require(len(layers) == config["num_hidden_layers"], "Text layer types do not cover all layers")
    for index, layer in enumerate(layers):
        prefix = f"{TEXT}layers.{index}."
        require(layer in ("linear_attention", "full_attention"), f"Unknown text layer type: {layer}")
        if layer == "linear_attention":
            roles.update({prefix + "linear_attn." + suffix: "gdn" for suffix in gdn_shapes(config)})
        else:
            roles.update({
                prefix + "self_attn." + suffix:
                ("qsa_indexer" if suffix.startswith("indexer.") else "selected_attention")
                for suffix in INDEXED
            })
        for branch in ("attn", "mlp"):
            roles.update({
                f"{prefix}{branch}_hyper_connection.{suffix}": f"{branch}_residual"
                for suffix in MIX_COMBINE
            })
        roles.update({
            prefix + "mlp." + suffix: (
                "routed_experts" if suffix.startswith("experts.") else
                "expert_router" if suffix == "gate.weight" else "shared_expert"
            )
            for suffix in MOE
        })
    # The intake has already admitted the checkpoint's one-indexed PLE placement.
    ple_prefix = f"{TEXT}layers.{config['ple_layer_ids'][0] - 1}.ple."
    roles.update({ple_prefix + suffix: "ple_projection" for suffix in PLE})
    roles.update({PLE_PREFIX + suffix: "ple_constants" for suffix in constant_names})
    roles.update({
        f"{PLE_PREFIX}ngram_embedding.shard_{shard}.weight": "ple_table"
        for shard in range(config["split_ngram_parts"])
    })
    return roles


def describe_tensors(tensors: dict, expected: dict) -> tuple[dict, dict]:
    missing = sorted(expected.keys() - tensors.keys())
    require(not missing, f"Missing required text tensors: {', '.join(missing[:5])}")
    rows, totals = {}, {}
    for name, tensor in sorted(tensors.items()):
        if name in expected:
            component, role = "text", expected[name]
        elif name.startswith("model.visual."):
            component, role = "vision", "vision_encoder"
        elif name.startswith("mtp."):
            component, role = "mtp", "multi_token_prediction"
        else:
            raise ValueError(f"Unrecognized tensor role: {name}")
        lo, hi = tensor["data_offsets"]
        absolute = tensor["file_data_offset"]
        rows[name] = {
            "component": component, "role": role, "dtype": tensor["dtype"], "shape": tensor["shape"],
            "source_file": tensor["file"], "file_start": absolute, "file_end_exclusive": absolute + hi - lo,
        }
        size = totals.setdefault(component, {"tensors": 0, "bytes": 0, "roles": {}})
        group = size["roles"].setdefault(role, {"tensors": 0, "bytes": 0})
        for bucket in (size, group):
            bucket["tensors"] += 1
            bucket["bytes"] += hi - lo
    return rows, totals


def require_tensor(row: dict, shape: list, dtype: str, name: str) -> None:
    require(row["shape"] == shape and row["dtype"] == dtype, f"{name}: unexpected shape or dtype")


def first_probe(config: dict, rows: dict, lock: dict) -> dict:
    layer = config["layer_types"].index("linear_attention")
    weights = {}
    fp32_bytes = 0
    for suffix, shape in gdn_shapes(config).items():
        name = f"{TEXT}layers.{layer}.linear_attn.{suffix}"
        row = rows[name]
        require_tensor(row, shape, "BF16", name)
        fp32_bytes += (row["file_end_exclusive"] - row["file_start"]) * 2
        weights[name] = row
    payload = fp32_bytes // 2
    source_names = sorted({row["source_file"] for row in weights.values()})
    recurrent_bytes = (
        config["linear_num_value_heads"] * config["linear_key_head_dim"]
        * config["linear_value_head_dim"] * 4
    )
    conv_bytes = (
        gdn_shapes(config)["conv1d.weight"][0] * config["linear_conv_kernel_dim"] * DTYPE_BYTES["BF16"]
    )
    workspace_cap = 128 * MIB
    process_cap = GIB
    require(payload + fp32_bytes + recurrent_bytes + conv_bytes + workspace_cap <= process_cap,
            "Proposed Candle probe exceeds its logical budgets")
    return {
        "status": "planned_unexecuted",
        "layer": layer,
        "component": "gdn",
        "dtype": "BF16",
        "reference": {
            "commit": lock["transformers_commit"],
            "model_source_sha256": lock["artifacts"]["reference/modeling_qwen4_moe.py"]["sha256"],
            "method": "Pinned Transformers GDN and cache extraction used by tools/qwen4/gdn_oracle.py",
        },
        "weights": weights,
        "files": {name: lock["safetensors_files"][name] for name in source_names},
        "input": {
            "shape": [5, config["hidden_size"]],
            "bf16_hidden_value": "(((row * hidden_size + lane) % 251) - 125) / 128",
            "full_prefill": [5], "prefill_and_cached_decode": [3, 1, 1], "reset_then_replay": [5],
        },
        "limits": {
            "tensor_payload_bytes": payload,
            "loaded_bf16_plus_all_fp32_weight_bytes_upper_bound": payload + fp32_bytes,
            "one_session_recurrent_f32_bytes": recurrent_bytes,
            "one_session_shortconv_bf16_bytes": conv_bytes,
            "proposed_candle_workspace_bytes": workspace_cap,
            "proposed_candle_job_memory_cap_bytes": process_cap,
        },
        "done_when": (
            "Verify pinned whole-file payload hashes before extracting the nine named ranges. "
            "Compare the output and named convolution/recurrent states with the same-weight reference "
            "under predeclared dtype tolerances, verify reset, and record measured resource use and cleanup."
        ),
    }


def inventory(input_dir: Path) -> dict:
    lock = load_lock()
    audit, _, config, tensors = verified_checkpoint(input_dir, lock)
    text = config["text_config"]
    expected = text_roles(text, lock["i64_constants"])
    rows, totals = describe_tensors(tensors, expected)
    shape = [text["vocab_size"], text["hidden_size"]]
    require(not text["tie_word_embeddings"], "Expected separate text input and output weights")
    for name in (TEXT + "embed_tokens.weight", "lm_head.weight"):
        require_tensor(rows[name], shape, "BF16", name)
    require(sum(group["bytes"] for group in totals.values()) == audit["tensor_payload_bytes"],
            "Role byte total disagrees with the checkpoint audit")
    require(sum(group["tensors"] for group in totals.values()) == audit["tensor_count"],
            "Role count disagrees with the checkpoint audit")
    return {
        "schema": "candle.qwen4.checkpoint_roles.v1",
        "model_repo": audit["repo"], "model_revision": audit["revision"],
        "source_lock_sha256": audit["source_lock_sha256"],
        "index_sha256": lock["artifacts"]["checkpoint/model.safetensors.index.json"]["sha256"],
        "tensor_count": audit["tensor_count"], "tensor_payload_bytes": audit["tensor_payload_bytes"],
        "text_vocabulary": {"size": text["vocab_size"], "hash_eos_id": text["eos_token_id"]},
        "components": totals,
        "tensors": rows,
        "first_cpu_probe": first_probe(text, rows, lock),
        "floating_point_payloads_verified": False,
    }


def q8_cpu_layout(role_map: dict) -> dict:
    rows, counts = {}, {}
    for name, tensor in role_map["tensors"].items():
        if tensor["component"] != "text":
            continue
        role, source, shape = (tensor[key] for key in ("role", "dtype", "shape"))
        if role == "ple_constants":
            require(source == "I64", f"{name}: PLE constants must be retained as I64")
            storage = "safetensors_i64"
        else:
            require(role in BF16_RETAINED and source == "BF16", f"{name}: unadmitted text precision or role")
            if role == "shared_expert" and name.endswith(".mlp.shared_expert.down_proj.weight"):
                require(len(shape) == 2 and all(n > 0 for n in shape) and shape[1] % 32 == 0,
                        f"{name}: Q8_0 requires positive rank-two weights with a 32-aligned input width")
                storage = "gguf_q8_0"
            else:
                storage = "safetensors_bf16_rows" if role == "ple_table" else "safetensors_bf16"
        rows[name] = {"role": role, "source_dtype": source, "shape": shape, "storage": storage}
        counts[storage] = counts.get(storage, 0) + 1
    require(len(rows) == role_map["components"]["text"]["tensors"], "Q8 policy does not cover the text inventory")
    return {
        "schema": "candle.qwen4.q8_cpu_layout.v1",
        "model_revision": role_map["model_revision"],
        "source_lock_sha256": role_map["source_lock_sha256"],
        "index_sha256": role_map["index_sha256"],
        "storage_counts": counts,
        "text_tensors": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q8-layout-output", type=Path,
                        help="Also write the bounded Q8 CPU text storage policy")
    args = parser.parse_args()
    report = inventory(args.input_dir)
    layout = q8_cpu_layout(report) if args.q8_layout_output else None
    publish_bytes(args.output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if layout is not None:
        publish_bytes(args.q8_layout_output, (json.dumps(layout, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({
        "tensor_count": report["tensor_count"], "tensor_payload_bytes": report["tensor_payload_bytes"],
        "first_cpu_probe": report["first_cpu_probe"]["status"],
        "first_cpu_probe_weight_bytes": report["first_cpu_probe"]["limits"]["tensor_payload_bytes"],
    }))


if __name__ == "__main__":
    main()
