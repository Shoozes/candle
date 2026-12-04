#!/usr/bin/env python3
"""Preflight the pinned Qwen4 text CPU stream and authenticate its local MoE packet."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from gdn_probe import BLOCK, authenticated_ranges
from intake import (
    checked_artifact, load_lock, parse_json, publish_bytes, read_bounded, require, sha256,
)
from inventory import GIB, MIB, MOE, TEXT, gdn_shapes, inventory, q8_cpu_layout

PROFILE = {"prefill_tokens": 5, "decode_tokens": 1}
LIMITS = {
    "resident_weights": 3 * GIB,
    "workspace": 512 * MIB,
    "cache_and_transaction": 256 * MIB,
    "process_reserve": GIB,
    "job_memory": 5 * GIB,
}
LAYER = 39
LAYER39_PACKET_SHA256 = "17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e"
LAYER39_PAYLOAD_LIMIT = 300 * MIB


def byte_count(row: dict) -> int:
    return row["file_end_exclusive"] - row["file_start"]


def shard_availability(names: set[str], pins: dict, directory: Path) -> dict:
    files = {}
    for name in sorted(names):
        pin = pins[name]
        path = directory / name
        actual = path.stat().st_size if path.is_file() else None
        status = ("missing" if actual is None else "size_mismatch"
                  if actual != pin["file_bytes"] else "present_size_checked")
        files[name] = {"expected_bytes": pin["file_bytes"], "local_bytes": actual,
                       "sha256": pin["declared_lfs_sha256"], "status": status}
    return files


def memory_admission(config: dict, text: dict, limits: dict) -> dict:
    """Account for proposed serial stages. Values are reservations, not measurements."""
    prefill = PROFILE["prefill_tokens"]
    context = prefill + PROFILE["decode_tokens"]
    require(context <= config["max_position_embeddings"], "Trace exceeds the source context")
    active_experts = min(prefill * config["num_experts_per_tok"], config["num_experts"])
    hidden, intermediate = config["hidden_size"], config["moe_intermediate_size"]
    routed_shapes = {"gate_up_proj": [config["num_experts"], 2 * intermediate, hidden],
                     "down_proj": [config["num_experts"], hidden, intermediate]}
    stages = defaultdict(int)
    ple_rows = []
    i64_bytes = 0
    layer_count = len(config["layer_types"])
    for name, row in text.items():
        role = row["role"]
        size = byte_count(row)
        if role == "ple_table":
            ple_rows.append(row["shape"][1] * 2)
            continue
        if role == "ple_constants":
            i64_bytes += size
            continue
        if role == "token_embedding":
            stage = "embedding"
        elif role in ("lm_head", "final_mix"):
            stage = "output"
        else:
            index = int(name.removeprefix(TEXT + "layers.").split(".", 1)[0])
            require(0 <= index < layer_count, "Text tensor is outside the layer schedule")
            stage = f"layer_{index:02}"
            if role == "routed_experts":
                shape = routed_shapes.get(name.rsplit(".", 1)[-1])
                require(row["shape"] == shape, f"Routed expert geometry mismatch: {name}")
                size = math.prod(row["shape"][1:]) * 2 * active_experts
        # One BF16 source allocation plus one FP32 conversion of the live stage.
        # Budget zero savings from unbuilt packed packages or future kernels.
        stages[stage] += 3 * size
    require(len(stages) == layer_count + 2 and ple_rows and len(set(ple_rows)) == 1,
            "Incomplete stage inventory or inconsistent PLE row width")
    ple_batch = prefill * (config["ngram_size"] - 1) * config["heads_per_ngram"] * ple_rows[0]
    weight_peak = max(stages.values()) + i64_bytes
    gdn_layers = config["layer_types"].count("linear_attention")
    attention_layers = config["layer_types"].count("full_attention")
    gdn_recurrent = gdn_layers * config["linear_num_value_heads"] * (
        config["linear_key_head_dim"] * config["linear_value_head_dim"] * 4
    )
    gdn_conv = gdn_layers * gdn_shapes(config)["conv1d.weight"][0] * config["linear_conv_kernel_dim"] * 4
    main_kv = attention_layers * context * 2 * config["num_key_value_heads"] * config["head_dim"] * 4
    # The pooled keys and tail together have no more rows than the input history.
    index_kv = attention_layers * context * config["indexer_kv_heads"] * config["indexer_head_dim"] * 4
    ple_context = (config["ple_conv_kernel_size"] - 1) * config["ngram_size"]
    ple_state = (config["ngram_size"] - 1) * 4 + ple_context * config["hc_count"] * hidden * 4
    cache_bytes = gdn_recurrent + gdn_conv + main_kv + index_kv + ple_state
    logits_bytes = context * config["vocab_size"] * 4
    workspace_floor = logits_bytes + ple_batch + BLOCK
    total_reservation = sum(limits[key] for key in (
        "resident_weights", "workspace", "cache_and_transaction", "process_reserve",
    ))
    for value, category in (
        (weight_peak, "resident_weights"),
        (2 * cache_bytes, "cache_and_transaction"),
        (workspace_floor, "workspace"),
        (total_reservation, "job_memory"),
    ):
        require(value <= limits[category], f"CPU stream exceeds {category}: {value} > {limits[category]}")
    return {
        "profile": {**PROFILE, "context_tokens": context, "maximum_active_experts_per_layer": active_experts},
        "limits_bytes": limits, "serial_stage_weights_bytes": dict(stages),
        "peak_stage_weights_with_i64_bytes": weight_peak,
        "cache_bytes": {"gdn_recurrent": gdn_recurrent, "gdn_convolution": gdn_conv,
                        "main_kv": main_kv, "indexer_pooled_and_tail": index_kv, "ple": ple_state},
        "two_cache_generations_bytes": 2 * cache_bytes,
        "workspace_known_bytes": {"fp32_logits": logits_bytes, "ple_row_batch": ple_batch, "read_block": BLOCK},
        "process_reservation_bytes": total_reservation,
        "schedule": "One live weight stage. Gather routed expert rows by stable ID after full routing. "
                    "Retain PLE tables on disk and retain the prior caches through commit or rollback.",
        "workspace_scope": "Reservation includes further scratch beyond listed buffers. "
                           "Require measured Job and cache peaks before runtime qualification.",
    }


def selected_ranges(config: dict, text: dict, experts: list[int]) -> dict:
    """Rebuild the layer-39 packet ranges from admitted roles rather than trusting offsets."""
    require(experts and len(experts) <= 48 and experts == sorted(set(experts))
            and all(type(expert) is int and 0 <= expert < config["num_experts"] for expert in experts),
            "Invalid selected expert IDs")
    hidden, width, count = config["hidden_size"], config["moe_intermediate_size"], config["num_experts"]
    shared = config["shared_expert_intermediate_size"]
    specs = {
        "experts.gate_up_proj": ("routed_experts", [count, 2 * width, hidden]),
        "experts.down_proj": ("routed_experts", [count, hidden, width]),
        "gate.weight": ("expert_router", [count, hidden]),
        "shared_expert.down_proj.weight": ("shared_expert", [hidden, shared]),
        "shared_expert.gate_proj.weight": ("shared_expert", [shared, hidden]),
        "shared_expert.up_proj.weight": ("shared_expert", [shared, hidden]),
        "shared_expert_gate.weight": ("shared_expert", [1, hidden]),
    }
    require(set(specs) == set(MOE), "Layer MoE roles changed")
    result = {}
    for suffix, (role, shape) in specs.items():
        row = text[f"{TEXT}layers.{LAYER}.mlp.{suffix}"]
        require(row["role"] == role and row["dtype"] == "BF16" and row["shape"] == shape,
                f"Layer-39 source role or geometry mismatch: {suffix}")
        require(byte_count(row) == math.prod(shape) * 2, f"Layer-39 size mismatch: {suffix}")
        common = {"file": row["source_file"], "dtype": "BF16"}
        start, end = row["file_start"], row["file_end_exclusive"]
        if role != "routed_experts":
            result[suffix] = {**common, "shape": shape, "file_start": start, "file_end_exclusive": end}
            continue
        stride = math.prod(shape[1:]) * 2
        for expert in experts:
            offset = start + expert * stride
            result[f"{suffix}/{expert}"] = {
                **common, "shape": shape[1:], "file_start": offset, "file_end_exclusive": offset + stride,
            }
    return result


def authenticate_packet(directory: Path, pins: dict, expected: dict, provenance: dict) -> dict:
    require(expected and expected.keys() == provenance.keys(),
            "The packet ranges do not cover the selected roles")
    require(sum(map(byte_count, expected.values())) <= LAYER39_PAYLOAD_LIMIT, "Layer-39 payload exceeds cap")
    groups = defaultdict(dict)
    for name, row in expected.items():
        claim = provenance[name]
        require(all(claim.get(key) == value for key, value in row.items()), f"Pinned range differs: {name}")
        groups[row["file"]][name] = row
    verified = {}
    for filename, ranges in sorted(groups.items()):
        payloads = authenticated_ranges(directory / filename, pins[filename], ranges,
                                        payload_limit=LAYER39_PAYLOAD_LIMIT)
        for name, payload in payloads.items():
            digest = sha256(payload)
            require(digest == provenance[name]["sha256"], f"Pinned tensor digest differs: {name}")
            verified[name] = {**ranges[name], "sha256": digest}
        del payload, payloads
    return verified


def prepare(input_dir: Path, shard_dir: Path, packet: Path | None) -> dict:
    lock = load_lock()
    roles = inventory(input_dir)
    config = parse_json(checked_artifact(
        input_dir, "checkpoint/config.json", lock["artifacts"]["checkpoint/config.json"],
    ))["text_config"]
    layout = q8_cpu_layout(roles)
    text = {name: roles["tensors"][name] for name in layout["text_tensors"]}
    names = {row["source_file"] for row in text.values()}
    pins = lock["safetensors_files"]
    files = shard_availability(names, pins, shard_dir)
    report = {
        "schema": "candle.qwen4.released_cpu_admission.v1",
        "model_revision": roles["model_revision"], "source_lock_sha256": roles["source_lock_sha256"],
        "index_sha256": roles["index_sha256"], "text_roles": roles["components"]["text"],
        "proposed_q8_storage_counts": layout["storage_counts"], "required_text_shards": files,
        "missing_or_wrong_size_bytes": sum(row["expected_bytes"] for row in files.values()
                                         if row["status"] != "present_size_checked"),
        "memory_plan": memory_admission(config, text, LIMITS),
        "connected_execution_ready": False,
        "connected_requirements": [
            "Supply and authenticate the pinned text shards",
            "Implement and measure the connected released-geometry stream under the stated caps",
            "Compare named states, complete logits, reset and tokenizer IDs with the pinned reference",
        ],
    }
    if packet is not None:
        raw = read_bounded(packet, 128 * 1024)
        require(sha256(raw) == LAYER39_PACKET_SHA256, "Unexpected layer-39 packet identity")
        meta = parse_json(raw)
        require(meta["revision"] == roles["model_revision"] and meta["layer"] == LAYER
                and meta["source_lock_sha256"] == roles["source_lock_sha256"],
                "Layer-39 packet does not match the source lock")
        ranges = selected_ranges(config, text, meta["selected_experts"])
        proven = authenticate_packet(shard_dir, pins, ranges, meta["source_ranges"])
        for name in {row["file"] for row in proven.values()}:
            files[name]["status"] = "whole_shard_authenticated"
        report["layer39_source_admission"] = {
            "packet_sha256": sha256(raw), "expert_ids": meta["selected_experts"], "ranges": proven,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--layer39-packet", type=Path, help="Authenticate the retained layer-39 packet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = prepare(args.input_dir, args.shard_dir, args.layer39_packet)
        publish_bytes(args.output, (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Qwen4 CPU admission: {error}\n")
    files = report["required_text_shards"]
    layer39 = report.get("layer39_source_admission", {})
    print(json.dumps({"required_shards": len(files),
                      "missing_or_invalid_shards": sum(row["status"] in ("missing", "size_mismatch")
                                                       for row in files.values()),
                      "authenticated_ranges": len(layer39.get("ranges", {})),
                      "connected_execution_ready": report["connected_execution_ready"]}))


if __name__ == "__main__":
    main()
