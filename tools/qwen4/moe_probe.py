#!/usr/bin/env python3
"""Build the bounded layer-39 released BF16 MoE CPU reference packet."""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256 as hasher
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save

from gdn_probe import authenticated_ranges, publish_binary
from intake import checked_artifact, load_lock, publish_json_files, require, verified_checkpoint
from moe_oracle import SOURCE_REVISION, SOURCE_SHA, reference_block

LAYER = 39
TOKENS = 5
MAX_EXPERTS = 48
MAX_BYTES = 300 * 1024**2
TRACE_LIMIT = 8 * 1024**2
ROUTER = "gate.weight"
GATE_UP = "experts.gate_up_proj"
DOWN = "experts.down_proj"
SHARED = (
    "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight", "shared_expert_gate.weight",
)


def tensor_range(tensor: dict) -> dict:
    start = tensor["file_data_offset"]
    return {
        "file": tensor["file"], "shape": tensor["shape"], "dtype": tensor["dtype"],
        "file_start": start, "file_end_exclusive": start + tensor["elements"] * 2,
    }


def expert_range(parent: dict, expert_id: int) -> dict:
    experts, *shape = parent["shape"]
    require(0 <= expert_id < experts, "Selected expert ID exceeds checkpoint tensor")
    width = math.prod(shape) * 2
    first = parent["file_start"] + expert_id * width
    require(first + width <= parent["file_end_exclusive"], "Expert span exceeds parent tensor")
    return {**parent, "shape": shape, "file_start": first, "file_end_exclusive": first + width}


def extract(folder, pins, prov, ranges, cap):
    files = sorted({row["file"] for row in ranges.values()})
    for name in files:
        selected = {key: row for key, row in ranges.items() if row["file"] == name}
        payloads = authenticated_ranges(folder / name, pins[name], selected, payload_limit=cap)
        for key, data in payloads.items():
            spec = selected[key]
            require(spec["dtype"] == "BF16", f"Probe requires BF16 checkpoint weights: {key}")
            prov[key] = {**spec, "sha256": hasher(data).hexdigest()}
            yield key, torch.frombuffer(data, dtype=torch.bfloat16).reshape(spec["shape"])


def routing(gate, x):
    logits, scores, raw = gate(x)
    probabilities = logits.softmax(-1, dtype=torch.float32)
    ranked = probabilities.argsort(dim=-1, descending=True, stable=True)
    # Admission keeps the publisher's expert set and records its raw tie order.
    ids = ranked[:, :gate.top_k]
    require(torch.equal(ids.sort(-1).values, raw.sort(-1).values),
            "Publisher top-k cutoff selects a different set from stable expert-ID tie order")
    slots = (ids.unsqueeze(-1) == raw.unsqueeze(-2)).to(torch.int64).argmax(-1)
    return logits, probabilities, scores.gather(1, slots), ids, raw, scores


def text_config(inputs, lock, config):
    text = dict(config["text_config"])
    if "norm_topk_prob" not in text:
        name = "reference/configuration_qwen4_moe.py"
        source = ast.parse(checked_artifact(inputs, name, lock["artifacts"][name]))
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "Qwen4MoeTextConfig")
        default = next(n.value for n in cls.body if isinstance(n, ast.AnnAssign)
                       and isinstance(n.target, ast.Name) and n.target.id == "norm_topk_prob")
        text["norm_topk_prob"] = ast.literal_eval(default)
    require(type(text["norm_topk_prob"]) is bool, "Invalid checkpoint top-k renormalization")
    return text


@torch.no_grad()
def prepare(inputs: Path, shard_dir: Path, source: Path, out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    block_type = reference_block(source)
    lock = load_lock()
    audit, _, config, tensors = verified_checkpoint(inputs, lock)
    text = text_config(inputs, lock, config)
    require(LAYER < len(text["layer_types"]), "Pinned layer missing from checkpoint")
    parent = f"model.language_model.layers.{LAYER}.mlp."
    overview = {k: tensor_range(tensors[parent + k]) for k in (ROUTER, GATE_UP, DOWN, *SHARED)}
    hidden, count = text["hidden_size"], text["num_experts"]
    top_k, intermediate = text["num_experts_per_tok"], text["moe_intermediate_size"]
    require(overview[GATE_UP]["shape"] == [count, intermediate * 2, hidden]
            and overview[DOWN]["shape"] == [count, hidden, intermediate]
            and overview[ROUTER]["shape"] == [count, hidden], "Released expert geometry changed")
    provenance = {}
    pins = lock["safetensors_files"]
    common = dict(extract(shard_dir, pins, provenance, {key: overview[key] for key in (ROUTER, *SHARED)}, MAX_BYTES))
    # Instantiate the pinned types with only the active expert count. The
    # router below still uses the full released expert weight matrix.
    capacity = SimpleNamespace(**{**text, "num_experts": top_k})
    block = block_type(capacity).to(dtype=torch.bfloat16)
    gate = type(block.gate)(SimpleNamespace(**text)).to(dtype=torch.bfloat16)
    gate.weight.copy_(common[ROUTER])
    x = ((torch.arange(TOKENS * hidden).reshape(TOKENS, hidden) % 251 - 125) / 128).to(torch.bfloat16)
    cases = (("prefill", x), ("decode", x[-1:]))
    choices = {name: routing(gate, values) for name, values in cases}
    selected = sorted({candidate for row in choices.values() for candidate in row[3].flatten().tolist()})
    require(0 < len(selected) <= MAX_EXPERTS, "Selected expert union exceeds probe bound")
    ranges = {
        f"{key}/{expert}": expert_range(overview[key], expert)
        for key in (GATE_UP, DOWN) for expert in selected
    }
    parts = dict(extract(shard_dir, pins, provenance, ranges, MAX_BYTES))
    direct = {key: torch.stack([parts.pop(f"{key}/{expert}") for expert in selected]) for key in (GATE_UP, DOWN)}
    del parts
    block.experts.gate_up_proj = torch.nn.Parameter(direct[GATE_UP], requires_grad=False)
    block.experts.down_proj = torch.nn.Parameter(direct[DOWN], requires_grad=False)
    block.experts.num_experts = len(selected)
    for key in SHARED:
        block.get_parameter(key).copy_(common[key])
    mapping = torch.full((count,), -1, dtype=torch.int64)
    for compact, original in enumerate(selected):
        mapping[original] = compact

    trace = {"input": x}
    for name, values in cases:
        logits, probability, scores, ids, raw, raw_scores = choices[name]
        routed = block.experts(values, mapping[raw], raw_scores)
        shared = block.shared_expert(values)
        shared_gate = torch.sigmoid(block.shared_expert_gate(values))
        gated_shared = shared * shared_gate
        packet = {
            "logits": logits, "probabilities": probability, "scores": scores,
            "ids": ids.to(torch.uint32), "raw_ids": raw.to(torch.uint32),
            "routed": routed, "shared": shared, "shared_gate": shared_gate,
            "gated_shared": gated_shared, "merged": routed + gated_shared,
        }
        for key, value in packet.items():
            require(not value.is_floating_point() or torch.isfinite(value).all().item(),
                    f"Non-finite reference tensor: {name}.{key}")
            trace[f"{name}.{key}"] = value.contiguous()

    weight_hash = publish_binary(out / "weights.safetensors", save({**common, **direct}), MAX_BYTES)
    trace_hash = publish_binary(out / "trace.safetensors", save(trace), TRACE_LIMIT)
    publish_json_files(out, {"probe.json": {
        "schema": "candle.qwen4.released_moe_cpu.v1",
        "revision": audit["revision"], "source_lock_sha256": audit["source_lock_sha256"],
        "transformers_commit": SOURCE_REVISION, "model_source_sha256": SOURCE_SHA,
        "torch": str(torch.__version__), "layer": LAYER, "original_experts": count, "top_k": top_k,
        "renormalize": text["norm_topk_prob"], "selected_experts": selected,
        "source_ranges": provenance, "source_shards": {name: pins[name] for name in sorted({
            row["file"] for row in provenance.values()
        })},
        "weight_sha256": weight_hash, "trace_sha256": trace_hash,
    }})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input-dir", "shard-dir", "source", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input_dir, args.shard_dir, args.source, args.output_dir)
