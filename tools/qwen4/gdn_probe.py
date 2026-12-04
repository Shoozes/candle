#!/usr/bin/env python3
"""Prepare the nine Qwen4 layer-0 tensors and trace the pinned CPU reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace

from intake import publish_json_files, read_json, require, sha256, verified_checkpoint, load_lock
from inventory import TEXT, describe_tensors, first_probe, text_roles

LAYER = TEXT + "layers.0.linear_attn."
BLOCK = 1024 * 1024
WEIGHT_LIMIT = 65 * BLOCK
TRACE_LIMIT = 32 * BLOCK


def file_hash(path: Path, limit: int) -> str:
    with path.open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size <= limit, f"Probe input exceeds byte limit: {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authenticated_ranges(path: Path, pin: dict, rows: dict, *, payload_limit: int = WEIGHT_LIMIT) -> dict:
    """Keep selected bytes private until the entire shard digest is verified."""
    spans = sorted((row["file_start"], row["file_end_exclusive"], name) for name, row in rows.items())
    end = 0
    for start, stop, _ in spans:
        require(end <= start < stop <= pin["file_bytes"], f"Invalid selected span: {path.name}")
        end = stop
    require(sum(stop - start for start, stop, _ in spans) <= payload_limit, "Selected ranges too large")
    parts = {name: bytearray() for _, _, name in spans}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        require(os.fstat(stream.fileno()).st_size == pin["file_bytes"], f"Shard size mismatch: {path.name}")
        offset = 0
        for block in iter(lambda: stream.read(BLOCK), b""):
            limit = offset + len(block)
            require(limit <= pin["file_bytes"], f"Shard grew during read: {path.name}")
            digest.update(block)
            for start, stop, name in spans:
                if start < limit and offset < stop:
                    parts[name].extend(block[max(start - offset, 0):stop - offset])
            offset = limit
    require(offset == pin["file_bytes"] and digest.hexdigest() == pin["declared_lfs_sha256"],
            f"Whole-shard SHA-256 mismatch: {path.name}")
    for start, stop, name in spans:
        require(len(parts[name]) == stop - start, f"Incomplete tensor extraction: {name}")
    return parts


def planned_probe(inputs: Path) -> tuple[dict, dict, dict]:
    lock = load_lock()
    audit, _, config, tensors = verified_checkpoint(inputs, lock)
    text = config["text_config"]
    rows, _ = describe_tensors(tensors, text_roles(text, lock["i64_constants"]))
    probe = first_probe(text, rows, lock)
    require(probe["layer"] == 0 and len(probe["weights"]) == 9, "Unexpected GDN probe scope")
    return audit, text, probe


def prepare(inputs: Path, shard_dir: Path, out: Path, control: bool) -> None:
    audit, _, probe = planned_probe(inputs)
    rows = probe["weights"]
    require(probe["limits"]["tensor_payload_bytes"] <= WEIGHT_LIMIT, "Excessive layer-0 payload")
    filename = "layer0.safetensors"
    if control:
        # Deterministic sparse projections with repeatable, nonzero cache and gate outputs.
        import torch
        from safetensors.torch import save

        torch.set_num_threads(1)
        weights = {}
        for name, row in rows.items():
            shape = row["shape"]
            short = name.removeprefix(LAYER)
            if short == "conv1d.weight":
                tensor = torch.zeros(shape, dtype=torch.bfloat16)
                tensor[:, 0, -2:] = torch.tensor([0.25, 1.0], dtype=torch.bfloat16)
            elif len(shape) == 2:
                tensor = torch.zeros(shape, dtype=torch.bfloat16)
                i = torch.arange(shape[0])
                tensor[i, (i * 17) % shape[1]] = 0.125
                tensor[i, (i * 17 + 1) % shape[1]] = -0.0625
            else:
                tensor = torch.full(shape, 1.0 if short == "norm.weight" else 0.125, dtype=torch.bfloat16)
            weights[short] = tensor
        raw = save(weights)
        per_tensor = {
            name: sha256(value.view(torch.uint16).numpy().tobytes()) for name, value in weights.items()
        }
    else:
        missing = [name for name in probe["files"] if not (shard_dir / name).is_file()]
        require(not missing, f"Pinned Qwen4 shard files absent from {shard_dir}: {', '.join(missing)}")
        payloads = {}
        for name, pin in probe["files"].items():
            selected = {key: row for key, row in rows.items() if row["source_file"] == name}
            payloads.update(authenticated_ranges(shard_dir / name, pin, selected))
        header, bodies, per_tensor = {}, [], {}
        offset = 0
        for name, payload in sorted(payloads.items()):
            short = name.removeprefix(LAYER)
            header[short] = {
                "dtype": "BF16", "shape": rows[name]["shape"], "data_offsets": [offset, offset + len(payload)],
            }
            per_tensor[short] = sha256(payload)
            bodies.append(payload)
            offset += len(payload)
        require(offset == probe["limits"]["tensor_payload_bytes"], "Wrong extracted payload size")
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        raw = b"".join((struct.pack("<Q", len(encoded)), encoded, *bodies))
    digest = publish_binary(out / filename, raw, WEIGHT_LIMIT + BLOCK)
    publish_json_files(out, {"prepared.json": {
        "profile": "synthetic-control" if control else "released-layer0",
        "revision": audit["revision"], "source_lock_sha256": audit["source_lock_sha256"],
        "weight_sha256": digest, "tensor_sha256": per_tensor,
        "validated_shards": {} if control else probe["files"],
    }})


def publish_binary(path: Path, data: bytes, limit: int) -> str:
    require(len(data) <= limit, f"Probe output exceeds byte limit: {path}")
    digest = sha256(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen4-probe-", dir=path.parent) as scratch:
        pending = Path(scratch) / "pending"
        pending.write_bytes(data)
        try:
            os.link(pending, path)
        except FileExistsError:
            pass
        require(file_hash(path, limit) == digest, f"Output collision or readback mismatch: {path}")
    return digest


def reference(args) -> None:
    import torch
    from safetensors.torch import load, save
    from gdn_oracle import CACHE_SHA, SOURCE_SHA, pinned_scope

    audit, text, probe = planned_probe(args.input_dir)
    text = {**text, "rms_norm_eps": float(text["rms_norm_eps"])}
    prepared = read_json(args.output_dir / "prepared.json")
    require(prepared["revision"] == audit["revision"] and prepared["source_lock_sha256"] == audit["source_lock_sha256"],
            "Prepared checkpoint identity differs from the pinned input")
    require((prepared["profile"], prepared["validated_shards"]) in (
        ("synthetic-control", {}), ("released-layer0", probe["files"]),
    ), "Prepared source scope mismatch")
    path = args.output_dir / "layer0.safetensors"
    with path.open("rb") as stream:
        raw = stream.read(WEIGHT_LIMIT + BLOCK + 1)
    require(len(raw) <= WEIGHT_LIMIT + BLOCK and sha256(raw) == prepared["weight_sha256"],
            "Prepared weight bytes differ")
    weights = load(raw)
    del raw
    expected_shapes = {key.removeprefix(LAYER): row["shape"] for key, row in probe["weights"].items()}
    require(weights.keys() == expected_shapes.keys() == prepared["tensor_sha256"].keys(),
            "Prepared weight inventory mismatch")
    for key, tensor in weights.items():
        require(list(tensor.shape) == expected_shapes[key] and tensor.dtype == torch.bfloat16,
                f"Prepared weight shape or dtype differs: {key}")
        require(sha256(tensor.view(torch.uint16).numpy().tobytes()) == prepared["tensor_sha256"][key],
                f"Prepared tensor digest differs: {key}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = pinned_scope(args.source, args.cache_source)
    layer = scope["Qwen4MoeTextGatedDeltaNet"](SimpleNamespace(**text), 0).to(torch.bfloat16)
    require(set(dict(layer.named_parameters())) == weights.keys(), "Reference parameter inventory mismatch")
    with torch.no_grad():
        for name, value in layer.named_parameters():
            value.copy_(weights[name])
    del weights

    stages = {}

    def scan_observer(original):
        def scan(query, key, value, *, g, beta, **kwargs):
            group = text["linear_num_value_heads"] // text["linear_num_key_heads"]
            stages["query_f32"] = (scope["l2norm"](query.float()).repeat_interleave(group, dim=2)
                                   / text["linear_key_head_dim"] ** 0.5)
            stages["key_f32"] = scope["l2norm"](key.float()).repeat_interleave(group, dim=2)
            stages["log_decay"] = g
            return original(query, key, value, g=g, beta=beta, **kwargs)
        return scan

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        scope[name] = scan_observer(scope[name])
    count, hidden = probe["input"]["shape"]
    x = ((torch.arange(count * hidden).reshape(count, hidden) % 251 - 125) / 128).to(torch.bfloat16)
    tensors = {"input": x}
    cache = scope["FixtureCache"]()
    with torch.inference_mode():
        for mode, splits in (("full", [5]), ("cached", [3, 1, 1]), ("reset", [5])):
            cache.reset()
            start = 0
            for step, size in enumerate(splits):
                stages.clear()
                result = layer(x[None, start:start + size], cache)
                state = cache.layers[0]
                for name, tensor in {
                    **stages, "output": result,
                    "conv_state": state.conv_states[0].transpose(1, 2),
                    "recurrent_state": state.recurrent_states[0],
                }.items():
                    require(torch.isfinite(tensor).all().item(), f"Non-finite pinned reference: {mode}.{step}.{name}")
                    tensors[f"{mode}.{step}.{name}"] = tensor.squeeze(0).contiguous().clone()
                start += size
    require(torch.equal(tensors["full.0.output"], tensors["reset.0.output"]), "Reference reset changed full output")
    trace = publish_binary(args.output_dir / "trace.safetensors", save(tensors), TRACE_LIMIT)
    publish_json_files(args.output_dir, {"reference.json": {
        **prepared, "trace_sha256": trace, "model_source_sha256": SOURCE_SHA, "cache_source_sha256": CACHE_SHA,
        "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
        "probe_config": {name: text[name] for name in (
            "hidden_size", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim", "rms_norm_eps", "output_gate_type",
        )},
    }})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "control", "reference"):
        command = commands.add_parser(name)
        command.add_argument("--input-dir", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        if name == "prepare":
            command.add_argument("--shard-dir", type=Path, required=True)
        if name == "reference":
            command.add_argument("--source", type=Path, required=True)
            command.add_argument("--cache-source", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "reference":
        reference(args)
    else:
        prepare(args.input_dir, getattr(args, "shard_dir", None), args.output_dir, args.command == "control")


if __name__ == "__main__":
    main()
