#!/usr/bin/env python3
"""Fetch/audit pinned Qwen4 metadata, headers and 280 bytes of integer buffers.

Standard library only. No floating-point model payload is downloaded, no model
code is imported, and an HTTP server ignoring Range is rejected before body read.
The audit proves metadata and integer identity, not full-file payload integrity
or model inference. Full-file SHA values are recorded upstream declarations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import urllib.request
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "docs/qwen4/sources.lock.json"
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024
U64_MAX = (1 << 64) - 1
I64_MAX = (1 << 63) - 1
DTYPE_BYTES = {"BF16": 2, "I64": 8}
PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding."


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def parse_json(raw: bytes) -> dict:
    value = json.loads(raw, object_pairs_hook=unique_object,
                       parse_float=Decimal, parse_constant=reject_constant)
    require(isinstance(value, dict), "Expected a JSON object")
    return value


def read_bounded(path: Path, limit: int) -> bytes:
    require(path.is_file(), f"Missing regular input file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, f"Input exceeds byte limit: {path}")
    return raw


def read_json(path: Path, limit: int = MAX_METADATA_BYTES) -> dict:
    return parse_json(read_bounded(path, limit))


def require_matching_bytes(path: Path, raw: bytes) -> None:
    require(read_bounded(path, MAX_METADATA_BYTES) == raw,
            f"Existing output differs; select a fresh output directory: {path}")


def publish_bytes(path: Path, raw: bytes) -> None:
    """Expose complete bytes atomically, preserving a concurrent writer's output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as directory:
        pending = Path(directory) / "pending"
        with pending.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            require_matching_bytes(path, raw)


def publish_json_files(destination: Path, outputs: dict[str, dict]) -> None:
    """Preflight all results; accept identical reruns and preserve prior evidence."""
    encoded = {safe_relative(name): (json.dumps(data, indent=2) + "\n").encode("utf-8")
               for name, data in outputs.items()}
    missing = []
    for relative, raw in encoded.items():
        path = destination / relative
        if path.exists():
            require_matching_bytes(path, raw)
        else:
            missing.append((path, raw))
    for path, raw in missing:
        publish_bytes(path, raw)


def positive_int(value, name: str, maximum: int = I64_MAX) -> int:
    require(type(value) is int and 0 < value <= maximum, f"Invalid integer {name}")
    return value


def exact_total(value) -> int:
    # The publisher's index writes total_size as an integral JSON decimal.
    require(type(value) is int or isinstance(value, Decimal), "Invalid payload total type")
    require(value > 0 and value <= U64_MAX and value == int(value), "Invalid payload total")
    return int(value)


def safe_relative(value: str) -> Path:
    require(isinstance(value, str) and "\\" not in value and ":" not in value,
            "Invalid relative artifact name")
    path = Path(value)
    require(not path.is_absolute() and all(p not in {"", ".", ".."} for p in value.split("/")),
            "Artifact path escapes its input directory")
    return path


def load_lock(raw: bytes | None = None) -> dict:
    lock = parse_json(raw if raw is not None else read_bounded(LOCK_PATH, MAX_METADATA_BYTES))
    require(lock["schema_version"] == 1, "Unsupported source lock schema")
    require(re.fullmatch(r"[0-9a-f]{40}", lock["model_revision"]), "Invalid model revision")
    require(0 < len(lock["safetensors_files"]) <= 64, "Invalid checkpoint file count")
    for filename in lock["safetensors_files"]:
        require(re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", filename),
                "Unexpected checkpoint filename")
    for name in lock["artifacts"]:
        safe_relative(name)
    return lock


def checked_artifact(root: Path, name: str, expected: dict) -> bytes:
    raw = read_bounded(root / safe_relative(name), MAX_METADATA_BYTES)
    require(len(raw) == expected["bytes"] and sha256(raw) == expected["sha256"],
            f"Pinned artifact identity mismatch: {name}")
    return raw


def range_read(url: str, file_bytes: int, start: int, length: int, opener=None) -> bytes:
    require(type(start) is int and type(length) is int and start >= 0
            and 0 < length <= MAX_HEADER_BYTES and start + length <= file_bytes,
            "Invalid or unbounded byte range")
    end = start + length - 1
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
    })
    with (opener or urllib.request.urlopen)(request, timeout=30) as response:
        require(response.status == 206
                and response.headers.get("Content-Range") == f"bytes {start}-{end}/{file_bytes}",
                "Exact HTTP 206 range required; response body was not read")
        raw = response.read(length + 1)
    require(len(raw) == length, "Range response length mismatch")
    return raw


def validate_header(raw: bytes, filename: str, expected: dict, weight_map: dict) -> dict:
    require(len(raw) == expected["header_bytes"] and len(raw) <= MAX_HEADER_BYTES,
            f"Header byte count mismatch: {filename}")
    require(sha256(raw) == expected["header_sha256"], f"Pinned header digest mismatch: {filename}")
    header = parse_json(raw)
    tensors = {}
    spans = []
    for name, tensor in header.items():
        if name == "__metadata__":
            require(isinstance(tensor, dict), "Invalid Safetensors metadata")
            continue
        require(isinstance(tensor, dict) and weight_map.get(name) == filename,
                f"Tensor/index disagreement: {name}")
        shape, dtype, offsets = tensor["shape"], tensor["dtype"], tensor["data_offsets"]
        require(dtype in DTYPE_BYTES, f"Unsupported source dtype: {dtype}")
        require(isinstance(shape, list) and len(shape) <= 8
                and all(type(n) is int and 0 < n <= I64_MAX for n in shape), "Invalid tensor shape")
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(n) is int and 0 <= n <= U64_MAX for n in offsets), "Invalid tensor span")
        start, end = offsets
        elements = math.prod(shape)
        require(0 <= start < end and end - start == elements * DTYPE_BYTES[dtype],
                f"Shape/dtype byte count mismatch: {name}")
        require(8 + len(raw) + end <= expected["file_bytes"], "Tensor exceeds physical file")
        spans.append((start, end, name))
        tensors[name] = {**tensor, "file": filename, "header_bytes": len(raw),
                         "file_data_offset": 8 + len(raw) + start, "elements": elements}
    previous_end = 0
    for start, end, name in sorted(spans):
        require(start == previous_end, f"Gap or overlapping tensor span: {name}")
        previous_end = end
    require(8 + len(raw) + previous_end == expected["file_bytes"], "Physical file size mismatch")
    return tensors


def validate_constants(value: dict, lock: dict, tensors: dict) -> dict:
    require(value["repo"] == lock["model_repo"] and value["revision"] == lock["model_revision"],
            "Integer constant source identity mismatch")
    require(set(value["constants"]) == set(lock["i64_constants"]), "Incomplete integer constants")
    constants = value["constants"]
    for suffix, pinned in lock["i64_constants"].items():
        supplied = constants[suffix]
        name = PLE_PREFIX + suffix
        tensor = tensors[name]
        require(supplied["tensor_name"] == name and supplied["shape"] == pinned["shape"]
                and supplied["dtype"] == "I64" and supplied["data_offsets"] == tensor["data_offsets"]
                and tensor["dtype"] == "I64" and tensor["shape"] == pinned["shape"],
                f"Integer constant metadata mismatch: {suffix}")
        values = supplied["values"]
        require(isinstance(values, list) and len(values) == math.prod(pinned["shape"])
                and all(type(v) is int and 0 <= v <= I64_MAX for v in values),
                "Integer constants must remain exact nonnegative I64 values")
        digest = sha256(struct.pack("<" + "q" * len(values), *values))
        require(digest == supplied["payload_sha256"] == pinned["payload_sha256"],
                f"Pinned integer payload mismatch: {suffix}")
    return constants


def validate_ple(config: dict, constants: dict, tensors: dict) -> dict:
    require(config["model_type"] == "qwen4_moe"
            and config["architectures"] == ["Qwen4MoeForConditionalGeneration"],
            "This intake targets the selected Qwen4 MoE checkpoint")
    text = config["text_config"]
    require(text["ple_layer_ids"] == [2], "Expected one-indexed PLE at decoder index 1")
    order = positive_int(text["ngram_size"], "ngram_size", 64)
    heads = (order - 1) * positive_int(text["heads_per_ngram"], "heads_per_ngram", 1024)
    require(heads > 0, "N-gram order must be at least 2")
    width = positive_int(text["ple_embed_dim"], "ple_embed_dim")
    parts = positive_int(text["split_ngram_parts"], "split_ngram_parts", 4096)
    divisor = positive_int(text["make_ngram_vocab_size_divisible_by"], "padding divisor")
    require(width % heads == 0, "Embedding width must divide into complete heads")
    vocab = positive_int(text["vocab_size"], "vocab_size", (1 << 32) - 1)
    eos = text["eos_token_id"]
    require(type(eos) is int and 0 <= eos < vocab, "Invalid checkpoint hash EOS")
    multipliers = constants["layer_multipliers"]["values"]
    sizes = constants["ngram_heads_vocab_sizes"]["values"]
    offsets = constants["ngram_heads_offsets"]["values"]
    require(len(multipliers) == order and len(sizes) == len(offsets) == heads,
            "Constant count does not match checkpoint geometry")
    require(all(m > 0 and m % 2 == 1 and m * (vocab - 1) <= I64_MAX for m in multipliers),
            "N-gram multiplication would overflow signed I64")
    require(all(s > 0 for s in sizes) and offsets == [sum(sizes[:i]) for i in range(heads)],
            "Invalid head sizes or cumulative offsets")
    logical = sum(sizes)
    padded = ((logical + divisor - 1) // divisor) * divisor
    require(padded <= I64_MAX and padded % parts == 0, "Invalid padded shard geometry")
    rows, row_width = padded // parts, width // heads
    shards = []
    expected_names = {f"{PLE_PREFIX}ngram_embedding.shard_{i}.weight" for i in range(parts)}
    require({n for n in tensors if ".ngram_embedding.shard_" in n} == expected_names,
            "Incomplete or unexpected PLE shard inventory")
    for shard in range(parts):
        name = f"{PLE_PREFIX}ngram_embedding.shard_{shard}.weight"
        tensor = tensors[name]
        require(tensor["dtype"] == "BF16" and tensor["shape"] == [rows, row_width],
                f"PLE physical layout mismatch: {name}")
        shards.append({"shard_index": shard, "tensor": name, "file": tensor["file"],
                       "file_data_offset": tensor["file_data_offset"],
                       "tensor_bytes": rows * row_width * 2,
                       "global_row_start": shard * rows, "global_row_end_exclusive": (shard + 1) * rows})
    return {"dtype": "BF16", "row_width": row_width, "row_bytes": row_width * 2,
            "logical_rows": logical, "physical_rows": padded, "padding_rows": padded - logical,
            "shard_count": parts, "uniform_rows_per_shard": rows,
            "total_embedding_bytes": padded * row_width * 2, "shards": shards}


def verified_checkpoint(root: Path, lock: dict | None = None) -> tuple[dict, dict, dict, dict]:
    raw_lock = read_bounded(LOCK_PATH, MAX_METADATA_BYTES)
    pinned_lock = load_lock(raw_lock)
    require(lock is None or lock == pinned_lock, "Supplied lock differs from the verified source lock")
    lock = pinned_lock
    artifacts = {name: checked_artifact(root, name, expected)
                 for name, expected in lock["artifacts"].items()}
    index = parse_json(artifacts["checkpoint/model.safetensors.index.json"])
    config = parse_json(artifacts["checkpoint/config.json"])
    weight_map = index["weight_map"]
    require(isinstance(weight_map, dict) and len(weight_map) == lock["tensor_count"],
            "Unexpected tensor count")
    require(set(weight_map.values()) == set(lock["safetensors_files"]), "Checkpoint file set mismatch")
    tensors = {}
    for filename, expected in lock["safetensors_files"].items():
        raw = read_bounded(root / "headers" / (filename + ".header.json"), MAX_HEADER_BYTES)
        found = validate_header(raw, filename, expected, weight_map)
        require(not tensors.keys() & found.keys(), "Duplicate tensor across checkpoint files")
        tensors.update(found)
    require(set(tensors) == set(weight_map), "Index and headers contain different tensor names")
    dtype_counts, components = {}, {}
    for name, tensor in tensors.items():
        dtype = tensor["dtype"]
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + tensor["elements"]
        group = ("mtp" if name.startswith("mtp.") else "vision" if name.startswith("model.visual.")
                 else "ple_table" if ".ngram_embedding.shard_" in name else "language_except_ple_table")
        count = components.setdefault(group, {"tensors": 0, "elements": 0, "bytes": 0})
        count["tensors"] += 1
        count["elements"] += tensor["elements"]
        count["bytes"] += tensor["data_offsets"][1] - tensor["data_offsets"][0]
    payload_bytes = sum(c["bytes"] for c in components.values())
    require(payload_bytes == exact_total(index["metadata"]["total_size"])
            == lock["tensor_payload_bytes"], "Checkpoint payload total mismatch")
    require(dtype_counts == lock["dtype_element_counts"], "Checkpoint dtype totals mismatch")
    constants = validate_constants(read_json(root / "checkpoint-ple-constants.json"), lock, tensors)
    ple = validate_ple(config, constants, tensors)
    identity = {"repo": lock["model_repo"], "revision": lock["model_revision"]}
    summary = {**identity, "source_lock_sha256": sha256(raw_lock),
               "validation_scope": "Pinned metadata, all headers, and 35 I64 values; no floating-point payloads",
               "tensor_count": len(tensors), "file_count": len(lock["safetensors_files"]),
               "tensor_payload_bytes": payload_bytes,
               "physical_file_bytes": sum(f["file_bytes"] for f in lock["safetensors_files"].values()),
               "dtype_element_counts": dtype_counts, "components": components,
               "checkpoint_i64_bytes_verified": sum(len(c["values"]) * 8 for c in constants.values()),
               "all_parameter_payloads_verified": False, "model_inference_proven": False}
    return summary, {**identity, **ple}, config, tensors


def verify(root: Path, lock: dict | None = None) -> tuple[dict, dict]:
    summary, manifest, _, _ = verified_checkpoint(root, lock)
    return summary, manifest


def fetch(root: Path, lock: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in lock["artifacts"].items():
        path = root / safe_relative(name)
        if path.exists():
            checked_artifact(root, name, expected)
            continue
        require(0 < expected["bytes"] <= MAX_METADATA_BYTES, "Unbounded artifact download")
        request = urllib.request.Request(expected["url"], headers={"Accept-Encoding": "identity"})
        with urllib.request.urlopen(request, timeout=30) as response:
            require(response.status == 200, "Unexpected artifact response")
            raw = response.read(expected["bytes"] + 1)
        require(len(raw) == expected["bytes"] and sha256(raw) == expected["sha256"],
                f"Downloaded artifact identity mismatch: {name}")
        publish_bytes(path, raw)
    headers_dir = root / "headers"
    headers_dir.mkdir(exist_ok=True)
    index_name = "checkpoint/model.safetensors.index.json"
    index = parse_json(checked_artifact(root, index_name, lock["artifacts"][index_name]))
    tensors = {}
    base_url = f"https://huggingface.co/{lock['model_repo']}/resolve/{lock['model_revision']}"
    for filename, expected in lock["safetensors_files"].items():
        path = headers_dir / (filename + ".header.json")
        url = f"{base_url}/{filename}?download=true"
        cached = path.exists()
        if cached:
            raw = read_bounded(path, MAX_HEADER_BYTES)
        else:
            prefix = range_read(url, expected["file_bytes"], 0, 8)
            length = struct.unpack("<Q", prefix)[0]
            require(length == expected["header_bytes"] and length <= MAX_HEADER_BYTES,
                    "Pinned Safetensors header length mismatch")
            raw = range_read(url, expected["file_bytes"], 8, length)
        found = validate_header(raw, filename, expected, index["weight_map"])
        if not cached:
            publish_bytes(path, raw)
        tensors.update(found)
    constants_path = root / "checkpoint-ple-constants.json"
    if constants_path.exists():
        validate_constants(read_json(constants_path), lock, tensors)
        return
    constants = {}
    for suffix, pinned in lock["i64_constants"].items():
        tensor = tensors[PLE_PREFIX + suffix]
        filename = tensor["file"]
        count = math.prod(pinned["shape"])
        require(tensor["dtype"] == "I64" and tensor["shape"] == pinned["shape"]
                and count * 8 <= 280, "Unapproved integer payload read")
        raw = range_read(f"{base_url}/{filename}?download=true",
                         lock["safetensors_files"][filename]["file_bytes"],
                         tensor["file_data_offset"], count * 8)
        require(sha256(raw) == pinned["payload_sha256"], "Pinned integer payload digest mismatch")
        constants[suffix] = {**pinned, "values": list(struct.unpack("<" + "q" * count, raw))}
    value = {"repo": lock["model_repo"], "revision": lock["model_revision"], "constants": constants}
    publish_json_files(root, {"checkpoint-ple-constants.json": value})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "verify"])
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    lock = load_lock()
    if args.command == "fetch":
        fetch(args.input_dir, lock)
    summary, manifest = verify(args.input_dir, lock)
    destination = args.output_dir or args.input_dir / "audit"
    publish_json_files(destination, {"header-audit.json": summary, "ple-row-manifest.json": manifest})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
