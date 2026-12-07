#!/usr/bin/env python3
"""Capture and replay the pinned Qwen4 GSQ-RCO GGUF storage inventory."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import urllib.request

from intake import parse_json, publish_bytes, range_read, read_bounded, require, sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.lfm2_vl.reference.inspect_gguf_header import (
    IncompleteGgufHeader, MAX_HEADER_BYTES, MAX_METADATA_ARRAY_ELEMENTS, inspect_gguf_data,
)

REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REVISION = "0742705378427bf2655f4cfbbfa4cc1a03d37a97"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
BUILD = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
SHARDS = (
    ("main.header", f"{BUILD}-00001-of-00002.gguf", 15_537_914_144,
     "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"),
    ("ple.header", "ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40_960_917_696,
     "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"),
)
ALLOCATION = f"tensor-allocation/{BUILD}.rco-allocation.txt"
ALLOCATION_BYTES = 30_231
ALLOCATION_SHA = "2aa6449494848b7ed101e593c808d0b67f7c213b243a5b0253d4cc16ef4b4dc8"
RANGE_BYTES = 1024 * 1024
MTP_LAYER = 40
PLE_TABLE = "per_layer_token_embd.weight"
CANDLE_DTYPES = frozenset((0, 1, 2, 3, *range(6, 16), 16, 17, 18, 21, 22, 23, 29, 30, 41, 42, 142, 143))

# Storage requirements in gguf_{gdn,qsa,moe,ple_weights,split,text}.
GLOBAL_SLOTS = {
    "token_embd.weight": ("token_embedding", "Q8_0"),
    "output.weight": ("output_head", "Q8_0"),
    "output_hc_down.weight": ("output_hyper_connection", "BF16"),
    "output_hc_up.weight": ("output_hyper_connection", "BF16"),
    "output_hc_norm.weight": ("output_hyper_connection", "F32"),
    PLE_TABLE: ("ple_table", "IQ4_NL"),
}
BLOCK_SLOTS = {
    name: (role, dtype)
    for role, dtype, names in (
        ("attention_hyper_connection", "F32", "hc_attn_norm.weight"),
        ("attention_hyper_connection", "Q8_0", "hc_attn_down_inject.weight hc_attn_up.weight"),
        ("moe_hyper_connection", "F32", "hc_ffn_norm.weight"),
        ("moe_hyper_connection", "BF16", "hc_ffn_down_inject.weight hc_ffn_up.weight"),
        ("attention", "F32", "attn_k_norm.weight attn_q_norm.weight"),
        ("attention", "Q8_0", "attn_k.weight attn_q.weight attn_v.weight attn_output.weight"),
        ("qsa_indexer", "BF16", "indexer.k_proj.weight indexer.q_proj.weight"),
        ("qsa_indexer", "F32", "indexer.k_norm.weight indexer.q_norm.weight"),
        ("gdn", "Q8_0", "attn_qkv_gate.weight ssm_out.weight"),
        ("gdn", "BF16", "ssm_beta_alpha.weight"),
        ("gdn", "F32", "ssm_a ssm_conv1d.weight ssm_dt.bias ssm_norm.weight"),
        ("routed_expert", "Q4_K", "ffn_down_exps.weight ffn_gate_exps.weight ffn_up_exps.weight"),
        ("expert_router", "F32", "ffn_gate_inp.weight ffn_gate_inp_shexp.weight"),
        ("shared_expert", "Q8_0", "ffn_down_shexp.weight ffn_gate_shexp.weight ffn_up_shexp.weight"),
        ("ple_projection", "Q8_0", "ple_key.weight ple_value.weight"),
        ("ple_projection", "BF16", "ple_conv1d.weight"),
        ("ple_projection", "F32", "ple_norm_conv.weight ple_norm_key.weight ple_norm_query.weight"),
    )
    for name in names.split()
}


def parse_header(raw: bytes, file_bytes: int) -> dict:
    return inspect_gguf_data(
        raw, full_file_bytes=file_bytes, max_header_bytes=MAX_HEADER_BYTES,
        max_array_elements=MAX_METADATA_ARRAY_ELEMENTS,
    )


def fetch_header(url: str, file_bytes: int, opener=None) -> bytes:
    prefix = b""
    limit = min(file_bytes, MAX_HEADER_BYTES)
    while len(prefix) < limit:
        start = len(prefix)
        prefix += range_read(url, file_bytes, start, min(RANGE_BYTES, limit - start), opener)
        try:
            header = parse_header(prefix, file_bytes)
        except IncompleteGgufHeader as error:
            if len(prefix) == limit:
                raise ValueError(f"{url}: incomplete header at the {limit}-byte ceiling") from error
        else:
            return prefix[:header["gguf"]["tensor_data_offset"]]
    raise ValueError(f"{url}: missing GGUF header")


def parse_allocation(raw: bytes) -> dict[str, str]:
    rows = {}
    for line in raw.decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, sep, dtype = line.partition(": ")
        require(sep and name and dtype and name not in rows,
                f"Malformed or duplicate allocation row: {line}")
        rows[name] = dtype
    require(rows, "The allocation map has no tensor rows")
    return rows


def slot_storage(name: str, dtype: str, code: int) -> dict:
    block = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    generic = code in CANDLE_DTYPES
    if block and int(block[1]) == MTP_LAYER:
        return {"role": "optional_mtp", "required": False, "candle_generic_dtype": generic,
                "qwen4_expected_dtype": None, "slot_storage": "outside_text_profile"}
    if block and int(block[1]) < MTP_LAYER:
        slot = BLOCK_SLOTS.get(block[2])
    else:
        slot = GLOBAL_SLOTS.get(name)
    require(slot is not None, f"Unclassified required Qwen4 tensor: {name}")
    role, expected = slot
    if dtype == expected:
        status = "matches_storage"
    elif not generic:
        status = "missing_candle_codec"
    else:
        status = "qwen4_slot_type_mismatch"
    return {"role": role, "required": True, "candle_generic_dtype": generic,
            "qwen4_expected_dtype": expected, "slot_storage": status}


def align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def inventory_shard(raw: bytes, file_bytes: int) -> tuple[dict, dict, dict]:
    result = parse_header(raw, file_bytes)
    gguf = result["gguf"]
    start, align = gguf["tensor_data_offset"], gguf["alignment"]
    require(gguf["version"] == 3 and len(raw) == start <= file_bytes,
            "Replay requires the exact GGUF v3 header and header padding only")
    require(not align & (align - 1), "GGUF alignment must be a power of two")
    payload = 0
    end = start
    rows = {}
    for name, tensor in sorted(gguf["tensors"].items(), key=lambda pair: pair[1]["relative_offset"]):
        dtype, code = tensor["dtype"], tensor["dtype_code"]
        size = tensor["nbytes"]
        offset = start + tensor["relative_offset"]
        require(size is not None, f"{name}: unknown storage geometry for GGML type {code}")
        require(offset == align_up(end, align) and offset + size <= file_bytes,
                f"{name}: overlapping, misaligned or unexplained tensor span at byte {offset}")
        rows[name] = {"dtype": dtype, "dtype_code": code, "shape": tensor["shape"],
                      "offset": offset, "bytes": size, **slot_storage(name, dtype, code)}
        end = offset + size
        payload += size
    require(file_bytes in (end, align_up(end, align)), "Unexplained GGUF trailing bytes")
    stats = {"header_bytes": gguf["header_end"], "header_padding_bytes": start - gguf["header_end"],
             "header_sha256": result["prefix"]["sha256"], "tensor_bytes": payload,
             "tensor_padding_bytes": end - start - payload, "trailing_padding_bytes": file_bytes - end}
    return stats, rows, gguf["metadata"]


def inventory(headers: dict[str, bytes], allocation: bytes) -> dict:
    require(len(allocation) == ALLOCATION_BYTES and sha256(allocation) == ALLOCATION_SHA,
            "Pinned publisher allocation map identity mismatch")
    assigned = parse_allocation(allocation)
    sources = {}
    tensors = {}
    split = []
    for index, (local, name, file_bytes, lfs_sha) in enumerate(SHARDS):
        stats, rows, metadata = inventory_shard(headers[local], file_bytes)
        require(metadata.get("split.no") == index and metadata.get("split.count") == len(SHARDS),
                f"{name}: unexpected split ordinal or count")
        split.append(metadata.get("split.tensors.count"))
        require(not tensors.keys() & rows.keys(), f"{name}: duplicate tensor across split parts")
        if index == 0:
            require(metadata.get("general.architecture") == "qwen4exp", "Unexpected model architecture")
            actual = {key: row["dtype"] for key, row in rows.items()}
            mismatches = sorted(key for key in actual.keys() | assigned.keys()
                                if actual.get(key) != assigned.get(key))
            require(not mismatches, f"Publisher allocation differs at {', '.join(mismatches[:5])}")
        else:
            require(set(rows) == {PLE_TABLE} and rows[PLE_TABLE]["dtype"] == "BF16",
                    "Expected one BF16 PLE tensor in the second shard")
        tensors.update((key, {"shard": index, **row}) for key, row in rows.items())
        sources[local] = {"filename": name, "file_bytes": file_bytes,
                          "publisher_lfs_sha256": lfs_sha, **stats}
    require(split == [len(tensors)] * len(SHARDS), f"Split tensor totals disagree: {split}")
    required = [row for row in tensors.values() if row["required"]]
    return {
        "schema": "qwen4-gsq-rco-inventory.v1", "repository": REPO, "revision": REVISION,
        "sources": sources, "allocation": {"filename": ALLOCATION, "bytes": len(allocation),
                                            "sha256": sha256(allocation), "matched_rows": len(assigned)},
        "profile": {
            "required_tensors": len(required), "required_tensor_bytes": sum(r["bytes"] for r in required),
            "optional_mtp_tensors": len(tensors) - len(required),
            "optional_mtp_bytes": sum(row["bytes"] for row in tensors.values() if not row["required"]),
            "required_slot_statuses": dict(Counter(row["slot_storage"] for row in required)),
            "missing_required_codecs": sorted({r["dtype"] for r in required
                                               if r["slot_storage"] == "missing_candle_codec"}),
            "released_loader": "different pinned three-part Q4_K_M package",
            "resident_bytes_measured": False,
        },
        "tensors": tensors,
    }


def encode(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def encode_slots(result: dict) -> bytes:
    """Serialize the exact slot contract consumed by Candle's pinned CPU profile."""
    lines = []
    for name, row in sorted(result["tensors"].items()):
        shape = ",".join(map(str, row["shape"]))
        lines.append(f"{name}\t{row['role']}\t{row['shard']}\t{row['dtype_code']}\t"
                     f"{shape}\t{row['offset']}\t{row['bytes']}\n")
    return "".join(lines).encode("utf-8")


def capture(directory: Path) -> dict:
    require(not directory.exists(), f"Select a fresh capture directory: {directory}")
    with urllib.request.urlopen(BASE_URL + ALLOCATION, timeout=30) as response:
        allocation = response.read(ALLOCATION_BYTES + 1)
    require(len(allocation) == ALLOCATION_BYTES and sha256(allocation) == ALLOCATION_SHA,
            "Pinned publisher allocation map identity mismatch")
    headers = {local: fetch_header(BASE_URL + name, file_bytes)
               for local, name, file_bytes, _ in SHARDS}
    result = inventory(headers, allocation)
    inputs = {**headers, "allocation.txt": allocation}
    directory.mkdir(parents=True, exist_ok=False)
    for name, raw in inputs.items():
        publish_bytes(directory / name, raw)
    publish_bytes(directory / "capture.json", encode({
        "revision": REVISION, "sha256": {name: sha256(raw) for name, raw in inputs.items()},
    }))
    return result


def replay(directory: Path) -> dict:
    manifest = parse_json(read_bounded(directory / "capture.json", RANGE_BYTES))
    headers = {local: read_bounded(directory / local, MAX_HEADER_BYTES) for local, *_ in SHARDS}
    allocation = read_bounded(directory / "allocation.txt", ALLOCATION_BYTES)
    digests = {name: sha256(raw) for name, raw in {**headers, "allocation.txt": allocation}.items()}
    require(manifest == {"revision": REVISION, "sha256": digests}, "Capture file digests disagree")
    return inventory(headers, allocation)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "replay"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slots-output", type=Path, help="write the pinned CPU slot TSV")
    args = parser.parse_args()
    try:
        require(not args.output.exists(), f"Select a fresh inventory output: {args.output}")
        if args.slots_output:
            require(args.slots_output.resolve() != args.output.resolve() and not args.slots_output.exists(),
                    f"Select a separate fresh slot output: {args.slots_output}")
        result = capture(args.inputs) if args.mode == "capture" else replay(args.inputs)
        publish_bytes(args.output, encode(result))
        if args.slots_output:
            publish_bytes(args.slots_output, encode_slots(result))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result["profile"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
