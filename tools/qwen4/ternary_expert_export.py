"""Export a pinned Qwen4 layer-39 routed-down matrix as raw PTQ1_0."""

import argparse
import hashlib
import json
from pathlib import Path
import os

from ternary_row_oracle import EXPERT, REVISION, SOURCE, TENSOR, WIDTH, encode_ptq1, expand_bf16, require, tensor_slice

ROWS = 2048
PARENT_REVISION = "0742705378427bf2655f4cfbbfa4cc1a03d37a97"
PARENT_MAIN_SHA = "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"
PARENT_PLE_SHA = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"
PARENT_SLICE_SHA = "f454538defb5dc705f1d6d822b570a9f0bfea4476de1eaef20f5a3938a979cf7"
SLOT_MAP = Path(__file__).resolve().parents[2] / "candle-transformers/src/models/qwen4/gsq_rco_slots.tsv"
EXPERT_103_AUTH_SHA = "1f8f426031b27d6b8a2f70a2c990eff80611bda3cfc0b8b1e88fe6c4168e4a05"


def authenticated_slice(path, identity, region):
    def matches(stat):
        return (stat.st_size, stat.st_mtime_ns, stat.st_ino) == (
            identity["size"], identity["mtime_ns"], identity["file_id"]
        )

    start, size = region["start"], region["bytes"]
    require(0 <= start < start + size == region["end_exclusive"] <= identity["size"],
            "Invalid authenticated expert range")
    with path.open("rb") as stream:
        require(matches(os.fstat(stream.fileno())), f"{path.name}: file identity changed")
        stream.seek(start)
        raw = stream.read(size)
        require(matches(os.fstat(stream.fileno())) and matches(path.stat()),
                f"{path.name}: file identity changed while reading")
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == region["sha256"],
            f"{path.name}: expert slice SHA-256 mismatch")
    return raw


def export_103(source_auth, shard, parent_main, output):
    auth_bytes = source_auth.read_bytes()
    require(hashlib.sha256(auth_bytes).hexdigest() == EXPERT_103_AUTH_SHA,
            "Expert 103 source authentication receipt differs")
    auth = json.loads(auth_bytes)
    source, parent = auth["bf16"], auth["gsq_rco_parent"]
    require((auth["layer"], auth["expert"], auth["matrix_shape"]) == (39, 103, [ROWS, WIDTH])
            and source["revision"] == REVISION and parent["revision"] == PARENT_REVISION
            and parent["tensor"] == TENSOR and parent["dtype"] == "IQ3_S"
            and parent["main_gguf"]["sha256"] == PARENT_MAIN_SHA
            and parent["ple_companion"]["sha256"] == PARENT_PLE_SHA,
            "Expert 103 source or parent identity differs")
    raw = authenticated_slice(shard, source["shard"]["identity"], source["matrix"])
    authenticated_slice(parent_main, parent["main_gguf"]["identity"], parent["matrix"])
    require(len(raw) == ROWS * WIDTH * 2 and parent["matrix"]["bytes"] == 450_560,
            "Expert 103 matrix extent differs")
    packed = encode_ptq1(expand_bf16(raw), (ROWS, WIDTH))
    require(len(packed) == ROWS * (WIDTH // 128) * 28, "Incomplete PTQ1 blocks")
    packet = {
        "schema": "candle.qwen4.ternary-expert.v1",
        "source_auth_sha256": EXPERT_103_AUTH_SHA,
        "source_revision": REVISION, "source_bf16_sha256": source["matrix"]["sha256"],
        "parent_revision": PARENT_REVISION, "parent_main_sha256": PARENT_MAIN_SHA,
        "parent_ple_sha256": PARENT_PLE_SHA, "parent_slice_sha256": parent["matrix"]["sha256"],
        "parent_slice_absolute_offset": parent["matrix"]["start"],
        "tensor": TENSOR, "layer": 39, "expert": 103, "shape": [ROWS, WIDTH],
        "source_bf16_bytes": len(raw), "parent_iq3_s_payload_bytes": parent["matrix"]["bytes"],
        "ptq1_payload_bytes": len(packed), "ptq1_sha256": hashlib.sha256(packed).hexdigest(),
        "conversion": "per-128 BF16 max-abs scale, hard trits, serialized directly as Prism PTQ1_0",
        "transform": "identity", "activation": "packed Q8_0, ties away from zero",
    }
    output.mkdir(parents=True)
    (output / "expert.ptq1").write_bytes(packed)
    (output / "manifest.json").write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
    return packet


def export(source, parent_main, output):
    for name in ("packet/probe.json", "packet/weights.safetensors"):
        with (source / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == SOURCE[name], f"{name}: hash mismatch")
    probe = json.loads((source / "packet/probe.json").read_bytes())
    require(probe["revision"] == REVISION and probe["layer"] == 39, "unexpected publisher probe")
    ids = probe["selected_experts"]
    bf16_bytes = ROWS * WIDTH * 2
    raw = tensor_slice(source / "packet/weights.safetensors", "experts.down_proj", "BF16",
                       [len(ids), ROWS, WIDTH], ids.index(EXPERT) * bf16_bytes, bf16_bytes)

    # The slot map records absolute file offsets, including the directory header.
    slots = [line.split("\t") for line in SLOT_MAP.read_text(encoding="utf-8").splitlines()
             if line.startswith(TENSOR + "\t")]
    require(len(slots) == 1, "expected exactly one parent slot")
    _, role, part, dtype, shape, offset, extent = slots[0]
    require((role, part, dtype, shape) == ("routed_expert", "0", "21", f"256,{ROWS},{WIDTH}"),
            "unexpected parent slot geometry or dtype")
    parent_bytes = ROWS * (WIDTH // 256) * 110
    require(int(extent) == 256 * parent_bytes, "unexpected parent bank extent")
    parent_offset = int(offset) + EXPERT * parent_bytes
    with parent_main.open("rb") as stream:
        require(parent_main.stat().st_size == 15_537_914_144, "unexpected GSQ-RCO main file size")
        stream.seek(parent_offset)
        parent_slice = stream.read(parent_bytes)
    require(hashlib.sha256(parent_slice).hexdigest() == PARENT_SLICE_SHA, "GSQ-RCO parent slice changed")

    weights = expand_bf16(raw)
    packed = encode_ptq1(weights, (ROWS, WIDTH))
    require(len(packed) == ROWS * (WIDTH // 128) * 28, "incomplete PTQ1 blocks")
    packet = {
        "schema": "candle.qwen4.ternary-expert.v1",
        "source_revision": REVISION, "source_bf16_sha256": hashlib.sha256(raw).hexdigest(),
        "parent_revision": PARENT_REVISION, "parent_main_sha256": PARENT_MAIN_SHA,
        "parent_ple_sha256": PARENT_PLE_SHA, "parent_slice_sha256": PARENT_SLICE_SHA,
        "parent_slice_absolute_offset": parent_offset,
        "tensor": TENSOR, "layer": 39, "expert": EXPERT, "shape": [ROWS, WIDTH],
        "source_bf16_bytes": len(raw), "parent_iq3_s_payload_bytes": parent_bytes,
        "ptq1_payload_bytes": len(packed), "ptq1_sha256": hashlib.sha256(packed).hexdigest(),
        "conversion": "per-128 BF16 max-abs scale, hard trits, serialized directly as Prism PTQ1_0",
        "transform": "identity", "activation": "packed Q8_0, ties away from zero",
    }
    output.mkdir(parents=True)
    (output / "expert.ptq1").write_bytes(packed)
    (output / "manifest.json").write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
    return packet


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--expert-id", type=int, choices=(90, 103), default=90)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--source-auth", type=Path)
    cli.add_argument("--bf16-shard", type=Path)
    cli.add_argument("--parent-main", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.expert_id == 103:
        if args.source is not None or args.source_auth is None or args.bf16_shard is None:
            cli.error("Expert 103 requires --source-auth and --bf16-shard")
        packet = export_103(args.source_auth, args.bf16_shard, args.parent_main, args.output)
    else:
        if args.source is None or args.source_auth is not None or args.bf16_shard is not None:
            cli.error("Expert 90 requires --source")
        packet = export(args.source, args.parent_main, args.output)
    print(json.dumps(packet, indent=2))
