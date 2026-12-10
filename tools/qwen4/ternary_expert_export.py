"""Export the pinned Qwen4 layer-39 expert-90 down matrix as raw PTQ1_0."""

import argparse
import hashlib
import json
from pathlib import Path

from ternary_row_oracle import EXPERT, REVISION, SOURCE, TENSOR, WIDTH, encode_ptq1, expand_bf16, require, tensor_slice

ROWS = 2048
PARENT_REVISION = "0742705378427bf2655f4cfbbfa4cc1a03d37a97"
PARENT_MAIN_SHA = "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d"
PARENT_PLE_SHA = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"
PARENT_SLICE_SHA = "f454538defb5dc705f1d6d822b570a9f0bfea4476de1eaef20f5a3938a979cf7"
SLOT_MAP = Path(__file__).resolve().parents[2] / "candle-transformers/src/models/qwen4/gsq_rco_slots.tsv"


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
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--parent-main", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(export(args.source, args.parent_main, args.output), indent=2))
