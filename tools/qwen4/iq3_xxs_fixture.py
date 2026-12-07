#!/usr/bin/env python3
"""Prepare a pinned Qwen4 quantized block and its native ggml oracle."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
from pathlib import Path
import re
import sys

from gguf_inventory import BASE_URL, REVISION, SHARDS, encode, replay
from intake import publish_bytes, range_read, read_bounded, require, sha256

TENSOR = "blk.8.ffn_down_exps.weight"
OFFSET = 3_864_542_496
BLOCK_BYTES = 98
VALUES = 256
TYPE_ID = 18
BLOCK_SHA256 = "b5417ce7205d3a466a688e0359b5894ed82efa1c7fcd195138d4e26b491008bb"
HEADER_SHA256 = "c6cae00e0cb7e9beeebf26ef4a2594c0a865d6f9049b4c458a2c7b61900a0645"
GGML_REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
GGML_COMMON_SHA256 = "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c"
GGML_DLL_SHA256 = "7a4cfcd7ffc97d00427612453eddc3c5d57387ab93a0e7121e00126af6d25d61"


@dataclass(frozen=True)
class BlockFixture:
    tensor: str
    offset: int
    block_bytes: int
    type_id: int
    name: str
    block_sha256: str
    grid_name: bytes
    grid_entries: int
    shape: tuple[int, ...] = (256, 2048, 512)
    grid_word_bytes: int = 4
    grid_count_token: bytes | None = None
    grid_signed: bool = False


IQ3_XXS = BlockFixture(TENSOR, OFFSET, BLOCK_BYTES, TYPE_ID, "iq3_xxs",
                       BLOCK_SHA256, b"iq3xxs_grid", 256)
IQ3_S = BlockFixture(
    "blk.0.ffn_down_exps.weight", 1_467_880_224, 110, 21, "iq3_s",
    "e7a75bbc8a06acdc772148daf20085a44d57e615e4af3a1fb0f711cefd788240", b"iq3s_grid", 512,
)
IQ2_S = BlockFixture(
    "blk.10.ffn_gate_exps.weight", 4_568_687_392, 82, 22, "iq2_s",
    "50e0baedb7663fc9c80e27e1c753f9e52d4efe3bb830390bbb44f35b0da4a9aa", b"iq2s_grid", 1024,
    shape=(256, 512, 2048), grid_word_bytes=8,
)
IQ2_XXS = BlockFixture(
    "blk.0.ffn_gate_exps.weight", 1_584_337_696, 66, 16, "iq2_xxs",
    "09f08226f6b79a3dbb62e3d4224a79ab96e80ca0cd2c100afd01c8dd2b3239d5", b"iq2xxs_grid", 256,
    shape=(256, 512, 2048), grid_word_bytes=8,
)
IQ2_XS = BlockFixture(
    "blk.12.ffn_gate_exps.weight", 5_188_424_224, 74, 17, "iq2_xs",
    "e0226c85d628e4a9e749d06d79c97dd2b466665011509ee4c0540beab0ea4157", b"iq2xs_grid", 512,
    shape=(256, 512, 2048), grid_word_bytes=8,
)
IQ1_M = BlockFixture(
    "blk.1.ffn_gate_exps.weight", 1_827_096_096, 56, 29, "iq1_m",
    "2981cfb068b3ef9cdd0bafd914deb811f325c3e8b18a878d7ba3b279485a0c83", b"iq1s_grid", 2048,
    shape=(256, 512, 2048), grid_word_bytes=8, grid_count_token=b"NGRID_IQ1S",
)
IQ4_XS = BlockFixture(
    "blk.1.attn_qkv_gate.weight", 1_743_406_624, 136, 23, "iq4_xs",
    "92820422a8eb79a55e9591c29499fe307f3a439db01453e5bba72c2935f280dc", b"kvalues_iq4nl", 16,
    shape=(12288, 2048), grid_word_bytes=1, grid_signed=True,
)
FIXTURES = {fixture.name: fixture for fixture in (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS, IQ1_M, IQ4_XS)}


class TypeTraits(ctypes.Structure):
    # ggml_type_traits ABI in the pinned ggml.h.
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


def codebook(header: bytes, fixture: BlockFixture) -> bytes:
    require(sha256(header) == GGML_COMMON_SHA256, "Pinned ggml-common.h digest differs")
    count = fixture.grid_count_token or str(fixture.grid_entries).encode("ascii")
    word_type = b"int" if fixture.grid_signed else b"uint"
    pattern = rb"GGML_TABLE_BEGIN\(%s%d_t, %s, %s\)\s*(.*?)GGML_TABLE_END\(\)"
    table = re.search(pattern % (word_type, 8 * fixture.grid_word_bytes, fixture.grid_name, count),
                      header, re.DOTALL)
    require(table is not None, f"Missing pinned {fixture.name} codebook")
    literal = rb"-?\d+" if fixture.grid_signed else rb"0x[0-9a-f]{%d}" % (2 * fixture.grid_word_bytes)
    words = re.findall(literal, table[1])
    require(len(words) == fixture.grid_entries,
            f"Expected {fixture.grid_entries} {fixture.name} codebook entries")
    return b"".join(int(word, 0).to_bytes(fixture.grid_word_bytes, "little", signed=fixture.grid_signed)
                    for word in words)


def native_reference(dll_path: Path, block: bytes, fixture: BlockFixture) -> bytes:
    require(sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8,
            "This ggml oracle requires 64-bit Windows")
    require(len(block) == fixture.block_bytes and sha256(block) == fixture.block_sha256,
            f"Expected the exact pinned {fixture.block_bytes}-byte block before calling ggml")
    require(sha256(read_bounded(dll_path, 2 * 1024 * 1024)) == GGML_DLL_SHA256,
            "Pinned ggml-base.dll digest differs")
    dll = ctypes.CDLL(str(dll_path.resolve()))
    get_traits = dll.ggml_get_type_traits
    get_traits.argtypes = (ctypes.c_int,)
    get_traits.restype = ctypes.POINTER(TypeTraits)
    traits = get_traits(fixture.type_id).contents
    require((traits.type_name, traits.blck_size, traits.type_size, traits.is_quantized)
            == (fixture.name.encode("ascii"), VALUES, fixture.block_bytes, True) and traits.to_float,
            f"ggml reference returned unexpected {fixture.name} type traits")
    to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                              ctypes.c_int64)(traits.to_float)
    packed = (ctypes.c_uint16 * (fixture.block_bytes // 2)).from_buffer_copy(block)
    decoded = (ctypes.c_float * VALUES)()
    to_float(packed, decoded, VALUES)
    return bytes(decoded)


def tensor_selection(fixture: BlockFixture) -> dict:
    return {"tensor": fixture.tensor, "expert": 0 if len(fixture.shape) == 3 else None,
            "row": 0, "block": 0, "offset": fixture.offset}


def prepare(args: argparse.Namespace, fixture: BlockFixture = IQ3_XXS) -> dict:
    require(not args.output.exists(), f"Select a fresh fixture directory: {args.output}")
    report = replay(args.inventory_inputs)
    local, filename, file_bytes, lfs_sha = SHARDS[0]
    row = report["tensors"][fixture.tensor]
    require(report["sources"][local]["header_sha256"] == HEADER_SHA256
            and (row["shard"], row["dtype_code"], row["offset"], tuple(row["shape"]))
            == (0, fixture.type_id, fixture.offset, fixture.shape)
            and row["bytes"] >= fixture.block_bytes,
            f"Inventory does not locate the pinned first {fixture.name} block")
    url = BASE_URL + filename
    grid = codebook(read_bounded(args.ggml_common, 1024 * 1024), fixture)
    if args.block:
        block = read_bounded(args.block, fixture.block_bytes)
    else:
        block = range_read(url, file_bytes, fixture.offset, fixture.block_bytes)
    reference = native_reference(args.ggml_base, block, fixture)
    prefix = "i" if fixture.grid_signed else "u"
    outputs = {"block.bin": block, f"grid.{prefix}{8 * fixture.grid_word_bytes}le": grid,
               "ggml.f32le": reference}
    receipt = {
        **tensor_selection(fixture),
        "length": fixture.block_bytes, "values": VALUES, "source_url": url, "revision": REVISION,
        "publisher_lfs_sha256": lfs_sha, "header_sha256": HEADER_SHA256,
        "ggml_revision": GGML_REVISION, "ggml_common_sha256": GGML_COMMON_SHA256,
        "ggml_base_sha256": GGML_DLL_SHA256,
        "ggml_entry": f"ggml_get_type_traits({fixture.type_id})->to_float",
        "files_sha256": {name: sha256(raw) for name, raw in outputs.items()},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, raw in outputs.items():
        publish_bytes(args.output / name, raw)
    publish_bytes(args.output / "fixture.json", encode(receipt))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=FIXTURES, default=IQ3_XXS.name)
    parser.add_argument("--inventory-inputs", type=Path, required=True)
    parser.add_argument("--ggml-common", type=Path, required=True)
    parser.add_argument("--ggml-base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=Path, help="Use the retained block for offline regeneration")
    args = parser.parse_args()
    try:
        receipt = prepare(args, FIXTURES[args.format])
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(receipt["files_sha256"]["ggml.f32le"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
