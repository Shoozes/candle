#!/usr/bin/env python3
"""Prepare a pinned Qwen4 packed weight row and its ggml Q8_K oracle."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys

from gguf_inventory import BASE_URL, REVISION, SHARDS, encode
from intake import publish_bytes, range_read, read_bounded, require, sha256
from iq3_xxs_fixture import (
    GGML_DLL_SHA256, GGML_REVISION, HEADER_SHA256, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS,
    IQ4_XS, VALUES,
    BlockFixture, TypeTraits,
)

GGML_AVX2_SHA256 = "fce5113239fe904bdf09dc883b6df6c74b13a5df9671138b85cddb2e1ff46493"
Q8_K = 15
Q8_K_BYTES = 292


@dataclass(frozen=True)
class RowFixture:
    block: BlockFixture
    remaining_blocks_sha256: str
    grid_sha256: str


IQ3_XXS_ROW = RowFixture(
    IQ3_XXS, "b96c0e9543288598c1c2c1da82a005f188d57f730c873818de57829731aab533",
    "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d",
)
IQ3_S_ROW = RowFixture(
    IQ3_S, "3e75ed4af57e680f02bfc3cef0a653929ce11a8c9e5cd6bc8209c3be2d11d937",
    "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f",
)
IQ2_S_ROW = RowFixture(
    IQ2_S, "e0bf1474df9b8a2a3c84304402e2095d36fb9aac85856d9edf8a51e28e170216",
    "e1aa1473412b0552c2174c30ef22ab4073f6a181b85a17056e8249bd2932fd88",
)
IQ2_XXS_ROW = RowFixture(
    IQ2_XXS, "0fbc73eefd7196a6d01ab4288dfc0dd6fb36e027277190fed5b79d8574b83e5b",
    "05826b5d3e472a3a78f196be62ac78acf81df0f909626e12ab9fa2a5d490dd54",
)
IQ2_XS_ROW = RowFixture(
    IQ2_XS, "34222565b6e9b04c1122c5dfee72344ea132cef303525b73b650bc9c3b73fc3d",
    "06e47aaca60b4dc1d9b5a3f34540437058a6b142b4d7a59d5ded769b4d1bf1de",
)
IQ1_M_ROW = RowFixture(
    IQ1_M, "313125d168a9c44cda21fd828f2bdf9652057929b82e98aaaff58b28189ed4b7",
    "07540ffc1aeaf6ad4d97e96b0fcc765aae39671d4ae4a27bbd0e796fde167c6a",
)
IQ4_XS_ROW = RowFixture(
    IQ4_XS, "7e185bb7542340b892e8f2455d150c06f5fa3cfcb7ca59c2afbb9388f7d6cbaa",
    "61aa47540aa024b5d6ddaa839b84ffe59f3d5a349af5c6c7ffcb5e0474b46163",
)
ROW_FIXTURES = {
    fixture.block.name: fixture
    for fixture in (IQ3_XXS_ROW, IQ3_S_ROW, IQ2_S_ROW, IQ2_XXS_ROW, IQ2_XS_ROW, IQ1_M_ROW, IQ4_XS_ROW)
}


class CpuTraits(ctypes.Structure):
    # ggml_type_traits_cpu ABI in the pinned ggml-cpu.h.
    _fields_ = [
        ("from_float", ctypes.c_void_p),
        ("vec_dot", ctypes.c_void_p),
        ("vec_dot_type", ctypes.c_int),
        ("nrows", ctypes.c_int64),
    ]


def checked_bytes(path: Path, limit: int, expected: str) -> bytes:
    data = read_bounded(path, limit)
    require(sha256(data) == expected, f"Pinned file digest differs: {path}")
    return data


def oracle(ggml: Path, row: bytes, block: BlockFixture) -> dict[str, bytes]:
    require(sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8,
            "This ggml oracle requires 64-bit Windows")
    row_values = block.shape[-1]
    block_count = row_values // VALUES
    require(row_values % VALUES == 0 and len(row) == block_count * block.block_bytes,
            "Expected a complete pinned packed row")
    base_path = ggml / "ggml-base.dll"
    cpu_path = ggml / "ggml-cpu-haswell.dll"
    checked_bytes(base_path, 2 * 1024 * 1024, GGML_DLL_SHA256)
    checked_bytes(cpu_path, 2 * 1024 * 1024, GGML_AVX2_SHA256)
    base = ctypes.CDLL(str(base_path.resolve()))
    cpu = ctypes.CDLL(str(cpu_path.resolve()))
    require(cpu.ggml_cpu_has_avx2() == 1 and cpu.ggml_cpu_has_fma() == 1,
            "The ggml oracle must use the AVX2/FMA kernel")
    cpu.ggml_cpu_init.restype = None
    cpu.ggml_cpu_init()
    base.ggml_get_type_traits.argtypes = (ctypes.c_int,)
    base.ggml_get_type_traits.restype = ctypes.POINTER(TypeTraits)
    cpu.ggml_get_type_traits_cpu.argtypes = (ctypes.c_int,)
    cpu.ggml_get_type_traits_cpu.restype = ctypes.POINTER(CpuTraits)
    for type_id, name, size in (
        (block.type_id, block.name.encode("ascii"), block.block_bytes), (Q8_K, b"q8_K", Q8_K_BYTES),
    ):
        traits = base.ggml_get_type_traits(type_id).contents
        require((traits.type_name, traits.type_size, traits.blck_size) == (name, size, VALUES),
                f"Reference storage traits differ for {name.decode()}")
    dot_traits = cpu.ggml_get_type_traits_cpu(block.type_id).contents
    pack_traits = cpu.ggml_get_type_traits_cpu(Q8_K).contents
    require(dot_traits.vec_dot_type == Q8_K and dot_traits.nrows == 1
            and dot_traits.vec_dot and pack_traits.from_float, "Unexpected ggml CPU traits")
    pack = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_float),
                           ctypes.c_void_p, ctypes.c_int64)(pack_traits.from_float)
    dot = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                          ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                          ctypes.c_int)(dot_traits.vec_dot)
    fixed = []
    for index in range(block_count):
        step, bias, denominator = 73 + 36 * index, 19 + 52 * index, 64 << (index % 2)
        fixed.extend(((i * step + bias) % 251 - 125) / denominator for i in range(VALUES))
    activations = (ctypes.c_float * row_values)(*fixed)
    q8 = (ctypes.c_uint32 * (block_count * Q8_K_BYTES // 4))()
    pack(activations, q8, row_values)
    weights = (ctypes.c_uint16 * (len(row) // 2)).from_buffer_copy(row)
    result = (ctypes.c_float * (block_count + 1))()
    # Result order is the full row followed by each individual block.
    cases = [(row_values, 0), *((VALUES, index) for index in range(block_count))]
    for slot, (count, index) in enumerate(cases):
        dot(count, ctypes.cast(ctypes.byref(result, slot * 4), ctypes.POINTER(ctypes.c_float)), 0,
            ctypes.byref(weights, index * block.block_bytes), 0,
            ctypes.byref(q8, index * Q8_K_BYTES), 0, 1)
    require(all(math.isfinite(value) and value != 0 for value in result),
            "Expected finite nonzero row and block controls")
    return {"activations.f32le": bytes(activations), "activations.q8_k": bytes(q8),
            "ggml-dot.f32le": bytes(result)}


def prepare(args: argparse.Namespace, fixture: RowFixture = IQ3_XXS_ROW) -> dict:
    require(not args.output.exists(), f"Select a fresh fixture directory: {args.output}")
    block = fixture.block
    first = checked_bytes(args.block_fixture / "block.bin", block.block_bytes, block.block_sha256)
    grid_prefix = "i" if block.grid_signed else "u"
    checked_bytes(args.block_fixture / f"grid.{grid_prefix}{8 * block.grid_word_bytes}le",
                  block.grid_entries * block.grid_word_bytes, fixture.grid_sha256)
    _, filename, file_bytes, lfs_sha = SHARDS[0]
    url = BASE_URL + filename
    block_count = block.shape[-1] // VALUES
    length = (block_count - 1) * block.block_bytes
    if args.second_block:
        remaining = read_bounded(args.second_block, length)
    else:
        remaining = range_read(url, file_bytes, block.offset + block.block_bytes, length)
    require(len(remaining) == length and sha256(remaining) == fixture.remaining_blocks_sha256,
            f"Expected the pinned trailing {block.name} blocks")
    row = first + remaining
    outputs = {f"row.{block.name}": row, **oracle(args.ggml, row, block)}
    order = ["full_row", *(f"block_{index}" for index in range(block_count))]
    receipt = {
        "tensor": block.tensor, "expert": 0 if len(block.shape) == 3 else None,
        "row": 0, "offset": block.offset, "bytes": len(row),
        "source_url": url, "revision": REVISION, "publisher_lfs_sha256": lfs_sha,
        "header_sha256": HEADER_SHA256,
        "weight_block_sha256": [sha256(row[start:start + block.block_bytes])
                                for start in range(0, len(row), block.block_bytes)],
        "grid_sha256": fixture.grid_sha256, "ggml_revision": GGML_REVISION,
        "ggml_base_sha256": GGML_DLL_SHA256, "ggml_cpu_haswell_sha256": GGML_AVX2_SHA256,
        "ggml_entry": f"ggml_get_type_traits_cpu({block.type_id})->vec_dot (AVX2/FMA)",
        "activation_pack": "ggml_get_type_traits_cpu(15)->from_float",
        "result_order": order,
        "result_u32_hex": [f"0x{bits:08x}"
                           for bits in struct.unpack(f"<{len(order)}I", outputs["ggml-dot.f32le"])],
        "files_sha256": {name: sha256(raw) for name, raw in outputs.items()},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, raw in outputs.items():
        publish_bytes(args.output / name, raw)
    publish_bytes(args.output / "fixture.json", encode(receipt))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=ROW_FIXTURES, default=IQ3_XXS.name)
    parser.add_argument("--block-fixture", type=Path, required=True)
    parser.add_argument("--ggml", type=Path, required=True, help="Pinned ggml CPU binary directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remaining-blocks", "--second-block", dest="second_block", type=Path,
                        help="Use retained bytes after the first block for offline replay")
    args = parser.parse_args()
    try:
        receipt = prepare(args, ROW_FIXTURES[args.format])
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(receipt["result_u32_hex"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
