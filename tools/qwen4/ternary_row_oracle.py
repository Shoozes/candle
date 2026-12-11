"""Build an independent scalar PTQ1_0/Q8_0 witness from the pinned layer-39 packet."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


SOURCE = {
    "packet/probe.json": "17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e",
    "packet/weights.safetensors": "6e4f3d1f09f93f904566335242c9cf323c0654e7581100674de5d90667fa6abb",
    "packet/trace.safetensors": "aa30678d743d28fee2594f2a5a56d788d1a0036bf890654530bc40ada798847c",
    "expert-reference.safetensors": "a193e547eabfb7ff1f51ad866137fa0a224c5edcf305ac2dab27f3105f552386",
}
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
TENSOR = "blk.39.ffn_down_exps.weight"
EXPERT = 90
WIDTH = 512
BLOCK_WIDTH = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def f32(number):
    return struct.unpack("<f", struct.pack("<f", number))[0]


def tensor_slice(path, name, dtype, shape, offset, size):
    with path.open("rb") as src:
        header_size = struct.unpack("<Q", src.read(8))[0]
        require(header_size <= 1 << 20, f"{path.name}: oversized tensor header")
        entry = json.loads(src.read(header_size))[name]
        lo, hi = entry["data_offsets"]
        require(entry["dtype"] == dtype and entry["shape"] == shape, f"{name}: changed dtype or shape")
        require(0 <= offset <= offset + size <= hi - lo, f"{name}: invalid range")
        src.seek(8 + header_size + lo + offset)
        data = src.read(size)
    require(len(data) == size, f"{name}: incomplete tensor range")
    return data


def expand_bf16(data):
    return [struct.unpack("<f", b"\x00\x00" + data[i : i + 2])[0] for i in range(0, len(data), 2)]


def base3_lanes(digits, width, count):
    return bytes(
        (sum(digits[lane + i * width] * 3 ** (4 - i) for i in range(count)) * 256 + 242) // 243
        for lane in range(width)
    )


def group_count(shape):
    require(
        isinstance(shape, (list, tuple)) and len(shape) == 2
        and all(type(dim) is int and dim > 0 for dim in shape)
        and shape[1] % BLOCK_WIDTH == 0,
        "PTQ1 shape must be positive [rows, width] with a multiple-of-128 width",
    )
    return shape[0] * (shape[1] // BLOCK_WIDTH)


def pack_ptq1_block(trits, scale_bits):
    require(
        type(scale_bits) is int and 0 <= scale_bits <= 0x7BFF,
        "PTQ1 scale must be a finite nonnegative binary16 bit pattern",
    )
    require(
        all(type(trit) is int and -1 <= trit <= 1 for trit in trits),
        "PTQ1 trits must be integers in {-1, 0, 1}",
    )
    digits = [trit + 1 for trit in trits]
    return (
        base3_lanes(digits[:80], 16, 5)
        + base3_lanes(digits[80:120], 8, 5)
        + base3_lanes(digits[120:], 2, 4)
        + struct.pack("<H", scale_bits)
    )


def pack_ptq1(trits, scale_bits, shape):
    """Serialize selected hard trits and exact binary16 scales in row-major order."""
    groups = group_count(shape)
    require(len(trits) == groups * BLOCK_WIDTH, "PTQ1 trit count does not match shape")
    require(len(scale_bits) == groups, "PTQ1 scale count does not match shape")
    packed = bytearray()
    for group, scale in enumerate(scale_bits):
        start = group * BLOCK_WIDTH
        packed += pack_ptq1_block(trits[start : start + BLOCK_WIDTH], scale)
    return bytes(packed)


def encode_ptq1(weights, shape):
    groups = group_count(shape)
    require(len(weights) == groups * BLOCK_WIDTH, "PTQ1 weight count does not match shape")
    encoded = bytearray()
    for start in range(0, len(weights), BLOCK_WIDTH):
        row = weights[start : start + BLOCK_WIDTH]
        require(all(map(math.isfinite, row)), "nonfinite PTQ1 source weights")
        maximum = max(map(abs, row))
        require(maximum <= 65504, "PTQ1 fitted scale exceeds binary16 range")
        reciprocal = f32(1 / maximum) if maximum else 0.0
        scaled = [f32(weight * reciprocal) for weight in row]
        trits = [-1 if value <= -0.5 else 1 if value >= 0.5 else 0 for value in scaled]
        scale_bits = struct.unpack("<H", struct.pack("<e", maximum))[0]
        encoded += pack_ptq1_block(trits, scale_bits)
    return bytes(encoded)


def unpack_ptq1(block):
    scale = struct.unpack("<e", block[26:])[0]
    digits = []
    for lanes, count in ((block[:16], 5), (block[16:24], 5), (block[24:26], 4)):
        integers = [byte * 243 // 256 for byte in lanes]
        for place in range(4, 4 - count, -1):
            digits.extend(integer // 3**place % 3 - 1 for integer in integers)
    return scale, digits


def quantize_q8(activation, *, away_ties=False):
    maximum = max(map(abs, activation))
    scale_f32 = f32(maximum / 127)
    inverse = f32(1 / scale_f32 if away_ties else 127 / maximum) if maximum else 0.0
    scale = struct.pack("<e", scale_f32)
    scaled = [f32(value * inverse) for value in activation]
    quantized = (
        [int(math.copysign(math.floor(abs(value) + 0.5), value)) for value in scaled]
        if away_ties else [round(value) for value in scaled]
    )
    return scale + struct.pack("<32b", *quantized)


def evaluate(packed, activations, *, away_ties=False):
    decoded = []
    total = 0.0
    for block_idx, start in enumerate(range(0, len(packed), 28)):
        scale, trits = unpack_ptq1(packed[start : start + 28])
        decoded.extend(value * scale for value in trits)
        subtotal = 0.0
        for group in range(4):
            group_start = group * 32
            activation_start = block_idx * 128 + group_start
            a_scale, *codes = struct.unpack(
                "<e32b",
                quantize_q8(activations[activation_start : activation_start + 32], away_ties=away_ties),
            )
            products = sum(a * w for a, w in zip(codes, trits[group_start : group_start + 32]))
            subtotal = f32(subtotal + f32(a_scale * products))
        total = f32(total + f32(scale * subtotal))
    return decoded, total


def row_gguf(payload):
    name = TENSOR.encode()
    header = struct.pack("<4sIQQQ", b"GGUF", 2, 1, 0, len(name)) + name
    header += struct.pack("<IQQQIQ", 3, WIDTH, 1, 1, 143, 0)
    return header + bytes(-len(header) % 32) + payload + bytes(-len(payload) % 32)


def prepare(source, output):
    for name, expected in SOURCE.items():
        with (source / name).open("rb") as src:
            require(hashlib.file_digest(src, "sha256").hexdigest() == expected, f"{name}: source hash changed")
    probe = json.loads((source / "packet/probe.json").read_bytes())
    require(probe["revision"] == REVISION and probe["layer"] == 39, "wrong Qwen4 probe")
    selected = probe["selected_experts"]
    trace = source / "packet/trace.safetensors"
    ids = struct.unpack("<8I", tensor_slice(trace, "decode.ids", "U32", [1, 8], 0, 32))
    require(EXPERT in ids, "expert 90 was not selected in the reference decode")
    offset = selected.index(EXPERT) * 2048 * WIDTH * 2
    original = tensor_slice(
        source / "packet/weights.safetensors", "experts.down_proj", "BF16",
        [len(selected), 2048, WIDTH], offset, WIDTH * 2,
    )
    activation = tensor_slice(
        source / "expert-reference.safetensors", "decode.90.activated", "BF16",
        [1, WIDTH], 0, WIDTH * 2,
    )
    weights, inputs = expand_bf16(original), expand_bf16(activation)
    require(all(map(math.isfinite, inputs)), "nonfinite PTQ1 activation")
    packed = encode_ptq1(weights, (1, WIDTH))
    decoded, dot = evaluate(packed, inputs)
    dense = f32(math.fsum(a * w for a, w in zip(inputs, decoded)))
    dot_bytes = struct.pack("<f", dot)
    require(dot_bytes != struct.pack("<f", dense), "witness cannot distinguish packed and dense arithmetic")
    invalid_scale = packed[:26] + b"\x00\x7c" + packed[28:]
    files = {
        "weight.bf16le": original,
        "input.bf16le": activation,
        "expected.ptq1": packed,
        "expected.f32le": struct.pack(f"<{WIDTH}f", *decoded),
        "dot.f32le": dot_bytes,
        "row.gguf": row_gguf(packed),
        "nonfinite-scale.gguf": row_gguf(invalid_scale),
    }
    output.mkdir(parents=True)
    for name, data in files.items():
        (output / name).write_bytes(data)
    receipt = {
        "model_revision": REVISION, "layer": 39, "tensor": TENSOR, "expert": EXPERT,
        "row": 0, "width": WIDTH, "reference_decode_experts": ids,
        "weight_dialect": "Prism PTQ1_0 (GGUF ID 143), per-128 max abs; no Hadamard transform",
        "activation_dialect": "F32 from the publisher BF16 tap, per-32 Q8_0 nearest-even",
        "packed_payload_bytes": len(packed), "bf16_payload_bytes": len(original),
        "serialized_gguf_bytes": len(files["row.gguf"]),
        "packed_dot_u32_hex": f"0x{int.from_bytes(dot_bytes, 'little'):08x}",
        "dense_dot_u32_hex": f"0x{int.from_bytes(struct.pack('<f', dense), 'little'):08x}",
        "source_sha256": SOURCE,
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    (output / "oracle.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def reciprocal_witness():
    lane, maximum = struct.unpack("<2f", struct.pack("<2I", 0x3A9ACF38, 0x3E99999A))
    activations = [0.0] * WIDTH
    activations[0], activations[31] = lane, maximum
    packed = pack_ptq1([1] + [0] * (WIDTH - 1), [0x3C00, 0, 0, 0], (1, WIDTH))
    _, nearest = evaluate(packed, activations)
    _, away = evaluate(packed, activations, away_ties=True)
    dots = struct.pack("<2f", nearest, away)
    require(dots == struct.pack("<2I", 0, 0x3B1AC000), "Q8_0 reciprocal witness changed")
    return {
        "reciprocal.gguf": row_gguf(packed),
        "reciprocal-input.f32le": struct.pack(f"<{WIDTH}f", *activations),
        "reciprocal-dot.f32le": dots,
    }


def prepare_selected(output):
    # Distinct lane patterns distinguish contiguous packing from interleaving.
    trits = [(i * i // 3 + i + (i >> 3)) % 3 - 1 for i in range(WIDTH)]
    scale_bits = [0x0000, 0x0001, 0x7BFF, 0x3C01]
    pattern = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.0] + [0.0] * 24 + [127.0]
    activations = pattern * (WIDTH // len(pattern))
    packed = pack_ptq1(trits, scale_bits, (1, WIDTH))
    decoded, nearest = evaluate(packed, activations)
    _, away = evaluate(packed, activations, away_ties=True)
    expected = []
    for group, bits in enumerate(scale_bits):
        start = group * BLOCK_WIDTH
        scale, recovered = unpack_ptq1(packed[group * 28 : (group + 1) * 28])
        require(struct.pack("<e", scale) == struct.pack("<H", bits), "stored FP16 scale changed")
        require(recovered == trits[start : start + BLOCK_WIDTH], "selected trits changed")
        expected.extend(trit * scale for trit in trits[start : start + BLOCK_WIDTH])
    decode_bytes = struct.pack(f"<{WIDTH}f", *expected)
    require(decode_bytes == struct.pack(f"<{WIDTH}f", *decoded), "scalar decode changed")
    require(nearest != away, "fixture cannot distinguish Q8_0 tie policies")
    files = {
        "expected.ptq1": packed,
        "expected.f32le": decode_bytes,
        "input.f32le": struct.pack(f"<{WIDTH}f", *activations),
        "dot.f32le": struct.pack("<2f", nearest, away),
        "row.gguf": row_gguf(packed),
        **reciprocal_witness(),
    }
    output.mkdir(parents=True)
    for name, data in files.items():
        (output / name).write_bytes(data)
    receipt = {
        "source": "candle.qwen4.synthetic-hard-trits.v2",
        "shape": [1, WIDTH],
        "scale_bits": scale_bits,
        "transform": "identity",
        "dot_order": ["ggml Q8_0 nearest-even", "packed Q8_0 away from zero"],
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    (output / "oracle.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="retained qwen4-real-moe-20261204 run")
    mode.add_argument("--selected", action="store_true", help="use deterministic hard-trit inputs")
    cli.add_argument("--output", type=Path, required=True, help="fresh ignored or evidence directory")
    args = cli.parse_args()
    receipt = prepare_selected(args.output) if args.selected else prepare(args.source, args.output)
    print(json.dumps(receipt, indent=2))
