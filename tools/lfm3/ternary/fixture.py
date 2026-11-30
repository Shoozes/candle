"""Build and independently read the packed LFM3 CPU fixture."""

import math
import random
import shutil
import struct
from tempfile import TemporaryDirectory

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header
from tools.lfm3.compare_probes import read_object

from .contract import (
    MIXED_POLICY, POLICY, SCHEMA, bind, check_bound, check_parameters, identity, require_stage, seal, write_json,
)

HIDDEN, INTERMEDIATE, VOCAB = 128, 384, 64
BLOCK = 128
TOKENS = [1, 7, 11, 23, 5, 2, 52, 17, 63]
CASE = {
    "tokens": TOKENS,
    "probes": list(range(VOCAB)),
    "context": 16,
    "vocab_size": VOCAB,
    "reference": {"device": "cpu", "chunk": 4},
    "candidate": {"device": "cpu", "chunk": 4},
    "max_abs": 0.001,
}
CONFIG = {
    "vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 32, "max_position_embeddings": 16, "norm_eps": 1e-5,
    "tie_word_embeddings": True, "conv_bias": True, "conv_L_cache": 3,
    "layer_types": ["conv", "sliding_attention", "full_attention"],
    "sliding_window": 4, "use_sandwich_norm": True, "is_causal": True,
    "rope_parameters": {
        "full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 1.0},
    },
}
STATE_FILES = ["config.json", "parameters.json", "tensors.bin"]
BUNDLE_FILES = ["config.json", "weights.gguf", "manifest.json"]


def rotation(policy=POLICY):
    widths = (HIDDEN,) if policy == MIXED_POLICY else (HIDDEN, INTERMEDIATE)
    return {
        "block": BLOCK,
        "signs_by_width": {
            str(width): [1 if (i * 19 + i // 7) % 11 < 5 else -1 for i in range(width)]
            for width in widths
        },
    }


def layout(policy=POLICY):
    if policy not in (POLICY, MIXED_POLICY):
        raise ValueError(f"unsupported fixture policy: {policy}")
    result = []

    def add(name, *shape, packed=False):
        result.append({
            "name": "model." + name, "shape": list(shape),
            "dtype": "ptq1_0" if packed else "f32", "policy": policy,
        })

    add("embed_tokens.weight", VOCAB, HIDDEN)
    add("embedding_norm.weight", HIDDEN)
    for i, kind in enumerate(CONFIG["layer_types"]):
        p = f"layers.{i}."
        for norm in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
            add(p + norm + ".weight", HIDDEN)
        for name, out, width in (("w1", INTERMEDIATE, HIDDEN), ("w3", INTERMEDIATE, HIDDEN),
                                 ("w2", HIDDEN, INTERMEDIATE)):
            add(p + f"feed_forward.{name}.weight", out, width,
                packed=(policy == POLICY or name == "w3"))
        if kind == "conv":
            for name, out in (("in_proj", 3 * HIDDEN), ("out_proj", HIDDEN)):
                add(p + f"conv.{name}.weight", out, HIDDEN)
                add(p + f"conv.{name}.bias", out)
            add(p + "conv.conv.weight", HIDDEN, 1, CONFIG["conv_L_cache"])
            add(p + "conv.conv.bias", HIDDEN)
        else:
            for name, out, width in (("q_proj", 128, HIDDEN), ("k_proj", 64, HIDDEN),
                                     ("v_proj", 64, HIDDEN), ("o_proj", HIDDEN, 128),
                                     ("gate_proj", 4, HIDDEN), ("q_norm", 32, None),
                                     ("k_norm", 32, None)):
                add(p + f"self_attn.{name}.weight", *(out,) if width is None else (out, width))
    return sorted(result, key=lambda tensor: tensor["name"])


def pack_block(codes, scale):
    if len(codes) != BLOCK or any(code not in (-1, 0, 1) for code in codes):
        raise ValueError("expected 128 ternary codes")
    encoded = bytearray()
    for start, lanes, digits in ((0, 16, 5), (80, 8, 5), (120, 2, 4)):
        for lane in range(lanes):
            value = 0
            for digit in range(digits):
                value = value * 3 + codes[start + lane + digit * lanes] + 1
            if digits == 4:
                value *= 3
            encoded.append((value * 256 + 242) // 243)
    return bytes(encoded) + struct.pack("<e", scale)


def unpack_block(data):
    scale, = struct.unpack_from("<e", data, 26)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("PTQ1 fixture scale must be finite and positive")
    result = []
    for group, digits in ((data[:16], 5), (data[16:24], 5), (data[24:26], 4)):
        for digit in range(digits):
            result.extend((((byte * 3**digit) % 256) * 3 // 256) - 1 for byte in group)
    return result, scale


def fixture_bytes(record, seed):
    count = math.prod(record["shape"])
    rng = random.Random(seed)
    if record["dtype"] == "ptq1_0":
        return b"".join(
            pack_block(
                [rng.getrandbits(32) % 3 - 1 for _ in range(BLOCK)],
                (11 + (block + seed) % 5) / 2048,
            )
            for block in range(count // BLOCK)
        )
    scale = 0.0
    if "norm.weight" in record["name"]:
        scale = 1.0
    divisor = 128 if record["name"] == "model.embed_tokens.weight" else 4096
    values = [scale + (rng.getrandbits(32) % 139 - 69) / divisor for _ in range(count)]
    return struct.pack(f"<{count}f", *values)


def make_state(destination, policy=POLICY):
    records = layout(policy)
    destination.mkdir()
    write_json(destination / "config.json", CONFIG)
    write_json(destination / "parameters.json", {"parameters": records})
    with (destination / "tensors.bin").open("xb") as output:
        for seed, record in enumerate(records):
            output.write(fixture_bytes(record, seed))
    return seal(destination, "fixture-state", STATE_FILES, policy=policy)


def text_field(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def size_of(record):
    count = math.prod(record["shape"])
    return count // BLOCK * 28 if record["dtype"] == "ptq1_0" else count * 4


def pad(length):
    return (-length) % 32


def write_gguf(output, records, source):
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(records), 1))
    header.extend(text_field("general.architecture") + struct.pack("<I", 8) + text_field("lfm3"))
    offset = 0
    for record in records:
        shape = record["shape"]
        header.extend(text_field(record["name"]))
        header.extend(struct.pack("<I", len(shape)))
        header.extend(struct.pack(f"<{len(shape)}Q", *reversed(shape)))
        header.extend(struct.pack("<IQ", 143 if record["dtype"] == "ptq1_0" else 0, offset))
        size = size_of(record)
        offset += size + pad(size)
    output.write(header + bytes(pad(len(header))))
    for record in records:
        size = size_of(record)
        data = source.read(size)
        if len(data) != size:
            raise ValueError(f"short fixture tensor: {record['name']}")
        output.write(data + bytes(pad(size)))
    if source.read(1):
        raise ValueError("unexpected trailing tensor state")


def export(state, destination, policy=POLICY):
    stage = require_stage(state, "fixture-state", STATE_FILES, policy=policy)
    config, _ = read_object(state / "config.json")
    records, _ = read_object(state / "parameters.json")
    if config != CONFIG:
        raise ValueError("fixture config differs")
    check_parameters(layout(policy), records["parameters"], policy=policy)
    if destination.exists():
        raise ValueError(f"bundle destination already exists: {destination}")
    with TemporaryDirectory(dir=destination.parent, prefix=".lfm3-export-") as scratch:
        candidate = destination.parent / scratch
        publish = candidate / "bundle"
        publish.mkdir()
        shutil.copyfile(state / "config.json", publish / "config.json")
        with (publish / "weights.gguf").open("xb") as output, (state / "tensors.bin").open("rb") as source:
            write_gguf(output, layout(policy), source)
        write_json(publish / "manifest.json", {
            "schema": SCHEMA, "policy": policy, "rotation": rotation(policy),
            "files": bind(publish, ("config.json", "weights.gguf")),
        })
        load_bundle(publish, policy=policy)
        check_bound(state, stage["files"])
        seal(publish, "fixture-export", BUNDLE_FILES,
             inputs={"fixture-stage": identity(state / "stage.json")}, policy=policy)
        publish.rename(destination)


def load_bundle(directory, policy=None):
    manifest, _ = read_object(directory / "manifest.json")
    if (
        set(manifest) != {"schema", "policy", "rotation", "files"}
        or manifest["schema"] != SCHEMA
        or manifest["policy"] not in (POLICY, MIXED_POLICY)
        or (policy is not None and manifest["policy"] != policy)
        or manifest["rotation"] != rotation(manifest["policy"])
        or set(manifest["files"]) != {"config.json", "weights.gguf"}
    ):
        raise ValueError("invalid fixture bundle manifest")
    check_bound(directory, manifest["files"])
    config, _ = read_object(directory / "config.json")
    if config != CONFIG:
        raise ValueError("invalid fixture configuration or output tie")
    path = directory / "weights.gguf"
    inspected = inspect_gguf_header(path, full_file=True)["gguf"]
    tensors = inspected["tensors"]
    expected = {r["name"]: r for r in layout(manifest["policy"])}
    if set(tensors) != set(expected):
        raise ValueError("missing, extra, or duplicated tensor roles in GGUF")
    values = {}
    offset = inspected["tensor_data_offset"]
    with path.open("rb") as weights:
        for name, tensor in sorted(tensors.items(), key=lambda item: item[1]["relative_offset"]):
            record = expected[name]
            size = size_of(record)
            dtype = 143 if record["dtype"] == "ptq1_0" else 0
            if (
                tensor["shape"] != record["shape"] or tensor["dtype_code"] != dtype
                or tensor["nbytes"] != size or tensor["absolute_offset"] != offset
            ):
                raise ValueError(f"invalid tensor role, extent, or overlap: {name}")
            weights.seek(offset)
            data = weights.read(size)
            if len(data) != size:
                raise ValueError(f"short tensor read: {name}")
            if dtype == 143:
                values[name] = [unpack_block(data[i:i + 28]) for i in range(0, size, 28)]
            else:
                values[name] = struct.unpack(f"<{size // 4}f", data)
                if any(not math.isfinite(x) for x in values[name]):
                    raise ValueError(f"nonfinite dense tensor: {name}")
            offset += size + pad(size)
        if offset != path.stat().st_size:
            raise ValueError("incorrect GGUF payload boundary")
    return values
