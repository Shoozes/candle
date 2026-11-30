"""Export and verify a scale-only derivative of the pinned LFM3 single-w3 GGUF."""

import hashlib
import json
import math
import re
import struct

from tools.lfm3.compare_probes import read_object, reject_constant, unique_object

from .admit import SOURCE_ROLE
from .contract import ROOT, canonical, write_json
from .real_gguf import PACKED, verify_package

SCHEMA = "candle.lfm3.single-w3-gguf-scale-derivative.v1"
BLOCK_BYTES = 28
SCALE_OFFSET = 26
MAX_BYTES = 2 << 20
EXCHANGE_FIXTURE = ROOT / "tests/fixtures/lfm3_scale_exchange"


def read_bounded(path, size):
    if not path.is_file():
        raise ValueError(f"expected a regular scale-derivative input: {path}")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) > size:
        raise ValueError(f"scale-derivative input exceeds its byte limit: {path}")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scaled_bytes(bits):
    if type(bits) is not int or not 0 <= bits <= 0xffff:
        raise ValueError("expected raw FP16 bits in each scale edit")
    encoded = struct.pack("<H", bits)
    scale, = struct.unpack("<e", encoded)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("PTQ1 scale must be finite and nonnegative")
    return encoded


def report(record, sha256):
    return {"derivative_sha256": sha256, "parent_manifest_sha256": record["parent_manifest_sha256"],
            "packed_sha256": record["packed_sha256"], "changed_blocks": len(record["edits"])}


def require_distinct_outputs(retuned, reloaded):
    if reloaded is not None and retuned.samefile(reloaded):
        raise ValueError("reload proof requires separately written PTQ1 payloads")


def derive(parent, manifest_sha256, retuned, reloaded):
    payload = read_bounded(retuned, len(parent))
    if len(payload) != len(parent) or len(parent) % BLOCK_BYTES:
        raise ValueError("scale derivative must preserve the retained PTQ1 block count")
    if reloaded is not None and read_bounded(reloaded, len(parent)) != payload:
        raise ValueError("reloaded PTQ1 payload differs from the pre-reload bytes")

    edits = []
    for offset in range(0, len(parent), BLOCK_BYTES):
        scale = offset + SCALE_OFFSET
        end = offset + BLOCK_BYTES
        if payload[offset:scale] != parent[offset:scale]:
            raise ValueError(f"scale derivative changed PTQ1 trits at block {offset // BLOCK_BYTES}")
        if payload[scale:end] != parent[scale:end]:
            bits, = struct.unpack_from("<H", payload, scale)
            scaled_bytes(bits)
            edits.append([offset // BLOCK_BYTES, bits])
    if not edits:
        raise ValueError("scale derivative must change at least one block")

    return {"schema": SCHEMA, "parent_manifest_sha256": manifest_sha256, "role": SOURCE_ROLE,
            "packed_sha256": digest(payload), "edits": edits}


def write_derivative(output, record, *, paired):
    data = canonical(record)
    if len(data) > MAX_BYTES:
        raise ValueError("scale derivative exceeds its manifest byte limit")
    write_json(output, record)
    result = report(record, digest(data))
    if paired:
        result["reloaded_packed_sha256"] = record["packed_sha256"]
    return result


def export(package, manifest_sha256, retuned, output, *, reloaded=None):
    if output.resolve().is_relative_to(package.resolve()):
        raise ValueError("scale derivative must be outside the unchanged GGUF package")
    require_distinct_outputs(retuned, reloaded)
    _, parent = verify_package(package, manifest_sha256, capture_packed=True)
    record = derive(parent, manifest_sha256, retuned, reloaded)
    return write_derivative(output, record, paired=reloaded is not None)


def verify_exchange_fixture(manifest_sha256, retuned, reloaded, output):
    if output.resolve().is_relative_to(EXCHANGE_FIXTURE.resolve()):
        raise ValueError("write exchange verification output outside the checked-in fixture")
    require_distinct_outputs(retuned, reloaded)
    manifest, selected_sha = read_object(EXCHANGE_FIXTURE / "parent-manifest.json")
    if selected_sha != manifest_sha256:
        raise ValueError("producer parent digest differs from the synthetic GGUF fixture")
    parent = read_bounded(EXCHANGE_FIXTURE / "parent.ptq1", 224)
    if manifest["payloads"][PACKED] != {"bytes": len(parent), "sha256": digest(parent)}:
        raise ValueError("synthetic PTQ1 parent differs from its manifest")
    record = derive(parent, selected_sha, retuned, reloaded)
    expected = read_bounded(EXCHANGE_FIXTURE / "derivative.json", MAX_BYTES)
    if canonical(record) != expected:
        raise ValueError("derived bytes differ from the native replay fixture")
    return {"status": "synthetic-exchange-fixture-verified", **write_derivative(output, record, paired=True)}


def verify(package, manifest_sha256, derivative, derivative_sha256):
    data = read_bounded(derivative, MAX_BYTES)
    if digest(data) != derivative_sha256:
        raise ValueError("scale derivative SHA-256 differs from the selected digest")
    record = json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_constant)
    if (not isinstance(record, dict) or set(record) != {"schema", "parent_manifest_sha256", "role", "packed_sha256", "edits"}
            or record["schema"] != SCHEMA or record["role"] != SOURCE_ROLE
            or record["parent_manifest_sha256"] != manifest_sha256
            or not isinstance(record["packed_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", record["packed_sha256"])):
        raise ValueError("expected a scale derivative for the selected GGUF parent and retained w3 role")
    _, packed = verify_package(package, manifest_sha256, capture_packed=True)
    edits = record["edits"]
    if not isinstance(edits, list) or not 0 < len(edits) <= len(packed) // BLOCK_BYTES:
        raise ValueError("invalid scale derivative edit count")
    previous = -1
    for edit in edits:
        if (not isinstance(edit, list) or len(edit) != 2 or type(edit[0]) is not int
                or not previous < edit[0] < len(packed) // BLOCK_BYTES):
            raise ValueError("scale edits must use strictly increasing in-range block indices")
        block, bits = edit
        offset = block * BLOCK_BYTES + SCALE_OFFSET
        end = offset + 2
        scale = scaled_bytes(bits)
        if packed[offset:end] == scale:
            raise ValueError("declared PTQ1 scale edit does not change its block")
        packed[offset:end] = scale
        previous = block
    if digest(packed) != record["packed_sha256"]:
        raise ValueError("scale derivative packed payload SHA-256 differs")
    return report(record, derivative_sha256)
