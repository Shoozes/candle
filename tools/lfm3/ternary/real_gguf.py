"""Model-free GGUF packaging for the unchanged pinned LFM3 single-w3 bundle."""

import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header
from tools.lfm3.compare_probes import read_object

from .admit import SCHEMA as ADMISSION_SCHEMA, SOURCE_ROLE, TIED_ROLE
from .contract import bind, canonical, check_bound, child, write_json
from .fixture import pad, text_field
from .real_bundle import ADMISSION, ASSETS, CANDIDATE_SHA256, DENSE
from .source import tensor_extents

SCHEMA = "candle.lfm3.single-w3-gguf.v1"
WEIGHTS = "weights.gguf"
MANIFEST = "manifest.json"
PACKED = ASSETS["packed"]
SIDECARS = (ADMISSION, *(name for name in ASSETS.values() if name != PACKED))
BF16_TYPE, PTQ1_TYPE = 30, 143
CHUNK_BYTES = 1 << 20
# Same retained dense stream identity as the Windows single-w3 bundle loader.
DENSE_SHA256 = "08b78d9b2ee62ea5586c59363cb42375b49fd5881c8bcd6762a180f9ab0ad56d"


def candidate_records(directory, files):
    admission, _ = read_object(child(directory, ADMISSION))
    if set(admission) != {"schema", "candidate", "candidate_sha256", "inputs_verified"}:
        raise ValueError("GGUF package requires the path-independent bundle admission")
    candidate = admission["candidate"]
    if (admission["schema"] != ADMISSION_SCHEMA or admission["inputs_verified"] is not True
            or admission["candidate_sha256"] != CANDIDATE_SHA256
            or hashlib.sha256(canonical(candidate)).hexdigest() != CANDIDATE_SHA256
            or candidate["tied_embedding_output_role"] != TIED_ROLE
            or candidate["replaced_tensor"]["role"] != SOURCE_ROLE):
        raise ValueError("expected the pinned single-w3 admission and tied table")
    for role, name in ASSETS.items():
        if name != PACKED and files[name] != candidate["assets"][role]:
            raise ValueError(f"GGUF sidecar identity differs from the admission: {name}")

    original = candidate["tensors"]
    payload_bytes = candidate["source_shard"]["bytes"] - candidate["source_header"]["bytes"]
    if original != tensor_extents(original, payload_bytes) or TIED_ROLE not in original or "lm_head.weight" in original:
        raise ValueError("source inventory differs from the admitted extents and tied-table contract")
    records, offset = {}, 0
    for name, extent in sorted(original.items(), key=lambda item: item[1]["data_offsets"][0]):
        shape = extent["shape"]
        if extent["dtype"] != "BF16":
            raise ValueError(f"expected BF16 source tensor: {name}")
        dtype, size = BF16_TYPE, extent["bytes"]
        if name == SOURCE_ROLE:
            if len(shape) != 2 or shape[-1] % 512:
                raise ValueError("layer-0 w3 requires full 512-wide transform groups")
            dtype, size = PTQ1_TYPE, math.prod(shape) // 128 * 28
            if size != candidate["replaced_tensor"]["packed"]["bytes"]:
                raise ValueError("packed projection size differs from the admitted shape")
        records[name] = {"shape": shape, "dtype_code": dtype, "nbytes": size, "relative_offset": offset}
        offset += size + pad(size)
    if SOURCE_ROLE not in records:
        raise ValueError("missing layer-0 w3 in the admitted inventory")
    return candidate, records


def metadata():
    return {"general.architecture": "lfm3", "candle.lfm3.schema": SCHEMA,
            "candle.lfm3.candidate_sha256": CANDIDATE_SHA256}


def tensor_chunks(stream, length, name):
    while length:
        data = stream.read(min(CHUNK_BYTES, length))
        if not data:
            raise ValueError(f"short GGUF tensor payload: {name}")
        length -= len(data)
        yield data


def write_weights(destination, records, dense, packed):
    fields = metadata()
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(records), len(fields)))
    for name, value in fields.items():
        header.extend(text_field(name) + struct.pack("<I", 8) + text_field(value))
    for name, record in records.items():
        shape = record["shape"]
        header.extend(text_field(name) + struct.pack("<I", len(shape)))
        header.extend(struct.pack(f"<{len(shape)}Q", *reversed(shape)))
        header.extend(struct.pack("<IQ", record["dtype_code"], record["relative_offset"]))
    with destination.open("xb") as output:
        output.write(header + bytes(pad(len(header))))
        for name, record in records.items():
            size = record["nbytes"]
            source = packed if name == SOURCE_ROLE else dense
            for data in tensor_chunks(source, size, name):
                output.write(data)
            output.write(bytes(pad(size)))
        if dense.read(1) or packed.read(1):
            raise ValueError("unexpected bytes after the retained tensor payloads")


def verify_weights(path, records, payloads, *, capture_packed=False):
    header = inspect_gguf_header(path, full_file=True, max_header_bytes=128 << 10)
    gguf = header["gguf"]
    if (gguf["version"] != 3 or gguf["alignment"] != 32 or gguf["metadata"] != metadata()
            or gguf["tensors"].keys() != records.keys()):
        raise ValueError("GGUF version, metadata or tensor coverage differs from the pinned layout")
    for name, expected in records.items():
        observed = gguf["tensors"][name]
        if any(observed[key] != value for key, value in expected.items()):
            raise ValueError(f"GGUF type, shape or aligned extent differs: {name}")
    end = gguf["declared_file_size"]
    if header["file"]["bytes"] != end + pad(end):
        raise ValueError("GGUF payload length differs from the pinned layout")

    hashes = {name: hashlib.sha256() for name in (DENSE, PACKED)}
    sizes = dict.fromkeys(hashes, 0)
    packed = bytearray() if capture_packed else None
    with path.open("rb") as stream:
        stream.seek(gguf["header_end"])
        if any(stream.read(pad(gguf["header_end"]))):
            raise ValueError("GGUF header padding must be zero")
        for name, record in records.items():
            size = record["nbytes"]
            key = PACKED if name == SOURCE_ROLE else DENSE
            for data in tensor_chunks(stream, size, name):
                hashes[key].update(data)
                if packed is not None and key == PACKED:
                    packed.extend(data)
            sizes[key] += size
            if stream.read(pad(size)) != bytes(pad(size)):
                raise ValueError(f"GGUF tensor padding must be zero: {name}")
        if stream.read(1):
            raise ValueError("unexpected trailing GGUF bytes")
    for name, digest in hashes.items():
        if {"bytes": sizes[name], "sha256": digest.hexdigest()} != payloads[name]:
            raise ValueError(f"GGUF payload differs from the pinned input: {name}")
    return packed


def check_payload_bindings(candidate, payloads):
    if (payloads[DENSE]["sha256"] != DENSE_SHA256
            or payloads[PACKED] != candidate["replaced_tensor"]["packed"]):
        raise ValueError("payload identities differ from the unchanged single-w3 bundle")


def export(bundle, receipt, receipt_sha256, destination):
    source, actual_sha = read_object(receipt)
    files = source["files"]
    if (actual_sha != receipt_sha256 or source["candidate_sha256"] != CANDIDATE_SHA256
            or set(files) != {DENSE, PACKED, *SIDECARS}):
        raise ValueError("expected the selected single-w3 export receipt")
    if os.path.lexists(destination):
        raise FileExistsError(f"GGUF bundle destination already exists: {destination}")
    if destination.resolve().is_relative_to(bundle.resolve()):
        raise ValueError("GGUF destination must be outside the source bundle")
    with TemporaryDirectory(dir=destination.parent, prefix=".lfm3-real-gguf-") as scratch:
        package = Path(scratch) / "bundle"
        package.mkdir()
        for name in SIDECARS:
            shutil.copyfile(child(bundle, name), package / name)
        check_bound(package, {name: files[name] for name in SIDECARS})
        candidate, records = candidate_records(package, files)
        payloads = {name: files[name] for name in (DENSE, PACKED)}
        check_payload_bindings(candidate, payloads)
        with child(bundle, DENSE).open("rb") as dense, child(bundle, PACKED).open("rb") as packed:
            write_weights(package / WEIGHTS, records, dense, packed)
        verify_weights(package / WEIGHTS, records, payloads)
        contents = bind(package, (*SIDECARS, WEIGHTS))
        manifest = {"schema": SCHEMA, "candidate_sha256": CANDIDATE_SHA256, "input_export_sha256": receipt_sha256,
                    "files": contents, "payloads": payloads}
        write_json(package / MANIFEST, manifest)
        package.rename(destination)
    return {"manifest_sha256": hashlib.sha256(canonical(manifest)).hexdigest(), "tensor_count": len(records),
            "artifact_bytes": sum(record["bytes"] for record in contents.values()) + len(canonical(manifest))}


def verify_package(package, manifest_sha256, *, capture_packed=False):
    manifest, digest = read_object(child(package, MANIFEST))
    parent_digest = manifest.get("input_export_sha256")
    if (digest != manifest_sha256
            or set(manifest) != {"schema", "candidate_sha256", "input_export_sha256", "files", "payloads"}
            or not isinstance(parent_digest, str) or re.fullmatch(r"[0-9a-f]{64}", parent_digest) is None
            or manifest["schema"] != SCHEMA
            or manifest["candidate_sha256"] != CANDIDATE_SHA256 or set(manifest["files"]) != {WEIGHTS, *SIDECARS}
            or set(manifest["payloads"]) != {DENSE, PACKED}
            or {member.name for member in package.iterdir()} != {MANIFEST, WEIGHTS, *SIDECARS}):
        raise ValueError("expected the selected single-w3 GGUF manifest")
    check_bound(package, manifest["files"])
    candidate, records = candidate_records(package, manifest["files"])
    check_payload_bindings(candidate, manifest["payloads"])
    packed = verify_weights(child(package, WEIGHTS), records, manifest["payloads"], capture_packed=capture_packed)
    report = {"manifest_sha256": digest, "input_export_sha256": parent_digest,
              "tensor_count": len(records), "payloads": manifest["payloads"]}
    return report, packed


def verify(package, manifest_sha256):
    report, _ = verify_package(package, manifest_sha256)
    return report
