"""Read a safetensors inventory and seal the same stream of source bytes."""

from hashlib import sha256
import json
import math
import os
import struct

from tools.lfm3.compare_probes import reject_constant, unique_object

ELEMENT_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


def tensor_extents(header, payload_bytes):
    if not isinstance(header, dict):
        raise ValueError("expected a safetensors header object")
    records = {}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        dtype, shape, offsets = (item[key] for key in ("dtype", "shape", "data_offsets"))
        if (
            dtype not in ELEMENT_BYTES or not isinstance(shape, list) or not shape
            or any(type(size) is not int or size <= 0 for size in shape)
            or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
            or offsets[1] - offsets[0] != math.prod(shape) * ELEMENT_BYTES[dtype]
        ):
            raise ValueError(f"invalid tensor binding or extent for {name}")
        records[name] = {"shape": shape, "dtype": dtype, "bytes": offsets[1] - offsets[0],
                         "data_offsets": offsets}
    previous = 0
    for name, item in sorted(records.items(), key=lambda pair: pair[1]["data_offsets"]):
        start, end = item["data_offsets"]
        if start != previous or end > payload_bytes:
            raise ValueError(f"invalid or overlapping tensor extent for {name}")
        previous = end
    if previous != payload_bytes:
        raise ValueError("unaccounted safetensors bytes")
    return records


def scan_shard(path, *, expected=None, slice_tensor=None, retained_output=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular source shard: {path}")
    if retained_output is not None and slice_tensor is None:
        raise ValueError("streaming retained bytes requires an omitted tensor")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        byte_size = before.st_size
        if expected is not None and byte_size != expected["bytes"]:
            raise ValueError(f"source shard size mismatch: {path.name}")
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"short safetensors prefix: {path.name}")
        length, = struct.unpack("<Q", prefix)
        if not 1 <= length <= min(16 * 1024**2, byte_size - 8):
            raise ValueError(f"invalid safetensors header size: {path.name}")
        header_bytes = stream.read(length)
        if len(header_bytes) != length:
            raise ValueError(f"short safetensors header: {path.name}")
        header = json.loads(header_bytes, object_pairs_hook=unique_object, parse_constant=reject_constant)
        data_start = length + 8
        tensors = tensor_extents(header, byte_size - data_start)
        if slice_tensor is not None and slice_tensor not in tensors:
            raise ValueError(f"missing packed source tensor: {slice_tensor}")
        start, end = tensors[slice_tensor]["data_offsets"] if slice_tensor is not None else (0, 0)
        header_digest = sha256(prefix)
        header_digest.update(header_bytes)
        digest = header_digest.copy()
        slice_digest = sha256()
        offset = 0
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            next_offset = offset + len(chunk)
            view = memoryview(chunk)
            if offset < end and next_offset > start:
                slice_digest.update(view[max(0, start - offset):end - offset])
            if retained_output is not None:
                if offset < start:
                    retained_output.write(view[:start - offset])
                if next_offset > end:
                    retained_output.write(view[max(0, end - offset):])
            offset = next_offset
        after = os.fstat(stream.fileno())
        if (stream.tell() != byte_size or after.st_size != byte_size
                or after.st_mtime_ns != before.st_mtime_ns or not os.path.samestat(after, path.stat())):
            raise ValueError(f"source shard changed while inspecting: {path.name}")
        binding = {"bytes": byte_size, "sha256": digest.hexdigest()}
        if expected is not None and binding != expected:
            raise ValueError(f"source shard SHA-256 mismatch: {path.name}")
    return {"file": binding, "header": {"bytes": data_start, "sha256": header_digest.hexdigest()},
            "tensors": tensors, "slice_sha256": slice_digest.hexdigest() if slice_tensor is not None else None}
