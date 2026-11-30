"""Exact file identity and JSON helpers for offline LFM3 evaluation."""

import hashlib
import json
from pathlib import Path


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_json(path, obj):
    with path.open("xb") as stream:
        stream.write(canonical(obj))


def identity(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular input file: {path}")
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if stream.tell() != size:
            raise ValueError(f"input length changed while hashing: {path}")
    return {"bytes": size, "sha256": digest}


def child(directory, name):
    if not isinstance(name, str):
        raise ValueError("contained filename must be a string")
    path = directory / name
    if (
        Path(name).name != name
        or name in ("", ".", "..")
        or path.is_symlink()
        or path.resolve().parent != directory.resolve()
    ):
        raise ValueError(f"invalid contained filename: {name}")
    return path


def bind(directory, names):
    return {name: identity(child(directory, name)) for name in sorted(names)}


def check_bound(directory, expected):
    for name, record in expected.items():
        if identity(child(directory, name)) != record:
            raise ValueError(f"consumed artifact changed: {name}")
