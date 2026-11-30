"""File and stage identities for the offline LFM3 toolchain."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from tools.lfm3.compare_probes import read_object

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "candle.lfm3.ternary-bundle.v1"
POLICY = "fixture-ffn-v1"
MIXED_POLICY = "fixture-w3-v1"


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_json(path, obj):
    contents = canonical(obj)
    with tempfile.TemporaryDirectory(prefix=".lfm3-json-", dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        temporary.write_bytes(contents)
        os.link(temporary, path)


@contextmanager
def output_run(*destinations):
    """Claim one existing run directory and publish its complete outputs without replacing files."""
    parent = destinations[0].parent.resolve(strict=True)
    if any(path.parent.resolve(strict=True) != parent for path in destinations):
        raise ValueError("evaluation outputs must share one run directory")
    names = {os.path.normcase(path.name) for path in destinations}
    if len(names) != len(destinations) or ".lfm3-output.lock" in names:
        raise ValueError("evaluation output names must be distinct")
    claim = parent / ".lfm3-output.lock"
    with claim.open("xb"):
        pass
    try:
        for path in destinations:
            if os.path.lexists(path):
                raise FileExistsError(f"output already exists: {path}")
        with tempfile.TemporaryDirectory(prefix=".lfm3-run-", dir=parent) as scratch:
            paths = {path: Path(scratch) / path.name for path in destinations}
            yield paths
            for source in paths.values():
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f"incomplete evaluation output: {source.name}")
            published = []
            try:
                for destination, source in paths.items():
                    os.link(source, destination)
                    published.append((destination, source))
            except BaseException:
                for destination, source in reversed(published):
                    if destination.exists() and destination.samefile(source):
                        destination.unlink()
                raise
    finally:
        claim.unlink()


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


def producer(policy=POLICY):
    files = sorted((ROOT / "tools/lfm3/ternary").glob("*.py"))
    files += [
        ROOT / name
        for name in (
            "Cargo.lock",
            "rust-toolchain.toml",
            "tools/lfm3/compare_probes.py",
            "tools/lfm3/extract_bounded_report.py",
            "scripts/lfm3/run-owned-probe.ps1",
            "scripts/lfm2-vl/run-bounded-oracle.ps1",
            "scripts/lfm2-vl/preflight.ps1",
            "tools/lfm2_vl/reference/inspect_gguf_header.py",
            "candle-core/src/quantized/mod.rs",
            "candle-core/src/quantized/gguf_file.rs",
            "candle-core/src/quantized/k_quants.rs",
            "candle-core/src/quantized/low_bit.rs",
            "candle-transformers/src/models/lfm3/config.rs",
            "candle-transformers/src/models/lfm3/layers.rs",
            "candle-transformers/src/models/lfm3/mod.rs",
            "candle-transformers/src/models/lfm3/packed.rs",
            "candle-examples/examples/lfm3-text.rs",
        )
    ]
    revision = None
    if (ROOT / ".git").exists():
        revision = subprocess.check_output(
            ["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    return {
        "revision": revision,
        "sources": {p.relative_to(ROOT).as_posix(): identity(p) for p in files},
        "python": {"version": platform.python_version(), "interpreter": identity(Path(sys.executable).resolve())},
        "dependencies": "python-stdlib",
        "numerics": "f32-normalized-hadamard/ptq1-fp16-scale/q8-0-away-from-zero",
        "policy": policy,
    }


def seal(directory, stage, names, *, inputs=None, policy=POLICY):
    obj = {
        "schema": "candle.lfm3.ternary-stage.v1",
        "stage": stage,
        "producer": producer(policy),
        "inputs": inputs or {},
        "files": bind(directory, names),
    }
    write_json(directory / "stage.json", obj)
    return obj


def require_stage(directory, stage, names, *, policy=POLICY):
    obj, _ = read_object(directory / "stage.json")
    if obj.get("schema") != "candle.lfm3.ternary-stage.v1" or obj.get("stage") != stage:
        raise ValueError(f"expected a completed {stage} stage")
    if obj.get("producer") != producer(policy):
        raise ValueError(f"{stage} producer or environment changed")
    if set(obj.get("files", {})) != set(names):
        raise ValueError(f"{stage} file inventory differs")
    check_bound(directory, obj["files"])
    return obj


def parameter_map(records, *, policy=POLICY):
    by_name = {}
    for item in records:
        name = item["name"]
        if (
            not isinstance(name, str)
            or not name
            or name in by_name
            or set(item) != {"name", "shape", "dtype", "policy"}
            or not item["shape"]
            or any(type(size) is not int or size <= 0 for size in item["shape"])
            or item["dtype"] not in ("f32", "ptq1_0")
            or item["policy"] != policy
        ):
            raise ValueError(f"invalid parameter binding: {name}")
        by_name[name] = item
    return by_name


def check_parameters(expected, actual, *, policy=POLICY):
    want, got = parameter_map(expected, policy=policy), parameter_map(actual, policy=policy)
    if list(want) != list(got) or want != got:
        raise ValueError("parameter names, shapes, dtypes, or precision policies differ")
