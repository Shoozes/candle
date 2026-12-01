"""Replay a frozen Candle startup route and its publication follow-up offline."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
CANDLE = "9b0cfe17b0b8228fbfb98e3c04b93b0c60dfea1a"
BENCH = "2e39c8999109780ae1ab24e462b32470c4f34e09"
PUBLICATION = "docs/lfm2-vl/MOD_MANIFEST.md"
FOLLOW_UP = {"path": PUBLICATION, "start_line": 288, "end_line": 301}
BENCH_FILES = (
    "scripts/context-delivery-check.py",
    "src/harness_bench/__init__.py",
    "src/harness_bench/context.py",
    "src/harness_bench/contracts.py",
    "src/harness_bench/retrieval_cases.py",
    "src/harness_bench/context_delivery/__init__.py",
    "src/harness_bench/context_delivery/geneye.py",
)


def git(*args):
    return subprocess.run(
        ["git", "--no-optional-locks", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE,
    ).stdout


def windows_source(path):
    return git(
        "-c", "core.autocrlf=true", f"--attr-source={CANDLE}", "cat-file", "--filters",
        f"{CANDLE}:{path}",
    )


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def reference(path, data):
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_file(root, path, data):
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def frame(span, data):
    return encode({**span, "bytes": len(data)}) + data


def capture(output):
    bank = json.loads(windows_source("summary_bank.json"))
    defaults = bank["defaults"]
    paths = bank["groups"]["project_start"]["paths"]
    publication_paths = bank["groups"]["workflow__publication_provenance"]["paths"]
    if defaults["groups"] != ["project_start"] or PUBLICATION in paths or PUBLICATION not in publication_paths:
        raise ValueError("the pinned publication follow-up must remain outside the default route")

    sources = {path: windows_source(path) for path in [*paths, PUBLICATION]}
    for path, data in sources.items():
        write_file(output / "snapshot", path, data)

    startup = [
        {"path": path, "start_line": 1, "end_line": len(sources[path].splitlines())}
        for path in paths
    ]
    publication_lines = sources[PUBLICATION].splitlines(keepends=True)
    publication_body = b"".join(publication_lines[FOLLOW_UP["start_line"] - 1:FOLLOW_UP["end_line"]])
    startup_packet = b"".join(frame(span, sources[span["path"]]) for span in startup)
    publication_packet = frame(FOLLOW_UP, publication_body)
    write_file(output / "packets", "startup.packet", startup_packet)
    write_file(output / "packets", "publication.packet", publication_packet)

    budget = defaults["max_kb"] * 1024
    native_bytes = sum(len(sources[path]) for path in paths)
    if native_bytes > budget:
        raise ValueError(f"pinned Windows default route uses {native_bytes} bytes of {budget}")
    contract = {
        "schema_version": "context-delivery.v1",
        "sources": [reference(path, data) for path, data in sources.items()],
        "steps": [
            {"id": "startup", "packet": "startup.packet", "required": startup,
             "max_bytes": budget, "max_repeat_bytes": 0},
            {"id": "publication", "packet": "publication.packet", "required": [FOLLOW_UP],
             "max_bytes": budget, "max_repeat_bytes": 0},
        ],
    }
    return contract, native_bytes, len(publication_body), len(publication_packet)


def run(output, bench_git_dir):
    contract, native_bytes, body_bytes, packet_bytes = capture(output)
    bench_git = ("--git-dir", str(bench_git_dir))
    if git(*bench_git, "rev-parse", "--verify", f"{BENCH}^{{commit}}").decode().strip() != BENCH:
        raise ValueError("the pinned Harness Bench commit is unavailable")

    cases = (
        ("baseline", "publication.packet", 0, True, True, packet_bytes, 0),
        ("omission", [], 1, False, True, 0, 0),
        ("duplicate", ["publication.packet", "publication.packet"], 1, True, False, 2 * packet_bytes, body_bytes),
    )
    results = {}
    with TemporaryDirectory(prefix="bench-", dir=output) as temporary:
        for path in BENCH_FILES:
            write_file(Path(temporary), path, git(*bench_git, "show", f"{BENCH}:{path}"))
        checker = Path(temporary) / BENCH_FILES[0]
        for name, packets, exit_code, coverage, repeat, delivered, repeated in cases:
            startup, follow_up = contract["steps"]
            case = {**contract, "steps": [startup, {**follow_up, "packet": packets}]}
            contract_path = output / f"{name}.contract.json"
            contract_path.write_bytes(encode(case))
            command = [
                sys.executable, "-I", "-B", str(checker), "--snapshot", str(output / "snapshot"),
                "--contract", str(contract_path), "--packets", str(output / "packets"), "--range-detail",
            ]
            completed = subprocess.run(command, capture_output=True, timeout=30)
            report_path = output / f"{name}.result.json"
            report_path.write_bytes(completed.stdout)
            if completed.returncode != exit_code or completed.stderr:
                raise ValueError(f"{name}: unexpected checker exit {completed.returncode}: "
                                 f"{completed.stderr.decode('utf-8', 'replace').strip()}")
            report = json.loads(completed.stdout)
            first, second = report["steps"]
            if (
                report["passed"] != (exit_code == 0)
                or first["missing"] or first["repeated_source_bytes"] != 0
                or not all(first[key] for key in ("integrity_passed", "coverage_passed", "size_passed", "repeat_passed"))
                or not second["integrity_passed"] or not second["size_passed"]
                or second["coverage_passed"] != coverage or second["repeat_passed"] != repeat
                or second["delivered_bytes"] != delivered or second["repeated_source_bytes"] != repeated
                or second["missing"] != ([] if coverage else [FOLLOW_UP])
            ):
                raise ValueError(f"{name}: unexpected coverage, byte count, or repetition in {report_path}")
            if name == "baseline":
                baseline_startup = first
                replay = subprocess.run(command, capture_output=True, timeout=30)
                (output / "baseline-replay.result.json").write_bytes(replay.stdout)
                if replay.returncode or replay.stderr or replay.stdout != completed.stdout:
                    raise ValueError("baseline replay differs from its first result")
            elif first != baseline_startup:
                raise ValueError(f"{name}: follow-up control changed the startup result")
            results[name] = {"exit": completed.returncode, **reference(report_path.name, completed.stdout)}

    receipt = {
        "candle_commit": CANDLE,
        "harness_bench_commit": BENCH,
        "packet_mode": "scripted range frames from Git for Windows checkout bytes",
        "native_startup_bytes": native_bytes,
        "native_startup_limit": contract["steps"][0]["max_bytes"],
        "startup_packet_bytes": baseline_startup["delivered_bytes"],
        "publication_source_bytes": body_bytes,
        "publication_packet_bytes": packet_bytes,
        "deterministic_baseline_replay": True,
        "results": results,
    }
    (output / "receipt.json").write_bytes(encode(receipt))
    print(encode(receipt).decode("utf-8"), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness-git-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory for the replay evidence")
    args = parser.parse_args()
    output = args.out.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
        run(output, args.harness_git_dir.resolve())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"context replay: {error}\n")


if __name__ == "__main__":
    main()
