"""Capture and verify fresh CUDA build execution, or audit a sealed historical build."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import q2_cuda as cuda

q = cuda.q
require = cuda.require
PS_FILE = ["-NoProfile", "-NonInteractive", "-File"]
BUILD_FLAGS = ["--release", "--locked", "--offline", "-j", "2"]
JSON_FLAG = "--message-format=json-render-diagnostics"
CARGO_ARGS = {
    "example": ["build", *BUILD_FLAGS, "-p", "candle-examples", "--example", "lfm2-moe",
                "--features", "cuda", JSON_FLAG],
    "components": ["test", *BUILD_FLAGS, "-p", "candle-transformers", "--lib",
                   "--features", "cuda", "--no-run", JSON_FLAG],
}
TARGETS = {
    "example": ("lfm2-moe", "example", "candle-examples/examples/lfm2-moe/main.rs", "artifact"),
    "components": ("candle_transformers", "lib", "candle-transformers/src/lib.rs", "component_binary"),
}
FRESH_SCHEMA = "candle.lfm2-moe.qad-q2-cuda-build-execution.v1"
PINNED_CARGO = "ddfbad20b31b918d3439d070945ec59bbfe037a6ec0ab5b584459e69c8b37d1b"
PINNED_PRODUCER = "9e34bdc684156ba77fbe33e7d312ce20513fb0e44de5de6c9d4db2675243ede8"
PINNED_JOB = "35f176bd384d38cf62667734734ce575a12386d5eda6a992a3d90e06fa9ab162"


def capture(source, cargo, log, record):
    """Run the fixed commands as the payload of the attested Windows build producer."""
    require(os.name == "nt", "CUDA build capture requires native Windows")
    producer_pid = os.getppid()
    require(os.environ.get("CANDLE_COMPILER_OWNER_PID") == str(producer_pid)
            and os.environ.get("EDGESYMBIO_BOUNDED_JOB") == "1",
            "CUDA build capture must be the direct payload of the bounded compiler producer")
    source, cargo = (path.resolve(strict=True) for path in (source, cargo))
    log, record = log.resolve(), record.resolve()
    require(source.is_dir() and not (source / ".git").exists()
            and all(path != source and source not in path.parents for path in (log, record))
            and log != record and not record.exists(),
            "CUDA build capture requires a staged source and fresh external outputs")
    payload = q.identity(Path(__file__).resolve())
    lock = q.identity(source / "Cargo.lock")
    command = q.identity(cargo)
    require(cargo.name.casefold() == "cargo.exe" and command["sha256"] == PINNED_CARGO,
            "CUDA build capture requires the pinned native Cargo executable")
    phases = {}
    with log.open("xb", buffering=0) as output:
        for phase, args in CARGO_ARGS.items():
            argv = [str(cargo), *args]
            output.write(f"[candle] {phase} {' '.join(args)} (cwd={source})\n".encode("utf-8"))
            artifacts = []
            with subprocess.Popen(argv, cwd=source, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                for line in child.stdout:
                    output.write(line)
                    if line.startswith(b"{"):
                        row = json.loads(line)
                        if (row["reason"] == "compiler-artifact" and row.get("executable")
                                and row["target"]["name"] == TARGETS[phase][0]):
                            artifacts.append(row)
                phase_exit = child.wait()
                phases[phase] = dict(argv=child.args, working_directory=str(source), pid=child.pid,
                                     exit_code=phase_exit)
            if phase_exit != 0:
                break
            require(len(artifacts) == 1, f"CUDA {phase} did not emit one selected binary")
            require(artifacts[0].get("fresh") is False,
                    f"CUDA {phase} reused a cached binary; use a target with no cached selected output")
            phases[phase]["artifact"] = q.identity(Path(artifacts[0]["executable"]))
    require(q.identity(cargo) == command and q.identity(source / "Cargo.lock") == lock
            and q.identity(Path(payload["path"])) == payload,
            "CUDA payload, Cargo executable or snapshot lock changed during capture")
    with record.open("x", encoding="utf-8") as output:
        json.dump(dict(schema=FRESH_SCHEMA, payload=payload, payload_argv=sys.orig_argv, payload_pid=os.getpid(),
                       producer_pid=producer_pid, cargo=command, lock=lock, phases=phases,
                       log=q.identity(log)), output, indent=2)
    return phase_exit


def verify_capture(build, source, owner, job, selected):
    capture_path = cuda.bind(build["execution"], "fresh CUDA build execution")
    capture = q.load(capture_path)
    payload = build["build"]
    snapshot = Path(source["source"])
    require(capture["schema"] == FRESH_SCHEMA and capture["lock"] == source["lock"]
            and capture["log"] == build["log"],
            "fresh CUDA capture does not bind its snapshot lock and Cargo log")
    payload_argv = owner.get("payload_argv", [])
    require(len(payload_argv) == 11 and Path(payload_argv[0]).name.casefold() == "python.exe"
            and payload_argv[1:3] == ["-B", payload["path"]]
            and capture.get("payload") == payload == q.identity(Path(__file__).resolve())
            and payload_argv[3:] == ["--capture", str(capture_path), "--source", str(snapshot),
                                     "--cargo", capture["cargo"]["path"], "--log", build["log"]["path"]]
            and capture.get("payload_argv") == payload_argv,
            "CUDA producer and capture used a different payload")
    retained_job(job, "python.exe")
    producer_cmd = job.get("command_argv", [])
    require(len(producer_cmd) == 11 + len(payload_argv) and producer_cmd[0:2] == payload_argv[0:2]
            and producer_cmd[3:5] == ["--producer", "--timeout-seconds"]
            and producer_cmd[5] == str(job["limits"]["timeout_seconds"])
            and producer_cmd[6:10] == ["--report", build["producer"]["path"], "--attestation",
                                       str(Path(build["producer"]["path"]).with_suffix(".msvc.json"))]
            and producer_cmd[10:] == ["--", *payload_argv],
            "CUDA Job did not launch the recorded producer and payload")
    producer_path = Path(producer_cmd[2])
    require(producer_path.name == "windows_build_owner.py"
            and q.digest(producer_path) == owner.get("producer_sha256") == PINNED_PRODUCER
            and q.digest(producer_path.with_name("windows_job_runner.py")) == owner.get("job_runner_sha256")
            == PINNED_JOB and Path(build["job"]["path"]) == Path(build["producer"]["path"]).with_suffix(".job.json"),
            "CUDA Job or producer does not match the pinned capture-enabled tools")
    pids = [job["owner_pid"], job["assigned_child_pid"], capture["producer_pid"], capture["payload_pid"]]
    job_name = job.get("exact_job_name", "")
    require(isinstance(job_name, str) and re.fullmatch(r"Local\\EdgeSymbio\.Query\.[a-f0-9]{32}", job_name)
            and owner.get("exact_job_name") == job_name
            and owner.get("assigned_child_pid") == pids[1]
            and owner.get("owner_pid") == pids[2] and owner.get("payload_pid") == pids[3],
            "CUDA build capture belongs to a different named Job or producer")
    require(datetime.fromisoformat(job["started_at_utc"]) <= datetime.fromisoformat(owner["started_at"])
            <= datetime.fromisoformat(owner["finished_at"]) <= datetime.fromisoformat(job["ended_at_utc"]),
            "CUDA producer lifetime is outside the named Job")
    executable = cuda.bind(capture["cargo"], "captured Cargo executable")
    require(executable.name.casefold() == "cargo.exe" and capture["cargo"]["sha256"] == PINNED_CARGO,
            "CUDA build used a different Cargo executable")
    require(set(capture["phases"]) == set(CARGO_ARGS), "fresh CUDA capture is missing a Cargo phase")
    for name, args in CARGO_ARGS.items():
        phase = capture["phases"][name]
        require(phase.get("argv") == [str(executable), *args]
                and phase.get("working_directory") == str(snapshot) and phase.get("exit_code") == 0
                and phase.get("artifact") == selected[TARGETS[name][3]],
                f"fresh CUDA {name} command, working directory, exit or linked executable differs")
        pids.append(phase["pid"])
    require(all(type(pid) is int and pid > 0 for pid in pids) and len(set(pids)) == len(pids),
            "fresh CUDA capture has invalid or reused process identities")
    verify_cargo_output(Path(build["log"]["path"]), selected, snapshot, require_link=True)


def verify_fresh_build(root, build_path, build_sha256, binary):
    build, components, _ = cuda.verify_build(root, build_path, build_sha256, binary)
    require(build.get("schema") == cuda.REPAIRED_BUILD_SCHEMA and "execution" in build,
            "fresh CUDA build requires a direct execution capture")
    bound = lambda key: q.read_bound_json(build[key], f"fresh CUDA {key}")
    selected = bound("selection")
    require(components.get("binary") == selected["component_binary"],
            "CUDA component tests used a different executable from the fresh build")
    verify_capture(build, bound("source"), bound("producer"), bound("job"), selected)
    return {"status": "fresh-execution-verified", "build": q.identity(build_path),
            "execution": build["execution"], "binary": build["binary"], "production_model_runs": 0}


def argv(row):
    # The retained CIM records use only whole arguments, optionally double quoted.
    words = shlex.split(row["argv"], posix=False)
    words = [word[1:-1] if word.startswith('"') and word.endswith('"') else word for word in words]
    require(words and all(word and '"' not in word and not word.startswith("'") for word in words)
            and Path(words[0]) == Path(row["executable"]),
            "CUDA build observation has unsupported arguments or a different executable")
    return words


def option(words, name):
    require(words.count(name) == 1 and words.index(name) + 1 < len(words),
            f"CUDA build observation requires one {name} argument")
    return words[words.index(name) + 1]


def payload(words):
    require(words.count("--") == 1, "CUDA build launch has no exact payload separator")
    return words[words.index("--") + 1:]


def retained_job(job, command):
    require(job.get("schema") == "edgesymbio.windows-job-run.v1"
            and job.get("bounded") is True and job.get("status") == "completed"
            and job.get("command_executable") == command and job.get("timed_out") is False
            and job.get("child_exit_code") == job.get("runner_exit_code") == 0
            and job.get("cleanup_verified") is True
            and job["job_processes"]["observed_after_launch"] == [job["assigned_child_pid"]]
            and job["job_processes"]["active_after_wait"] == [],
            "CUDA build Job lacks successful assignment and cleanup")


def verify_processes(observed, phase, build, outer, owner, nested, nested_path):
    chain = observed["process_chain"]
    require(observed["phase"] == phase and len(chain) == 8,
            "CUDA build observation must contain both Job chains")
    pids = [row["pid"] for row in chain]
    require(all(type(pid) is int and pid > 0 for pid in pids) and len(set(pids)) == len(chain)
            and [row["ppid"] for row in chain[:-1]] == pids[1:]
            and pids[2:5] == [owner["owner_pid"], nested["assigned_child_pid"], nested["owner_pid"]]
            and pids[6:] == [outer["assigned_child_pid"], outer["owner_pid"]],
            "CUDA build observation differs from the recorded Job or producer identity")
    at = datetime.fromisoformat(observed["captured_at_utc"])
    require(max(datetime.fromisoformat(row["started"]) for row in chain) <= at
            and datetime.fromisoformat(outer["started_at_utc"])
            <= datetime.fromisoformat(nested["started_at_utc"])
            <= datetime.fromisoformat(owner["started_at"]) <= at
            <= datetime.fromisoformat(owner["finished_at"])
            <= datetime.fromisoformat(nested["ended_at_utc"])
            <= datetime.fromisoformat(outer["ended_at_utc"]),
            "CUDA build observation is outside the recorded producer and Job lifetime")

    cargo, shell, producer, assigned, inner, bootstrap, outer_assigned, runner = map(argv, chain)
    script = Path(build["build"]["path"])
    producer_tool, job_runner = Path(producer[2]), Path(runner[2])
    require(producer_tool.name == "windows_build_owner.py" and job_runner.name == "windows_job_runner.py"
            and Path(inner[2]) == producer_tool and Path(assigned[2]) == Path(outer_assigned[2]) == job_runner
            and "--producer" in producer and "--bounded" in runner
            and q.digest(producer_tool) == owner["producer_sha256"]
            and q.digest(job_runner) == owner["job_runner_sha256"],
            "CUDA build observation refers to a different producer or Job runner")
    require(Path(cargo[0]).name.casefold() == "cargo.exe" and cargo[1:] == CARGO_ARGS[phase],
            f"unexpected Cargo command for CUDA {phase}")
    require(Path(shell[0]).name.casefold() == Path(bootstrap[0]).name.casefold() == "pwsh.exe"
            and shell[1:4] == bootstrap[1:4] == PS_FILE
            and len(shell) == len(bootstrap) == 5 and Path(shell[4]) == script
            and Path(bootstrap[4]) == script.with_name("build-bootstrap.ps1")
            and payload(producer) == payload(inner) == shell
            and payload(runner) == bootstrap
            and assigned[assigned.index("--assigned-child") + 1:] == producer
            and outer_assigned[outer_assigned.index("--assigned-child") + 1:] == bootstrap,
            "CUDA build Job or producer used a different payload script")
    require(Path(option(producer, "--report")) == Path(build["producer"]["path"])
            and Path(option(inner, "--report")) == Path(build["producer"]["path"])
            and Path(option(runner, "--report")) == Path(build["job"]["path"])
            and nested_path == Path(build["producer"]["path"]).with_suffix(".job.json"),
            "CUDA build launch names different receipt paths")
    # Current retained Job records omit direct payload and Job-name fields.
    # If a record carries such a field, it cannot contradict the observed chain.
    require(owner.get("payload_argv", shell) == nested.get("payload_argv", shell) == shell
            and outer.get("payload_argv", bootstrap) == bootstrap
            and nested.get("producer_pid", pids[2]) == pids[2]
            and nested.get("exact_job_name", owner["exact_job_name"]) == owner["exact_job_name"]
            and "exact_job_name" not in outer,
            "CUDA build execution fields disagree with the observed producer or inner Job")
    return pids


def verify_cargo_output(log_path, selected, snapshot, *, require_link=False):
    log = log_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    markers = [
        f"[candle] {phase} {' '.join(CARGO_ARGS[phase])} (cwd={snapshot})"
        for phase in CARGO_ARGS
    ]
    require(all(log.count(marker) == 1 for marker in markers),
            "CUDA Cargo log does not identify one command and staged working directory per phase")
    starts = [log.index(marker) for marker in markers]
    require(starts[0] < starts[1], "CUDA Cargo phases were logged out of order")
    for phase, start, end in zip(CARGO_ARGS, starts, [starts[1], len(log)], strict=True):
        target_name, kind, relative, artifact_key = TARGETS[phase]
        rows = [json.loads(line) for line in log[start:end] if line.startswith("{")]
        require([row["success"] for row in rows if row["reason"] == "build-finished"] == [True],
                f"CUDA {phase} Cargo phase did not complete successfully")
        candidates = [row for row in rows if row["reason"] == "compiler-artifact"
                      and row.get("executable") and row["target"]["name"] == target_name]
        require(len(candidates) == 1 and candidates[0] == selected[
            "example_cargo_row" if phase == "example" else "component_cargo_row"],
            f"CUDA {phase} selected artifact is absent from the observed log")
        row = candidates[0]
        require(not require_link or row.get("fresh") is False,
                f"CUDA {phase} emitted a cached binary without linking")
        require(row["target"]["kind"] == [kind] and Path(row["target"]["src_path"]) == snapshot / relative
                and sorted(row["features"]) == ["cuda", "default"] and row["profile"]["opt_level"] == "3"
                and row["profile"]["test"] is (phase == "components"),
                f"CUDA {phase} Cargo target does not match the staged source and features")
        item = selected[artifact_key]
        require(q.identity(Path(row["executable"])) == item, f"CUDA {phase} linked executable changed")
    require(all(selected["artifact"][name] == selected["binary"][name] for name in ("bytes", "sha256")),
            "CUDA linked and retained executables differ")


def audit(packet_path, packet_sha256, nested_path, nested_sha256):
    root = Path(__file__).resolve().parents[2]
    packet_path = packet_path.resolve(strict=True)
    packet, *_ = cuda.verify_packet(root, packet_path, packet_sha256)
    build = q.read_bound_json(packet["cuda_build"], "CUDA build receipt")
    require(build["schema"] == cuda.REPAIRED_BUILD_SCHEMA, "CUDA execution audit requires a repaired build")
    selected = q.read_bound_json(build["selection"], "CUDA artifact selection")
    source = q.read_bound_json(build["source"], "CUDA staged source")
    outer = q.read_bound_json(build["job"], "outer CUDA build Job")
    owner = q.read_bound_json(build["producer"], "CUDA build producer")
    nested_bound = q.identity(nested_path.resolve(strict=True))
    require(nested_bound["sha256"] == nested_sha256, "nested CUDA build Job digest changed")
    nested = q.read_bound_json(nested_bound, "nested CUDA build Job")
    retained_job(outer, "pwsh.exe")
    retained_job(nested, "python.exe")
    observations = {phase: q.read_bound_json(selected["observed_cargo"][phase], f"CUDA {phase} observation")
                    for phase in CARGO_ARGS}
    pids = {phase: verify_processes(evidence, phase, build, outer, owner, nested, nested_path.resolve())
            for phase, evidence in observations.items()}
    require(pids["example"][1:] == pids["components"][1:] and pids["example"][0] != pids["components"][0]
            and observations["example"]["process_chain"][1:] == observations["components"]["process_chain"][1:],
            "CUDA example and component builds do not share the observed launcher")
    verify_cargo_output(Path(build["log"]["path"]), selected, Path(source["source"]))
    return {
        "status": "retained-execution-crosschecked", "packet": q.identity(packet_path),
        "build": packet["cuda_build"], "binary": build["binary"], "source": build["source"],
        "nested_job": nested_bound, "observations": selected["observed_cargo"], "process_ids": pids,
        "snapshot_cwd": {"path": source["source"], "evidence": "payload log and Cargo source paths"},
        "record_limits": ["Job receipts omit direct payload argv and shared Job name",
                          "CIM process observations omit an independent working directory"],
        "production_model_runs": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--packet", type=Path)
    mode.add_argument("--build-receipt", type=Path)
    mode.add_argument("--capture", type=Path, metavar="RECORD")
    parser.add_argument("--packet-sha256")
    parser.add_argument("--producer-job", type=Path)
    parser.add_argument("--producer-job-sha256")
    parser.add_argument("--build-sha256")
    parser.add_argument("--cuda-binary", type=Path)
    parser.add_argument("--output", type=Path, help="prepare an inert packet after fresh build verification")
    parser.add_argument("--cpu-packet", type=Path)
    parser.add_argument("--cpu-packet-sha256")
    parser.add_argument("--cpu-receipt", type=Path)
    parser.add_argument("--cpu-receipt-sha256")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cargo", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.output and not args.build_receipt:
        parser.error("--output is only available after fresh build verification")
    try:
        if args.capture:
            if not all((args.source, args.cargo, args.log)):
                parser.error("--capture requires --source, --cargo and --log")
            return capture(args.source, args.cargo, args.log, args.capture)
        if args.build_receipt:
            if not all((args.build_sha256, args.cuda_binary)):
                parser.error("--build-receipt requires --build-sha256 and --cuda-binary")
            root = Path(__file__).resolve().parents[2]
            build = args.build_receipt.resolve()
            result = verify_fresh_build(root, build, args.build_sha256, args.cuda_binary)
            if args.output:
                if not all((args.cpu_packet, args.cpu_packet_sha256, args.cpu_receipt, args.cpu_receipt_sha256)):
                    parser.error("--output requires the CPU packet and terminal paths and digests")
                result["prepared"] = cuda.prepare(
                    root, output=args.output, cpu_packet=args.cpu_packet, cpu_packet_sha256=args.cpu_packet_sha256,
                    cpu_receipt=args.cpu_receipt, cpu_receipt_sha256=args.cpu_receipt_sha256,
                    build_receipt=build, build_sha256=args.build_sha256, cuda_binary=args.cuda_binary)
        else:
            if not all((args.packet_sha256, args.producer_job, args.producer_job_sha256)):
                parser.error("--packet requires --packet-sha256, --producer-job and --producer-job-sha256")
            result = audit(args.packet, args.packet_sha256, args.producer_job, args.producer_job_sha256)
        print(json.dumps(result))
        return 0
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"CUDA build audit refused: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
