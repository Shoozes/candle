"""Prepare and grade a serial, inert QAD-Q2 Candle CPU-to-CUDA packet."""
import argparse
from datetime import datetime, timezone
from hashlib import sha1
import json
import math
from pathlib import Path
import re
import subprocess

from compare_probes import compare_candle_cpu_cuda, compare_candle_cuda_reset
import q2_cpu as q

LEGACY_PACKET_SCHEMA = "candle.lfm2-moe.qad-q2-cuda-packet.v2"
PACKET_SCHEMA = "candle.lfm2-moe.qad-q2-cuda-packet.v3"
FRESH_VERIFIER = "verify_q2_cuda_build.py"

# Exact pre-v3 variants from the retained arithmetic qualification receipts.
# These pins apply only when reading historical evidence.
LEGACY_GRADER_PINS = {
    (32103, "06b30bea4706a693b2360a83080d0a19dadc03444ec2cdbbfd16c03d9dc74141"),
    (27179, "d797fe45356f40ee7874ce16e378e3efb2a978fdd7656645a9166b1e379ffa62"),
}
LEGACY_OWNER_PINS = {
    (19277, "2c6fd80d9826d8751273e619ff4465640d23977068f574bb25dec5755eb9f2f6"),
    (19277, "4191cc3f2808acfdbfd58b195372d98453b2871d652c02ab18d963bba1ac1f2f"),
}
REPAIRED_BUILD_SCHEMA = "candle.lfm2-moe.qad-q2-cuda-shortconv-build.v1"
CPU_PACKET_SHA256 = "d98160381ac74872fa7ef5dbb5665664f95714e5c2963c2992ac246113a26a39"
CPU_RECEIPT_SHA256 = "0b70efadb177fa966c55fc4522f1ad504943ba4435db23e352b6f4e56708ccd6"
CPU_BASE = "228dda4b308f680e4a8126451646921df0c1b67b"
CPU_TREE = "50aa772c0a21c671dfd9bd2878680d9abe7691bb"
CPU_CASES = ("arithmetic", "unicode")
BASELINE_DISPOSITION = ("Retained local Candle CPU executable qualified for this comparison. "
                        "The clean Windows CPU support executable passed separately.")
OWNER_TOOL_PATHS = (
    "scripts/lfm2-vl/q2-cuda-job.ps1", "scripts/lfm2-vl/preflight.ps1",
    "scripts/lfm2-vl/q2_cuda_sequence.py", "scripts/lfm2-vl/q2_cuda_windows.py",
    "scripts/lfm3/monitored-job.psm1",
)
CUDA_COMPONENT_TESTS = {
    "cuda_grouped_expert_matches_cpu_indexed_schedules",
    "cuda_q2_compatibility_merge_uses_original_slot_order",
    "cuda_q2_mixed_fixture_keeps_packed_banks_and_resets",
    "cuda_q4k_dispatch_matches_cpu_group_and_tail_folds",
    "cuda_quantized_fixture_matches_cpu_and_recovers",
    "indexed_q2_projection_switches_at_eight_gathered_rows",
    "indexed_q2_rounds_positive_and_negative_half_ties_to_even",
}
CUDA_ENVIRONMENT = {"CUDA_MODULE_LOADING": "LAZY", "HF_HUB_OFFLINE": "1",
                    "CANDLE_DEQUANTIZE_ALL": "0", "CANDLE_DEQUANTIZE_ALL_F16": "0"}
SHORTCONV_REPAIR_PATHS = {
    "candle-core/src/quantized/cuda.rs",
    "candle-core/src/quantized/fast_mmvq.rs",
    "candle-kernels/src/ffi.rs",
    "candle-kernels/src/mmvq_gguf.cu",
    "candle-transformers/src/models/quantized_lfm2.rs",
    "candle-transformers/src/models/quantized_lfm2/mixer.rs",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(value, label):
    path = Path(value["path"])
    require(path.is_file() and q.identity(path) == value, f"{label} changed")
    return path


def owner_sources(root):
    return {name: q.identity(root / name) for name in OWNER_TOOL_PATHS}


def verify_cpu(root, packet_path, packet_sha256, receipt_path, receipt_sha256):
    require(packet_sha256 == CPU_PACKET_SHA256, "CPU baseline packet is not the retained QAD-Q2 R22 packet")
    require(receipt_sha256 == CPU_RECEIPT_SHA256, "CPU baseline receipt is not the retained QAD-Q2 R22 result")
    verified = q.verify_packet_inputs(root, packet_path, packet_sha256)
    packet, profile, inputs, lock = verified
    receipt_path = Path(receipt_path)
    require(q.digest(receipt_path) == receipt_sha256, "retained CPU terminal receipt changed")
    terminal = q.load(receipt_path)
    require(terminal.get("schema") == "candle.qad-q2-r21-windows-cpu.terminal.v1"
            and terminal.get("status") == "passed"
            and terminal.get("source_base") == CPU_BASE and terminal.get("source_tree") == CPU_TREE
            and terminal.get("packet") == q.identity(packet_path)
            and terminal.get("binaries") == packet["binaries"]
            and terminal.get("model") == packet["model"]
            and terminal.get("source_inventory") == packet["source_inventory"]
            and terminal.get("cuda_jobs") == 0 and terminal.get("attempts_consumed") == 1
            and terminal.get("retries") == 0,
            "retained CPU terminal does not bind the completed two-case CPU-only qualification")
    cpu_executable = Path(packet["binaries"]["candle_cpu"]["path"])
    require(q.identity(cpu_executable) == packet["binaries"]["candle_cpu"],
            "retained Candle CPU executable changed")

    # Regrade the four sealed CPU Jobs; do not trust the terminal summary alone.
    replay = q.grade_packet_jobs(*verified, packet_sha256)
    require(replay.get("status") == "passed" and set(replay["results"]) == set(CPU_CASES),
            "retained Candle CPU Jobs no longer reproduce the passed qualification")
    require(len(replay["jobs"]) == len(terminal["jobs"]), "retained CPU Job list is incomplete")
    for expected, actual in zip(terminal["jobs"], replay["jobs"]):
        require(expected["id"] == actual["id"] and expected["job"] == actual["job"]
                and expected["log"] == actual["log"],
                f"retained CPU Job identity changed: {expected.get('id')}")
    for name in CPU_CASES:
        recorded = terminal["case_results"][name]
        current = replay["results"][name]
        for key in ("status", "case", "positions", "logits", "exact_top1",
                    "max_absolute_logit_difference", "rms_logit_difference", "exact_reset"):
            require(recorded.get(key) == current.get(key), f"retained CPU {name} result differs: {key}")
        require(recorded["reference_revision"] == lock["llamacpp_revision"],
                f"retained CPU {name} llama.cpp source identity differs")
    return packet, profile, inputs, lock, terminal, replay


def verify_shortconv_source(root, build, inventory):
    source = q.read_bound_json(build["source"], "CUDA repaired build source")
    base = build["base"]
    require(isinstance(base, str) and re.fullmatch(r"[0-9a-f]{40}", base),
            "CUDA repaired build requires a full Git base")
    resolved = subprocess.run(["git", "--no-optional-locks", "rev-parse", "--verify", f"{base}^{{tree}}"],
                              cwd=root, capture_output=True, text=True)
    require(resolved.returncode == 0 and source["base"] == base and source["tree"] == resolved.stdout.strip(),
            "CUDA repaired build source does not match its Git base tree")

    repair = q.read_bound_json(source["repair"], "isolated ShortConv repair")
    require(repair.get("status") == "isolated-operator-verified" and repair.get("base") == base
            and repair.get("tree") == source["tree"] and repair.get("full_model_inference") == 0
            and repair.get("native_source_inventory") == source["repair_inventory"],
            "CUDA source is not bound to the isolated ShortConv proof")
    tested_path = Path(source["repair_inventory"]["path"])
    tested_identity = q.identity(tested_path)
    # The isolated proof recorded a path and SHA-256. Receipts may also carry the byte count.
    require(source["repair_inventory"] in (tested_identity, {
        "path": tested_identity["path"], "sha256": tested_identity["sha256"],
    }), "isolated ShortConv source inventory changed")
    tested = q.load(tested_path)["files"]
    changes = source["changes"]
    require(set(changes) == SHORTCONV_REPAIR_PATHS, "CUDA source must contain exactly the six ShortConv repair paths")

    snapshot = Path(source["source"])
    require(snapshot.is_absolute() and snapshot.is_dir() and snapshot.resolve() == snapshot
            and not (snapshot / ".git").exists(), "CUDA repaired source snapshot is missing or moved")
    snapshot_lock = bind(source["lock"], "CUDA repaired snapshot lock")
    require(snapshot_lock == snapshot / "Cargo.lock"
            and source["lock"]["sha256"] == repair["lock"]["sha256"] == build["lock"]["sha256"],
            "CUDA repaired snapshot Cargo.lock differs")
    entries = subprocess.check_output(["git", "--no-optional-locks", "ls-tree", "-r", "-z", base], cwd=root)
    files = source["files"]
    blobs = {}
    for row in filter(None, entries.decode().split("\0")):
        header, name = row.split("\t", 1)
        mode, kind, oid = header.split()
        require(kind == "blob" and mode in ("100644", "100755")
                and not name.casefold().startswith((".git/", ".tools/.secrets/")),
                f"unsupported CUDA repaired source entry: {name}")
        blobs[name] = oid
    actual = {path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if not path.is_dir()}
    require(set(changes) <= set(blobs) and actual == set(files) == set(blobs) == set(inventory)
            and files == inventory,
            "CUDA repaired build inventory does not cover the exact snapshot")
    for name, oid in blobs.items():
        path = snapshot / name
        require(path.resolve() == path and path.is_file() and q.digest(path) == files[name],
                f"CUDA repaired source snapshot changed: {name}")
        if name in changes:
            require(changes[name] == {"base_blob": oid, "sha256": tested[name]} and files[name] == tested[name],
                    f"CUDA repaired source differs from the isolated proof: {name}")
        else:
            data = path.read_bytes()
            if name == "Cargo.lock":
                data = data.replace(b"\r\n", b"\n")
            require(sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == oid,
                    f"CUDA repaired source includes another change: {name}")


def verify_build(root, build_path, build_sha256, cuda_binary):
    build_path = Path(build_path)
    require(q.digest(build_path) == build_sha256, "reviewed CUDA example build receipt changed")
    build = q.load(build_path)
    require(build.get("status") == "passed" and build.get("model_runs") == 0,
            "CUDA example build is not a model-free successful build")
    repaired = build.get("schema") == REPAIRED_BUILD_SCHEMA
    require(repaired or (build.get("schema") is None and build.get("base") == CPU_BASE),
            "CUDA example build has neither the historical base nor a repaired-source receipt")
    for key in ("inventory", "lock", "components", "job", "producer", "log", "build"):
        bind(build[key], f"CUDA example {key}")
    require(Path(build["lock"]["path"]).resolve() == root / "Cargo.lock",
            "CUDA example lock is outside the selected Candle checkout")
    build_job = q.load(Path(build["job"]["path"]))
    producer = q.load(Path(build["producer"]["path"]))
    require(build_job.get("schema") == "edgesymbio.windows-job-run.v1"
            and build_job.get("status") == "completed" and build_job.get("bounded") is True
            and build_job.get("child_exit_code") == build_job.get("runner_exit_code") == 0
            and build_job.get("timed_out") is False and build_job.get("cleanup_verified") is True,
            "CUDA example build Job did not pass with cleanup")
    require(producer.get("schema") == "edgesymbio.windows-build-owner.v1"
            and producer.get("status") == "completed" and producer.get("child_exit_code") == 0,
            "CUDA example build producer did not pass")
    binary = bind(build["binary"], "CUDA example executable")
    require(q.identity(binary) == build["binary"] == q.identity(Path(cuda_binary)),
            "selected CUDA executable differs from the retained example build")
    components = q.load(Path(build["components"]["path"]))
    require(components.get("status") == "passed-model-free-cuda" and components.get("test_exit") == 0
            and components.get("model_runs") == 0 and components.get("cleanup") is True
            and components.get("exact_fixture_top_ids") is True and components.get("exact_fixture_reset") is True,
            "CUDA component fixture proof is incomplete")
    require(components.get("inventory") == build["inventory"]
            and components.get("base") == build.get("base"),
            "CUDA build and component test source identities differ")
    for key in ("test_selection", "test_terminal", "test_job", "test_log", "build_job", "producer", "binary"):
        if key in components and isinstance(components[key], dict) and "path" in components[key]:
            bind(components[key], f"CUDA component {key}")
    selection = q.load(Path(components["test_selection"]["path"]))
    require(selection.get("base") == components.get("base")
            and selection.get("binary") == components.get("binary")
            and selection.get("model_runs") == 0,
            "CUDA component selection does not bind its source and test executable")
    test_job = q.load(Path(components["test_job"]["path"]))
    require(test_job.get("child_exit_code") == 0 and test_job.get("pid_absent_after_cleanup") is True
            and test_job.get("executable_sha256") == components["binary"]["sha256"]
            and test_job.get("arguments") == selection.get("arguments")
            and test_job.get("combined_log_path") == components["test_log"]["path"],
            "CUDA component test Job does not match the selected test executable or cleanup")
    test_log = q.identity(Path(components["test_log"]["path"]))
    require((test_log["bytes"], test_log["sha256"]) ==
            (test_job.get("combined_log_bytes"), test_job.get("combined_log_sha256")),
            "CUDA component test log differs from Job evidence")
    require(components.get("passed") == 31 and components.get("ignored") == 2
            and set(components.get("required", [])) == CUDA_COMPONENT_TESTS,
            "CUDA component regression selection differs from its reviewed coverage")
    if "test_terminal" in components:
        terminal = q.load(Path(components["test_terminal"]["path"]))
        require(terminal.get("test_exit") == terminal.get("runner_exit") == 0
                and terminal.get("runner_error") is None and terminal.get("residual_processes") == 0,
                "CUDA model-free component terminal did not close cleanly")
        require(terminal.get("after", {}).get("gpu", {}).get("name") == "NVIDIA GeForce RTX 4090",
                "CUDA model-free component proof used a different GPU")
    inventory = q.load(Path(build["inventory"]["path"]))
    require(isinstance(inventory, list) and inventory, "CUDA source inventory is empty")
    inventory_by_path = {row.get("path"): row.get("sha256") for row in inventory}
    require(len(inventory_by_path) == len(inventory)
            and all(isinstance(name, str) and isinstance(digest, str)
                    and re.fullmatch(r"[a-f0-9]{64}", digest) for name, digest in inventory_by_path.items()),
            "CUDA source inventory has duplicate or malformed rows")
    if repaired:
        selected = q.read_bound_json(build["selection"], "CUDA artifact selection")
        require(all(selected.get(key) == build[key]
                    for key in ("base", "source", "binary", "inventory", "lock"))
                and selected.get("build_job") == build["job"]
                and selected.get("build_producer") == build["producer"]
                and selected.get("build_log") == build["log"],
                "CUDA selected artifact does not bind the repaired build")
        verify_shortconv_source(root, build, inventory_by_path)
    return build, components, inventory_by_path


def verify_fresh_execution(build, components):
    # Late import keeps the capture/audit command and the packet owner independent.
    from verify_q2_cuda_build import verify_capture

    require(build.get("schema") == REPAIRED_BUILD_SCHEMA and "execution" in build,
            "fresh CUDA build requires a direct execution capture")
    selected = q.read_bound_json(build["selection"], "fresh CUDA selection")
    require(components.get("binary") == selected["component_binary"],
            "CUDA component tests used a different executable from the fresh build")
    verify_capture(
        build,
        q.read_bound_json(build["source"], "fresh CUDA source"),
        q.read_bound_json(build["producer"], "fresh CUDA producer"),
        q.read_bound_json(build["job"], "fresh CUDA Job"),
        selected,
    )
    return build["execution"]


def grader_sources(*, legacy=False):
    names = ("q2_cuda.py", "q2_cpu.py", "prepare_packet.py", "compare_probes.py")
    if not legacy:
        names += (FRESH_VERIFIER,)
    return {name: q.identity(Path(__file__).with_name(name)) for name in names}


def verify_historical_sources(bound, live, changed_path, allowed, message):
    require(isinstance(bound, dict) and bound.keys() == live.keys(), message)
    for name, identity in live.items():
        old = bound[name]
        if name == changed_path:
            require(old == identity or (old.get("path") == identity["path"]
                    and (old.get("bytes"), old.get("sha256")) in allowed), message)
        else:
            require(old == identity, message)


def child(root, output, case, binary, packet, environment, runner):
    prompt = next(row for row in packet["case_files"] if Path(row["path"]).name == f"{case}.txt")
    forced = next(row for row in packet["case_files"] if Path(row["path"]).name == f"{case}.forced.json")
    probes = next(row for row in packet["case_files"] if Path(row["path"]).name == "probe-ids.json")
    limits = packet["limits"]
    arguments = ["--gguf", packet["model"]["path"], "--prompt-file", prompt["path"],
                 "--teacher-forced-ids", forced["path"], "--logit-probe-ids", probes["path"],
                 "--context", str(limits["context_tokens"]), "--reset-replay", "--cuda", "0"]
    label = f"candle_cuda-{case}"
    return dict(id=label, executable=binary["path"], executable_sha256=binary["sha256"],
                executable_bytes=binary["bytes"], arguments=arguments, working_directory=str(root),
                environment=environment, timeout_seconds=limits["child_seconds"],
                max_job_memory_bytes=limits["job_bytes"], combined_log=str(output / f"{label}.log"),
                evidence=str(output / f"{label}.job.json"), runner_sha256=runner["sha256"])


def prepare(root, *, output, cpu_packet, cpu_packet_sha256, cpu_receipt, cpu_receipt_sha256,
            build_receipt, build_sha256, cuda_binary):
    output = Path(output).resolve()
    require(not output.exists(), "CUDA packet output must be a fresh directory")
    build, components, cuda_inventory = verify_build(root, build_receipt, build_sha256, cuda_binary)
    execution = verify_fresh_execution(build, components)
    cpu_packet = Path(cpu_packet).resolve(strict=True)
    cpu_receipt = Path(cpu_receipt).resolve(strict=True)
    cpu, profile, inputs, lock, terminal, replay = verify_cpu(
        root, cpu_packet, cpu_packet_sha256, cpu_receipt, cpu_receipt_sha256)
    cpu_inventory = q.load(Path(cpu["source_inventory"]["path"]))
    cpu_by_path = {row["path"]: row["sha256"] for row in cpu_inventory}
    # The model implementation's CPU entry point must be byte-identical in both proofs.
    for path in ("candle-transformers/src/models/quantized_lfm2_moe/cpu.rs",):
        require(path in cpu_by_path and cpu_by_path[path] == cuda_inventory.get(path),
                f"CUDA candidate changed the retained CPU implementation: {path}")
    runner = q.identity(root / q.JOB_RUNNER)
    windows_owner_sources = owner_sources(root)
    environment = dict(cpu["environment"]) | CUDA_ENVIRONMENT
    require(cpu["limits"]["children"] == 4 and cpu["cases"] == list(CPU_CASES),
            "CPU baseline does not contain the frozen arithmetic/unicode pair")
    limits = dict(cpu["limits"]) | {"children": 2}
    output.mkdir(parents=True)
    children = [child(root, output, case, build["binary"], cpu, environment, runner) for case in CPU_CASES]
    packet = dict(schema=PACKET_SCHEMA, status="inert-review-required", execution_allowed=False,
                  attempts=1, retries=0, production_runs_performed=0, stop_on_any_failure=True,
                  order="Grade arithmetic against retained Candle CPU before Unicode.",
                  admission="Before any model launch, bind fresh operator approval, the exclusive RTX 4090 slot, host and commit floors, and a measured VRAM ceiling.",
                  baseline=dict(kind="retained-candle-gguf-cpu", packet=q.identity(cpu_packet),
                                terminal=q.identity(cpu_receipt), source_base=terminal["source_base"],
                                source_tree=terminal["source_tree"], source_inventory=cpu["source_inventory"],
                                executable=cpu["binaries"]["candle_cpu"],
                                support_disposition=BASELINE_DISPOSITION),
                  model=cpu["model"], model_metadata=profile["model"], case_files=cpu["case_files"],
                  source_lock=cpu["source_lock"], native_revision=cpu["native_revision"],
                  cpu_results=dict(arithmetic=replay["results"]["arithmetic"], unicode=replay["results"]["unicode"]),
                  cuda_build=q.identity(Path(build_receipt)), build_execution=execution, binary=build["binary"],
                  source_inventory=build["inventory"], component_receipt=build["components"],
                  component_scope=components["scope"], shared_cpu_source_sha256=cpu_by_path[
                      "candle-transformers/src/models/quantized_lfm2_moe/cpu.rs"],
                  limits=limits, numerics=cpu["numerics"], environment=environment,
                  children=children, owner_job_runner=runner, grader_sources=grader_sources(),
                  owner_sources=windows_owner_sources)
    q.save(output / "packet.json", packet)
    return dict(status=packet["status"], packet=str(output / "packet.json"),
                sha256=q.digest(output / "packet.json"), model_runs=0)


def verify_packet(root, path, packet_sha256, *, require_fresh=False):
    require(q.digest(path) == packet_sha256, "CUDA packet SHA-256 differs from reviewed value")
    packet = q.load(path)
    schema = packet.get("schema")
    require(not require_fresh or schema == PACKET_SCHEMA,
            "historical CUDA packets are retained for grading only; prepare a fresh packet")
    legacy = schema == LEGACY_PACKET_SCHEMA
    require(schema in (LEGACY_PACKET_SCHEMA, PACKET_SCHEMA) and packet.get("execution_allowed") is False
            and packet.get("attempts") == 1 and packet.get("retries") == 0
            and packet.get("production_runs_performed") == 0 and packet.get("stop_on_any_failure") is True,
            "wrong inert QAD-Q2 CUDA packet")
    require(packet.get("admission") == "Before any model launch, bind fresh operator approval, the exclusive RTX 4090 slot, host and commit floors, and a measured VRAM ceiling."
            and packet.get("order") == "Grade arithmetic against retained Candle CPU before Unicode.",
            "CUDA packet admission or arithmetic-first sequence changed")
    root = Path(root).resolve(strict=True)
    build_path = Path(packet["cuda_build"]["path"])
    build, components, inventory = verify_build(root, build_path, packet["cuda_build"]["sha256"],
                                                packet["binary"]["path"])
    if not legacy:
        require(packet.get("build_execution") == verify_fresh_execution(build, components),
                "CUDA packet does not bind the verified execution capture")
    cpu_path = Path(packet["baseline"]["packet"]["path"])
    terminal_path = Path(packet["baseline"]["terminal"]["path"])
    cpu, profile, inputs, lock, terminal, replay = verify_cpu(
        root, cpu_path, packet["baseline"]["packet"]["sha256"], terminal_path,
        packet["baseline"]["terminal"]["sha256"])
    require(q.identity(cpu_path) == packet["baseline"]["packet"]
            and q.identity(terminal_path) == packet["baseline"]["terminal"],
            "CUDA packet CPU baseline receipts changed")
    require(q.identity(build_path) == packet["cuda_build"] and build["binary"] == packet["binary"]
            and build["inventory"] == packet["source_inventory"]
            and build["components"] == packet["component_receipt"]
            and packet["component_scope"] == components["scope"],
            "CUDA build or component binding changed")
    require(packet["baseline"]["kind"] == "retained-candle-gguf-cpu"
            and packet["baseline"]["source_base"] == terminal["source_base"] == CPU_BASE
            and packet["baseline"]["source_tree"] == terminal["source_tree"] == CPU_TREE
            and packet["baseline"]["source_inventory"] == cpu["source_inventory"]
            and packet["baseline"]["executable"] == cpu["binaries"]["candle_cpu"]
            and packet["baseline"]["support_disposition"] == BASELINE_DISPOSITION,
            "CUDA packet misstates the local CPU qualification or intended support identity")
    require(packet["cpu_results"] == replay["results"]
            and packet["model"] == cpu["model"] and packet["model_metadata"] == profile["model"]
            and packet["case_files"] == cpu["case_files"] and packet["source_lock"] == cpu["source_lock"]
            and packet["native_revision"] == cpu["native_revision"] and packet["numerics"] == cpu["numerics"]
            and packet["shared_cpu_source_sha256"] == inventory.get(
                "candle-transformers/src/models/quantized_lfm2_moe/cpu.rs"),
            "CUDA candidate no longer matches the retained CPU baseline")
    runner = q.identity(root / q.JOB_RUNNER)
    require(packet["owner_job_runner"] == runner, "CUDA owner Job runner changed")
    sources = grader_sources(legacy=legacy)
    owners = owner_sources(root)
    if legacy:
        verify_historical_sources(packet["grader_sources"], sources, "q2_cuda.py", LEGACY_GRADER_PINS,
                                  "historical CUDA grading source changed")
        verify_historical_sources(packet.get("owner_sources"), owners, "scripts/lfm2-vl/q2_cuda_windows.py",
                                  LEGACY_OWNER_PINS, "historical CUDA admission or monitor source changed")
    else:
        require(packet["grader_sources"] == sources, "CUDA grading or build-verification source changed")
        require(packet.get("owner_sources") == owners, "CUDA admission or monitor source changed")
    expected_children = [child(root, path.resolve().parent, case, build["binary"], cpu,
                               packet["environment"], runner) for case in CPU_CASES]
    require(packet["children"] == expected_children and packet["limits"] == dict(cpu["limits"]) | {"children": 2}
            and packet["environment"] == dict(cpu["environment"]) | CUDA_ENVIRONMENT,
            "CUDA children or limits differ from the frozen one-shot profile")
    return packet, cpu, profile, inputs, lock


def grade(root, packet_path, packet_sha256, case_name):
    require(case_name in CPU_CASES, "unknown QAD-Q2 CUDA case")
    packet_path = Path(packet_path).resolve(strict=True)
    packet, cpu, profile, inputs, lock = verify_packet(root, packet_path, packet_sha256)
    grade_path = packet_path.parent / f"{case_name}-grade.json"
    require(not grade_path.exists(), f"{case_name} grading attempt was already consumed")
    unicode_child = packet["children"][1]
    if case_name == "arithmetic":
        require(not Path(unicode_child["evidence"]).exists()
                and not Path(unicode_child["combined_log"]).exists(),
                "arithmetic grading refuses a Unicode Job or log that already exists")
    if case_name == "unicode":
        arithmetic_path = packet_path.parent / "arithmetic-grade.json"
        require(arithmetic_path.is_file(), "Unicode is held until the arithmetic case passes")
        arithmetic = q.load(arithmetic_path)
        require(arithmetic.get("status") == "passed" and arithmetic.get("packet_sha256") == packet_sha256
                and arithmetic.get("case") == "arithmetic",
                "Unicode arithmetic prerequisite belongs to another packet or did not pass")
        arithmetic_now = _grade_case(packet, cpu, inputs, lock, profile, packet_sha256, "arithmetic",
                                     allow_followup=True)
        for key in ("status", "packet_sha256", "case", "cpu_job", "job", "comparison", "reset"):
            require(arithmetic.get(key) == arithmetic_now.get(key), "Unicode arithmetic prerequisite changed")
        grade_time = _aware_utc(arithmetic.get("graded_at_utc"), "arithmetic grade timestamp")
        unicode_job = q.load(Path(unicode_child["evidence"]))
        require(grade_time <= _aware_utc(unicode_job.get("started_at_utc"), "Unicode Job start timestamp"),
                "arithmetic grade was recorded after the Unicode Job started")
    report = _grade_case(packet, cpu, inputs, lock, profile, packet_sha256, case_name)
    report["graded_at_utc"] = datetime.now(timezone.utc).isoformat()
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with grade_path.open("x", encoding="utf-8", newline="\n") as receipt:
        receipt.write(contents)
    report["grade_receipt"] = q.identity(grade_path)
    return report


def _aware_utc(value, label):
    require(isinstance(value, str), f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{label} is invalid") from error
    require(parsed.tzinfo is not None and parsed.utcoffset() is not None, f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _grade_case(packet, cpu_packet, inputs, lock, profile, packet_sha256, case_name, *, allow_followup=False):
    index = CPU_CASES.index(case_name)
    child = packet["children"][index]
    if case_name == "arithmetic" and not allow_followup:
        unicode_child = packet["children"][1]
        require(not Path(unicode_child["evidence"]).exists()
                and not Path(unicode_child["combined_log"]).exists(),
                "arithmetic grading refuses a Unicode Job or log that already exists")
    cpu_child = cpu_packet["children"][index * 2 + 1]
    cpu_record, cpu_job = q.check_job(cpu_child)
    cuda_record, job = q.check_job(child)
    cuda_job = q.load(Path(child["evidence"]))
    require(cuda_job.get("runner_sha256") == packet["owner_job_runner"]["sha256"],
            "CUDA Job was not emitted by the packet-bound owner runner")
    if case_name == "unicode":
        arithmetic = q.load(Path(child["evidence"]).parent / "arithmetic-grade.json")
        require(_aware_utc(arithmetic.get("graded_at_utc"), "arithmetic grade timestamp")
                <= _aware_utc(job["started_at_utc"], "Unicode Job start timestamp"),
                "CUDA Unicode Job did not start after the arithmetic grade")
    case = q.select_case(inputs, case_name, lock["native_revision"])
    limits = packet["limits"]
    require(cuda_record.get("device") == "cuda" and cuda_record.get("backend") == "gguf"
            and cuda_record.get("context") == limits["context_tokens"],
            "CUDA result has the wrong device, backend or context")
    require(cuda_record.get("quantized_expert_matrices") == profile["model"]["expert_matrices"]
            and cuda_record.get("packed_expert_bytes") == profile["model"]["packed_expert_bytes"],
            "CUDA packed expert storage differs from the pinned model")
    timing = cuda_record.get("timing")
    require(isinstance(timing, dict) and set(timing) == set(q.TIMINGS)
            and all(type(value) in (int, float) and math.isfinite(value) and value > 0
                    for value in timing.values())
            and sum(timing.values()) <= job["elapsed_ms"] / 1000,
            "CUDA phase timings are missing, invalid or exceed the bounded Job")
    comparison = compare_candle_cpu_cuda(cpu_record, cuda_record, case, inputs["logit_probe_ids"])
    replay = cuda_record.get("reset_replay")
    require(isinstance(replay, dict) and set(replay) == {"tokens", "probe_top1", "probe_logits"},
            "CUDA result is missing actual reset replay")
    reset_record = cuda_record | replay
    reset = compare_candle_cuda_reset(cuda_record, reset_record, case, inputs["logit_probe_ids"])
    require(reset["max_absolute_logit_difference"] <= packet["numerics"]["reset_max_absolute"]
            and reset["rms_logit_difference"] == 0 and reset["exact_top1"],
            "CUDA reset replay diverged")
    require(comparison["status"] == "passed"
            and comparison["max_absolute_logit_difference"] <= packet["numerics"]["max_absolute"]
            and comparison["rms_logit_difference"] <= packet["numerics"]["max_rms"],
            "CUDA differs from the retained Candle CPU result beyond the frozen limits")
    return dict(status="passed", packet_sha256=packet_sha256, case=case_name,
                job=job, cpu_job=cpu_job, comparison=comparison, reset=reset,
                note="Measured packed VRAM residency and release require the separate owner launch receipt.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--grade", choices=CPU_CASES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-packet", type=Path)
    parser.add_argument("--cpu-packet-sha256")
    parser.add_argument("--cpu-receipt", type=Path)
    parser.add_argument("--cpu-receipt-sha256")
    parser.add_argument("--build-receipt", type=Path)
    parser.add_argument("--build-sha256")
    parser.add_argument("--cuda-binary", type=Path)
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--packet-sha256")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    try:
        if args.prepare:
            required = (args.output, args.cpu_packet, args.cpu_packet_sha256, args.cpu_receipt,
                        args.cpu_receipt_sha256, args.build_receipt, args.build_sha256, args.cuda_binary)
            if args.grade or any(item is None for item in required):
                parser.error("--prepare requires output, exact CPU packet/receipt and exact CUDA build bindings")
            result = prepare(root, output=args.output, cpu_packet=args.cpu_packet,
                             cpu_packet_sha256=args.cpu_packet_sha256, cpu_receipt=args.cpu_receipt,
                             cpu_receipt_sha256=args.cpu_receipt_sha256, build_receipt=args.build_receipt,
                             build_sha256=args.build_sha256, cuda_binary=args.cuda_binary)
        else:
            if not args.grade or not args.packet or not args.packet_sha256 or args.output:
                parser.error("grading requires --grade, --packet and --packet-sha256")
            result = grade(root, args.packet, args.packet_sha256, args.grade)
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
