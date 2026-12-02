"""Prepare and judge the opt-in QAD Q2 Windows CPU qualification packet."""
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

from compare_probes import compare, read_result, select_case
from prepare_packet import digest, source_inventory

PROFILE = "docs/lfm2-moe/q2-cpu-profile.json"
INPUTS = "tests/fixtures/lfm2_moe_tiny/qualification_inputs.json"
PACKET_SCHEMA = "candle.lfm2-moe.qad-q2-cpu-packet.v1"
REFERENCE_BUILD_SCHEMA = "candle.lfm2-moe.qad-q2-cpu-reference-build.v1"
REFERENCE_TARGET = "candle-lfm2-moe-reference"
ORDER = ("reference_cpu", "candle_cpu")
ENVIRONMENT = dict(RAYON_NUM_THREADS="2", GGML_CUDA_DISABLE_GRAPHS="1",
                   CANDLE_DEQUANTIZE_ALL="0", CANDLE_DEQUANTIZE_ALL_F16="0")
TIMINGS = ("load_seconds", "prefill_seconds", "decode_seconds",
           "replay_prefill_seconds", "replay_decode_seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return identity(path)


def identity(path):
    path = path.resolve(strict=True)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def load_profile(root, profile_path):
    selected = profile_path.resolve(strict=True)
    require(selected == root / PROFILE, "select the checked-in QAD-Q2 CPU profile lock")
    profile = load(selected)
    require(profile["schema"] == "candle.lfm2-moe.qad-q2-cpu-profile.v1", "wrong Q2 profile schema")
    return profile


def verify_model(path, expected):
    require(path.is_file() and path.name == expected["filename"], "missing exact local QAD-Q2 GGUF")
    require(path.stat().st_size == expected["bytes"], "QAD-Q2 file size differs from the released pin")
    with path.open("rb") as stream:
        header = stream.read(expected["header_bytes"])
    require(hashlib.sha256(header).hexdigest() == expected["header_sha256"], "QAD-Q2 header SHA-256 differs")
    checked = identity(path)
    require(checked["sha256"] == expected["sha256"], "QAD-Q2 full-file SHA-256 differs")
    return checked


def verify_reference_sources(archive_path, source, revision):
    prefix = f"llama.cpp-{revision}/"
    directories = ("cmake/", "ggml/", "include/", "src/", "vendor/")
    with ZipFile(archive_path) as archive:
        required = [entry for entry in archive.namelist() if entry.startswith(prefix)
                    and not entry.endswith("/")]
        selected = [(entry, entry.removeprefix(prefix)) for entry in required
                    if entry.removeprefix(prefix) == "CMakeLists.txt"
                    or entry.removeprefix(prefix).startswith(directories)]
        require(any(name == "include/llama.h" for _, name in selected), "pinned archive has no llama.cpp header")
        for entry, name in selected:
            require((source / name).read_bytes() == archive.read(entry),
                    f"materialized llama.cpp build source differs: {name}")
    return len(selected)


def verify_reference(root, lock, archive_path, cache_path, executable):
    expected = lock["llamacpp_source_archive"]
    archive = identity(archive_path)
    require((archive["bytes"], archive["sha256"]) == (expected["archive_bytes"], expected["archive_sha256"]),
            "wrong llama.cpp reference source archive")
    cache = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        entry = re.fullmatch(r"([A-Za-z_0-9]+):[^=]+=(.*)", line)
        if entry:
            cache[entry[1]] = entry[2]
    disabled = ("BUILD_SHARED_LIBS", "LLAMA_CURL", "GGML_CUDA", "GGML_HIP", "GGML_METAL",
                "GGML_VULKAN", "GGML_SYCL", "GGML_OPENCL", "GGML_BLAS")
    require(all(cache.get(name) == "OFF" for name in disabled), "reference cache must select the static CPU build")
    require(Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() == root / "tools/lfm2_moe",
            "reference cache is for a different probe")
    require(executable.resolve() == cache_path.resolve().parent / "Release/candle-lfm2-moe-reference.exe",
            "reference executable is outside the selected CPU build")
    source = Path(cache["LLAMA_SOURCE"]).resolve(strict=True)
    compiler = identity(Path(cache["CMAKE_CXX_COMPILER"]))
    header = identity(source / "include/llama.h")
    require(header["sha256"] == expected["header_sha256"], "wrong llama.cpp reference header")
    checked_files = verify_reference_sources(archive_path, source, expected["revision"])
    return dict(revision=expected["revision"], archive=archive, header=header, cmake_cache=identity(cache_path),
                materialized_source=str(source), cmake_compiler=compiler,
                checked_build_sources=checked_files,
                probe_source=identity(root / "tools/lfm2_moe/llama_probe.cpp"),
                cmake_source=identity(root / "tools/lfm2_moe/CMakeLists.txt"))


def read_bound_json(bound, label):
    path = Path(bound["path"])
    require(path.is_file() and identity(path) == bound, f"{label} changed")
    return load(path)


def verify_reference_build(receipt_path, sources, executable):
    receipt = load(receipt_path)
    require(receipt.get("schema") == REFERENCE_BUILD_SCHEMA, "wrong reference build receipt schema")
    stage = read_bound_json(receipt["build"], "reference link record")
    owner = read_bound_json(receipt["producer"], "reference build producer receipt")
    job = read_bound_json(receipt["job"], "reference build Job receipt")
    require(stage["source"] == sources and stage["executable"] == executable,
            "reference executable or source differs from the owned link")
    build_root = str(Path(sources["cmake_cache"]["path"]).parent)
    target = stage["link_argv"]
    configure = stage["configure_argv"]
    require(target[1:] == ["--build", build_root, "--config", "Release", "--target", REFERENCE_TARGET,
                           "--parallel", "2"]
            and configure[:5] == [target[0], "-S", str(Path(sources["cmake_source"]["path"]).parent),
                                  "-B", build_root]
            and f'-DLLAMA_SOURCE={sources["materialized_source"]}' in configure
            and stage["configure_exit"] == stage["link_exit"] == 0,
            "reference configure or Release link command differs")
    require(owner.get("schema") == "edgesymbio.windows-build-owner.v1"
            and owner.get("status") == "completed" and owner.get("child_exit_code") == 0
            and owner.get("toolchain", {}).get("cl.exe") == stage["compiler"]
            and Path(stage["compiler"]["path"]).name.lower() == "cl.exe"
            and stage["compiler"]["path"] == sources["cmake_compiler"]["path"]
            and stage["compiler"]["sha256"] == sources["cmake_compiler"]["sha256"]
            and stage["sdk"] == "10.0.26100.0",
            "reference build producer or compiler binding differs")
    require(job.get("schema") == "edgesymbio.windows-job-run.v1"
            and job.get("status") == "completed" and job.get("bounded") is True
            and job.get("child_exit_code") == job.get("runner_exit_code") == 0
            and job.get("timed_out") is False and job.get("cleanup_verified") is True,
            "reference build Job exit or cleanup was not proved")
    log = Path(receipt["log"]["path"])
    require(log.is_file() and identity(log) == receipt["log"], "reference link log changed")
    return identity(receipt_path)


def command(root, output, role, case, exe, model, limits, environment):
    basename = f"{role}-{case}"
    prompt = str(output / f"{case}.txt")
    forced = str(output / f"{case}.forced.json")
    probes = str(output / "probe-ids.json")
    if role == "reference_cpu":
        argv = [model, prompt, forced, probes, "--reset-replay"]
    else:
        argv = ["--gguf", model, "--prompt-file", prompt, "--teacher-forced-ids", forced,
                "--logit-probe-ids", probes, "--context", str(limits["context_tokens"]), "--reset-replay"]
    return dict(id=basename, executable=exe["path"], executable_sha256=exe["sha256"], executable_bytes=exe["bytes"],
                arguments=argv, working_directory=str(root), environment=environment,
                timeout_seconds=limits["child_seconds"], max_job_memory_bytes=limits["job_bytes"],
                combined_log=str(output / f"{basename}.log"), evidence=str(output / f"{basename}.job.json"))


def commands(root, output, packet):
    return [command(root, output, role, case, packet["binaries"][role], packet["model"]["path"],
                    packet["limits"], packet["environment"])
            for case in packet["cases"] for role in ORDER]


def run_inspector(binary, model, root, environment, args):
    result = subprocess.run([binary["path"], "--gguf", model["path"], *args], cwd=root,
                            capture_output=True, check=False, timeout=30, env=os.environ | environment)
    require(result.returncode == 0, f"model-free Q2 inspection failed: {result.stderr[-2000:].decode(errors='replace')}")
    return json.loads(result.stdout)


def capture_source_inventory(root, head):
    manifest = root / "docs/lfm2-moe/MOD_MANIFEST.md"
    paths = re.findall(r"^- \x60([^\x60]+)\x60$", manifest.read_text(encoding="utf-8"), re.M)
    return source_inventory(root, head, paths)


def prepare(root, args):
    profile = load_profile(root, args.profile_lock)
    output = args.output.resolve()
    require(not output.exists(), "packet output must be fresh")
    model = verify_model(args.model, profile["model"])
    source_lock_path = root / "docs/lfm2-moe/source-lock.json"
    lock = load(source_lock_path)
    source_binding = verify_reference(root, lock, args.reference_archive, args.reference_build_cache, args.reference_binary)
    binaries = {role: identity(path) for role, path in (
        ("candle_cpu", args.candle_binary), ("reference_cpu", args.reference_binary))}
    build_receipt = verify_reference_build(args.reference_build_receipt, source_binding, binaries["reference_cpu"])
    environment = ENVIRONMENT
    limits = profile["limits"]
    context = ["--context", str(limits["context_tokens"])]
    inspect = run_inspector(binaries["candle_cpu"], model, root, environment, ["--inspect", *context])
    require(inspect.get("weight_payload_loaded") is False
            and inspect.get("selected_context") == limits["context_tokens"]
            and type(inspect.get("estimated_peak_bytes")) is int
            and model["bytes"] <= inspect["estimated_peak_bytes"] <= limits["job_bytes"],
            "Candle estimate does not cover the QAD-Q2 CPU bounds")
    inputs_path = root / INPUTS
    # Freeze canonical LF bytes even if this authored fixture was materialized as CRLF.
    input_text = inputs_path.read_text(encoding="utf-8")
    require(hashlib.sha256(input_text.encode()).hexdigest() == profile["inputs_sha256"], "wrong frozen Q2 inputs")
    inputs = json.loads(input_text)
    output.mkdir(parents=True)
    (output / "inputs.json").write_bytes(input_text.encode())
    case_files = [identity(output / "inputs.json")]
    tokenizer_records = []
    for name in profile["cases"]:
        case = select_case(inputs, name, lock["native_revision"])
        require(len(case["forced_ids"]) == limits["forced_positions"], "wrong frozen decode length")
        for suffix, text, expected in (("txt", case["rendered"], case["prompt_ids"]),
                                       ("continuation.txt", case["authored_continuation"], case["forced_ids"])):
            path = output / f"{name}.{suffix}"
            path.write_bytes(text.encode())
            case_files.append(identity(path))
            report = run_inspector(binaries["candle_cpu"], model, root, environment,
                                   ["--tokenize-only", "--prompt-file", str(path), *context, "--reset-replay"])
            require(report.get("weight_payload_loaded") is False and report.get("rendered") == text,
                    f"tokenizer-only path did not prove exact text without weights for {path.name}")
            ids = report.get("token_ids", [])
            require((ids if suffix == "txt" else ids[:len(expected)]) == expected,
                    f"actual QAD-Q2 tokenizer does not reproduce {path.name}")
            tokenizer_records.append(report)
        case_files.append(save(output / f"{name}.forced.json", case["forced_ids"]))
    templates = {report.get("chat_template_sha256") for report in tokenizer_records}
    require(len(templates) == 1 and all(isinstance(item, str) and re.fullmatch("[0-9a-f]{64}", item)
                                       for item in templates), "missing or inconsistent actual GGUF template identity")
    case_files.append(save(output / "probe-ids.json", inputs["logit_probe_ids"]))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    inventory = save(output / "source-inventory.json", capture_source_inventory(root, head))
    pinned_native = {item["name"]: item["sha256"] for item in lock["sources"]
                     if item["name"] in ("tokenizer.json", "chat_template.jinja")}
    packet = dict(schema=PACKET_SCHEMA, status="inert-review-required", execution_allowed=False,
                  attempts=1, retries=0, production_runs_performed=0, stop_on_any_failure=True,
                  profile=identity(args.profile_lock), source_commit=head, source_inventory=inventory,
                  source_lock=identity(source_lock_path), build_reference=source_binding,
                  reference_build_receipt=build_receipt,
                  owner_job_runner=identity(root / "scripts/lfm2-vl/run-bounded-oracle.ps1"),
                  model=model, model_metadata=profile["model"], inspection=inspect,
                  tokenizer=dict(observed_gguf_template_sha256=templates.pop(), native_origin=pinned_native,
                                 verification=save(output / "tokenizer.json", tokenizer_records)),
                  binaries=binaries, limits=limits, cases=profile["cases"], case_files=case_files,
                  native_revision=lock["native_revision"], environment=environment, numerics=profile["numerics"])
    packet["children"] = commands(root, output, packet)
    packet["comparisons"] = [dict(case=name, reference=f"reference_cpu-{name}", candidate=f"candle_cpu-{name}")
                             for name in profile["cases"]]
    written = save(output / "packet.json", packet)
    return dict(status=packet["status"], packet=written["path"], sha256=written["sha256"], model_runs=0)


def classify_record(record, child, limits):
    label = child["id"]
    expected_backend = "llama.cpp" if label.startswith("reference_cpu-") else "gguf"
    require(record.get("device") == "cpu" and record.get("context") == limits["context_tokens"]
            and record.get("backend") == expected_backend, f"{label}: wrong runtime backend, device or context")
    timing = record.get("timing")
    require(isinstance(timing, dict) and set(timing) == set(TIMINGS)
            and all(type(value) in (float, int) and math.isfinite(value) and value > 0 for value in timing.values()),
            f"{label}: missing or invalid load/prefill/decode timings")
    replay = record.get("reset_replay")
    require(isinstance(replay, dict) and set(replay) == {"tokens", "probe_top1", "probe_logits"},
            f"{label}: missing actual reset replay")
    return replay, timing


def check_job(child):
    label = child["id"]
    job_path = Path(child["evidence"])
    job = load(job_path)
    bindings = dict(contract="candle-lfm2-vl-bounded-oracle-v1", executable_path=child["executable"],
                    executable_bytes=child["executable_bytes"], executable_sha256=child["executable_sha256"],
                    combined_log_path=child["combined_log"], timeout_seconds=child["timeout_seconds"],
                    max_job_memory_bytes=child["max_job_memory_bytes"], arguments=child["arguments"],
                    working_directory=child["working_directory"], termination_reason="exited")
    require(all(job.get(key) == val for key, val in bindings.items()), f"{label}: Job executable, argv or bound differs")
    require(type(job.get("child_exit_code")) is int and job["child_exit_code"] == 0
            and job.get("error") is None and job.get("arguments_redacted") is False
            and all(job.get(key) is True for key in ("job_assigned", "started_suspended", "assigned_before_resume",
                                                     "resumed", "pid_absent_after_cleanup")),
            f"{label}: Job exit or owned cleanup was not proved")
    for key, maximum in (("elapsed_milliseconds", child["timeout_seconds"] * 1000),
                         ("peak_job_memory_bytes", child["max_job_memory_bytes"])):
        require(type(job.get(key)) is int and 0 < job[key] <= maximum, f"{label}: invalid or excessive {key}")
    log = identity(Path(child["combined_log"]))
    require((log["bytes"], log["sha256"]) == (job.get("combined_log_bytes"), job.get("combined_log_sha256")),
            f"{label}: terminal log differs from Job evidence")
    return read_result(Path(log["path"])), dict(job=identity(job_path), log=log,
                                                elapsed_ms=job["elapsed_milliseconds"],
                                                started_at_utc=job["started_at_utc"], ended_at_utc=job["ended_at_utc"],
                                                peak_job_bytes=job["peak_job_memory_bytes"])


def verify_packet_inputs(root, packet_path, packet_sha256):
    require(digest(packet_path) == packet_sha256, "packet SHA-256 differs from the reviewed value")
    packet = load(packet_path)
    require(packet.get("schema") == PACKET_SCHEMA and packet.get("execution_allowed") is False,
            "wrong inert QAD-Q2 CPU packet")
    output = packet_path.resolve().parent
    profile_path = Path(packet["profile"]["path"])
    require(packet["profile"] == identity(profile_path), "selected Q2 profile changed")
    profile = load_profile(root, profile_path)
    for key in ("limits", "cases", "numerics"):
        require(packet[key] == profile[key], f"packet {key} differs from the selected Q2 profile")
    require(packet["environment"] == ENVIRONMENT and set(packet["binaries"]) == set(ORDER)
            and packet["attempts"] == 1 and packet["retries"] == 0
            and packet["production_runs_performed"] == 0 and packet["stop_on_any_failure"] is True,
            "Q2 packet requires the one-shot CPU environment")
    expected_model = profile["model"]
    require(packet["model_metadata"] == expected_model
            and packet["model"]["sha256"] == expected_model["sha256"]
            and packet["model"]["bytes"] == expected_model["bytes"]
            and Path(packet["model"]["path"]).name == expected_model["filename"], "packet model differs from QAD-Q2 pin")
    require(packet["children"] == commands(root, output, packet) and len(packet["children"]) == profile["limits"]["children"],
            "packet children differ from the four frozen CPU commands")
    inputs_path = output / "inputs.json"
    require(digest(inputs_path) == profile["inputs_sha256"], "packet frozen input hash differs")
    expected_paths = {inputs_path, output / "probe-ids.json"}
    for name in profile["cases"]:
        expected_paths.update(output / f"{name}.{suffix}" for suffix in ("txt", "continuation.txt", "forced.json"))
    require({Path(item["path"]) for item in packet["case_files"]} == expected_paths, "packet case inventory is incomplete")
    for expected in packet["case_files"]:
        require(identity(Path(expected["path"])) == expected, "packet case file changed")
    inputs = load(inputs_path)
    source_lock = root / "docs/lfm2-moe/source-lock.json"
    require(packet["source_lock"] == identity(source_lock), "qualification source lock changed")
    lock = load(source_lock)
    revision = lock["llamacpp_revision"]
    require(packet["build_reference"]["revision"] == revision and packet["native_revision"] == lock["native_revision"],
            "packet reference or native-source revision differs")
    bound_build = packet["reference_build_receipt"]
    build_path = Path(bound_build["path"])
    require(build_path.is_file() and identity(build_path) == bound_build, "packet reference build receipt changed")
    verify_reference_build(build_path, packet["build_reference"], packet["binaries"]["reference_cpu"])
    for bound, path, label in (
        (packet["source_inventory"], output / "source-inventory.json", "source inventory"),
        (packet["tokenizer"]["verification"], output / "tokenizer.json", "tokenizer verification"),
        (packet["owner_job_runner"], root / "scripts/lfm2-vl/run-bounded-oracle.ps1", "owner Job runner"),
    ):
        require(path.is_file() and identity(path) == bound, f"packet {label} changed")
    model = verify_model(Path(packet["model"]["path"]), expected_model)
    require(model == packet["model"], "verified model path differs from the reviewed packet")
    return packet, profile, inputs, lock


def check_inputs_for_launch(root, packet_path, packet_sha256):
    packet, _, _, _ = verify_packet_inputs(root, packet_path, packet_sha256)
    for role, bound in packet["binaries"].items():
        path = Path(bound["path"])
        require(path.is_file() and identity(path) == bound, f"packet {role} executable changed")

    def launch_sources(inventory):
        # Operators can update status and run notes after sealing a packet.
        return {row["path"]: row["sha256"] for row in inventory
                if not (row["path"].startswith("docs/") and row["path"].endswith(".md"))}

    frozen = launch_sources(load(Path(packet["source_inventory"]["path"])))
    try:
        current = launch_sources(capture_source_inventory(root, packet["source_commit"]))
    except subprocess.CalledProcessError as error:
        raise ValueError("could not read live Q2 source inventory from the packet's Git base") from error
    for path in sorted(frozen.keys() | current.keys()):
        require(path in frozen and path in current and frozen[path] == current[path],
                f"packet live source differs: {path}")
    return dict(status="inputs-verified", packet_sha256=packet_sha256, model=packet["model"],
                source_files_verified=len(current), model_runs=0)


def qualify(root, packet_path, packet_sha256, *, arithmetic_only=False):
    packet, profile, inputs, lock = verify_packet_inputs(root, packet_path, packet_sha256)
    expected_model = profile["model"]
    revision = lock["llamacpp_revision"]
    results, receipts = {}, []
    cursor = 0
    cases = profile["cases"]
    if arithmetic_only:
        require(cases == ["arithmetic", "unicode"], "arithmetic must be the first Q2 case")
        cases = cases[:1]
    for name in cases:
        case = select_case(inputs, name, lock["native_revision"])
        records = []
        for _ in ORDER:
            child = packet["children"][cursor]
            cursor += 1
            record, receipt = check_job(child)
            replay, timing = classify_record(record, child, profile["limits"])
            require(sum(timing.values()) <= receipt["elapsed_ms"] / 1000,
                    f"{child['id']}: reported phase timings exceed Job elapsed time")
            if child["id"].startswith("candle_cpu-"):
                require(record.get("quantized_expert_matrices") == expected_model["expert_matrices"]
                        and record.get("packed_expert_bytes") == expected_model["packed_expert_bytes"],
                        f"{child['id']}: retained expert storage differs from the packed directory")
            records.append((record, record | replay))
            receipts.append(dict(id=child["id"], timings=timing, **receipt))
        reference, candidate = records
        first = compare(reference[0], candidate[0], case, inputs["logit_probe_ids"], revision, diagnostics=True)
        reset_metrics = {}
        for label, (original, replay) in zip(ORDER, records):
            replay_stats = compare(original | {"reference_revision": revision}, replay, case, inputs["logit_probe_ids"], revision)
            require(replay_stats["max_absolute_logit_difference"] <= profile["numerics"]["reset_max_absolute"],
                    f"{name}: {label} reset logits diverged ({replay_stats['max_absolute_logit_difference']})")
            reset_metrics[label] = replay_stats["max_absolute_logit_difference"]
        failures = []
        max_absolute = profile["numerics"]["max_absolute"]
        first_absolute = next(((position, delta) for position, delta in enumerate(first.pop("row_max_absolute"))
                               if delta > max_absolute), None)
        if first_absolute is not None or first["rms_logit_difference"] > profile["numerics"]["max_rms"]:
            failures.append(f"Q2 selected logit limits exceeded (max={first['max_absolute_logit_difference']}, "
                            f"rms={first['rms_logit_difference']})")
        if first_absolute is not None:
            position, delta = first_absolute
            phase = "prefill (position 0)" if position == 0 else f"cached decode position {position}"
            failures.append(f"first absolute-limit violation at {phase} (max={delta}, limit={max_absolute})")
        top1_error = first.pop("top1_error")
        if top1_error is not None:
            failures.append(top1_error)
        require(not failures, f"{name}: " + ". ".join(failures))
        results[name] = dict(first, exact_reset=True, reset_max_absolute=reset_metrics)
    spans = [(datetime.fromisoformat(item["started_at_utc"]), datetime.fromisoformat(item["ended_at_utc"]))
             for item in receipts]
    require(all(start.tzinfo and end.tzinfo and start < end for start, end in spans)
            and all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))
            and (spans[-1][1] - spans[0][0]).total_seconds() <= profile["limits"]["wall_seconds"],
            "Q2 Job timestamps violate serial execution or the packet wall budget")
    return dict(status="arithmetic-passed" if arithmetic_only else "passed", packet_sha256=packet_sha256,
                scope="windows-cpu-arithmetic-selected-logits" if arithmetic_only else "windows-cpu-selected-logits",
                model=packet["model"], results=results, jobs=receipts)
