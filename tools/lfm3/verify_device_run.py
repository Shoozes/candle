"""Verify an owned single-w3 CUDA run against the retained Candle CPU trace."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from .compare_probes import check_case, compare, read_object, validate_report
from .extract_bounded_report import report_from_job
from .ternary.contract import identity, write_json
from .verify_bundle_run import check_worker_admission
from .verify_cpu_handoff import bound_object, require_launch_paths


PLAN = "candle.lfm3.device-run-plan.v1"
OBSERVATIONS = "candle.lfm3.device-run-observations.v1"
RESIDENCY = {"packed_tensor_count": 1, "packed_weight_bytes": 3440640,
             "dense_tensor_count": 285, "dense_weight_bytes": 6852291584,
             "shared_embedding_head": True}


def baseline(handoff_path, handoff_sha):
    handoff = bound_object(handoff_path, handoff_sha)
    if (handoff["schema"] != "candle.lfm3.single-w3-cpu-handoff.v1" or handoff["status"] != "cpu-baseline-bound"
            or handoff["packed_role"] != "model.layers.0.feed_forward.w3.weight"
            or handoff["tied_role"] != "model.embed_tokens.weight"):
        raise ValueError("expected the verified single-w3 CPU handoff")
    case_record, cpu = handoff["case"], handoff["cpu_baseline"]
    case = bound_object(Path(case_record["path"]), case_record["sha256"])
    report = bound_object(Path(cpu["path"]), cpu["sha256"])
    check_case(case)
    if (case["candidate"] != {"device": "cpu", "chunk": 4} or case["reference"]["device"] != "cpu"
            or len(case["tokens"]) != 5 or len(case["probes"]) != 8 or case["max_abs"] != 0.001):
        raise ValueError("CPU handoff must bind the four-prefill and one-decode trace at 0.001")
    validate_report(report, case, "candidate")
    check_packed_report(report, "cpu", require_placement=False)
    return handoff, case, report


def device_case(cpu_case, ordinal):
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("CUDA ordinal must be a nonnegative integer")
    reference = cpu_case["candidate"]
    return {**cpu_case, "reference": dict(reference), "candidate": {**reference, "device": f"cuda:{ordinal}"}}


def check_packed_report(report, device, *, require_placement=True):
    if require_placement and report.get("packed_device") != device:
        raise ValueError(f"packed projection must report placement on {device}")
    if report.get("cache_check_passed") is not True:
        raise ValueError("expected successful cache refusal, reset and replay")
    for field, expected in RESIDENCY.items():
        value = report.get(field)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"packed and tied residency differs: {field}")


def verified_file(record):
    path = Path(record["path"])
    if not path.is_absolute() or identity(path) != {"bytes": record["bytes"], "sha256": record["sha256"]}:
        raise ValueError(f"planned file identity differs: {path}")
    return path


def positive_int(record, field):
    value = record[field]
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected a positive integer for {field}")
    return value


def timestamp(value):
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None:
        raise ValueError("observation and Job timestamps require a UTC offset")
    return instant


def gguf_cpu_arguments(run, case, reference):
    cpu_plan_path = verified_file(run["plan"])
    cpu_plan = bound_object(cpu_plan_path, run["plan"]["sha256"])
    parity_path = verified_file(run["parity"])
    parity = bound_object(parity_path, run["parity"]["sha256"])
    job, log = verified_file(run["job"]), verified_file(run["log"])
    package = cpu_plan["gguf_package"]
    arguments = cpu_plan["arguments"]
    case_record = cpu_plan["case"]
    expected_arguments = ["--real-gguf", package["path"], "--gguf-manifest-sha256", package["manifest_sha256"],
                          "--tokens", ",".join(map(str, case["tokens"])),
                          "--probes", ",".join(map(str, case["probes"])),
                          "--context", str(case["context"]), "--chunk", str(case["candidate"]["chunk"]), "--check-cache"]
    if arguments != expected_arguments:
        raise ValueError("expected the unchanged GGUF CPU command for the frozen case")
    if (parity["schema"] != "candle.lfm3.bundle-cpu-verification.v1"
            or parity["status"] != "bundle-cpu-parity-verified" or parity["job_cleanup_verified"] is not True
            or parity["plan_sha256"] != run["plan"]["sha256"] or parity["case"] != case_record
            or parity["executable"] != cpu_plan["executable"] or parity["job_sha256"] != run["job"]["sha256"]
            or parity["log_sha256"] != run["log"]["sha256"]
            or parity["gguf_package"]["manifest_sha256"] != package["manifest_sha256"]
            or parity["gguf_package"]["path"] != package["path"]
            or case != bound_object(Path(case_record["path"]), case_record["sha256"])):
        raise ValueError("CUDA plan does not bind the verified GGUF CPU Job and package")
    cpu_terminal = bound_object(job, run["job"]["sha256"])
    if (cpu_terminal["arguments_redacted"] is not False or cpu_terminal["arguments"] != arguments
            or cpu_terminal["concurrency_scope"] != "Executable"):
        raise ValueError("retained CPU Job command differs from the frozen GGUF CPU plan")
    report = report_from_job(job, case, "candidate", executable_sha256=cpu_plan["executable"]["sha256"],
                             log_path=log, job_sha256=run["job"]["sha256"])
    if report != reference:
        raise ValueError("CUDA reference differs from the verified GGUF CPU report")
    return arguments, package


def check_gguf_admission(directory, observations, plan_sha, started, maximum_age):
    preflight = observations["preflight"]
    path = directory / "preflight.json"
    host, host_sha = read_object(path)
    observed = timestamp(preflight["observed_at_utc"])
    gpu_observed = timestamp(preflight["gpu_sampled_at_utc"])
    state = host["admission"]
    available = positive_int(host["physical_memory"], "available_physical_bytes")
    headroom = positive_int(host["committed_memory"], "headroom_bytes")
    if (host_sha != preflight["host_report_sha256"] or host["schema"] != "candle-lfm2-vl-resource-preflight-v1"
            or timestamp(host["generated_at_utc"]) != observed or not observed <= gpu_observed <= started
            or (started - gpu_observed).total_seconds() > maximum_age
            or preflight["available_physical_bytes"] != available or preflight["commit_headroom_bytes"] != headroom
            or any(state.get(key) is not True for key in ("llama_processes_absent", "model_processes_absent",
                   "build_processes_absent", "physical_memory_probe_complete", "commit_probe_complete"))):
        raise ValueError("CUDA observations do not bind the launch-time host and GPU preflight")
    if "worker_admission_sha256" in observations:
        approval = directory.parent / "worker-approval.json"
        binding = check_worker_admission(host, host_sha, started, directory / "worker-admission.json", approval,
                                         observations["worker_approval_sha256"], plan_sha)
        if binding["worker_admission_sha256"] != observations["worker_admission_sha256"]:
            raise ValueError("CUDA worker admission differs from the observed identity")
        return binding
    if (state["status"] != "review" or state.get("quiet_host") is not True
            or state.get("python_processes_absent") is not True or host.get("python_processes") != []):
        raise ValueError("CUDA Job has neither stock admission nor a verified worker exception")
    return {}


def verify(plan_path, plan_sha, job_path, log_path, observations_path):
    plan = bound_object(plan_path, plan_sha)
    if plan["schema"] != PLAN:
        raise ValueError("expected a frozen LFM3 device run plan")
    cpu = plan["cpu_handoff"]
    handoff, case, reference = baseline(Path(cpu["path"]), cpu["sha256"])
    is_gguf = "gguf_cpu_run" in plan
    if is_gguf:
        frozen_args, assets = gguf_cpu_arguments(plan["gguf_cpu_run"], case, reference)
        concurrency_scope = "Executable"
    else:
        packet_record = handoff["packet"]
        packet = bound_object(Path(packet_record["path"]), packet_record["sha256"])
        frozen_args = packet["candidate"]["arguments"]
        assets = handoff["assets"]
        admission = {"path": packet["admission"], **packet["files"][packet["admission"]]}
        require_launch_paths(frozen_args, {"--weights": verified_file(assets["checkpoint"]),
                                          "--config": verified_file(assets["config"]),
                                          "--packed-w3": verified_file(assets["packed_w3"]),
                                          "--real-admission": verified_file(admission)}, "candidate")
        concurrency_scope = "OwnedJob"

    device = plan["device"]
    case = device_case(case, device["ordinal"])
    label = case["candidate"]["device"]
    if any(not isinstance(device[key], str) or not device[key].strip()
           for key in ("name", "uuid", "driver_version", "runtime_version")):
        raise ValueError("plan must identify the physical GPU, driver, and CUDA runtime")
    executable = verified_file(plan["executable"])
    verified_file(plan["source_receipt"])

    if (not isinstance(frozen_args, list) or any(not isinstance(arg, str) for arg in frozen_args)
            or frozen_args.count("--check-cache") != 1 or "--cuda" in frozen_args or "--verify-real-inputs" in frozen_args):
        raise ValueError("frozen CPU arguments must execute the packed cache checks")
    launch_arguments = [*frozen_args, "--cuda", str(device["ordinal"])]
    if is_gguf and plan.get("arguments") != launch_arguments:
        raise ValueError("CUDA arguments must equal the verified GGUF CPU command plus the selected CUDA ordinal")

    limits = plan["limits"]
    timeout = positive_int(limits, "timeout_seconds")
    host_limit = positive_int(limits, "max_job_memory_bytes")
    reserve = positive_int(limits, "host_reserve_bytes")
    gpu_free = positive_int(limits, "min_gpu_free_bytes")
    gpu_limit = positive_int(limits, "max_gpu_used_bytes")
    max_preflight_age = positive_int(limits, "max_preflight_age_seconds")
    job, job_sha = read_object(job_path)
    started, ended = timestamp(job["started_at_utc"]), timestamp(job["ended_at_utc"])
    workdir = Path(plan["working_directory"])
    if (ended <= started or not workdir.is_absolute() or Path(job["working_directory"]) != workdir
            or job["arguments_redacted"] is not False or job["concurrency_scope"] != concurrency_scope
            or job["arguments"] != launch_arguments
            or Path(job["executable_path"]) != executable or job["executable_bytes"] != plan["executable"]["bytes"]
            or job["timeout_seconds"] != timeout or job["max_job_memory_bytes"] != host_limit
            or positive_int(job, "peak_job_memory_bytes") > host_limit):
        raise ValueError("CUDA Job command, executable, or resource limits differ from the plan")
    candidate = report_from_job(job_path, case, "candidate", executable_sha256=plan["executable"]["sha256"],
                                log_path=log_path, job_sha256=job_sha)
    check_packed_report(candidate, label)

    observations, obs_sha = read_object(observations_path)
    if (observations["schema"] != OBSERVATIONS or observations["plan_sha256"] != plan_sha
            or observations["job_sha256"] != job_sha or observations["pid"] != positive_int(job, "pid")
            or observations["device"] != device):
        raise ValueError("resource observations do not match the selected device and CUDA Job")
    preflight = observations["preflight"]
    preflight_age = (started - timestamp(preflight["observed_at_utc"])).total_seconds()
    if not 0 <= preflight_age <= max_preflight_age:
        raise ValueError("host and GPU preflight falls outside the approved time window")
    if (positive_int(preflight, "available_physical_bytes") < host_limit + reserve
            or positive_int(preflight, "commit_headroom_bytes") < host_limit + reserve
            or positive_int(preflight, "gpu_free_bytes") < gpu_free):
        raise ValueError("host and GPU observations do not meet the approved admission limits")
    worker_binding = (check_gguf_admission(observations_path.parent, observations, plan_sha, started, max_preflight_age)
                      if is_gguf else {})
    samples = observations["device_memory_samples"]
    if not isinstance(samples, list) or not samples or any(
            not started <= timestamp(sample["observed_at_utc"]) <= ended for sample in samples):
        raise ValueError("CUDA run requires device memory samples during the Job lifetime")
    peak = max(positive_int(sample, "used_bytes") for sample in samples)
    if peak > gpu_limit:
        raise ValueError("sampled device-wide VRAM usage exceeds the approved limit")
    comparison = compare(reference, candidate, case)
    return {"schema": "candle.lfm3.device-run-verification.v1", "status": "cuda-parity-verified",
            "plan_sha256": plan_sha, "cpu_handoff_sha256": cpu["sha256"],
            "cpu_baseline": handoff["cpu_baseline"], "source_receipt": plan["source_receipt"],
            "executable": plan["executable"], "assets": assets, "device": device,
            "case": case, "comparison": comparison, "residency": {**RESIDENCY, "packed_device": label},
            "job_sha256": job_sha, "log_sha256": job["combined_log_sha256"], "observations_sha256": obs_sha,
            "peak_job_memory_bytes": job["peak_job_memory_bytes"], "device_samples": len(samples),
            "sampled_peak_device_used_bytes": peak, "cache_check_passed": True, "job_cleanup_verified": True,
            **worker_binding}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    case = commands.add_parser("case", help="derive a comparison case from the sealed CPU baseline")
    case.add_argument("--cpu-handoff", type=Path, required=True)
    case.add_argument("--cpu-handoff-sha256", required=True)
    case.add_argument("--cuda-ordinal", type=int, required=True)
    run = commands.add_parser("verify", help="verify an existing CUDA Job; this command starts no workloads")
    for name in ("plan", "job", "log", "observations"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--plan-sha256", required=True)
    for command in (case, run):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "case":
            _, cpu_case, _ = baseline(args.cpu_handoff, args.cpu_handoff_sha256)
            result = device_case(cpu_case, args.cuda_ordinal)
        else:
            result = verify(args.plan, args.plan_sha256, args.job, args.log, args.observations)
        write_json(args.output, result)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"output": str(args.output), **identity(args.output)}))


if __name__ == "__main__":
    main()
