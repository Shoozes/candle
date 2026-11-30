"""Bind the single-w3 Windows CPU bundle and verify its owned parity result offline."""

import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from .compare_probes import check_case, compare, read_object, validate_report
from .extract_bounded_report import report_from_job
from .ternary import real_gguf
from .ternary.contract import check_bound, identity, write_json
from .ternary.real_bundle import ADMISSION, ASSETS, CANDIDATE_SHA256, DENSE
from .verify_cpu_handoff import bound_object


ACCOUNTING = ("cache_check_passed", "dense_tensor_count", "dense_weight_bytes",
              "packed_tensor_count", "packed_weight_bytes", "shared_embedding_head")
GGUF_LOADER = "candle-transformers/src/models/lfm3/real/gguf.rs"
GGUF_READER = "candle-core/src/quantized/gguf_file.rs"


def require_file(path, record):
    if not path.is_absolute() or identity(path) != {"bytes": record["bytes"], "sha256": record["sha256"]}:
        raise ValueError(f"planned file identity differs: {path}")
    return path


def check_accounting(report, acceptance):
    for field in ACCOUNTING:
        value, expected = report.get(field), acceptance[field]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"CPU cache or weight accounting differs: {field}")


def bind_checkpoint(plan, root):
    if "gguf_package" in plan:
        record = plan["gguf_package"]
        directory = Path(record["path"])
        selected = record["manifest_sha256"]
        if not directory.is_absolute() or directory.is_symlink():
            raise ValueError("GGUF plan must bind an absolute package directory")
        verified = real_gguf.verify(directory, selected)
        acceptance = plan["acceptance"]
        if (verified["tensor_count"] != acceptance["dense_tensor_count"] + acceptance["packed_tensor_count"]
                or 2 * verified["payloads"][DENSE]["bytes"] != acceptance["dense_weight_bytes"]
                or verified["payloads"][real_gguf.PACKED]["bytes"] != acceptance["packed_weight_bytes"]):
            raise ValueError("GGUF payload and tensor counts differ from the retained CPU accounting")
        return (["--real-gguf", str(directory), "--gguf-manifest-sha256", selected],
                {"gguf_package": {"path": str(directory), **verified}})

    export = plan["export_receipt"]
    bundle = bound_object(require_file(root / "export.json", export), export["sha256"])
    directory = Path(bundle["bundle"])
    members = bundle["files"]
    if (directory != root / "bundle" or directory.is_symlink() or bundle["candidate_sha256"] != CANDIDATE_SHA256
            or set(members) != {ADMISSION, DENSE, *ASSETS.values()}
            or {member.name for member in directory.iterdir()} != set(members)
            or sum(member["bytes"] for member in members.values()) != bundle["artifact_bytes"]):
        raise ValueError("export receipt must bind the exact retained bundle members")
    check_bound(directory, members)
    return ["--real-bundle", str(directory)], {"export_receipt": export, "artifact_bytes": bundle["artifact_bytes"]}


def bind_inputs(plan_path, plan_sha, handoff_path):
    plan = bound_object(plan_path, plan_sha)
    gguf = "gguf_package" in plan
    if gguf == ("export_receipt" in plan):
        raise ValueError("plan must select exactly one checkpoint package")
    handoff = bound_object(handoff_path, plan["cpu_handoff_sha256"])
    if (handoff["schema"] != "candle.lfm3.single-w3-cpu-handoff.v1"
            or handoff["status"] != "cpu-baseline-bound" or handoff["cpu_baseline"] != plan["reference"]):
        raise ValueError("plan does not bind the retained Candle CPU handoff")
    record = plan["case"]
    case = bound_object(require_file(Path(record["path"]), record), record["sha256"])
    original = handoff["case"]
    cpu_case = bound_object(Path(original["path"]), original["sha256"])
    check_case(case)
    cpu = {"device": "cpu", "chunk": 4}
    if (case != {**cpu_case, "reference": cpu_case["candidate"]} or case["reference"] != cpu
            or case["candidate"] != cpu or len(case["tokens"]) != 5 or len(case["probes"]) != 8
            or case["max_abs"] != 0.001):
        raise ValueError("expected the frozen four-prefill and one-decode CPU case")
    reference = bound_object(Path(plan["reference"]["path"]), plan["reference"]["sha256"])
    validate_report(reference, case, "reference")
    acceptance = plan["acceptance"]
    if (set(acceptance) != set(ACCOUNTING) or acceptance["cache_check_passed"] is not True
            or acceptance["shared_embedding_head"] is not True):
        raise ValueError("plan must require successful reset and one shared output table")
    check_accounting(reference, acceptance)

    root = Path(plan["working_directory"])
    if not root.is_absolute() or root.resolve() != plan_path.resolve().parent:
        raise ValueError("plan must use the retained bundle run directory")
    for name in ("executable", "launcher"):
        require_file(Path(plan[name]["path"]), plan[name])
    source_record = plan["source_receipt"]
    source = bound_object(require_file(root / "source.json", source_record), source_record["sha256"])
    if source["base"] != plan["base"]:
        raise ValueError("native source base differs from the plan")
    snapshot = Path(source["source"])
    files = source["native_files"]
    expected_sources = {"candle-examples/examples/lfm3-text.rs", "candle-transformers/src/models/lfm3/real.rs"}
    if gguf:
        expected_sources.add(GGUF_LOADER)
        gguf_reader = (snapshot / GGUF_READER).read_bytes().replace(b"\r\n", b"\n")
        if sha256(gguf_reader).hexdigest() != source["published_core_gguf_sha256"]:
            raise ValueError("published Candle GGUF reader differs from the native source receipt")
    if set(files) != expected_sources:
        raise ValueError("native receipt must bind the exact bundle loader and example")
    for path, digest in {**files, "Cargo.lock": source["lock"]}.items():
        if identity(snapshot / path)["sha256"] != digest:
            raise ValueError(f"native source receipt differs: {path}")

    prefix, checkpoint = bind_checkpoint(plan, root)
    arguments = [*prefix, "--tokens", ",".join(map(str, case["tokens"])),
                 "--probes", ",".join(map(str, case["probes"])), "--context", str(case["context"]),
                 "--chunk", str(case["candidate"]["chunk"]), "--check-cache"]
    if plan["arguments"] != arguments:
        raise ValueError("planned CPU invocation differs from the bundle-only frozen case")
    return plan, case, reference, {"plan_sha256": plan_sha, "base": plan["base"],
                                  "executable": plan["executable"], "source_receipt": source_record,
                                  **checkpoint,
                                  "case": record, "reference": plan["reference"]}


def time_with_offset(value):
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("Job and host timestamps require a UTC offset")
    return moment


def check_worker_admission(host, host_sha, started, worker_path, approval_path, approval_sha, plan_sha):
    approval = bound_object(approval_path, approval_sha)
    proof, proof_sha = read_object(worker_path)
    admission = host["admission"]
    if (approval["schema"] != "candle.lfm3.cpu-worker-approval.v1"
            or approval["scope"] != "verified-genace-python-only" or approval["plan_sha256"] != plan_sha
            or proof["schema"] != "candle.lfm3.cpu-worker-admission.v1"
            or proof["plan_sha256"] != plan_sha or proof["approval_sha256"] != approval_sha
            or proof["classifier_sha256"] != approval["classifier_sha256"] or proof["preflight_sha256"] != host_sha
            or proof["admitted"] is not True or proof["refusals"] != []
            or admission["status"] != "blocked" or admission.get("quiet_host") is not False
            or admission.get("python_processes_absent") is not False
            or not time_with_offset(host["generated_at_utc"]) <= time_with_offset(proof["verified_at_utc"]) <= started):
        raise ValueError("CPU worker admission does not bind this approval, plan, and preflight")

    census = [(item["pid"], item["parent_pid"], item["path"].casefold(), item["started_at_utc"])
              for item in host["python_processes"] if item["name"].casefold() == "python"]
    verified = [(item["pid"], item["parent_pid"], item["executable"].casefold(), item["started_at_utc"])
                for item in proof["workers"]]
    if (not census or len(census) != len(host["python_processes"]) or len({row[0] for row in census}) != len(census)
            or sorted(census) != sorted(verified)):
        raise ValueError("CPU worker admission does not cover the exact Python census")
    return {"worker_admission_sha256": proof_sha, "worker_approval_sha256": approval_sha}


def verify_result(plan, case, reference, job_path, log_path, host_path, max_preflight_age, *,
                  worker_path=None, approval_path=None, approval_sha=None, plan_sha=None):
    job, job_sha = read_object(job_path)
    executable, limits = plan["executable"], plan["limits"]
    cap, reserve = limits["max_job_memory_bytes"], limits["host_reserve_bytes"]
    if type(cap) is not int or cap <= 0 or type(reserve) is not int or reserve < 0:
        raise ValueError("CPU plan requires a positive integer Job cap and nonnegative integer host reserve in bytes")
    peak = job["peak_job_memory_bytes"]
    started = time_with_offset(job["started_at_utc"])
    if (job["arguments_redacted"] is not False or job["arguments"] != plan["arguments"]
            or Path(job["working_directory"]) != Path(plan["working_directory"])
            or Path(job["executable_path"]) != Path(executable["path"]) or job["executable_bytes"] != executable["bytes"]
            or job["timeout_seconds"] != limits["timeout_seconds"] or job["max_job_memory_bytes"] != cap
            or job["concurrency_scope"] != limits["concurrency_scope"] or type(peak) is not int or not 0 < peak <= cap
            or time_with_offset(job["ended_at_utc"]) <= started):
        raise ValueError("CPU Job command, executable or limits differ from the plan")
    host, host_sha = read_object(host_path)
    available = host["physical_memory"]["available_physical_bytes"]
    headroom = host["committed_memory"]["headroom_bytes"]
    if any(type(value) is not int or value < 0 for value in (available, headroom)):
        raise ValueError("host memory counters must be nonnegative integer byte counts")
    floor = cap + reserve
    age = (started - time_with_offset(host["generated_at_utc"])).total_seconds()
    if max_preflight_age <= 0 or not 0 <= age <= max_preflight_age:
        raise ValueError("CPU preflight falls outside the approved time window")
    admission = host["admission"]
    if (host["schema"] != "candle-lfm2-vl-resource-preflight-v1"
            or any(admission[field] is not True for field in ("llama_processes_absent", "model_processes_absent",
                   "build_processes_absent", "physical_memory_probe_complete", "commit_probe_complete"))
            or available < floor or headroom < floor):
        raise ValueError("host report does not prove the CPU resource envelope")
    worker_binding = {}
    if any(item is not None for item in (worker_path, approval_path, approval_sha)):
        if not all((worker_path, approval_path, approval_sha, plan_sha)):
            raise ValueError("CPU worker admission requires the approval file and its digest")
        worker_binding = check_worker_admission(host, host_sha, started, worker_path, approval_path,
                                                approval_sha, plan_sha)
    elif (admission["status"] != "review" or admission.get("quiet_host") is not True
          or admission.get("python_processes_absent") is not True or host.get("python_processes") != []):
        raise ValueError("CPU preflight does not prove stock quiet-host admission")
    candidate = report_from_job(job_path, case, "candidate", executable_sha256=executable["sha256"],
                                log_path=log_path, job_sha256=job_sha)
    check_accounting(candidate, plan["acceptance"])
    return {"status": "bundle-cpu-parity-verified", "comparison": compare(reference, candidate, case),
            "accounting": {field: candidate[field] for field in ACCOUNTING}, "job_sha256": job_sha,
            "log_sha256": job["combined_log_sha256"], "preflight_sha256": host_sha,
            "max_preflight_age_seconds": max_preflight_age, "preflight_age_seconds": age,
            "preflight_status": admission["status"], "peak_job_memory_bytes": peak, "job_cleanup_verified": True,
            **worker_binding}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("bind", help="rehash retained inputs without starting a model")
    verify = actions.add_parser("verify", help="verify an existing owned CPU Job")
    for action in (inspect, verify):
        for name in ("plan", "cpu-handoff", "output"):
            action.add_argument(f"--{name}", type=Path, required=True)
        action.add_argument("--plan-sha256", required=True)
    for name in ("job", "log", "preflight"):
        verify.add_argument(f"--{name}", type=Path, required=True)
    verify.add_argument("--max-preflight-age-seconds", type=int, required=True)
    verify.add_argument("--worker-admission", type=Path)
    verify.add_argument("--worker-approval", type=Path)
    verify.add_argument("--worker-approval-sha256")
    args = parser.parse_args()
    try:
        plan, case, reference, result = bind_inputs(args.plan, args.plan_sha256, args.cpu_handoff)
        result.update(schema="candle.lfm3.bundle-cpu-verification.v1", status="bundle-cpu-inputs-bound")
        if args.action == "verify":
            result.update(verify_result(plan, case, reference, args.job, args.log, args.preflight,
                                        args.max_preflight_age_seconds, worker_path=args.worker_admission,
                                        approval_path=args.worker_approval, approval_sha=args.worker_approval_sha256,
                                        plan_sha=args.plan_sha256))
        write_json(args.output, result)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
