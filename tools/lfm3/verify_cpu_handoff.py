"""Bind the completed single-w3 Windows CPU trace for a future device comparison."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from .compare_probes import check_case, compare, read_object
from .extract_bounded_report import report_from_job
from .ternary.contract import canonical, identity, write_json


def bound_object(path, expected_sha):
    obj, digest = read_object(path)
    if digest != expected_sha:
        raise ValueError(f"input digest differs: {path}")
    return obj


def require_launch_paths(arguments, paths, lane):
    for flag, path in paths.items():
        if arguments.count(flag) != 1 or arguments.index(flag) + 1 == len(arguments):
            raise ValueError(f"{lane}: CPU launch is missing a unique {flag}")
        if Path(arguments[arguments.index(flag) + 1]) != path:
            raise ValueError(f"{lane}: CPU launch used a different {flag} path")


def handoff(packet_path, packet_sha, closeout_path, closeout_sha, result_dir):
    packet = bound_object(packet_path, packet_sha)
    closeout = bound_object(closeout_path, closeout_sha)
    if (packet["schema"] != "candle.lfm3.real-w3-cpu-parity.v1"
            or closeout["schema"] != "candle.lfm3.resealed-cpu-parity-closeout.v1"
            or closeout["packet_sha256"] != packet_sha or closeout["source_packet_base"] != packet["base"]
            or closeout["wrapper_exit"] != 0 or closeout["model_jobs"] != 2 or closeout["cuda_runs"] != 0):
        raise ValueError("expected a completed CPU closeout for this frozen single-w3 packet")

    case_path = Path(packet["case"])
    case_record = packet["files"][packet["case"]]
    case = bound_object(case_path, case_record["sha256"])
    check_case(case)
    acceptance = packet["acceptance"]
    if (case["reference"]["device"] != "cpu" or case["candidate"]["device"] != "cpu"
            or case["max_abs"] != acceptance["max_abs_logit"]
            or len(case["tokens"]) != acceptance["top_ids_exact"]
            or len(case["tokens"]) * len(case["probes"]) != acceptance["logits"]):
        raise ValueError("CPU trace differs from frozen packet acceptance")

    admitted = packet["files"][packet["admission"]]
    admission = bound_object(Path(packet["admission"]), admitted["sha256"])
    if admission["schema"] != "candle.lfm3.real-checkpoint-admission.v1":
        raise ValueError("expected the frozen real-checkpoint admission")
    model = admission["candidate"]
    sidecar = packet["files"][packet["packed_w3"]]
    assets = {"checkpoint": (Path(admission["input_paths"]["weights"]), model["source_shard"]),
              "config": (Path(admission["input_paths"]["config"]), model["assets"]["config"]),
              "packed_w3": (Path(packet["packed_w3"]), sidecar)}
    if (model["target"] != {"dense_dtype": "F32", "device": "Windows CPU", "packed_dtype": "PTQ1_0"}
            or sidecar != model["replaced_tensor"]["packed"]
            or model["tied_embedding_output_role"] != "model.embed_tokens.weight"):
        raise ValueError("expected the admitted Windows CPU single packed w3 and tied embedding table")

    reports = {}
    reports_sha = {}
    prior_end = None
    launch_paths = {"--weights": assets["checkpoint"][0], "--config": assets["config"][0],
                    "--packed-w3": assets["packed_w3"][0], "--real-admission": Path(packet["admission"])}
    for side in ("reference", "candidate"):
        job_path = result_dir / f"{side}.job.json"
        report_path = result_dir / f"{side}.report.json"
        expected = closeout["stages"][side]
        job = bound_object(job_path, expected["job_sha256"])
        report = bound_object(report_path, expected["report_sha256"])
        stage = packet[side]
        executable = packet["files"][stage["executable"]]
        began = datetime.fromisoformat(job["started_at_utc"])
        ended = datetime.fromisoformat(job["ended_at_utc"])
        if (not began.tzinfo or not ended.tzinfo or ended <= began or (prior_end and began < prior_end)
                or job["arguments_redacted"] is not False or job["arguments"] != stage["arguments"]
                or Path(job["working_directory"]) != Path(packet["repository"])
                or Path(job["executable_path"]) != Path(stage["executable"])
                or job["executable_bytes"] != executable["bytes"]
                or job["concurrency_scope"] != "OwnedJob" or job["timeout_seconds"] != stage["timeout_seconds"]
                or not 0 < job["peak_job_memory_bytes"] <= job["max_job_memory_bytes"] <= stage["job_bytes"]
                or job["max_job_memory_bytes"] != expected["job_cap_bytes"]
                or job["peak_job_memory_bytes"] != expected["peak_job_bytes"]):
            raise ValueError(f"{side}: Job command, order or resource cap differs from the CPU proof")
        prior_end = ended
        require_launch_paths(job["arguments"], launch_paths, side)
        if side == "reference":
            require_launch_paths(job["arguments"], {"--case": case_path}, side)
        from_log = report_from_job(job_path, case, side, executable_sha256=executable["sha256"],
                                   log_path=result_dir / f"{side}.log")
        if canonical(report) != canonical(from_log) or report.get("cache_check_passed") is not True:
            raise ValueError(f"{side}: report does not match the Job log and reset result")
        reports[side] = report
        reports_sha[f"{side}_sha256"] = expected["report_sha256"]

    storage = admission["storage_bytes"]
    residency = {"packed_tensor_count": 1, "packed_weight_bytes": sidecar["bytes"],
                 "dense_tensor_count": len(model["tensors"]) - 1,
                 "dense_weight_bytes": storage["mixed_f32_dense_weight_bytes"], "shared_embedding_head": True}
    if (reports["reference"].get("packed_w3") != {**sidecar, "admission_sha256": admitted["sha256"]}
            or any(reports["candidate"].get(key) != value for key, value in residency.items())):
        raise ValueError("CPU reports differ from the admitted packed and tied residency")
    comparison = {**compare(reports["reference"], reports["candidate"], case), **reports_sha,
                  "case_sha256": case_record["sha256"]}
    if comparison != closeout["comparison"]:
        raise ValueError("CPU closeout comparison differs from the verified reports")

    for path, expected in assets.values():
        if identity(path) != expected:
            raise ValueError(f"admitted input changed: {path}")
    return {"schema": "candle.lfm3.single-w3-cpu-handoff.v1", "status": "cpu-baseline-bound",
            "packet": {"path": str(packet_path.resolve()), "sha256": packet_sha, "base": packet["base"]},
            "cpu_closeout": {"path": str(closeout_path.resolve()), "sha256": closeout_sha},
            "case": {"path": str(case_path), **case_record}, "comparison": comparison,
            "cpu_baseline": {"path": str((result_dir / "candidate.report.json").resolve()),
                             "sha256": reports_sha["candidate_sha256"]},
            "assets": {name: {"path": str(path), **record} for name, (path, record) in assets.items()},
            "packed_role": model["replaced_tensor"]["role"], "tied_role": model["tied_embedding_output_role"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "cpu-closeout", "cpu-result-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--cpu-closeout-sha256", required=True)
    args = parser.parse_args()
    try:
        result = handoff(args.packet, args.packet_sha256, args.cpu_closeout, args.cpu_closeout_sha256, args.cpu_result_dir)
        write_json(args.output, result)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({"status": result["status"], "output": identity(args.output)}))


if __name__ == "__main__":
    main()
