"""Extract and verify a single LFM3 report from an owned Windows Job."""

import argparse
import hashlib
import json
from pathlib import Path

from .compare_probes import check_case, read_object, reject_constant, unique_object, validate_report


def report_from_job(job_path, case, side, *, executable_sha256=None, log_path=None, job_sha256=None):
    job, digest = read_object(job_path)
    if job_sha256 is not None and digest != job_sha256:
        raise ValueError("launcher receipt changed during verification")
    if (
        job["contract"] != "candle-lfm2-vl-bounded-oracle-v1"
        or type(job["child_exit_code"]) is not int
        or job["child_exit_code"] != 0
        or job["termination_reason"] != "exited"
        or job["error"] is not None
        or any(job[field] is not True for field in (
            "job_assigned", "assigned_before_resume", "resumed", "pid_absent_after_cleanup"
        ))
        or executable_sha256 is not None and job["executable_sha256"] != executable_sha256
    ):
        raise ValueError("launcher receipt does not prove successful execution and cleanup")
    receipt_log = Path(job["combined_log_path"]).resolve()
    if log_path is not None and receipt_log != log_path.resolve():
        raise ValueError("launcher reported an unexpected log path")
    log = receipt_log.read_bytes()
    if len(log) != job["combined_log_bytes"] or hashlib.sha256(log).hexdigest() != job["combined_log_sha256"]:
        raise ValueError("combined log differs from launcher receipt")
    candidates = [line for line in log.decode("utf-8-sig").splitlines() if line.lstrip().startswith("{")]
    if len(candidates) != 1:
        raise ValueError(f"expected one JSON report, got {len(candidates)}")
    report = json.loads(candidates[0], object_pairs_hook=unique_object, parse_constant=reject_constant)
    check_case(case)
    validate_report(report, case, side)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--side", choices=("reference", "candidate"), required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = report_from_job(args.job, read_object(args.case)[0], args.side)
        with args.report.open("x", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(report, allow_nan=False) + "\n")
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
