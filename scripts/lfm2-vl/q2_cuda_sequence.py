"""Run the QAD-Q2 CUDA cases in order through an approved Windows Job owner."""

import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/lfm2_moe"))
import q2_cpu
import q2_cuda


def run_cuda_packet(packet_path, packet_sha256, *, admit, launch):
    """Verify the exact packet and use its real parity grader for both cases.

    The owner supplies a fresh approval, resource and slot check at each
    dispatch via admit, plus a synchronous bounded Job with VRAM observation
    via launch. This module does not grant approval or acquire the GPU slot.
    """
    path = Path(packet_path).resolve(strict=True)
    packet, *_ = q2_cuda.verify_packet(ROOT, path, packet_sha256)
    return run_cuda_sequence(
        packet, packet_sha256, admit=admit, launch=launch,
        grade=lambda case: q2_cuda.grade(ROOT, path, packet_sha256, case),
    )


def run_cuda_sequence(packet, packet_sha256, *, admit, launch, grade, monotonic=time.monotonic):
    """Schedule an inert, already verified packet. Admission raises on refusal."""
    require = q2_cpu.require
    require(isinstance(packet_sha256, str) and re.fullmatch(r"[a-f0-9]{64}", packet_sha256),
            "expected the reviewed SHA-256 of the CUDA packet")
    require(packet.get("execution_allowed") is False and packet.get("attempts") == 1
            and packet.get("retries") == 0 and packet.get("production_runs_performed") == 0
            and packet.get("stop_on_any_failure") is True, "expected an inert one-attempt CUDA packet")
    cases = q2_cuda.CPU_CASES
    children = packet["children"]
    limits = packet["limits"]
    wall = limits["wall_seconds"]
    require([child["id"] for child in children] == [f"candle_cuda-{case}" for case in cases]
            and limits["children"] == len(cases), "CUDA sequence must dispatch arithmetic then Unicode")
    require(type(wall) is int and wall > 0
            and all(type(c["timeout_seconds"]) is int and 0 < c["timeout_seconds"] <= wall for c in children),
            "CUDA sequence or child deadline is invalid")
    output = Path(children[0]["evidence"]).parent.resolve(strict=True)
    outputs = [(Path(child["evidence"]), Path(child["combined_log"]), output / f"{case}-grade.json")
               for case, child in zip(cases, children, strict=True)]
    marker = output / "sequence-attempt.json"
    paths = [marker, *(path for group in outputs for path in group)]
    require(len(set(paths)) == len(paths) and all(path.parent == output for path in paths),
            "CUDA attempt outputs must be distinct paths in one directory")
    _require_fresh(paths)

    deadline = monotonic() + wall
    grades = {}
    for index, (case, child) in enumerate(zip(cases, children, strict=True)):
        remaining = deadline - monotonic()
        require(remaining >= child["timeout_seconds"], f"{case} cannot fit in the CUDA sequence deadline")
        require(admit(child, remaining) is None, f"{case} admission refused")
        _require_fresh(paths if index == 0 else outputs[index])
        if index != 0:
            # Recheck the arithmetic decision after the fresh Unicode admission.
            _, arithmetic_job = q2_cpu.check_job(children[0])
            _check_grade(grades[cases[0]], cases[0], packet_sha256, arithmetic_job, outputs[0][2])
        require(deadline - monotonic() >= child["timeout_seconds"], f"{case} admission exhausted the deadline")
        if index == 0:
            with marker.open("x", encoding="utf-8", newline="\n") as receipt:
                json.dump({"packet_sha256": packet_sha256, "first_child": child["id"], "retries": 0}, receipt)
                receipt.write("\n")
        launch(child)
        _, job = q2_cpu.check_job(child)
        if index == 0:
            _require_fresh(outputs[1])
        report = grade(case)
        _check_grade(report, case, packet_sha256, job, outputs[index][2])
        require(monotonic() <= deadline, f"{case} grade exceeded the CUDA sequence deadline")
        grades[case] = report
    return {"status": "passed", "packet_sha256": packet_sha256, "grades": grades}


def _require_fresh(paths):
    for path in paths:
        q2_cpu.require(not os.path.lexists(path), f"CUDA attempt output already exists: {path.name}")


def _check_grade(report, case, packet_sha256, job, path):
    require = q2_cpu.require
    require(isinstance(report, dict) and report.get("status") == "passed" and report.get("case") == case
            and report.get("packet_sha256") == packet_sha256 and report.get("job") == job,
            f"{case} grade did not pass for the selected packet and Job")
    bound = report.get("grade_receipt")
    require(path.is_file() and not path.is_symlink() and bound == q2_cpu.identity(path),
            f"{case} grade receipt does not match the attempted output")
    require(q2_cpu.load(path) == {key: value for key, value in report.items() if key != "grade_receipt"},
            f"{case} grade receipt contents changed")
