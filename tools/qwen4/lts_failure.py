"""Explain an incomplete Windows LTS phase offline. Never deliver or retry a result."""

import argparse
import json
import math
from pathlib import Path

from eval_packet import json_value
from intake import read_bounded, require, sha256
from qualify_lts import PHASES, command
from wddm_timing import release_evidence


def read(path):
    return json_value(read_bounded(path, 4 << 20))


def check_samples(samples, width):
    require(isinstance(samples, list) and samples, "missing samples")
    previous = 0
    for sample in samples:
        require(isinstance(sample, list) and len(sample) == width, "invalid sample")
        stamp, free, *_, pids = sample
        require(type(stamp) in (int, float) and math.isfinite(stamp) and stamp >= previous
                and type(free) is int and free >= 0 and isinstance(pids, list)
                and all(type(pid) is int and pid > 0 for pid in pids), "invalid telemetry")
        previous = stamp


def diagnose(directory, plan_sha):
    directory = directory.resolve(strict=True)
    raw = read_bounded(directory.parent / "plan.json", 4 << 20)
    require(sha256(raw) == plan_sha, "plan changed")
    plan = json_value(raw)
    require(not (directory / "result.json").exists(), "phase already has a result")
    job = read(directory / "job.json")
    phase = job["phase"]
    require(phase in PHASES and job["plan"] == plan_sha
            and job["command"] == plan["argv"] == command(plan)
            and Path(job["output"]) == directory.parent / phase, "wrong phase or command")
    owner = read(directory / "owner.json")
    require(owner["owner_pid"] == job["owner_pid"] and owner["started"] == job["started"]
            and owner.items() <= job.items(), "owner mismatch")
    report = dict(phase=phase, plan=plan_sha, status="incomplete")
    refused = directory / "wddm-refused.json"
    if (directory / "admission-refused.json").exists() or refused.exists():
        require("launched" not in job and "members" not in job and not job["traces"]
                and job["events"] == ["claimed", "released"] and job["cleanup"] is None
                and not (directory / "launch.json").exists(), "conflicting launch evidence")
        if refused.exists():
            receipt = read(refused)
            require(receipt["plan"] == plan_sha and receipt["reason"] and
                    not (directory / "admission-refused.json").exists(), "conflicting WDDM refusal")
            return dict(report, reason="wddm_refused", launched=False,
                        witness=receipt["nonce"], detail=receipt["reason"])
        samples = read(directory / "admission-refused.json")
        check_samples(samples, 5)
        return dict(report, reason="admission_refused", launched=False, samples=len(samples),
                    minimum_free_mib=min(s[1] for s in samples),
                    unreviewed_pid_samples=sum(bool(s[-1]) for s in samples))

    launch = read(directory / "launch.json")
    member, = launch["members"]
    pid = member["pid"]
    require(directory.name == phase and owner.items() <= launch.items()
            and launch["launched"] == job["launched"]
            and launch.items() <= job.items() and member["in_job"] is True
            and type(pid) is int and pid > 0 and Path(member["executable_path"]) == Path(plan["exe"]),
            "worker mismatch")
    timing = read(directory / "timing.json" if (directory / "timing.json").exists()
                  else directory / "smi.json")
    samples, count = timing["samples"], timing["count"]
    check_samples(samples, 3)
    require(type(count) is int and 0 < count < len(samples), "missing running or postflight samples")
    require(type(timing["owned_release"]) is bool and timing["after_mib"] == samples[-1][1]
            and timing["minimum_free_mib"] == min(s[1] for s in samples), "inconsistent telemetry")
    cleanup = job["cleanup"]
    limits = plan["thresholds"]
    limit = limits["min_free_mib"]
    require(limit == 2048 and limits["max_cleanup_s"] == 15 and isinstance(timing["reasons"], list),
            "unrecognized guard")
    release = release_evidence(job, timing, plan.get("wddm"))
    if job.get("track_worker_memory") or "worker_memory" in timing or "release" in timing:
        require("worker_memory" in timing, "missing worker memory")
        require(release == timing.get("release"), "inconsistent worker memory evidence")
    running = samples[:count]
    require(all(s[1] >= limit for s in running[:-1]), "samples after reserve violation")
    reason = "incomplete_worker"
    if "running reserve or deadline violated" in timing["reasons"] and cleanup["exit_code"] == 124:
        # Monitor.watch stops on the triggering sample. Later lows cannot explain its stop.
        reason = "vram_reserve" if running[-1][1] < limit else "deadline"
    elif cleanup["exit_code"] == 0 and release["worker_departure_verified"]:
        if not release["device_postflight_recovered"]:
            reason = "device_memory_recovery"
        elif "worker_memory" in timing and not release["worker_vram"]["verified"]:
            reason = "worker_memory_unverified"
    return dict(report, reason=reason, launched=True, pid=pid, exit_code=cleanup["exit_code"],
                job_released=release["job_released"], final_gpu_pid_absent=pid not in samples[-1][-1],
                release=release,
                reserve_mib=limit, running_low_mib=min(s[1] for s in running),
                last_running_mib=running[-1][1], other_gpu_pids=sorted(set(running[-1][-1]) - {pid}),
                first_postflight_mib=samples[count][1], last_postflight_mib=timing["after_mib"],
                gpu_release_verified=timing["owned_release"] is True, monitor_reasons=timing["reasons"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase_directory", type=Path)
    parser.add_argument("plan_sha256")
    args = parser.parse_args()
    try:
        report = diagnose(args.phase_directory, args.plan_sha256)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        parser.error(f"incomplete or inconsistent evidence: {exc}")
    print(json.dumps(report, allow_nan=False))
    return 1  # The original phase failed, even when the diagnostic succeeded.


if __name__ == "__main__":
    raise SystemExit(main())
