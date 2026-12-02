"""Bind QAD-Q2 CUDA sequencing to a reviewed Windows device and VRAM monitor."""

import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from q2_cuda_sequence import ROOT, q2_cpu, q2_cuda, run_cuda_sequence

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / "q2-cuda-job.ps1"
PREFLIGHT = HERE / "preflight.ps1"
TOOLS = (Path(__file__).resolve(), BRIDGE, PREFLIGHT, HERE / "q2_cuda_sequence.py",
         ROOT / "scripts/lfm3/monitored-job.psm1")
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SCHEMA = "candle.qad-q2.cuda-slot-approval.v1"
require = q2_cpu.require


def utc(value):
    timestamp = datetime.fromisoformat(value)
    require(timestamp.tzinfo is not None and timestamp.utcoffset() == timedelta(0), "CUDA timestamps must use UTC")
    return timestamp


@contextmanager
def device_mutex(uuid):
    """Exclude cooperating Candle owners on this UUID for the whole packet."""
    require(os.name == "nt" and GPU_UUID.fullmatch(uuid), "expected a Windows GPU UUID")
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    api.CreateMutexW.restype = wintypes.HANDLE
    api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.WaitForSingleObject.restype = wintypes.DWORD
    api.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    mutex = api.CreateMutexW(None, False, f"Global\\CandleCudaDevice-{uuid}")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    result = api.WaitForSingleObject(mutex, 0)
    try:
        require(result == 0, "CUDA device lock is occupied, abandoned, or unavailable")
        yield
    finally:
        if result in (0, 0x80):
            api.ReleaseMutex(mutex)
        api.CloseHandle(mutex)


def check_approval(path, digest, packet_sha256, packed_bytes):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, "CUDA slot approval digest changed")
    approval = json.loads(data)
    require(approval.get("schema") == SCHEMA and approval.get("packet_sha256") == packet_sha256
            and approval.get("attempts") == 1 and approval.get("retries") == 0
            and isinstance(approval.get("exclusive_slot"), str) and approval["exclusive_slot"].strip(),
            "CUDA approval must name the selected one-shot packet and its exclusive slot")
    device = approval["device"]
    require(device.get("name") == "NVIDIA GeForce RTX 4090" and GPU_UUID.fullmatch(device["uuid"])
            and re.fullmatch(r"\d+\.\d+", device["driver"]), "CUDA approval device identity differs")
    free, ceiling, tolerance = (approval[field] for field in
                                ("minimum_free_bytes", "ceiling_bytes", "release_tolerance_bytes"))
    require(all(type(number) is int for number in (free, ceiling, tolerance))
            and 0 <= tolerance < packed_bytes <= min(free, ceiling), "CUDA VRAM limits cannot cover the packed experts")
    require(approval["tools"] == {path.name: q2_cpu.digest(path) for path in TOOLS}
            and q2_cpu.identity(Path(approval["nvidia_smi"]["path"])) == approval["nvidia_smi"],
            "CUDA admission, monitor or GPU probe source changed")
    require(isinstance(approval["baseline_clients"], list), "CUDA approval must list its reviewed desktop GPU clients")
    utc(approval["expires_at_utc"])
    return approval


def check_admission(host, sample, approval, limits, timeout, packed_bytes, *, now):
    require(now + timedelta(seconds=timeout) <= utc(approval["expires_at_utc"]),
            "The approved CUDA slot expires before the bounded Job can finish")
    checks = host["admission"]
    available = host["physical_memory"]["available_physical_bytes"]
    headroom = host["committed_memory"]["headroom_bytes"]
    require(host["schema"] == "candle-lfm2-vl-resource-preflight-v1"
            and checks["physical_memory_probe_complete"] is True and checks["commit_probe_complete"] is True
            and checks["model_processes_absent"] is True and checks["llama_processes_absent"] is True
            and type(available) is int and available >= limits["minimum_host_available_bytes"]
            and type(headroom) is int and headroom >= limits["minimum_commit_headroom_bytes"],
            "CUDA host memory or competing model admission refused")
    require(timedelta(0) <= now - utc(host["generated_at_utc"]) <= timedelta(seconds=15)
            and timedelta(0) <= now - utc(sample["observed_at_utc"]) <= timedelta(seconds=10),
            "CUDA admission observations are stale")
    require(sample["free_bytes"] >= approval["minimum_free_bytes"]
            and sample["used_bytes"] + packed_bytes <= approval["ceiling_bytes"] <= sample["total_bytes"],
            "CUDA VRAM admission refused")
    check_clients(sample, approval)


def check_clients(sample, approval):
    require(all(client in approval["baseline_clients"] for client in sample["compute_clients"]),
            "The selected GPU has an unreviewed compute client")


def check_residency(job, before, after, samples, approval, packed_bytes):
    start, end = (utc(job[field]) for field in ("started_at_utc", "ended_at_utc"))
    require(job["pid_absent_after_cleanup"] is True and job["stop_event_enabled"] is True
            and utc(before["observed_at_utc"]) <= start < end <= utc(after["observed_at_utc"])
            and end <= utc(approval["expires_at_utc"]), "CUDA Job cleanup, sampling order or slot expiry differs")
    require(all(type(sample["used_bytes"]) is int and 0 <= sample["used_bytes"] <= approval["ceiling_bytes"]
                for sample in samples), "CUDA device samples exceed the reviewed VRAM ceiling")
    in_job = [sample["used_bytes"] for sample in samples if start <= utc(sample["observed_at_utc"]) <= end]
    require(in_job and max(in_job) - before["used_bytes"] >= packed_bytes,
            "CUDA Job lacks sampled device residency covering the packed allocation")
    check_clients(after, approval)
    require(after["used_bytes"] <= min(approval["ceiling_bytes"], before["used_bytes"] + approval["release_tolerance_bytes"]),
            "CUDA device memory did not return to the approved baseline tolerance")
    return max(in_job)


def write_receipt(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def powershell(script, *args, timeout, request=None, env=None):
    command = ["pwsh.exe", "-NoProfile", "-NonInteractive", "-File", str(script), *args]
    return subprocess.run(command, cwd=ROOT, input=json.dumps(request) if request is not None else "",
                          capture_output=True, text=True, encoding="utf-8", timeout=timeout, env=env)


def read_probe(result):
    require(result.returncode == 0, result.stderr.strip() or "CUDA admission probe failed")
    return json.loads(result.stdout)


def run(packet_path, packet_sha256, approval_path, approval_sha256):
    require(os.name == "nt", "Use the native Windows CUDA qualification host")
    packet, *_ = q2_cuda.verify_packet(ROOT, packet_path, packet_sha256)
    packed = packet["model_metadata"]["packed_expert_bytes"]
    approval = check_approval(approval_path, approval_sha256, packet_sha256, packed)
    require(datetime.now(timezone.utc) < utc(approval["expires_at_utc"]), "The reviewed CUDA slot has expired")
    request = {"device": approval["device"], "nvidia_smi": approval["nvidia_smi"]["path"],
               "packet_sha256": packet_sha256, "ceiling_bytes": approval["ceiling_bytes"]}
    baselines = {}

    def probe():
        return read_probe(powershell(BRIDGE, "-Action", "Probe", timeout=30, request=request))

    def admit(child, _remaining):
        require(check_approval(approval_path, approval_sha256, packet_sha256, packed) == approval,
                "CUDA approval changed before dispatch")
        directory = output / child["id"]
        directory.mkdir()
        host = read_probe(powershell(PREFLIGHT, "-AsJson", timeout=30))
        before = probe()
        write_receipt(directory / "admission.json", {"host": host, "gpu": before, "approval_sha256": approval_sha256})
        check_admission(host, before, approval, packet["limits"], child["timeout_seconds"] + 60, packed,
                        now=datetime.now(timezone.utc))
        baselines[child["id"]] = before

    def launch(child):
        directory = output / child["id"]
        before = baselines[child["id"]]
        job_path = Path(child["evidence"])
        env = os.environ.copy() | child["environment"] | {"CUDA_VISIBLE_DEVICES": approval["device"]["uuid"]}
        job_request = request | {"child": child, "directory": str(directory)}
        result = powershell(BRIDGE, "-Action", "Job", timeout=child["timeout_seconds"] + 60, request=job_request, env=env)
        write_receipt(directory / "monitor-terminal.json", {"exit": result.returncode, "stderr": result.stderr})
        after = probe()
        write_receipt(directory / "postflight.json", after)
        require(result.returncode == 0, result.stderr.strip() or "Monitored CUDA Job failed")
        job = q2_cpu.load(job_path)
        samples_path = directory / "gpu-samples.json"
        peak = check_residency(job, before, after, q2_cpu.load(samples_path), approval, packed)
        write_receipt(directory / "residency.json", {"packet_sha256": packet_sha256, "job": q2_cpu.identity(job_path),
                      "samples": q2_cpu.identity(samples_path), "sampled_peak_device_used_bytes": peak,
                      "sampled_device_growth_bytes": peak - before["used_bytes"], "device_released": True})

    with device_mutex(approval["device"]["uuid"]):
        require(not os.path.lexists(packet_path.parent / "sequence-attempt.json"),
                "The reviewed CUDA packet has already consumed its attempt")
        output = Path(tempfile.mkdtemp(prefix="windows-owner-", dir=packet_path.parent))
        write_receipt(output / "owner.json", {"packet_sha256": packet_sha256, "approval_sha256": approval_sha256,
                      "exclusive_slot": approval["exclusive_slot"], "device": approval["device"]})
        terminal = output / "terminal.json"
        try:
            result = run_cuda_sequence(packet, packet_sha256, admit=admit, launch=launch,
                                       grade=lambda case: q2_cuda.grade(ROOT, packet_path, packet_sha256, case))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            write_receipt(terminal, {"status": "failed", "packet_sha256": packet_sha256, "error": str(error)})
            raise
        write_receipt(terminal, result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.packet.resolve(), args.packet_sha256, args.approval.resolve(), args.approval_sha256)))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
