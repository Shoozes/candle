"""Check the sealed GGUF launch inputs without starting a model or querying CUDA."""

import argparse
import json
from pathlib import Path

from .ternary.contract import identity
from .verify_cpu_handoff import bound_object
from .verify_device_run import PLAN, baseline, gguf_cpu_arguments, positive_int, verified_file


def prepare(plan_path, plan_sha, cuda_runtime):
    plan = bound_object(plan_path, plan_sha)
    if plan["schema"] != PLAN or "gguf_cpu_run" not in plan:
        raise ValueError("expected a frozen GGUF CUDA plan")
    root = Path(__file__).resolve().parents[2]
    for field, path in (
        ("launcher", root / "scripts/lfm2-vl/run-bounded-oracle.ps1"),
        ("verifier", root / "tools/lfm3/verify_device_run.py"),
    ):
        if verified_file(plan[field]) != path:
            raise ValueError(f"plan must select the {field} from this checkout")
    verified_file(plan["executable"])
    verified_file(plan["source_receipt"])
    if identity(cuda_runtime)["sha256"] != plan["cuda_runtime_sha256"]:
        raise ValueError("CUDA runtime DLL identity differs")

    device = plan["device"]
    if (type(device["ordinal"]) is not int or device["ordinal"] != 0
            or not isinstance(device["uuid"], str) or not device["uuid"].startswith("GPU-")
            or any(not isinstance(device[key], str) or not device[key].strip()
                   for key in ("name", "driver_version", "runtime_version"))):
        raise ValueError("expected a physical GPU mapped to ordinal 0 by UUID")
    limits = plan["limits"]
    cap = positive_int(limits, "max_job_memory_bytes")
    reserve = positive_int(limits, "host_reserve_bytes")
    if (not 128 * 1024**2 <= cap <= 256 * 1024**3 or cap + reserve >= 2**63
            or positive_int(limits, "timeout_seconds") > 7200):
        raise ValueError("plan memory or time limits exceed the bounded launcher range")
    for key in ("min_gpu_free_bytes", "max_gpu_used_bytes", "max_preflight_age_seconds"):
        if positive_int(limits, key) >= 2**63:
            raise ValueError(f"plan limit exceeds the supported integer range: {key}")
    workdir = Path(plan["working_directory"])
    if not workdir.is_absolute() or not workdir.is_dir():
        raise ValueError("plan working directory must be an existing absolute directory")

    handoff = plan["cpu_handoff"]
    _, case, reference = baseline(Path(handoff["path"]), handoff["sha256"])
    cpu_run = plan["gguf_cpu_run"]
    cpu_args, package = gguf_cpu_arguments(cpu_run, case, reference)
    trace_args = ["--tokens", ",".join(map(str, case["tokens"])),
                  "--probes", ",".join(map(str, case["probes"])),
                  "--context", str(case["context"]), "--chunk", str(case["candidate"]["chunk"]), "--check-cache"]
    if not isinstance(cpu_args, list) or cpu_args[4:] != trace_args:
        raise ValueError("expected the unchanged GGUF CPU command for the frozen case")
    job = cpu_run["job"]
    cpu_terminal = bound_object(Path(job["path"]), job["sha256"])
    if (cpu_terminal["arguments_redacted"] is not False or cpu_terminal["arguments"] != cpu_args
            or cpu_terminal["concurrency_scope"] != "Executable"):
        raise ValueError("retained CPU Job command differs from the frozen GGUF CPU plan")
    package_path = Path(package["path"])
    if (not package_path.is_absolute()
            or identity(package_path / "manifest.json")["sha256"] != package["manifest_sha256"]):
        raise ValueError("GGUF package manifest identity differs")
    if plan["arguments"] != [*cpu_args, "--cuda", "0"]:
        raise ValueError("CUDA arguments must equal the verified GGUF CPU command plus --cuda 0")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--cuda-runtime", type=Path, required=True)
    args = parser.parse_args()
    try:
        plan = prepare(args.plan, args.plan_sha256, args.cuda_runtime)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
