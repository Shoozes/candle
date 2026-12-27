"""One model-free driver or mixed-runtime EOF control for the Windows profiler."""
import argparse
import os
from pathlib import Path
import time

import cupti_worker as c
from intake import require, sha256
import qualify_lts as q
from single_worker import read_pipe


def run(folder, plan_hash):
    raw = (folder / "control.json").read_bytes()
    require(sha256(raw) == plan_hash, "changed control")
    plan = q.json_value(raw)
    mode = plan["mode"]
    require(mode in ("driver", "runtime"), "unknown control")
    exe, dll, lib, blas, lt = (Path(plan[k]) for k in ("exe", "dll", "cupti", "blas", "lt"))
    require([p.name for p in (exe, dll, lib, blas, lt)] ==
            ["cupti_control.exe", "cupti_worker.dll", "cupti64_2026.2.0.dll", "cublas64_13.dll", "cublasLt64_13.dll"],
            "wrong control binaries")
    for p in (exe, dll, lib, blas, lt, Path(__file__).resolve(), Path(c.__file__).resolve(),
              Path(__file__).resolve().with_suffix(".cpp")):
        require(p.is_absolute() and p.resolve(strict=True) == p and str(p) in plan["pins"],
                "unbound control")
    require(all(q.digest(f) == h for f, h in plan["pins"].items()), "changed input")
    trace = folder / c.LOG
    overrides = dict(CUDA_INJECTION64_PATH=str(dll), CANDLE_COPY_LOG=str(trace),
                     CANDLE_COPY_CUPTI=str(lib), CANDLE_COPY_PLAN=plan_hash)
    require(not trace.exists() and not trace.is_symlink() and
            not any(os.getenv(k) for k in (*overrides, "NVTX_INJECTION64_PATH")), "stale profiler")
    gpu = plan["gpu"]
    runner = q.job_runner(plan["runner"])
    worker = q.NativeWorker(runner, gpu, folder)
    env = dict(os.environ, **overrides, CUDA_VISIBLE_DEVICES=gpu,
               PATH=os.pathsep.join([str(lib.parent), str(blas.parent), os.environ["PATH"]]))
    job = dict(plan=plan_hash, command=[str(exe), mode], gpu=gpu, owner=os.getpid(),
               owner_birth=c.w.worker_birth(os.getpid()),
               started=runner.utc_now(), lifetime_s=45, shutdown="EOF, bounded Job close", endpoints=[])
    q.save(folder / "owner.json", job)
    monitor = None
    try:
        with worker:
            free, _ = q.check.gpu_sample(gpu)
            driver, load = q.gpu_info(gpu)
            job.update(free_mib=free, load=load, driver=driver, ram=q.psutil.virtual_memory().available)
            require(free >= q.GPU_MIN and job["ram"] >= q.HOST_MIN and driver == plan["driver"],
                    "model-free admission refused")
            job["launch"] = c.w.clock()
            worker.launch(job["command"], env, time.monotonic() + 45)
            proc = worker.process
            job.update(members=worker.members, requests=[], birth=c.w.worker_birth(proc.pid))
            require(job["birth"] == c.w._birth(worker.members[0]), "changed control PID")
            monitor = q.Monitor(worker, free, {})
            with monitor.observe():
                require(proc.stdin.write(b"G") == 1, "control not started")
                for size in (4, 8388612):
                    start = c.w.clock()
                    require(proc.stdin.write(b"X") == 1, "control request failed")
                    reply = read_pipe(worker.api, proc.stdout, worker.deadline, ack=True)
                    stop = c.w.clock()
                    require(reply in (f"matched {size}\n".encode(), f"matched {size}\r\n".encode()),
                            "wrong transfer")
                    job["requests"].append([size, start, stop])
                loaded = {Path(m.path) for m in q.psutil.Process(proc.pid).memory_maps()}
                require({lib, dll, blas, lt} <= loaded, "unverified control images")
                job["images"] = {str(p): q.digest(p) for p in (lib, dll, blas, lt)}
                require(all(plan["pins"][p] == h for p, h in job["images"].items()), "image changed")
                job["eof"] = c.w.clock()
                require(not worker._close(), "extra output")
                job["closed"] = c.w.clock()
                job["peak"] = runner.query_job_limits(worker.api, worker.job).PeakJobMemoryUsed
    finally:
        job.update(events=worker.events, cleanup=worker.cleanup, ended=runner.utc_now())
        if trace.is_file():
            job["trace"] = q.digest(trace)
        try:
            if monitor and worker.closing is not None:
                job["smi"] = monitor.postflight()
        finally:
            q.save(folder / "job.json", job)
    require(worker.cleanup["exit_code"] == 0 and not worker.cleanup["forced"]
            and job["closed"] - job["eof"] <= worker.exit_grace * c.w.TICKS
            and worker.job is None and proc.pid not in c.w.process_times()
            and job["peak"] <= worker.memory_bytes and job["smi"]["owned_release"]
            and job["smi"]["minimum_free_mib"] >= 2048, "incomplete control cleanup")
    result = c.coverage(c.w._records(trace), plan_sha=plan_hash, pid=proc.pid, birth=job["birth"],
                        runtime=mode == "runtime",
                        gpu=gpu, launch=job["launch"], cleanup=job["closed"],
                        windows=[(a, b) for _, a, b in job["requests"]])
    require(job["trace"] == q.digest(trace) and len(result["requests"]) == 2
            and result["control"]["release"][3] >= job["eof"], "changed capture or early release")
    for (size, _, _), part in zip(job["requests"], result["requests"], strict=True):
        require(all(d["count"] == 1 and d["bytes"] == size for d in part["directions"].values()),
                "control activity differs from transfers")
    q.save(folder / "verified.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    run(args.directory.resolve(strict=True), args.sha256)
