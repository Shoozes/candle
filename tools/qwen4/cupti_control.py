"""One model-free Windows driver, mixed-runtime or timed copy control."""
import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import time

import cupti_worker as c
from intake import require, sha256
import qualify_lts as q
from single_worker import read_pipe


# Same bounded, serialized schedule as the timed branch in cupti_control.cpp.
SCHEDULE = (((8 << 20) + 4, 1), ((256 << 10) + 4, 4096))


def _markers(raw, identity, index, window, size, pairs):
    """Bind an intact, ordered marker reply before sending the next request."""
    require(raw.endswith(b"\n") and raw.count(b"\n") == 1, "incomplete marker reply")
    plan, pid, born, slot, length, rows = q.json_value(raw)
    require((plan, pid, born, slot, length) == (*identity, index, size)
            and all(type(n) is int for n in (pid, born, slot, length))
            and type(rows) is list and len(rows) == 2 * pairs, "wrong worker, request or marker count")
    previous, stop = window
    for pos, row in enumerate(rows):
        seq, direction, lo, issued, returned, hi, ms = row
        require(all(type(t) is int for t in row[:-1]) and (seq, direction) == (pos // 2, 1 + pos % 2)
                and previous <= lo <= issued <= returned <= hi <= stop and lo < hi
                and type(ms) in (int, float) and math.isfinite(ms) and ms > 0, "invalid device markers")
        previous = hi
    return rows


def _compare(rows, calls, device, size):
    """Compare each isolated CUDA activity with the enclosing pair of stream events."""
    shortest_margin = None
    for (_, direction, lo, issued, returned, hi, ms), call in zip(rows, calls, strict=True):
        gpu = device[call[1]]
        begin, end = gpu[10:12]
        margin = ms * 1_000_000 - (end - begin)
        require(gpu[6] == direction and gpu[5] == size and gpu[9] == 1 and gpu[13] == 2
                and issued <= call[6] <= call[7] <= returned
                and issued * c.NS <= begin < end <= hi * c.NS and margin >= 0
                and ms * 1_000_000 <= (hi - lo) * c.NS,
                "copy outside independent CUDA markers")
        shortest_margin = margin if shortest_margin is None else min(shortest_margin, margin)
    return dict(matched=len(rows), event_ms=math.fsum(row[-1] for row in rows),
                minimum_margin_ns=shortest_margin)


def _windows(folder, plan, job, result, member):
    """Keep Windows execution evidence independent from CUDA timing and queue activity."""
    w = c.w
    pid = member["pid"]
    counters, trace = folder / "counters.jsonl", folder / "dxg.jsonl"
    stats, marks, _, clocks = w._read_counters(counters, plan, q.digest(folder / "owner.json"),
                                               (pid, job["birth"]), job["free_mib"])
    head, ready, launch, assigned, *requests, cleanup, released, end = marks
    require([m["event"] for m in marks] == ["start", "ready", "launch", "assigned",
            "request", "validated", "request", "validated", "cleanup", "released", "end"]
            and head["hz"] == w.TICKS and (head["parent"], head["born"]) == (job["owner"], job["owner_birth"])
            and job["smi"]["sampler"] == w.sampler_binding(plan, head["parent"], head["born"])
            and launch["plan"] == job["plan"] and launch["command"] == job["command"]
            and assigned["member"] == member and assigned["born"] == job["birth"]
            and launch["qpc"] <= job["launch"] <= assigned["qpc"] <= result["control"]["open"][-1]
            and job["closed"] <= cleanup["qpc"] and cleanup["job"] == q.digest(folder / "job.json")
            and end["trace"] == q.digest(trace) and not end["errors"] and end["exit"] == 0
            and end["count"] == stats["samples"], "incomplete Windows control lifetime")
    for i, (_, lo, hi) in enumerate(job["requests"]):
        a, b = requests[2*i:2*i+2]
        require(a["index"] == b["index"] == i and a["qpc"] <= lo < hi <= b["qpc"]
                and b["markers"] == job["markers"][i], "unbound marker reply")
    queues, runs = [], []
    execution = w.execution(w._records(trace), head, ready, end, plan["wddm"]["engines"],
                            stats["first"], released["qpc"], pid, clocks=clocks,
                            copy_packets=queues, copy_runs=runs)
    report = _coverage(folder, plan, job, pid, copy_queues=queues, windows_evidence=(stats, execution, runs))
    require(result["executions"] == report["executions"] and result["control"] == report["control"],
            "changed copy records")
    return dict(etw=end["trace"], counters=q.digest(counters), pdh=stats, dxg=execution,
                copy_runs=len(runs), notifications=report["notifications"],
                requests=[r["windows_copy"] for r in report["requests"]], timing_valid=False)


def _coverage(folder, plan, job, pid, **options):
    trace = folder / c.LOG
    result = c.coverage(c.w._records(trace), plan_sha=job["plan"], pid=pid, birth=job["birth"],
                        runtime=plan["mode"] != "driver", gpu=plan["gpu"], launch=job["launch"],
                        cleanup=job["closed"], windows=[(a, b) for _, a, b in job["requests"]], **options)
    require(job["trace"] == q.digest(trace) and len(result["requests"]) == 2
            and result["control"]["release"][3] >= job["eof"], "changed capture or early release")
    return result


def _timed(folder, job, result):
    _, calls, _, device = c._parse(c.w._records(folder / c.LOG), True)
    ordered = iter(sorted(calls.values(), key=lambda row: row[6]))
    for i, ((size, pairs), request, part) in enumerate(zip(SCHEDULE, job["requests"], result["requests"], strict=True)):
        data = (folder / f"markers-{i}.json").read_bytes()
        require(sha256(data) == job["markers"][i] and request[0] == size
                and part["count"] == pairs*2 and part["bytes"] == size*pairs*2, "wrong timed transfers")
        identity = job["plan"], result["owner"]["pid"], job["birth"]
        rows = _markers(data, identity, i, request[1:], size, pairs)
        part["markers"] = _compare(rows, [next(ordered) for _ in rows], device, size)
    require(next(ordered, None) is None and len({r["stream"] for r in result["streams"]}) == 1
            and job["trace"] == q.digest(folder / c.LOG), "extra copies or changed stream")


def run(folder, plan_hash):
    raw = (folder / "control.json").read_bytes()
    require(sha256(raw) == plan_hash, "changed control")
    plan = q.json_value(raw)
    mode = plan["mode"]
    require(mode in ("driver", "runtime", "timed"), "unknown control")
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
    with ExitStack() as stack:
        rec = sampler = None
        if mode == "timed":
            rec = stack.enter_context(c.w.recorder(folder, plan))
            sampler = stack.enter_context(q.nvml_sampler(plan, rec))
        _execute(folder, plan, worker, env, job, (lib, dll, blas, lt), rec, sampler)
    member, = job["members"]
    result = _coverage(folder, plan, job, member["pid"])
    if mode == "timed":
        _timed(folder, job, result)
        q.save(folder / "cuda-markers.json", result)
        result["windows"] = _windows(folder, plan, job, result, member)
    else:
        for (size, _, _), part in zip(job["requests"], result["requests"], strict=True):
            require(all(d["count"] == 1 and d["bytes"] == size for d in part["directions"].values()),
                    "control activity differs from transfers")
    q.save(folder / "verified.json", result)


def _execute(folder, plan, worker, env, job, images, rec, sampler):
    runner, gpu, trace = worker.runner, plan["gpu"], folder / c.LOG
    monitor = None
    try:
        with worker:
            free, _ = sampler.sample() if sampler else q.check.gpu_sample(gpu)
            driver, load = sampler.info() if sampler else q.gpu_info(gpu)
            job.update(free_mib=free, load=load, driver=driver, ram=q.psutil.virtual_memory().available)
            require(free >= q.GPU_MIN and job["ram"] >= q.HOST_MIN and driver == plan["driver"],
                    "model-free admission refused")
            if rec:
                limits = runner.query_job_limits(worker.api, worker.job)
                require(limits.JobMemoryLimit == worker.memory_bytes == 20 << 30
                        and limits.BasicLimitInformation.ActiveProcessLimit == 1
                        and limits.BasicLimitInformation.LimitFlags & runner.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                        "wrong control Job")
                job.update(memory_limit=limits.JobMemoryLimit, max_processes=1)
                rec.mark("launch", plan=job["plan"], command=job["command"])
            job["launch"] = c.w.clock()
            worker.launch(job["command"], env, time.monotonic() + 45)
            proc = worker.process
            job.update(members=worker.members, requests=[], birth=c.w.worker_birth(proc.pid))
            require(job["birth"] == c.w._birth(worker.members[0]), "changed control PID")
            if rec:
                rec.mark("assigned", member=worker.members[0], born=job["birth"])
                job["markers"] = []
            monitor = q.Monitor(worker, free, {}, sampler=sampler)
            with monitor.observe():
                require(proc.stdin.write(b"G") == 1, "control not started")
                for index, size in enumerate([n for n, _ in SCHEDULE] if rec else (4, 8388612)):
                    if rec:
                        rec.prime(rec.count + 5)
                        rec.mark("request", index=index)
                    start = c.w.clock()
                    require(proc.stdin.write(b"X") == 1, "control request failed")
                    reply = read_pipe(worker.api, proc.stdout, worker.deadline, ack=True,
                                      limit=2 << 20 if rec else 128)
                    stop = c.w.clock()
                    if rec:
                        with (folder / f"markers-{index}.json").open("xb") as f:
                            f.write(reply)
                        _markers(reply, (job["plan"], proc.pid, job["birth"]), index,
                                 (start, stop), *SCHEDULE[index])
                        job["markers"].append(sha256(reply))
                        rec.mark("validated", index=index, markers=job["markers"][-1])
                    else:
                        require(reply in (f"matched {size}\n".encode(), f"matched {size}\r\n".encode()),
                                "wrong transfer")
                    job["requests"].append([size, start, stop])
                if rec:
                    rec.prime(rec.count + 5)
                    require(any(proc.pid in ids for _, _, ids in monitor.samples), "worker never observed")
                loaded = {Path(m.path) for m in q.psutil.Process(proc.pid).memory_maps()}
                require(set(images) <= loaded, "unverified control images")
                job["images"] = {str(p): q.digest(p) for p in images}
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
            if rec:
                rec.mark("cleanup", job=q.digest(folder / "job.json"))
    require(worker.cleanup["exit_code"] == 0 and not worker.cleanup["forced"]
            and worker.cleanup["active_after_wait"] == [] and worker.cleanup["pipes_closed"]
            and worker.cleanup["process_handle_closed"] and worker.events[-1:] == ["released"]
            and job["closed"] - job["eof"] <= worker.exit_grace * c.w.TICKS
            and worker.job is None and proc.pid not in c.w.process_times()
            and job["peak"] <= worker.memory_bytes and job["smi"]["owned_release"]
            and job["smi"]["minimum_free_mib"] >= 2048, "incomplete control cleanup")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    run(args.directory.resolve(strict=True), args.sha256)
