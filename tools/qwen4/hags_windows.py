"""Windows endpoints for the separately approved, model-free HAGS comparison.

No entry point. The controller owns the pair, approval, one-use claim and
outer receipt. Keep the session and native lifetimes outside replay fixtures.
"""
from contextlib import contextmanager, ExitStack
import ctypes as ct
import os
from pathlib import Path
import sys
import time
from types import ModuleType

import psutil

import cuda_copy
import hags_compare as compare
from hags_plan import LIMITS, digest, wire
from intake import require, sha256
import qualify_lts as lts
from single_worker import SingleWorker, read_pipe
import wddm_sensor as sensor
import wddm_timing as w


class Lease(SingleWorker):
    """One named Job across both arms. Only the observer joins this Job."""

    scope = "HagsComparison"
    process_limit = 1


def _capabilities(luid):
    """Read effective WDDM version and scheduling flags, never a registry preference."""
    class Query(ct.Structure):
        _fields_ = [("handle", ct.c_uint32), ("kind", ct.c_uint32),
                    ("ptr", ct.c_void_p), ("size", ct.c_uint32)]

    api = ct.WinDLL("gdi32.dll", winmode=0x800)
    args = (ct.c_uint32 * 3)(luid & 0xffffffff, luid >> 32, 0)
    sensor.check(api.D3DKMTOpenAdapterFromLuid(ct.byref(args)))
    handle = ct.c_uint32(args[2])

    def read(kind):
        data = ct.c_uint32()
        query = Query(handle.value, kind, ct.addressof(data), ct.sizeof(data))
        sensor.check(api.D3DKMTQueryAdapterInfo(ct.byref(query)))
        return data.value

    try:
        version, flags = read(13), read(70)
        return dict(wddm=version, capabilities=flags, hardware_scheduling_supported=bool(flags & 1),
                    hardware_scheduling_enabled=bool(flags & 2))
    finally:
        sensor.check(api.D3DKMTCloseAdapter(ct.byref(handle)))


def _reading(plan, nonce, query, sample, sampler):
    driver, load = sampler.info()
    free, pids = sampler.sample()
    layout = [data[0] for _, data in sample["values"][0][3]]
    _, _, sampled = w._sample(sample, layout)
    luid, physical = sensor.adapter(plan["gpu"])
    require((luid, physical, query.counter_type) == (query.luid, query.physical, w.TIMER),
            "adapter or counter changed")
    session = dict(nonce=nonce, gpu=sampler.gpu, driver=driver, physical=physical, luid=luid,
                   engines=layout, capabilities=_capabilities(luid),
                   os=".".join(map(str, (*sys.getwindowsversion()[:3], 0))))
    return dict(session=session, free_mib=free, sensor_free_mib=sampled, load=load, compute=sorted(pids),
                available=min(sample["available"], psutil.virtual_memory().available),
                sampled=sample["q0"], qpc=sensor.clock(), utc=sensor.utc())


def _initial(plan, nonce):
    query = sensor.Engines(plan["gpu"])
    try:
        with sensor.nvml_sampler(plan) as sampler:
            row = query.sample()
            w.ClockSeries(len(plan["wddm"]["engines"]), w.TICKS).add(row["clocks"], row["q0"], row["q1"])
            return _reading(plan, nonce, query, row, sampler)
    finally:
        query.close()


def admit(proposal, pair, nonce, reading):
    plan = compare.control(proposal, pair, reading["session"])
    _capacity(reading, nonce)
    return plan


def _capacity(reading, nonce):
    require(reading["session"]["nonce"] == nonce and
            all(type(reading[k]) is int for k in ("sampled", "qpc", "utc", "free_mib", "sensor_free_mib",
                                                   "available", "load"))
            and 0 < reading["sampled"] <= reading["qpc"] <= reading["sampled"] + w.TICKS // 2
            and min(reading["free_mib"], reading["sensor_free_mib"]) >= LIMITS["before_free_mib"]
            and reading["available"] >= LIMITS["host_min_bytes"] and 0 <= reading["load"] <= 100,
            "stale or insufficient admission")


def _member(slot, proc, image, pin):
    count, pids = slot.runner.query_job_process_ids(slot.api, slot.job)
    require(count == 1 and pids == [proc.pid] and proc.poll() is None, "lost or multiple Job members")
    member = slot.runner.query_job_member_identity(slot.api, slot.job, proc.pid)
    require(member["status"] == "identified" and member["in_job"] is True
            and member["pid"] == proc.pid and Path(member["executable_path"]) == Path(image)
            and w._birth(member) == w.worker_birth(proc.pid) and digest(image) == pin,
            "wrong live process identity")
    return member


@contextmanager
def _record(lease, directory, plan, evidence):
    rec = w.recorder(directory, plan)
    rec.nonce = plan["comparison"]["session"]["nonce"]
    try:
        with rec:
            if not lease.api.AssignProcessToJobObject(lease.job, rec.child._handle):
                raise ct.WinError(ct.get_last_error())
            evidence["observer"] = _member(lease, rec.child, rec.binary, rec.identity)
            yield rec
    finally:
        proc = rec.child
        if proc is not None:
            forced = proc.poll() is None
            if forced:
                proc.kill()
                proc.wait(timeout=2)
            proc.stdin.close()
            proc.stderr.close()
            proc._handle.Close()
            _, pids = lease.runner.query_job_process_ids(lease.api, lease.job)
            evidence["observer_exit"] = dict(code=proc.returncode, forced=forced, remaining=pids,
                handle_closed=proc._handle.closed, pipes_closed=proc.stdin.closed and proc.stderr.closed)
            require(not forced and proc.returncode == 0 and not pids and proc._handle.closed
                    and proc.stdin.closed and proc.stderr.closed and rec.sink.closed
                    and not rec.errors and rec.thread and not rec.thread.is_alive()
                    and rec.reader and not rec.reader.is_alive(),
                    "incomplete observer shutdown")


def _prefix(directory, plan, rec, checkpoint):
    """Independently check the recorded prefix and clocks before CUDA dispatch."""
    with rec.cv:
        head, ready, *points = w._records(directory / "counters.jsonl")
    reply = checkpoint["reply"]
    layout = plan["wddm"]["engines"]
    require(rec.hz == head["hz"] == w.TICKS and head["parent"] == os.getpid()
            and ready["pid"] == rec.child.pid and head["binding"] == rec.binding
            and all(row["event"] == "sample" and row["index"] == i and row["nonce"] == rec.nonce
                    for i, row in enumerate(points)), "wrong prefix owner or sample")
    clocks = w.ClockSeries(len(layout), rec.hz)
    for row in points:
        clocks.add(row["clocks"], row["q0"], row["q1"])
    stats = w.counters(points, layout, rec.hz)
    require("low admission memory" not in stats["reasons"], "low admission memory")
    lengths, rows = compare._streams(directory, checkpoint["files"])
    require(lengths == checkpoint["files"], "changed checkpoint prefix")
    w.execution(iter(rows["dxg.jsonl"]), head, ready, dict(qpc=reply[0]), layout,
                stats["first"], reply[0], None, clocks=clocks, prefix=reply)


def _exchange(plan):
    """Load the exact retained isolated transfer, without searching sys.path."""
    path, = (Path(name) for name in plan["pins"] if Path(name).name == "native_exchange.py")
    raw = path.read_bytes()
    require(path.resolve(strict=True) == path and sha256(raw) == plan["pins"][str(path)],
            "changed isolated exchange")
    module = ModuleType("_pinned_qwen4_exchange")
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module.isolate


def _transfer(worker, rec, plan, pin, job, isolate):
    proc = worker.process
    directory, dll = rec.directory, Path(plan["cupti"])

    def receive():
        return read_pipe(worker.api, proc.stdout, worker.deadline, ack=True, limit=32768)

    require(proc.stdin.write(b"G") == 1, "closed setup pipe")
    raw = receive()
    with (directory / "armed.json").open("xb") as dst:
        dst.write(raw)
    require(raw.count(b"\n") == 1 and raw.endswith(b"\n"), "bad setup framing")
    cuda_copy.identity(compare.json_value(raw), dict(nonce=rec.nonce, gpu=plan["gpu"], hz=rec.hz,
                       luid=rec.query.luid, physical=rec.query.physical), proc.pid)
    loaded = {Path(m.path) for m in psutil.Process(proc.pid).memory_maps()
              if Path(m.path).name.lower() == dll.name}
    require(loaded == {dll} and digest(dll) == plan["pins"][str(dll)], "wrong loaded CUPTI")
    rec.prime(rec.count + 5)
    rec.mark("copy_start", armed=sha256(raw), cupti=str(dll))
    isolate(worker, rec, plan, pin, os.getpid(), receive, lts.save, w._birth(worker.members[0]))
    rec.mark("copy_stop", measured=digest(directory / "measured.json"))
    rec.prime(rec.count + 5)
    require(proc.stdin.write(b"E") == 1, "closed cleanup pipe")
    job["closing_qpc"] = sensor.clock()
    require(not worker._close(), "extra probe data")
    job["peak_job_bytes"] = worker.runner.query_job_limits(worker.api, worker.job).PeakJobMemoryUsed


def _launch(worker, rec, plan, pin, job, env, guard):
    limits = worker.runner.query_job_limits(worker.api, worker.job)
    require(limits.JobMemoryLimit == LIMITS["max_job_bytes"]
            and limits.BasicLimitInformation.ActiveProcessLimit == LIMITS["max_worker_members"]
            and limits.BasicLimitInformation.LimitFlags & worker.runner.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            "wrong copy Job limits")
    command = [plan["probe"], rec.nonce]
    guard(rehash=False)
    require(0 <= sensor.clock() - job["dispatch"]["qpc"] <= w.TICKS // 2
            and not rec.errors and rec.child.poll() is None, "stale dispatch")
    deadline = time.monotonic() + job["timeout_seconds"]
    rec.mark("launch", plan=pin, command=command)
    worker.launch(command, env, deadline)
    member = _member(worker, worker.process, plan["probe"], plan["pins"][plan["probe"]])
    require(worker.members == [member], "worker identity changed")
    job.update(command=command, members=worker.members, memory_limit=limits.JobMemoryLimit)
    rec.mark("assigned", member=member, born=w._birth(member))


def _dispatch(lease, stack, worker, rec, sampler, plan, pin, job, isolate, guard, evidence):
    directory = rec.directory
    dll = Path(plan["cupti"])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["gpu"],
               PATH=str(dll.parent) + os.pathsep + os.environ["PATH"])
    prefix = rec.checkpoint()
    with rec.cv:
        checkpoint = compare.checkpoint(directory, plan, prefix)
    with (directory / "checkpoint.json").open("xb") as f:
        f.write(wire(checkpoint))
    job["checkpoint"] = sha256(wire(checkpoint))
    # Read all clocks across P. Do not treat the flush itself as a clock read.
    rec.prime(rec.count + 2)
    _prefix(directory, plan, rec, checkpoint)
    guard()
    require(str(rec.binary) == plan["wddm"]["observer"] and rec.identity == plan["pins"][str(rec.binary)]
            and _member(lease, rec.child, rec.binary, rec.identity) == evidence["observer"]
            and digest(directory / "checkpoint.json") == job["checkpoint"]
            and digest(directory / "owner.json") == rec.binding and digest(directory / "control.json") == pin
            and not (Path(plan["probe"]).parent / dll.name).exists(), "changed dispatch inputs")
    with rec.cv:
        sample = rec.samples[-1]
    fresh = _reading(plan, rec.nonce, rec.query, sample, sampler)
    require(wire(fresh["session"]) == wire(plan["comparison"]["session"]) and
            prefix[0] < fresh["sampled"] and not rec.errors, "adapter or timebase changed at dispatch")
    _capacity(fresh, rec.nonce)
    job["dispatch"] = fresh
    monitor = None
    try:
        _launch(worker, rec, plan, pin, job, env, guard)
        monitor = lts.Monitor(worker, job["before_mib"], {}, sampler=sampler)
        with monitor.observe():
            _transfer(worker, rec, plan, pin, job, isolate)
    finally:
        # The worker Job closes before postflight. Keep the observer alive
        # through the monitor's last sample, then through X and both tails.
        stack.close()
        job.update(events=worker.events, cleanup=worker.cleanup, ended=worker.runner.utc_now())
        lts.save(directory / "job.json", job)
        if monitor and worker.closing is not None:
            lts.save(directory / "smi.json", monitor.postflight())
            rec.mark("cleanup", job=digest(directory / "job.json"), smi=digest(directory / "smi.json"))


def _collect(lease, proposal, pair, claim, guard):
    """One fixed native exchange. No alternate observer, command or evidence input."""
    directory, nonce = Path(proposal["future_output"]), claim["nonce"]
    base = proposal["control"]
    evidence = {}
    with ExitStack() as stack:
        worker = stack.enter_context(lts.NativeWorker(lease.runner, base["gpu"], directory))
        isolate = _exchange(base)
        initial = _initial(base, nonce)
        plan = admit(proposal, pair, nonce, initial)
        require(claim["qpc"] < initial["sampled"], "pre-claim sample")
        with (directory / "control.json").open("xb") as f:
            f.write(wire(plan))
        pin = sha256(wire(plan))
        job = dict(plan=pin, capabilities=plan["capabilities"], owner_pid=os.getpid(),
                   output=str(directory), started=lease.runner.utc_now(), phase=plan["mode"],
                   timeout_seconds=LIMITS["max_worker_seconds"], driver=plan["driver"],
                   before_mib=initial["free_mib"], available_before=initial["available"],
                   admission=initial, claim=sha256(wire(claim)))
        lts.save(directory / "owner.json", job)
        guard()
        with _record(lease, directory, plan, evidence) as rec, sensor.nvml_sampler(plan, rec) as sampler:
            _dispatch(lease, stack, worker, rec, sampler, plan, pin, job, isolate, guard, evidence)
    procs = w.process_times()
    released = sensor.clock()
    member, = worker.members
    remaining = {str(pid): procs[pid] for pid in (os.getpid(), 4, rec.child.pid, member["pid"]) if pid in procs}
    require(remaining == {str(os.getpid()): claim["born"], "4": claim["boot"]}
            and worker.job is None and worker.cleanup["exit_code"] == 0
            and worker.cleanup["forced"] is False and not worker.cleanup["active_after_wait"]
            and 0 < released - job["closing_qpc"] <= LIMITS["max_release_ms"] * w.TICKS // 1000,
            "unverified release")
    evidence.update(released_qpc=released, worker=member, remaining=remaining)
    return evidence
