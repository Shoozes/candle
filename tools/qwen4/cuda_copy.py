"""Replay the CUDA 13.3 copy calibration without loading CUDA or a model.

Activity timestamps measure the transfer. Stream events bound the work.
Windows observations remain independent and can exclude formal timing.
"""
import json
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from uuid import UUID

from intake import require


SIZE = 128 << 20
QPC_NS = 100  # Same checked 10 MHz domain as the native timestamp callback.


@lru_cache(maxsize=1)
def payload_hash(nonce):
    require(UUID(hex=nonce).hex == nonce, "invalid copy nonce")
    page = nonce.encode("ascii") * 2048
    digest = sha256()
    for offset in range(0, SIZE, len(page)):
        digest.update(offset.to_bytes(4, "little"))
        digest.update(page[4:])
    return digest.hexdigest()


def identity(armed, header, pid):
    tag, nonce, worker, luid, mask, gpu, version, driver, device, context, stream, size = armed
    require(all(type(n) is int for n in (worker, luid, mask, version, driver, device, context, stream, size))
            and tag == "armed" and nonce == header["nonce"] and pid == worker > 0
            and header["gpu"] == "GPU-" + str(UUID(hex=gpu)) and header["luid"] == luid > 0
            and mask == 1 and header["physical"] == 0 and header["hz"] * QPC_NS == 10**9
            and version == 130300 and driver >= 13000 and device == 0 and context > 0 and stream > 0
            and size == SIZE, "wrong copy process, adapter or stream")
    return device, context, stream


def transfers(armed, measured, header, pid, start, stop):
    device, ctx, stream = identity(armed, header, pid)
    tag, nonce, verified, payload, upload, download, counts, records = measured
    require(tag == "measured" and nonce == header["nonce"] and type(verified) is int and verified == SIZE
            and payload == payload_hash(nonce), "bad copy readback")
    requested, completed, drops, errors, stamps = counts
    require(all(type(v) is int for v in counts) and 0 < completed == requested
            and drops == errors == 0 and stamps > 0, "incomplete CUPTI drain")
    require(len(records) == 12 and all(row and row[0] in ("copy", "api", "event") and
            all(type(v) is int and v >= 0 for v in row[1:]) for row in records), "unexpected activity")
    apis = sorted((r for r in records if r[0] == "api"), key=lambda row: row[2])
    copies = sorted((r for r in records if r[0] == "copy"), key=lambda row: row[1])
    events = [r for r in records if r[0] == "event"]
    # CUDA 13.3 driver callback IDs for cuEventRecord and async HtoD/DtoH v2.
    require([r[1] for r in apis] == [119, 277, 119, 119, 279, 119]
            and len({r[6] for r in apis}) == 6 and len({r[5] for r in apis}) == 1
            and all(row[4] == pid and row[6] > 0 and row[7:] == [0] for row in apis),
            "missing or duplicate driver call")
    require(len(copies) == 2 and len(events) == 4 and len({r[4] for r in events}) == 4
            and len({r[1] for r in events}) == 4, "missing or duplicate CUDA event")
    markers = {}
    for _, corr, context, sid, event, dev, timestamp, sync in events:
        require((dev, context, sid) == (device, ctx, stream) and timestamp > 0, "wrong event stream or clock")
        markers[corr] = timestamp

    out = []
    for i, (leg, copy) in enumerate(zip((upload, download), copies, strict=True)):
        lo, front, hi, issue, returned, sync, left, back, right, elapsed_ms = leg
        require(all(type(v) is int for v in leg[:-1]) and start <= lo <= hi <= issue <= returned <= sync
                <= left <= right <= stop and lo*QPC_NS <= front <= hi*QPC_NS
                and left*QPC_NS <= back <= right*QPC_NS, "uncalibrated copy clock")
        before, call, after = apis[i*3:i*3+3]
        require(front <= before[2] <= before[3] <= issue*QPC_NS <= call[2] <= call[3]
                <= returned*QPC_NS <= after[2] <= after[3] <= sync*QPC_NS, "wrong API interval")
        (_, direction, source, dest, flags, size, begin, end, dev, context, sid, corr, channel, kind,
         graph_node, graph, count, launched) = copy
        require((direction, source, dest) == ((1, 2, 3), (2, 3, 2))[i] and flags == 1
                and size == SIZE and count == 1 and graph_node == graph == launched == 0
                and (dev, context, sid, corr) == (device, ctx, stream, call[6]), "wrong transfer identity")
        require(kind == 2 and channel < 0xffffffff, "unidentified async copy channel")
        require(before[6] in markers and after[6] in markers, "uncorrelated event")
        t0, t1 = markers[before[6]], markers[after[6]]
        require(before[2] <= t0 <= begin < end <= t1 <= sync*QPC_NS and
                call[2] <= begin and after[2] <= t1,
                "GPU transfer outside event pair")
        require(type(elapsed_ms) in (int, float) and isfinite(elapsed_ms)
                and end - begin <= elapsed_ms * 1e6 <= sync*QPC_NS - before[2], "invalid CUDA event duration")
        out.append(dict(direction=("HtoD", "DtoH")[i], channel=channel, stream=stream, context=ctx,
                        correlation=corr, bytes=size, begin_ns=begin, end_ns=end, duration_ns=end-begin,
                        api_ns=call[2:4], event_ns=[t0, t1], cuda_elapsed_ms=elapsed_ms,
                        submit_to_sync_ns=(sync-issue)*QPC_NS))
        start = right
    return out


def packet_for(transfer, queues):
    """Join on the sole fully enclosing packet, never by numeric channel/handle equality."""
    begin, end = transfer["begin_ns"], transfer["end_ns"]
    matches = []
    for queue in queues:
        for serial, issued, done in queue["packets"]:
            if issued*QPC_NS < end and done*QPC_NS > begin:
                matches.append((queue, serial, issued, done))
    require(len(matches) == 1, "missing or ambiguous Windows copy packet")
    q, serial, issued, done = matches[0]
    require(q["retired"] and 0 < q["created"] <= issued < done <= q["retired"]
            and issued*QPC_NS <= begin < end <= done*QPC_NS, "copy outside queue lifetime")
    return dict(node=q["node"], parent=q["parent"], lifetime=q["lifetime"], context=q["context"],
                serial=serial, issued=issued, done=done)


def correlate_submissions(transfers, records, queues):
    """Diagnostic only. Account for overlapping progress notifications by issuing call.

    A marker can submit more work before the previous copy completion
    arrives. Neither that notification nor its delivery time is a clock.
    """
    calls = [rec for rec in records if rec[0] == "api"]
    identities = [(q["parent"], packet[0]) for q in queues for packet in q["packets"]]
    require(len(identities) == len(set(identities)) and len(queues) == len({q["parent"] for q in queues}),
            "duplicate queue or submission identity")
    used = set()
    bindings = {}
    joined = []
    for row in transfers:
        candidates = []
        for q in queues:
            for serial, issued, done in q["packets"]:
                if issued*QPC_NS >= row["end_ns"] or done*QPC_NS <= row["begin_ns"]:
                    continue
                key = q["parent"], serial
                owners = [a for a in calls if a[2] <= issued*QPC_NS <= a[3]]
                require(len(owners) == 1, "ambiguous submission time")
                call, = owners
                require(q["retired"] and 0 < q["created"] <= issued < done <= q["retired"],
                        "incomplete copy queue lifetime")
                if call[6] == row["correlation"]:
                    require(call[2:4] == row["api_ns"] and key not in used, "stale submission")
                    candidates.append(dict(q, packets=[[serial, issued, done]]))
                else:
                    # Also reject any second envelope that could contain
                    # the whole transfer, even one issued by an event call.
                    require(issued*QPC_NS > row["begin_ns"] or done*QPC_NS < row["end_ns"],
                            "competing copy envelope")
        match = packet_for(row, candidates)
        binding = match["node"], match["lifetime"], match["parent"]
        require(bindings.setdefault(row["channel"], binding) == binding, "copy channel changed queues")
        used.add((match["parent"], match["serial"]))
        joined.append(match)
    return joined


def require_control_replay(markers, verified, result, windows):
    """Compare both saved reports before grading independent Windows execution."""
    def wire(report):
        # PDH (PID, node) tuples become JSON arrays. Preserve order and numeric types.
        return json.dumps(report, sort_keys=True, allow_nan=False)

    require(wire(markers) == wire(result) and wire(verified) == wire(dict(result, windows=windows)),
            "raw replay mismatch")


def windows_confirmed(rows, pid, result):
    """Require both counters and time-bound execution on the mapped node."""
    return (len(rows) == 2 and "hardware execution not time-bound" not in result["reasons"] and
            all(row.get("windows") and row.get("counter_active") is True and
                [pid, row["windows"]["node"]] in result["execution"] for row in rows))


def capture(plan_path, pin, directory):
    """One opt-in, model-free control. The output directory must be fresh."""
    import os
    from pathlib import Path
    import time

    import psutil
    import qualify_lts as lts
    from eval_packet import json_value
    from single_worker import read_pipe
    import wddm_timing as w

    def read_reply(worker, name):
        raw = read_pipe(worker.api, worker.process.stdout, worker.deadline, ack=True, limit=32768)
        with (directory / name).open("xb") as dst:
            dst.write(raw)
        require(raw.count(b"\n") == 1 and raw.endswith(b"\n"), "missing copy response")
        return json_value(raw)

    raw = plan_path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "changed copy plan")
    plan = json_value(raw)
    exe, dll = Path(plan["probe"]), Path(plan["cupti"])
    require(plan["mode"] == "cuda-copy-13.3" and exe.name == "cuda_copy_probe.exe" and
            dll.name == "cupti64_2026.2.0.dll" and exe.is_absolute() and dll.is_absolute() and
            not (exe.parent / dll.name).exists(), "wrong probe or CUPTI location")
    for path in (exe, dll, Path(__file__).resolve(), Path(__file__).with_name("cuda_copy_probe.cpp").resolve()):
        require(w.digest(path) == plan["pins"].get(str(path)), "missing or stale copy pin")
    for path, expected in plan["pins"].items():
        require(w.digest(path) == expected, "changed calibration dependency")
    runner = lts.job_runner(plan["runner"])
    worker = lts.NativeWorker(runner, plan["gpu"], directory)
    directory.mkdir()
    free, _ = lts.check.gpu_sample(plan["gpu"])
    driver, load = lts.gpu_info(plan["gpu"])
    job = dict(plan=pin, owner_pid=os.getpid(), output=str(directory), started=runner.utc_now(),
               phase=plan["mode"], timeout_seconds=45, endpoints=[], driver=driver, load=load, before_mib=free,
               available_before=psutil.virtual_memory().available, shutdown="stdin EOF and bounded Job release")
    lts.save(directory / "owner.json", job)
    require(driver == plan["driver"] and free >= w.GPU_MIN and job["available_before"] >= lts.HOST_MIN,
            "copy control resource admission failed")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan["gpu"],
               PATH=str(dll.parent) + os.pathsep + os.environ["PATH"])
    with w.recorder(directory, plan) as rec:
        monitor = None
        try:
            with worker:
                limits = runner.query_job_limits(worker.api, worker.job)
                require(limits.JobMemoryLimit == 20 << 30 and limits.BasicLimitInformation.ActiveProcessLimit == 1
                        and limits.BasicLimitInformation.LimitFlags & runner.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                        "wrong probe Job limits")
                command = [str(exe), rec.nonce]
                rec.mark("launch", plan=pin, command=command)
                worker.launch(command, env, time.monotonic() + job["timeout_seconds"])
                proc = worker.process
                job.update(command=command, members=worker.members, memory_limit=limits.JobMemoryLimit)
                rec.mark("assigned", member=worker.members[0], born=w.worker_birth(proc.pid))
                monitor = lts.Monitor(worker, free, {})
                with monitor.observe():
                    require(proc.stdin.write(b"G") == 1, "closed setup pipe")
                    ready = read_reply(worker, "armed.json")
                    identity(ready, dict(nonce=rec.nonce, gpu=plan["gpu"], hz=rec.hz,
                                         luid=rec.query.luid, physical=rec.query.physical), proc.pid)
                    loaded = {Path(m.path) for m in psutil.Process(proc.pid).memory_maps()
                              if Path(m.path).name.lower() == dll.name}
                    require(loaded == {dll} and w.digest(dll) == plan["pins"][str(dll)], "wrong loaded CUPTI")
                    rec.prime(rec.count + 5)
                    rec.mark("copy_start", armed=w.digest(directory / "armed.json"), cupti=str(dll))
                    require(proc.stdin.write(b"C") == 1, "closed transfer pipe")
                    read_reply(worker, "measured.json")
                    rec.mark("copy_stop", measured=w.digest(directory / "measured.json"))
                    rec.prime(rec.count + 5)
                    require(proc.stdin.write(b"E") == 1, "closed cleanup pipe")
                    require(not worker._close(), "extra reply from copy probe")
                    peak = runner.query_job_limits(worker.api, worker.job)
                    job.update(peak_job_bytes=peak.PeakJobMemoryUsed)
        finally:
            job.update(events=worker.events, cleanup=worker.cleanup, ended=runner.utc_now())
            lts.save(directory / "job.json", job)
            if monitor and worker.closing is not None:
                lts.save(directory / "smi.json", monitor.postflight())
                rec.mark("cleanup", job=w.digest(directory / "job.json"), smi=w.digest(directory / "smi.json"))
    require(rec.child.returncode == 0 and rec.child.pid not in w.process_times() and
            proc.pid not in w.process_times(), "owned process not released")
    require(w.digest(plan_path) == pin and all(w.digest(k) == v for k, v in plan["pins"].items()),
            "copy inputs changed during observation")


def verify(directory, plan, pin):
    """Reconcile the drained observation with the exact CUDA control."""
    from pathlib import Path

    from eval_packet import json_value
    import wddm_timing as w

    # Bind the bytes being parsed, including the activity records used
    # below for both device timing and the independent submission check.
    def read(name):
        data = (directory / name).read_bytes()
        return json_value(data), sha256(data).hexdigest()

    owner, owner_sha = read("owner.json")
    job, job_sha = read("job.json")
    smi, smi_sha = read("smi.json")
    armed, armed_sha = read("armed.json")
    measured, measured_sha = read("measured.json")
    member, = job["members"]
    pid, birth = member["pid"], w._birth(member)
    cleanup = job["cleanup"]
    require(owner.items() <= job.items() and job["plan"] == pin and job["driver"] == plan["driver"]
            and job["phase"] == plan["mode"] == "cuda-copy-13.3" and job["output"] == str(directory)
            and member["in_job"] is True and member["status"] == "identified"
            and Path(member["executable_path"]) == Path(plan["probe"])
            and 0 < job["peak_job_bytes"] <= job["memory_limit"] == 20 << 30
            and job["available_before"] >= 22 << 30 and job["events"][-1:] == ["released"],
            "wrong copy Job")
    require(cleanup["active_after_wait"] == [] and cleanup["exit_code"] == 0 and cleanup["forced"] is False
            and cleanup["process_handle_closed"] is True and cleanup["pipes_closed"] is True
            and cleanup["output_bytes"] == 0 and 0 <= cleanup["release_ms"] <= 15000
            and smi["before_mib"] == job["before_mib"] >= w.GPU_MIN and smi["minimum_free_mib"] >= w.RESERVE
            and smi["owned_release"] is True and 0 <= smi["release_ms"] <= 15000
            and smi["after_mib"] > smi["before_mib"] - 1024 and pid not in smi["samples"][-1][2],
            "incomplete copy release")
    stats, marks, _, clocks = w._read_counters(directory / "counters.jsonl", plan, owner_sha,
                                              (pid, birth), job["before_mib"])
    require([m["event"] for m in marks] == ["start", "ready", "launch", "assigned", "copy_start",
            "copy_stop", "cleanup", "released", "end"], "incomplete copy markers")
    head, ready, launch, assigned, start, stop, close, released, end = marks
    require(head["parent"] == owner["owner_pid"] and job["command"] == launch["command"] ==
            [plan["probe"], head["nonce"]] and launch["plan"] == pin and assigned["member"] == member
            and launch["utc"] <= assigned["born"] == birth <= assigned["utc"] and start["cupti"] == plan["cupti"]
            and start["armed"] == armed_sha and stop["measured"] == measured_sha
            and close["job"] == job_sha and close["smi"] == smi_sha
            and end["exit"] == 0 and end["errors"] == [] and end["count"] == stats["samples"]
            and end["trace"] == w.digest(directory / "dxg.jsonl")
            and stats["first"] < launch["qpc"] < released["qpc"] < stats["last"]
            and "VRAM pressure" not in stats["reasons"], "stale or incomplete copy capture")
    packets = []
    result = w.execution(w._records(directory / "dxg.jsonl"), head, ready, end, plan["wddm"]["engines"],
                         stats["first"], released["qpc"], pid, clocks=clocks, copy_packets=packets)
    rows = transfers(armed, measured, head, pid, start["qpc"], stop["qpc"])
    # Do not infer a Windows node from a CUDA channel ID. Both namespaces
    # can be reused. Require a unique, time-matched packet and full lifetime.
    packet_issues = {"recycled context handle", "recycled hardware queue handle",
                     "packet crossed handle retirement", "unclosed GPU packets", "unmatched GPU completion"}
    queue_issues = packet_issues | {"recycled scheduler handle"}
    for row in rows:
        try:
            require(not queue_issues.intersection(result["reasons"]), "unresolved Windows queue identity")
            packet = packet_for(row, packets)
            row.update(windows=packet, counter_active=(pid, packet["node"]) in stats["active"])
        except ValueError as error:
            row.update(windows=None, windows_refusal=str(error))
    try:
        require(not packet_issues.intersection(result["reasons"]), "incomplete submission identity")
        # This join uses the hardware queue, context and driver intervals.
        # It never consults scheduler handles or changes the Windows grade.
        dispatch = dict(submissions=correlate_submissions(rows, measured[-1], packets))
    except ValueError as error:
        dispatch = dict(refusal=str(error))
    return dict(control_only=True, timing_valid=False, cuda_execution_verified=True, pid=pid,
                windows_matched=windows_confirmed(rows, pid, result), copies=rows, queues=packets,
                dispatch=dispatch, pdh=stats, dxg=result, end=end["trace"],
                counters=w.digest(directory / "counters.jsonl"))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from eval_packet import json_value

    parser = argparse.ArgumentParser(description="Replay one retained CUDA copy control offline.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    require(sha256(raw).hexdigest() == args.sha256, "changed copy plan")
    print(json.dumps(verify(args.directory.resolve(), json_value(raw), args.sha256), allow_nan=False))
