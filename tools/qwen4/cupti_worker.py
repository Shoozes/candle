"""CUPTI copy coverage for the Windows Qwen4 shared diagnostic only.

One driver callback, one API activity and one device activity must agree.
Queue notifications, host wait and logical byte counters are never clocks.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
from uuid import UUID

from eval_packet import json_value
from intake import require
import wddm_timing as w


LOG = "cupti.jsonl"
NS = 100  # Verified 10 MHz QPC and CUPTI timestamp callback.
# CUDA 13.3 driver CBIDs 276-281 (v2 sync and async).
KINDS = {276: 1, 277: 1, 278: 2, 279: 2, 280: 8, 281: 8}
DIRECTION = {1: "HtoD", 2: "DtoH", 8: "DtoD"}


def environment(plan, job, directory):
    """Construct a child-only profiler environment. Never change the parent."""
    require(job["phase"] == directory.name == w.DIAGNOSTIC and w.diagnostic(plan, directory.name)
            and job["command"] == plan["argv"] and Path(plan["exe"]).name == "qwen4.exe"
            and job["plan"] == w.digest(directory.parent / "plan.json"), "profiling requires a pinned diagnostic")
    spec = plan["cupti_copy"]
    dll, lib = Path(spec["dll"]), Path(spec["cupti"])
    log = directory / LOG
    require(dll.name == "cupti_worker.dll" and lib.name == "cupti64_2026.2.0.dll"
            and not log.exists() and not log.is_symlink(), "wrong copy profile or stale trace")
    for path in (dll, lib, Path(__file__).resolve(), Path(__file__).resolve().with_suffix(".cpp")):
        require(path.is_absolute() and path.resolve(strict=True) == path
                and w.digest(path) == plan["pins"].get(str(path)), "unbound copy profiler")
    overrides = dict(CUDA_INJECTION64_PATH=str(dll), CANDLE_COPY_CUPTI=str(lib),
                     CANDLE_COPY_LOG=str(log), CANDLE_COPY_PLAN=job["plan"])
    require(not any(os.getenv(k) for k in (*overrides, "NVTX_INJECTION64_PATH")),
            "another profiler environment is active")
    # PATH is inherited by this worker only. Never persist the caller's PATH.
    return dict(overrides, PATH=str(lib.parent) + os.pathsep + os.environ["PATH"])


def loaded(pid, plan):
    """Check the actual images while the worker is waiting for the next request."""
    import psutil

    expected = [Path(plan["cupti_copy"][name]) for name in ("dll", "cupti")]
    names = {p.name.casefold() for p in expected}
    images = {Path(row.path) for row in psutil.Process(pid).memory_maps()
              if Path(row.path).name.casefold() in names}
    require(images == set(expected), "worker did not load the pinned profiler")
    return {str(p): w.digest(p) for p in expected}


def _bounds(anchor, lower, upper):
    _, lo, stamp, hi = anchor
    require(lower <= lo <= hi <= upper and lo*NS <= stamp <= hi*NS, "unbound CUPTI clock")
    return lo, hi


def _intervals(intervals):
    """Total duration, occupied time and span are different under concurrency."""
    total = occupied = right = 0
    for lo, hi in sorted(intervals):
        total += hi - lo
        occupied += max(0, hi - max(right, lo))
        right = max(right, hi)
    return dict(sum_ns=total, union_ns=occupied)


def _group(rows):
    times = [(r[10], r[11]) for r in rows]
    return dict(count=len(rows), bytes=sum(r[5] for r in rows), **_intervals(times))


def _parse(records, runtime):
    tables = {k: {} for k in ("call", "api", "gpu")}
    sequence = ["open", "start", "retain"] + (["retain"] if runtime else [])
    sequence += ["release", "flush", "flushed", "end", "drain", "released"]
    if runtime:
        sequence += ["release", "released"]
    control = {}
    pos = 0
    for row in records:
        require(type(row) is list and row and type(row[0]) is str, "invalid copy record")
        kind = row[0]
        require(all(type(x) is int and x >= 0 or type(x) is str and
                    (kind, i) in (("open", 1), ("device", 2))
                    for i, x in enumerate(row[1:], 1)), "invalid copy record type")
        if kind in tables or kind in ("context", "device"):
            require("start" in control and "end" not in control, "activity after drain or before start")
        if kind in tables:
            if kind == "call":
                require("release" not in control, "late driver copy")
            require(len(row) > 1 and row[1] and row[1] not in tables[kind], "duplicate copy correlation")
            tables[kind][row[1]] = row
        else:
            if kind in ("context", "device"):
                require(kind not in control, "duplicate device or context")
            else:
                require(pos < len(sequence) and kind == sequence[pos], "unexpected copy lifecycle")
                pos += 1
            control["runtime_" + kind if kind in control else kind] = row
    require(pos == len(sequence) and "device" in control and "context" in control,
            "missing copy lifecycle")
    return control, tables["call"], tables["api"], tables["gpu"]


def _retirement(ctrl, opened, cleanup, runtime):
    _, retain_id, rc, retained = ctrl["retain"]
    _, release_id, cbid, retiring = ctrl["release"]
    require(0 < retain_id < release_id and rc == 0 and cbid == 544
            and opened < retained < retiring, "unexpected driver lifetime")
    _bounds(ctrl["start"], opened, retained)
    if runtime:
        _, ref, status, acquired = ctrl["runtime_retain"]
        require(retain_id < ref < release_id and status == 0 and retained <= acquired < retiring,
                "bad runtime retain")
    _, start_id, begin = ctrl["flush"]
    _, end_id, status, end = ctrl["flushed"]
    _, drain_id, drained, *counts = ctrl["drain"]
    require(start_id == end_id == drain_id == release_id and status == 0
            and retiring <= begin <= end <= drained, "unverified CUPTI flush")
    _bounds(ctrl["end"], end, drained)
    # After the drain no CUPTI calls are safe in runtime teardown. Each
    # driver callback must still return with exactly the drained counts.
    def returned(key, tag, api, lower):
        _, corr, operation, result, tick, *snapshot = ctrl[key]
        require((corr, operation, result) == (tag, api, 0) and lower <= tick <= cleanup
                and snapshot == counts[:-1], "unverified release or activity after drain")
        return tick

    first = returned("released", release_id, 544, drained)
    if runtime:
        _, tag, api, entry = ctrl["runtime_release"]
        require(release_id < tag and api == 387 and first <= entry, "bad runtime release")
        returned("runtime_released", tag, api, entry)
    return retained, retiring, counts


def coverage(records, *, plan_sha, pid, birth, gpu, launch, windows, cleanup, copy_queues=(), runtime=True):
    """Reconcile complete activity by correlation ID, independent of delivery order.

    Windows are the original outer dispatch/validation QPC markers, including
    placement and exact replay. No fallback to collection or submission time.
    """
    ctrl, calls, apis, device = _parse(records, runtime)
    _, key, process, born, version, hz, opened = ctrl["open"]
    require((key, process, born, version, hz) == (plan_sha, pid, birth, 130300, w.TICKS)
            and launch <= opened < cleanup, "stale copy capture")
    _, dev, uuid, major, minor = ctrl["device"]
    _, context, ordinal, worker, _ = ctrl["context"]
    require((dev, major, minor) == (0, 8, 9) and "GPU-" + str(UUID(hex=uuid)) == gpu
            and (ordinal, worker) == (dev, pid) and context > 0, "wrong adapter or context")
    retained, retiring, counts = _retirement(ctrl, opened, cleanup, runtime)
    callbacks, api_count, copies, requested, returned, drops, errors, stamps = counts
    require(stamps > 0 and drops == errors == 0 and 0 < requested == returned,
            "lost activity or incomplete buffer drain")
    require(0 < callbacks == len(calls) == api_count == len(apis) == copies == len(device)
            and calls.keys() == apis.keys() == device.keys(), "copy correlation coverage incomplete")
    require(windows and windows[-1][1] < retiring and all(launch <= lo < hi <= cleanup for lo, hi in windows)
            and all(a[1] < b[0] for a, b in zip(windows, windows[1:])), "bad copy request boundaries")
    by_request = [[] for _ in windows]
    by_channel = defaultdict(list)
    matches = _QueueIndex(copy_queues)
    for corr, call in calls.items():
        _, _, op, ctx, thread, size, entered, left, rc = call
        _, _, api, owner, tid, start, stop, status = apis[corr]
        row = device[corr]
        (_, _, device_id, context_id, stream, length, direction, source, dest, flags, begin, end,
         channel, engine, graph_node, graph, count, child) = row
        require(op in KINDS and api == op and owner == pid and tid == thread > 0 and rc == status == 0
                and ctx == context_id == context and device_id == dev and stream < 0xffffffff,
                "driver, thread or stream mismatch")
        require(direction == KINDS[op] and flags == (op & 1) and length == size > 0
                and count == 1 and graph_node == graph == child == 0 and engine in (1, 2)
                and channel < 0xffffffff, "unbound GPU copy")
        require((source in (1, 2) if direction == 1 else source == 3)
                and (dest in (1, 2) if direction == 2 else dest == 3), "wrong memory direction")
        require(retained <= entered <= left <= retiring and entered*NS <= start <= stop <= left*NS
                and start <= begin < end <= retiring*NS, "copy clock outside context or call")
        indices = [i for i, (lo, hi) in enumerate(windows)
                   if lo <= entered <= left <= hi and lo*NS <= begin < end <= hi*NS]
        require(len(indices) == 1, "copy outside a validated request or during cleanup")
        index, = indices
        by_request[index].append(row)
        by_channel[engine, channel, stream].append(row)
        if engine == 2:
            matches.add(start, stop, begin, end)
    parts = []
    for rows in by_request:
        require({1, 2} <= {r[6] for r in rows}, "missing request transfer direction")
        parts.append(dict(_group(rows), directions={name: _group([r for r in rows if r[6] == kind])
                                                   for kind, name in DIRECTION.items()}))
    return dict(control=ctrl, executions=_group(device.values()), requests=parts,
                streams=[dict(engine=engine, channel=channel, stream=stream, **_group(rows))
                         for (engine, channel, stream), rows in sorted(by_channel.items())],
                notifications=matches.report(), after_last_reply=0, missing_calls=0, timing_valid=False)


class _QueueIndex:
    """Report Windows submission candidates separately. Never infer an execution clock."""

    def __init__(self, queues):
        self.items = []
        self.by_packet = defaultdict(int)
        self.none = self.multiple = 0
        for q in queues:
            for serial, issued, done in q["packets"]:
                if q["retired"] and 0 < q["created"] <= issued < done <= q["retired"]:
                    key = q["node"], q["context"], q["lifetime"], q["parent"], serial
                    self.items.append((issued*NS, done*NS, key))
        self.items.sort()
        self.starts = [i[0] for i in self.items]

    def add(self, start, stop, begin, end):
        first = bisect_left(self.starts, start)
        last = bisect_right(self.starts, min(begin, stop))
        candidates = [key for _, done, key in self.items[first:last] if done >= end]
        if not candidates:
            self.none += 1
        elif len(candidates) > 1:
            self.multiple += 1
        else:
            self.by_packet[candidates[0]] += 1

    def report(self):
        counts = self.by_packet.values()
        return dict(closed_packets=len(self.items), unique_candidates=sum(n == 1 for n in counts),
                    ambiguous=self.multiple + sum(n for n in counts if n > 1), unassigned=self.none)


def verify(directory, plan, job, windows, before_mib):
    """Use only after WDDM verification of the original request, Job and drain markers."""
    require(w.diagnostic(plan, job["phase"]) and windows["timing_valid"] is False
            and "shared-desktop diagnostic only" in windows["reasons"], "not a shared diagnostic")
    trace = directory / LOG
    counter = directory / "counters.jsonl"
    etw = directory / "dxg.jsonl"
    require(w.digest(directory.parent / "plan.json") == job["plan"] and
            w.digest(trace) == job["cupti_sha256"] and w.digest(counter) == windows["counters"]
            and w.digest(etw) == windows["etw"], "changed worker capture")
    expected = {path: plan["pins"][path] for path in plan["cupti_copy"].values()}
    require(job["cupti_loaded"] == expected, "unbound profiler images")
    member, = job["members"]
    pid, birth = member["pid"], w._birth(member)
    stats, marks, _, clocks = w._read_counters(counter, plan, w.digest(directory / "owner.json"),
                                              (pid, birth), before_mib)
    header, ready, gate, launch, assigned = marks[:5]
    cleanup, release, end = marks[-3:]
    require(assigned["member"] == member and cleanup["job"] == w.digest(directory / "job.json")
            and header["hz"] == w.TICKS and header["gpu"] == plan["gpu"] == job["env"]["CUDA_VISIBLE_DEVICES"]
            and launch["plan"] == job["plan"] and end["trace"] == windows["etw"]
            and stats == windows["pdh"], "changed copy owner or observation")
    queues = []
    execution = w.execution(w._records(etw), header, ready, end, plan["wddm"]["engines"],
                            gate["report"]["first"], release["qpc"], pid, clocks=clocks, copy_packets=queues)
    require(execution == windows["dxg"], "queue export changed execution evidence")
    intervals = [(a["qpc"], b["qpc"]) for a, b in zip(marks[5:-3:2], marks[6:-3:2], strict=True)]
    digest = sha256()

    def records():
        with trace.open("rb") as stream:
            for line in stream:
                require(line.endswith(b"\n"), "torn profiler record")
                digest.update(line)
                yield json_value(line)

    result = coverage(records(), plan_sha=job["plan"], pid=pid, birth=birth, gpu=plan["gpu"],
                      launch=launch["qpc"], windows=intervals, cleanup=cleanup["qpc"], copy_queues=queues)
    require(digest.hexdigest() == job["cupti_sha256"] and len(intervals) == len(w.SLOTS)
            and result["control"]["open"][-1] >= assigned["qpc"], "changed capture or early CUDA start")
    # The model counts logical traffic, including resident placement on
    # the first request. DtoD copies are outside these two counters.
    sent = received = 0
    with (directory / "reports.jsonl").open("rb") as reports:
        for slot, row, trace_row in zip(w.SLOTS, result["requests"], job["traces"], strict=True):
            raw = reports.readline()
            require(sha256(raw).hexdigest() == trace_row["output_sha256"], "changed CUDA report")
            total = json_value(raw)["cuda"]["total"]
            row.update(case=plan["cases"][slot]["name"], request_sha256=trace_row["request_sha256"],
                       logical_upload=total["upload_bytes"] - sent, logical_download=total["download_bytes"] - received)
            sent, received = total["upload_bytes"], total["download_bytes"]
            row["upload_delta"] = row["directions"]["HtoD"]["bytes"] - row["logical_upload"]
            row["download_delta"] = row["directions"]["DtoH"]["bytes"] - row["logical_download"]
        require(not reports.read(1), "extra CUDA report")
    result.update(device_execution_covered=True, trace_sha256=job["cupti_sha256"],
                  job_sha256=cleanup["job"], windows_reasons=windows["reasons"],
                  logical_bytes_match=all(not r["upload_delta"] and not r["download_delta"]
                                          for r in result["requests"]))
    return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Replay a retained Qwen4 CUPTI diagnostic without CUDA.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True, help="expected plan SHA-256")
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    plan_bytes = (root.parent / "plan.json").read_bytes()
    require(sha256(plan_bytes).hexdigest() == args.sha256, "changed worker plan")
    frozen = json_value(plan_bytes)
    original_job = json_value((root / "job.json").read_bytes())
    monitor = json_value((root / "smi.json").read_bytes())
    observation = w.verify(root, frozen, original_job, monitor)
    print(json.dumps(verify(root, frozen, original_job, observation, monitor["before_mib"]), allow_nan=False))
