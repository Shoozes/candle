"""Offline discriminator for one isolated CUDA upload. No capture or LTS entry point.

The HtoD is fixed in advance. The DtoH is for integrity only. A separate
D3D12 queue checks log delivery, never the duration of a CUDA operation.
"""
from hashlib import sha256

import cuda_copy as cuda
import wddm_timing as w
from eval_packet import json_value
from intake import require
from wddm_clock import ClockSeries


NS = cuda.QPC_NS
HZ = 10**9 // NS
BURST_TICKS = HZ * 30 // 1000
KEYWORDS = 0x4004843
FILES = ("owner.json", "armed.json", "measured.json", "job.json", "smi.json",
         "counters.jsonl", "dxg.jsonl", "supplement.jsonl", "isolation.json")


def _one(items, reason):
    values = list(items)
    require(len(values) == 1, reason)
    return values[0]


def _supplement(rows, trace, head, end):
    """The 178/180 records share the primary observer's aliases, nonce and drain."""
    first, *body, last = rows
    require(first[:3] == trace[0][:3] and head["qpc"] <= first[3] <= trace[0][3]
            and first[4:] == [KEYWORDS] and last[0] == "end"
            and trace[-1][3] <= last[1] <= end["qpc"]
            and last[2:] == trace[-1][15:17] + [len(body), 0, 0], "stale or lost queue events")
    sizes = {178: 7, 179: 7, 180: 7, 185: 9, 262: 10, 263: 11, 431: 10, 452: 5}
    previous = 0
    for row in body:
        require(all(type(v) is int for v in row) and len(row) == sizes.get(row[1])
                and previous <= row[0] <= last[2] and trace[0][3] <= row[2] <= trace[-1][3],
                "invalid queue sidecar")
        previous = row[0]
    return body


def _submission(target, queues, events, left, right):
    # 450 can arrive after the issuing API returns. Use the 178 submission
    # during the call, then require both the sequence and the progress fence.
    pkt = cuda.packet_for(target, queues)
    parent, serial = pkt["parent"], pkt["serial"]
    owners = {q["parent"] for q in queues}
    require(len(owners) == len(queues) and all(q["retired"] for q in queues),
            "open or recycled copy queue")
    require([(q["parent"], n) for q in queues for n, a, b in q["packets"]
             if a < right and b > left] == [(parent, serial)], "other worker copy in isolation window")
    start, stop = target["api_ns"]
    sub = _one((e for e in events if e[1] == 178 and e[3] in owners and left < e[2] < right),
               "missing or competing copy submission")
    _, _, submitted, queue, kind, sequence, fence = sub
    require(queue == parent and kind == 0 and fence == serial > 0 and sequence > 0
            and start <= submitted * NS <= stop, "wrong issuing call or fence")
    scope = [e for e in events if e[1] in (178, 179, 180) and e[3] == parent]
    require(sum(e[1] == 178 and (e[5] == sequence or e[6] == fence) for e in scope) == 1
            and not any(e[1] == 179 and e[5] == sequence for e in scope), "reused submission")
    done = _one((e for e in scope if e[1] == 180 and e[5] == sequence), "missing or repeated completion")
    q = _one((q for q in queues if q["parent"] == parent), "ambiguous queue")
    require(done[4] == kind and done[6] == 0 and sub[0] <= done[0]
            and q["created"] < submitted <= pkt["issued"] < pkt["done"] <= done[2] < q["retired"]
            and done[2] < right, "wrong queue completion")
    return dict(pkt, sequence=sequence, submit_qpc=submitted, complete_qpc=done[2])


def _counter(samples, pid, birth, node, left, issued, ready, right):
    """Two flat readings on each side keep marker and readback traffic out."""
    window = [s for s in samples if left < s["q0"] <= s["q1"] < right]

    def value(s):
        row = _one((v for v in s["values"] if v[0] == pid), "missing worker counter")
        require(row[1] == row[2] == birth, "stale worker counter")
        idx, data = row[3][node]
        require(idx == node and data[0] == "copy", "wrong counter node")
        return data[2]

    counts = [value(s) for s in window]
    require(len(counts) >= 4 and window[1]["q1"] < issued and window[-2]["q0"] > ready
            and counts[0] < counts[-1]
            and all(v == counts[0] for s, v in zip(window, counts) if s["q1"] < issued)
            and all(v == counts[-1] for s, v in zip(window, counts) if s["q0"] > ready),
            "no isolated worker copy delta")
    return counts[-1] - counts[0]


def _clocks(burst, samples, node, left, issued, returned, query):
    """Bracket each GPU tick, including the full uncertainty of both Windows calls."""
    require(2 <= len(burst) <= 65536 and left < burst[0][1] <= burst[0][5] < issued
            and issued <= returned < burst[-1][1] <= burst[-1][5] < query
            and burst[-2][5] < burst[0][5] + BURST_TICKS <= burst[-1][5], "missing clock burst")
    # Cross-check frequency, epoch and drift with the continuous all-node reader.
    # Interleaved calls on different threads need not have disjoint call envelopes.
    a, b = burst[0][1], burst[-1][5]
    points = [s["clocks"][node] for s in samples]
    prior = [p for p in points if p[5] < a]
    following = [p for p in points if p[1] > b]
    require(prior and following, "missing independent clock bookends")
    series = ClockSeries(1, HZ)
    for idx, lo, cpu, stamp, freq, hi in (prior[-1], *burst, following[0]):
        require(type(idx) is int and idx == node, "wrong calibration node")
        series.add([[0, lo, cpu, stamp, freq, hi]], lo, hi)
    for _, lo, _, stamp, _, hi in points:
        if a <= lo and hi <= b:
            first, last = series.bounds(0, stamp)
            require(first <= hi and last is not None and last >= lo, "incompatible scheduler clocks")
    return series


def _interval(target, pkt, runs, series, burst):
    # A packet envelope and a PDH delta do not establish either endpoint.
    candidates = []
    for run in runs:
        if run["node"] != pkt["node"]:
            continue
        first, last = run["gpu_ticks"]
        if last < burst[0][3] or first > burst[-1][3]:
            continue
        lo, latest = series.bounds(0, first)
        earliest, hi = series.bounds(0, last)
        require(lo and hi is not None and run["gpu_hz"] == burst[0][4]
                and run["start_qpc"][0] <= latest and lo <= run["start_qpc"][1]
                and run["end_qpc"][0] <= hi and earliest <= run["end_qpc"][1],
                "unbounded or inconsistent running interval")
        if lo < pkt["done"] and hi > pkt["issued"]:
            require(run["lifetime"] == pkt["lifetime"], "competing worker context")
            candidates.append((first, last, lo, latest, earliest, hi))
    first, last, lo, latest, earliest, hi = _one(candidates, "missing or competing worker execution")
    require(burst[0][3] <= first < last <= burst[-1][3]
            and pkt["issued"] <= lo <= latest < earliest <= hi <= pkt["done"]
            and latest * NS <= target["begin_ns"] < target["end_ns"] <= earliest * NS,
            "copy outside guaranteed running interval")
    return dict(gpu_ticks=[first, last], start_qpc=[lo, latest], end_qpc=[earliest, hi])


def _isolation(doc, head, pid, birth, measured, target):
    require(doc["identity"] == [head["binding"], head["nonce"], pid, birth,
                                head["luid"], head["physical"], head["hz"]] and head["hz"] == HZ,
            "stale isolation evidence")
    left, sent, ready, flush = doc["gates"]
    for row, tag in zip(doc["gates"], ("left", "sent", "ready", "normal"), strict=True):
        require(row[:3] == [tag, head["nonce"], pid] and all(type(x) is int for x in row[2:]),
                "wrong gate identity")
    front, call, back, *_ = sorted((r for r in measured[-1] if r[0] == "api"), key=lambda r: r[2])
    require(len(left) == 4 and sent[3:] == measured[4][3:5] and ready[5:] == [0]
            and front[2] <= target["event_ns"][0] <= left[3] * NS < sent[3] * NS <= call[2]
            and sent[4] <= ready[3] <= ready[4] and target["end_ns"] < ready[3] * NS
            and ready[4] * NS < back[2] <= target["event_ns"][1], "unisolated upload")
    require(measured[5][8] <= flush[3] <= flush[4] and flush[5:] == [12, 0, 0]
            and len(measured[-1]) == 12, "incomplete normal CUPTI delivery")
    return left[3], sent[3], ready[3], ready[4], back[2] // NS


def _execution(trace, marks, layout, stats, pid, clocks):
    packets, runs = [], []
    dx = w.execution(iter(trace), marks[0], marks[1], marks[-1], layout, stats["first"],
                     marks[-2]["qpc"], pid, clocks=clocks, copy_packets=packets, copy_runs=runs)
    return packets, runs, dx


def _lifetime(trace, head, pid, packet):
    """Rundown records alone cannot identify a freshly created worker."""
    ctx, node, parent = packet["context"], packet["node"], packet["parent"]

    def event(kind, index, key):
        return _one((e for e in trace if e[0] == kind and e[index] == key), "ambiguous object lifetime")

    start, stop = event(30, 2, ctx), event(31, 2, ctx)
    dev = start[3]
    opened, closed = event(27, 2, dev), event(28, 2, dev)
    adapter = event(110, 2, opened[3])
    aliases = event(433, 2, ctx)
    begin, end = event(422, 4, parent), event(423, 4, parent)
    require(adapter[3:] == [0x10de, head["luid"]] and opened[4] == pid
            and closed[2:] == opened[2:] and start[4] == node and stop[2:] == start[2:]
            and begin[3:] == end[3:] == [ctx, parent] and aliases[-1] > 0
            and opened[1] <= start[1] <= aliases[1] <= begin[1] < packet["submit_qpc"]
            < packet["complete_qpc"] < end[1] <= stop[1] <= closed[1], "wrong owner lifetime")
    require(sum(e[0] == 433 and aliases[-1] in e[2:] for e in trace) == 1, "recycled scheduler alias")
    return aliases[-1]


def _sentinels(data, head, pid, node, left, flushed, runs):
    """Require the two surrounding Direct3D COPY queries on a distinct PID.

    Tail traffic gives a buffered log an opportunity to report the second
    bookend. Delivery must actually be observed, regardless of volume.
    """
    parent, born, luid, vendor, device, mask, kind, supported, freq, hz, start, stop, count = data["meta"]
    rows = data["rows"]
    require(parent == head["parent"] != pid and born == head["born"] and luid == head["luid"]
            and (vendor, device, mask, kind, supported, freq, hz) == (0x10de, 0x2684, 1, 3, 1, 10**9, HZ)
            and len(rows) == count == 2049 and start < rows[0][1] < rows[0][21] < left
            < flushed < rows[1][1] and rows[-1][21] < stop, "wrong Windows control identity or order")
    previous = start
    for i, row in enumerate(rows):
        require(len(row) == 22 and all(type(n) is int for n in row) and row[0] == i
                and previous <= row[1] < row[21] and row[20] == 256 << 10
                and row[1] <= row[2] <= row[5] <= row[6] <= row[7] <= row[8]
                <= row[11] <= row[12] <= row[13] <= row[16] <= row[19] <= row[21]
                and 0 < row[4] < row[9] < row[10] < row[14] < row[15] < row[18],
                "incomplete Windows control")
        previous = row[21]
    matches = []
    for lo, hi in (rows[0][14:16], rows[1][9:11]):
        matches.append(_one((r for r in runs if r["node"] == node and r["gpu_hz"] == freq
                             and r["gpu_ticks"][0] <= lo < hi <= r["gpu_ticks"][1]),
                            "missing or ambiguous Windows bookend"))
    require(matches[0]["lifetime"] == matches[1]["lifetime"]
            and matches[0]["gpu_ticks"][1] < matches[1]["gpu_ticks"][0], "unrelated Windows bookends")
    return [m["gpu_ticks"] for m in matches]


def _monitor(plan, job, marks, smi, pid):
    samples, count = smi["samples"], smi["count"]
    head, launch, cleanup = marks[0], marks[2], marks[6]
    require(job["capabilities"] == plan["capabilities"] and job["timeout_seconds"] == 45
            and 0 < cleanup["qpc"] - launch["qpc"] <= 45 * HZ
            and 0 <= job["cleanup"]["elapsed_ms"] <= job["cleanup"]["release_ms"] <= 15000
            and smi["sampler"] == w.sampler_binding(plan, head["parent"], head["born"])
            and 0 < count < len(samples) and smi["minimum_free_mib"] == min(s[1] for s in samples)
            and smi["after_mib"] == samples[-1][1] and all(a[0] < b[0] for a, b in zip(samples, samples[1:]))
            and any(pid in row[2] for row in samples[:count]) and pid not in samples[-1][2]
            and not {"GPU sampling gap", "running reserve or deadline violated",
                     "missing GPU telemetry"}.intersection(smi["reasons"])
            and all(b[0] - a[0] <= 5 for a, b in zip(samples, samples[1:])), "unverified worker monitor")


def verify(directory, plan_path, plan_sha, seal_sha):
    """Reopen a sealed model-free capture. Never credit a launch, even on a match."""
    raw = plan_path.read_bytes()
    seal = (directory / "seal.json").read_bytes()
    require(sha256(raw).hexdigest() == plan_sha and sha256(seal).hexdigest() == seal_sha, "stale input pin")
    plan, sealed = json_value(raw), json_value(seal)
    require(plan["paired"] == {"target": "first-HtoD", "node": 4, "version": 1}
            and plan["inference"] is False and plan["formal_authorized"] is False
            and plan["capabilities"]["wddm"] == 3200 and plan["capabilities"]["hardware_scheduling_enabled"] is True
            and plan["driver"] == "621.47" and len(plan["wddm"]["engines"]) == 15 and plan["retries"] == 0
            and sealed["plan"] == plan_sha, "wrong capture profile")

    def check_files():
        require(sealed["files"] == {name: w.digest(directory / name) for name in FILES},
                "missing or changed capture file")

    check_files()
    # Reuse the full Job, memory, stream, topology, payload, ETW and exit checks.
    base = cuda.verify(directory, plan, plan_sha)
    job = json_value((directory / "job.json").read_bytes())
    pid = base["pid"]
    birth = w._birth(job["members"][0])
    stats, marks, _, clocks = w._read_counters(directory / "counters.jsonl", plan, sealed["files"]["owner.json"],
                                              (pid, birth), job["before_mib"])
    head = marks[0]
    smi = json_value((directory / "smi.json").read_bytes())
    _monitor(plan, job, marks, smi, pid)
    doc = json_value((directory / "isolation.json").read_bytes())
    measured = json_value((directory / "measured.json").read_bytes())
    trace = list(w._records(directory / "dxg.jsonl"))
    events = _supplement(list(w._records(directory / "supplement.jsonl")), trace, head, marks[-1])
    layout, node = plan["wddm"]["engines"], plan["paired"]["node"]
    queues, runs, dx = _execution(trace, marks, layout, stats, pid, clocks)
    # A second process deliberately exercises the log. The ordinary report
    # covers its queues and every marker and readback, whereas this check
    # pairs only the isolated upload. Keep every exclusion in the report.
    require(set(dx["reasons"]) <= {"foreign device transition", "foreign hardware queue",
                                   "foreign scheduler execution", "hardware execution not time-bound"},
            "ambiguous or incomplete scheduler history")
    require(set(stats["reasons"]) <= {"foreign engine execution", "unattributed PID transition"},
            "unusable worker counter history")
    target = base["copies"][0]
    left, issued, query, ready, right = _isolation(doc, head, pid, birth, measured, target)
    require(doc["gates"][-1][4] <= marks[5]["qpc"], "late CUPTI drain")
    pkt = _submission(target, queues, events, left, right)
    require(pkt["node"] == node and layout[node] == "copy", "unexpected copy engine")
    alias = _lifetime(trace, head, pid, pkt)
    samples = [s for s in w._records(directory / "counters.jsonl") if s["event"] == "sample"]
    delta = _counter(samples, pid, birth, node, left, issued, ready, right)
    series = _clocks(doc["burst"], samples, node, left, issued, measured[4][4], query)
    interval = _interval(target, pkt, runs, series, doc["burst"])
    _, sentinels, _ = _execution(trace, marks, layout, stats, head["parent"], clocks)
    edges = _sentinels(doc["windows"], head, pid, node, left, doc["gates"][-1][4], sentinels)
    require(edges[0][1] < interval["gpu_ticks"][0] < interval["gpu_ticks"][1] < edges[1][0],
            "worker outside Windows bookends")
    check_files()
    return dict(control_only=True, timing_valid=False, pid=pid, birth=birth, node=node,
                os_context=alias, windows_bookends=edges, burst_reads=len(doc["burst"]),
                cupti_ns=[target["begin_ns"], target["end_ns"]], correlation=target["correlation"],
                packet=pkt, independent=interval, delta_100ns=delta, monitor_reasons=smi["reasons"],
                pdh_reasons=stats["reasons"], dxg_reasons=dx["reasons"])
