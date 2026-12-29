"""Offline, packet-only diagnostic for one isolated upload with HAGS disabled.

Software scheduling links QueuePacket to DmaPacket by context and sequence.
ETW event times alone cannot satisfy the independent GPU timestamp gate.
"""
import json
from hashlib import sha256
from struct import Struct

import paired_copy as pair
from eval_packet import json_value
from intake import require
from paired_copy import cuda, w


# Microsoft-Windows-DxgKrnl, packed x64 payloads. Separate packet types and
# sequence numbers from the CUDA correlation ID and the progress fence.
_LAYOUT = {
    175: (1, Struct("<QQIQIQI")),     # DMA start
    176: (0, Struct("<QIQII")),       # DMA stop
    177: (1, Struct("<QIQIIIQIQ")),   # DMA interrupt
    178: (1, Struct("<QIIQIIIQQQ")),  # queue submit
    179: (0, Struct("<QII")),         # queue info
    180: (1, Struct("<QIIIIQ")),      # queue retire
}
_SIZE = {175: 9, 176: 8, 177: 10, 178: 7, 179: 6, 180: 8}
FORMAT = "dxg-dma-x64-v1"
FILES = (*pair.FILES, "dma.jsonl")


def decode(ordinal, kind, version, qpc, payload, alias):
    """Project one x64 packet using the primary trace's ordinal and handle map.

    The ordinal counts preceding primary events, excluding inner scheduler
    entries. Never persist raw object, buffer, process or fault addresses.
    """
    require(type(kind) is int and kind in _LAYOUT, "unknown DMA event")
    expected, layout = _LAYOUT[kind]
    require(type(version) is int and version == expected and len(payload) == layout.size,
            "unsupported DxgKrnl packet ABI")

    def token(handle):
        key = alias(handle)
        require(type(key) is int and 0 < key <= 65537, "expected a local handle alias")
        return key

    context, *data = layout.unpack(payload)
    prefix = [ordinal, kind, qpc, token(context)]
    if kind == 175:
        queue, packet, serial, seq, _, quantum = data
        return [*prefix, packet, seq, serial, token(queue), quantum]
    if kind == 176:
        packet, serial, seq, preempted = data
        return [*prefix, packet, seq, serial, preempted]
    if kind == 177:
        packet, serial, seq, interrupt, quantum, address, flags, process = data
        return [*prefix, packet, seq, serial, interrupt, quantum, int(bool(address or flags or process))]
    if kind == 178:
        return [*prefix, data[0], data[1], data[-1]]
    if kind == 179:
        return [*prefix, *data]
    return [*prefix, *data[:4]]


def _events(rows, trace, supplement):
    """Cross-check every primary DMA boundary and supplemental queue record."""
    require(2 <= len(rows) <= 2_000_002 and rows[0] == [*supplement[0], FORMAT, list(_LAYOUT)]
            and rows[-1] == [*supplement[-1][:4], len(rows)-2, 0, 0], "wrong DMA session or drain")
    # Both projections must come from the same callbacks, including traffic
    # outside the isolation interval. Do not pair by nearest timestamps.
    # execution() validates the inner rows of a scheduling log. They count
    # towards the record total but have no callback ordinal of their own.
    primary = (row for row in trace[1:-1] if row[0] != 0)
    dma = ((i, row) for i, row in enumerate(primary) if row[0] in (175, 176))
    queue = (row for row in supplement[1:-1] if row[1] in (178, 179, 180))
    previous = 0
    for row in rows[1:-1]:
        require(isinstance(row, list) and len(row) >= 2 and all(type(v) is int and 0 <= v < 2**64 for v in row)
                and len(row) == _SIZE.get(row[1]), "invalid DMA sidecar row")
        ordinal, kind, qpc, ctx, packet, seq, *rest = row
        require(previous <= ordinal <= trace[-1][15] and trace[0][3] <= qpc <= trace[-1][3]
                and 0 < ctx <= 65537 and max(packet, seq) < 2**32, "invalid DMA ordering or context")
        previous = ordinal + int(kind in (175, 176))
        if kind in (175, 176):
            require(next(dma, None) == (ordinal, [kind, qpc, ctx, rest[0]]), "unbound DMA boundary")
        elif kind in (178, 179, 180):
            require(next(queue, None) == [*row[:6], rest[0] if kind == 178 else 0],
                    "unbound queue notification")
    require(next(dma, None) is None and next(queue, None) is None, "incomplete DMA projection")
    return rows[1:-1]


def _copy_contexts(trace, marks, pid, layout):
    """Resolve devices at context creation. A device alias can later be reused."""
    head, launch, cleanup = marks[0], marks[2]["qpc"], marks[6]["qpc"]
    card = pair._one((e[2] for e in trace if e[0] == 110 and e[3:] == [0x10de, head["luid"]]),
                     "unknown physical adapter")
    devices, contexts, copies = {}, {}, {}
    retired = {}
    for kind, when, *data in trace[1:-1]:
        if kind in (27, 29):
            dev, adapter, owner = data
            require(retired.get(dev, 0) < when, "overlapping device lifetimes")
            devices[dev] = (adapter, owner, kind, when)
        elif kind == 28:
            dev, adapter, owner = data
            require(max(devices[dev][3], retired.get(dev, 0)) < when, "backdated device retirement")
            if (adapter, owner) == (card, pid):
                require(devices[dev][2] == 27 and launch < devices[dev][3] < when <= cleanup
                        and dev not in contexts.values(), "invalid worker device lifetime")
            retired[dev] = when
            del devices[dev]
        elif kind in (30, 32):
            ctx, dev, node = data
            adapter, owner, opened, created = devices[dev]
            if (adapter, owner) == (card, pid):
                require(opened == 27 and kind == 30 and launch < created < when and 0 <= node < len(layout),
                        "stale worker device")
                contexts[ctx] = dev
                if layout[node] == "copy":
                    copies[ctx] = [node, when, None]
        elif kind == 31 and data[0] in contexts:
            ctx, dev, node = data
            require(contexts.pop(ctx) == dev, "wrong worker device")
            retired[dev] = max(when, retired.get(dev, 0))
            if ctx in copies:
                require(copies[ctx][0] == node and copies[ctx][1] < when, "wrong copy context")
                copies[ctx][2] = when
    require(copies and not contexts and all(dev[:2] != (card, pid) for dev in devices.values()),
            "missing or open worker context")
    return copies


def _isolated(events, contexts, left, right):
    """Reject even a second packet whose two endpoints straddle the window."""
    pending, window = {}, []
    for row in events:
        _, kind, when, ctx, packet, seq, *rest = row
        if ctx not in contexts:
            require(kind != 175 or row[7] not in contexts, "foreign DMA on worker queue")
            continue
        require(contexts[ctx][1] < when < contexts[ctx][2], "stale copy context")
        dma = kind <= 177
        key = (ctx, dma, rest[0] if dma else seq)
        if kind in (175, 178):
            require(key not in pending, "duplicate worker packet")
            pending[key] = (when, packet, seq)
        else:
            require(key in pending, "orphan worker packet")
            start, expected, sequence = pending[key]
            require((packet, seq) == (expected, sequence) and start <= when, "unmatched DMA sequence")
            if kind in (176, 180):
                del pending[key]
                if start <= right and when >= left:
                    require(left < start < when < right, "packet crosses isolation boundary")
        if left <= when <= right:
            window.append(row)
    require(not pending, "unclosed worker packet")
    return window


def _match(events, contexts, node, target, left, right):
    # Restrict this control to a direct context and a single uninterrupted
    # DMA packet. A multi-packet submission needs a different proof.
    window = _isolated(events, contexts, left, right)
    require([e[1] for e in window] in ([178, 175, 176, 180], [178, 175, 177, 176, 180]),
            "missing, interrupted or ambiguous copy packets")
    submit, start, *info, stop, retire = window
    ctx, seq = submit[3], submit[5]
    require(ctx in contexts and contexts[ctx][0] == node and start[7] == ctx and seq > 0
            and all(e[3] == ctx and e[5] == seq for e in window), "wrong copy queue or sequence")
    require(submit[4] == retire[4] == 0 and retire[6:] == [0, 0], "preempted or timed out queue")
    # Only the isolated client buffer profile. Exclude paging and preemption.
    require(start[4] == 0 and start[6] > 0 and start[8] == 0 and stop[7] == 0
            and start[4:7] == stop[4:7], "unmatched or preempted DMA")
    if info:
        require(info[0][4:7] == start[4:7] and info[0][7:] == [1, 0, 0], "DMA fault or interrupt")
    require([e for e in events if e[3] == ctx and
             (e[5] == seq or (e[1] <= 177 and e[6] == start[6]))] == window,
            "reused DMA or submission identity")
    require(contexts[ctx][1] < submit[2] and retire[2] < contexts[ctx][2]
            and all(a[2] < b[2] for a, b in zip(window, window[1:]))
            and target["api_ns"][0] <= submit[2] * pair.NS <= target["api_ns"][1]
            and start[2] * pair.NS <= target["begin_ns"] < target["end_ns"] <= stop[2] * pair.NS,
            "packet outside issuing call, lifetime or copy interval")
    return dict(context=ctx, sequence=seq, dma_id=start[6], packet_qpc=[start[2], stop[2]])


def verify(directory, plan_path, plan_sha, seal_sha):
    """Return a diagnostic packet binding only. This reader cannot admit LTS."""
    raw = plan_path.read_bytes()
    seal = (directory / "seal.json").read_bytes()
    require(sha256(raw).hexdigest() == plan_sha and sha256(seal).hexdigest() == seal_sha,
            "stale DMA input pin")
    plan, sealed = json_value(raw), json_value(seal)
    caps, layout = plan["capabilities"], plan["wddm"]["engines"]
    require(plan["paired"] == {"target": "first-HtoD", "node": 4, "version": 2}
            and type(plan["paired"]["node"]) is int and type(plan["paired"]["version"]) is int
            and plan["inference"] is False and plan["formal_authorized"] is False
            and caps["wddm"] == 3200 and caps["hardware_scheduling_enabled"] is False
            and caps["hardware_scheduling_supported"] is True and type(caps["capabilities"]) is int
            and 0 < caps["capabilities"] < 2**32 and caps["capabilities"] & 3 == 1
            and plan["driver"] == "621.47" and len(layout) == 15 and layout[4] == "copy"
            and plan["retries"] == 0 and sealed["plan"] == plan_sha, "wrong DMA capture profile")

    def check_files():
        require(sealed["files"] == {name: w.digest(directory / name) for name in FILES},
                "missing or changed DMA evidence")

    check_files()
    base = cuda.verify(directory, plan, plan_sha)
    job = json_value((directory / "job.json").read_bytes())
    pid, birth = base["pid"], w._birth(job["members"][0])
    stats, marks, _, _ = w._read_counters(directory / "counters.jsonl", plan, sealed["files"]["owner.json"],
                                         (pid, birth), job["before_mib"])
    pair._monitor(plan, job, marks, json_value((directory / "smi.json").read_bytes()), pid)
    require(set(stats["reasons"]) <= {"foreign engine execution", "unattributed PID transition"}
            and set(base["dxg"]["reasons"]) <= {"foreign device transition", "foreign scheduler execution"},
            "incomplete worker counters or context history")
    trace = list(w._records(directory / "dxg.jsonl"))
    require(not any(e[0] in (422, 423, 424, 432, 450, 451) for e in trace),
            "hardware scheduling events in software trace")
    supplement = list(w._records(directory / "supplement.jsonl"))
    pair._supplement(supplement, trace, marks[0], marks[-1])
    events = _events(list(w._records(directory / "dma.jsonl")), trace, supplement)
    contexts = _copy_contexts(trace, marks, pid, layout)
    target = base["copies"][0]
    doc = json_value((directory / "isolation.json").read_bytes())
    measured = json_value((directory / "measured.json").read_bytes())
    left, issued, query, ready, right = pair._isolation(doc, marks[0], pid, birth, measured, target)
    require(doc["gates"][-1][4] <= marks[5]["qpc"], "late CUPTI drain")
    node = plan["paired"]["node"]
    packet = _match(events, contexts, node, target, left, right)
    samples = [s for s in w._records(directory / "counters.jsonl") if s["event"] == "sample"]
    delta = pair._counter(samples, pid, birth, node, left, issued, ready, right)
    pair._clocks(doc["burst"], samples, node, left, issued, measured[4][4], query)
    check_files()
    return dict(control_only=True, timing_valid=False, independent_gpu_timing=False,
                plan=plan_sha, seal=seal_sha, luid=marks[0]["luid"], gpu=marks[0]["gpu"],
                pid=pid, birth=birth, node=node, correlation=target["correlation"],
                cupti_ns=[target["begin_ns"], target["end_ns"]], packet=packet, delta_100ns=delta)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--seal-sha256", required=True)
    args = parser.parse_args()
    try:
        result = verify(args.directory, args.plan, args.plan_sha256, args.seal_sha256)
    except (ValueError, KeyError, IndexError, TypeError, StopIteration, OSError) as exc:
        parser.error(f"DMA replay refused ({exc})")
    print(json.dumps(result, sort_keys=True))
