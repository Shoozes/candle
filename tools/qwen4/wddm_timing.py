"""Fail-closed WDDM evidence checks for a single Windows LTS launch."""
from collections import defaultdict, deque
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain, groupby, islice
import json
from pathlib import Path

from eval_packet import json_value
from intake import require
from lts_worker import check_event, check_events_against_result
from resident_experts import gpu_timing_errors
from single_worker import Ticket, check_isolation
from wddm_clock import ClockSeries
from wddm_sensor import Recording, clock, digest, process_times


# The x64 provider reports PERF_100NSEC_TIMER. Compare raw running time,
# never rounded utilization or a sum of percentages across physical nodes.
TIMER = 0x20510500
TICKS = 10_000_000
GPU_MIN = 21504
RESERVE = 2048
MAX_DROP = 16384
DIAGNOSTIC = "dev-blocks"
SHARED = "shared-desktop-dev-blocks-v2"
SLOTS = (0, 2)


def diagnostic(plan, phase):
    """The one cold primer and one warm case can never qualify a suite."""
    if phase != DIAGNOSTIC:
        require("diagnostic" not in plan, "diagnostic plan cannot qualify LTS")
        return False
    require(plan.get("diagnostic") == SHARED and len(plan["cases"]) == 12 and
            [(plan["cases"][i]["name"], plan["cases"][i]["tokens"], plan["cases"][i]["decisions"])
             for i in SLOTS] == [("dev-layout", 4232, 7), ("dev-blocks", 5048, 16)],
            "wrong diagnostic, primer or warm case")
    return True


def admitted_sample(free, utilization, ram, others, shared):
    # Utilization is still recorded for the shared observation. Only an
    # isolated qualification can earn timing credit, even at zero load.
    return (free >= GPU_MIN and ram >= 22 << 30 and others == [] and
            type(utilization) is int and 0 <= utilization <= (100 if shared else 15))


def _sample(row, layout):
    q0, q1 = row["q0"], row["q1"]
    require(0 < q0 < q1 and row["wall"] <= row["wall_end"], "invalid counter times")
    low, high = row.get("pdh_bounds", (row["wall"], row["wall_end"]))
    require(0 < low <= high and max(row["wall_end"], high) - min(row["wall"], low) <= TICKS // 2,
            "disconnected counter timebase")
    total, free, used = row["vram"]
    require(0 < free <= total and 0 <= used <= total and free + used == total,
            "invalid VRAM reading")
    table = {}
    timer = None
    for pid, born, after, nodes in row["values"]:
        require(type(pid) is int and pid > 0 and type(born) is int and 0 < born == after <= row["wall_end"],
                "unidentified or recycled PID")
        require(pid not in table and len(nodes) == len(layout), "ambiguous engine coverage")
        counts = []
        for j, (node, (kind, status, count, wall, stamp, multi)) in enumerate(nodes):
            require(node == j and kind == layout[j], "engine topology changed")
            require(type(status) is int and status in (0, 1) and multi == 1 and
                    type(count) is int and count >= 0, "bad counter status")
            if timer is None:
                # The collection and instance stamps can straddle a system
                # tick. Bind both to this exact call in the same UTC domain.
                timer = wall, stamp
                bias = wall - stamp
                collected = row["collected"] + bias
                require(bias % (60*TICKS) == 0 and
                        (low <= collected <= wall <= high or
                         row["wall"] <= collected <= wall <= row["wall_end"]), "mismatched sensor clocks")
            require(timer == (wall, stamp), "inconsistent counter clocks")
            counts.append(count)
        table[pid] = (born, counts)
    require(table and timer, "empty engine sample")
    return table, bias, free >> 20


def counters(samples, layout, hz, owner=None, before=None):
    """Every interval is bracketed by two reads. Reject ambiguous turnover."""
    require(type(hz) is int and hz > 0 and {"3d", "copy", "videodecode", "videoencode"} <= set(layout),
            "missing WDDM engine classes")
    last = table = offset = None
    seen, problems, active = set(), set(), set()
    first = None
    gap = 0
    n = 0
    for row in samples:
        current, bias, free = _sample(row, layout)
        first = first or row
        n += 1
        if before is None:
            if free < GPU_MIN or row["available"] < 22 << 30:
                problems.add("low admission memory")
        elif free < RESERVE or before - free > MAX_DROP:
            problems.add("VRAM pressure")
        if last is not None:
            dt = row["q1"] - last["q0"]
            gap = max(gap, dt)
            require(row["q0"] > last["q1"] and dt * 2 <= hz, "WDDM sampling gap")
            require(row["wall"] > last["wall_end"] and bias == offset and
                    0 < row["collected"] - last["collected"] <= TICKS // 2 and
                    (row["wall"] - last["wall_end"]) * hz <= dt * TICKS and
                    (row["wall_end"] - last["wall"]) * hz >= (row["q0"] - last["q1"]) * TICKS,
                    "UTC/QPC discontinuity")
            for pid in current.keys() ^ table.keys():
                if not owner or pid != owner[0]:
                    problems.add("unattributed PID transition")
            for pid in current.keys() & table.keys():
                born, values = current[pid]
                old, previous = table[pid]
                require(born == old, "PID reuse")
                for node, (v, start) in enumerate(zip(values, previous, strict=True)):
                    require(v >= start, "backwards GPU counter")
                    if v > start:
                        active.add((pid, node))
                        if owner != (pid, born):
                            problems.add("foreign engine execution")
        if owner and owner[0] in current:
            require(current[owner[0]][0] == owner[1], "wrong worker birth")
        seen.update((pid, data[0]) for pid, data in current.items())
        table, last, offset = current, row, bias
    require(n >= 2, "missing priming samples")
    if owner:
        if owner not in seen or not any(pid == owner[0] for pid, _ in active):
            problems.add("no owner engine execution")
        if owner[0] in table:
            problems.add("worker still in WDDM after release")
    return dict(samples=n, first=first["q1"], last=last["q0"], max_gap_ms=gap*1000/hz,
                active=sorted(active), reasons=sorted(problems))


def _unique(mapping, key, value):
    require(key and key not in mapping, "ambiguous DxgKrnl identity")
    mapping[key] = value


def _scheduled(records, clocks, start, stop, sched, on_node, problems, *, runs=None):
    # A ring can wrap inside a batch and may include older context switches.
    # Rebuild intervals before excluding history. A context active across
    # either endpoint counts, even if both switches arrive after release.
    running = {}
    history = trailing = reordered = 0
    previous = {}
    for node, stamp, context, state, when in records:
        if stamp < previous.get(node, 0):
            reordered += 1
        previous[node] = stamp
    for (node, stamp, context), group in groupby(sorted(records), key=lambda r: r[:3]):
        group = list(group)
        lo, hi = clocks.bounds(node, stamp)
        require(all(lo <= row[4] for row in group), "scheduler stamp after delivery")
        if lo == 0:
            history += len(group)
        if hi is None:
            trailing += len(group)
        key = node, context
        states = [r[3] for r in group]
        if states == [0, 1] and key not in running:
            # Both switches quantized to one tick. Count even a sub-tick
            # run. If already running, the same pair closes then reopens.
            states.reverse()
        elif len(states) > 1 and states != [0, 1]:
            problems.add("ambiguous scheduling state")
        for state in states:
            if state == 1:
                if key in running:
                    problems.add("duplicate scheduling start")
                running[key] = lo, hi, stamp
            elif key in running:
                opened, latest, first_stamp = running.pop(key)
                if opened <= stop and (hi is None or hi >= start):
                    pair = sched.get(context)
                    if not pair or pair[2] != node:
                        problems.add("unknown scheduled engine")
                    else:
                        on_node(pair, "running")
                        # A possible overlap excludes foreign work. Crediting
                        # owner execution needs a positive, bracketed run.
                        if runs is not None:
                            if opened and hi is not None and first_stamp < stamp:
                                runs[pair].append((latest, lo))
                            else:
                                problems.add("ambiguous scheduler interval")
            elif (hi is None or hi >= start) and state == 0:
                problems.add("unmatched scheduling end")
    if any(opened <= stop for opened, _, _ in running.values()):
        problems.add("unclosed scheduler interval")
    return dict(bracketed=len(records) - history - trailing, before=history, after=trailing,
                reordered=reordered)


def _covered(windows, runs):
    # Switches identify a context, not a submission. Never share a run
    # across packets or guess which concurrent sibling queue ran.
    candidates = iter(sorted(runs))
    previous = 0
    for opened, closed in sorted(windows):
        if opened < previous or closed <= opened:
            return False
        previous = closed
        for latest_start, earliest_end in candidates:
            if earliest_end > opened:
                if latest_start >= closed:
                    return False
                break
        else:
            return False
    return True


def execution(stream, header, ready, end, layout, start, stop, owner, *, clocks, prefix=None,
              copy_packets=None):
    """Check real DMA intervals and hardware scheduler context states.

    A hardware queue notification alone is not proof of execution. Reject
    ambiguous foreign work conservatively, including late scheduler data.
    """
    first = next(stream)
    require(first[:3] == ["start", header["nonce"], ready["pid"]] and
            header["qpc"] <= first[3] <= ready["origin"] <= ready["qpc"] < start < stop and
            first[5] == header["hz"] and header["utc"] <= first[4] <= ready["utc"], "stale ETW")
    adapters, devices, contexts, queues, sched, nodes = {}, {}, {}, {}, {}, {}
    require(clocks.qpc_hz == header["hz"] and len(clocks.nodes) == len(layout), "wrong clock topology")
    calibration = clocks.coverage(start, stop)
    pending, records, problems = {}, [], set()
    executing = set()
    n = entries = 0
    footer = None
    queues_seen, scheduled = set(), set()
    retired_contexts, retired_queues, retired_lifetimes = set(), set(), set()
    windows, runs = defaultdict(list), defaultdict(list)
    # Optional diagnostics for the CUDA control. Queue envelopes never
    # count as execution or override an exclusion in the LTS verifier.
    copy_queues = {}
    if copy_packets is not None:
        require(owner and prefix is None and copy_packets == [], "unbound copy observer")
    # The last counter samples and the ETW drain are part of the
    # observation. A short packet there may never increment a PDH sample.
    through = end["qpc"] if prefix is None else stop

    def on_node(pair, source):
        if pair is None:
            problems.add("unknown execution context")
            return
        gpu, pid, node, _ = pair
        if gpu != header["luid"]:
            return
        require(0 <= node < len(layout), "unidentified physical engine")
        if source == "queue":
            queues_seen.add(pair)
        else:
            executing.add((pid, node))
            if source == "running":
                scheduled.add(pair)
        if pid != owner:
            problems.add("foreign hardware queue" if source == "queue" else "foreign scheduler execution")

    for row in stream:
        kind, when, *data = row
        if kind == "end":
            footer = row
            break
        require(all(type(i) is int for i in row) and first[3] <= when <= end["qpc"],
                "bad DxgKrnl timestamp")
        n += 1
        if kind == 110:
            device, vendor, luid = data
            if luid == header["luid"]:
                require(vendor == 0x10DE, "wrong DXGI vendor")
            _unique(adapters, device, luid)
        elif kind == 250:
            device, node, node_type = data
            if adapters.get(device) == header["luid"]:
                require(node not in nodes, "duplicate physical node")
                nodes[node] = node_type
        elif kind in (27, 28, 29):
            dev, card, pid = data
            require(card in adapters, "unknown GPU")
            if kind == 28:
                require(devices.pop(dev, None) == (adapters[card], pid), "orphan device")
            else:
                _unique(devices, dev, (adapters[card], pid))
            if kind != 29 and adapters[card] == header["luid"] and pid != owner and start <= when <= through:
                problems.add("foreign device transition")
        elif kind in (30, 31, 32):
            ctx, dev, node = data
            pair = (*devices[dev], node)
            if kind == 31:
                retired_contexts.add(ctx)
                lifetime = contexts.pop(ctx, ())
                if lifetime[:3] != pair:
                    problems.add("unbound context end")
                else:
                    retired_lifetimes.add(lifetime)
            else:
                if ctx in retired_contexts:
                    problems.add("recycled context handle")
                # Keep a lifetime identity through late scheduler delivery.
                _unique(contexts, ctx, (*pair, n))
        elif kind == 433:
            ctx, _, _, os_handle = data
            if os_handle:
                # Scheduling logs can be delivered after object teardown.
                # Never charge a reused handle to its most recent owner.
                if os_handle in sched:
                    sched[os_handle] = None
                    problems.add("recycled scheduler handle")
                else:
                    sched[os_handle] = contexts.get(ctx)
        elif kind in (422, 423, 424):
            # 450/451 use the parent queue on this ABI. The other
            # handle can repeat across distinct contexts.
            _, ctx, parent = data
            if kind == 423:
                require(parent in queues and queues.pop(parent) == contexts[ctx], "orphan queue")
                retired_queues.add(parent)
                if parent in copy_queues:
                    copy_queues[parent]["retired"] = when
            else:
                if parent in retired_queues:
                    problems.add("recycled hardware queue handle")
                _unique(queues, parent, contexts[ctx])
                gpu, pid, node, lifetime = queues[parent]
                if copy_packets is not None and (gpu, pid) == (header["luid"], owner):
                    require(0 <= node < len(layout), "invalid copy observer node")
                    if layout[node] != "copy":
                        continue
                    _unique(copy_queues, parent, dict(node=node, context=ctx, lifetime=lifetime,
                                                     parent=parent, created=when, retired=None, packets=[]))
        elif kind in (175, 176, 450, 451):
            key, serial = data
            queue = kind >= 450
            tag = (queue, key, serial)
            if kind in (175, 450):
                _unique(pending, tag, (when, (queues if queue else contexts).get(key)))
            else:
                opened, pair = pending.pop(tag, (None, None))
                if opened is None or when < opened:
                    problems.add("unmatched GPU completion")
                elif opened <= through and when >= start:
                    if pair in retired_lifetimes or pair != (queues if queue else contexts).get(key):
                        problems.add("packet crossed handle retirement")
                    if opened == when or when > stop:
                        problems.add("ambiguous or late packet interval")
                    on_node(pair, "queue" if queue else "dma")
                    if queue and pair and pair[:2] == (header["luid"], owner):
                        windows[pair].append((opened, when))
                        if key in copy_queues:
                            copy_queues[key]["packets"].append([serial, opened, when])
        elif kind == 432:
            adapter, node, engine, cpu0, gpu0, cpu1, gpu1, count = data
            require(0 < count <= 2048 and adapter in adapters, "invalid scheduling log")
            local = adapters[adapter] == header["luid"]
            if local:
                require(engine == header["physical"], "wrong scheduled adapter")
                clocks.check_pair(node, cpu0, gpu0, cpu1, gpu1, when)
            for _ in range(count):
                entry = next(stream)
                tag, stamp, context, state = entry
                entries += 1
                require(all(type(i) is int for i in entry) and tag == 0 and stamp > 0 and context > 0
                        and state in range(4), "invalid scheduling event")
                if local:
                    records.append((node, stamp, context, state, when))
        else:
            raise ValueError("unreviewed DxgKrnl record")
    if prefix is None:
        require(footer and len(footer) == 19 and next(stream, None) is None and
                footer[1] == ready["origin"] and stop <= footer[2] <= footer[3] <= end["qpc"]
                and first[4] < footer[4] <= end["utc"] and footer[5:15] == [0] * 10 and
                footer[15:17] == [n, n + entries] and footer[17] > 0 and footer[18] == 1,
                "missing, lost or undrained ETW")
    else:
        require(footer is None and owner is None and prefix == [stop, n, n + entries, 0, 0, 0, 0],
                "missing or lost ETW prefix")
    require(list(adapters.values()).count(header["luid"]) == 1 and sorted(nodes) == list(range(len(layout))),
            "incomplete adapter coverage")
    for i, kind in enumerate(layout):
        expected = {"3d": 1, "videodecode": 2, "videoencode": 3, "copy": 6}.get(kind)
        if expected is not None:
            require(nodes[i] == expected, "engine mismatch")
    local = {key: pair for key, pair in sched.items() if pair and pair[0] == header["luid"]}
    calibration.update(_scheduled(records, clocks, start, through, local, on_node, problems, runs=runs))
    if pending:
        problems.add("unclosed GPU packets")
    if owner is not None and not any(pid == owner for pid, _ in executing):
        problems.add("no ETW execution for worker")
    if queues_seen - scheduled or any(not _covered(packets, runs[pair]) for pair, packets in windows.items()):
        problems.add("hardware execution not time-bound")
    if copy_packets is not None:
        copy_packets.extend(copy_queues.values())
    return dict(events=n, schedule_entries=entries, clocks=calibration,
                execution=[list(item) for item in sorted(executing)], reasons=sorted(problems))


def worker_birth(pid):
    return process_times()[pid]


def _birth(member):
    # The Job runner retains 100 ns ticks in its UTC timestamp.
    text = member["created_at_utc"]
    epoch = datetime(1601, 1, 1, tzinfo=timezone.utc)
    delta = datetime.fromisoformat(text) - epoch
    return (delta.days*86400 + delta.seconds)*TICKS + delta.microseconds*10 + int(text[-2])


def _records(path):
    with path.open("rb") as f:
        for line in f:
            require(line.endswith(b"\n"), "torn witness record")
            # DxgKrnl emits only flat arrays. Avoid instantiating a keyed
            # object decoder for each packet on the prelaunch deadline.
            if line.startswith(b"["):
                yield json.loads(line.decode("ascii"))
            else:
                yield json_value(line)


def recorder(directory, plan):
    spec = plan.get("wddm")
    require(isinstance(spec, dict), "missing Windows timing manifest")
    observer = Path(spec["observer"])
    require(observer.is_absolute() and observer.resolve(strict=True) == observer,
            "unbound ETW observer")
    for path in (observer, Path(__file__).resolve(), Path(__file__).with_name("wddm_sensor.py").resolve(),
                 Path(__file__).with_name("wddm_clock.py").resolve(), Path(__file__).with_name("wddm_trace.cpp").resolve()):
        require(digest(path) == plan["pins"].get(str(path)), f"missing or stale WDDM pin {path.name}")
    background = ()
    if diagnostic(plan, directory.name):
        background = spec["background"]
        require(background and process_times()[4] == spec["system_birth"], "changed system identity")
        for path in background:
            require(Path(path).is_absolute() and digest(path) == plan["pins"].get(path),
                    "unbound WDDM desktop image")
    return Recording(directory, plan["gpu"], observer, plan["pins"][str(observer)],
                     digest(directory / "owner.json"), background)


def _preflight_clocks(points, spec, hz, prefix, tail, end):
    clocks = ClockSeries(len(spec["engines"]), hz)
    for row in points:
        clocks.add(row["clocks"], row["q0"], row["q1"])
    # FLUSH is a delivery checkpoint, not a GPU timestamp. Read the GPU
    # again afterwards so even entries delivered at the boundary are covered.
    clocks.add(tail, prefix[0], end)
    return clocks


def _admission(points, spec, hz, events, shared):
    report = counters(points, spec["engines"], hz)
    report["active"] = [list(item) for item in report["active"]]
    if shared:
        # A shared diagnostic still needs the original compute-process
        # admission, checked clocks, memory and reviewed active desktops.
        require("low admission memory" not in report["reasons"], "low admission memory")
        births = {pid: born for row in points for pid, born, _, _ in row["values"]}
        active = {pid for pid, _ in report["active"] + events["execution"] if pid}
        require(active <= births.keys(), "active WDDM process missed by sampling")
        bound = {(p["pid"], p["born"], p["path"]) for p in spec.get("instances", [])}
        specific = {path for _, _, path in bound}
        for row in points:
            reviewed = {(pid, born) for pid, born, path in row["reviewed"] if path in spec["background"]
                        and (path not in specific or (pid, born, path) in bound)}
            reviewed.add((4, spec["system_birth"]))
            for pid, born, _, _ in row["values"]:
                if pid in active:
                    require((pid, born) in reviewed and births[pid] == born, "unreviewed active WDDM process")
    report["reasons"] = sorted(set(report["reasons"] + events["reasons"]))
    return report


def before_launch(rec, plan, before):
    """No retry window. Use the same 15 seconds already required by admit()."""
    spec = plan["wddm"]
    require(rec.query.luid == spec["luid"] and rec.query.physical == spec["physical"] == 0
            and rec.query.counter_type == TIMER and before >= GPU_MIN, "wrong WDDM admission")
    rec.prime(rec.count + 1)
    with rec.cv:
        points = list(rec.samples)
    hz = rec.hz
    start = points[-1]["q0"] - 15 * hz
    while len(points) > 2 and points[1]["q1"] <= start:
        points.pop(0)
    shared = diagnostic(plan, rec.directory.name)
    require(points[0]["q1"] <= start and 0 <= clock() - points[-1]["q0"] <= hz // 2,
            "stale WDDM preflight")
    prefix = rec.checkpoint()
    tail = rec.query.calibration.read(len(spec["engines"]))
    clocks = _preflight_clocks(points, spec, hz, prefix, tail, clock())
    with (rec.directory / "counters.jsonl").open("rb") as f:
        header, ready = json_value(f.readline()), json_value(f.readline())
    require(header["nonce"] == rec.nonce and header["binding"] == rec.binding and
            header["gpu"] == plan["gpu"] and header["luid"] == spec["luid"] and
            ready["pid"] == rec.child.pid and points[-1]["q0"] <= prefix[0] <= clock(),
            "stale ETW observer")
    trace = islice(_records(rec.directory / "dxg.jsonl"), 1 + prefix[2])
    events = execution(trace, header, ready, dict(qpc=prefix[0]), spec["engines"],
                       points[0]["q1"], prefix[0], None, clocks=clocks, prefix=prefix)
    observation = _admission(points, spec, hz, events, shared)
    rec.mark("preflight", report=observation, before_mib=before, prefix=prefix, clocks=tail, dxg=events)
    require(shared or not observation["reasons"], "WDDM admission refused: " + ", ".join(observation["reasons"]))
    require(clock() - observation["last"] <= hz // 2 and not rec.errors and rec.child.poll() is None,
            "stale WDDM admission")


def _read_counters(path, plan, binding, owner, before):
    marks, positions = [], []
    spec = plan["wddm"]
    shared = diagnostic(plan, path.parent.name)
    preflight = None

    def samples():
        nonlocal preflight
        count = 0
        previous = None
        history = deque(maxlen=80)
        for row in _records(path):
            if marks:
                require(row["nonce"] == marks[0]["nonce"], "stale WDDM record")
            if row["event"] == "sample":
                require(marks and row["index"] == count, "missing or duplicate WDDM read")
                require((row["q1"] >= marks[-1]["qpc"] or row["wall_end"] <= marks[-1]["utc"])
                        and (row["q0"] <= marks[-1]["qpc"] or row["wall"] >= marks[-1]["utc"]),
                        "counter clocks disagree")
                if len(marks) == 2:
                    history.append(row)
                clocks.add(row["clocks"], row["q0"], row["q1"])
                previous = row
                count += 1
                yield row
            else:
                require(not marks or (row["qpc"] > marks[-1]["qpc"] and row["utc"] > marks[-1]["utc"]),
                        "backwards WDDM marker")
                require(not previous or (row["qpc"] >= previous["q1"] and row["utc"] >= previous["wall_end"]),
                        "stale WDDM marker")
                if row["event"] == "preflight":
                    bounds = row["report"]
                    window = [s for s in history if bounds["first"] <= s["q1"] and s["q0"] <= bounds["last"]]
                    require(_admission(window, spec, marks[0]["hz"], row["dxg"], shared) == bounds
                            and (shared or not bounds["reasons"]),
                            "invalid WDDM admission interval")
                    preflight = _preflight_clocks(window, spec, marks[0]["hz"], row["prefix"],
                                                  row["clocks"], row["qpc"])
                marks.append(row)
                positions.append(count)
                if count == 0 and len(marks) == 1:
                    require(row["event"] == "start" and row["binding"] == binding
                            and row["gpu"] == plan["gpu"] and row["counter"] == TIMER
                            and row["luid"] == spec["luid"] and row["physical"] == spec["physical"] == 0
                            and row["observer"] == plan["pins"][spec["observer"]], "wrong WDDM binding")

    header = next(_records(path))
    clocks = ClockSeries(len(spec["engines"]), header["hz"])
    seq = samples()
    first = next(seq)
    stats = counters(chain([first], seq), spec["engines"], marks[0]["hz"], owner, before)
    require(len(marks) >= 5 and positions[:2] == [0, 0] and positions[2] >= 2 and positions[-1] == stats["samples"] and
            positions[-1] - positions[-2] >= 3, "missing WDDM bookends")
    return stats, marks, preflight, clocks


def _check_stream(directory, cases, traces, marks, pid, shared):
    events = _records(directory / "events.jsonl")
    requests = (directory.parent / "requests.jsonl").read_bytes().splitlines(keepends=True)
    require(len(requests) == len(cases) and all(sha256(raw).hexdigest() == case["wire"]
            for raw, case in zip(requests, cases)), "changed request packet")
    slots = SLOTS if shared else range(len(cases))
    with (directory / "reports.jsonl").open("rb") as reports:
        for i, (slot, trace) in enumerate(zip(slots, traces, strict=True)):
            case = cases[slot]
            request, reply = marks[5+2*i:7+2*i]
            raw, output = requests[slot], reports.readline()
            require(raw.endswith(b"\n") and output.endswith(b"\n") and
                    request["index"] == trace["index"] == i and request["ids"] == case["ids"] and
                    request["wire"] == trace["request_sha256"] == case["wire"] == sha256(raw).hexdigest() and
                    trace["output_sha256"] == sha256(output).hexdigest() and
                    reply["trace"] == trace and 0 < trace["decisions"] == case["decisions"] <= 32 and
                    0 < trace["ack_ms"] <= trace["ttft_ms"] <=
                    (reply["qpc"] - request["qpc"]) * 1000 / marks[0]["hz"],
                    "stale timing request or reply")
            ticket = Ticket(trace["generation"], case["wire"])
            stream = []
            for _ in range(trace["decisions"] + 1):
                event = next(events)
                check_event(event, ticket, pid, i, case["ids"], stream)
                stream.append(event)
            result = json_value(output)
            check_isolation(result, i)
            check_events_against_result(stream, result)
        require(not reports.read(1) and next(events, None) is None,
                "extra worker lines")


def verify(directory, plan, job, timing):
    """Replay both files after ETW drain. Neither can override an existing rejection."""
    def read(filename):
        return json_value((directory / filename).read_bytes())

    admitted, original = read("admission.json"), read("owner.json")
    shared = diagnostic(plan, job["phase"])
    readings = admitted["samples"]
    require(digest(directory.parent / "plan.json") == job["plan"] and read("../plan.json") == plan
            and read("job.json") == job and read("smi.json") == timing
            and original.items() <= job.items() and read("launch.json").items() <= job.items()
            and job["command"] == plan["argv"] and job["phase"] == directory.name
            and Path(job["output"]) == directory and admitted["driver"] == plan["driver"]
            and admitted["observation_s" if shared else "quiet_s"] >= 15
            and timing["before_mib"] == readings[-1][1]
            and readings[-1][0] - readings[0][0] >= 15
            and all(0 < b[0] - a[0] <= 5 for a, b in zip(readings, readings[1:]))
            and all(admitted_sample(*sample[1:], shared) for sample in readings),
            "stale plan, launch or original admission")
    member, = job["members"]
    pid = member["pid"]
    cleanup = job["cleanup"]
    require(member["in_job"] is True and member["status"] == "identified"
            and Path(member["executable_path"]) == Path(plan["exe"]) and
            job["max_processes"] == 1 and 0 < job["peak_job_bytes"] <= job["memory_limit"] == 20 << 30
            and job["available_before"] >= 22 << 30 and job["available_after"] >= 22 << 30
            and job["events"][-1:] == ["released"] and cleanup["active_after_wait"] == []
            and cleanup["exit_code"] == 0 and cleanup["forced"] is False
            and cleanup["pipes_closed"] is True and cleanup["process_handle_closed"] is True
            and 0 <= cleanup["release_ms"] <= 15000 and timing["owned_release"] is True
            and 0 <= timing["release_ms"] <= 15000 and timing["minimum_free_mib"] >= RESERVE
            and timing["before_mib"] >= GPU_MIN and timing["after_mib"] > timing["before_mib"] - 1024
            and pid not in timing["samples"][-1][2], "incomplete Job or GPU release")
    binding = digest(directory / "owner.json")
    path = directory / "counters.jsonl"
    stats, marks, preflight, clocks = _read_counters(path, plan, binding, (pid, _birth(member)), timing["before_mib"])
    traces = job["traces"]
    expected = ["start", "ready", "preflight", "launch", "assigned"] + ["request", "validated"] * len(traces)
    require(traces and len(traces) == (len(SLOTS) if shared else len(plan["cases"])) and
            [m["event"] for m in marks] == expected + ["cleanup", "released", "end"],
            "incomplete timing markers")
    header, ready, gate, launch, assigned = marks[:5]
    cleanup_mark, release, end = marks[-3:]
    require(header["parent"] == job["owner_pid"] and assigned["member"] == member and
            header["born"] <= header["utc"] <= launch["utc"] <= assigned["born"] <= assigned["utc"] and
            assigned["born"] == _birth(member) and assigned["launch"] == digest(directory / "launch.json")
            and launch["plan"] == job["plan"] and launch["phase"] == job["phase"] and
            launch["admission"] == digest(directory / "admission.json") and
            gate["before_mib"] == timing["before_mib"] and (shared or gate["report"]["reasons"] == []) and
            0 < launch["qpc"] - gate["report"]["last"] <= header["hz"] // 2 and
            gate["report"]["last"] - gate["report"]["first"] >= 15 * header["hz"] and
            cleanup_mark["job"] == digest(directory / "job.json") and
            cleanup_mark["smi"] == digest(directory / "smi.json"), "changed launch or Job")
    require(ready["qpc"] < stats["first"] <= gate["report"]["first"] and
            launch["qpc"] < release["qpc"] < stats["last"] < end["qpc"] and
            end["count"] == stats["samples"] and end["errors"] == [] and end["exit"] == 0 and
            end["trace"] == digest(directory / "dxg.jsonl"), "incomplete WDDM observation")
    _check_stream(directory, plan["cases"], traces, marks, pid, shared)
    prefix = gate["prefix"]
    require(gate["report"]["last"] <= prefix[0] <= gate["qpc"], "stale ETW checkpoint")
    stream = islice(_records(directory / "dxg.jsonl"), 1 + prefix[2])
    initial = execution(stream, header, ready, dict(qpc=prefix[0]), plan["wddm"]["engines"],
                        gate["report"]["first"], prefix[0], None, clocks=preflight, prefix=prefix)
    require((shared or not initial["reasons"]) and initial == gate["dxg"], "stale DxgKrnl checkpoint")
    events = execution(_records(directory / "dxg.jsonl"), header, ready, end, plan["wddm"]["engines"],
                       gate["report"]["first"], release["qpc"], pid, clocks=clocks)
    reasons = set(stats["reasons"] + events["reasons"] + gate["report"]["reasons"] + timing["reasons"])
    if {n for p, n in stats["active"] if p == pid} != {n for p, n in events["execution"] if p == pid}:
        reasons.add("owner engine coverage differs")
    if shared:
        reasons.add("shared-desktop diagnostic only")
    samples, count = timing["samples"], timing["count"]
    require(type(count) is int and 0 < count < len(samples) and samples[-1][1] == timing["after_mib"]
            and min(s[1] for s in samples) == timing["minimum_free_mib"]
            and all(s[0] < t[0] for s, t in zip(samples, samples[1:]))
            and launch["qpc"] <= samples[0][0]*header["hz"] <= launch["qpc"] + 5*header["hz"]
            and 0 <= cleanup_mark["qpc"] - samples[-1][0]*header["hz"] <= 5*header["hz"],
            "stale GPU monitor")
    reasons.update(gpu_timing_errors(timing["before_mib"], samples, count, {pid}))
    if timing["timing_valid"] is not True:
        reasons.add("original timing guard refused")
    return dict(pdh=stats, dxg=events, counters=digest(path), etw=end["trace"],
                timing_valid=not reasons, reasons=sorted(reasons))
