"""Offline controller checks for one member of a frozen HAGS comparison.

The comparison seal covers both the legacy reader's receipt and all ten
original byte streams. No authorization, host setting or capture entry point.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

import dma_copy as dma
import hags_plan as plans
from eval_packet import json_value
from hags_plan import wire
from intake import require
from paired_copy import w


def hashes(directory, names):
    result = {}
    for name in names:
        path = directory / name
        require(path.is_file() and path.resolve() == path, "missing or redirected " + name)
        result[name] = w.digest(path)
    return result


def control(proposal, pair_sha, session):
    """Only the nonce and the newly resolved LUID vary at session binding."""
    base = proposal["control"]
    luid, nonce = session["luid"], session["nonce"]
    require(type(luid) is int and 0 < luid < 2**64 and type(nonce) is str
            and UUID(hex=nonce).hex == nonce and int(nonce, 16), "invalid session identity")
    spec = dict(base["wddm"], luid=luid)
    expected = dict(gpu=base["gpu"], driver=base["driver"], os=proposal["os"],
                    physical=spec["physical"], engines=spec["engines"], luid=luid,
                    capabilities=base["capabilities"], nonce=nonce)
    require(wire(expected) == wire(session), "wrong session adapter, topology or effective mode")
    return dict(base, wddm=spec, comparison=dict(pair=pair_sha, arm=proposal["arm"],
                proposal=sha256(wire(proposal)).hexdigest(), session=session))


def _observer(plan):
    path = plan["wddm"]["observer"]
    identity = plan["pins"][path]
    require(Path(path).is_absolute() and w.digest(path) == identity, "changed diagnostic observer")
    return identity


def _streams(directory, lengths=None):
    """A prefix includes the header and only complete, already committed rows."""
    snapshot, rows = {}, {}
    for name in plans.PROTOCOL["checkpoint"]:
        with (directory / name).open("rb") as f:
            raw = f.read() if lengths is None else f.read(lengths[name]["bytes"])
        require(raw.endswith(b"\n"), "torn observer checkpoint")
        snapshot[name] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
        rows[name] = [json_value(line) for line in raw.splitlines()]
    return snapshot, rows


def _ack(rows, prefix, head, ready, plan):
    dxg, extra, packets = (rows[name] for name in plans.PROTOCOL["checkpoint"])
    require(len(prefix) == 7 and all(type(n) is int for n in prefix) and prefix[3:] == [0]*4
            and 0 < prefix[1] <= prefix[2] == len(dxg)-1
            and prefix[1] == sum(r[0] != 0 for r in dxg[1:]), "missing, lost or partial prefix")
    key = ["start", plan["comparison"]["session"]["nonce"], ready["pid"]]
    require(head["nonce"] == ready["nonce"] == key[1] and head["observer"] == _observer(plan)
            and head["luid"] == plan["wddm"]["luid"] and head["gpu"] == plan["gpu"]
            and ready["pid"] != head["parent"] and head["utc"] <= ready["born"] <= ready["utc"]
            and dxg[0][:3] == extra[0][:3] == key and extra[0][4:] == [dma.pair.KEYWORDS]
            and packets[0] == [*extra[0], dma.FORMAT, list(dma._LAYOUT)]
            and head["qpc"] <= extra[0][3] <= dxg[0][3] <= ready["origin"] <= ready["qpc"] < prefix[0],
            "stale observer checkpoint")
    require(all(row[0] != "end" and (row[0] == 0 or row[1] <= prefix[0]) for row in dxg[1:])
            and all(type(row[0]) is int and row[0] <= prefix[1] and row[2] <= prefix[0]
                    for row in extra[1:] + packets[1:]), "uncommitted checkpoint rows")


def _prelaunch(samples, plan, prefix):
    """The Job's earlier memory snapshot cannot stand in for the P checkpoint."""
    finished = [s for s in samples if s["event"] == "sample" and s["q1"] <= prefix[0]]
    require(len(finished) >= 2, "insufficient pre-dispatch samples")
    last = finished[-1]
    _, _, free = w._sample(last, plan["wddm"]["engines"])
    require(free >= plans.LIMITS["before_free_mib"] and last["available"] >= plans.LIMITS["host_min_bytes"],
            "low memory at checkpoint")
    return dict(index=last["index"], qpc=last["q1"], free_mib=free, available=last["available"])


def checkpoint(directory, plan, prefix):
    """Bind the exact reply to P and all three pre-dispatch byte prefixes."""
    points = list(w._records(directory / "counters.jsonl"))
    require([m["event"] for m in points[:2]] == ["start", "ready"]
            and len(points) >= 4 and all(r["event"] == "sample" for r in points[2:])
            and points[0]["binding"] == w.digest(directory / "owner.json"),
            "checkpoint outside admission")
    snapshot, records = _streams(directory)
    _ack(records, prefix, *points[:2], plan)
    return dict(reply=prefix, files=snapshot, admission=_prelaunch(points[2:], plan, prefix))


def _prefix(directory, plan, evidence, marks, stats, clocks):
    head, ready, launch = marks[:3]
    prefix = evidence["reply"]
    lengths = evidence["files"]
    for name in plans.PROTOCOL["checkpoint"]:
        n = lengths[name]["bytes"]
        require(type(n) is int and 0 < n < (directory / name).stat().st_size, "invalid checkpoint length")
    snapshot, rows = _streams(directory, lengths)
    require(snapshot == lengths, "observer prefix changed")
    _ack(rows, prefix, head, ready, plan)
    require(prefix[0] < launch["qpc"], "late prefix")
    require(wire(_prelaunch(w._records(directory / "counters.jsonl"), plan, prefix)) ==
            wire(evidence["admission"]), "changed checkpoint sample")
    w.execution(iter(rows["dxg.jsonl"]), head, ready, dict(qpc=prefix[0]), plan["wddm"]["engines"],
                stats["first"], prefix[0], None, clocks=clocks, prefix=prefix)


def _release(job, monitor, plan, marks, record):
    """Check the two child lifetimes independently of the supervisor."""
    head, ready, end = marks[0], marks[1], marks[-1]
    member, = job["members"]
    worker = member["pid"]
    identity = dict(observer=[ready["pid"], ready["born"], plan["wddm"]["observer"], _observer(plan)],
                    worker=[worker, w._birth(member)], nonce=head["nonce"], exit=0, forced=False,
                    pipes_closed=True, observer_absent=True, worker_absent=True)
    require(len({worker, ready["pid"], head["parent"]}) == 3 and wire(record) == wire(identity)
            and wire(job["capabilities"]) == wire(plan["capabilities"])
            and type(end["exit"]) is int and end["exit"] == 0 and not end["errors"]
            and type(job["cleanup"]["exit_code"]) is int and job["cleanup"]["exit_code"] == 0
            and job["events"] == ["claimed", "stdin_closed", "pipes_eof", "drained", "released"],
            "missing process exit or partial shutdown")
    released = w.release_evidence(job, monitor, plan["wddm"])
    require(released["worker_departure_verified"] and released["device_postflight_recovered"],
            "worker or memory release incomplete")


def _windows(doc, head, pid):
    """Require real parent query records on either arm, even without hardware logs.

    Only the hardware reader can additionally match scheduler running states.
    """
    meta, rows = doc["windows"]["meta"], doc["windows"]["rows"]
    first, last = doc["gates"][0][3], doc["gates"][-1][4]
    require(all(type(n) is int for n in meta) and len(meta) == 13
            and meta[:10] == [head["parent"], head["born"], head["luid"], 0x10de, 0x2684,
                              1, 3, 1, 10**9, dma.pair.HZ] and pid != head["parent"]
            and len(rows) == meta[12] == plans.PROTOCOL["windows_rounds"]
            and meta[10] < rows[0][1] < rows[0][21] < first < last < rows[1][1]
            and rows[-1][21] < meta[11], "missing or misbound Windows controls")
    previous = meta[10]
    for index, row in enumerate(rows):
        require(len(row) == 22 and all(type(n) is int and n >= 0 for n in row)
                and row[0] == index and row[20] == plans.PROTOCOL["windows_round_trip_bytes"]
                and previous <= row[1] < row[21]
                and row[1] <= row[2] <= row[5] <= row[6] <= row[7] <= row[8]
                <= row[11] <= row[12] <= row[13] <= row[16] <= row[19] <= row[21]
                and 0 < row[4] < row[9] < row[10] < row[14] < row[15] < row[18],
                "invalid Windows round trip")
        previous = row[21]


def _reconcile(directory, plan, files, observer):
    job = json_value((directory / "job.json").read_bytes())
    monitor = json_value((directory / "smi.json").read_bytes())
    member, = job["members"]
    pid = member["pid"]
    stats, marks, _, clocks = w._read_counters(directory / "counters.jsonl", plan, files["owner.json"],
                                              (pid, w._birth(member)), job["before_mib"])
    require([r["event"] for r in marks] == ["start", "ready", "launch", "assigned",
            "copy_start", "copy_stop", "cleanup", "released", "end"], "incomplete control lifecycle")
    _prefix(directory, plan, observer["checkpoint"], marks, stats, clocks)
    _release(job, monitor, plan, marks, observer["release"])
    trace, extra, rows = (list(w._records(directory / name)) for name in plans.PROTOCOL["checkpoint"])
    require(all(len(stream) >= 2 and stream[-1][0] == "end" and
                all(type(v) is int for v in stream[-1][1:]) for stream in (trace, extra, rows)),
            "unsealed stream")
    require(0 <= marks[-1]["qpc"] - trace[-1][2] <= 15 * dma.pair.HZ, "late observer drain")
    dma.pair._supplement(extra, trace, marks[0], marks[-1])
    dma._events(rows, trace, extra)
    doc = json_value((directory / "isolation.json").read_bytes())
    created, destroyed = doc["windows"]["meta"][10:12]
    require(marks[4]["qpc"] < created < destroyed < marks[5]["qpc"], "Windows controls outside worker")
    _windows(doc, marks[0], pid)


def seals(directory, plan, checkpoint, release):
    """Return canonical inner and outer bytes. The caller retains the outer pin.

    Sealing preserves failed evidence too. Only replay can verify its contents.
    """
    binding = plan["comparison"]
    arm = binding["arm"]
    require(arm in plans.ARMS, "unknown arm")
    control_path = directory / "control.json"
    raw = control_path.read_bytes()
    require(wire(json_value(raw)) == wire(plan), "changed control before seal")
    pin = sha256(raw).hexdigest()
    files = hashes(directory, dma.FILES)
    names = dma.pair.FILES if arm == "hags-on" else dma.FILES
    inner = wire(dict(plan=pin, files={name: files[name] for name in names}))
    outer = wire(dict(schema="candle.qwen4.hags-seal.v1", pair=binding["pair"], arm=arm,
                      control=pin, inner=sha256(inner).hexdigest(), files=files,
                      observer=dict(checkpoint=checkpoint, release=release)))
    return inner, outer


def replay(directory, proposal, pair_sha, seal_sha):
    """Validate an externally pinned comparison seal against a checked proposal."""
    require(directory == Path(proposal["future_output"]), "wrong evidence root")
    outer = directory / "comparison-seal.json"
    evidence = plans.read_pin(outer, seal_sha)
    path = directory / "control.json"
    plan = plans.read_pin(path, evidence["control"])
    expected = control(proposal, pair_sha, plan["comparison"]["session"])
    require(wire(plan) == wire(expected), "changed profile or comparison session")
    hardware = proposal["arm"] == "hags-on"
    reader = dma.pair if hardware else dma
    inner = directory / "seal.json"

    def verify_bytes():
        require(w.digest(outer) == seal_sha and w.digest(path) == evidence["control"]
                and evidence["schema"] == "candle.qwen4.hags-seal.v1"
                and evidence["pair"] == pair_sha and evidence["arm"] == proposal["arm"]
                and evidence["files"] == hashes(directory, dma.FILES), "changed comparison evidence")
        require(set(evidence) == {"schema", "arm", "pair", "control", "inner", "files", "observer"}
                and set(evidence["observer"]) == {"checkpoint", "release"}, "unexpected seal claims")
        subset = {name: evidence["files"][name] for name in reader.FILES}
        require(plans.read_pin(inner, evidence["inner"]) == dict(plan=evidence["control"], files=subset),
                "wrong inner seal")
        _observer(plan)

    verify_bytes()
    _reconcile(directory, plan, evidence["files"], evidence["observer"])
    result = reader.verify(directory, path, evidence["control"], evidence["inner"])
    require(result["control_only"] is True and result["timing_valid"] is False and
            (hardware or result["independent_gpu_timing"] is False), "invalid diagnostic grade")
    verify_bytes()
    return result


def verify(folder, pair_sha, arm, seal_sha):
    proposal = plans.check(folder, pair_sha)[arm]
    report = replay(Path(proposal["future_output"]), proposal, pair_sha, seal_sha)
    plans.check(folder, pair_sha)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("folder", type=Path)
    cli.add_argument("arm", choices=plans.ARMS)
    cli.add_argument("--pair-sha256", required=True)
    cli.add_argument("--seal-sha256", required=True)
    args = cli.parse_args()
    try:
        print(json.dumps(verify(args.folder.resolve(), args.pair_sha256, args.arm, args.seal_sha256),
                         allow_nan=False, sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, IndexError, StopIteration) as exc:
        cli.error(f"comparison refused ({exc})")
