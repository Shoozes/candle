"""Owner-controlled HAGS comparison. The command line only reviews a frozen pair.

Only the trusted owner can call capture with the independently approved digest.
An approval document is data, not its own trust anchor. Never take that digest
from the document, a previous attempt or an offline test.
"""
import argparse
import os
from pathlib import Path
from uuid import UUID, uuid4

import hags_compare as compare
import hags_plan as plans
import hags_windows as native
from hags_plan import LIMITS, digest, read_pin, wire
from intake import read_bounded, require, sha256
import paired_copy as pair_reader
from single_worker import job_runner
import wddm_timing as w


def review(folder, pair):
    """Reconstruct the review input without reserving, issuing or consuming a grant."""
    require(folder.is_absolute() and folder.resolve(strict=True) == folder, "redirected plan root")
    arms = plans.check(folder, pair)
    control = arms["hags-on"]["control"]
    observer = Path(control["wddm"]["observer"])
    probe = Path(control["probe"])
    require(observer.name == "dma_observer.exe" and probe.name == "cuda_copy_probe.exe"
            and all(p.resolve(strict=True) == p for p in (observer, probe))
            and not (probe.parent / Path(control["cupti"]).name).exists(), "unbound live endpoint")
    modules = [Path(__file__).resolve(), Path(native.__file__).resolve()]
    require(all(p.parent == plans.ROOT for p in modules), "wrong controller root")
    packet = dict(schema="candle.qwen4.hags-controller.v1", state=plans.PENDING,
                  sources={str(p): digest(p) for p in modules}, pair=pair,
                  arms={k: sha256(wire(v)) for k, v in arms.items()},
                  observer=control["pins"][str(observer)], probe=control["pins"][str(probe)],
                  limits=LIMITS, thresholds=plans.THRESHOLDS)
    return arms, packet


def _write(path, data):
    with path.open("xb") as f:
        require(f.write(data) == len(data), "short receipt")
        f.flush()
        os.fsync(f.fileno())
    return sha256(data)


def _pin(value):
    return type(value) is str and len(value) == 64 and set(value) <= set("0123456789abcdef") and int(value, 16)


def _grant(arm, pair, controller, proposal, grant, approved):
    """The external approval is for one arm and one unmodified controller only."""
    require(_pin(approved) and sha256(wire(grant)) == approved, "unapproved grant")
    require(isinstance(grant, dict) and grant.get("schema") == "candle.qwen4.hags-live-approval.v1"
            and arm in plans.ARMS and arm == proposal["arm"] and _pin(pair) and _pin(controller),
            "wrong live approval")
    start, end = grant["issued_utc"], grant["expires_utc"]
    ident = grant["id"]
    require(type(ident) is str and UUID(hex=ident).hex == ident and UUID(hex=ident).version == 4
            and type(start) is type(end) is int and 0 < start < end
            and end - start <= LIMITS["max_worker_seconds"] * w.TICKS, "invalid approval identity or lifetime")
    prior = None
    if arm == "hags-off":
        p = grant["precondition"]
        require(type(p) is dict, "missing independent off prerequisites")
        prior = dict(on_approval=p["on_approval"], on_receipt=p["on_receipt"],
                     change_approval=p["change_approval"], rollback_plan=p["rollback_plan"],
                     restarted_boot=p["restarted_boot"])
        require(all(_pin(prior[k]) for k in ("on_approval", "on_receipt", "change_approval", "rollback_plan"))
                and type(prior["restarted_boot"]) is int and 0 < prior["restarted_boot"] < start,
                "missing independent off prerequisites")
    expected = dict(schema="candle.qwen4.hags-live-approval.v1", id=ident, issued_utc=start,
                    expires_utc=end, controller=controller, pair=pair, arm=arm, proposal=sha256(wire(proposal)),
                    output=proposal["future_output"], precondition=prior, model=False, settings=False,
                    attempts=1, retries=0, authorize="one-model-free-native-capture")
    require(wire(grant) == wire(expected), "wrong live approval")


def _valid(grant, utc):
    require(type(utc) is int and grant["issued_utc"] <= utc < grant["expires_utc"],
            "expired or future approval")


def _spent(directory):
    # One fixed, exclusive marker per frozen output. Even a failed hardware
    # preflight consumes it. Replacing the grant ID cannot create another slot.
    return directory.with_name(directory.name + ".spent.json")


def _claim(directory, grant):
    pid = os.getpid()
    procs = w.process_times()
    claim = dict(grant=grant, pid=pid, born=procs[pid], boot=procs[4], challenge=uuid4().hex,
                 qpc=native.sensor.clock(), utc=native.sensor.utc())
    claim["nonce"] = sha256(wire(claim))[:32]
    _valid(grant, claim["utc"])
    require(0 < claim["boot"] <= claim["born"] <= claim["utc"] and claim["qpc"] > 0,
            "wrong session or controller lifetime")
    if grant["arm"] == "hags-off":
        require(claim["boot"] == grant["precondition"]["restarted_boot"], "unconfirmed restart")
    require(not os.path.lexists(directory) and directory.resolve() == directory, "occupied capture output")
    _write(_spent(directory), wire(claim))
    directory.mkdir()
    return claim


def _binding(directory, claim):
    """A valid ten-file fixture cannot stand in for an owned Windows capture."""
    origin = dict(claim)
    nonce = origin.pop("nonce")
    require(nonce == sha256(wire(origin))[:32] and UUID(hex=origin["challenge"]).version == 4,
            "unbound session challenge")
    require(directory.resolve(strict=True) == directory and _spent(directory).resolve(strict=True) == _spent(directory)
            and _spent(directory).read_bytes() == wire(claim), "missing or changed live claim")
    owner = plans.json_value((directory / "owner.json").read_bytes())
    require(owner.get("claim") == sha256(wire(claim)) and owner.get("owner_pid") == claim["pid"],
            "owner does not bind the live claim")
    return owner


def _departure(claim, evidence, image, ready, end):
    observer, status = evidence["observer"], evidence["observer_exit"]
    expected = dict(code=0, forced=False, remaining=[], handle_closed=True, pipes_closed=True)
    remaining = {str(claim["pid"]): claim["born"], "4": claim["boot"]}
    require(set(evidence) == {"observer", "worker", "observer_exit", "released_qpc", "remaining"}
            and wire(status) == wire(expected) and wire(evidence["remaining"]) == wire(remaining)
            and observer["status"] == "identified" and observer["in_job"] is True
            and Path(observer["executable_path"]) == Path(image) and observer["pid"] == ready["pid"]
            and w._birth(observer) == ready["born"] and status["code"] == end["exit"]
            and len({observer["pid"], evidence["worker"]["pid"], claim["pid"], 4}) == 4,
            "unverified observer or process departure")


def _dispatch_sample(directory, second, layout):
    point, = (r for r in w._records(directory / "counters.jsonl")
              if r["event"] == "sample" and r["q0"] == second["sampled"])
    _, _, free = w._sample(point, layout)
    require(point["q1"] <= second["qpc"] and point["wall_end"] <= second["utc"]
            and point["nonce"] == second["session"]["nonce"] and free == second["sensor_free_mib"]
            and second["available"] <= point["available"], "unbound dispatch observation")


def _window(claim, first, second, marks, checkpoint, closing, departed):
    head, ready, launch, _, _, stop, cleanup, released, end = marks
    require(0 < claim["qpc"] < first["sampled"] <= first["qpc"] < head["qpc"]
            < ready["qpc"] < checkpoint["reply"][0] < second["sampled"] <= second["qpc"] <= launch["qpc"]
            and launch["qpc"] - second["qpc"] <= w.TICKS // 2
            and stop["qpc"] < closing < cleanup["qpc"] < released["qpc"] < end["qpc"]
            <= departed <= closing + LIMITS["max_release_ms"] * w.TICKS // 1000
            and 0 < claim["boot"] <= claim["born"] <= claim["utc"] <= first["utc"] <= head["utc"]
            < ready["utc"] <= second["utc"] <= launch["utc"], "unbound admission or release clock")
    _valid(claim["grant"], claim["utc"])
    _valid(claim["grant"], launch["utc"])


def _lifetime(directory, proposal, claim, evidence):
    owner = _binding(directory, claim)
    grant = claim["grant"]
    first = owner["admission"]
    job = plans.json_value((directory / "job.json").read_bytes())
    second = job["dispatch"]
    nonce = claim["nonce"]
    plan = native.admit(proposal, grant["pair"], nonce, first)
    require(wire(native.admit(proposal, grant["pair"], nonce, second)) == wire(plan)
            and (directory / "control.json").read_bytes() == wire(plan)
            and owner["plan"] == sha256(wire(plan)) and owner["before_mib"] == first["free_mib"]
            and owner["available_before"] == first["available"], "session changed during capture")
    marks = [r for r in w._records(directory / "counters.jsonl") if r["event"] != "sample"]
    head, ready, _, assigned, _, _, _, _, end = marks
    observer, worker = evidence["observer"], evidence["worker"]
    image = plan["wddm"]["observer"]
    _departure(claim, evidence, image, ready, end)
    _dispatch_sample(directory, second, plan["wddm"]["engines"])
    require(wire(job["members"]) == wire([worker]) and wire(assigned["member"]) == wire(worker)
            and Path(worker["executable_path"]) == Path(plan["probe"])
            and worker["pid"] != observer["pid"] and head["parent"] == claim["pid"]
            and head["born"] == claim["born"] and head["nonce"] == nonce, "unbound native lifetime")
    checkpoint = read_pin(directory / "checkpoint.json", job["checkpoint"])
    _window(claim, first, second, marks, checkpoint, job["closing_qpc"], evidence["released_qpc"])
    release = dict(observer=[observer["pid"], ready["born"], image, plan["pins"][image]],
                   worker=[worker["pid"], w._birth(worker)], nonce=nonce, exit=evidence["observer_exit"]["code"],
                   forced=job["cleanup"]["forced"], pipes_closed=job["cleanup"]["pipes_closed"],
                   observer_absent=str(observer["pid"]) not in evidence["remaining"],
                   worker_absent=str(worker["pid"]) not in evidence["remaining"])
    return plan, checkpoint, release


def _missing_only(directory, plan, reason):
    """Narrow HOLD for external review. An ambiguous packet never opens the off arm."""
    require(plan["comparison"]["arm"] == "hags-on" and reason in
            ("no isolated worker copy delta", "missing or competing worker execution"), reason)
    job = plans.json_value((directory / "job.json").read_bytes())
    member, = job["members"]
    pid, birth = member["pid"], w._birth(member)
    node = plan["paired"]["node"]
    layout = plan["wddm"]["engines"]
    stats, marks, _, clocks = w._read_counters(directory / "counters.jsonl", plan,
        digest(directory / "owner.json"), (pid, birth), job["before_mib"])
    trace = list(w._records(directory / "dxg.jsonl"))
    _, runs, _ = pair_reader._execution(trace, marks, layout, stats, pid, clocks)
    doc = plans.json_value((directory / "isolation.json").read_bytes())
    measured = plans.json_value((directory / "measured.json").read_bytes())
    armed = plans.json_value((directory / "armed.json").read_bytes())
    target = native.cuda_copy.transfers(armed, measured, marks[0], pid, marks[4]["qpc"], marks[5]["qpc"])[0]
    left, issued, query, ready, right = pair_reader._isolation(doc, marks[0], pid, birth, measured, target)
    samples = [s for s in w._records(directory / "counters.jsonl") if s["event"] == "sample"]
    burst = doc["burst"]
    pair_reader._clocks(burst, samples, node, left, issued, measured[4][4], query)
    _, controls, _ = pair_reader._execution(trace, marks, layout, stats, marks[0]["parent"], clocks)
    edges = pair_reader._sentinels(doc["windows"], marks[0], pid, node, left, doc["gates"][-1][4], controls)
    require(edges[0][1] < burst[0][3] < burst[-1][3] < edges[1][0]
            and all(r["node"] != node or r["gpu_ticks"][1] < burst[0][3]
                    or r["gpu_ticks"][0] > burst[-1][3] for r in runs),
            "competing worker states or missing Windows coverage")
    if reason == "no isolated worker copy delta":
        window = [s for s in samples if left < s["q0"] <= s["q1"] < right]
        counts = [row[3][node][1][2] for s in window for row in s["values"] if row[0] == pid]
        require(len(counts) == len(window) >= 4 and window[1]["q1"] < issued
                and window[-2]["q0"] > ready and len(set(counts)) == 1, "ambiguous copy counter")
    return dict(result="HOLD_MISSING_WORKER_EXECUTION", refusal=reason, timing_valid=False)


def _grade(directory, proposal, claim, evidence, seal):
    plan, checkpoint, release = _lifetime(directory, proposal, claim, evidence)
    inner, outer = compare.seals(directory, plan, checkpoint, release)
    require(sha256(outer) == seal and (directory / "comparison-seal.json").read_bytes() == outer
            and (directory / "seal.json").read_bytes() == inner, "unbound comparison seal")
    try:
        result = compare.replay(directory, proposal, claim["grant"]["pair"], seal)
    except ValueError as exc:
        result = _missing_only(directory, plan, str(exc))
    require(compare.seals(directory, plan, checkpoint, release) == (inner, outer)
            and digest(directory / "comparison-seal.json") == seal
            and digest(directory / "seal.json") == sha256(inner), "changed during review")
    return result


def _previous(folder, grant):
    prior = grant["precondition"]
    if prior is not None:
        earlier = replay(folder, grant["pair"], grant["controller"], "hags-on",
                         prior["on_approval"], prior["on_receipt"])
        require(earlier["result"].get("result") == "HOLD_MISSING_WORKER_EXECUTION"
                and earlier["end_utc"] < prior["restarted_boot"], "on control does not justify off")
        change = folder.with_name(folder.name + "-hags-off-change.json")
        rollback = folder.with_name(folder.name + "-rollback.md")
        review_record = read_pin(change, prior["change_approval"])
        require(rollback.stat().st_size > 0 and digest(rollback) == prior["rollback_plan"]
                and wire(review_record) == wire(dict(schema="candle.qwen4.hags-change-approval.v1",
                    pair=grant["pair"], controller=grant["controller"], on_receipt=prior["on_receipt"],
                    original="hags-on", target="hags-off", restart=True, restore=True,
                    rollback_plan=prior["rollback_plan"])), "unbound change or rollback review")


def _checked(folder, pair, controller, arm):
    arms, packet = review(folder, pair)
    require(arm in plans.ARMS and sha256(wire(packet)) == controller, "unreviewed controller or arm")
    return arms[arm]


def replay(folder, pair, controller, arm, approved, receipt):
    """Verify origin and exact evidence from independent pins. Never launches."""
    proposal = _checked(folder, pair, controller, arm)
    directory = Path(proposal["future_output"])
    outcome = read_pin(directory / "capture.json", receipt)
    claim = read_pin(_spent(directory), outcome["claim"])
    grant = claim["grant"]
    _grant(arm, pair, controller, proposal, grant, approved)
    _previous(folder, grant)
    if arm == "hags-off":
        require(grant["precondition"]["restarted_boot"] == claim["boot"], "wrong approved boot")
    result = _grade(directory, proposal, claim, outcome["native"], outcome["seal"])
    end, = (r for r in w._records(directory / "counters.jsonl") if r["event"] == "end")
    expected = dict(schema="candle.qwen4.hags-capture.v1", claim=sha256(wire(claim)), end_utc=end["utc"],
                    native=outcome["native"], seal=outcome["seal"], result=result, timing_valid=False)
    require(wire(expected) == wire(outcome) and digest(directory / "capture.json") == receipt
            and not (directory / "refused.json").exists(), "invalid terminal evidence")
    _checked(folder, pair, controller, arm)
    return outcome


def capture(folder, pair, controller, arm, approval_file, approved):
    """One operator-approved diagnostic. There is deliberately no capture CLI."""
    proposal = _checked(folder, pair, controller, arm)
    directory = Path(proposal["future_output"])
    raw = read_bounded(approval_file, 8192)
    grant = plans.json_value(raw)
    _grant(arm, pair, controller, proposal, grant, approved)
    require(raw == wire(grant), "noncanonical approval")
    _valid(grant, native.sensor.utc())
    _previous(folder, grant)
    base = proposal["control"]
    runner = job_runner(base["runner"])
    claim = _claim(directory, grant)

    def guard(*, rehash=True):
        if rehash:
            _checked(folder, pair, controller, arm)
        require(read_bounded(approval_file, 8192) == raw, "changed approval")
        _binding(directory, claim)
        _valid(grant, native.sensor.utc())

    try:
        with native.Lease(runner, base["gpu"]) as lease:
            require(read_bounded(approval_file, 8192) == raw, "changed approval")
            _valid(grant, native.sensor.utc())
            native_proof = native._collect(lease, proposal, pair, claim, guard)
        plan, checkpoint, release = _lifetime(directory, proposal, claim, native_proof)
        inner, outer = compare.seals(directory, plan, checkpoint, release)
        _write(directory / "seal.json", inner)
        seal = _write(directory / "comparison-seal.json", outer)
        result = _grade(directory, proposal, claim, native_proof, seal)
        _checked(folder, pair, controller, arm)
        _previous(folder, grant)
        require(read_bounded(approval_file, 8192) == raw, "changed approval")
        end, = (r for r in w._records(directory / "counters.jsonl") if r["event"] == "end")
        terminal = dict(schema="candle.qwen4.hags-capture.v1", claim=sha256(wire(claim)), end_utc=end["utc"],
                        native=native_proof, seal=seal, result=result, timing_valid=False)
        return _write(directory / "capture.json", wire(terminal))
    except BaseException as exc:
        # A refusal retains incomplete files, never a second attempt.
        files = {p.name: digest(p) for p in directory.iterdir() if p.is_file() and p.resolve() == p}
        _write(directory / "refused.json", wire(dict(claim=sha256(wire(claim)), files=files,
               reason=str(exc), timing_valid=False)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pair-sha256", required=True)
    args = parser.parse_args()
    _, review_input = review(args.folder.resolve(strict=True), args.pair_sha256)
    print(wire(dict(packet=review_input, controller=sha256(wire(review_input)))).decode(), end="")
