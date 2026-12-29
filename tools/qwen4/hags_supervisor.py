"""Supervise the frozen comparison with an inert observer and a Python echo.

This module cannot run a probe or authorize collection. The real Job identities
and monotonic times live outside the synthetic capture and its fixed clock.
"""
from contextlib import contextmanager
from copy import deepcopy
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time

import hags_compare as compare
import hags_plan as plans
from hags_plan import wire
from intake import require, sha256
from single_worker import SingleWorker, job_runner, read_pipe


INERT = "07e1364d1454c872d2df5f9d6d052d7d86ea425c09312d1d27754e69ad98cb25"
# The retained test link implements one fixed ETW nonce, PID, LUID and QPC.
# They must never serve as the supervisor's unique attempt identity.
FIXTURE_NONCE = "bbeaa7d15f9247dd99eef28b9a791788"
SECOND = 1_000_000_000
REPLY_LIMIT = plans.LIMITS["max_worker_seconds"]
ECHO = """
import hashlib, json, os, sys
request = sys.stdin.buffer.readline(1025)
pid = os.getpid()
key = hashlib.sha256(request).hexdigest()
print(json.dumps(dict(pid=pid, pids=[pid], request_sha256=key)), file=sys.stderr)
challenge = sys.stdin.buffer.readline(66).strip().decode()
if len(challenge) == 64:
    if sys.argv[1] == "delay":
        sys.stdin.buffer.read(1)
    print(json.dumps(dict(pid=pid, request_sha256=key, inert=True,
                          challenge=challenge if sys.argv[1] != "corrupt" else "")))
sys.exit(1 if sys.stdin.buffer.read(1) else 0)
"""


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data)


def _check_member(runner, api, job, process, image):
    _, pids = runner.query_job_process_ids(api, job)
    require(pids == [process.pid] and process.poll() is None, "missing or extra Job member")
    member = runner.query_job_member_identity(api, job, process.pid)
    require(member["status"] == "identified" and member["in_job"] is True
            and Path(member["executable_path"]) == image and member["created_at_utc"],
            "wrong owned process")
    return member


class _Worker(SingleWorker):
    # The reservation spans both arms and all output roots for this adapter.
    scope = "HagsInert"
    process_limit = 1
    memory_bytes = plans.LIMITS["max_job_bytes"]


@contextmanager
def _observer(runner, image, root, record):
    """Use a separate one-member Job. Always request stop, even after a bad P."""
    require(image.name == "inert.exe" and plans.digest(image) == INERT, "untrusted observer")
    api, job = runner.create_owned_job(runner.JobRunConfig([], active_process_limit=1))
    try:
        with (root / "evidence/dxg.jsonl").open("xb") as target:
            proc = subprocess.Popen([str(image), FIXTURE_NONCE], cwd=root, stdin=subprocess.PIPE,
                                    stdout=target, stderr=subprocess.PIPE, bufsize=0,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                if not api.AssignProcessToJobObject(job, proc._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                record["member"] = _check_member(runner, api, job, proc, image)
                until = time.monotonic() + 5
                ready = read_pipe(api, proc.stderr, until, ack=True)
                require(ready.splitlines() == [b"ready 1200000"] and ready.endswith(b"\n"),
                        "missing observer readiness")
                require(proc.stdin.write(b"P") == 1, "checkpoint command failed")
                reply = read_pipe(api, proc.stderr, until, ack=True)
                fields = reply.split()
                require(len(fields) == 8 and fields[0] == b"prefix" and all(x.isdigit() for x in fields[1:])
                        and reply.endswith(b"\n") and reply.count(b"\n") == 1, "bad checkpoint reply")
                yield proc, list(map(int, fields[1:]))
            finally:
                record["stop_ns"] = time.monotonic_ns()
                record["forced"] = False
                try:
                    if proc.poll() is None:
                        require(proc.stdin.write(b"X") == 1, "stop command failed")
                    record["exit"] = proc.wait(timeout=5)
                    record["trailing"] = len(read_pipe(api, proc.stderr, time.monotonic() + 1))
                finally:
                    if proc.poll() is None:
                        record["forced"] = True
                        proc.kill()
                        record["exit"] = proc.wait(timeout=2)
                    proc.stdin.close()
                    proc.stderr.close()
                    proc._handle.Close()
                    record["pipes_closed"] = proc.stdin.closed and proc.stderr.closed
                    record["handle_closed"] = proc._handle.closed
                    _, active = runner.query_job_process_ids(api, job)
                    record["remaining"] = runner.wait_for_job_release(
                        api, job, active=active, deadline_ns=record["stop_ns"] + 8 * SECOND)
    finally:
        if not api.CloseHandle(job):
            raise ctypes.WinError(ctypes.get_last_error())
        record["released_ns"] = time.monotonic_ns()


def _project(arm, inert, directory, grant):
    """Keep the original proposal immutable. Redirect only the replay copy."""
    fixture = deepcopy(arm)
    fixture.update(future_output=str(directory), inert_only=grant)
    spec = fixture["control"]
    spec.update(gpu="GPU-11223344-5566-7788-9911-223344556677", probe="fixture.exe", cupti="test.dll")
    spec["wddm"]["observer"] = str(inert)
    spec["pins"][str(inert)] = INERT
    return fixture


def _prepare(directory, plan, records):
    """Bind the fixture bytes to this attempt before starting either process."""
    control = _write(directory / "control.json", wire(plan))
    owner, job, monitor, isolation = (records[n][0] for n in
                                       ("owner.json", "job.json", "smi.json", "isolation.json"))
    for entry in (owner, job):
        entry.update(plan=control, output=str(directory))
    binding = _write(directory / "owner.json", wire(owner))
    points = records["counters.jsonl"]
    marks = {row["event"]: row for row in points}
    head = marks["start"]
    head.update(binding=binding, observer=INERT)
    marks["launch"]["plan"] = control
    isolation["identity"][0] = binding
    monitor["sampler"] = compare.w.sampler_binding(plan, head["parent"], head["born"])
    cut = points.index(marks["launch"])
    _write(directory / "counters.jsonl", b"".join(map(wire, points[:cut])))
    return marks, points[cut:]


def _complete(directory, plan, records, tail, checkpoint, release):
    marks, rest = tail
    for name, mark in (("armed", "copy_start"), ("measured", "copy_stop"),
                       ("job", "cleanup"), ("smi", "cleanup"), ("isolation", None)):
        leaf = name + ".json"
        pin = _write(directory / leaf, wire(records[leaf][0]))
        if mark:
            marks[mark][name] = pin
    marks["end"]["trace"] = plans.digest(directory / "dxg.jsonl")
    with (directory / "counters.jsonl").open("ab") as stream:
        stream.write(b"".join(map(wire, rest)))
    release["observer"][2:] = [plan["wddm"]["observer"], INERT]
    inner, outer = compare.seals(directory, plan, checkpoint, release)
    _write(directory / "seal.json", inner)
    return _write(directory / "comparison-seal.json", outer)


def _clean(state):
    observer, worker = state["observer"], state["worker"]
    stop = observer["stop_ns"]
    require(observer["exit"] == observer["trailing"] == 0 and observer["forced"] is False
            and observer["remaining"] == [] and observer["handle_closed"] is observer["pipes_closed"] is True,
            "observer exit or drain failed")
    release = worker["cleanup"]
    require(release["exit_code"] == release["output_bytes"] == 0 and release["forced"] is False
            and release["active_after_wait"] == []
            and release["process_handle_closed"] is release["pipes_closed"] is True
            and 0 <= release["elapsed_ms"] <= release["release_ms"] <= plans.LIMITS["max_release_ms"]
            and worker["member"]["pid"] != observer["member"]["pid"] and "cancelled" not in worker,
            "worker exit or drain failed")
    samples = state["admission_ns"]
    require(len(samples) >= 3 and all(type(v) is int for v in samples) and samples == sorted(samples)
            and samples[0] <= state["claimed_ns"] <= state["checkpoint_ns"] <= samples[1]
            <= worker["dispatch_ns"] <= samples[-1] <= worker["ack_ns"]
            <= worker["reply_ns"] < worker["close_ns"] <= worker["exit_ns"] <= stop
            <= observer["released_ns"] <= state["released_ns"]
            and worker["exit_ns"] <= worker["dispatch_ns"] + plans.LIMITS["max_worker_seconds"] * SECOND
            and state["released_ns"] - worker["close_ns"] <= plans.LIMITS["max_release_ms"] * 1_000_000,
            "misordered or late supervisor proof")


def _request(state, prefix):
    return wire(dict(pair=state["pair"], arm=state["arm"], grant=state["grant"],
                     events=state["events"], checkpoint=sha256(wire(prefix)),
                     observer=sha256(wire(state["observer"]["member"]))))


def _challenge(status):
    return sha256(wire([status["request"], status["member"], status["ack_ns"]]))


def _answer(status):
    return dict(pid=status["member"]["pid"], request_sha256=status["request"],
                inert=True, challenge=_challenge(status))


def _wait_reply(worker, deadline, cancelled):
    """Poll only this pipe. Check cancellation before accepting even buffered data."""
    import msvcrt
    stream = worker.process.stdout
    handle = msvcrt.get_osfhandle(stream.fileno())
    size = wintypes.DWORD()
    while time.monotonic() < deadline:
        if cancelled():
            raise InterruptedError("cancelled after ACK")
        if not worker.api.PeekNamedPipe(handle, None, 0, None, ctypes.byref(size), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if size.value:
            return read_pipe(worker.api, stream, deadline, ack=True, limit=1024)
        time.sleep(0.005)
    raise TimeoutError("inert reply deadline")


class Supervisor:
    """A single-use, offline attempt. Caller supplies a separately pinned test ticket."""

    def __init__(self, folder, pair, arm, root, grant, *, echo="normal"):
        require(echo in ("normal", "delay", "corrupt"), "unknown inert echo")
        self.echo = echo
        self.folder, self.pair, self.arm = folder, pair, arm
        self.root, self.grant = root, grant
        self.output = root / "attempt"
        self.directory = self.output / "evidence"
        frozen = plans.check(folder, pair)
        self.profile = frozen[arm]
        self.first_plan = sha256(wire(frozen["hags-on"]))
        self.candidate = sha256(wire(self.profile))
        self.image = Path(self.profile["control"]["wddm"]["observer"]).with_name("inert.exe")
        self.runner = job_runner(self.profile["control"]["runner"])
        self.state = dict(pair=pair, arm=arm, proposal=self.candidate, grant=grant, admission_ns=[],
                          owner=os.getpid(), supervisor=plans.digest(__file__),
                          observer={}, worker={}, timing_valid=False, capture=False)

    def _inputs(self):
        frozen = plans.check(self.folder, self.pair)
        require(wire(frozen[self.arm]) == wire(self.profile)
                and self.candidate == sha256(wire(self.profile)), "changed arm")
        require(self.root.resolve() == self.root and self.root.is_dir() and self.folder not in self.root.parents
                and self.root != self.folder and all(not Path(v["future_output"]).exists()
                                                    for v in frozen.values()), "occupied or redirected output")
        require(plans.digest(self.image) == INERT, "changed inert image")

    def _binding(self, grant, session, owner):
        compare.control(self.profile, self.pair, session)
        first, last = grant["issued_ns"], grant["expires_ns"]
        require(type(first) is type(last) is int and 0 < last-first <= plans.LIMITS["max_worker_seconds"] * SECOND,
                "expired or future permit")
        # The off test is a separate hypothetical branch. A successful on
        # witness (including the positive fixture) can never authorize it.
        precondition = None
        if self.arm == "hags-off":
            precondition = dict(simulated=True, on_plan=self.first_plan, controls_complete=True,
                                released=True, execution_witness=False, restart_verified=True)
        expected = dict(kind="inert-only-v1", pair=self.pair, arm=self.arm, proposal=self.candidate,
                        owner=owner, output=str(self.output), session=session, observer=INERT,
                        supervisor=plans.digest(__file__),
                        precondition=precondition, echo=self.echo, issued_ns=first, expires_ns=last)
        require(wire(grant) == wire(expected), "wrong inert permit")

    def _permit(self, observe):
        start = time.monotonic_ns()
        seen = observe()
        now = time.monotonic_ns()
        grant = plans.read_pin(self.root / "permit.json", self.grant)
        require(type(seen["observed_ns"]) is int and start <= seen["observed_ns"] <= now,
                "stale adapter sample")
        self._binding(grant, seen["session"], os.getpid())
        require(grant["issued_ns"] <= start <= now < grant["expires_ns"], "expired or future permit")
        self.state["admission_ns"].append(seen["observed_ns"])
        return seen["session"]["nonce"]

    def _dispatch(self, worker, trace, plan, checkpoint, observe, cancelled):
        status = self.state["worker"]
        packet = _request(self.state, checkpoint)

        def request():
            require(not cancelled() and trace.poll() is None, "cancelled or observer exited")
            nonce = self._permit(observe)
            require((self.root / ("used-" + nonce)).read_bytes() == wire(dict(grant=self.grant))
                    and (self.directory / "control.json").read_bytes() == wire(plan)
                    and (self.output / "checkpoint.json").read_bytes() == wire(checkpoint)
                    and compare.checkpoint(self.directory, plan, checkpoint["reply"]) == checkpoint,
                    "changed pre-dispatch checkpoint")
            return packet

        self._inputs()
        request()
        status["dispatch_ns"] = time.monotonic_ns()
        deadline = status["dispatch_ns"] / SECOND + plans.LIMITS["max_worker_seconds"]
        try:
            token = worker.start([sys.executable, "-I", "-S", "-B", "-u", "-c", ECHO, self.echo], request)
            status["ack_ns"] = time.monotonic_ns()
            proc = worker.process
            status.update(request=token.request_sha256,
                          member=_check_member(self.runner, worker.api, worker.job, proc, Path(sys.executable)))
            require([status["member"]] == worker.members, "worker identity changed")
            challenge = (_challenge(status) + "\n").encode()
            require(proc.stdin.write(challenge) == len(challenge), "incomplete challenge")
            raw = _wait_reply(worker, min(deadline, time.monotonic() + REPLY_LIMIT), cancelled)
            status["reply_ns"] = time.monotonic_ns()
            require(time.monotonic() <= deadline and raw.endswith(b"\n") and raw.count(b"\n") == 1
                    and wire(plans.json_value(raw)) == wire(_answer(status)),
                    "late, incomplete or unbound response")
            require(not cancelled() and trace.poll() is None, "cancelled or observer exited")
            status["response"] = _write(self.output / "reply.json", raw)
        except BaseException:
            if worker.cancel(worker.ticket):
                status["cancelled"] = True
            raise
        finally:
            status["close_ns"] = time.monotonic_ns()
            if worker.assigned:
                worker._close()
                status["exit_ns"] = time.monotonic_ns()

    def run(self, observe, events, records, release, *, cancelled=lambda: False):
        """Dispatch only the fixed Python echo. Preserve the first failed attempt."""
        self._inputs()
        nonce = self._permit(observe)
        require(not self.output.exists() and not cancelled(), "occupied or cancelled attempt")
        worker = _Worker(self.runner, self.profile["control"]["gpu"])
        claimed = False
        state = self.state
        try:
            with worker:
                # Exclusive across arms, then exclusive on disk across process restarts.
                _write(self.root / ("used-" + nonce), wire(dict(grant=self.grant)))
                self.output.mkdir()
                claimed = True
                state["claimed_ns"] = time.monotonic_ns()
                self.directory.mkdir()
                fixture = _project(self.profile, self.image, self.directory, self.grant)
                session = plans.read_pin(self.root / "permit.json", self.grant)["session"]
                simulated = dict(session, nonce=FIXTURE_NONCE, gpu=fixture["control"]["gpu"], luid=123)
                plan = compare.control(fixture, self.pair, simulated)
                records = deepcopy(records)
                tail = _prepare(self.directory, plan, records)
                state["events"] = _write(self.output / "events.bin", events)
                with _observer(self.runner, self.image, self.output, state["observer"]) as (trace, reply):
                    ack = compare.checkpoint(self.directory, plan, reply)
                    state["checkpoint_ns"] = time.monotonic_ns()
                    state["checkpoint"] = _write(self.output / "checkpoint.json", wire(ack))
                    self._dispatch(worker, trace, plan, ack, observe, cancelled)
            state["released_ns"] = time.monotonic_ns()
            state["worker"]["cleanup"] = worker.cleanup
            # Seal available bytes even on a final loss. The seal is not a pass.
            tail[0]["end"]["exit"] = state["observer"]["exit"]
            state["seal"] = _complete(self.directory, plan, records, tail, ack, deepcopy(release))
            self._verify(state)
            require(not cancelled(), "cancelled before acceptance")
            return _write(self.output / "accepted.json", wire(state))
        except BaseException as exc:
            if claimed:
                state["worker"].update(cleanup=worker.cleanup, phases=worker.events)
                state["failed_ns"] = time.monotonic_ns()
                files = {p.name: plans.digest(p) for p in self.directory.glob("*") if p.is_file()}
                _write(self.output / "refused.json", wire(dict(reason=str(exc), state=state, files=files)))
            raise

    def verify(self, receipt_hash):
        return self._verify(plans.read_pin(self.output / "accepted.json", receipt_hash))

    def _verify(self, state):
        """Bind the outer lifecycle to the checkpoint and both immutable readers."""
        self._inputs()
        require(state["capture"] is state["timing_valid"] is False
                and (state["pair"], state["arm"], state["proposal"], state["grant"]) ==
                (self.pair, self.arm, self.candidate, self.grant)
                and state["supervisor"] == plans.digest(__file__)
                and "failed_ns" not in state and not (self.output / "refused.json").exists(),
                "wrong or failed attempt")
        _clean(state)
        grant = plans.read_pin(self.root / "permit.json", self.grant)
        self._binding(grant, grant["session"], state["owner"])
        nonce = grant["session"]["nonce"]
        require((self.root / ("used-" + nonce)).read_bytes() == wire(dict(grant=self.grant))
                and grant["issued_ns"] <= state["admission_ns"][0] <= state["admission_ns"][-1] < grant["expires_ns"]
                and plans.digest(self.output / "events.bin") == state["events"], "changed approval or input")
        checkpoint = plans.read_pin(self.output / "checkpoint.json", state["checkpoint"])
        outer = plans.read_pin(self.directory / "comparison-seal.json", state["seal"])
        require(wire(checkpoint) == wire(outer["observer"]["checkpoint"]), "wrong arm checkpoint")
        for role, image in (("observer", self.image), ("worker", Path(sys.executable))):
            member = state[role]["member"]
            require(member["status"] == "identified" and member["in_job"] is True
                    and Path(member["executable_path"]) == image and member["created_at_utc"],
                    "wrong Job identity")
        worker = state["worker"]
        packet = _request(state, checkpoint)
        result = plans.read_pin(self.output / "reply.json", worker["response"])
        require(worker["request"] == sha256(packet)
                and wire(result) == wire(_answer(worker)), "wrong worker proof")
        fixture = _project(self.profile, self.image, self.directory, self.grant)
        return compare.replay(self.directory, fixture, self.pair, state["seal"])


def readback(folder, pair, root, accepted_hash):
    """Verify an externally pinned terminal in a fresh process, without dispatch."""
    state = plans.read_pin(root / "attempt/accepted.json", accepted_hash)
    return Supervisor(folder, pair, state["arm"], root, state["grant"]).verify(accepted_hash)
