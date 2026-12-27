"""Model-free Windows LTS qualification. Only the Python fixtures below are launched."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
import uuid

from intake import sha256
from single_worker import Busy, SingleWorker, check_isolation, job_runner, read_pipe


RUNNER = Path("D:/Compact_Evidence/candle/runs/qwen38-27b-text-preflight-20261127"
              "/artifacts/windows_job_runner.py")
REQUEST = b'{"prompt":"single-worker fixture"}\n'
SCRIPT = [sys.executable, "-E", "-s", "-S", "-B", "-u", str(Path(__file__).resolve())]
OBSERVED = {}


def line(value):
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def fixture_report():
    return dict(request_index=0, text="inert reply", reset_verified=True,
                request_context=dict(request_index=0, position_before=0, prefix_reuse_enabled=False,
                                     prefix_reuse_active=False, prefix_reused_tokens=0))


def inert(mode):
    request = sys.stdin.buffer.readline(1025)
    if request != REQUEST:
        return 11
    if mode == "startup-failure":
        return 12
    if mode == "silent":
        sys.stdin.buffer.read(1)  # No ACK. Wait for the owner to time out.
        return 19
    pids = [os.getpid()]
    if mode in ("stuck", "inherited-pipe"):
        # Retain the actual output handle, even if this worker exits first.
        child = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time; time.sleep(30)"],
                                 stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr,
                                 creationflags=subprocess.DETACHED_PROCESS)
        pids.append(child.pid)
    report = fixture_report()
    if mode == "bad-context":
        report["request_context"]["position_before"] = 7
    reply = line(report)
    if mode in ("buffered", "inherited-pipe"):
        sys.stdout.buffer.write(reply)
    # Fixture only. Keep the native result stream free of control messages.
    digest = sha256(request + b"stale" if mode == "stale-ack" else request)
    sys.stderr.buffer.write(line(dict(pid=os.getpid(), pids=sorted(pids), request_sha256=digest)))
    if sys.stdin.buffer.read(1):
        return 13  # The busy contender must never put a byte on this pipe.
    if mode == "stuck":
        time.sleep(30)
    elif mode == "duplicate":
        sys.stdout.buffer.write(reply * 2)
    elif mode == "partial":
        sys.stdout.buffer.write(reply[:-1])
    elif mode not in ("buffered", "inherited-pipe"):
        sys.stdout.buffer.write(reply)
    return 14 if mode == "bad-exit" else 0


def request():
    return REQUEST


def validate(row):
    return row.get("text") == "inert reply"


def owner_probe(mode, runner, slot):
    try:
        with SingleWorker(job_runner(runner), slot) as owner:
            if mode == "contender":
                return 15
            owner.start([*SCRIPT, "--inert", "stuck"], request)
            sys.stdout.buffer.write(line(owner.members))
            if sys.stdin.buffer.read(1) == b"x":
                os._exit(16)  # Bypass finally to exercise kill-on-close.
            return 17
    except Busy:
        return 18


class ProtocolTests(unittest.TestCase):
    def test_index_and_reset_witness_are_required_and_typed(self):
        check_isolation(fixture_report())
        for field, value in (("request_index", 1), ("request_index", False),
                             ("reset_verified", 1), ("prompt_cache", {}),
                             ("request_context", None)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                check_isolation({**fixture_report(), field: value})
        for field, value in (("request_index", 1), ("position_before", 7),
                             ("prefix_reuse_enabled", True), ("prefix_reuse_active", True),
                             ("prefix_reused_tokens", 1)):
            row = fixture_report()
            row["request_context"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_isolation(row)
            del row["request_context"][field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                check_isolation(row)

    def test_unpinned_runner_is_not_loaded(self):
        with self.assertRaisesRegex(ValueError, "wrong Windows Job runner"):
            job_runner(__file__)


@unittest.skipUnless(os.name == "nt", "Windows Job Objects required")
class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = job_runner(RUNNER)

    def setUp(self):
        self.slot = uuid.uuid4().hex
        self.records = OBSERVED[self._testMethodName] = []

    def worker(self):
        return SingleWorker(self.runner, self.slot)

    def released(self, owner, *, code=0, forced=False):
        self.assertIsNone(owner.job)
        self.assertEqual(owner.events[-1], "released")
        self.assertTrue(owner.cleanup["pipes_closed"])
        self.assertTrue(owner.cleanup["process_handle_closed"])
        self.assertEqual(owner.cleanup["active_after_wait"], [])
        self.assertEqual(owner.cleanup["exit_code"], code)
        self.assertIs(owner.cleanup["forced"], forced)
        self.assertLessEqual(owner.cleanup["release_ms"], 1000 * self.runner.CLEANUP_WAIT_SECONDS)
        self.records.append(dict(slot=owner.slot, ticket=vars(owner.ticket), events=owner.events,
                                 members=owner.members, cleanup=owner.cleanup))

    def test_busy_cancel_late_reply_then_fresh_eof(self):
        with self.worker() as first:
            old = first.start([*SCRIPT, "--inert", "late"], request)
            with self.assertRaises(Busy):
                first.start([], request)
            other = subprocess.run([*SCRIPT, "--owner", "contender", str(RUNNER), self.slot],
                                   timeout=5, check=False)
            self.assertEqual(other.returncode, 18)
            self.assertTrue(first.cancel(old))
            self.assertFalse(first.cancel(old))
            with self.assertRaises(Busy), self.worker():
                self.fail("early release")
            self.assertIsNone(first.finish(old, lambda _: self.fail("late validation")))
            self.assertEqual(first.events, ["claimed", "sent", "acknowledged", "cancelled",
                                            "stdin_closed", "pipes_eof", "drained", "late_refused"])
        self.released(first)
        self.records[-1]["busy_refusals"] = ["same_owner", "other_process", "before_release"]
        self.records[-1]["contender_exit"] = other.returncode
        with self.worker() as fresh:
            ticket = fresh.start([*SCRIPT, "--inert", "fresh"], request)
            self.assertEqual(old.request_sha256, ticket.request_sha256)
            self.assertNotEqual(old.generation, ticket.generation)
            self.assertFalse(fresh.cancel(old))
            with self.assertRaisesRegex(ValueError, "stale"):
                fresh.finish(old, validate)
            self.assertEqual(fresh.finish(ticket, validate), fixture_report())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                fresh.finish(ticket, validate)
            self.assertFalse(fresh.cancel(ticket))
        self.released(fresh)
        self.records[-1]["refusals"] = ["stale_cancel", "stale_finish", "duplicate_finish",
                                       "cancel_after_accept"]
        # The cancelled reply was byte-for-byte eligible except for its generation.
        expected = sha256(line(fixture_report()))
        self.assertEqual(first.cleanup["output_sha256"], expected)
        self.assertEqual(fresh.cleanup["output_sha256"], expected)
        self.assertEqual(fresh.events.count("accepted"), 1)

    def test_competing_submit_while_the_first_packet_is_being_bound(self):
        reading, proceed = threading.Event(), threading.Event()

        def read_slowly():
            reading.set()
            self.assertTrue(proceed.wait(timeout=3))
            return REQUEST

        with self.worker() as owner, ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(owner.start, [*SCRIPT, "--inert", "fresh"], read_slowly)
            try:
                self.assertTrue(reading.wait(timeout=3))
                with self.assertRaises(Busy):
                    owner.start([], lambda: self.fail("busy client read its packet"))
            finally:
                proceed.set()
            ticket = first.result(timeout=6)
            self.assertEqual(owner.finish(ticket, validate), fixture_report())
        self.released(owner)

    def test_cancel_after_reply_is_buffered(self):
        with self.worker() as owner:
            ticket = owner.start([*SCRIPT, "--inert", "buffered"], request)
            self.assertTrue(owner.cancel(ticket))
            self.assertIsNone(owner.finish(ticket, validate))
        self.released(owner)
        self.assertEqual(owner.cleanup["output_sha256"], sha256(line(fixture_report())))
        self.assertIn("late_refused", owner.events)

    def test_cancel_during_final_validation(self):
        with self.worker() as owner:
            ticket = owner.start([*SCRIPT, "--inert", "fresh"], request)

            def checking(row):
                cancel = threading.Thread(target=owner.cancel, args=(ticket,))
                cancel.start()
                cancel.join(timeout=2)
                self.assertFalse(cancel.is_alive())
                return validate(row)

            self.assertIsNone(owner.finish(ticket, checking))
        self.released(owner)
        self.assertIn("late_refused", owner.events)

    def test_changed_request_refused_after_ack(self):
        packet = REQUEST
        with self.worker() as owner:
            ticket = owner.start([*SCRIPT, "--inert", "fresh"], lambda: packet)
            packet = REQUEST[:-1] + b" \n"
            with self.assertRaisesRegex(ValueError, "changed request"):
                owner.finish(ticket, validate)
        self.released(owner)
        self.assertNotIn("accepted", owner.events)

    def test_request_changed_before_dispatch_is_never_sent(self):
        reads = iter((REQUEST, b'{"prompt":"changed"}\n'))
        with self.worker() as owner, self.assertRaisesRegex(ValueError, "before dispatch"):
            owner.start([*SCRIPT, "--inert", "fresh"], lambda: next(reads))
        self.released(owner, code=11)
        self.assertNotIn("sent", owner.events)

    def test_wrong_answer_or_late_binding_change_cannot_publish(self):
        packet = REQUEST

        def change_during_check(row):
            nonlocal packet
            packet = b'{"prompt":"changed"}\n'
            return validate(row)

        for check, message in ((lambda _: False, "unexpected fixture reply"),
                               (change_during_check, "changed request")):
            with self.worker() as owner:
                ticket = owner.start([*SCRIPT, "--inert", "fresh"], lambda: packet)
                with self.assertRaisesRegex(ValueError, message):
                    owner.finish(ticket, check)
            self.released(owner)
            self.assertNotIn("accepted", owner.events)

    def test_cancel_reaps_stuck_worker_and_descendant(self):
        with self.worker() as owner:
            ticket = owner.start([*SCRIPT, "--inert", "stuck"], request)
            self.assertEqual(len(owner.members), 2)
            self.assertTrue(owner.cancel(ticket))
            self.assertIsNone(owner.finish(ticket, validate))
        self.released(owner, code=self.runner.JOB_TIMEOUT_EXIT_CODE, forced=True)
        self.assertIn("cancelled_without_reply", owner.events)
        with self.worker() as fresh:
            current = fresh.start([*SCRIPT, "--inert", "fresh"], request)
            self.assertFalse(fresh.cancel(ticket))
            self.assertEqual(fresh.finish(current, validate), fixture_report())
        self.released(fresh)

    def test_exited_worker_with_inherited_pipe_cannot_pass(self):
        with self.worker() as owner:
            ticket = owner.start([*SCRIPT, "--inert", "inherited-pipe"], request)
            self.assertEqual(len(owner.members), 2)
            with self.assertRaisesRegex(ValueError, "exit cleanly"):
                owner.finish(ticket, validate)
        self.released(owner, forced=True)
        self.assertEqual(owner.cleanup["output_sha256"], sha256(line(fixture_report())))

    def test_startup_failure_and_bad_deliveries(self):
        with self.worker() as owner, self.assertRaisesRegex(ValueError, "missing worker ACK"):
            owner.start([*SCRIPT, "--inert", "startup-failure"], request)
        self.released(owner, code=12)
        with self.worker() as owner, self.assertRaisesRegex(ValueError, "unbound worker ACK"):
            owner.start([*SCRIPT, "--inert", "stale-ack"], request)
        self.released(owner)
        for mode, code, error in (("duplicate", 0, "one complete result"),
                                  ("partial", 0, "one complete result"),
                                  ("bad-exit", 14, "exit cleanly"),
                                  ("bad-context", 0, "request context")):
            with self.subTest(mode=mode), self.worker() as owner:
                ticket = owner.start([*SCRIPT, "--inert", mode], request)
                with self.assertRaisesRegex(ValueError, error):
                    owner.finish(ticket, validate)
            self.released(owner, code=code)
            self.assertNotIn("accepted", owner.events)

    def test_missing_ack_has_a_deadline(self):
        with self.worker() as owner, self.assertRaisesRegex(TimeoutError, "acknowledgement"):
            owner.start([*SCRIPT, "--inert", "silent"], request)
        self.released(owner, code=19)
        self.assertNotIn("accepted", owner.events)

    def test_job_closes_on_abrupt_owner_death(self):
        api = self.runner.configure_kernel32()
        api.WaitForSingleObject.argtypes = (ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD)
        api.WaitForSingleObject.restype = ctypes.wintypes.DWORD
        handles = []
        with subprocess.Popen([*SCRIPT, "--owner", "die", str(RUNNER), self.slot],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as parent:
            try:
                raw = read_pipe(api, parent.stdout, time.monotonic() + 8, ack=True)
                members = json.loads(raw)
                self.assertEqual(len(members), 2)
                for member in members:
                    handle = api.OpenProcess(0x100000, False, member["pid"])  # SYNCHRONIZE
                    self.assertTrue(handle)
                    handles.append(handle)
                    self.assertEqual(api.WaitForSingleObject(handle, 0), 258)  # WAIT_TIMEOUT
                start = time.monotonic()
                deadline = start + self.runner.CLEANUP_WAIT_SECONDS
                parent.stdin.write(b"x")
                self.assertEqual(parent.wait(timeout=5), 16)
                for handle in handles:
                    remaining = max(0, int((deadline - time.monotonic()) * 1000))
                    self.assertEqual(api.WaitForSingleObject(handle, remaining), 0)
                self.assertEqual(read_pipe(api, parent.stdout, deadline), b"")
                self.records.append(dict(slot=self.slot, owner_pid=parent.pid, members=members, signalled=2,
                                         elapsed_ms=round((time.monotonic() - start) * 1000, 3)))
            finally:
                for handle in handles:
                    api.CloseHandle(handle)
                if parent.poll() is None:
                    parent.kill()
                    parent.wait(timeout=5)
        with self.worker():
            pass


if __name__ == "__main__":
    if sys.argv[1:2] == ["--inert"]:
        raise SystemExit(inert(sys.argv[2]))
    if sys.argv[1:2] == ["--owner"]:
        raise SystemExit(owner_probe(*sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, default=RUNNER)
    args = parser.parse_args()
    RUNNER = args.runner.resolve(strict=True)
    result = unittest.main(argv=[sys.argv[0]], verbosity=2, exit=False).result
    print(json.dumps(dict(tests=result.testsRun, skipped=len(result.skipped), errors=len(result.errors),
                          failures=len(result.failures), observed=OBSERVED), separators=(",", ":")))
    raise SystemExit(0 if result.wasSuccessful() and not result.skipped and OBSERVED else 1)
