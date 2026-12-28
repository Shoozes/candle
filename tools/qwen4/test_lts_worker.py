"""Model-free protocol and Windows pipe tests for the resident LTS launcher."""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
import uuid

from intake import sha256
from lts_worker import NativeWorker, check_event, check_events_against_result
from qualify_lts import check_expert_graph, command, score
from wddm_timing import SHARED
from resident_experts import gpu_timing_errors
from single_worker import Busy, Ticket, check_isolation, job_runner
from test_single_worker import RUNNER


PACKET = json.dumps(dict(prompt="source" * 3000)).encode() + b"\n"
TICKET = Ticket("example", sha256(PACKET))
ACK = dict(event="acknowledged", position_before=0, prefix_reuse_enabled=False,
           pid=35, request_index=0, request_sha256=TICKET.request_sha256, prompt_ids_sha256="a"*64)
TOKEN = dict(event="decision", decision_index=0, token_id=19, elapsed_us=110, pid=35,
             request_index=0, request_sha256=TICKET.request_sha256)


class Protocol(unittest.TestCase):
    def test_graph_only_in_explicit_shared_diagnostic(self):
        plan = dict(exe="app", config="config", vocab="v", weights="w")
        flag = "--gguf-expert-graph"
        self.assertNotIn(flag, command(plan))
        plan["expert_graph"] = True
        with self.assertRaises(ValueError):
            command(plan)
        plan["diagnostic"] = SHARED
        self.assertEqual(command(plan).count(flag), 1)
        for override in (dict(expert_graph=1), dict(cupti_copy={}), dict(diagnostic="suite1")):
            with self.assertRaises(ValueError):
                command(plan | override)

    def test_exact_graph_counts_across_reset_and_warm_request(self):
        def counts(n):
            return dict(primers=40, captures=40, launches=n, replays=n - 40, setup_us=200)
        cold = dict(before=dict.fromkeys(counts(0), 0), first=counts(200), total=counts(440))
        prior = check_expert_graph(dict(generated_token_ids=[1]*6, expert_graph=cold), None)
        warm = dict(before=prior, first=counts(1040), total=counts(1640))
        row = dict(generated_token_ids=[1]*15, expert_graph=warm)
        self.assertEqual(check_expert_graph(row, prior), warm["total"])
        for stage, delta in (("before", {"replays": 0}), ("first", {"primers": 41}),
                             ("first", {"launches": True}), ("total", {"setup_us": 201}),
                             ("total", {"captures": 80}), ("total", {"replays": 1599})):
            with self.assertRaises(ValueError):
                check_expert_graph(row | {"expert_graph": warm | {stage: warm[stage] | delta}}, prior)
        with self.assertRaises(ValueError):
            check_expert_graph({}, None)

    def test_exact_identity_and_order(self):
        def check(event, seen):
            check_event(event, TICKET, 35, 0, "a"*64, seen)

        check(ACK, [])
        check(TOKEN, [ACK])
        for changes in (dict(pid=36), dict(request_sha256="b"*64), dict(request_index=False),
                        dict(position_before=1), dict(prefix_reuse_enabled=True),
                        dict(prompt_ids_sha256="c"*64), dict(event="decision")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check(ACK | changes, [])
        for event in (TOKEN, TOKEN | dict(decision_index=2),
                      TOKEN | dict(decision_index=1, elapsed_us=109),
                      TOKEN | dict(decision_index=1, elapsed_us=111, token_id=False)):
            with self.assertRaises(ValueError):
                check(event, [ACK, TOKEN])
        row = dict(generated_token_ids=[19], stop_token=248046)
        with self.assertRaises(ValueError):
            check_events_against_result([ACK, TOKEN], row)
        with self.assertRaises(ValueError):
            check_events_against_result([ACK, TOKEN, TOKEN], row)
        with self.assertRaises(ValueError):
            check_isolation(dict(request_index=1, reset_verified=True,
                                 request_context=dict(request_index=0, position_before=0,
                                                      prefix_reuse_enabled=False,
                                                      prefix_reuse_active=False, prefix_reused_tokens=0)), 1)

    def test_timing_includes_all_warm_cases_and_separates_cold(self):
        traces = [dict(from_launch_ms=50000, ttft_ms=ms, decode_wall_tps=29)
                  for ms in [50000] + [19000]*5 + [20000] + [24000]*5]
        rows = [{"long_context": {"decode_tokens_per_second": 30}} for _ in traces]
        grade = score(rows, traces)
        self.assertEqual(grade["cold_launch_ms"], 50000)
        self.assertEqual(grade["median_warm_ms"], 20000)
        self.assertTrue(grade["within_targets"])
        traces[6]["ttft_ms"] += 1
        self.assertFalse(score(rows, traces)["within_targets"])
        traces[6]["ttft_ms"] = 100
        for r in rows[:7]:
            r["long_context"]["decode_tokens_per_second"] = 29.99
        self.assertFalse(score(rows, traces)["within_targets"])

    def test_new_process_pressure_or_gap_rejects_timing(self):
        running, released = [1, 8000, [77]], [2, 23000, []]
        self.assertEqual(gpu_timing_errors(23000, [running, released], 1, {77}), set())
        for sample in ([1, 8000, []], [1, 8000, [77, 99]], [1, 2047, [77]]):
            self.assertTrue(gpu_timing_errors(23000, [sample, released], 1, {77}))
        for sample in ([7, 23000, []], [2, 21000, []], [2, 23000, [77]]):
            self.assertTrue(gpu_timing_errors(23000, [running, sample], 1, {77}))


# Separate standard-library child. Both lines exceed a Windows anonymous pipe buffer.
SCRIPT = """
import hashlib, json, os, sys, time
for i, raw in enumerate(sys.stdin.buffer):
    fields = dict(pid=os.getpid(), request_index=i, request_sha256=hashlib.sha256(raw).hexdigest())
    def emit(**data):
        print(json.dumps(dict(fields, **data)), file=sys.stderr, flush=True)
    emit(event='acknowledged', position_before=0, prefix_reuse_enabled=False, prompt_ids_sha256='a'*64)
    time.sleep(.08)
    emit(event='decision', decision_index=0, token_id=19, elapsed_us=80000)
    time.sleep(.06)
    emit(event='decision', decision_index=1, token_id=248046, elapsed_us=140000)
    if sys.argv[1] == 'cancel':
        time.sleep(30)
    row = dict(request_index=i, generated_token_ids=[19], stop_token=248046,
               reset_verified=True, text='result'*5000, request_context=dict(
               request_index=i, position_before=0, prefix_reuse_enabled=False,
               prefix_reuse_active=False, prefix_reused_tokens=0))
    print(json.dumps(row), flush=True)
"""


@unittest.skipUnless(os.name == "nt", "Windows Job Objects required")
class WindowsProtocol(unittest.TestCase):
    def setUp(self):
        self.slot = uuid.uuid4().hex
        self.runner = job_runner(RUNNER)

    def worker(self, mode):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        worker = self.enterContext(NativeWorker(self.runner, self.slot, Path(temp.name)))
        worker.launch([sys.executable, "-I", "-S", "-B", "-u", "-c", SCRIPT, mode],
                      None, time.monotonic() + 15)
        return worker

    def test_bound_cancel_disallows_late_delivery(self):
        worker = self.worker("cancel")
        ticket = worker.begin(lambda: PACKET, "a"*64)
        with self.assertRaises(Busy):
            worker.begin(lambda: self.fail("queued"), "a"*64)
        self.assertFalse(worker.cancel(TICKET))
        self.assertEqual(worker.first_token(ticket), 19)
        worker.abort(ticket)
        self.assertTrue(worker.cleanup["forced"])
        self.assertEqual(worker.cleanup["active_after_wait"], [])
        self.assertEqual(worker.index, 0)
        self.assertEqual(len(worker.sequence), 3)
        with self.assertRaises(ValueError):
            worker.finish(ticket, 2, lambda _: self.fail("cancelled"))

    def test_two_requests_require_new_ack_and_clean_eof(self):
        worker = self.worker("stream")
        for i in range(2):
            ticket = worker.begin(lambda: PACKET, "a"*64)
            if i:
                self.assertFalse(worker.cancel(old))
                with self.assertRaises(ValueError):
                    worker.finish(old, 2, lambda _: self.fail("stale"))
            self.assertEqual(worker.first_token(ticket), 19)
            row = worker.finish(ticket, 2, lambda r: r["text"] == "result"*5000)
            self.assertEqual(row["request_index"], i)
            old = ticket
        worker.shutdown()
        self.assertTrue(worker.cleanup["pipes_closed"])
        self.assertFalse(worker.cleanup["forced"])
        self.assertEqual(worker.cleanup["exit_code"], 0)
