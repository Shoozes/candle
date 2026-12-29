"""Offline qualification only. No real grants, trace session, CUDA or system changes."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from uuid import uuid4

import hags_controller as ctl
import hags_windows as win
from hags_controller import compare, plans, sha256, wire, w
from single_worker import Busy, job_runner, SingleWorker
import test_hags_compare as fixture
from test_paired_copy import gpu, sample, tick, wall


FROZEN = PRIOR = None
# The replacement worker exits on EOF. The replacement observer has no ETW imports.
INERT = [sys.executable, "-I", "-B", "-S", "-c", "import sys; sys.stdin.buffer.read()"]


def reading(proposal, ms=50):
    return dict(session=fixture.session(proposal), qpc=tick(ms), utc=wall(ms), load=10,
                compute=[], sampled=tick(ms-1), free_mib=21504, sensor_free_mib=21504, available=22 << 30)


def ticket(proposal, pair, controller):
    # Historical, expired UTC ticks and disposable output. Never target FROZEN.
    return dict(schema="candle.qwen4.hags-live-approval.v1", id=uuid4().hex,
                issued_utc=wall(0), expires_utc=wall(45000), controller=controller, pair=pair,
                arm=proposal["arm"], proposal=sha256(wire(proposal)), output=proposal["future_output"],
                precondition=None, model=False, settings=False, attempts=1, retries=0,
                authorize="one-model-free-native-capture")


class Admission(unittest.TestCase):
    def test_exact_capacity_and_adapter_boundaries(self):
        for name in plans.ARMS:
            profile = fixture.Fixture(self, name).arm
            original = reading(profile)
            nonce = original["session"]["nonce"]
            accepted = win.admit(profile, "a"*64, nonce, original)
            self.assertEqual(accepted["comparison"]["session"], original["session"])
            self.assertIsNone(profile["control"]["wddm"]["luid"])
            for key, value in (("free_mib", 21503), ("sensor_free_mib", 21503),
                               ("available", (22 << 30)-1), ("sampled", 0),
                               ("sampled", tick(51)), ("qpc", tick(550)), ("load", True)):
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    win.admit(profile, "a"*64, nonce, dict(original, **{key: value}))
            session = original["session"]
            caps = session["capabilities"]
            for key, value in (("capabilities", dict(caps, hardware_scheduling_enabled=name == "hags-off")),
                               ("capabilities", dict(caps, wddm=3100)), ("luid", False), ("physical", 1),
                               ("engines", session["engines"][:-1]), ("gpu", "other"), ("nonce", uuid4().hex),
                               ("driver", "other"), ("os", "other")):
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    win.admit(profile, "a"*64, nonce, dict(original, session=dict(session, **{key: value})))

    def test_approval_cannot_choose_its_own_pin_or_budget(self):
        profile = fixture.Fixture(self, "hags-on").arm
        grant = ticket(profile, "a"*64, "b"*64)

        def check(value, pin=None):
            ctl._grant("hags-on", "a"*64, "b"*64, profile, value, pin or sha256(wire(value)))

        check(grant)
        with self.assertRaisesRegex(ValueError, "unapproved"):
            check(grant, "c"*64)
        for k, v in (("arm", "hags-off"), ("pair", "d"*64), ("proposal", "e"*64), ("id", "0"*32),
                     ("controller", "e"*64), ("attempts", True), ("retries", 1), ("model", True),
                     ("settings", True), ("output", "elsewhere"), ("synthetic", True),
                     ("expires_utc", wall(45000)+1), ("precondition", {})):
            with self.subTest(key=k), self.assertRaises(ValueError):
                check(dict(grant, **{k: v}))
        ctl._valid(grant, grant["issued_utc"])
        for when in (grant["issued_utc"]-1, grant["expires_utc"]):
            with self.assertRaises(ValueError):
                ctl._valid(grant, when)

    def test_missing_worker_is_a_hold_only_if_other_controls_pass(self):
        f = fixture.Fixture(self, "hags-on")
        doc = f.data["dxg.jsonl"]
        reason = "missing or competing worker execution"
        with self.assertRaisesRegex(ValueError, "competing"):
            ctl._missing_only(f.root, f.plan, reason)
        # Retain a valid worker state elsewhere, preserving both D3D12 bookends.
        states = [s for s in doc if s[0] == 0 and s[2] == 24]
        states[0][1], states[1][1] = gpu(1070), gpu(1071)
        f.seal(["dxg.jsonl"])
        with self.assertRaisesRegex(ValueError, reason):
            f.replay()
        hold = ctl._missing_only(f.root, f.plan, reason)
        self.assertEqual(hold["result"], "HOLD_MISSING_WORKER_EXECUTION")
        self.assertIs(hold["timing_valid"], False)
        with self.assertRaisesRegex(ValueError, "ambiguous copy counter"):
            ctl._missing_only(f.root, f.plan, "no isolated worker copy delta")
        for point in f.data["counters.jsonl"]:
            for row in point.get("values", []):
                if row[0] == 71:
                    row[3][4][1][2] = 0
        f.seal()
        with self.assertRaisesRegex(ValueError, "no isolated worker copy delta"):
            f.replay()
        self.assertEqual(ctl._missing_only(f.root, f.plan, "no isolated worker copy delta")["result"],
                         hold["result"])
        f.data["isolation.json"][0]["windows"]["rows"][1][9] = gpu(2200)
        f.seal(["isolation.json"])
        with self.assertRaises(ValueError):
            ctl._missing_only(f.root, f.plan, reason)
        with self.assertRaisesRegex(ValueError, "lost trace"):
            ctl._missing_only(f.root, f.plan, "lost trace")

    def test_departure_requires_exact_pid_lifetime_and_closed_jobs(self):
        observer = dict(pid=57, in_job=True, status="identified", executable_path="observer",
                        created_at_utc="2026-12-26T10:37:09.9475239Z")
        ready = dict(pid=57, born=wall(102))
        claim = dict(pid=90, born=wall(0), boot=wall(-30))
        sample = dict(observer=observer, worker=dict(pid=71), released_qpc=tick(4010),
                      remaining={"4": claim["boot"], "90": claim["born"]},
                      observer_exit=dict(code=0, forced=False, remaining=[], handle_closed=True, pipes_closed=True))

        def verify(data):
            ctl._departure(claim, data, "observer", ready, dict(exit=0))
        verify(sample)
        for key, update in (("observer", dict(pid=71)), ("observer", dict(executable_path="inert.exe")),
                            ("observer", dict(created_at_utc="2026-12-26T10:37:09.9475240Z")),
                            ("remaining", {"57": wall(4010)}), ("remaining", {"71": wall(700)}),
                            ("remaining", {"4": wall(-29)}), ("remaining", {"90": wall(1)}),
                            ("observer_exit", dict(code=False)), ("observer_exit", dict(forced=True)),
                            ("observer_exit", dict(remaining=[57])), ("observer_exit", dict(handle_closed=False)),
                            ("observer_exit", dict(pipes_closed=False))):
            changed = deepcopy(sample)
            changed[key].update(update)
            with self.subTest(key=key, update=update), self.assertRaises(ValueError):
                verify(changed)

    def test_last_dispatch_sample_cannot_be_invented(self):
        f = fixture.Fixture(self, "hags-on")
        layout = f.plan["wddm"]["engines"]
        point = sample(700, 2)
        current = dict(reading(f.arm, 701), sampled=point["q0"], sensor_free_mib=23000)
        ctl._dispatch_sample(f.root, current, layout)
        for k, v in (("sensor_free_mib", 23001), ("available", (30 << 30)+1),
                     ("qpc", point["q0"]), ("utc", wall(699)), ("sampled", point["q0"]+1)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                ctl._dispatch_sample(f.root, dict(current, **{k: v}), layout)

    def test_dispatch_expiry_and_joint_release_deadline(self):
        f = fixture.Fixture(self, "hags-on")
        marks = [r for r in f.data["counters.jsonl"] if r["event"] != "sample"]
        claim = dict(grant=ticket(f.arm, f.pair, "a"*64), qpc=tick(1), utc=wall(1),
                     boot=wall(-100), born=wall(0))
        closing = tick(2900)
        last = closing + tick(15000)

        def verify(second=640, end=last):
            ctl._window(claim, reading(f.arm), reading(f.arm, second), marks,
                        f.lifecycle["checkpoint"], closing, end)
        verify()
        for when in (600, 651):
            with self.assertRaises(ValueError):
                verify(second=when)
        with self.assertRaises(ValueError):
            verify(end=last+1)
        claim["grant"]["expires_utc"] = marks[2]["utc"]
        with self.assertRaisesRegex(ValueError, "expired"):
            verify()

    def test_off_requires_a_separate_decision_and_reboot(self):
        f = fixture.Fixture(self, "hags-off")
        grant = ticket(f.arm, "a"*64, "b"*64)

        def check():
            ctl._grant("hags-off", "a"*64, "b"*64, f.arm, grant, sha256(wire(grant)))

        with self.assertRaises(ValueError):
            check()
        grant["precondition"] = dict(on_approval="c"*64, on_receipt="d"*64,
                                     change_approval="e"*64, rollback_plan="f"*64, restarted_boot=wall(-5))
        check()
        folder = f.root / "plans"
        for result, end in ((dict(control_only=True), wall(-20)),
                            (dict(result="HOLD_MISSING_WORKER_EXECUTION"), wall(-2))):
            with patch.object(ctl, "replay", return_value=dict(result=result, end_utc=end)):
                with self.assertRaisesRegex(ValueError, "does not justify"):
                    ctl._previous(folder, grant)
        hold = dict(result=dict(result="HOLD_MISSING_WORKER_EXECUTION"), end_utc=wall(-10))
        with patch.object(ctl, "replay", return_value=hold):
            with self.assertRaises(FileNotFoundError):
                ctl._previous(folder, grant)
            rollback = f.root / "plans-rollback.md"
            rollback.write_bytes(b"offline test only")
            prior = grant["precondition"]
            prior["rollback_plan"] = plans.digest(rollback)
            prior["change_approval"] = fixture.put(f.root / "plans-hags-off-change.json", dict(
                schema="candle.qwen4.hags-change-approval.v1", pair=grant["pair"], controller=grant["controller"],
                on_receipt=prior["on_receipt"], original="hags-on", target="hags-off", restart=True,
                restore=True, rollback_plan=prior["rollback_plan"]))
            check()
            ctl._previous(folder, grant)
            rollback.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "rollback"):
                ctl._previous(folder, grant)
        with patch.object(w, "process_times", return_value={4: wall(-10), os.getpid(): wall(0)}), \
                patch.object(win.sensor, "utc", return_value=wall(1)), \
                patch.object(win.sensor, "clock", return_value=tick(1)):
            with self.assertRaisesRegex(ValueError, "unconfirmed restart"):
                ctl._claim(f.root / "new", grant)
            self.assertFalse((f.root / "new").exists())


class Bound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FROZEN is None:
            raise unittest.SkipTest("requires explicit retained pair and supervisor")
        cls.arms, cls.packet = ctl.review(*FROZEN)
        cls.index = plans.read_pin(FROZEN[0] / "pair.json", FROZEN[1])
        cls.receipt = plans.read_pin(*PRIOR)
        if (cls.receipt["result"] != "PASS_INERT_SUPERVISOR_ONLY" or
                cls.receipt["pair"]["sha256"] != FROZEN[1]):
            raise ValueError("wrong retained supervisor proof")
        cls.original = PRIOR[0].parent / "final"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "plans"
        self.enterContext(patch.object(win.Lease, "scope", "HagsLeaseTest"))
        self.enterContext(patch.object(win.lts.NativeWorker, "scope", "HagsWorkerTest"))

    def prepare(self):
        inputs = [(Path(self.index[k][0]), self.index[k][1]) for k in ("template", "receipt")]
        self.pair = plans.freeze(self.folder, *inputs)
        self.assertNotEqual(self.pair, FROZEN[1])
        profiles, review = ctl.review(self.folder, self.pair)
        self.controller = sha256(wire(review))
        self.proposal = profiles["hags-on"]
        self.output = Path(self.proposal["future_output"])
        self.assertEqual(self.output.parent, self.root)
        self.approval = self.root / "expired.json"
        self.grant = ticket(self.proposal, self.pair, self.controller)
        self.approved = fixture.put(self.approval, self.grant)
        self.args = [self.folder, self.pair, self.controller, "hags-on", self.approval, self.approved]
        self.times = {4: wall(-100), os.getpid(): wall(-1), 57: wall(102)}
        self.enterContext(patch.object(w, "process_times", return_value=self.times))
        self.now = 1
        self.enterContext(patch.object(win.sensor, "clock", side_effect=lambda: tick(self.now)))
        self.enterContext(patch.object(win.sensor, "utc", side_effect=lambda: wall(self.now)))

    def refusal(self):
        self.assertFalse((self.output / "capture.json").exists())
        failure = plans.json_value((self.output / "refused.json").read_bytes())
        self.assertFalse(failure["timing_valid"])
        self.assertEqual(failure["claim"], plans.digest(ctl._spent(self.output)))
        for name, pin in failure["files"].items():
            self.assertEqual(pin, plans.digest(self.output / name))
        print("Refusal", failure["reason"], "files", len(failure["files"]))
        return failure

    def test_original_frozen_identity_and_controller_drift(self):
        self.assertEqual(self.packet["arms"], self.index["plans"])
        self.assertEqual(self.packet["observer"], self.receipt["observer_sha256"])
        self.assertEqual(self.packet["state"], plans.PENDING)
        self.assertEqual(self.packet["thresholds"], self.receipt["thresholds"])
        for proposal in self.arms.values():
            self.assertEqual(len(proposal["control"]["pins"]), 54)
            self.assertFalse(Path(proposal["future_output"]).exists())
            self.assertFalse(ctl._spent(Path(proposal["future_output"])).exists())
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            ctl._checked(*FROZEN, "1"*64, "hags-on")
        print("Review", sha256(wire(self.packet)), "pair", FROZEN[1])

    def test_retained_inert_permits_and_successes_rejected(self):
        for arm in plans.ARMS:
            root = self.original / arm
            permit = root / "permit.json"
            source = root / "attempt/evidence"
            review = self.receipt["readback"]["arms"][arm]
            self.assertEqual(plans.digest(permit), review["grant"])
            self.assertEqual(plans.digest(source.parent / "accepted.json"), review["sha256"])
            self.assertEqual(plans.digest(source / "comparison-seal.json"), review["seal"])
            with self.assertRaisesRegex(ValueError, "wrong live approval"):
                ctl._grant(arm, FROZEN[1], sha256(wire(self.packet)), self.arms[arm],
                           plans.json_value(permit.read_bytes()), plans.digest(permit))
            seal = plans.json_value((source / "comparison-seal.json").read_bytes())
            self.assertEqual(len(seal["files"]), 10)
            self.assertEqual(seal["files"], compare.hashes(source, plans.dma.FILES))
            self.assertNotEqual(seal["observer"]["release"]["observer"][3], self.packet["observer"])
            # Reproduce a copied, completely rehashed rehearsal at the *expected*
            # path. Root checks and byte hashes alone must not promote it.
            d = self.root / arm
            d.mkdir()
            for name in [*seal["files"], "control.json", "comparison-seal.json", "seal.json"]:
                (d / name).write_bytes((source / name).read_bytes())
            claim = dict(pid=90, challenge=uuid4().hex)
            claim["nonce"] = sha256(wire(claim))[:32]
            fixture.put(ctl._spent(d), claim)
            with self.assertRaisesRegex(ValueError, "owner does not bind"):
                ctl._binding(d, claim)
            with self.assertRaisesRegex(ValueError, "unbound session"):
                ctl._binding(d, dict(claim, nonce=seal["observer"]["release"]["nonce"]))
            with self.assertRaisesRegex(ValueError, "wrong session adapter"):
                compare.replay(d, dict(self.arms[arm], future_output=str(d)), FROZEN[1],
                               plans.digest(d / "comparison-seal.json"))
            print("Rejected retained inert evidence", arm, plans.digest(d / "comparison-seal.json"))

    def test_reservation_and_failed_admission_spend_once(self):
        self.prepare()
        runner = job_runner(self.proposal["control"]["runner"])
        with win.Lease(runner, self.proposal["control"]["gpu"]), patch.object(win, "_initial") as probe:
            with self.assertRaises(Busy):
                ctl.capture(*self.args)
            probe.assert_not_called()
        self.refusal()
        before = plans.digest(ctl._spent(self.output))
        with self.assertRaisesRegex(ValueError, "occupied"):
            ctl.capture(*self.args)
        # Archiving the output alone must not reset the durable single-use marker.
        self.output.rename(self.root / "prior")
        with self.assertRaises(FileExistsError):
            ctl.capture(*self.args)
        self.assertEqual(before, plans.digest(ctl._spent(self.output)))
        self.assertFalse(self.output.exists())

    def test_repackaged_success_cannot_pass_live_replay(self):
        self.prepare()
        claim = ctl._claim(self.output, self.grant)
        old = self.original / "hags-on/attempt"
        accepted = plans.read_pin(old / "accepted.json", self.receipt["readback"]["arms"]["hags-on"]["sha256"])
        for name in [*plans.dma.FILES, "seal.json", "comparison-seal.json", "control.json"]:
            (self.output / name).write_bytes((old / "evidence" / name).read_bytes())
        data = dict(observer=accepted["observer"]["member"], worker=accepted["worker"]["member"],
                    released_qpc=tick(4010), remaining={"4": claim["boot"], str(os.getpid()): claim["born"]},
                    observer_exit=dict(code=0, forced=False, remaining=[], handle_closed=True, pipes_closed=True))
        forged = dict(schema="candle.qwen4.hags-capture.v1", claim=plans.digest(ctl._spent(self.output)),
                      native=data, seal=accepted["seal"], end_utc=wall(4000), timing_valid=False,
                      result=dict(control_only=True, timing_valid=False))

        def verify():
            pin = fixture.put(self.output / "capture.json", forged)
            ctl.replay(self.folder, self.pair, self.controller, "hags-on", self.approved, pin)
        with self.assertRaisesRegex(ValueError, "owner does not bind"):
            verify()
        # Relabel the rehearsal as this session, even replacing both seals.
        # The independent Windows endpoint evidence must still refuse it.
        initial, fresh = reading(self.proposal), reading(self.proposal, 640)
        for observation in (initial, fresh):
            observation["session"]["nonce"] = claim["nonce"]
        plan = compare.control(self.proposal, self.pair, initial["session"])
        control = fixture.put(self.output / "control.json", plan)
        owner = dict(claim=forged["claim"], owner_pid=os.getpid(), admission=initial, plan=control,
                     available_before=initial["available"], before_mib=initial["free_mib"])
        fixture.put(self.output / "owner.json", owner)
        fixture.put(self.output / "job.json", dict(owner, dispatch=fresh))
        seals = plans.read_pin(self.output / "comparison-seal.json", forged["seal"])["observer"]
        inner, outer = compare.seals(self.output, plan, **seals)
        (self.output / "seal.json").write_bytes(inner)
        (self.output / "comparison-seal.json").write_bytes(outer)
        forged["seal"] = sha256(outer)
        with self.assertRaisesRegex(ValueError, "unverified observer"):
            verify()

    def test_no_approval_or_occupied_output_cannot_launch(self):
        self.prepare()
        with patch.object(win, "_initial") as probe:
            with self.assertRaisesRegex(ValueError, "unapproved"):
                ctl.capture(*self.args[:-1], "b"*64)
            self.now = 45000
            with self.assertRaisesRegex(ValueError, "expired"):
                ctl.capture(*self.args)
            self.now = 5
            self.output.mkdir()
            with self.assertRaisesRegex(ValueError, "occupied"):
                ctl.capture(*self.args)
            probe.assert_not_called()
        self.assertFalse(ctl._spent(self.output).exists())

    def endpoints(self, *, fault=None):
        """Use the pinned runner and both Job guards with inert sensor endpoints."""
        self.prepare()
        profile = self.proposal
        control = profile["control"]
        self.sent = []
        self.spawned = []
        query = NS(luid=123, physical=0, counter_type=w.TIMER, close=lambda: None)
        sampler = NS(gpu=control["gpu"], info=lambda: (control["driver"], 0),
                     sample=lambda: (23000, set()))

        def initial():
            self.now = 50
            return {k: v for k, v in sample(49, 0).items() if k not in ("event", "index", "nonce")}

        query.sample = initial
        self.enterContext(patch.object(win.sensor, "Engines", return_value=query))
        self.enterContext(patch.object(win.sensor, "nvml_sampler", return_value=nullcontext(sampler)))
        self.enterContext(patch.object(win.sensor, "adapter", return_value=(123, 0)))
        self.enterContext(patch.object(win, "_capabilities", return_value=control["capabilities"]))
        self.enterContext(patch.object(win.psutil, "virtual_memory", return_value=NS(available=30 << 30)))
        if fault == "substituted observer":
            return
        f = fixture.Fixture(self, "hags-on")

        @contextmanager
        def recorded(lease, directory, plan, evidence):
            # Stub only the native observer. Exercise the real checkpoint,
            # clock series, counter, admission and release paths.
            rec = w.recorder(directory, plan)
            rec.nonce = plan["comparison"]["session"]["nonce"]
            rec.query, rec.hz = query, w.TICKS
            rec.child = NS(pid=57, poll=lambda: None)
            rec.sink = (directory / "counters.jsonl").open("xb")
            self.now = 100
            rec.mark("start", gpu=plan["gpu"], luid=query.luid, physical=0, counter=w.TIMER,
                     hz=w.TICKS, binding=rec.binding, parent=os.getpid(), born=self.times[os.getpid()],
                     observer=rec.identity)
            self.now = 130
            rec.mark("ready", pid=57, born=wall(102), origin=tick(120))
            member = dict(pid=57, status="identified", in_job=True, executable_path=str(rec.binary),
                          created_at_utc="2026-12-26T10:37:09.9475239Z")
            evidence["observer"] = member
            self.assertEqual(w._birth(member), self.times[57])
            for name in plans.PROTOCOL["checkpoint"]:
                rows = deepcopy(f.data[name][:17 if name == "dxg.jsonl" else 1])
                rows[0][1] = rec.nonce
                (directory / name).write_bytes(fixture.blob(rows))

            def prime(count):
                while rec.count < count:
                    row = sample(200 + 250*rec.count, rec.count)
                    row["nonce"] = rec.nonce
                    if fault == "clock" and rec.count == 1:
                        row["clocks"].pop()
                    rec._append(row)
                    rec.samples.append(row)
                    rec.count += 1
                self.now = 210 + 250*(rec.count-1)

            def prefix():
                self.sent.append("P")
                self.now = 600
                reply = list(f.ack)
                if fault == "loss":
                    reply[4] = 1
                if fault == "changed grant":
                    self.approval.write_bytes(b"{}")
                if fault == "memory":
                    sampler.sample = lambda: (21503, set())
                if fault == "mode":
                    self.enterContext(patch.object(win, "_capabilities",
                        return_value=dict(control["capabilities"], hardware_scheduling_enabled=False)))
                return reply

            rec.prime, rec.checkpoint = prime, prefix
            prime(2)
            query_ids = lease.runner.query_job_process_ids
            query_member = lease.runner.query_job_member_identity
            with rec.sink, patch.object(lease.runner, "query_job_process_ids",
                    side_effect=lambda api, job: (1, [57]) if job == lease.job else query_ids(api, job)), \
                    patch.object(lease.runner, "query_job_member_identity",
                    side_effect=lambda api, job, pid: member if job == lease.job else query_member(api, job, pid)):
                try:
                    yield rec
                finally:
                    self.sent.append("X")

        def substitute(worker, command, env):
            self.assertEqual(command[0], control["probe"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], control["gpu"])
            self.spawned.append(worker)
            return SingleWorker._spawn(worker, INERT)

        self.enterContext(patch.object(win, "_record", recorded))
        self.enterContext(patch.object(win.lts.NativeWorker, "_spawn", substitute))

    def before_dispatch(self, fault, message):
        self.endpoints(fault=fault)
        with self.assertRaisesRegex(ValueError, message):
            ctl.capture(*self.args)
        self.assertEqual(self.sent, ["P", "X"])
        self.assertFalse(self.spawned)
        self.refusal()

    def test_prefix_loss(self):
        self.before_dispatch("loss", "missing, lost or partial prefix")

    def test_clock_coverage(self):
        self.before_dispatch("clock", "missing engine calibration")

    def test_revocation_at_dispatch(self):
        self.before_dispatch("changed grant", "changed approval")

    def test_memory_drop_at_dispatch(self):
        self.before_dispatch("memory", "insufficient admission")

    def test_effective_mode_changed_at_dispatch(self):
        self.before_dispatch("mode", "adapter or timebase changed")

    def test_actual_inert_observer_refused_before_checkpoint(self):
        self.endpoints(fault="substituted observer")
        image = Path(self.proposal["control"]["wddm"]["observer"])
        inert = image.with_name("inert.exe")
        self.assertEqual(plans.digest(inert), self.receipt["inert_sha256"])
        base = self.original / "hags-on/attempt"
        accepted = plans.read_pin(base / "accepted.json", self.receipt["readback"]["arms"]["hags-on"]["sha256"])
        events = (base / "events.bin").read_bytes()
        self.assertEqual(sha256(events), accepted["events"])
        children = []

        def substitute(command, **opts):
            self.assertEqual(Path(command[0]), image)
            self.assertNotEqual(command[1], fixture.NONCE)
            (self.output / "events.bin").write_bytes(events)
            p = subprocess.Popen([str(inert), fixture.NONCE], cwd=self.output,
                                 creationflags=subprocess.CREATE_NO_WINDOW, **opts)
            self.times[p.pid] = wall(102)
            children.append(p)
            return p

        with patch.object(win.sensor, "subprocess", NS(Popen=substitute, PIPE=subprocess.PIPE)), \
                patch.object(win.sensor, "process_times", return_value=self.times), \
                patch.object(win.lts.NativeWorker, "_spawn", side_effect=AssertionError("unexpected worker")):
            with self.assertRaisesRegex(ValueError, "wrong live process identity"):
                ctl.capture(*self.args)
        proc, = children
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdin.closed and proc.stderr.closed and proc._handle.closed)
        failure = self.refusal()
        self.assertNotIn("checkpoint.json", failure["files"])
        self.assertNotIn("armed.json", failure["files"])
        print("Rejected real inert observer", proc.pid, "exit", proc.returncode, "closed", proc._handle.closed)

    def test_admits_then_rejects_actual_substituted_worker_and_releases(self):
        self.endpoints()
        with self.assertRaisesRegex(ValueError, "wrong native executable"):
            ctl.capture(*self.args)
        self.assertEqual(self.sent, ["P", "X"])
        worker, = self.spawned
        self.assertEqual(worker.events, ["claimed", "stdin_closed", "pipes_eof", "drained", "released"])
        self.assertIsNone(worker.job)
        self.assertEqual(worker.members[0]["executable_path"].lower(), sys.executable.lower())
        self.assertTrue(worker.cleanup["pipes_closed"] and worker.cleanup["process_handle_closed"])
        self.assertEqual(worker.cleanup["active_after_wait"], [])
        self.assertEqual(worker.cleanup["exit_code"], 0)
        self.assertFalse(worker.cleanup["forced"])
        self.assertLessEqual(worker.cleanup["release_ms"], 15000)
        evidence = self.refusal()
        self.assertIn("checkpoint.json", evidence["files"])
        self.assertNotIn("armed.json", evidence["files"])
        self.assertNotIn("measured.json", evidence["files"])
        print("Admitted to identity gate only", wire(dict(member=worker.members[0],
              cleanup=worker.cleanup, observer_simulated=True, timing_valid=False)).decode().strip())

    def test_pinned_exchange_real_framing_and_normal_flush(self):
        """Run the frozen exchange using in-memory pipes and fictional GPU ticks."""
        f = fixture.Fixture(self, "hags-on")
        inp = f.data["isolation.json"][0]
        plan = deepcopy(self.arms["hags-on"]["control"])
        plan["wddm"]["luid"] = 123
        isolate = win._exchange(plan)
        sent = BytesIO()
        proc = NS(pid=71, stdout=None, stdin=sent)
        fake_limit = NS(PeakJobMemoryUsed=1 << 30)
        member, = f.data["job.json"][0]["members"]
        worker = NS(process=proc, api=None, members=[member], deadline=time.monotonic()+5,
                    job=None, runner=NS(query_job_limits=lambda *a: fake_limit), _close=lambda: b"")
        marks = []
        rec = NS(directory=self.root, query=NS(luid=123, physical=0), binding="c"*64,
                 count=0, hz=w.TICKS, nonce=fixture.NONCE, prime=lambda n: None,
                 mark=lambda name, **kwargs: marks.append(name))
        armed = deepcopy(f.data["armed.json"][0])
        armed[5] = plan["gpu"][4:].replace("-", "")
        book = NS(meta=inp["windows"]["meta"], open=lambda *a: None,
                  get=lambda i, deadline: inp["windows"]["rows"][i], close=lambda: None)
        responders = [wire(armed), *map(wire, inp["gates"][:3]),
                      wire(inp["gates"][3]) + wire(f.data["measured.json"][0])]

        def burst():
            sent.write(b"U")
            return inp["burst"]

        fake = dict(Calibration=lambda *a: NS(close=lambda: None, handle=NS(value=1)),
                    calibration=lambda *a: burst, Bookends=lambda *a: book,
                    process_times=lambda: {os.getpid(): wall(0)})
        with patch.dict(isolate.__globals__, fake), patch.object(win, "read_pipe", side_effect=responders), \
                patch.object(win.psutil, "Process", return_value=NS(memory_maps=lambda: [NS(path=plan["cupti"])])):
            win._transfer(worker, rec, plan, "a"*64, {}, isolate)
        self.assertEqual(sent.getvalue(), b"GCUQRE")
        self.assertEqual(marks, ["copy_start", "copy_stop"])
        actual = plans.json_value((self.root / "isolation.json").read_bytes())
        self.assertEqual(actual, dict(inp, identity=[rec.binding, *inp["identity"][1:]]))
        self.assertEqual(actual["gates"][-1][-3:], [12, 0, 0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--pair-sha256", required=True)
    cli.add_argument("--supervisor-receipt", type=Path, required=True)
    cli.add_argument("--supervisor-sha256", required=True)
    args, remaining = cli.parse_known_args()
    FROZEN = args.frozen.resolve(strict=True), args.pair_sha256
    PRIOR = args.supervisor_receipt.resolve(strict=True), args.supervisor_sha256
    unittest.main(argv=[sys.argv[0], *remaining])
