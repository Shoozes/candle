"""Windows-only supervisor integration. Requires explicit --frozen and --pair-sha256."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import hags_supervisor as host
import test_dma_observer as native
import test_hags_compare as fixture
from hags_plan import ARMS, check, digest, read_pin, wire
from single_worker import Busy
from test_paired_copy import wall


FROZEN = KEEP = None


def frames(f, mode):
    """Feed only synthetic EVENT_RECORDs to the common observer object."""
    def batch(rows):
        return struct.pack("<I", len(rows)) + b"".join(rows)

    trace = f.data["dxg.jsonl"][1:-1]
    early = list(map(native.primary, trace[:16]))
    if f.on:
        queue = native.packets(26, 26)
        log = next(i for i, row in enumerate(trace) if row[0] == 432)
        late = [*map(native.primary, trace[16:24]), queue[0], *map(native.primary, trace[24:26]),
                queue[-1], *map(native.primary, trace[26:log]), native.scheduling(trace[log+1:])]
    else:
        pos = next(i for i, row in enumerate(trace) if row[0] == 175)
        late = [*map(native.primary, trace[16:pos]), *native.packets(), *map(native.primary, trace[pos+2:])]
    return struct.pack("<Q", wall(0)) + mode.encode() + b"\n" + batch(early) + batch(late)


class Attempt:
    def __init__(self, test, arm="hags-on", *, echo="normal", observer="ok", keep=None):
        f = test.fixtures[arm]
        self.events = frames(f, observer)
        self.data = deepcopy({k: v for k, v in f.data.items() if k not in host.plans.PROTOCOL["checkpoint"]})
        self.release = f.lifecycle["release"]
        if keep and KEEP:
            self.root = KEEP / keep
            self.root.mkdir()
        else:
            tmp = TemporaryDirectory()
            test.addCleanup(tmp.cleanup)
            self.root = Path(tmp.name).resolve()
        self.output = self.root / "attempt"
        self.arm, self.echo = arm, echo
        profile = test.arms[arm]
        self.session = dict(deepcopy(fixture.session(profile)), nonce=uuid4().hex, luid=301 if f.on else 502)
        expiry = time.monotonic_ns() + 30 * host.SECOND
        prerequisite = None
        if not f.on:
            prerequisite = dict(simulated=True, controls_complete=True, released=True,
                                on_plan=host.sha256(wire(test.arms["hags-on"])), execution_witness=False,
                                restart_verified=True)
        self.permit = dict(kind="inert-only-v1", pair=FROZEN[1], arm=arm, proposal=host.sha256(wire(profile)),
                           owner=os.getpid(), output=str(self.output), observer=host.INERT, echo=echo,
                           precondition=prerequisite, supervisor=digest(host.__file__),
                           issued_ns=expiry-30*host.SECOND, expires_ns=expiry, session=deepcopy(self.session))
        self.sample = lambda: dict(session=deepcopy(self.session), observed_ns=time.monotonic_ns())
        self.bind()

    def bind(self):
        self.pin = fixture.put(self.root / "permit.json", self.permit)
        self.controller = host.Supervisor(*FROZEN, self.arm, self.root, self.pin, echo=self.echo)

    def run(self, **kwargs):
        return self.controller.run(self.sample, self.events, self.data, self.release, **kwargs)


class Lifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FROZEN is None:
            raise unittest.SkipTest("requires explicit frozen Windows pair")
        cls.arms = check(*FROZEN)
        index = read_pin(FROZEN[0] / "pair.json", FROZEN[1])
        path, pin = index["receipt"]
        cls.plan_hashes = index["plans"]
        cls.hardware_target = read_pin(Path(path), pin)["native"]["hardware_fixture"]["canonical_target_sha256"]
        context = unittest.TestCase()
        cls.addClassCleanup(context.doCleanups)
        cls.fixtures = {arm: fixture.Fixture(context, arm) for arm in ARMS}

    def tearDown(self):
        self.assertEqual({arm: host.sha256(wire(plan)) for arm, plan in self.arms.items()}, self.plan_hashes)

    def refused(self, a, dispatched):
        self.assertFalse((a.output / "accepted.json").exists())
        failure = json.loads((a.output / "refused.json").read_bytes())
        state = failure["state"]
        observer, worker = state["observer"], state["worker"]
        self.assertFalse(state["timing_valid"])
        self.assertTrue(observer["handle_closed"] and observer["pipes_closed"])
        self.assertEqual(observer["remaining"], [])
        self.assertFalse(observer["forced"])
        self.assertEqual("dispatch_ns" in worker, dispatched)
        if dispatched:
            release = worker["cleanup"]
            self.assertTrue(release["pipes_closed"] and release["process_handle_closed"])
            self.assertFalse(release["forced"])
            self.assertEqual(release["active_after_wait"], [])
            self.assertLessEqual(release["release_ms"], 15000)
        self.assertEqual(worker["phases"][-1], "released")
        for name, pin in failure["files"].items():
            self.assertEqual(digest(a.output / "evidence" / name), pin)
        print("Refused", wire(dict(reason=failure["reason"], dispatched=dispatched,
              worker=worker.get("member"), observer=observer["member"], files=len(failure["files"]),
              cleanup=True, digest=digest(a.output / "refused.json"))).decode().strip())
        return failure

    def test_both_arms_and_independent_replay(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                a = Attempt(self, arm, keep=arm)
                pin = a.run()
                state = read_pin(a.output / "accepted.json", pin)
                result = host.readback(*FROZEN, a.root, pin)
                self.assertFalse(result["timing_valid"])
                self.assertTrue(result["control_only"])
                if arm == "hags-on":
                    self.assertEqual(host.sha256(wire(result).rstrip()), self.hardware_target)
                else:
                    self.assertFalse(result["independent_gpu_timing"])
                    self.assertEqual(result["packet"]["dma_id"], 98)
                self.assertEqual(result["packet"]["sequence"], 50)
                self.assertEqual(result["pid"], 71)
                self.assertEqual(result["node"], 4)
                self.assertGreater(result["delta_100ns"], 0)
                self.assertFalse((a.output / "refused.json").exists())
                print("Accepted", wire(dict(arm=arm, receipt=pin, packet=result["packet"],
                      report=host.sha256(wire(result).rstrip()), timing_valid=result["timing_valid"])).decode().strip())
                # Explicitly refuse changed or incomplete process/clock evidence.
                for keys, bad in ((("worker", "member", "created_at_utc"), "reused"),
                                  (("observer", "member", "pid"), 99),
                                  (("worker", "request"), "a"*64),
                                  (("worker", "cleanup", "active_after_wait"), [71]),
                                  (("worker", "cleanup", "release_ms"), 15001),
                                  (("worker", "cleanup", "forced"), True),
                                  (("worker", "cancelled"), True),
                                  (("observer", "remaining"), [57]),
                                  (("admission_ns",), []),
                                  (("checkpoint_ns",), state["worker"]["dispatch_ns"]),
                                  (("released_ns",), state["worker"]["close_ns"] + 15000000001),
                                  (("timing_valid",), True)):
                    bad_state = deepcopy(state)
                    row = bad_state
                    for k in keys[:-1]:
                        row = row[k]
                    row[keys[-1]] = bad
                    with self.subTest(field=keys), self.assertRaises(ValueError):
                        a.controller._verify(bad_state)
                with self.assertRaisesRegex(ValueError, "changed accepted.json"):
                    a.controller.verify("0"*64)
                slow = deepcopy(state)
                for record, fields in ((slow["worker"], ("reply_ns", "close_ns", "exit_ns")),
                                       (slow["observer"], ("stop_ns", "released_ns")), (slow, ("released_ns",))):
                    for field in fields:
                        record[field] += 45 * host.SECOND
                with self.assertRaisesRegex(ValueError, "late supervisor"):
                    a.controller._verify(slow)
                self.assertEqual(digest(a.output / "accepted.json"), pin)

    def test_bad_preconditions_never_claim_an_attempt(self):
        a = Attempt(self, "hags-off")
        raw = deepcopy(a.permit)
        for key, bad in (("kind", "live"), ("arm", "hags-on"), ("pair", "1"*64),
                         ("proposal", host.sha256(wire(self.arms["hags-on"]))),
                         ("observer", "2"*64), ("output", str(a.root)),
                         ("expires_ns", raw["issued_ns"]), ("precondition", None),
                         ("precondition", dict(raw["precondition"], execution_witness=True)),
                         ("precondition", dict(raw["precondition"], controls_complete=False)),
                         ("precondition", dict(raw["precondition"], released=False)),
                         ("precondition", dict(raw["precondition"], restart_verified=False))):
            a.permit = dict(raw, **{key: bad})
            a.bind()
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.run()
            self.assertFalse(a.output.exists())
        a.permit = raw
        a.bind()
        a.session["capabilities"]["hardware_scheduling_enabled"] = True
        with self.assertRaisesRegex(ValueError, "wrong session"):
            a.run()
        a.session = deepcopy(raw["session"])
        a.sample = lambda: dict(session=a.session, observed_ns=raw["issued_ns"])
        with self.assertRaisesRegex(ValueError, "stale adapter"):
            a.run()
        self.assertFalse(a.output.exists())
        with self.assertRaisesRegex(ValueError, "pair.json"):
            host.Supervisor(FROZEN[0], "0"*64, a.arm, a.root, a.pin)

    def test_occupied_and_spent(self):
        a = Attempt(self)
        a.output.mkdir()
        marker = a.output / "other"
        marker.write_bytes(b"held")
        with self.assertRaisesRegex(ValueError, "occupied"):
            a.run()
        self.assertEqual(list(a.output.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"held")
        b = Attempt(self)
        (b.root / ("used-"+b.session["nonce"])).write_bytes(b"aborted")
        with self.assertRaises(FileExistsError):
            b.run()
        self.assertFalse(b.output.exists())

    def test_cross_arm_overlap_and_replay_refused(self):
        first = Attempt(self)
        other = Attempt(self, "hags-off")
        checked = []

        def contend():
            if first.controller.state["worker"].get("ack_ns") and not checked:
                with self.assertRaises(Busy):
                    other.run()
                self.assertFalse(other.output.exists())
                checked.append(True)
            return False

        pin = first.run(cancelled=contend)
        self.assertEqual(checked, [True])
        with self.assertRaisesRegex(ValueError, "occupied"):
            first.run()
        self.assertEqual(digest(first.output / "accepted.json"), pin)

    def test_no_dispatch_on_loss_or_changed_session(self):
        a = Attempt(self, observer="prefix_loss", keep="prefix-loss")
        with self.assertRaisesRegex(ValueError, "bad checkpoint reply"):
            a.run()
        failure = self.refused(a, False)
        self.assertTrue(set(host.plans.PROTOCOL["checkpoint"]) <= failure["files"].keys())
        self.assertNotIn("measured.json", failure["files"])
        self.assertNotIn("sent", failure["state"]["worker"]["phases"])
        b = Attempt(self)
        sample = b.sample

        def change():
            if b.output.exists():
                b.session["luid"] += 1
            return sample()

        b.sample = change
        with self.assertRaisesRegex(ValueError, "wrong inert permit"):
            b.run()
        self.refused(b, False)

    def test_stop_loss_refuses_good_response(self):
        a = Attempt(self, observer="flush_loss")
        with self.assertRaisesRegex(ValueError, "observer exit"):
            a.run()
        bad = self.refused(a, True)
        self.assertIn("response", bad["state"]["worker"])
        self.assertNotEqual(bad["state"]["observer"]["exit"], 0)
        self.assertTrue(set(host.plans.PROTOCOL["evidence"]) <= bad["files"].keys())
        with self.assertRaisesRegex(ValueError, "failed attempt"):
            a.controller._verify(bad["state"])

    def test_changed_checkpoint_prevents_dispatch(self):
        a = Attempt(self)

        def change():
            path = a.output / "checkpoint.json"
            if path.exists():
                path.write_bytes(b"{}")
            return False

        with self.assertRaisesRegex(ValueError, "changed pre-dispatch checkpoint"):
            a.run(cancelled=change)
        failure = self.refused(a, False)
        self.assertNotIn("sent", failure["state"]["worker"]["phases"])
        self.assertNotIn("measured.json", failure["files"])

    def test_timeout_cancel_and_late_output(self):
        for reason in ("cancel", "timeout"):
            a = Attempt(self, echo="delay")

            def cancel():
                return reason == "cancel" and "ack_ns" in a.controller.state["worker"]

            error = InterruptedError if reason == "cancel" else TimeoutError
            with self.subTest(reason=reason), patch.object(host, "REPLY_LIMIT", 0.08):
                with self.assertRaises(error):
                    a.run(cancelled=cancel)
            bad = self.refused(a, True)
            worker = bad["state"]["worker"]
            self.assertTrue(worker["cancelled"])
            # A fully valid response was drained after the deadline or cancellation.
            late = json.dumps(host._answer(worker)).encode()
            self.assertIn(worker["cleanup"]["output_sha256"],
                          [host.sha256(late + newline) for newline in (b"\n", b"\r\n")])
            self.assertNotIn("response", worker)
            self.assertNotIn("seal", bad["state"])

    def test_corrupt_echo_and_late_input_change(self):
        a = Attempt(self, echo="corrupt")
        with self.assertRaisesRegex(ValueError, "unbound response"):
            a.run()
        self.refused(a, True)
        b = Attempt(self)

        def change():
            if "reply_ns" in b.controller.state["worker"]:
                (b.output / "checkpoint.json").write_bytes(b"changed")
            return False

        with self.assertRaisesRegex(ValueError, "changed checkpoint.json"):
            b.run(cancelled=change)
        failure = self.refused(b, True)
        self.assertEqual(len(failure["files"]), 13)
        self.assertFalse((b.output / "accepted.json").exists())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--frozen", type=Path, required=True)
    cli.add_argument("--pair-sha256", required=True)
    cli.add_argument("--keep", type=Path)
    args, rest = cli.parse_known_args()
    FROZEN = args.frozen.resolve(), args.pair_sha256
    if args.keep:
        KEEP = args.keep.resolve()
        KEEP.mkdir()
    unittest.main(argv=[sys.argv[0], *rest])
