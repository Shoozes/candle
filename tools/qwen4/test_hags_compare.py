"""Synthetic HAGS comparisons. Optional exact-build mode runs only inert.exe."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import hags_compare as compare
import hags_plan as plans
import test_dma_copy as software
import test_dma_observer as native
import test_paired_copy as hardware
from hags_plan import wire
from paired_copy import w
from test_paired_copy import NONCE, tick, wall


FROZEN = None
FILES = plans.dma.FILES


def blob(rows):
    return b"".join(wire(row) for row in rows)


def put(path, value):
    path.write_bytes(wire(value))
    return w.digest(path)


def session(arm):
    base = arm["control"]
    return dict(nonce=NONCE, os=arm["os"], gpu=base["gpu"], driver=base["driver"], luid=123,
                physical=0, engines=base["wddm"]["engines"], capabilities=base["capabilities"])


class Fixture:
    """Exercise the actual checkpoint and sealed readers in a disposable root."""

    def __init__(self, test, name, *, frozen=None, link=None):
        self.on = name == "hags-on"
        case = hardware.PairedCapture() if self.on else software.DmaCapture()
        test.addCleanup(case.doCleanups)
        case.setUp()
        self.old = case.replay()
        self.root = case.path
        self.image = self.root / "fixture-observer"
        self.image.write_bytes(b"not executable")
        self.ack = [tick(600), 16, 16, 0, 0, 0, 0]
        if self.on:
            start, submit, retire, end = w._records(self.root / "supplement.jsonl")
            stream = [[*start, plans.dma.FORMAT, list(plans.dma._LAYOUT)], submit, [*retire, 0], end]
            (self.root / "dma.jsonl").write_bytes(blob(stream))
            case.plan["capabilities"].update(capabilities=11, hardware_scheduling_supported=True)

        streams = {n: (self.root / n).read_bytes() for n in plans.PROTOCOL["checkpoint"]}
        if link:
            self.image = link.fixture
            primary = list(map(native.primary, case.events[:16]))
            if self.on:
                queue = native.packets(26, 26)
                late = [*map(native.primary, case.events[16:24]), queue[0],
                        *map(native.primary, case.events[24:26]), queue[-1],
                        *map(native.primary, case.events[26:]), native.scheduling(case.states)]
            else:
                late = [*map(native.primary, case.events[16:case.pos]), *native.packets(),
                        *map(native.primary, case.events[case.pos+2:])]
            streams = link.capture(primary, late, inspect_prefix=True)
            test.assertEqual(link.reply[1].split()[0], b"prefix")
            test.assertEqual([int(x) for x in link.reply[1].split()[1:]], self.ack)
        else:
            # Keep prefix bytes identical when mutating a synthetic footer.
            streams = {n: blob(native.records(raw)) for n, raw in streams.items()}
        self.observer = w.digest(self.image)
        base = deepcopy(case.plan)
        del base["pins"]["observer"]
        base["pins"][str(self.image)] = self.observer
        base["wddm"].update(observer=str(self.image), luid=None)
        if frozen:
            # Exercise the frozen protocol with the test link and fictional
            # worker, device and memory sampler. Never label them live data.
            self.arm = deepcopy(frozen[name])
            self.arm["fixture"] = True
            for key in ("mode", "paired", "driver", "capabilities", "inference", "formal_authorized", "retries"):
                test.assertEqual(wire(self.arm["control"][key]), wire(base[key]))
            test.assertEqual(self.arm["control"]["wddm"]["engines"], base["wddm"]["engines"])
            test.assertEqual(self.arm["protocol"]["evidence"], list(FILES))
            self.arm["control"].update(base)
        else:
            self.arm = dict(control=base, arm=name, os="fixture", protocol=plans.PROTOCOL)
        self.arm["future_output"] = str(self.root)
        self.pair = sha256(wire(self.arm)).hexdigest()
        self.plan = compare.control(self.arm, self.pair, session(self.arm))
        pin = put(self.root / "control.json", self.plan)
        self.data = {n: list(w._records(self.root / n)) for n in FILES if n not in streams}
        for n in ("owner.json", "job.json"):
            self.data[n][0].update(plan=pin, capabilities=self.plan["capabilities"])
        self.data["job.json"][0]["events"] = ["claimed", "stdin_closed", "pipes_eof", "drained", "released"]
        binding = put(self.root / "owner.json", self.data["owner.json"][0])
        self.data["isolation.json"][0]["identity"][0] = binding
        self.marks = {p["event"]: p for p in self.data["counters.jsonl"]}
        self.marks["start"].update(binding=binding, observer=self.observer)
        self.marks["ready"].update(born=wall(102))
        self.marks["launch"]["plan"] = pin
        prefix = [r for r in self.data["counters.jsonl"] if r.get("qpc", r.get("q1")) < self.ack[0]]
        (self.root / "counters.jsonl").write_bytes(blob(prefix))
        for n, raw in streams.items():
            cut = 17 if n == "dxg.jsonl" else 1
            initial = b"".join(raw.splitlines(keepends=True)[:cut])
            if link:
                test.assertEqual(native.records(initial), link.prefix[n])
            (self.root / n).write_bytes(initial)
        checkpoint = compare.checkpoint(self.root, self.plan, self.ack)
        for n, raw in streams.items():
            (self.root / n).write_bytes(raw)
        self.data.update({n: native.records(raw) for n, raw in streams.items()})
        release = dict(observer=[57, wall(102), str(self.image), self.observer],
                       worker=[71, hardware.BIRTH], nonce=NONCE, exit=0, forced=False,
                       pipes_closed=True, observer_absent=True, worker_absent=True)
        self.lifecycle = dict(checkpoint=checkpoint, release=release)
        self.seal(["isolation.json"])

    def seal(self, changed=()):
        for n in changed:
            (self.root / n).write_bytes(blob(self.data[n]))
        self.marks["end"]["trace"] = w.digest(self.root / "dxg.jsonl")
        self.marks["cleanup"]["job"] = put(self.root / "job.json", self.data["job.json"][0])
        self.marks["cleanup"]["smi"] = put(self.root / "smi.json", self.data["smi.json"][0])
        (self.root / "counters.jsonl").write_bytes(blob(self.data["counters.jsonl"]))
        plan = json.loads((self.root / "control.json").read_bytes())
        inner, outer = compare.seals(self.root, plan, **self.lifecycle)
        (self.root / "seal.json").write_bytes(inner)
        (self.root / "comparison-seal.json").write_bytes(outer)
        self.outer = json.loads(outer)
        self.pin = sha256(outer).hexdigest()

    def replay(self):
        return compare.replay(self.root, self.arm, self.pair, self.pin)


class Comparison(unittest.TestCase):
    def test_forward_to_original_readers(self):
        for name in plans.ARMS:
            f = Fixture(self, name)
            actual = f.replay()
            if f.on:
                self.assertEqual(actual, f.old)
            else:
                self.assertEqual(actual["packet"], f.old["packet"])
                self.assertFalse(actual["independent_gpu_timing"])
            self.assertFalse(actual["timing_valid"])
            self.assertEqual(len(f.outer["files"]), 10)
            self.assertEqual(len(json.loads((f.root / "seal.json").read_bytes())["files"]), 9 if f.on else 10)

    def test_each_arm_refuses_each_missing_or_modified_file(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            for name in FILES:
                with self.subTest(arm=arm, name=name):
                    path = f.root / name
                    raw = path.read_bytes()
                    path.unlink()
                    with self.assertRaisesRegex(ValueError, "missing or redirected"):
                        f.replay()
                    path.write_bytes(raw + b" ")
                    with self.assertRaisesRegex(ValueError, "changed comparison"):
                        f.replay()
                    path.write_bytes(raw)
            f.replay()

    def test_stale_pair_plan_seal_or_observer(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            with self.assertRaisesRegex(ValueError, "changed profile"):
                compare.replay(f.root, f.arm, "2"*64, f.pin)
            with self.assertRaisesRegex(ValueError, "changed comparison-seal"):
                compare.replay(f.root, f.arm, f.pair, "3"*64)
            for name in ("control.json", "seal.json"):
                path = f.root / name
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, "changed " + name):
                    f.replay()
                path.write_bytes(raw)
            f.image.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "changed diagnostic observer"):
                f.replay()

    def test_stale_session_or_missing_acknowledgement(self):
        for name in plans.ARMS:
            f = Fixture(self, name)
            with self.assertRaisesRegex(ValueError, "outside admission"):
                compare.checkpoint(f.root, f.plan, f.ack)
            for field, changed in (("nonce", "d"*32), ("observer", "a"*64)):
                old, f.marks["start"][field] = f.marks["start"][field], changed
                f.seal()
                with self.assertRaisesRegex(ValueError, "stale WDDM|wrong WDDM|stale observer"):
                    f.replay()
                f.marks["start"][field] = old
            f.lifecycle["checkpoint"]["reply"] = []
            f.seal()
            with self.assertRaisesRegex(ValueError, "partial prefix"):
                f.replay()

    def test_mode_identity_and_fresh_luid(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            expected = session(f.arm)
            self.assertEqual(compare.control(f.arm, f.pair, dict(expected, luid=124))["wddm"]["luid"], 124)
            for name, bad in (("luid", True), ("nonce", "0"*32), ("gpu", "other"), ("physical", 1),
                              ("engines", expected["engines"][:-1]), ("driver", "different"),
                              ("capabilities", dict(expected["capabilities"], hardware_scheduling_enabled=not f.on))):
                with self.subTest(arm=arm, key=name), self.assertRaises(ValueError):
                    compare.control(f.arm, f.pair, dict(expected, **{name: bad}))
            for name, bad in (("retries", 1), ("formal_authorized", True), ("inference", True),
                              ("paired", dict(f.plan["paired"], version=2 if f.on else 1))):
                put(f.root / "control.json", dict(f.plan, **{name: bad}))
                f.seal()
                with self.assertRaisesRegex(ValueError, "changed profile"):
                    f.replay()

    def test_memory_is_rechecked_before_dispatch_and_during_replay(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            samples = [r for r in f.data["counters.jsonl"] if r["event"] == "sample"]
            before = samples[1]
            for key, value in (("available", (22 << 30) - 1),
                               ("vram", [24000 << 20, 21503 << 20, 2497 << 20])):
                with self.subTest(arm=arm, key=key):
                    old, before[key] = before[key], value
                    with self.assertRaisesRegex(ValueError, "low memory at checkpoint"):
                        compare._prelaunch(samples, f.plan, f.ack)
                    f.seal()
                    with self.assertRaisesRegex(ValueError, "low memory at checkpoint"):
                        f.replay()
                    before[key] = old
            before.update(available=22 << 30, vram=[24000 << 20, 21504 << 20, 2496 << 20])
            f.seal()
            with self.assertRaisesRegex(ValueError, "changed checkpoint sample"):
                f.replay()
            f.lifecycle["checkpoint"]["admission"] = compare._prelaunch(samples, f.plan, f.ack)
            f.seal()
            f.replay()

    def test_resealed_swap_or_unbound_alias(self):
        a, b = (Fixture(self, arm) for arm in plans.ARMS)
        for f, other in ((a, b), (b, a)):
            for name in ("dma.jsonl", "supplement.jsonl"):
                original = f.data[name]
                f.data[name] = other.data[name]
                f.seal([name])
                with self.assertRaisesRegex(ValueError, "drain|lost queue"):
                    f.replay()
                f.data[name] = original
                f.seal([name])
            f.data["dma.jsonl"][1][3] += 1
            f.seal(["dma.jsonl"])
            with self.assertRaisesRegex(ValueError, "unbound queue"):
                f.replay()

    def test_checkpoint_and_drain_failures_after_resealing(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            ack = f.lifecycle["checkpoint"]
            for row, key, value, reason in (
                    (ack["reply"], 0, tick(660), "late prefix"),
                    (ack["reply"], 2, 17, "partial prefix"),
                    (ack["reply"], 5, 1, "lost or partial"),
                    (ack["files"]["dma.jsonl"], "sha256", "1"*64, "prefix changed"),
                    (f.marks["ready"], "born", wall(50), "stale observer"),
                    (f.marks["end"], "exit", 6, "partial shutdown"),
                    (f.marks["end"], "errors", ["lost"], "partial shutdown"),
                    (f.marks["end"], "qpc", tick(18851), "late observer drain"),
                    (f.lifecycle["release"], "observer_absent", False, "partial shutdown"),
                    (f.lifecycle["release"], "worker_absent", False, "partial shutdown"),
                    (f.lifecycle["release"], "forced", True, "partial shutdown"),
                    (f.data["job.json"][0], "events", ["released"], "partial shutdown"),
                    (f.data["job.json"][0]["cleanup"], "active_after_wait", [71], "release"),
                    (f.data["smi.json"][0], "release_ms", 15001, "release")):
                with self.subTest(arm=arm, key=key):
                    old, row[key] = row[key], value
                    f.seal()
                    with self.assertRaisesRegex(ValueError, reason):
                        f.replay()
                    row[key] = old
            for name, field in (("dxg.jsonl", 11), ("dxg.jsonl", 18),
                                ("supplement.jsonl", -1), ("dma.jsonl", -1)):
                footer = f.data[name][-1]
                footer[field] ^= 1
                f.seal([name])
                with self.assertRaisesRegex(ValueError, "undrained|lost queue|drain"):
                    f.replay()
                footer[field] ^= 1
                f.seal([name])
            f.replay()

    def test_windows_controls_and_old_hardware_seal_are_insufficient(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            f.outer["files"].pop("dma.jsonl")
            f.pin = put(f.root / "comparison-seal.json", f.outer)
            with self.assertRaisesRegex(ValueError, "changed comparison"):
                f.replay()
            win = f.data["isolation.json"][0]["windows"]["rows"][1]
            win[20] -= 1
            f.seal(["isolation.json"])
            with self.assertRaisesRegex(ValueError, "Windows round trip"):
                f.replay()
            win[20] += 1
            for i in (2, 5, 6, 7, 8, 11, 12, 13, 16, 19, 21):
                win[i] = win[1]
            f.seal(["isolation.json"])
            with self.assertRaisesRegex(ValueError, "Windows round trip"):
                f.replay()

    def test_late_change_after_the_inner_reader_cannot_pass(self):
        for arm in plans.ARMS:
            f = Fixture(self, arm)
            reader = plans.dma.pair if f.on else plans.dma
            original = reader.verify

            def changed_after_read(*args):
                result = original(*args)
                with (f.root / "dma.jsonl").open("ab") as stream:
                    stream.write(b"[]\n")
                return result

            with patch.object(reader, "verify", changed_after_read):
                with self.assertRaisesRegex(ValueError, "changed comparison evidence"):
                    f.replay()


class RetainedBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FROZEN is None:
            raise unittest.SkipTest("requires explicit frozen pair")

    def test_changed_mode_plan_and_rehashed_lower_floor_refused(self):
        folder, pin = FROZEN
        index = plans.read_pin(folder / "pair.json", pin)
        template, receipt = [(Path(index[k][0]), index[k][1]) for k in ("template", "receipt")]
        with TemporaryDirectory() as tmp:
            other = Path(tmp).resolve() / "test-pair"
            old = plans.freeze(other, template, receipt)
            pristine = plans.check(other, old)
            altered = deepcopy(pristine)
            altered["hags-off"]["limits"]["before_free_mib"] = 20480
            target = other / "hags-off.pending.json"
            put(target, altered["hags-off"])
            with self.assertRaisesRegex(ValueError, "changed hags-off"):
                plans.check(other, old)
            revised = put(other / "pair.json", plans._index(template, receipt, altered))
            with self.assertRaisesRegex(ValueError, "changed comparison index"):
                plans.check(other, revised)

    def test_inert_sibling_on_both_profiles(self):
        folder, pin = FROZEN
        arms = plans.check(folder, pin)
        index = plans.read_pin(folder / "pair.json", pin)
        receipt = plans.read_pin(Path(index["receipt"][0]), index["receipt"][1])
        binary = receipt["binaries"]["inert.exe"]
        link = native.NativeObserver()
        link.fixture = Path(index["receipt"][0]).parent / "native" / "inert.exe"
        link.identity = binary["sha256"]
        self.assertEqual(binary["trace_imports"], [])
        self.assertNotEqual(link.identity, receipt["binaries"]["dma_observer.exe"]["sha256"])
        print("Retained object", receipt["object_sha256"], "inert link", link.identity)
        for name, pending in arms.items():
            self.assertFalse(Path(pending["future_output"]).exists())
            real = compare.control(pending, pin, session(pending))
            self.assertEqual(compare._observer(real), receipt["binaries"]["dma_observer.exe"]["sha256"])
            f = Fixture(self, name, frozen=arms, link=link)
            report = f.replay()
            self.assertFalse(report["timing_valid"])
            self.assertEqual(set(f.outer["files"]), set(FILES))
            self.assertEqual(f.observer, link.identity)
            value = None
            if f.on:
                value = sha256(wire(report).rstrip()).hexdigest()
                self.assertEqual(value, receipt["native"]["hardware_fixture"]["canonical_target_sha256"])
            else:
                self.assertFalse(report["independent_gpu_timing"])
                self.assertEqual(report["packet"], dict(context=3, sequence=50, dma_id=98,
                                                        packet_qpc=[tick(1552), tick(1563)]))
            print("Synthetic", wire(dict(arm=name, pair=pin, inert=link.identity, prefix=f.ack, files=f.outer["files"],
                                         seal=f.pin, packet=report["packet"], timing_valid=report["timing_valid"],
                                         hardware_result_sha256=value)).decode().strip())
        self.assertEqual(plans.check(folder, pin), arms)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--frozen", type=Path)
    cli.add_argument("--pair-sha256")
    args, rest = cli.parse_known_args()
    if bool(args.frozen) != bool(args.pair_sha256):
        cli.error("--frozen and --pair-sha256 must be supplied together")
    if args.frozen:
        FROZEN = args.frozen.resolve(), args.pair_sha256
    unittest.main(argv=[sys.argv[0], *rest])
