"""Exercise the diagnostic controller with synthetic event records only.

In an x64 MSVC shell use --native to build both links. Only the inert link
is run. The Windows ETW observer has no execution path from this test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import build_dma_observer as builder
import dma_copy as dma
import test_dma_copy
import test_paired_copy as paired
from test_paired_copy import tick, wall


NATIVE = __name__ == "__main__" and "--native" in sys.argv
KEEP = None
# All synthetic handles share low 32 bits to expose truncation or split maps.
PRIVATE = 0x7EFFFFFF00000001


def handle(alias):
    return (alias << 32) | 1


def frame(kind, version, when, payload, *, flags=0x40, source=0, opcode=0):
    return struct.pack("<HBB4xQHBB4x", kind, version, flags, when, len(payload), source, opcode) + payload


def primary(row):
    k, q, *v = row
    if k == 110:
        return frame(k, 1, q, struct.pack("<Q20xI16xQ", handle(v[0]), *v[1:]))
    if k == 250:
        return frame(k, 0, q, struct.pack("<QIIxx", handle(v[0]), *v[1:]))
    if k in (27, 28, 29):
        return frame(k, 2, q, struct.pack("<QQ4xQ32x", v[2], handle(v[1]), handle(v[0])))
    if k in (30, 31, 32):
        return frame(k, 0, q, struct.pack("<QI28xQ16x", handle(v[1]), v[2], handle(v[0])))
    if k == 433:
        return frame(k, 1, q, struct.pack("<4Q", *map(handle, v)))
    if k in (422, 423, 424):
        return frame(k, 0, q, struct.pack("<3Q", handle(v[1]), handle(v[0]), handle(v[2])))
    if k in (450, 451):
        return frame(k, 0, q, struct.pack("<QQ16x" if k == 450 else "<QQ", handle(v[0]), v[1]))
    raise ValueError(k)


def scheduling(states):
    body = b"".join(struct.pack("<QQQIxxxx", stamp, 0, handle(ctx), state) for _, stamp, ctx, state in states)
    header = struct.pack("<QII4QI", handle(1), 4, 0, tick(900), paired.gpu(900),
                         tick(2600), paired.gpu(2600), len(body))
    return frame(432, 0, tick(3600), header + body)


def packets(ctx=20, queue=20, fault=0):
    context = handle(ctx)
    return [
        frame(178, 1, tick(1550.5), struct.pack("<QIIQIIIQQQ", context, 0, 50, 32, 0, 0, 0, PRIVATE, PRIVATE, 42)),
        frame(175, 1, tick(1552), struct.pack("<QQIQIQI", context, handle(queue), 0, 98, 50, PRIVATE, 0)),
        frame(177, 1, tick(1560), struct.pack("<QIQIIIQIQ", context, 0, 98, 50, 1, 0, fault, 0, 0)),
        frame(176, 0, tick(1563), struct.pack("<QIQII", context, 0, 98, 50, 0)),
        frame(180, 1, tick(1564), struct.pack("<QIIIIQ", context, 0, 50, 0, 0, PRIVATE)),
    ]


def records(blob):
    return [json.loads(line) for line in blob.splitlines()]


def write(path, rows):
    path.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
    return builder.digest(path)


def replay(directory, output, identity, hardware=False):
    # Rebind the inert controller evidence. Consume the actual three byte
    # streams without rewriting aliases, counts or timestamps in any of them.
    def one(name):
        return json.loads((directory / name).read_bytes())

    for name, data in output.items():
        (directory / name).write_bytes(data)
    plan = one("plan.json")
    plan["pins"]["observer"] = identity
    pin = write(directory / "plan.json", [plan])
    binding = write(directory / "owner.json", [dict(one("owner.json"), plan=pin)])
    job = write(directory / "job.json", [dict(one("job.json"), plan=pin)])
    doc = one("isolation.json")
    doc["identity"][0] = binding
    write(directory / "isolation.json", [doc])
    points = records((directory / "counters.jsonl").read_bytes())
    marks = {p["event"]: p for p in points}
    marks["start"].update(binding=binding, observer=identity)
    marks["launch"]["plan"] = pin
    marks["cleanup"]["job"] = job
    marks["end"]["trace"] = builder.digest(directory / "dxg.jsonl")
    write(directory / "counters.jsonl", points)
    reader = dma.pair if hardware else dma
    hashes = {f: builder.digest(directory / f) for f in reader.FILES}
    seal = write(directory / "seal.json", [dict(plan=pin, files=hashes)])
    return reader.verify(directory, directory / "plan.json", pin, seal)


class BuildContract(unittest.TestCase):
    def test_primary_is_pinned_and_never_edited(self):
        source = (builder.ROOT / "wddm_trace.cpp").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(builder.extended(source), builder.extended(source.replace(b"\n", b"\r\n")))
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            builder.extended(source.replace(b"++events;", b"events += 2;"))

    def test_filter_expands_the_retained_control_only_by_interrupt(self):
        old = {27, 28, 29, 30, 31, 32, 110, 175, 176, 178, 179, 180, 185, 250,
               262, 263, 422, 423, 424, 431, 432, 433, 450, 451, 452}
        self.assertEqual(list(builder.EVENTS), sorted(old | {177}))


@unittest.skipUnless(NATIVE, "explicit x64 MSVC --native proof")
class NativeObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        folder = KEEP or Path(root.name) / "build"
        try:
            proof = builder.build(folder)
        except subprocess.CalledProcessError as exc:
            print((exc.stdout + exc.stderr).decode(errors="replace"))
            raise
        cls.assert_link(proof)
        cls.fixture = folder.resolve() / "inert.exe"
        cls.identity = proof["binaries"]["inert.exe"]["sha256"]
        print("Common observer object", proof["common_object"], "inert", cls.identity)

    @staticmethod
    def assert_link(proof):
        links = proof["binaries"]
        if (links["inert.exe"]["trace_imports"] or
                links["dma_observer.exe"]["trace_imports"] != list(builder.ETW) or
                links["inert.exe"]["sha256"] == links["dma_observer.exe"]["sha256"]):
            raise AssertionError("bad observer linkage")

    def capture(self, early, late=(), *, mode="ok", command=b"PX", expected=0, existing=None,
                filename="dxg.jsonl", inspect_prefix=False):
        def batch(rows):
            return struct.pack("<I", len(rows)) + b"".join(rows)

        self.assertEqual(builder.digest(self.fixture), self.identity)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            evidence.mkdir()
            if existing:
                (evidence / existing).write_bytes(b"held")
            wire = struct.pack("<Q", wall(0)) + mode.encode() + b"\n" + batch(early) + batch(late)
            (root / "events.bin").write_bytes(wire)
            with (evidence / filename).open("xb") as target:
                params = dict(cwd=root, stdout=target, stderr=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW)
                argv = [str(self.fixture), paired.NONCE]
                if inspect_prefix:
                    with ThreadPoolExecutor(max_workers=1) as pool, subprocess.Popen(
                            argv, stdin=subprocess.PIPE, **params) as proc:
                        try:
                            proc.stdin.write(b"P")
                            proc.stdin.flush()
                            stderr = pool.submit(lambda: proc.stderr.readline() + proc.stderr.readline()).result(4)
                            self.assertIn(b"prefix ", stderr)
                            self.prefix = {p.name: records(p.read_bytes()) for p in evidence.iterdir()}
                            for leaf in ("supplement.jsonl", "dma.jsonl"):
                                with self.assertRaises(PermissionError):
                                    (evidence / leaf).open("ab").close()
                            stderr += proc.communicate(b"X", timeout=4)[1]
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                                proc.wait(timeout=3)
                else:
                    proc = subprocess.run(argv, input=command, timeout=6, **params)
                    stderr = proc.stderr
            self.assertEqual(proc.returncode, expected, (mode, stderr))
            self.assertFalse((root / "dma.jsonl").exists())
            output = {f.name: f.read_bytes() for f in evidence.iterdir()}
            if existing:
                self.assertEqual(output[existing], b"held")
            if not expected:
                self.assertEqual(set(output), {"dxg.jsonl", "supplement.jsonl", "dma.jsonl"})
                self.assertEqual(stderr.splitlines()[0], b"ready 1200000")
                self.assertNotIn(str(PRIVATE).encode(), b"".join(output.values()))
            self.reply = stderr.splitlines()
            return output

    def software(self, **changes):
        case = test_dma_copy.DmaCapture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.replay()
        early = list(map(primary, case.events[:case.pos]))
        late = packets(**changes) + list(map(primary, case.events[case.pos + 2:]))
        return case, self.capture(early, late)

    def test_exit_drain_binds_native_software_packet(self):
        case, output = self.software()
        trace, extra, stream = [records(output[name]) for name in ("dxg.jsonl", "supplement.jsonl", "dma.jsonl")]
        self.assertEqual(self.reply[1].split(), f"prefix 6000000 {case.pos} {case.pos} 0 0 0 0".encode().split())
        self.assertEqual(stream[0], [*extra[0], *case.schema])
        self.assertEqual(stream[-1], [*extra[-1][:4], 5, 0, 0])
        self.assertEqual(trace[-1][15:17], [len(case.events)] * 2)
        ctx = next(row[2] for row in trace if row[0] == 30)
        self.assertEqual({row[3] for row in stream[1:-1] + extra[1:-1]}, {ctx})
        self.assertEqual(stream[2][7], ctx)
        self.assertEqual([row[1] for row in stream[1:-1]], [178, 175, 177, 176, 180])
        self.assertEqual([row[0] - case.pos for row in stream[1:-1]], [0, 0, 1, 1, 2])
        result = replay(case.path, output, self.identity)
        self.assertEqual(result["packet"], dict(context=ctx, sequence=50, dma_id=98,
                                               packet_qpc=[tick(1552), tick(1563)]))
        self.assertFalse(result["timing_valid"] or result["independent_gpu_timing"])
        print("Software packet", result["packet"], "control only")

    def test_late_hardware_log_keeps_original_replay(self):
        case = paired.PairedCapture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        old = case.replay()
        queue = packets(26, 26)
        early = list(map(primary, case.events[:24]))
        late = [queue[0], *map(primary, case.events[24:26]), queue[-1],
                *map(primary, case.events[26:]), scheduling(case.states)]
        output = self.capture(early, late)
        trace, extra, rows = [records(output[name]) for name in ("dxg.jsonl", "supplement.jsonl", "dma.jsonl")]
        self.assertEqual(trace[-1][15:17], [33, 39])
        self.assertEqual([r[0] for r in dma._events(rows, trace, extra)], [24, 26])
        current = replay(case.path, output, self.identity, hardware=True)
        # The authored fixture labels use 20/24/26. The actual callback
        # assigns local aliases. Only those labels may differ.
        old["os_context"] = trace[19][-1]
        old["packet"].update(context=trace[18][2], parent=trace[20][-1])
        self.assertEqual(current, old)
        self.assertFalse(current["timing_valid"])
        canonical = json.dumps(current, sort_keys=True, separators=(",", ":")).encode()
        print("Hardware replay SHA-256", sha256(canonical).hexdigest())

    def test_wrong_queue_and_fault_are_never_accepted(self):
        for change in (dict(queue=30), dict(fault=PRIVATE)):
            with self.subTest(change=change):
                case, output = self.software(**change)
                with self.assertRaisesRegex(ValueError, "wrong copy queue|DMA fault"):
                    replay(case.path, output, self.identity)

    def test_every_filter_id_and_nested_event_ordinal(self):
        # A 432 callback emits extra primary rows. They must never shift
        # submission ordinals. Feed two handles with equal low bits.
        h = handle(30)
        t = tick(3650)
        ctx = [primary([k, tick(900), 30, 31, 4]) for k in (30, 31, 32)]
        extras = [
            frame(179, 0, t, struct.pack("<QII", h, 3, 61)),
            frame(185, 0, t, struct.pack("<QQIIQQ", h, 41, 99, 2, 45, 50)),
            frame(262, 0, t, struct.pack("<QII3Q", h, 4, 2, 41, 42, 43)),
            frame(263, 0, t, struct.pack("<QIIIIII", h, 4, 2, 32, 8, 52, 53)),
            frame(431, 0, t, struct.pack("<QII3QI", h, 4, 2, 54, 55, 56, 57)),
            frame(452, 0, t, struct.pack("<QI", h, 4)),
        ]
        case = paired.PairedCapture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        early = [*map(primary, case.events), *ctx, primary([29, tick(890), 31, 1, 90]),
                 primary([424, tick(910), 35, 30, 36]), scheduling(case.states)]
        late = [*packets(), *extras]
        self.assertEqual(sorted({int.from_bytes(row[:2], "little") for row in early + late}), list(builder.EVENTS))
        output = self.capture(early, late)
        trace, extra, rows = [records(output[name]) for name in ("dxg.jsonl", "supplement.jsonl", "dma.jsonl")]
        self.assertEqual([r[1] for r in extra[1:-1]], [178, 180, 179, 185, 262, 263, 431, 452])
        self.assertEqual([r[4:] for r in extra[-6:-1]], [[41, 99, 2, 45, 50], [4, 2, 41, 42, 43, 0],
                                                       [4, 2, 32, 8, 1, 52, 53], [4, 2, 54, 55, 56, 57], [4]])
        self.assertEqual(rows[1][0], len(early))
        self.assertEqual(rows[-2][3], extra[-2][3])
        self.assertNotEqual(rows[1][3], rows[-2][3])
        self.assertEqual(len(dma._events(rows, trace, extra)), 6)
        rows[2][0] += 1
        with self.assertRaisesRegex(ValueError, "unbound DMA boundary"):
            dma._events(rows, trace, extra)

    def test_prefix_is_flushed_and_unsealed_then_stop_drains_remaining_rows(self):
        lead = primary([30, tick(300), 20, 21, 4])
        upload = packets()
        full = self.capture([lead, *upload[:2]], upload[2:], inspect_prefix=True)
        self.assertEqual([r[0] for r in self.prefix["dxg.jsonl"]], ["start", 30, 175])
        self.assertEqual([r[1] for r in self.prefix["supplement.jsonl"][1:]], [178])
        self.assertEqual([r[1] for r in self.prefix["dma.jsonl"][1:]], [178, 175])
        for name, prefix in self.prefix.items():
            self.assertEqual(records(full[name])[:len(prefix)], prefix)
            self.assertEqual(records(full[name])[-1][0], "end")
        final_only = self.capture([lead, *upload[:2]], upload[2:], command=b"X")
        self.assertEqual(final_only, full)
        self.assertEqual(len(self.reply), 1)

    def test_losses_remain_visible_even_if_stop_returns_zero(self):
        for mode, index, count in (("events", 11, 2), ("buffers", 12, 3), ("realtime", 13, 5),
                                   ("flush_loss", 11, 1), ("prefix_loss", 11, 1)):
            with self.subTest(mode=mode):
                out = self.capture(packets()[:2], packets()[2:], mode=mode, expected=6)
                self.assertEqual(records(out["dxg.jsonl"])[-1][index], count)
                for name in ("supplement.jsonl", "dma.jsonl"):
                    self.assertEqual(records(out[name])[-1][-1], count)
                if mode == "prefix_loss":
                    self.assertEqual(len(self.reply), 1)

    def test_missing_stop_or_failed_drain_cannot_pass(self):
        for cmd in (b"P", b"P?"):
            with self.subTest(command=cmd):
                out = self.capture(packets(), command=cmd, expected=6)
                self.assertEqual(records(out["dxg.jsonl"])[-1][-1], 0)
        for mode, index in (("enable", 5), ("rundown", 6), ("flush", 7), ("stop", 8),
                            ("process", 9), ("close", 10)):
            with self.subTest(mode=mode):
                out = self.capture(packets()[:2], packets()[2:], mode=mode, expected=6)
                self.assertNotEqual(records(out["dxg.jsonl"])[-1][index], 0)
        for mode, code in (("start", 3), ("open", 4)):
            with self.subTest(mode=mode):
                out = self.capture([], mode=mode, expected=code)
                self.assertTrue(all(len(records(blob)) == 1 for blob in out.values()))
        self.capture([], expected=6)
        self.capture(packets(), mode="empty", expected=6)

    def test_bad_callbacks_and_late_malformed_records_poison_the_stream(self):
        when = tick(312)
        valid = primary([30, tick(300), 20, 21, 4])
        info = frame(0, 0, when, b"", source=1)
        self.assertEqual(self.capture([valid, info]), self.capture([valid]))
        queue = struct.pack("<QII", handle(20), 0, 51)
        self.capture([valid, frame(179, 0, when, queue)])
        bad = [
            ("foreign provider", frame(179, 0, when, queue, source=2)),
            ("unknown ID", frame(181, 0, when, bytes(16))),
            ("trace metadata with wrong opcode", frame(0, 0, when, b"", source=1, opcode=1)),
            ("32-bit", frame(179, 0, when, queue, flags=0x20)),
            ("null payload", frame(179, 0, when, queue, source=3)),
            ("zero handle", frame(179, 0, when, bytes(8) + queue[8:])),
            ("missing QPC", frame(179, 0, 0, queue)),
            ("malformed supplement", frame(185, 0, when, bytes(18))),
            ("truncated interrupt", frame(177, 1, when, struct.pack("<Q43x", handle(20)))),
            ("unknown version", frame(179, 1, when, queue)),
            ("truncated primary", frame(30, 0, when, bytes(63))),
        ]
        for reason, row in bad:
            with self.subTest(reason=reason):
                out = self.capture([valid], [row], expected=6)
                self.assertEqual(records(out["dxg.jsonl"])[-1][14], 1)
                for name in ("supplement.jsonl", "dma.jsonl"):
                    self.assertEqual(records(out[name])[-1][-1], 1)
        self.capture([valid, bad[-1][1]], expected=6)
        self.assertEqual(len(self.reply), 1)

    def test_sidecar_destinations_are_exclusive(self):
        for filename in ("dma.jsonl", "supplement.jsonl"):
            with self.subTest(name=filename):
                output = self.capture([], existing=filename, expected=8)
                self.assertEqual(set(output), {"dxg.jsonl", filename})
                self.assertEqual(output["dxg.jsonl"], b"")
        self.assertEqual(self.capture([], filename="other.jsonl", expected=8), {"other.jsonl": b""})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--keep-build", type=Path)
    args, rest = parser.parse_known_args()
    if args.keep_build and not args.native:
        parser.error("--keep-build requires --native")
    KEEP = args.keep_build
    unittest.main(argv=[sys.argv[0], *rest])
