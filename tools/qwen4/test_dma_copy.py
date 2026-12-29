"""Synthetic x64 DxgKrnl records only. No ETW session, CUDA or model."""
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import dma_copy as dma
import test_paired_copy as fixture
from paired_copy import w
from test_paired_copy import tick


class NativeEvents(unittest.TestCase):
    def test_payload_offsets_versions_and_redaction(self):
        # Use explicit field widths independent of the decoder's struct layout.
        ctx, queue, private = 0x100000001, 0x200000001, 0x300000001
        aliases = {ctx: 20, queue: 30}
        serial = 0x123456789
        for kind, ver, widths, values, expected in [
            (175, 1, "8848484", [ctx, queue, 2, serial, 8, private, 0], [2, 8, serial, 30, 0]),
            (176, 0, "84844", [ctx, 2, serial, 8, 1], [2, 8, serial, 1]),
            (177, 1, "848444848", [ctx, 2, serial, 8, 4, 0, private, 0, private], [2, 8, serial, 4, 0, 1]),
            (178, 1, "8448444888", [ctx, 0, 8, 100, 2, 1, 0, private, private, 11], [0, 8, 11]),
            (179, 0, "844", [ctx, 0, 8], [0, 8]),
            (180, 1, "844448", [ctx, 0, 8, 0, 1, private], [0, 8, 0, 1]),
        ]:
            with self.subTest(kind=kind):
                data = b"".join(v.to_bytes(int(n), "little") for v, n in zip(values, widths, strict=True))
                row = dma.decode(1, kind, ver, 140, data, aliases.__getitem__)
                self.assertEqual(row, [1, kind, 140, 20, *expected])
                for version, payload in ((ver+1, data), (ver, data[:-1]), (ver, data+b"x")):
                    with self.assertRaisesRegex(ValueError, "ABI"):
                        dma.decode(1, kind, version, 140, payload, aliases.__getitem__)
        with self.assertRaisesRegex(ValueError, "unknown"):
            dma.decode(1, 450, 0, 140, b"", aliases.__getitem__)
        with self.assertRaisesRegex(ValueError, "alias"):
            dma.decode(1, 179, 0, 140, pack("<QII", ctx, 0, 8), int)


class DmaCapture(unittest.TestCase):
    def setUp(self):
        # Start from the paired test's inert Job, memory, CUDA and clock
        # inputs. Generate a separate software-scheduler trace and bindings.
        case = fixture.PairedCapture()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.replay()
        self.path = case.path
        self.plan = case.plan
        self.plan["capabilities"].update(hardware_scheduling_enabled=False,
                                         hardware_scheduling_supported=True, capabilities=9)
        self.plan["paired"]["version"] = 2
        self.files = {p.name: list(w._records(p)) for p in self.path.iterdir() if p.suffix in (".jsonl", ".json")}
        self.events = [r for r in case.events if r[0] not in (422, 423, 433, 450, 451)]
        # A previous user of device alias 21 had already retired.
        self.events[16:16] = [[27, tick(410), 21, 1, 45], [28, tick(430), 21, 1, 45]]
        self.pos = next(i for i, row in enumerate(self.events) if row[0] == 31)
        self.events[self.pos:self.pos] = [[175, tick(1552), 20, 98], [176, tick(1563), 20, 98]]
        self.extra = [[self.pos, 178, tick(1550.5), 20, 0, 50, 42],
                      [self.pos+2, 180, tick(1564), 20, 0, 50, 0]]
        self.rows = [
            dma.decode(self.pos, 178, 1, tick(1550.5), pack("<QIIQIIIQQQ", 20, 0, 50, 32, 0, 0, 0, 6, 7, 42), int),
            dma.decode(self.pos, 175, 1, tick(1552), pack("<QQIQIQI", 20, 20, 0, 98, 50, 8, 0), int),
            dma.decode(self.pos+1, 176, 0, tick(1563), pack("<QIQII", 20, 0, 98, 50, 0), int),
            dma.decode(self.pos+2, 180, 1, tick(1564), pack("<QIIIIQ", 20, 0, 50, 0, 0, 7), int),
        ]
        self.info = [self.pos+1, 177, tick(1560), 20, 0, 50, 98, 1, 0, 0]
        self.schema = [dma.FORMAT, [175, 176, 177, 178, 179, 180]]
        self.loss = 0

    def replay(self, *, tamper=False, native=None):
        def write(name, rows):
            path = self.path / name
            path.write_bytes(b"".join((json.dumps(row)+"\n").encode() for row in rows))
            return w.digest(path)

        pin = write("plan.json", [self.plan])
        owner, job = self.files["owner.json"][0], self.files["job.json"][0]
        for record in (owner, job):
            record.update(plan=pin, capabilities=self.plan["capabilities"])
        binding = write("owner.json", [owner])
        isolation = self.files["isolation.json"][0]
        isolation["identity"][0] = binding
        write("isolation.json", [isolation])
        log = self.files["dxg.jsonl"]
        n = len(self.events)
        log[-1][15:17] = [n, n]
        trace = write("dxg.jsonl", [log[0], *self.events, log[-1]])
        first, last = self.files["supplement.jsonl"][0], self.files["supplement.jsonl"][-1]
        last[2:5] = [n, n, len(self.extra)]
        write("supplement.jsonl", [first, *self.extra, last])
        if native is None:
            write("dma.jsonl", [[*first, *self.schema], *self.rows, [*last[:4], len(self.rows), 0, self.loss]])
        else:
            (self.path/"dma.jsonl").write_bytes(native)
        points = self.files["counters.jsonl"]
        marks = {s["event"]: s for s in points}
        marks["start"]["binding"] = binding
        marks["end"]["trace"] = trace
        marks["launch"]["plan"] = pin
        marks["cleanup"]["job"] = write("job.json", [job])
        write("counters.jsonl", points)
        seal = write("seal.json", [dict(plan=pin, files={name: w.digest(self.path/name) for name in dma.FILES})])
        if tamper:
            (self.path/"dma.jsonl").write_bytes(b"[]\n")
        return dma.verify(self.path, self.path/"plan.json", pin, seal)

    def test_packet_binding_is_never_a_gpu_execution_stamp(self):
        report = self.replay()
        self.assertEqual(report["packet"], dict(context=20, sequence=50, dma_id=98,
                                               packet_qpc=[tick(1552), tick(1563)]))
        self.assertEqual((report["pid"], report["birth"], report["node"]), (71, fixture.BIRTH, 4))
        self.assertEqual(report["correlation"], 2)
        self.assertEqual(report["delta_100ns"], 50000)
        self.assertTrue(report["control_only"])
        self.assertFalse(report["independent_gpu_timing"])
        self.assertFalse(report["timing_valid"])
        self.rows.insert(2, self.info)
        with_info = self.replay()
        self.assertEqual(report["packet"], with_info["packet"])
        self.assertNotEqual(report["seal"], with_info["seal"])
        self.assertEqual(report["plan"], with_info["plan"])
        self.assertFalse(with_info["timing_valid"])

    def reject(self, changes):
        for label, target, key, value in changes:
            with self.subTest(label=label):
                old = target[key]
                try:
                    target[key] = value
                    with self.assertRaises(ValueError):
                        self.replay()
                finally:
                    target[key] = old

    def test_identity_sequence_order_and_integrity(self):
        submit, start, stop, retire = self.rows
        self.reject([
            ("reused queue", self.__dict__, "rows", [submit, *self.rows]),
            ("no start", self.__dict__, "rows", [submit, stop, retire]),
            ("wrong queue context", start, 7, 30),
            ("wrong DMA context", start, 3, 30),
            ("wrong ordinal", start, 0, self.pos-1),
            ("stale submit", submit, 5, 49),
            ("other DMA sequence", stop, 5, 49),
            ("wrong completion", stop, 6, 99),
            ("mismatched type", stop, 4, 3),
            ("foreign queue", retire, 3, 30),
            ("other copy node", self.plan["paired"], "node", 3),
            ("HAGS on", self.plan["capabilities"], "hardware_scheduling_enabled", True),
            ("conflicting HAGS bit", self.plan["capabilities"], "capabilities", 11),
            ("unsupported", self.plan["capabilities"], "hardware_scheduling_supported", False),
            ("LTS authority", self.plan, "formal_authorized", True),
            ("loss", self.__dict__, "loss", 1),
            ("no interrupt filter", self.schema, 1, [175, 176, 178, 179, 180]),
            ("permission to retry", self.plan, "retries", 1),
        ])
        with self.assertRaisesRegex(ValueError, "changed DMA"):
            self.replay(tamper=True)

    def test_preemption_timeout_and_faults(self):
        self.rows.insert(2, self.info)
        self.reject([
            ("queue preempted", self.rows[-1], 6, 1),
            ("queue timeout", self.rows[-1], 7, 1),
            ("DMA preempted", self.rows[-2], 7, 1),
            ("quantum", self.rows[1], 8, 1),
            ("fault", self.info, 7, 4),
            ("page fault", self.info, 9, 1),
            ("misbound interrupt", self.info, 6, 101),
            ("late interrupt", self.info, 2, tick(1563.5)),
        ])

    def test_paging_buffer_cannot_count_as_a_client_copy(self):
        self.rows[1][4] = self.rows[2][4] = 2
        with self.assertRaisesRegex(ValueError, "unmatched or preempted"):
            self.replay()

    def test_displaced_clock_and_submission_rejected_even_when_projections_agree(self):
        self.rows[0][2] = self.extra[0][2] = tick(1551.5)
        with self.assertRaisesRegex(ValueError, "issuing call"):
            self.replay()
        self.rows[0][2] = self.extra[0][2] = tick(1550.5)
        self.rows[1][2] = self.events[self.pos][1] = tick(1555.1)
        with self.assertRaisesRegex(ValueError, "copy interval"):
            self.replay()

    def test_profile_and_old_seal_are_not_interchangeable(self):
        result = self.replay()
        plan = self.path / "plan.json"
        with self.assertRaisesRegex(ValueError, "wrong capture profile"):
            dma.pair.verify(self.path, plan, result["plan"], result["seal"])
        for key in ("plan", "seal"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "stale DMA input pin"):
                pins = dict(result, **{key: "0"*64})
                dma.verify(self.path, plan, pins["plan"], pins["seal"])

    def test_birth_clock_reserve_and_release(self):
        readings = [row for row in self.files["counters.jsonl"] if row["event"] == "sample" and len(row["values"]) == 2]
        job = self.files["job.json"][0]
        self.reject([
            ("recycled PID", readings[4]["values"][1], 2, fixture.BIRTH+1),
            ("wrong creation", job["members"][0], "created_at_utc", "2026-12-26T10:37:11.5455239Z"),
            ("lost ETW", self.files["dxg.jsonl"][-1], 12, 1),
            ("calibration gap", self.files["isolation.json"][0], "burst", []),
            ("late observer", self.files["supplement.jsonl"][-1], 1, tick(4100)),
            ("unreleased worker", job["cleanup"], "active_after_wait", [71]),
            ("late release", job["cleanup"], "release_ms", 15001),
            ("memory cap", job, "peak_job_bytes", (20 << 30)+1),
        ])
        for s in readings:
            s["values"][1][3][4][1][2] = 0
        with self.assertRaisesRegex(ValueError, "delta"):
            self.replay()

    def test_no_join_by_time_alone(self):
        # Change both witnesses so they agree about a real packet that
        # belongs to the controller. Keep CUDA and worker counters positive.
        for e in self.events[self.pos:self.pos+2]:
            e[2] = 30
        for row in self.rows + self.extra:
            row[3] = 30
        self.rows[1][7] = 30
        with self.assertRaises(ValueError):
            self.replay()

    def test_device_and_context_lifetimes_must_nest_in_clock_time(self):
        old_close = next(e for e in self.events if e[0] == 28 and e[4] == 45)
        worker_close = next(e for e in self.events if e[0] == 28 and e[4] == 71)
        with self.subTest("device ends before its context"), self.assertRaisesRegex(ValueError, "backdated"):
            worker_close[1] = tick(840)
            self.replay()
        worker_close[1] = tick(2900)
        with self.subTest("previous alias overlaps worker"), self.assertRaisesRegex(ValueError, "overlapping"):
            old_close[1] = tick(850)
            self.replay()

    def test_one_submission_cannot_explain_multiple_packets(self):
        more = deepcopy(self.rows[1:3])
        for i, row in enumerate(more):
            row[0], row[2], row[6] = self.pos+2+i, tick(1563.2+i/5), 101
            self.events.insert(row[0], [row[1], row[2], 20, row[6]])
        self.rows[3:3] = more
        self.rows[-1][0] += 2
        self.extra[-1][0] += 2
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.replay()

    def test_dma_spanning_both_boundaries_is_not_isolated(self):
        for row in self.rows + self.extra:
            row[0] += 1
        self.rows.insert(0, [self.pos, 175, tick(1103), 20, 0, 49, 97, 20, 0])
        self.rows.append([self.pos+3, 176, tick(2051), 20, 0, 49, 97, 0])
        self.events.insert(self.pos, [175, tick(1103), 20, 97])
        self.events.insert(self.pos+3, [176, tick(2051), 20, 97])
        with self.assertRaisesRegex(ValueError, "crosses isolation"):
            self.replay()

    def test_already_pending_queue_submission_prevents_attribution(self):
        first = [self.pos, 178, tick(1103), 20, 0, 49, 41]
        self.rows.insert(0, first)
        self.extra.insert(0, first)
        with self.assertRaisesRegex(ValueError, "unclosed worker"):
            self.replay()
        self.rows.append([self.pos+2, 180, tick(2051), 20, 0, 49, 0, 0])
        self.extra.append(self.rows[-1][:-1])
        with self.assertRaisesRegex(ValueError, "crosses isolation"):
            self.replay()


def native_control():
    """Compile only the inert adapter harness in an x64 MSVC developer shell."""
    case = DmaCapture()
    case.setUp()
    try:
        with TemporaryDirectory() as tmp:
            source = Path(__file__).with_name("test_dma_packet.cpp").resolve()
            exe = Path(tmp)/"test_dma_packet.exe"
            subprocess.run(["cl.exe", "/nologo", "/W4", "/WX", "/std:c++17", "/EHsc", str(source)],
                           cwd=tmp, check=True, timeout=60)
            ctx, pos = 0x100000001, case.pos
            records = [
                (pos, 178, 1, tick(1550.5), pack("<QIIQIIIQQQ", ctx, 0, 50, 32, 0, 0, 0, 6, 7, 42)),
                (pos, 175, 1, tick(1552), pack("<QQIQIQI", ctx, ctx, 0, 98, 50, 8, 0)),
                (pos+1, 177, 1, tick(1560), pack("<QIQIIIQIQ", ctx, 0, 98, 50, 1, 0, 0, 0, 0)),
                (pos+1, 176, 0, tick(1563), pack("<QIQII", ctx, 0, 98, 50, 0)),
                (pos+2, 180, 1, tick(1564), pack("<QIIIIQ", ctx, 0, 50, 0, 0, 7)),
            ]
            n = len(case.events)

            def run(events, *, lost=0, bad=0):
                wire = b"".join(pack("<5Q", *meta, len(payload))+payload for *meta, payload in events)
                wire += pack("<5Q", n, 0, n, tick(3910), lost)
                proc = subprocess.run([str(exe)], cwd=tmp, input=wire, capture_output=True, timeout=5)
                case.assertEqual(proc.returncode, int(bool(lost or bad)))
                case.assertEqual(json.loads(proc.stdout.splitlines()[-1])[-2:], [bad, lost])
                return proc.stdout

            def compare(events):
                aliases = {ctx: 20, 0x200000001: 30}
                header = [*case.files["supplement.jsonl"][0], *case.schema]
                footer = ["end", tick(3910), n, n, len(events), 0, 0]
                rows = [dma.decode(*row, aliases.__getitem__) for row in events]
                expected = b"".join((json.dumps(row, separators=(",", ":"))+"\n").encode()
                                    for row in (header, *rows, footer))
                raw = run(events)
                case.assertEqual(raw, expected)
                return raw

            result = case.replay(native=compare(records))
            case.assertFalse(result["timing_valid"])
            compare([*records, (pos+2, 179, 0, tick(1565), pack("<QII", 0x200000001, 4, 12))])
            fault = pack("<QIQIIIQIQ", ctx, 0, 98, 50, 9, 0, 0x300000001, 0, 0)
            interrupts = [*records[:2], (*records[2][:4], fault), *records[3:]]
            with case.assertRaisesRegex(ValueError, "DMA fault"):
                case.replay(native=compare(interrupts))
            for raw in (run(records, lost=1), run([(*records[0][:4], records[0][4][:-1])], bad=1),
                        run([records[1], records[0]], bad=1)):
                with case.assertRaisesRegex(ValueError, "session or drain"):
                    case.replay(native=raw)
            print("MSVC projection matched Python on all six events. Packet verified without timing credit.")
    finally:
        case.doCleanups()


if __name__ == "__main__":
    if sys.argv[1:] == ["--native"]:
        native_control()
    else:
        unittest.main()
