"""Inert controls for the optional Qwen4 worker profiler."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cupti_control as control
import cupti_worker as c
import qualify_lts as q


class WorkerAccounting(unittest.TestCase):
    def setUp(self):
        # Two heads, 32 F32 values each. One full chunk, a single-row tail,
        # one decode step and the same work after reset.
        prefill = [(8, 1024), (2, 17408), (1, 32), (1, 1024), (1, 16384), (1, 128), (2, 4100)]
        single = [(8, 16), (2, 272), (1, 16), (1, 256), (1, 128), (2, 68)]
        span = prefill * 30 + single * 60
        per_pass = dict(upload_bytes=30 * (1024 + 16384 + 128) + 60 * (16 + 256 + 128),
                        download_bytes=30 * (17408 + 4100) + 60 * (272 + 68),
                        recurrent_scans=90, gdn_resident_output_batches=90,
                        gdn_norm_upload_bytes=90 * 128, gdn_scan_readback_avoided_bytes=30 * 66 * 256)
        before = dict.fromkeys(per_pass, 0)
        before.update(resident_scalar_bytes=32, resident_grid_bytes=0, resident_packed_bytes=0, upload_bytes=32)
        self.reports, self.rows, self.parts = [], [], []
        for index in range(2):
            stats = {name: {k: v + runs * per_pass.get(k, 0) for k, v in before.items()}
                     for runs, name in enumerate(("before", "first", "total"))}
            before = stats["total"]
            case = dict(tokens=65, decisions=2, wire=str(index), name=str(index))
            profile = dict(memory_plan=dict(max_chunk_tokens=64), output_projection=dict(input_bytes=128, rows=2))
            self.reports.append((case, dict(request_index=index, reset_verified=True, prompt_token_ids=[1]*65,
                                           generated_token_ids=[2], gguf_profile=profile, cuda=stats)))
            # Unrelated placement has the exact same length as the descriptor.
            sequence = ([(1, 32)] if index == 0 else []) + span * 2
            self.rows.append([[None]*4 + [13, size, kind, 0, 0, 0, t, t+1]
                              for t, (kind, size) in enumerate(sequence)])
            self.parts.append(dict(directions={name: dict(bytes=sum(size for d, size in sequence if d == kind))
                                               for kind, name in c.DIRECTION.items()}))

    def test_layout_per_multitoken_scan_and_placement_once(self):
        self.rows[1].reverse()  # delivery order is independent of device timestamps
        c._account_worker(self.parts, self.rows, self.reports)
        cold, warm = self.parts
        self.assertEqual(cold["logical_upload"] - warm["logical_upload"], 32)
        for row in self.parts:
            self.assertEqual(row["accounting"], dict(gdn_scans=180, layout_uploads=60, layout_bytes=1920,
                                                     accounted_upload=row["directions"]["HtoD"]["bytes"],
                                                     unexplained_upload=0, unexplained_download=0))
            self.assertEqual((row["upload_delta"], row["download_delta"]), (1920, 0))

    def test_misplaced_or_ambiguous_descriptor(self):
        for change in ("missing", "duplicate", "moved", "stream", "overlap", "wrong_direction"):
            rows = deepcopy(self.rows)
            warm = rows[1]
            if change == "missing":
                del warm[2]
            elif change == "duplicate":
                warm.insert(2, warm[2].copy())
                for t, record in enumerate(warm):
                    record[10:] = [t, t+1]
            elif change == "moved":
                # Same bytes in each direction, but the descriptor moved to decode.
                warm[2][5], warm[-4][5] = warm[-4][5], warm[2][5]
            elif change == "stream":
                warm[2][4] += 1
            elif change == "overlap":
                warm[2][11] += 1
            else:
                warm[2][6] = 2
            with self.subTest(change=change), self.assertRaises(ValueError):
                c._account_worker(self.parts, rows, self.reports)

    def test_no_offsetting_missing_or_double_charges(self):
        for direction, error in (("HtoD", -32), ("HtoD", 32), ("DtoH", 4)):
            parts = deepcopy(self.parts)
            parts[1]["directions"][direction]["bytes"] += error
            with self.subTest(direction=direction, error=error), self.assertRaisesRegex(ValueError, "unreconciled"):
                c._account_worker(parts, self.rows, self.reports)
        for error in (-32, 32, 960):
            reports = deepcopy(self.reports)
            stats = reports[1][1]["cuda"]
            stats["first"]["upload_bytes"] += error
            stats["total"]["upload_bytes"] += 2 * error
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, "unreconciled"):
                c._account_worker(self.parts, self.rows, reports)

    def test_stale_counter_or_missing_replay(self):
        for phase, key in (("before", "upload_bytes"), ("first", "download_bytes"),
                           ("total", "recurrent_scans"), ("first", "gdn_norm_upload_bytes")):
            reports = deepcopy(self.reports)
            reports[1][1]["cuda"][phase][key] += 1
            with self.subTest(phase=phase, key=key), self.assertRaises(ValueError):
                c._account_worker(self.parts, self.rows, reports)
        self.reports[1][1]["reset_verified"] = False
        with self.assertRaisesRegex(ValueError, "missing reset"):
            c._account_worker(self.parts, self.rows, self.reports)


class WorkerCopies(unittest.TestCase):
    def setUp(self):
        self.pin = "ab" * 32
        self.inputs = dict(plan_sha=self.pin, pid=71, birth=999,
                           gpu="GPU-11223344-5566-7788-9911-223344556677", launch=100,
                           windows=[(150, 400), (500, 800)], cleanup=1000)
        self.rows = [
            ["open", self.pin, 71, 999, 130300, 10_000_000, 160],
            ["start", 170, 17100, 172], ["retain", 1, 0, 190], ["retain", 2, 0, 195],
        ]
        buffered = []
        for i, start in enumerate((200, 300, 600, 700)):
            corr, op = i + 3, 277 + 2*(i % 2)
            self.rows.append(["call", corr, op, 1, 80, 4096, start, start+10, 0])
            buffered.append(["api", corr, op, 71, 80, start*100+100, start*100+900, 0])
            buffered.append(["gpu", corr, 0, 1, 13, 4096, 1+i%2, 1+2*(i%2), 3-2*(i%2), 1,
                             start*100+500, start*100+1300, 8, 2, 0, 0, 1, 0])
        # Buffered records can be out of order and cross the release callback.
        counts = [4, 4, 4, 1, 1, 0, 0]
        self.rows += [["release", 7, 544, 850], ["flush", 7, 860],
                      ["device", 0, "11223344556677889911223344556677", 8, 9],
                      ["context", 1, 0, 71, 7], *reversed(buffered),
                      ["flushed", 7, 0, 899], ["end", 900, 90100, 902], ["drain", 7, 910, *counts, 50],
                      ["released", 7, 544, 0, 920, *counts], ["release", 9, 387, 930],
                      ["released", 9, 387, 0, 950, *counts]]

    def read(self, rows=None, **overrides):
        return c.coverage(self.rows if rows is None else rows, **(self.inputs | overrides))

    def test_two_requests_and_drain(self):
        result = self.read()
        self.assertEqual(result["executions"], dict(count=4, bytes=16384, sum_ns=3200, union_ns=3200))
        self.assertEqual([r["directions"]["DtoH"]["bytes"] for r in result["requests"]], [4096]*2)
        self.assertEqual(result["notifications"]["unassigned"], 4)
        self.assertFalse(result["timing_valid"])
        self.assertEqual(c._intervals([(30, 50), (10, 35), (11, 12)]), dict(sum_ns=46, union_ns=40))

    def test_actual_execution_needs_worker_counter_scheduler_and_unique_packet(self):
        at = [200, 300, 600, 700]
        parent = dict(created=180, retired=820, node=4, lifetime=19, context=10, parent=11,
                      packets=[[i, t+2, t+20] for i, t in enumerate(at)])
        active = dict(active=[(71, 4)], reasons=[])
        dxg = dict(execution=[[71, 4]], reasons=[])
        runs = [dict(node=4, lifetime=19, gpu_ticks=[t*100+300, t*100+1700], gpu_hz=10**9,
                     start_qpc=[t+2, t+4], end_qpc=[t+15, t+19]) for t in at]

        def measure(queues=(parent,), pdh=active, execution=dxg, events=runs):
            report = self.read(copy_queues=queues, windows_evidence=(pdh, execution, events))
            self.assertFalse(report["timing_valid"])
            self.assertEqual(report["owner"]["birth"], 999)
            self.assertEqual(report["requests"][0]["channels"][0]["stream"], 13)
            return [row["windows_copy"] for row in report["requests"]]

        self.assertEqual(measure(), [dict(async_copies=2, independently_bound=2, complete=True)]*2)
        with self.subTest("same queue, second packet opens during the copy"):
            # The driver callback ends at 210. Only the first packet encloses the
            # copy (205..213), but another packet overlaps it after return.
            late = deepcopy(parent)
            late["packets"].insert(1, [4, 211, 221])
            report = self.read(copy_queues=[late], windows_evidence=(active, dxg, runs))
            self.assertEqual(report["notifications"], dict(closed_packets=5, unique_candidates=4,
                                                            ambiguous=0, unassigned=0))
            self.assertEqual(report["requests"][0]["windows_copy"],
                             dict(async_copies=2, independently_bound=1, complete=False))
            self.assertTrue(report["requests"][1]["windows_copy"]["complete"])
            self.assertFalse(report["timing_valid"])

        cases = [
            dict(queues=[]), dict(events=[]), dict(pdh=dict(active, active=[(72, 4)])),
            dict(execution=dict(dxg, execution=[[71, 3]])), dict(queues=[dict(parent, retired=None)]),
            dict(execution=dict(dxg, reasons=["unmatched GPU completion"])),
            dict(pdh=dict(active, reasons=["foreign engine execution"])),
            dict(events=[dict(runs[0], lifetime=18), *runs[1:]]), dict(events=[*runs, runs[0]]),
            dict(events=[dict(runs[0], start_qpc=[201, 206]), *runs[1:]]),
            dict(events=[dict(runs[0], end_qpc=[212, 220]), *runs[1:]]),
            dict(queues=[parent, dict(parent, parent=12, packets=[[21, 191, 210]])]),
            dict(events=[dict(runs[0], end_qpc=[315, 325]), *runs[2:]]),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertFalse(measure(**case)[0]["complete"])
        with self.assertRaisesRegex(ValueError, "recycled copy queue"):
            measure([parent, parent])

    def test_ordered_device_markers_and_identity(self):
        _, calls, _, gpu = c._parse(self.rows, True)
        ordered = list(calls.values())[:2]
        identity = [self.pin, 71, 999]
        rows = [[0, 1, 195, 199, 211, 220, .0012], [0, 2, 295, 299, 311, 320, .0012]]

        def verify(header, markers):
            raw = (json.dumps([*header, markers]) + "\r\n").encode()
            parsed = control._markers(raw, tuple(identity), 0, (150, 400), 4096, 1)
            return control._compare(parsed, ordered, gpu, 4096)

        head = [*identity, 0, 4096]
        self.assertEqual(verify(head, rows)["matched"], 2)
        for i, value in enumerate(["cd"*32, 72, 998, 1, 2048]):
            bad = head.copy()
            bad[i] = value
            with self.subTest(field=i), self.assertRaises(ValueError):
                verify(bad, rows)
        for i, value in [(0, 1), (1, 2), (2, 130), (3, 201), (4, 209), (5, 212),
                         (5, 310), (6, 0), (6, .0007), (6, .01)]:
            bad = deepcopy(rows)
            bad[0][i] = value
            with self.subTest(field=i, value=value), self.assertRaises(ValueError):
                verify(head, bad)
        for bad in (rows[:1], rows[::-1], rows*2):
            with self.assertRaises(ValueError):
                verify(head, bad)

    def test_windows_notifications_never_change_copy_duration(self):
        queue = dict(created=180, retired=820, node=4, lifetime=19, context=10, parent=11,
                     packets=[[1, 202, 260], [2, 302, 350], [3, 303, 360]])
        result = self.read(copy_queues=[queue])
        self.assertEqual(result["notifications"], dict(closed_packets=3, unique_candidates=1,
                                                        ambiguous=1, unassigned=2))
        self.assertEqual(result["executions"], self.read()["executions"])
        queue["retired"] = None
        self.assertEqual(self.read(copy_queues=[queue])["notifications"]["unique_candidates"], 0)

    def test_every_record_required_once(self):
        for i in range(len(self.rows)):
            row = self.rows[i]
            with self.subTest(i=i, missing=row[0]), self.assertRaises(ValueError):
                self.read(self.rows[:i] + self.rows[i+1:])
            with self.subTest(i=i, duplicate=row[0]), self.assertRaises(ValueError):
                self.read(self.rows[:i] + [row] + self.rows[i:])

    def test_stale_pid_device_api_stream_and_loss(self):
        for label, fields in {
            "open": {1: "00"*32, 2: 70, 3: 0, 4: 120000, 5: 9999},
            "device": {1: 1, 2: "0"*32, 4: 0},
            "context": {1: 123, 2: 4, 3: 1234},
            "start": {2: 0}, "end": {2: 100}, "retain": {2: 1, 3: 201},
            "call": {1: 999, 2: 900, 3: 44, 4: 81, 5: 32, 6: 206, 8: 1},
            "api": {1: 999, 2: 322, 3: 18, 4: 81, 5: 0, 6: 999999, 7: 1},
            "gpu": {1: 999, 2: 1, 3: 44, 4: 0xffffffff, 5: 1, 6: 8, 7: 0, 8: 0, 9: 0,
                    10: 0, 11: 87000, 12: 0xffffffff, 13: 0, 14: 1, 15: 1, 16: 2, 17: True},
            "release": {1: 23, 2: 0, 3: 799},
            "flush": {1: 5, 2: 849}, "flushed": {1: 6, 2: 1, 3: 901},
            "drain": {2: 1, 3: 5, 4: 2, 5: 3, 6: 5, 7: 2, 8: 1, 9: 1, 10: 0},
            "released": {1: 5, 2: 387, 3: 1, 4: 909, 5: 5, 11: 1},
        }.items():
            for i, value in fields.items():
                rows = deepcopy(self.rows)
                next(r for r in rows if r[0] == label)[i] = value
                with self.subTest(label=label, field=i), self.assertRaises(ValueError):
                    self.read(rows)

    def test_driver_control_cannot_replace_runtime_teardown(self):
        one = self.rows[:3] + self.rows[4:-2]
        self.assertEqual(self.read(one, runtime=False)["executions"], self.read()["executions"])
        with self.assertRaises(ValueError):
            self.read(one)
        with self.assertRaises(ValueError):
            self.read(runtime=False)

    def test_incomplete_or_changed_second_release(self):
        for i, changes in ((3, {1: 1, 2: 2, 3: 851}), (-2, {1: 7, 2: 544, 3: 918}),
                           (-1, {1: 10, 2: 544, 3: 1, 4: 929, 5: 8, 8: 2, 10: 1, 11: 1})):
            for field, value in changes.items():
                bad = deepcopy(self.rows)
                bad[i][field] = value
                with self.subTest(row=i, field=field), self.assertRaises(ValueError):
                    self.read(bad)
        with self.assertRaises(ValueError):
            self.read(cleanup=949)
        for late in [["late_copy"], ["flush", 9, 931], ["call", 77, 277, 1, 80, 4, 930, 935, 0]]:
            with self.subTest(late=late), self.assertRaises(ValueError):
                self.read(self.rows[:-1] + [late, self.rows[-1]])

    def test_request_boundaries_and_postflight(self):
        for bounds in ([(150, 390), (360, 800)], [(150, 400), (620, 800)], [(150, 400), (500, 712)]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.read(windows=bounds)
        with self.assertRaises(ValueError):
            self.read(cleanup=909)
        with self.assertRaisesRegex(ValueError, "activity after drain"):
            self.read(self.rows + [["call", 77, 277, 1, 80, 4, 930, 935, 0]])
        with self.assertRaises(ValueError):
            self.read([*self.rows[:-3], self.rows[-2], self.rows[-3], self.rows[-1]])

    def test_profiler_requires_explicit_diagnostic_scope(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {}, clear=True):
            base = Path(temp).resolve()
            folder = base / "dev-blocks"
            folder.mkdir()
            for name in ("cupti_worker.dll", "cupti64_2026.2.0.dll"):
                (base / name).write_bytes(b"inert")
            files = [base / "cupti_worker.dll", base / "cupti64_2026.2.0.dll",
                     Path(c.__file__).resolve(), Path(c.__file__).resolve().with_suffix(".cpp")]
            cases = [{} for _ in range(12)]
            cases[0] = dict(name="dev-layout", tokens=4232, decisions=7)
            cases[2] = dict(name="dev-blocks", tokens=5048, decisions=16)
            plan = dict(cupti_copy=dict(dll=str(files[0]), cupti=str(files[1])), exe="qwen4.exe",
                        cases=cases, diagnostic=c.w.SHARED, argv=["qwen4.exe"],
                        pins={str(f): c.w.digest(f) for f in files})
            q.save(base / "plan.json", plan)
            pin = c.w.digest(base / "plan.json")
            job = dict(plan=pin, command=plan["argv"], phase=folder.name)
            os.environ["PATH"] = "inherited"
            overrides = c.environment(plan, job, folder)
            self.assertEqual(overrides["CANDLE_COPY_PLAN"], pin)
            self.assertNotIn("CUDA_INJECTION64_PATH", os.environ)
            self.assertEqual(os.environ["PATH"], "inherited")
            for other in (dict(job, phase="suite1"), dict(job, plan="stale"), dict(job, command=[])):
                with self.assertRaises(ValueError):
                    c.environment(plan, other, folder)
            with patch.dict(os.environ, {"CUDA_INJECTION64_PATH": "some-other-profiler"}):
                with self.assertRaises(ValueError):
                    c.environment(plan, job, folder)
            files[0].write_bytes(b"changed")
            with self.assertRaises(ValueError):
                c.environment(plan, job, folder)
            files[0].write_bytes(b"inert")
            (folder / c.LOG).touch()
            with self.assertRaises(ValueError):
                c.environment(plan, job, folder)
            # Even a pinned plan cannot turn profiling into formal credit.
            plan.pop("diagnostic")
            (base / "plan.json").write_text(json.dumps(plan), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "cannot qualify"):
                q.run(base, c.w.digest(base / "plan.json"), "suite1")
