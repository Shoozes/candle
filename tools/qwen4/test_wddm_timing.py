"""Inert, clocked records for the actual WDDM and LTS eligibility checks."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import qualify_lts as lts
import wddm_timing as w


ENGINES = ["3d", "copy", "videodecode", "videoencode", "compute_0"]
PID = 12
MEMBER = dict(pid=PID, created_at_utc="2026-12-26T10:37:10.5455239Z", status="identified",
              in_job=True, executable_path="fixture.exe")
BIRTH = w._birth(MEMBER)


def tick(ms):
    return ms * 10000


def utc(ms):
    return BIRTH + tick(ms - 16450)


def calibrate(ms):
    q = tick(ms)
    return [[i, q, q, q*100, w.TICKS*100, q] for i in range(len(ENGINES))]


def sample(ms):
    def row(pid, born, first):
        return [pid, born, born, [[i, [kind, 0, first if i == 0 else 0, utc(ms), utc(ms), 1]]
                                  for i, kind in enumerate(ENGINES)]]

    values = [row(99, utc(0), 0)]
    if 16500 <= ms < 17000:
        values.append(row(PID, BIRTH, ms - 16500))
    return dict(event="sample", nonce="trial", index=(ms-1000)//250,
                q0=tick(ms)-1, q1=tick(ms)+1, wall=utc(ms)-1, wall_end=utc(ms)+1,
                clocks=calibrate(ms), collected=utc(ms), values=values, available=30 << 30,
                vram=[24000 << 20, 23000 << 20, 1000 << 20])


def marker(ms, name, **fields):
    return dict(nonce="trial", qpc=tick(ms), utc=utc(ms), event=name, **fields)


def dxg():
    return [
        ["start", "trial", 73, tick(101), utc(101), w.TICKS],
        [110, tick(102), 20, 0x10DE, 123],
        *[[250, tick(103), 20, i, t] for i, t in enumerate([1, 6, 2, 3, 0])],
        [29, tick(104), 77, 20, 99], [32, tick(105), 78, 77, 0],
        [27, tick(16510), 3, 20, PID], [30, tick(16520), 4, 3, 0],
        [175, tick(16600), 4, 2], [176, tick(16900), 4, 2],
        [31, tick(16980), 4, 3, 0], [28, tick(16990), 3, 20, PID],
    ]


class Timing(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve() / "suite1"
        self.folder.mkdir()
        wire = self.write("../requests.jsonl", {"prompt": "test"})
        reply = self.write("reports.jsonl", dict(
            text="result", generated_token_ids=[7], stop_token=248046, reset_verified=True,
            request_index=0, request_context=dict(request_index=0, position_before=0, prefix_reused_tokens=0,
                                                  prefix_reuse_enabled=False, prefix_reuse_active=False)))
        identity = dict(pid=PID, request_index=0, request_sha256=wire)
        events = [dict(identity, event="acknowledged", position_before=0, prefix_reuse_enabled=False,
                       prompt_ids_sha256="prompt"),
                  dict(identity, event="decision", decision_index=0, token_id=7, elapsed_us=110000),
                  dict(identity, event="decision", decision_index=1, token_id=248046, elapsed_us=150000)]
        (self.folder / "events.jsonl").write_bytes(b"".join(json.dumps(e).encode()+b"\n" for e in events))
        self.plan = dict(gpu="gpu", driver="pinned", argv=["fixture.exe"], exe="fixture.exe",
                         cases=[dict(wire=wire, ids="prompt", decisions=2)], pins={"reader": "hash"},
                         wddm=dict(luid=123, physical=0, observer="reader", engines=ENGINES))
        pin = self.write("../plan.json", self.plan)
        owner = dict(phase="suite1", output=str(self.folder), command=self.plan["argv"],
                     plan=pin, owner_pid=8)
        binding = self.write("owner.json", owner)
        launch = dict(owner, members=[MEMBER])
        launched = self.write("launch.json", launch)
        admission = self.write("admission.json", dict(quiet_s=15, driver="pinned",
                               samples=[[s, 23000, 0, 30 << 30, []] for s in range(16)]))
        trace = dict(index=0, request_sha256=wire, generation="one", decisions=2, output_sha256=reply,
                     ack_ms=10, ttft_ms=120)
        self.job = dict(launch, available_before=30 << 30, available_after=30 << 30,
                        max_processes=1, memory_limit=20 << 30, peak_job_bytes=16 << 30,
                        events=["released"], traces=[trace],
                        cleanup=dict(exit_code=0, active_after_wait=[], process_handle_closed=True,
                                     pipes_closed=True, forced=False, release_ms=100))
        self.timing = dict(owned_release=True, before_mib=23000, after_mib=23000, release_ms=120,
                           samples=[[16.6, 9000, [PID]], [17.05, 23000, []]], count=1,
                           minimum_free_mib=9000, timing_valid=True, reasons=[])
        self.marks = [
            marker(100, "start", binding=binding, observer="hash", gpu="gpu", parent=8, born=utc(0),
                   luid=123, physical=0, counter=w.TIMER, hz=w.TICKS),
            marker(200, "ready", pid=73, origin=tick(170)),
            marker(16300, "preflight", before_mib=23000, prefix=[tick(16280), 8, 8, 0, 0, 0, 0],
                   clocks=calibrate(16281),
                   dxg=dict(events=8, schedule_entries=0, execution=[], reasons=[],
                            clocks=dict(anchors=315, qpc_hz=w.TICKS, max_gap_ticks=tick(250),
                                        bracketed=0, before=0, after=0, reordered=0)),
                   report=dict(first=tick(1000)+1, last=tick(16250)-1, reasons=[], active=[],
                               max_gap_ms=250.0002, samples=62)),
            marker(16400, "launch", plan=pin, phase="suite1", admission=admission),
            marker(16500, "assigned", member=deepcopy(MEMBER), born=BIRTH, launch=launched),
            marker(16600, "request", index=0, wire=wire, ids="prompt"),
            marker(16950, "validated", trace=deepcopy(trace)),
            marker(17100, "cleanup", job=self.write("job.json", self.job), smi=self.write("smi.json", self.timing)),
            marker(17200, "released"),
            marker(18700, "end", exit=0, count=71, errors=[]),
        ]
        self.points = [sample(t) for t in range(1000, 18501, 250)]
        self.events = dxg()

    def write(self, name, data):
        path = self.folder / name
        path.write_bytes(json.dumps(data).encode() + b"\n")
        return w.digest(path)

    def grade(self, *, events=None, points=None, markers=None, lost=0, drained=1):
        events = events if events is not None else self.events
        markers = markers if markers is not None else self.marks
        points = points if points is not None else self.points
        trace = self.folder / "dxg.jsonl"
        entries = sum(r[0] == 0 for r in events)
        footer = ["end", tick(170), tick(18600), tick(18650), utc(18650),
                  *([0]*6), lost, 0, 0, 0, len(events)-1-entries, len(events)-1, 7, drained]
        trace.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in events+[footer]))
        markers[-1]["trace"] = w.digest(trace)
        rows = sorted(markers + points, key=lambda r: r.get("q1", r.get("qpc")))
        (self.folder / "counters.jsonl").write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
        return w.verify(self.folder, self.plan, self.job, self.timing)

    def rejected(self, **kw):
        try:
            outcome = self.grade(**kw)
        except (ValueError, KeyError, OSError, IndexError, StopIteration):
            return
        self.assertFalse(outcome["timing_valid"], outcome)

    def test_valid_requires_both_sources_and_trailing_coverage(self):
        good = self.grade()
        self.assertTrue(good["timing_valid"], good)
        self.assertEqual(good["pdh"]["active"], [(PID, 0)])
        self.assertEqual(good["dxg"]["execution"], [[PID, 0]])
        self.rejected(points=self.points[1:])
        self.rejected(points=self.points[:-4])
        self.rejected(events=self.events[:-4])
        self.rejected(lost=1)
        self.rejected(drained=0)

    def test_each_reviewed_engine_and_ambiguous_pid_are_exclusions(self):
        for i, kind in enumerate(ENGINES):
            with self.subTest(kind=kind):
                seq = deepcopy(self.points)
                for s in seq[-7:]:
                    s["values"][0][3][i][1][2] += 1
                self.assertIn("foreign engine execution", self.grade(points=seq)["reasons"])
        seq = deepcopy(self.points)
        seq[-7]["values"][0][1] += 1
        self.rejected(points=seq)
        seq[-7]["values"][0][2] += 1
        self.rejected(points=seq)
        seq[-7]["values"][0][0] = 42
        self.rejected(points=seq)

    def test_late_gpu_range_uses_execution_not_delivery(self):
        events = self.events + [[433, tick(17050), 78, 90, 91, 92],
                                [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
                                [0, tick(16900)*100, 92, 0], [0, tick(16800)*100, 92, 1]]
        evidence = self.grade(events=events)
        self.assertIn("foreign scheduler execution", evidence["reasons"])
        self.assertEqual(evidence["dxg"]["clocks"]["reordered"], 1)
        self.assertEqual(evidence["dxg"]["clocks"]["bracketed"], 2)
        events[-1][1] = tick(18400)*100
        self.rejected(events=events)
        self.rejected(events=events[:-1])
        self.rejected(events=self.events[:1]+self.events[2:])
        self.rejected(events=self.events+[[450, tick(17210), 44, 7]])

    def queue_trace(self):
        events = deepcopy(self.events)
        return events[:-4] + [
            [433, tick(16530), 4, 90, 91, 92], [422, tick(16540), 77, 4, 80],
            [450, tick(16600), 80, 2], [451, tick(16900), 80, 2],
            [423, tick(16910), 77, 4, 80], *events[-2:],
            [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
            [0, tick(16700)*100, 92, 1], [0, tick(16800)*100, 92, 0],
        ]

    def test_owner_hardware_queue_requires_matching_calibrated_run(self):
        events = self.queue_trace()
        self.rejected(events=events[:-3])
        self.assertTrue(self.grade(events=events)["timing_valid"])
        for column, value in [(2, 33), (3, 1), (4, 1), (5, 0), (8, tick(15000)*100)]:
            altered = deepcopy(events)
            altered[-3][column] = value
            self.rejected(events=altered)
        for entry in events[-2:]:
            entry[1] -= tick(16000)*100
        self.rejected(events=events)

    def test_queue_needs_its_own_context_and_time(self):
        other = self.queue_trace()
        association = next(i for i, row in enumerate(other) if row[0] == 433)
        other[association][2] = 5
        other.insert(association, [30, tick(16525), 5, 3, 0])
        other.insert(-4, [31, tick(16985), 5, 3, 0])
        with self.subTest("same PID and engine, different context"):
            self.rejected(events=other)

        for label, begin, end in [("earlier", 16525, 16550), ("ambiguous", 16625, 16675),
                                  ("zero duration", 16750, 16750)]:
            with self.subTest(label):
                events = self.queue_trace()
                events[-2][1], events[-1][1] = tick(begin)*100, tick(end)*100
                self.rejected(events=events)
        later = self.queue_trace()
        later[-2][1], later[-1][1] = tick(16650)*100, tick(16750)*100
        later[-6:-6] = [[450, tick(16901), 80, 3], [451, tick(16905), 80, 3]]
        with self.subTest("second packet cannot reuse the first run"):
            self.rejected(events=later)

    def test_queue_bounds_require_distinct_unambiguous_runs(self):
        windows = [(200, 260), (100, 180)]  # delivery order can differ
        self.assertTrue(w._covered(windows, [(244, 250), (126, 121)]))
        self.assertFalse(w._covered(windows, [(125, 250)]))
        self.assertFalse(w._covered(windows, [(180, 190), (220, 221)]))
        self.assertFalse(w._covered(windows, [(110, 120), (199, 200)]))
        self.assertFalse(w._covered([(100, 210), (200, 260)], [(110, 120), (220, 230)]))

    def test_queue_identity_through_retirement(self):
        for label, extra in [
            ("retired queue", [[423, tick(16610), 77, 4, 80], [422, tick(16620), 77, 4, 80]]),
            ("recycled scheduler", [[433, tick(16610), 78, 90, 94, 92]]),
            ("retired context", [[31, tick(16610), 4, 3, 0], [30, tick(16620), 4, 3, 0]]),
            ("sibling queue", [[422, tick(16610), 71, 4, 82], [450, tick(16620), 82, 3],
                               [451, tick(16890), 82, 3], [423, tick(16891), 71, 4, 82]]),
        ]:
            with self.subTest(label):
                events = self.queue_trace()
                events[-7:-7] = extra
                self.rejected(events=events)

    def test_distinguish_open_submissions_from_running_contexts(self):
        submitted = self.queue_trace()
        del submitted[-7]  # no progress fence completion
        self.assertIn("unclosed GPU packets", self.grade(events=submitted)["reasons"])
        running = self.queue_trace()
        running[-3][-1] = 1
        self.assertIn("unclosed scheduler interval", self.grade(events=running[:-1])["reasons"])

    def test_drain_cannot_hide_short_foreign_work(self):
        dma = [[175, tick(17210), 78, 20], [176, tick(17230), 78, 20]]
        queue = [[422, tick(17210), 70, 78, 85], [450, tick(17220), 85, 10],
                 [451, tick(17230), 85, 10], [423, tick(17240), 70, 78, 85]]
        scheduled = [[433, tick(17110), 78, 90, 91, 92],
                     [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
                     [0, tick(17500)*100, 92, 1], [0, tick(17750)*100, 92, 0]]
        for extra in (dma, queue, scheduled):
            with self.subTest(kind=extra[0][0]):
                self.rejected(events=self.events + extra)

    def test_copy_engine_requires_both_independent_observations(self):
        events = self.queue_trace()
        events[-3][3] = 1
        for row in events:
            if row[0] in (30, 31):
                row[-1] = 1
        points = deepcopy(self.points)
        for point in points:
            for pid, _, _, values in point["values"]:
                if pid == PID:
                    values[1][1][2], values[0][1][2] = values[0][1][2], 0
        self.assertTrue(self.grade(events=events, points=points)["timing_valid"])
        with self.subTest("scheduler copy, counter graphics"):
            self.assertIn("owner engine coverage differs", self.grade(events=events)["reasons"])
        with self.subTest("counter copy, scheduler graphics"):
            self.assertIn("owner engine coverage differs", self.grade(events=self.queue_trace(), points=points)["reasons"])

    def test_false_clock_and_vram_evidence(self):
        for change in [dict(q0=1), dict(collected=100), dict(vram=[24000 << 20, 2047 << 20, 21953 << 20]),
                       dict(vram=[24000 << 20, 6000 << 20, 18000 << 20]), dict(values=[])]:
            with self.subTest(change=change):
                seq = list(self.points)
                seq[-7] = dict(seq[-7], **change)
                self.rejected(points=seq)
        seq = deepcopy(self.points)
        seq[5]["values"][0][3][0][1][1] = 9
        self.rejected(points=seq)
        seq = self.points[:5] + self.points[7:]
        self.rejected(points=[dict(s, index=i) for i, s in enumerate(seq)])

    def test_tick_resolution_requires_its_own_clock_bracket(self):
        points = deepcopy(self.points)
        row = points[0]
        row["collected"] -= 1361
        for _, _, _, nodes in row["values"]:
            for _, raw in nodes:
                raw[3] = raw[4] = row["collected"]
        self.rejected(points=points)
        row["pdh_bounds"] = [row["collected"]] * 2
        self.assertTrue(self.grade(points=points)["timing_valid"])
        row["pdh_bounds"][0] += 1
        self.rejected(points=points)

    def test_collection_and_instance_can_straddle_one_observed_tick(self):
        points = deepcopy(self.points)
        row = points[2]
        row["collected"] -= 10000
        row["pdh_bounds"] = [row["collected"], row["collected"] + 10000]
        self.assertTrue(self.grade(points=points)["timing_valid"])
        row["collected"] -= 1
        self.rejected(points=points)

    def test_no_clean_grade_with_missing_or_changed_calibration(self):
        for index in (0, 25, 65, 70):
            points = deepcopy(self.points)
            points[index]["clocks"].pop()
            self.rejected(points=points)
        for column in range(6):
            points = deepcopy(self.points)
            points[65]["clocks"][3][column] += 1000
            self.rejected(points=points)
        markers = deepcopy(self.marks)
        markers[2]["clocks"] = calibrate(16270)
        self.rejected(markers=markers)

    def test_shared_desktop_is_limited_to_one_bound_pair(self):
        plan = dict(diagnostic=w.SHARED, cases=[{} for _ in range(12)])
        plan["cases"][0] = dict(name="dev-layout", tokens=4232, decisions=7)
        plan["cases"][2] = dict(name="dev-blocks", tokens=5048, decisions=16)
        self.assertTrue(w.diagnostic(plan, "dev-blocks"))
        self.assertEqual(w.SLOTS, (0, 2))
        for phase in ("suite1", "suite2", "suite3", "cancel", "recovery"):
            with self.assertRaises(ValueError):
                w.diagnostic(plan, phase)
        with self.assertRaises(ValueError):
            w.diagnostic(self.plan, "dev-blocks")
        plan["cases"][2]["decisions"] = 32
        with self.assertRaises(ValueError):
            w.diagnostic(plan, "dev-blocks")

    def test_load_alone_is_diagnostic_only(self):
        sample = (22914, 46, 35461877760, [])
        self.assertTrue(w.admitted_sample(*sample, True))
        self.assertFalse(w.admitted_sample(*sample, False))
        for invalid in [(21503, 3, 30 << 30, []), (23000, 3, (22 << 30)-1, []),
                        (23000, 3, 30 << 30, [45]), (23000, 101, 30 << 30, []),
                        (23000, -1, 30 << 30, [])]:
            for shared in (False, True):
                self.assertFalse(w.admitted_sample(*invalid, shared))

    def test_shared_pair_replays_without_clean_credit(self):
        def line(data):
            return json.dumps(data).encode() + b"\n"

        template = json.loads((self.folder / "reports.jsonl").read_bytes())
        self.folder = self.folder.parent / "dev-blocks"
        self.folder.mkdir()
        wires = [line(dict(prompt=str(i))) for i in range(12)]
        (self.folder.parent / "requests.jsonl").write_bytes(b"".join(wires))
        cases = [dict(wire=w.sha256(raw).hexdigest(), ids=str(i)) for i, raw in enumerate(wires)]
        cases[0].update(name="dev-layout", tokens=4232, decisions=7)
        cases[2].update(name="dev-blocks", tokens=5048, decisions=16)
        self.plan.update(diagnostic=w.SHARED, cases=cases)
        self.plan["wddm"].update(background=["desktop"], system_birth=utc(0))
        for point in self.points:
            point["reviewed"] = [[99, utc(0), "desktop"]]
        owner = dict(phase="dev-blocks", command=self.plan["argv"], output=str(self.folder),
                     plan=self.write("../plan.json", self.plan), owner_pid=8)
        self.marks[0]["binding"] = self.write("owner.json", owner)
        admission = dict(observation_s=15, driver="pinned", samples=[[s, 23000, 46, 30 << 30, []]
                                                                    for s in range(16)])
        self.marks[3].update(phase=owner["phase"], plan=owner["plan"], admission=self.write("admission.json", admission))
        self.marks[4]["launch"] = self.write("launch.json", dict(owner, members=[MEMBER]))
        self.job.update(owner, traces=[])
        self.marks[5:7] = []
        reports, events = [], []
        for i, slot in enumerate((0, 2)):
            case = cases[slot]
            tokens = [7] * (case["decisions"] - 1)
            reply = line(dict(template, generated_token_ids=tokens, request_index=i,
                              request_context=dict(template["request_context"], request_index=i)))
            reports.append(reply)
            identity = dict(pid=PID, request_index=i, request_sha256=case["wire"])
            events.append(line(dict(identity, event="acknowledged", position_before=0,
                                    prefix_reuse_enabled=False, prompt_ids_sha256=case["ids"])))
            for k, token in enumerate(tokens + [248046]):
                events.append(line(dict(identity, event="decision", decision_index=k,
                                        elapsed_us=50000 + 1000*k, token_id=token)))
            trace = dict(index=i, request_sha256=case["wire"], generation=str(i), decisions=case["decisions"],
                         output_sha256=w.sha256(reply).hexdigest(), ack_ms=10, ttft_ms=50)
            self.job["traces"].append(trace)
            self.marks[-3:-3] = [marker(16600+150*i, "request", index=i, wire=case["wire"], ids=case["ids"]),
                                  marker(16700+150*i, "validated", trace=trace)]
        (self.folder / "reports.jsonl").write_bytes(b"".join(reports))
        (self.folder / "events.jsonl").write_bytes(b"".join(events))
        self.marks[-3].update(job=self.write("job.json", self.job), smi=self.write("smi.json", self.timing))
        self.assertEqual(self.grade()["reasons"], ["shared-desktop diagnostic only"])
        self.marks[7]["wire"] = cases[1]["wire"]
        with self.assertRaisesRegex(ValueError, "stale timing request"):
            self.grade()

    def test_shared_rendering_keeps_exclusions_and_process_memory_checks(self):
        spec = dict(engines=ENGINES, background=["reviewed"], system_birth=utc(0))
        events = dict(execution=[[99, 0]], reasons=["foreign scheduler execution"])
        points = self.points[:62]
        for p in points:
            p["reviewed"] = [[99, utc(0), "reviewed"]]
        points[-1]["values"][0][3][0][1][2] += 1
        result = w._admission(points, spec, w.TICKS, events, True)
        self.assertEqual(result["reasons"], ["foreign engine execution", "foreign scheduler execution"])
        with self.assertRaisesRegex(ValueError, "missed by sampling"):
            w._admission(points, spec, w.TICKS, dict(events, execution=[[95, 2]]), True)
        for change in (dict(reviewed=[]), dict(reviewed=[[99, utc(1), "reviewed"]]),
                       dict(reviewed=[[99, utc(0), "other"]]), dict(available=(22 << 30)-1),
                       dict(vram=[24000 << 20, 21503 << 20, 2497 << 20])):
            altered = points[:-1] + [dict(points[-1], **change)]
            with self.assertRaises(ValueError):
                w._admission(altered, spec, w.TICKS, events, True)
        spec["instances"] = [dict(pid=99, born=utc(0), path="reviewed")]
        self.assertEqual(w._admission(points, spec, w.TICKS, events, True), result)
        spec["instances"][0]["born"] += 1
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            w._admission(points, spec, w.TICKS, events, True)

    def test_stale_bindings_original_guard_and_cleanup(self):
        for i, change in [(0, dict(gpu="different")), (0, dict(luid=234)), (0, dict(binding="old")),
                          (1, dict(pid=72)), (2, dict(nonce="old")), (3, dict(plan="old")),
                          (4, dict(born=100)), (5, dict(wire="stale")), (6, dict(trace={})),
                          (7, dict(job="other")), (9, dict(exit=1))]:
            with self.subTest(change=change):
                marks = deepcopy(self.marks)
                marks[i].update(change)
                self.rejected(markers=marks)
        for i in (2, 3, 5, 6, 7, 8):
            self.rejected(markers=self.marks[:i]+self.marks[i+1:])
        self.job["cleanup"]["active_after_wait"] = [PID]
        self.marks[7]["job"] = self.write("job.json", self.job)
        self.rejected()
        self.job["cleanup"]["active_after_wait"] = []
        self.marks[7]["job"] = self.write("job.json", self.job)
        self.timing["timing_valid"] = False
        self.marks[7]["smi"] = self.write("smi.json", self.timing)
        self.assertIn("original timing guard refused", self.grade()["reasons"])

    def test_bound_bytes_and_preflight_cannot_be_replaced(self):
        for change in (dict(prefix=[]), dict(dxg={}), dict(prefix=[tick(16280), 8, 8, 0, 1, 0, 0])):
            with self.subTest(change=change):
                marks = deepcopy(self.marks)
                marks[2].update(change)
                self.rejected(markers=marks)
        points = deepcopy(self.points)
        points[21]["available"] = (22 << 30) - 1
        self.rejected(points=points)
        for name in ("../requests.jsonl", "reports.jsonl", "events.jsonl", "admission.json"):
            with self.subTest(name=name):
                path = self.folder / name
                original = path.read_bytes()
                self.write(name, {"unrelated": True})
                self.rejected()
                path.write_bytes(original)
        self.assertTrue(self.grade()["timing_valid"])

    def test_missing_witness_cannot_start_a_suite(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            w.recorder(self.folder, {})
        mock = SimpleNamespace(query=SimpleNamespace(luid=123, physical=0, counter_type=w.TIMER))
        with self.assertRaisesRegex(ValueError, "wrong WDDM admission"):
            w.before_launch(mock, self.plan, 21503)

    def test_no_polling_for_a_better_window(self):
        self.plan["desktop"] = []
        with patch.object(lts, "gpu_info", return_value=("pinned", 0)), \
                patch.object(lts.check, "gpu_sample", return_value=(22000, {999999999})) as reading:
            with self.assertRaisesRegex(RuntimeError, "admission"):
                lts.admit(self.plan, self.folder)
        reading.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects required")
    def test_live_job_released_before_dispatch_on_observer_error(self):
        from test_single_worker import RUNNER

        phase = self.folder.parent / "refusal"
        phase.mkdir()
        worker = lts.NativeWorker(lts.job_runner(RUNNER), uuid.uuid4().hex, phase)
        plan = dict(exe=sys.executable, exe_sha256=w.digest(sys.executable))
        job = dict(phase="suite1", command=[sys.executable], env={}, plan="fixture")
        mock = SimpleNamespace(nonce="fixture")
        with patch.object(lts, "admit", return_value=(23000, {})), \
                patch.object(worker.runner, "query_available_physical_memory", return_value=(0, 30 << 30)), \
                patch.object(w, "before_launch", side_effect=ValueError("foreign engine execution")), \
                patch.object(worker, "launch") as launch:
            with self.assertRaisesRegex(ValueError, "foreign engine execution"):
                lts.launch_job(plan, job, worker, [], False, mock)
        launch.assert_not_called()
        self.assertIsNone(worker.job)
        self.assertIsNone(worker.process)
        self.assertEqual(worker.events, ["claimed", "released"])
        self.assertTrue((phase / "wddm-refused.json").is_file())
        self.assertFalse((phase / "launch.json").exists())

    def test_cancel_result_uses_own_job_exit_code(self):
        parent = self.folder.parent
        (parent / "cancel").mkdir()
        plan = dict(exe=sys.executable, exe_sha256=w.digest(sys.executable))
        pin = self.write("../plan.json", plan)
        worker = SimpleNamespace(directory=parent / "cancel", job=None, memory_bytes=20 << 30, index=0, cancelled=True,
                                 cleanup=self.job["cleanup"] | dict(forced=True, exit_code=124),
                                 runner=SimpleNamespace(JOB_TIMEOUT_EXIT_CODE=124),
                                 events=["busy_rejected", "late_delivery_rejected"])
        with patch.object(lts, "checked_inputs", return_value=[]), patch("builtins.print"):
            lts.finish_phase(parent, plan, pin, "cancel", None, worker, self.job, [], [], self.timing)
        self.assertTrue(json.loads((parent / "cancel/result.json").read_bytes())["functional"])
