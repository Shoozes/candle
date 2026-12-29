"""Inert on-disk capture through the real CUDA, WDDM, Job and pairing readers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import paired_copy as pair
from paired_copy import cuda, w


NONCE = "bbeaa7d15f9247dd99eef28b9a791788"
GPU = "GPU-11223344-5566-7788-9911-223344556677"
LAYOUT = ["3d", "legacyoverlay", "videodecode", "copy", "copy", "security", "videoencode",
          "videoencode", "ofa_0", "vr", "copy", "copy", "copy", "copy", "security_1"]
MEMBER = dict(pid=71, created_at_utc="2026-12-26T10:37:10.5455239Z", status="identified",
              in_job=True, executable_path="fixture.exe")
BIRTH = w._birth(MEMBER)


def tick(ms):
    return int(ms * 10000)


def wall(ms):
    return BIRTH + tick(ms - 700)


def gpu(ms):
    return tick(ms) * 100


def anchor(ms, node=4):
    return [node, tick(ms)-1, tick(ms), gpu(ms), 10**9, tick(ms)+1]


def sample(ms, i):
    def counters(pid, birth, value):
        return [pid, birth, birth, [[j, [kind, 0, value if j == 4 else 0, wall(ms), wall(ms), 1]]
                                   for j, kind in enumerate(LAYOUT)]]
    values = [counters(90, wall(0), int(ms > 1100) + int(ms > 2110))]
    if 700 <= ms < 3000:
        values.append(counters(71, BIRTH, 50000 if ms >= 1700 else 0))
        # Seeing compute activity for the right PID cannot rescue a flat copy node.
        values[-1][3][0][1][2] = int(ms >= 950)
    return dict(event="sample", nonce=NONCE, index=i, q0=tick(ms)-2, q1=tick(ms)+17,
                wall=wall(ms)-2, wall_end=wall(ms)+17, collected=wall(ms),
                clocks=[[j, tick(ms)+j, tick(ms)+j, (tick(ms)+j)*100, 10**9, tick(ms)+j]
                        for j in range(15)], values=values, available=30 << 30,
                vram=[24000 << 20, 23000 << 20, 1000 << 20])


def control(i):
    base = tick(1050) if i == 0 else tick(2110) + i * 1000
    t = [base + 10*j for j in range(22)]
    t[0], t[20] = i, 256 << 10
    for j in (4, 9, 10, 14, 15, 18):
        t[j] *= 100
    return t


class PairedCapture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        nvml = str(self.path / "nvml.dll")
        self.plan = dict(mode="cuda-copy-13.3", driver="621.47", gpu=GPU, probe="fixture.exe",
                         cupti="test.dll", inference=False, formal_authorized=False,
                         retries=0, capabilities=dict(wddm=3200, hardware_scheduling_enabled=True),
                         pins={"observer": "a"*64, nvml: "b"*64}, paired=dict(target="first-HtoD", node=4, version=1),
                         wddm=dict(luid=123, physical=0, observer="observer", engines=LAYOUT, nvml=nvml))
        self.armed = ["armed", NONCE, 71, 123, 1, GPU[4:].replace("-", ""),
                      130300, 13030, 0, 10, 12, cuda.SIZE]
        self.records = []
        self.measured = ["measured", NONCE, cuda.SIZE, cuda.payload_hash(NONCE)]
        for i, (a, b, c) in enumerate(((1100, 1550, 2050), (2070, 2074, 2085))):
            k = 1 + 3*i
            self.measured.append([tick(a), gpu(a), tick(a), tick(b), tick(b+1), tick(c+3),
                                  tick(c+4), gpu(c+4), tick(c+4), c+1-a])
            self.records.extend([
                ["api", 119, gpu(a+1), gpu(a+2), 71, 80, k, 0],
                ["api", 277+i*2, gpu(b), gpu(b+1), 71, 80, k+1, 0],
                ["api", 119, gpu(c), gpu(c+1), 71, 80, k+2, 0],
                ["event", k, 10, 12, 40+k, 0, gpu(a+3), 20+k],
                ["event", k+2, 10, 12, 42+k, 0, gpu(c+2), 22+k],
                ["copy", i+1, 2+i, 3-i, 1, cuda.SIZE, gpu(b+5), gpu(b+10), 0,
                 10, 12, k+1, 8, 2, 0, 0, 1, 0]])
        self.measured.extend([[1, 1, 0, 0, 78], self.records])
        self.events = [[110, tick(140), 1, 0x10de, 123]]
        types = {"3d": 1, "copy": 6, "videodecode": 2, "videoencode": 3}
        self.events.extend([250, tick(150), 1, i, types.get(kind, 0)] for i, kind in enumerate(LAYOUT))
        for pid, ctx in ((71, 20), (90, 30)):
            self.events.extend([[27, tick(820), ctx+1, 1, pid], [30, tick(830), ctx, ctx+1, 4],
                                [433, tick(840), ctx, ctx+2, ctx+3, ctx+4],
                                [422, tick(850), ctx+5, ctx, ctx+6]])
        self.events.extend([[450, tick(1552), 26, 42], [451, tick(1563), 26, 42]])
        for pid, ctx in ((71, 20), (90, 30)):
            self.events.extend([[423, tick(2700), ctx+5, ctx, ctx+6],
                                [31, tick(2800), ctx, ctx+1, 4], [28, tick(2900), ctx+1, 1, pid]])
        # This log is delivered after both contexts retire.
        self.states = [[0, gpu(1050), 34, 1], [0, gpu(1051), 34, 0],
                       [0, gpu(1553.5), 24, 1], [0, gpu(1561.5), 24, 0],
                       [0, gpu(2110), 34, 1], [0, gpu(2111), 34, 0]]
        self.extra = [[24, 178, tick(1550.5), 26, 0, 50, 42], [26, 180, tick(1564), 26, 0, 50, 0]]
        self.samples = [sample(t, i) for i, t in enumerate(range(200, 3800, 250))]
        self.burst = [anchor(t) for t in range(1549, 1580)]
        self.gates = [["left", NONCE, 71, tick(1104)], ["sent", NONCE, 71, tick(1550), tick(1551)],
                      ["ready", NONCE, 71, tick(1580), tick(1581), 0],
                      ["normal", NONCE, 71, tick(2091), tick(2092), 12, 0, 0]]
        self.windows = dict(meta=[90, wall(0), 123, 0x10de, 0x2684, 1, 3, 1, 10**9, pair.HZ,
                                  tick(1040), tick(2350), 2049], rows=[control(i) for i in range(2049)])
        self.cleanup = dict(active_after_wait=[], exit_code=0, forced=False, process_handle_closed=True,
                            pipes_closed=True, output_bytes=0, release_ms=105, elapsed_ms=100)
        self.smi = dict(before_mib=23000, minimum_free_mib=22000, after_mib=23000,
                        samples=[[1, 22000, [71]], [2, 23000, []]], count=1, reasons=[],
                        sampler=w.sampler_binding(self.plan, 90, wall(0)), owned_release=True, release_ms=110)
        self.loss = 0

    def replay(self, tamper=False):
        def write(name, data):
            rows = data if name.endswith(".jsonl") else [data]
            path = self.path / name
            path.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
            return w.digest(path)

        def mark(t, event, **values):
            return dict(event=event, nonce=NONCE, qpc=tick(t), utc=wall(t), **values)

        pin = write("plan.json", self.plan)
        command = ["fixture.exe", NONCE]
        owner = dict(plan=pin, output=str(self.path), phase="cuda-copy-13.3", owner_pid=90,
                     capabilities=dict(wddm=3200, hardware_scheduling_enabled=True),
                     driver="621.47", available_before=30 << 30, before_mib=23000, timeout_seconds=45)
        binding = write("owner.json", owner)
        job = write("job.json", dict(owner, members=[MEMBER], events=["released"], cleanup=self.cleanup,
                                     memory_limit=20 << 30, peak_job_bytes=1 << 30, command=command))
        smi = write("smi.json", self.smi)
        n = len(self.events)+1
        end = ["end", tick(120), tick(3850), tick(3900), wall(3900), *([0]*10), n, n+len(self.states), 2, 1]
        trace = write("dxg.jsonl", [["start", NONCE, 57, tick(110), wall(110), pair.HZ], *self.events,
                      [432, tick(3600), 1, 4, 0, tick(900), gpu(900), tick(2600), gpu(2600), len(self.states)],
                      *self.states, end])
        write("supplement.jsonl", [["start", NONCE, 57, tick(105), pair.KEYWORDS], *self.extra,
              ["end", tick(3910), *end[15:17], len(self.extra), 0, self.loss]])
        write("isolation.json", dict(identity=[binding, NONCE, 71, BIRTH, 123, 0, pair.HZ],
                                     gates=self.gates, burst=self.burst, windows=self.windows))
        marks = [mark(100, "start", binding=binding, counter=w.TIMER, gpu=GPU, luid=123, physical=0,
                      observer="a"*64, hz=pair.HZ, parent=90, born=wall(0)),
                 mark(130, "ready", pid=57, origin=tick(120)), mark(650, "launch", plan=pin, command=command),
                 mark(750, "assigned", member=MEMBER, born=BIRTH),
                 mark(1000, "copy_start", armed=write("armed.json", self.armed), cupti="test.dll"),
                 mark(2410, "copy_stop", measured=write("measured.json", self.measured)),
                 mark(3050, "cleanup", job=job, smi=smi), mark(3100, "released"),
                 mark(4000, "end", exit=0, errors=[], count=len(self.samples), trace=trace)]
        write("counters.jsonl", sorted(marks + self.samples, key=lambda row: row.get("qpc", row.get("q0"))))
        seal = write("seal.json", dict(plan=pin, files={name: w.digest(self.path/name) for name in pair.FILES}))
        if tamper:
            (self.path / "isolation.json").write_bytes(b"{}")
        return pair.verify(self.path, self.path / "plan.json", pin, seal)

    def test_late_switch_on_retired_lifetime_and_delayed_packet(self):
        result = self.replay()
        self.assertEqual(result["os_context"], 24)
        self.assertEqual(result["packet"]["serial"], 42)
        self.assertGreater(result["packet"]["issued"] * 100, self.records[1][3])
        self.assertEqual(result["independent"]["gpu_ticks"], [gpu(1553.5), gpu(1561.5)])
        self.assertEqual(result["delta_100ns"], 50000)
        self.assertIn("foreign scheduler execution", result["dxg_reasons"])
        self.assertFalse(result["timing_valid"])

    def reject_changes(self, changes):
        for label, obj, key, new in changes:
            with self.subTest(label=label):
                original, obj[key] = obj[key], new
                try:
                    with self.assertRaises(ValueError):
                        self.replay()
                finally:
                    obj[key] = original

    def test_no_execution_credit_for_packets_counters_or_parent_queries(self):
        self.reject_changes([
            ("only D3D12", self.__dict__, "states", self.states[:2] + self.states[4:]),
            ("extra start", self.__dict__, "states", [*self.states, self.states[2]]),
            ("running twice", self.states[3], 3, 1),
            ("preempted early", self.states[3], 1, gpu(1559)),
            ("not running", self.states[2], 3, 3),
            ("foreign start", self.states[2], 2, 34),
            ("incomplete bookend", self.__dict__, "states", self.states[:-2]),
            ("wrong adapter", self.armed, 3, 124),
            ("reused context", self.__dict__, "events", [*self.events, [433, tick(3000), 20, 41, 42, 24]]),
            ("missing retirement", self.__dict__, "events", [e for e in self.events if e[:1]+e[2:3] != [28, 21]]),
            ("wrong sentinel PID", self.windows["meta"], 0, 71),
        ])

    def test_only_issuing_api_can_bind_the_submission(self):
        self.reject_changes([
            ("not in call", self.extra[0], 2, tick(1551.5)),
            ("fence", self.extra[0], 6, 43),
            ("sequence", self.extra[1], 5, 49),
            ("other parent", self.extra[0], 3, 36),
            ("duplicate", self.__dict__, "extra", [self.extra[0], *self.extra]),
            ("loss", self.__dict__, "loss", 1),
            ("intersecting marker", self.__dict__, "events", [
                *self.events[:25], [450, tick(1556), 26, 43], [451, tick(1562), 26, 43], *self.events[25:]]),
            ("early completion", self.extra[1], 2, tick(1562)),
            ("missing packet", self.__dict__, "events", [e for e in self.events if e[0] != 451]),
        ])

    def test_same_lifetime_positive_delta_clean_drain_and_release_required(self):
        readings = [s["values"][1] for s in self.samples if len(s["values"]) == 2]
        for row in readings:
            row[3][4][1][2] = 0
        with self.assertRaisesRegex(ValueError, "delta"):
            self.replay()
        for row in readings[4:]:
            row[3][4][1][2] = 50000
        self.assertEqual(self.replay()["delta_100ns"], 50000)
        self.reject_changes([
            ("positive only at download", readings[4][3][4][1], 2, 0),
            ("recycled PID", readings[4], 2, BIRTH+1),
            ("late packet", self.gates[2], 4, tick(2049)),
            ("stale gate", self.gates[0], 1, "earlier"),
            ("query not ready", self.gates[2], 5, 600),
            ("late delivery", self.gates[3], 5, 11),
            ("dropped activity", self.measured[6], 2, 1),
            ("wrong stream", self.records[5], 10, 13),
            ("readback mismatch", self.measured, 3, "0"*64),
            ("forced release", self.cleanup, "forced", True),
            ("still active", self.cleanup, "active_after_wait", [71]),
            ("late release", self.cleanup, "release_ms", 15001),
            ("invalid cleanup clock", self.cleanup, "elapsed_ms", 106),
            ("unseen worker", self.smi["samples"][0], 2, []),
            ("sampling gap", self.smi["samples"][1], 0, 7),
            ("changed driver", self.smi["sampler"], "driver", "other"),
            ("missing reserve", self.smi["samples"][0], 1, 2047),
            ("HAGS off", self.plan["capabilities"], "hardware_scheduling_enabled", False),
            ("other WDDM", self.plan["capabilities"], "wddm", 3100),
        ])
        with self.assertRaisesRegex(ValueError, "changed capture file"):
            self.replay(tamper=True)

    def test_clock_uncertainty_cannot_be_rounded_away(self):
        self.reject_changes([
            ("wide start", self.__dict__, "burst", self.burst[:5]+self.burst[7:]),
            ("wide end", self.__dict__, "burst", self.burst[:11]+self.burst[14:]),
            ("only broad calibration", self.__dict__, "burst", []),
            ("cut short", self.__dict__, "burst", self.burst[:-1]),
            ("wrong node", self.burst[2], 0, 3),
            ("frequency change", self.burst[2], 4, 10**8),
            ("jump", self.burst[2], 3, gpu(1551.001)),
            ("CPU outside bracket", self.burst[2], 2, tick(1551)+2),
            ("unbracketed start", self.states[2], 1, gpu(1548)),
            ("permitted clock error crosses copy start", self.states[2], 1, gpu(1555)),
        ])
