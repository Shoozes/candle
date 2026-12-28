"""Model-free controls for CUDA execution versus WDDM queue delay."""
from copy import deepcopy
import json
import unittest

import cuda_copy as c


class ControlReplay(unittest.TestCase):
    def setUp(self):
        self.result = dict(executions=dict(count=8194, bytes=2164293640))
        self.windows = dict(pdh=dict(samples=23, active=[(71, 0), (82, 4)]),
                            dxg=dict(execution=[[71, 0]]), copy_runs=0, timing_valid=False)
        self.markers = deepcopy(self.result)
        self.saved = json.loads(json.dumps(dict(self.result, windows=self.windows)))

    def test_counter_pairs_round_trip_without_changing_execution_evidence(self):
        c.require_control_replay(self.markers, self.saved, self.result, self.windows)
        self.assertEqual(self.windows["pdh"]["active"], [(71, 0), (82, 4)])
        self.assertEqual(self.saved["windows"]["pdh"]["active"], [[71, 0], [82, 4]])
        self.assertFalse(self.windows["timing_valid"])

    def test_changed_reports_are_refused(self):
        for key, value in (("samples", 24), ("active", [[71, 4], [82, 4]]),
                           ("active", [[82, 4], [71, 0]]), ("active", [[71, 0]])):
            with self.subTest(key=key, value=value):
                saved = deepcopy(self.saved)
                saved["windows"]["pdh"][key] = value
                with self.assertRaisesRegex(ValueError, "raw replay mismatch"):
                    c.require_control_replay(self.markers, saved, self.result, self.windows)
        for key, value in (("dxg", {}), ("copy_runs", False), ("timing_valid", True)):
            with self.subTest(key=key):
                saved = deepcopy(self.saved)
                saved["windows"][key] = value
                with self.assertRaisesRegex(ValueError, "raw replay mismatch"):
                    c.require_control_replay(self.markers, saved, self.result, self.windows)
        self.markers["executions"]["count"] -= 1
        with self.assertRaisesRegex(ValueError, "raw replay mismatch"):
            c.require_control_replay(self.markers, self.saved, self.result, self.windows)


class CopyTiming(unittest.TestCase):
    def setUp(self):
        self.nonce = "3b8ae5131ea742d59f424623c5ddc0c2"
        self.header = dict(nonce=self.nonce, gpu="GPU-11223344-5566-7788-9911-223344556677",
                           hz=10_000_000, physical=0, luid=123)
        self.identity = ["armed", self.nonce, 71, 123, 1, "11223344556677889911223344556677",
                         130300, 13030, 0, 10, 12, c.SIZE]
        self.data = ["measured", self.nonce, c.SIZE, c.payload_hash(self.nonce)]
        self.queues = []
        records = []
        for i in range(2):
            # Distinct process clock, stream events, driver API and transfer bounds.
            t = (i + 1) * 10000
            base = i*3
            self.data.append([t, t*100+100, t+2, t+6, t+8, t+3000, t+3002,
                              (t+3003)*100, t+3004, 0.22])
            records.extend([
                ["api", 119, (t+3)*100, (t+4)*100, 71, 82, base+1, 0],
                ["api", 277+2*i, (t+6)*100, (t+7)*100, 71, 82, base+2, 0],
                ["api", 119, (t+9)*100, (t+10)*100, 71, 82, base+3, 0],
                ["event", base+1, 10, 12, 50+base, 0, (t+100)*100, 20+base],
                ["event", base+3, 10, 12, 51+base, 0, (t+2300)*100, 21+base],
                ["copy", i+1, 2+i, 3-i, 1, c.SIZE, (t+200)*100, (t+2200)*100, 0,
                 10, 12, base+2, 23+i, 2, 0, 0, 1, 0],
            ])
            self.queues.append(dict(node=i+3, parent=61+i, context=21+i, lifetime=11+i, created=9000,
                                    retired=26000, packets=[[5, t+50, t+2500]]))
        self.data.extend([[2, 2, 0, 0, 33], records])

    def read(self):
        return c.transfers(self.identity, self.data, self.header, 71, 9600, 25000)

    def test_distinct_device_intervals(self):
        self.data[-1].reverse()
        up, down = self.read()
        self.assertEqual([up["direction"], down["direction"]], ["HtoD", "DtoH"])
        self.assertEqual([up["duration_ns"], down["duration_ns"]], [200000, 200000])
        self.assertEqual(c.packet_for(up, self.queues)["node"], 3)
        self.assertEqual(c.packet_for(down, self.queues)["node"], 4)

    def test_fresh_process_payload_clocks_and_drain(self):
        for obj, idx, value in [(self.identity, 1, "old"), (self.identity, 2, 72),
                                (self.identity, 3, 122), (self.identity, 4, 2), (self.identity, 6, 1),
                                (self.data, 1, "old"), (self.data, 2, c.SIZE-4), (self.data, 3, "0"*64),
                                (self.data[4], 1, 1001234), (self.data[5], 8, 25001),
                                (self.data[4], 9, 0.10), (self.data[4], 9, float("inf")),
                                (self.data[-2], 0, 3), (self.data[-2], 1, 0),
                                (self.data[-2], 2, 1), (self.data[-2], 3, 1)]:
            with self.subTest(idx=idx, value=value):
                old, obj[idx] = obj[idx], value
                with self.assertRaises(ValueError):
                    self.read()
                obj[idx] = old

    def test_correlated_execution_required(self):
        rows = self.data[-1]
        for row, idx, value in [(1, 4, 9), (1, 7, 3), (2, 6, 1), (3, 6, 0), (4, 1, 5),
                                (5, 1, 2), (5, 3, 2), (5, 4, 0), (5, 5, 4096),
                                (5, 6, 0), (5, 7, 1020000), (5, 7, 1250000), (5, 8, 2),
                                (5, 9, 19), (5, 10, 26), (5, 11, 5), (5, 13, 1), (5, 16, 2)]:
            with self.subTest(row=row, idx=idx, value=value):
                old, rows[row][idx] = rows[row][idx], value
                with self.assertRaises(ValueError):
                    self.read()
                rows[row][idx] = old
        rows.pop()
        with self.assertRaises(ValueError):
            self.read()

    def test_ambiguous_partial_and_open_packets(self):
        up, _ = self.read()
        for other in [[], self.queues*2, [dict(self.queues[0], retired=None)],
                      [dict(self.queues[0], created=10500)], [dict(self.queues[0], retired=12000)]]:
            with self.assertRaises(ValueError):
                c.packet_for(up, other)
        for i, value in [(1, 10201), (2, 12199)]:
            q = deepcopy(self.queues)
            q[0]["packets"][0][i] = value
            with self.assertRaises(ValueError):
                c.packet_for(up, q)

    def test_submission_alone_never_confirms_windows_execution(self):
        rows = [dict(windows=c.packet_for(row, self.queues), counter_active=True) for row in self.read()]
        report = dict(execution=[[71, 3], [71, 4]], reasons=[])
        self.assertTrue(c.windows_confirmed(rows, 71, report))
        self.assertFalse(c.windows_confirmed(rows[:1], 71, report))
        self.assertFalse(c.windows_confirmed(rows, 72, report))
        self.assertFalse(c.windows_confirmed(rows, 71, dict(report, execution=[[71, 3]])))
        unresolved = dict(report, reasons=["hardware execution not time-bound"])
        self.assertFalse(c.windows_confirmed(rows, 71, unresolved))
        rows[1]["counter_active"] = False
        self.assertFalse(c.windows_confirmed(rows, 71, report))

    def test_driver_correlation_does_not_convert_queue_delay_to_execution(self):
        api = self.data[-1]
        for i, queue in enumerate(self.queues):
            t = (i + 1) * 10000
            queue["packets"][0][1] = t+6
            api[2+6*i][2:4] = [(t+220)*100, (t+222)*100]
            queue["packets"].append([6, t+221, t+2501])
        rows = self.read()
        bound = c.correlate_submissions(rows, api, self.queues)
        self.assertEqual([r["serial"] for r in bound], [5, 5])
        self.assertEqual([r["duration_ns"] for r in rows], [200000, 200000])
        with self.assertRaises(ValueError):
            c.packet_for(rows[0], self.queues)
        for serial, opened, closed in [(5, 10221, 12500), (7, 10006, 12500),
                                       (7, 10004, 12500), (7, 10300, 12500)]:
            queues = deepcopy(self.queues)
            queues[0]["packets"].append([serial, opened, closed])
            with self.subTest(serial=serial, opened=opened), self.assertRaises(ValueError):
                c.correlate_submissions(rows, api, queues)
        rows[1]["channel"] = rows[0]["channel"]
        with self.assertRaisesRegex(ValueError, "changed queues"):
            c.correlate_submissions(rows, api, self.queues)

    def test_exported_copy_packet_never_supplies_missing_scheduler_execution(self):
        import wddm_timing as w

        header = dict(self.header, qpc=100, utc=100)
        ready = dict(pid=73, origin=200, qpc=220, utc=220)
        clocks = w.ClockSeries(1, w.TICKS)
        for t in (300, 20000):
            clocks.add([[0, t, t, t*100, w.TICKS*100, t]], t-1, t+1)
        events = [
            ["start", self.nonce, 73, 140, 140, w.TICKS],
            [110, 160, 20, 0x10DE, 123], [250, 180, 20, 0, 6],
            [27, 7500, 3, 20, 71], [30, 8000, 21, 3, 0],
            [422, 9000, 77, 21, 61], [450, 10050, 61, 5], [451, 12500, 61, 5],
            [423, 13000, 77, 21, 61], [31, 14000, 21, 3, 0], [28, 15000, 3, 20, 71],
            ["end", 200, 17100, 17200, 17200, *([0]*10), 10, 10, 7, 1],
        ]

        def observe(packets, runs=None):
            return w.execution(iter(events), header, ready, dict(qpc=18000, utc=18000),
                               ["copy"], 1000, 17000, 71, clocks=clocks, copy_packets=packets, copy_runs=runs)

        packets, runs = [], []
        report = observe(packets, runs)
        self.assertEqual(report, observe(None))
        self.assertEqual(runs, [])
        self.assertIn("hardware execution not time-bound", report["reasons"])
        self.assertEqual([], report["execution"])
        self.assertEqual(c.packet_for(self.read()[0], packets)["parent"], 61)
        with self.assertRaisesRegex(ValueError, "unbound copy observer"):
            observe(packets)

        # A real scheduler pair exports raw ticks for this retired lifetime.
        # Resolving a queue notification must never manufacture this pair.
        clocks = w.ClockSeries(1, w.TICKS)
        for t in (300, 10100, 12400, 20000):
            clocks.add([[0, t, t, t*100, w.TICKS*100, t]], t-1, t+1)
        events.insert(5, [433, 8100, 21, 0, 0, 99])
        events[-1:-1] = [[432, 16000, 20, 0, 0, 10100, 1010000, 12400, 1240000, 2],
                         [0, 1010000, 99, 1], [0, 1240000, 99, 0]]
        events[-1][15:17] = [12, 14]
        packets = []
        report = observe(packets, runs)
        self.assertEqual(report, observe(None))
        self.assertEqual(report["reasons"], [])
        self.assertEqual(runs, [dict(node=0, lifetime=packets[0]["lifetime"],
                                    start_qpc=[10100]*2, end_qpc=[12400]*2,
                                    gpu_ticks=[1010000, 1240000], gpu_hz=10**9)])
