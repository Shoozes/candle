"""Calibrated scheduler controls. Includes ring wrap and boundary crossings."""
import unittest

from wddm_clock import ClockSeries
from wddm_timing import _scheduled


class SchedulerClock(unittest.TestCase):
    def setUp(self):
        self.series = ClockSeries(1, 1000)
        for q in range(100, 1201, 100):
            self.add(q)
        self.series.coverage(160, 950)

    def add(self, q, **changes):
        values = dict(index=0, before=q-2, cpu=q, gpu=100*q, hz=100000, after=q+1)
        self.series.add([list((values | changes).values())], q-5, q+5)

    def run_switches(self, *switches):
        observed, reasons = [], set()
        records = [(0, gpu, 99, state, 1150) for gpu, state in switches]
        result = _scheduled(records, self.series, 160, 950, {99: (52117, 17, 0)},
                            lambda pair, kind: observed.append((pair, kind)), reasons)
        return result, observed, reasons

    def test_order_and_bracket_without_extrapolation(self):
        self.assertEqual(self.series.bounds(0, 100), (0, 101))
        self.assertEqual(self.series.bounds(0, 20100), (198, 301))
        self.assertEqual(self.series.bounds(0, 30000), (298, 301))
        self.assertEqual(self.series.bounds(0, 130000), (1198, None))
        self.series.check_pair(0, 10, 1000, 20, 2000, 800)
        self.series.check_pair(0, 150, 15000, 550, 55000, 800)
        for args in [(1, 10, 1000, 20, 2000, 800), (0, 350, 12500, 550, 55000, 800),
                     (0, 20, 2000, 10, 3000, 800), (0, 10, 2000, 20, 1000, 800)]:
            with self.assertRaises(ValueError):
                self.series.check_pair(*args)

    def test_missing_edges_gap_replay_jump_and_node_change(self):
        for edges in [(100, 900), (200, 1200), (400, 300)]:
            with self.assertRaises(ValueError):
                self.series.coverage(*edges)
        for q, changes in [(1200, {}), (1700, {}), (1300, {"cpu": 1297}),
                           (1300, {"gpu": 134000}), (1300, {"index": 1}),
                           (1300, {"hz": 99999}), (1300, {"before": True})]:
            with self.assertRaises(ValueError):
                self.add(q, **changes)

    def test_only_wholly_excluded_history_can_be_ignored(self):
        result, observed, reasons = self.run_switches((2000, 1), (3000, 0), (102000, 1), (106000, 0))
        self.assertFalse(observed or reasons)
        self.assertEqual(result["before"], 2)
        for switches in [((5000, 1), (35000, 0)), ((5000, 1), (109000, 0)),
                         ((94000, 1), (106000, 0)), ((60000, 0), (55000, 1)),
                         ((41000, 1), (41000, 0)), ((41000, 0), (41000, 1))]:
            _, observed, reasons = self.run_switches(*switches)
            self.assertEqual(observed, [((52117, 17, 0), "running")])
            self.assertFalse(reasons)

    def test_open_ambiguous_or_future_never_pass(self):
        for records in [((40000, 1),), ((40000, 0),), ((5000, 1),),
                        ((40000, 1), (50000, 1)), ((30000, 1), (30000, 1), (30000, 0))]:
            self.assertTrue(self.run_switches(*records)[2])
        with self.assertRaisesRegex(ValueError, "after delivery"):
            self.run_switches((120000, 1))
