import unittest

from expert_reuse import CAP, LAYERS, LayerFrequency, PackedLRU, checked_peak, distances, validate


class ExpertReuse(unittest.TestCase):
    def test_terminal_requires_real_exits_clean_job_and_exact_cap(self):
        job = dict(peak_job_memory_bytes=CAP, limits={"job_memory_bytes": CAP},
                   child_exit_code=0, runner_exit_code=0, status="completed", bounded=True,
                   cleanup_verified=True, cleanup_forced=False, timed_out=False,
                   job_processes={"active_after_wait": []})
        self.assertEqual(checked_peak(job), CAP)
        for key, value in (("child_exit_code", False), ("runner_exit_code", 125),
                           ("peak_job_memory_bytes", CAP + 1), ("cleanup_verified", False),
                           ("limits", {"job_memory_bytes": CAP + 1}),
                           ("job_processes", {"active_after_wait": [1]})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                checked_peak({**job, key: value})

    def test_frequency_keeps_hot_expert_through_disjoint_scan(self):
        cache = LayerFrequency(LAYERS * 16)
        self.assertEqual(cache.access(0, [1, 2], 8), 0)
        self.assertEqual(cache.access(0, [2], 8), 1)
        self.assertEqual(cache.access(0, [3, 4, 5], 8), 0)
        self.assertEqual(cache.access(0, [2, 3], 8), 2)
        self.assertEqual(cache.access(1, [2, 3], 16), 0)
        self.assertEqual(cache.access(1, [2, 3], 16), 1)
        self.assertEqual(cache.access(2, [2, 3], 24), 0)
        self.assertEqual(cache.access(2, [2, 3], 24), 0)

    def test_repeated_and_disjoint_chunks(self):
        cache = PackedLRU(32)
        for ids, hits in [([1, 2], 0), ([1, 2], 2), ([3, 4], 0), ([1, 2], 0)]:
            self.assertEqual(cache.access(0, ids, 16), hits)
            self.assertEqual(cache.used, 32)

    def test_layer_identity_and_mixed_sizes(self):
        cache = PackedLRU(32)
        self.assertEqual(cache.access(0, [1, 2], 8), 0)
        self.assertEqual(cache.access(1, [1], 24), 0)
        self.assertEqual(cache.used, 32)
        self.assertEqual(cache.access(0, [2], 8), 1)
        self.assertEqual(cache.access(0, [1], 8), 0)
        self.assertEqual(cache.used, 16)

    def test_chunk_looks_up_hits_before_eviction(self):
        cache = PackedLRU(16)
        cache.access(1, [4, 5], 8)
        self.assertEqual(cache.access(1, [3, 4, 5], 8), 2)
        self.assertEqual(cache.used, 16)
        self.assertEqual(PackedLRU(7).access(1, [4, 5], 8), 0)

    def test_distinct_layer_local_rank_before_touch(self):
        stack = []
        self.assertEqual(distances(stack, [2, 3]), [None, None])
        self.assertEqual(distances(stack, [1, 2, 3]), [None, 1, 0])
        self.assertEqual(distances(stack, [3]), [0])
        self.assertEqual(distances(stack, [1]), [2])

    def test_invalid_samples_and_width_drift(self):
        row = dict(layer=0, selected=list(range(8)), bytes=80, io_ns=5, load_ns=7, compute_ns=9)
        widths = {}
        self.assertEqual(validate(row, 0, widths), 10)
        for key, value in (("selected", [0] * 8), ("selected", [True] + list(range(1, 8))),
                           ("layer", 1), ("bytes", 81), ("bytes", 88), ("io_ns", 8),
                           ("compute_ns", 0), ("load_ns", False)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate({**row, key: value}, 0, widths)
        with self.assertRaises(ValueError):
            validate({**row, "selected": list(range(9)), "bytes": 90}, 96 * 40, widths)
