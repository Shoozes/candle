"""Controls for the Qwen4 GPU-resident JSONL comparison."""

import json
import contextlib
import copy
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import struct
import unittest

import resident_experts as check


def fixture():
    ids = [9] * 63
    case = {"n": 63, "ids": check.sha256(struct.pack("<63I", *ids)),
            "expected": "UNKNOWN", "sources": 2, "split": "dev"}
    cpu = {
        "device": "cpu", "prompt_token_ids": ids, "generated_token_ids": [18, 4],
        "forwarded_positions": 65, "stop_token": 248046, "stop_reason": "eos",
        "text": "UNKNOWN", "logits_sha256": ["a" * 64, "b" * 64, "c" * 64],
        "context_limit": 6144, "max_new_tokens": 32,
        "document": {"sources": 2, "included_source_ids": [1, 2], "cited_source_ids": [],
                     "citations_outside_prompt": [], "full_prompt_tokens": 63, "retrieved": False},
        "metadata_ms": 1, "shard_authentication_ms": 12, "prefill_ms": 123,
        "decode_step_ms": [23, 17], "gguf_profile": {"startup_read_bytes": 99},
    }
    row = copy.deepcopy(cpu)
    row.update(device="cuda", gguf_gsq_rco=True, gguf_q4_k_m=False, reset_verified=True,
               long_context={"kv_storage": "f32", "payload_limit_bytes": 8 * 1024 ** 3,
                             "prompt_tokens": 63, "time_to_first_token_ms": 136,
                             "prefill_tokens_per_second": 63_000 / 123,
                             "decode_tokens_per_second": 50.0})
    row["gguf_profile"].update(
        memory_plan={"max_chunk_tokens": 64}, output_projection={"rows": 3, "calls": 3},
        packed_expert_reads={"prefill_bytes": 0, "decode_bytes": 0},
        warm_replay={"reset_ms": 0, "prefill_ms": 124, "decode_step_ms": [16, 17]})
    return case, cpu, row


def phase(n):
    return dict({k: n * v for k, v in check.work(63, 2).items()}, resident_packed_bytes=13_805_625_344,
                resident_scalar_bytes=163_840_000, resident_routed_bytes=12_108_955_648,
                resident_grid_bytes=33_792, resident_dense_bytes=946_405_376,
                streamed_batches=0, streamed_weight_bytes=0,
                upload_bytes=13_969_499_136 + n * 10_000_000, download_bytes=n * 2_000_000)


class TimingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "log"
        self.log.write_text(json.dumps(fixture()[2]))
        self.base = "a" * 40
        self.trees = {"baseline": "b" * 40, "candidate": "c" * 40}
        self.builds = {}
        for role, tree in self.trees.items():
            path = Path(temp.name) / (role + ".exe")
            path.write_bytes(role.encode())
            self.builds[role] = dict(base=self.base, tree=tree, exe=str(path),
                                     exe_sha256=check.sha256(path.read_bytes()), settings_sha256="f" * 64)
        self.job = dict(limits={"job_memory_bytes": 20 << 30}, owner_pid=1, assigned_child_pid=2, command_executable="candidate.exe",
                        cleanup_verified=True, cleanup_forced=False, child_exit_code=0,
                        runner_exit_code=0, job_processes={"active_after_wait": []})
        self.launch = Mock()
        self.samples = [(23000, {8}), (9000, {8, 3}), (9100, {8, 3}), (22990, {8})]

    def screen(self, role="candidate"):
        process = Mock(pid=1, returncode=0)
        process.poll.side_effect = [None, None, 0]
        self.launch.return_value = contextlib.nullcontext(process)
        return check.timed_run(self.base, self.trees, self.builds, role, "GPU-test",
                               self.launch, lambda: self.job, self.log, Mock(side_effect=self.samples),
                               lambda pid, exe: [(2, 3)], desktop_pids={8})

    def test_clean_pair(self):
        result = self.screen()
        self.assertTrue(result["timing_valid"], result)
        self.launch.assert_called_once_with(Path(self.builds["candidate"]["exe"]).resolve(), "GPU-test")

    def test_wrong_source_settings_or_substitution_blocks_launch(self):
        for key, bad in (("base", "0" * 40), ("tree", "1" * 40), ("settings_sha256", "0" * 64)):
            with self.subTest(key=key), patch.dict(self.builds["baseline"], {key: bad}):
                with self.assertRaises(ValueError):
                    self.screen()
        Path(self.builds["candidate"]["exe"]).write_bytes(b"other")
        with self.assertRaises(ValueError):
            self.screen()
        self.launch.assert_not_called()

    def test_late_contention_and_missing_evidence(self):
        for bad in ((100, {8, 3}), (9000, {8, 3, 4}), OSError()):
            self.samples[2] = bad
            self.assertFalse(self.screen()["timing_valid"])

    def test_unknown_process_blocks_admission(self):
        self.samples[0] = (23000, {8, 99})
        with self.assertRaises(ValueError):
            self.screen()
        self.launch.assert_not_called()

    def test_timing_refusal_preserves_numerical_grade(self):
        _, _, row = fixture()
        with patch.dict(self.job, command_executable="baseline.exe"):
            control = self.screen("baseline")
        faster = dict(row, prefill_ms=row["prefill_ms"] - 1)
        self.log.write_text(json.dumps(faster))
        trial = self.screen()
        self.assertTrue(check.prefill_win(control, trial, row, faster))
        with self.assertRaisesRegex(ValueError, "unbound capture"):
            check.prefill_win(control, trial, row, dict(faster, prefill_ms=1))
        self.samples[1] = (140, {3, 31924})
        noisy = self.screen()
        with self.assertRaisesRegex(ValueError, "invalid timing"):
            check.prefill_win(control, noisy, row, faster)
        case, cpu, capture = fixture()
        check.check_request(case, cpu, capture)

    def test_job_and_release(self):
        for key, value in (("runner_exit_code", 125), ("cleanup_forced", True),
                           ("assigned_child_pid", 4), ("owner_pid", 7)):
            with patch.dict(self.job, {key: value}):
                self.assertFalse(self.screen()["timing_valid"])
        self.samples[-1] = (14000, {8})
        self.assertFalse(self.screen()["timing_valid"])


class ResidentTests(unittest.TestCase):
    def test_capture_boundaries(self):
        # Native stdout is JSONL. A merged Windows Job log also has one final report line.
        records = b'{"a":1}\r\n  {"b":2}\n'
        trailer = b'[edge] bounded job report: D:/test run/job.json\r\n'
        for suffix in (b"", trailer):
            self.assertEqual(check.captures(records + suffix), [{"a": 1}, {"b": 2}])
        for extra in (b"\n", b"unexpected\n", b"[]\n", b"  {", b'{"a":1,"a":2}', trailer + trailer,
                      trailer + records, b'[edge] bounded job report: \n'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                check.captures(records + extra)

    def test_exact_and_failures(self):
        case, cpu, row = fixture()
        counts = check.check_request(case, cpu, row)
        # A 63-row tail, a sealed replacement, then one new row.
        self.assertEqual(counts["kv_upload_bytes"], (63 + 64 + 1) * 10 * 4096)
        self.assertEqual(counts["routed_batches"], 120)
        self.assertEqual(counts["routed_selections"], 65 * 40 * 8)
        for key, value in [
            ("prompt_token_ids", [9] * 62), ("reset_verified", False), ("stop_token", 1),
            ("logits_sha256", ["a" * 64] * 3), ("text", "4 [S1]"), ("document.retrieved", True),
            ("document.included_source_ids", [2]), ("document.cited_source_ids", [1]),
            ("gguf_profile.packed_expert_reads.decode_bytes", 1), ("long_context.kv_storage", "f16"),
            ("gguf_profile.warm_replay.prefill_ms", -1), ("gguf_profile.warm_replay.reset_ms", False),
            ("gguf_profile.warm_replay.decode_step_ms", [17, -1]), ("decode_step_ms", [True, 0]),
            ("long_context.prompt_tokens", 62), ("long_context.time_to_first_token_ms", 135),
            ("long_context.prefill_tokens_per_second", 1), ("long_context.decode_tokens_per_second", 51),
            ("prompt_cache", {"reused_tokens": 32}), ("document.requested_format", "cited_integer"),
        ]:
            candidate = copy.deepcopy(row)
            parent = candidate
            *keys, last = key.split(".")
            for name in keys:
                parent = parent[name]
            parent[last] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                check.check_request(case, cpu, candidate)

    def test_replay_and_residency(self):
        counts = check.work(63, 2)

        row = {"cuda": {"before": phase(0), "first": phase(1), "total": phase(2)}}
        previous = check.check_dispatch(row, None, counts)
        later = {"cuda": {"before": phase(2), "first": phase(3), "total": phase(4)}}
        check.check_dispatch(later, previous, counts)
        for stage, field in [("before", "routed_selections"), ("first", "resident_routed_bytes"),
                             ("first", "upload_bytes"), ("total", "download_bytes"),
                             ("first", "qsa_batches"), ("total", "recurrent_scans"),
                             ("total", "routed_selections")]:
            bad = copy.deepcopy(later)
            bad["cuda"][stage][field] -= 1
            with self.subTest(stage=stage, field=field), self.assertRaises(ValueError):
                check.check_dispatch(bad, previous, counts)

        for stage in ("before", "first", "total"):
            for key in ("streamed_batches", "streamed_weight_bytes"):
                for value in (None, 1, False):
                    bad = copy.deepcopy(row)
                    if value is None:
                        del bad["cuda"][stage][key]
                    else:
                        bad["cuda"][stage][key] = value
                    with self.subTest(stage=stage, key=key, value=value), self.assertRaises(ValueError):
                        check.check_dispatch(bad, None, counts)

    def test_one_load_requires_one_fully_resident_plan(self):
        case, cpu, sample = fixture()
        refs = [(str(i), case, cpu, {}) for i in range(12)]
        rows = []
        for i in range(12):
            row = copy.deepcopy(sample)
            if i:
                row["shard_authentication_ms"] = 0
                row["long_context"]["time_to_first_token_ms"] = 124
            row.update(request_index=i, cuda={"before": phase(2 * i), "first": phase(2 * i + 1),
                                              "total": phase(2 * i + 2)})
            rows.append(row)
        self.assertEqual(check.grade(refs, rows)["decisions"], 36)
        for row in rows:
            row.update(device_request="auto", placement={
                "routed_layers": 40, "total_routed_layers": 40, "routed_bytes": 12_108_989_440,
                "streamed_layers": 0, "stream_bytes": 0, "budget_bytes": 20 << 30})
        self.assertEqual(check.grade(refs, rows)["exact"], 12)
        for key in rows[0]["placement"]:
            bad = copy.deepcopy(rows)
            for item in bad if key != "budget_bytes" else bad[-1:]:
                item["placement"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.grade(refs, bad)
        # Removing all new counters must not turn a fresh run into historical evidence.
        for row in rows:
            for snapshot in row["cuda"].values():
                del snapshot["streamed_batches"], snapshot["streamed_weight_bytes"]
            del row["placement"]["streamed_layers"], row["placement"]["stream_bytes"]
        with self.assertRaises(ValueError):
            check.grade(refs, rows)


if __name__ == "__main__":
    unittest.main()
