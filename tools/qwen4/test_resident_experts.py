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

    def test_same_binary_requires_distinct_reviewed_arms(self):
        with self.assertRaisesRegex(ValueError, "one pinned binary"):
            check.build_pair(self.base, self.trees, self.builds, "fusion")
        self.builds["baseline"] = self.builds["candidate"].copy()
        self.trees["baseline"] = self.trees["candidate"]
        with self.assertRaisesRegex(ValueError, "identical trees"):
            check.build_pair(self.base, self.trees, self.builds)
        with self.assertRaises(ValueError):
            check.build_pair(self.base, self.trees, self.builds, "unknown")
        check.build_pair(self.base, self.trees, self.builds, "fusion")
        row = fixture()[2]
        faster = dict(row, prefill_ms=100)
        arms = [dict(role=role, timing_valid=True, reasons=[], gpu="GPU-test",
                     experiment="fusion", packet="1" * 64, build=build,
                     row_hashes=[check.row_hash(record)],
                     flags=check.resident_flags("fusion", role))
                for (role, build), record in zip(self.builds.items(), [row, faster])]
        self.assertEqual(arms[0]["flags"], ["--device", "cuda", "--gguf-resident-experts"])
        self.assertEqual(arms[1]["flags"], arms[0]["flags"] + ["--gguf-fused-residual"])
        self.assertTrue(check.prefill_win(*arms, row, faster))
        for change in [dict(packet="2" * 64), dict(flags=arms[0]["flags"]),
                       dict(experiment=None), dict(build=dict(arms[1]["build"], exe="other"))]:
            with patch.dict(arms[1], change), self.assertRaises(ValueError):
                check.prefill_win(*arms, row, faster)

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

    def test_windows_launcher_keeps_numerical_results_on_timing_refusal(self):
        root = self.log.parent
        directory = root / "bench"
        case, cpu, row = fixture()
        refs = [("test", case, cpu, {"prompt": "test"})] * 12
        worker = Mock(pid=1, returncode=0)
        worker.poll.return_value = 0

        def start(args, stdout, stderr, env):
            self.assertEqual(args[15], self.builds["candidate"]["exe"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-test")
            self.assertEqual(args[args.index("--job-memory-bytes") + 1], str(20 << 30))
            self.assertIn("--verify-reset", args)
            self.assertNotIn("--gguf-reuse-prefix", args)
            stdout.write((json.dumps(row).encode() + b"\n") * 12)
            Path(args[13]).write_text(json.dumps(self.job))
            return contextlib.nullcontext(worker)

        def guard(base, trees, builds, role, gpu, launch, report, log, **kwargs):
            with launch(Path(builds[role]["exe"]), gpu):
                pass
            self.assertEqual(report(), self.job)
            return dict(timing_valid=False, reasons=["concurrent GPU process"])

        with patch.object(check, "sha256", side_effect=[
            "6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9",
            "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315", "packet"
        ]), patch.object(check, "reference", return_value=refs), \
                patch.object(check, "timed_run", side_effect=guard), \
                patch.object(check.subprocess, "Popen", side_effect=start), \
                patch.object(check, "grade", return_value=dict(
                    exact=12, decisions=91, cases=[dict(native_ms=100)], prefill_speedup=2)), \
                patch.dict("sys.modules", {"psutil": Mock()}):
            import psutil
            psutil.Process.return_value.create_time.return_value = 1
            with self.assertRaisesRegex(ValueError, "timing rejected"):
                check.windows_run(self.base, self.trees, self.builds, "candidate", "GPU-test",
                                  [], self.log, directory, root, root, self.log, root)
        self.assertEqual(json.loads((directory / "numerical.json").read_text()),
                         dict(exact=12, decisions=91, cases=[{}]))
        self.assertFalse((directory / "performance.json").exists())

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

    def test_device_routing_requires_all_layers_on_both_passes(self):
        case, cpu, row = fixture()
        row["cuda"] = {"before": phase(0), "first": phase(1), "total": phase(2)}
        flags = check.resident_flags("routing", "candidate")
        counts = check.check_request(case, cpu, row, flags=flags)
        self.assertEqual(counts["gpu_routing_batches"], 120)
        with self.assertRaises(ValueError):
            check.check_dispatch(row, None, counts)
        for stats in row["cuda"].values():
            stats["gpu_routing_batches"] = stats["routed_batches"]
        check.check_dispatch(row, None, counts)
        with self.assertRaises(ValueError):
            check.check_dispatch(row, None, check.check_request(case, cpu, row))
        row["cuda"]["total"]["gpu_routing_batches"] -= 1
        with self.assertRaises(ValueError):
            check.check_dispatch(row, None, counts)

    def test_joined_experts_require_one_combined_result_per_layer(self):
        case, cpu, row = fixture()
        flags = check.resident_flags("iq", "candidate")
        row["cuda"] = {"before": phase(0), "first": phase(1), "total": phase(2)}
        for stats in row["cuda"].values():
            stats["joined_expert_batches"] = stats["routed_batches"]
            stats["gpu_routing_batches"] = stats["routed_batches"]
            stats["batched_iq_projections"] = stats["routed_batches"]
            stats["shared_gate_up_uploads"] = 0
        counts = check.check_request(case, cpu, row, flags=flags)
        self.assertEqual(counts["joined_expert_batches"], 120)
        self.assertEqual(counts["shared_gate_up_uploads"], 0)
        check.check_dispatch(row, None, counts)
        row["cuda"]["total"]["joined_expert_batches"] -= 1
        with self.assertRaises(ValueError):
            check.check_dispatch(row, None, counts)

    def test_resident_mixed_reuse_and_ple_compact_payload(self):
        case, cpu, row = fixture()
        flags = check.resident_flags("iq", "candidate") + ["--gguf-fused-residual"]
        row["cuda"] = {"before": phase(0), "first": phase(1), "total": phase(2)}
        for scale, stats in enumerate(row["cuda"].values()):
            stats.update(gpu_routing_batches=120 * scale, batched_iq_projections=120 * scale,
                         joined_expert_batches=120 * scale, shared_gate_up_uploads=0,
                         fused_residual_batches=80 * scale, mixed_reuse_batches=40 * scale,
                         mixed_reuse_bytes=40 * 63 * 2048 * 4 * scale,
                         mixed_repair_upload_bytes=16 * scale,
                         ple_bf16_convolutions=3 * scale)
        counts = check.check_request(case, cpu, row, flags=flags)
        self.assertEqual(counts["mixed_reuse_batches"], 40)
        self.assertEqual(counts["ple_bf16_convolutions"], 3)
        check.check_dispatch(row, None, counts)
        for field in ("mixed_reuse_batches", "ple_bf16_convolutions", "mixed_repair_upload_bytes"):
            with self.subTest(field=field):
                corrupt = copy.deepcopy(row)
                corrupt["cuda"]["total"][field] -= 1
                with self.assertRaises(ValueError):
                    check.check_dispatch(corrupt, None, counts)

    def test_resident_ple_requires_bf16_weights_and_one_embedding_upload(self):
        case, cpu, row = fixture()
        flags = check.resident_flags("iq", "candidate") + ["--gguf-fused-residual"]
        row["cuda"] = {"before": phase(0), "first": phase(1), "total": phase(2)}
        for scale, stats in enumerate(row["cuda"].values()):
            stats.update(gpu_routing_batches=120 * scale, batched_iq_projections=120 * scale,
                         ple_projection_batches=3 * scale, ple_embedding_upload_bytes=65 * 2048 * 4 * scale)
            stats["resident_scalar_bytes"] += 41_943_040
            stats["resident_dense_bytes"] += 41_943_040
            stats["upload_bytes"] += 41_943_040
            stats["dense_projections"] += 6 * scale
        counts = check.check_request(case, cpu, row, flags=flags)
        check.check_dispatch(row, None, counts)
        for field in ("resident_packed_bytes", "resident_scalar_bytes", "resident_dense_bytes",
                      "dense_projections", "ple_projection_batches", "ple_embedding_upload_bytes"):
            with self.subTest(field=field):
                invalid = copy.deepcopy(row)
                invalid["cuda"]["first"][field] -= 1
                with self.assertRaises(ValueError):
                    check.check_dispatch(invalid, None, counts)
        del row["cuda"]["before"]["ple_projection_batches"]
        with self.assertRaisesRegex(ValueError, "incomplete PLE"):
            check.check_request(case, cpu, row, flags=flags)

    def test_attention_reuse_requires_gdn_and_qsa_counts(self):
        case, cpu, row = fixture()
        flags = check.resident_flags("iq", "candidate") + ["--gguf-fused-residual"]
        row["cuda"] = {"before": phase(0), "first": phase(1), "total": phase(2)}
        for scale, stats in enumerate(row["cuda"].values()):
            stats.update(gpu_routing_batches=120 * scale, batched_iq_projections=120 * scale,
                         joined_expert_batches=120 * scale, shared_gate_up_uploads=0,
                         fused_residual_batches=80 * scale, mixed_reuse_batches=40 * scale,
                         mixed_reuse_bytes=40 * 63 * 2048 * 4 * scale,
                         mixed_repair_upload_bytes=24 * scale, ple_bf16_convolutions=3 * scale,
                         gdn_mixed_reuse_batches=30 * scale,
                         gdn_mixed_reuse_bytes=30 * 63 * 2048 * 4 * scale,
                         qsa_input_reuse_projections=120 * scale,
                         qsa_input_reuse_bytes=40 * 65 * 2048 * 4 * scale,
                         qsa_input_staged_batches=20 * scale,
                         qsa_input_staged_bytes=10 * 2 * 2048 * 4 * scale,
                         qsa_grouped_readbacks=30 * scale,
                         qsa_gate_overlap_batches=30 * scale,
                         qsa_resident_output_batches=30 * scale,
                         qsa_context_readback_avoided_bytes=10 * 65 * 4096 * 4 * scale,
                         gdn_resident_output_batches=90 * scale,
                         gdn_status_merged_batches=90 * scale,
                         gdn_scan_readback_avoided_bytes=30 * 65 * 4096 * 4 * scale,
                         gdn_norm_upload_bytes=90 * 128 * 4 * scale,
                         parallel_sparse_repair_records=512 * scale)
        counts = check.check_request(case, cpu, row, flags=flags)
        check.check_dispatch(row, None, counts)
        for field in ("gdn_mixed_reuse_batches", "qsa_input_reuse_projections", "qsa_input_staged_bytes",
                      "qsa_grouped_readbacks", "qsa_gate_overlap_batches",
                      "qsa_resident_output_batches", "qsa_context_readback_avoided_bytes",
                      "gdn_resident_output_batches", "gdn_status_merged_batches",
                      "gdn_scan_readback_avoided_bytes", "gdn_norm_upload_bytes",
                      "parallel_sparse_repair_records"):
            with self.subTest(field=field):
                invalid = copy.deepcopy(row)
                invalid["cuda"]["total"][field] -= 1
                with self.assertRaises(ValueError):
                    check.check_dispatch(invalid, None, counts)

    def test_chunking_counts_attention_pages_and_skips_short_iq_tails(self):
        case, cpu, row = fixture()
        flags = check.resident_flags("chunk128", "candidate")
        with self.assertRaisesRegex(ValueError, "wrong chunk"):
            check.check_request(case, cpu, row, flags=flags)
        row["gguf_profile"]["memory_plan"]["max_chunk_tokens"] = 128
        for n, tiles in [(128, 1), (135, 1), (136, 2), (256, 2), (5048, 40)]:
            ids = [1] * n
            cpu["prompt_token_ids"] = row["prompt_token_ids"] = ids
            cpu["forwarded_positions"] = row["forwarded_positions"] = n + 2
            case.update(n=n, ids=check.sha256(struct.pack(f"<{n}I", *ids)))
            row["document"]["full_prompt_tokens"] = n
            row["long_context"].update(prompt_tokens=n, prefill_tokens_per_second=n * 1000 / 123)
            counts = check.check_request(case, cpu, row, flags=flags)
            self.assertEqual(counts["batched_iq_projections"], tiles * 120)
            self.assertEqual(counts["hashes"], (n + 127) // 128 + 2)
            self.assertEqual(counts["kv_upload_bytes"], check.work(n, 2)["kv_upload_bytes"])
        with self.assertRaises(ValueError):
            check.work(5048, 15, 96)
        candidate = check.resident_flags("combined1024", "candidate")
        self.assertEqual(candidate, check.resident_flags("fusion1024", "candidate"))
        self.assertEqual(candidate[:-1], check.resident_flags("iq1024", "candidate"))
        self.assertNotIn("--gguf-batched-iq", check.resident_flags("iq1024", "baseline"))
        self.assertEqual(check.resident_flags("combined1024", "baseline"),
                         check.resident_flags("routing", "baseline"))
        with self.assertRaises(ValueError):
            check.check_request(case, cpu, row, flags=candidate)
        row["gguf_profile"]["memory_plan"]["max_chunk_tokens"] = 1024
        row["cuda"] = {"before": {"fused_residual_batches": 0}}
        counts = check.check_request(case, cpu, row, flags=candidate)
        self.assertEqual(counts["fused_residual_batches"], 5 * 80)
        without = check.check_request(case, cpu, row, flags=candidate[:-1])
        self.assertEqual(without["fused_residual_batches"], 0)
        self.assertEqual((counts["gpu_routing_batches"], counts["batched_iq_projections"]),
                         (7 * 40, 5 * 120))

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

    def test_q8_grades_answers_separately_from_exact_replay(self):
        case, cpu, sample = fixture()
        refs = [(str(i), case, cpu, {}) for i in range(12)]
        cpu["gguf_profile"].update(expert_cache={}, memory_plan={"committed_cache_bytes": 862767112})
        rows = []
        for i in range(12):
            row = copy.deepcopy(sample)
            row["long_context"]["kv_storage"] = "q8_0"
            row["logits_sha256"][0] = "d" * 64
            plan = row["gguf_profile"]["memory_plan"]
            plan.update(committed_cache_bytes=141084680, fixed_weight_bytes=1914106368,
                        tentative_cache_bytes=79439880, peak_workspace_bytes=549502976)
            plan["required_bytes"] = sum(v for k, v in plan.items() if k.endswith("_bytes"))
            if i:
                row["shard_authentication_ms"] = 0
                row["long_context"]["time_to_first_token_ms"] = 124
            row.update(request_index=i, cuda={"before": phase(2 * i), "first": phase(2 * i + 1),
                                              "total": phase(2 * i + 2)})
            for counts in row["cuda"].values():
                counts["kv_upload_bytes"] = counts["kv_upload_bytes"] // 128 * 34
            rows.append(row)
        result = check.grade_q8(refs, rows)
        self.assertEqual((result["score"], result["same_tokens"], result["same_logits"]), (12, 12, 24))
        with self.assertRaises(ValueError):
            check.grade(refs, rows)
        for change in ("reset_verified", "plan", "hash", "upload", "reload"):
            bad = copy.deepcopy(rows)
            if change == "plan":
                bad[0]["gguf_profile"]["memory_plan"]["committed_cache_bytes"] += 1
            elif change == "upload":
                bad[0]["cuda"]["total"]["kv_upload_bytes"] += 1
            elif change == "hash":
                bad[0]["logits_sha256"][0] = "fake"
            elif change == "reload":
                bad[1]["shard_authentication_ms"] = 1
                bad[1]["long_context"]["time_to_first_token_ms"] += 1
            else:
                bad[0][change] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                check.grade_q8(refs, bad)
        rows[0]["document"]["cited_source_ids"] = [1]
        rows[1]["text"] = "wrong"
        rows[2]["generated_token_ids"][0] = 8
        result = check.grade_q8(refs, rows)
        self.assertEqual((result["score"], result["same_tokens"]), (10, 11))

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
