import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import eval_packet
import verify_hybrid as check


class HybridProof(unittest.TestCase):
    def setUp(self):
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        self.root = Path(files.name)
        for module in (eval_packet, check):
            scope = patch.object(module, "VOCAB", 4)
            scope.start()
            self.addCleanup(scope.stop)
        self.raw = struct.pack("<4f", 1, 4, 2, 3)
        for device in ("cpu", "cuda"):
            data = {
                "prompt_token_ids": [0, 1], "max_new_tokens": 1, "context_limit": 32,
                "generated_token_ids": [1], "stop_token": None, "stop_reason": "max_new_tokens",
                "forwarded_positions": 2, "text": "é", "reset_verified": True, "device": device,
                "gguf_q4_k_m": True, "persisted_q8_shared_down": False, "packed_shared_down_matmuls": 0,
                "logits_sha256": [check.sha256(self.raw)],
                "prefill_ms": 6, "decode_step_ms": [],
                "gguf_profile": {
                    "warm_replay": {"reset_ms": 0, "prefill_ms": 4, "decode_step_ms": []},
                    "packed_expert_reads": {"prefill_bytes": 4096, "decode_bytes": 0},
                    "memory_plan": {"max_chunk_tokens": 5},
                },
            }
            if device == "cuda":
                first = dict(hashes=1, convolutions=1, q8_heads=1, q6_heads=0, shared_projections=120,
                             resident_packed_bytes=674037760, upload_bytes=676020520, download_bytes=3035400)
                total = {k: 2 * x for k, x in first.items()}
                total.update(resident_packed_bytes=674037760, upload_bytes=678003280)
                data["cuda"] = dict(first=first, total=total)
            job = dict(child_exit_code=0, runner_exit_code=0, cleanup_verified=True, timed_out=False,
                       cleanup_forced=False, job_processes=dict(active_after_wait=[]),
                       limits=dict(job_memory_bytes=check.CAP), peak_job_memory_bytes=400,
                       command_executable=device + ".exe")
            (self.root / (device + ".f32")).write_bytes(self.raw)
            (self.root / (device + ".log")).write_text(json.dumps(data))
            (self.root / (device + ".job.json")).write_text(json.dumps(job))

    def verify(self, **options):
        return check.check_pair(self.root / "cpu", self.root / "cuda", "q4", 32, 1, {1: "é".encode()},
                                **options)

    def test_projection_pair_distinguishes_archived_and_decision_only_runs(self):
        self.verify()
        with self.assertRaisesRegex(ValueError, "missing output projection"):
            self.verify(require_output_projection=True)
        for device in ("cpu", "cuda"):
            path = self.root / (device + ".log")
            data = json.loads(path.read_text())
            data["gguf_profile"]["output_projection"] = dict(
                calls=1, rows=1, input_bytes=8192, output_bytes=993280)
            if device == "cuda":
                for phase, passes in (("first", 1), ("total", 2)):
                    data["cuda"][phase]["upload_bytes"] -= 8192 * passes
                    data["cuda"][phase]["download_bytes"] -= 993280 * passes
            path.write_text(json.dumps(data))
            if device == "cpu":
                with self.assertRaisesRegex(ValueError, "incomplete pair"):
                    self.verify()
        counts = self.verify(require_output_projection=True)["output_projection"]
        self.assertEqual((counts["cpu"]["rows"], counts["cuda"]["rows"]), (1, 1))
        for device in ("cpu", "cuda"):
            path = self.root / (device + ".log")
            original = path.read_text()
            data = json.loads(original)
            correct = data["gguf_profile"]["output_projection"]
            for bad in (None, {}, dict(correct, calls=True), dict(correct, rows=3 - correct["rows"]),
                        dict(correct, input_bytes=-1), dict(correct, output_bytes=993280.0),
                        dict(correct, output_bytes=0)):
                with self.subTest(device=device, bad=bad), self.assertRaisesRegex(ValueError, "output projection"):
                    data["gguf_profile"]["output_projection"] = bad
                    path.write_text(json.dumps(data))
                    self.verify()
            path.write_text(original)

    def test_projection_counts_terminal_decision_and_rejects_full_prefill(self):
        data = json.loads((self.root / "cpu.log").read_text())
        data.update(prompt_token_ids=[0] * 480, logits_sha256=["digest"] * 32, decode_step_ms=[0] * 31,
                    generated_token_ids=[1] * 31, text="é" * 31, stop_token=min(eval_packet.STOP_IDS),
                    stop_reason="eos")
        report = data["gguf_profile"]
        report["warm_replay"]["decode_step_ms"] = [0] * 31
        report["packed_expert_reads"]["decode_bytes"] = 4096
        for calls, rows in ((32, 32), (31, 31), (127, 511)):
            report["output_projection"] = dict(calls=calls, rows=rows, input_bytes=8192 * rows,
                                               output_bytes=993280 * rows)
            if rows == 32:
                check.check_backend(data, "cpu", "q4", {1: "é".encode()})
            else:
                with self.assertRaisesRegex(ValueError, "output projection"):
                    check.check_backend(data, "cpu", "q4", {1: "é".encode()})

    def test_cache_stays_cpu_only_and_all_hit_decode_requires_consistent_bytes(self):
        path = self.root / "cpu.log"
        data = json.loads(path.read_text())
        profile = data["gguf_profile"]
        # One request per top-eight expert across forty layers.
        size = 320 * 1769472
        profile["packed_expert_reads"]["prefill_bytes"] = size
        cache = profile["expert_cache"] = dict(hits=0, misses=320, evictions=0, resident_bytes=size, hit_bytes=0)
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "cache off"):
            self.verify()
        data["logits_sha256"] *= 2
        data["decode_step_ms"] = [0]
        profile["warm_replay"]["decode_step_ms"] = [0]
        cache.update(hits=320, hit_bytes=size)
        check.check_measurements(data, "cpu")
        with self.assertRaises(ValueError):
            check.check_measurements(data, "cuda")
        for change in (dict(hits=319, hit_bytes=size - 1769472), dict(hit_bytes=0), dict(misses=True),
                       dict(misses=321), dict(resident_bytes=size * 2), dict(evictions=1)):
            with self.subTest(change=change), patch.dict(cache, change), self.assertRaises(ValueError):
                check.check_measurements(data, "cpu")

    def test_pair_requires_dispatch_text_and_reset(self):
        self.assertEqual(self.verify()["generated"], 1)
        path = self.root / "cuda.log"
        original = path.read_text()
        for field, value in (("device", "cpu"), ("reset_verified", False), ("text", "x"),
                             ("prompt_token_ids", [False, 1]), ("generated_token_ids", [True])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps({**json.loads(original), field: value}))
                self.verify()
        for field in ("q8_heads", "shared_projections", "convolutions", "hashes",
                      "upload_bytes", "download_bytes", "resident_packed_bytes"):
            data = json.loads(original)
            data["cuda"]["total"][field] = 0
            path.write_text(json.dumps(data))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify()
        data = json.loads(original)
        del data["cuda"]["total"]["download_bytes"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "total download_bytes"):
            self.verify()

    def test_gsq_head_and_payloads_for_480_plus_32(self):
        self.assertEqual(check.expected_dispatch("gsq", 511, 127), dict(
            hashes=127, convolutions=127, shared_projections=15240, q8_heads=0, q6_heads=127,
            resident_packed_bytes=550871040, upload_bytes=1002690268, download_bytes=775543672))

    def test_decision_heads_and_transfers_are_independent_of_decoder_chunks(self):
        data = json.loads((self.root / "cuda.log").read_text())
        data.update(prompt_token_ids=[0] * 480, logits_sha256=["digest"] * 32,
                    decode_step_ms=[0] * 31, generated_token_ids=[1] * 32, text="é" * 32)
        profile = data["gguf_profile"]
        profile["warm_replay"]["decode_step_ms"] = [0] * 31
        profile["packed_expert_reads"]["decode_bytes"] = 4096
        profile["output_projection"] = dict(calls=32, rows=32, input_bytes=262144, output_bytes=31784960)
        for mode, packed, first, total in (("q4", 674037760, 1121933020, 1569828280),
                                            ("gsq", 550871040, 998766300, 1446661560)):
            data.update(gguf_q4_k_m=mode == "q4", gguf_gsq_rco=mode == "gsq")
            for phase, runs, upload in (("first", 1, first), ("total", 2, total)):
                data["cuda"][phase] = dict(
                    hashes=127 * runs, convolutions=127 * runs, shared_projections=15240 * runs,
                    q8_heads=32 * runs if mode == "q4" else 0, q6_heads=32 * runs if mode == "gsq" else 0,
                    resident_packed_bytes=packed, upload_bytes=upload, download_bytes=299762552 * runs)
            check.check_backend(data, "cuda", mode, {1: "é".encode()})
            for phase, runs in (("first", 1), ("total", 2)):
                counters = data["cuda"][phase]
                for key, bad in (("q8_heads" if mode == "q4" else "q6_heads", 127 * runs),
                                 ("shared_projections", 32 * 120 * runs), ("hashes", 32 * runs),
                                 ("convolutions", 32 * runs), ("download_bytes", 775543672 * runs),
                                 ("upload_bytes", counters["upload_bytes"] + 4 * 8192 * runs)):
                    with self.subTest(mode=mode, phase=phase, key=key), patch.dict(counters, {key: bad}):
                        with self.assertRaisesRegex(ValueError, f"{phase} {key}"):
                            check.check_backend(data, "cuda", mode, {1: "é".encode()})

    def test_shared_uploads_require_both_phases_and_real_byte_savings(self):
        path = self.root / "cuda.log"
        data = json.loads(path.read_text())
        self.verify()
        with self.assertRaisesRegex(ValueError, "missing shared gate/up"):
            self.verify(require_shared_gate_up=True)
        for phase, passes in (("first", 1), ("total", 2)):
            data["cuda"][phase]["shared_gate_up_uploads"] = 40 * passes
            data["cuda"][phase]["upload_bytes"] -= 2 * 2048 * 40 * 4 * passes
        path.write_text(json.dumps(data))
        self.assertEqual(self.verify(require_shared_gate_up=True)["cuda"]["shared_gate_up_uploads"], 40)

        for phase, field in (("first", "upload_bytes"), ("total", "shared_gate_up_uploads")):
            counters = data["cuda"][phase]
            with patch.dict(counters, {field: counters[field] + 1}):
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, f"{phase} {field}"):
                    self.verify(require_shared_gate_up=True)
        del data["cuda"]["total"]["shared_gate_up_uploads"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "incomplete shared gate/up"):
            self.verify()

    def test_shared_upload_targets_for_480_plus_32(self):
        for profile, first, total in (("q4", 954488540, 1234939320), ("gsq", 831321820, 1111772600)):
            for runs, expected in ((1, first), (2, total)):
                optimized = check.expected_dispatch(profile, 511 * runs, 127 * runs,
                                                    decisions=32 * runs, shared_gate_up=True)
                old = check.expected_dispatch(profile, 511 * runs, 127 * runs, decisions=32 * runs)
                self.assertEqual(optimized["upload_bytes"], expected)
                self.assertEqual(optimized["shared_gate_up_uploads"], 5080 * runs)
                self.assertEqual(old["upload_bytes"] - optimized["upload_bytes"], 167444480 * runs)
                self.assertEqual(optimized["download_bytes"], old["download_bytes"])
                self.assertEqual(optimized["shared_projections"], old["shared_projections"])

    def test_requires_complete_first_and_reset_measurements(self):
        for device in ("cpu", "cuda"):
            path = self.root / (device + ".log")
            original = path.read_text()
            for parent, key, bad in (
                ("profile", "warm_replay", False),
                ("profile", "warm_replay", {}),
                ("warm", "reset_ms", True),
                ("warm", "prefill_ms", -1),
                ("warm", "decode_step_ms", [0]),
                ("first", "prefill_ms", False),
                ("first", "decode_step_ms", None),
                ("reads", "prefill_bytes", 0),
                ("reads", "prefill_bytes", 4097),
                ("reads", "decode_bytes", False),
                ("reads", "decode_bytes", 1),
            ):
                with self.subTest(device=device, field=key, value=bad):
                    data = json.loads(original)
                    profile = data["gguf_profile"]
                    fields = {"first": data, "warm": profile["warm_replay"],
                              "profile": profile, "reads": profile["packed_expert_reads"]}
                    fields[parent][key] = bad
                    path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        self.verify()
            path.write_text(original)
        self.assertEqual(self.verify()["generated"], 1)

    def test_cached_decisions_require_reads_and_one_time_per_step(self):
        data = json.loads((self.root / "cpu.log").read_text())
        data["logits_sha256"].append(data["logits_sha256"][0])
        data["decode_step_ms"] = [0]
        profile = data["gguf_profile"]
        profile["warm_replay"]["decode_step_ms"] = [2]
        profile["packed_expert_reads"]["decode_bytes"] = 2048

        check.check_measurements(data, "cpu")
        for target in (data, profile["warm_replay"]):
            for bad in ([], [True], [-1], [1.5]):
                with self.subTest(bad=bad), patch.dict(target, decode_step_ms=bad):
                    with self.assertRaises(ValueError):
                        check.check_measurements(data, "cpu")
        profile["packed_expert_reads"]["decode_bytes"] = 0
        with self.assertRaises(ValueError):
            check.check_measurements(data, "cpu")

    def test_refuses_short_rows_and_different_logits_with_unchanged_argmax(self):
        path = self.root / "cuda.log"
        for raw in (self.raw[:-1], struct.pack("<4f", 1, 4, 2, 2)):
            (self.root / "cuda.f32").write_bytes(raw)
            data = json.loads(path.read_text())
            data["logits_sha256"] = [check.sha256(raw)]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.verify()
