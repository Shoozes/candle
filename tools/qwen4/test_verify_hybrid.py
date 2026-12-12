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
                "gguf_profile": {"warm_replay": {"prefill_ms": 4}, "memory_plan": {"max_chunk_tokens": 5}},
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

    def verify(self):
        return check.check_pair(self.root / "cpu", self.root / "cuda", "q4", 32, 1, {1: "é".encode()})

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

    def test_gsq_head_and_payloads_for_480_plus_32(self):
        self.assertEqual(check.expected_dispatch("gsq", 511, 127), dict(
            hashes=127, convolutions=127, shared_projections=15240, q8_heads=0, q6_heads=127,
            resident_packed_bytes=550871040, upload_bytes=1002690268, download_bytes=775543672))

    def test_refuses_short_rows_and_different_logits_with_unchanged_argmax(self):
        path = self.root / "cuda.log"
        for raw in (self.raw[:-1], struct.pack("<4f", 1, 4, 2, 2)):
            (self.root / "cuda.f32").write_bytes(raw)
            data = json.loads(path.read_text())
            data["logits_sha256"] = [check.sha256(raw)]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.verify()
