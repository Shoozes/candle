import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import eval_packet as grade


def write_json(path, value):
    raw = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(raw)
    return grade.sha256(raw)


class EvalPacketTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        vocabulary = patch.object(grade, "VOCAB", 4)
        vocabulary.start()
        self.addCleanup(vocabulary.stop)
        self.small_job = 1024

    def packet(self, split, ids):
        cases = [
            {"id": name, "prompt": name, "prompt_utf8_sha256": grade.sha256(name.encode()),
             "prompt_positions": 1, "max_new_tokens": 2, "expected": "blue", "rule": "word"}
            for name in ids
        ]
        split_digest = write_json(self.root / f"{split}.json", cases)
        other_split = "holdout" if split == "calibration" else "calibration"
        self.packet_path = self.root / "packet.json"
        digest = write_json(self.packet_path, {
            "schema": "candle.qwen4.compression-eval.v1",
            "assets": {"model_revision": "test", "vocab_sha256": "test"},
            "teacher": {"total_context_positions": 32, "job_bytes": self.small_job},
            "splits": {
                split: {"path": f"{split}.json", "sha256": split_digest, "ids": ids},
                other_split: {"path": f"{other_split}.json", "sha256": "missing", "ids": ["isolated"]},
            },
        })
        write_json(self.root / f"{split}-prompt-ids.json", {
            "packet_sha256": digest, "split_sha256": split_digest,
            "tokenizer": {"vocabulary_size": 4, "model_revision": "test", "vocabulary_sha256": "test"},
            "ids": {name: [0] for name in ids},
        })
        return digest

    def capture(self, folder, name, text=" Blue. ", decisions=(1, 2), teacher=True):
        folder.mkdir(exist_ok=True)
        stem = folder / name
        rows = [struct.pack("<4f", *(float(i == token) for i in range(4))) for token in decisions]
        (stem.with_suffix(".f32")).write_bytes(b"".join(rows))
        capture = {
            "prompt_token_ids": [0], "context_limit": 32, "max_new_tokens": 2,
            "generated_token_ids": list(decisions), "forwarded_positions": 2,
            "stop_token": None, "stop_reason": "max_new_tokens", "text": text,
            "gguf_q4_k_m": not teacher, "persisted_q8_shared_down": False,
            "packed_shared_down_matmuls": 0, "logits_sha256": [grade.sha256(row) for row in rows],
        }
        # Native capture JSON is one line followed by the runner's terminal log.
        log = stem.with_suffix(".log")
        log.write_text(json.dumps(capture) + "\nJob complete\n", encoding="utf-8")
        write_json(stem.with_suffix(".job.json"), {
            "child_exit_code": 0, "runner_exit_code": 0, "cleanup_verified": True,
            "cleanup_forced": False, "timed_out": False,
            "job_processes": {"active_after_wait": []},
            "limits": {"job_memory_bytes": self.small_job},
            "peak_job_memory_bytes": 10,
        })

    def test_calibration_never_opens_holdout(self):
        digest = self.packet("calibration", ["cal-color"])
        self.capture(self.root / "calibration", "cal-color")
        receipt = grade.evaluate(self.packet_path, digest, "calibration")
        self.assertEqual(receipt["correct"], 1)
        self.assertFalse((self.root / "holdout.json").exists())
        with self.assertRaisesRegex(ValueError, "packet digest differs"):
            grade.evaluate(self.packet_path, "wrong", "calibration")

    def test_holdout_protects_teacher_correct_cases_and_common_histories(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names)
        for name in names:
            self.capture(self.root / "holdout", name)
        candidate = self.root / "candidate"
        self.capture(candidate, names[0], text="red", decisions=(3, 2), teacher=False)
        self.capture(candidate, names[1], teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        with self.assertRaisesRegex(ValueError, "teacher captures differ"):
            grade.evaluate(self.packet_path, digest, "holdout", candidate, "wrong")
        result = grade.evaluate(self.packet_path, digest, "holdout", candidate, teacher_digest)
        self.assertFalse(result["holdout_pass"])
        self.assertEqual(result["regressions"], [names[0]])
        self.assertEqual(len(result["cases"][names[0]]["common_history"]), 1)
        self.assertEqual(len(result["cases"][names[1]]["common_history"]), 2)
        self.capture(candidate, names[0], teacher=False)
        corrected = grade.evaluate(self.packet_path, digest, "holdout", candidate, teacher_digest)
        self.assertTrue(corrected["holdout_pass"])
        self.assertEqual(corrected["candidate_profile"], {"format": "q4_k_m"})

    def test_capture_refuses_changed_logit_bytes(self):
        digest = self.packet("calibration", ["cal-color"])
        folder = self.root / "calibration"
        self.capture(folder, "cal-color")
        logits = folder / "cal-color.f32"
        data = logits.read_bytes()
        logits.write_bytes(bytes([1]) + data[1:])
        with self.assertRaisesRegex(ValueError, "logits digest differs"):
            grade.evaluate(self.packet_path, digest, "calibration")

    def test_teacher_seal_is_checked_before_opening_candidate_captures(self):
        names = ["cal-one", "cal-two"]
        digest = self.packet("calibration", names)
        folder = self.root / "calibration"
        for name in names:
            self.capture(folder, name)
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        missing = self.root / "missing-candidate"

        with self.assertRaisesRegex(ValueError, "teacher captures differ"):
            grade.evaluate(self.packet_path, digest, "calibration", missing, "wrong")
        self.capture(folder, names[-1], text="red")
        with self.assertRaisesRegex(ValueError, "teacher captures differ"):
            grade.evaluate(self.packet_path, digest, "calibration", missing, teacher_digest)

    def test_candidate_requires_one_packed_mode_with_consistent_dispatches(self):
        digest = self.packet("calibration", ["cal-color"])
        self.capture(self.root / "calibration", "cal-color")
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        packed = self.root / "candidate"
        self.capture(packed, "cal-color")
        path = packed / "cal-color.log"
        template = json.loads(path.read_text().splitlines()[0])
        for gguf, persisted, dispatches, admitted in [
            (False, False, 0, False),
            (True, False, 0, True),
            (True, False, 1, False),
            (False, True, 2, True),
            (False, True, 0, False),
            (True, True, 2, False),
        ]:
            with self.subTest(gguf=gguf, persisted=persisted, dispatches=dispatches):
                capture = dict(template, gguf_q4_k_m=gguf, persisted_q8_shared_down=persisted,
                               packed_shared_down_matmuls=dispatches)
                path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
                if admitted:
                    result = grade.evaluate(self.packet_path, digest, "calibration", packed, teacher_digest)
                    self.assertEqual(result["candidate_correct"], 1)
                    expected = {"format": "q4_k_m"} if gguf else {
                        "format": "persisted_q8", "layer_bytes": None,
                    }
                    self.assertEqual(result["candidate_profile"], expected)
                else:
                    with self.assertRaisesRegex(ValueError, "candidate capture is not a qualified packed mode"):
                        grade.evaluate(self.packet_path, digest, "calibration", packed, teacher_digest)

    def test_holdout_rejects_mixed_packed_profiles(self):
        names = ["held-first", "held-second"]
        digest = self.packet("holdout", names)
        candidate = self.root / "candidate"
        logs = []
        for name in names:
            self.capture(self.root / "holdout", name)
            self.capture(candidate, name, teacher=False)
            path = candidate / f"{name}.log"
            logs.append((path, json.loads(path.read_text().splitlines()[0])))
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        legacy = {"gguf_q4_k_m": False, "persisted_q8_shared_down": True,
                  "packed_shared_down_matmuls": 2}
        one_layer = {**legacy, "persisted_q8_layer_bytes": {"39": 1_114_112}}
        two_layers = {**one_layer, "packed_shared_down_matmuls": 4,
                      "persisted_q8_layer_bytes": {"38": 1_114_112, "39": 1_114_112}}

        for first, second in (({}, one_layer), (one_layer, {}), (one_layer, two_layers),
                              (legacy, one_layer), (two_layers, two_layers)):
            with self.subTest(first=first, second=second):
                for (path, capture), profile in zip(logs, (first, second), strict=True):
                    path.write_text(json.dumps({**capture, **profile}) + "\n", encoding="utf-8")
                if first == second:
                    verdict = grade.evaluate(self.packet_path, digest, "holdout", candidate, teacher_digest)
                    self.assertTrue(verdict["holdout_pass"])
                    self.assertEqual(verdict["candidate_profile"], {
                        "format": "persisted_q8", "layer_bytes": two_layers["persisted_q8_layer_bytes"],
                    })
                else:
                    with self.assertRaisesRegex(ValueError, "held-second: candidate profile differs within holdout"):
                        grade.evaluate(self.packet_path, digest, "holdout", candidate, teacher_digest)

    def test_q8_declared_layers_must_match_native_dispatches(self):
        digest = self.packet("calibration", ["cal-color"])
        self.capture(self.root / "calibration", "cal-color")
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        candidate = self.root / "candidate"
        self.capture(candidate, "cal-color", teacher=False)
        path = candidate / "cal-color.log"
        capture = json.loads(path.read_text().splitlines()[0])
        capture.update(gguf_q4_k_m=False, persisted_q8_shared_down=True,
                       packed_shared_down_matmuls=2,
                       persisted_q8_layer_bytes={"38": 1_114_112, "39": 1_114_112})
        path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "packed dispatch count differs"):
            grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest)

    def test_legacy_single_layer_q8_predates_the_gguf_flag(self):
        digest = self.packet("calibration", ["cal-color"])
        self.capture(self.root / "calibration", "cal-color")
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        candidate = self.root / "candidate"
        self.capture(candidate, "cal-color", teacher=False)
        path = candidate / "cal-color.log"
        capture = json.loads(path.read_text().splitlines()[0])
        del capture["gguf_q4_k_m"]
        capture.update(persisted_q8_shared_down=True, packed_shared_down_matmuls=2)
        path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
        verdict = grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest)
        self.assertEqual(verdict["candidate_profile"], {"format": "persisted_q8", "layer_bytes": None})
        capture["persisted_q8_layer_bytes"] = {"39": 1_114_112}
        path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "candidate capture is not a qualified packed mode"):
            grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest)


if __name__ == "__main__":
    unittest.main()
