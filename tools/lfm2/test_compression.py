import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.lfm2 import compression, output_contract, preservation, qad350, w3_study


class ByteTokens:
    def apply_chat_template(self, message, **kwargs):
        return {"input_ids": self.encode(message[0]["content"], False)}

    def encode(self, text, add_special_tokens):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens):
        return bytes(ids).decode()


class Qad350ConversionTests(unittest.TestCase):
    def test_payload_comparison_uses_release_layout_and_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            released, candidate = root / "released.gguf", root / "candidate.gguf"
            released.write_bytes(b"headabcd  ef")
            candidate.write_bytes(b"header12efabcd")
            left = {"tensors": {"a": {"dtype": "Q4_0", "shape": [2, 1], "nbytes": 4, "absolute_offset": 10},
                                "b": {"dtype": "F32", "shape": [1], "nbytes": 2, "absolute_offset": 8}}}
            right = {"tensors": {"a": {**left["tensors"]["a"], "absolute_offset": 4},
                                 "b": {**left["tensors"]["b"], "absolute_offset": 10}}}
            tensors, digest = qad350.compare_payloads(candidate, released, left, right)
            self.assertTrue(all(row["matches_release"] for row in tensors.values()))
            self.assertEqual(digest, hashlib.sha256(released.read_bytes()).hexdigest())
            candidate.write_bytes(b"header12efabCd")
            tensors, digest = qad350.compare_payloads(candidate, released, left, right)
            self.assertFalse(tensors["a"]["matches_release"])
            self.assertTrue(tensors["b"]["matches_release"])
            self.assertNotEqual(digest, hashlib.sha256(released.read_bytes()).hexdigest())


class W3StudyTests(unittest.TestCase):
    def test_reused_lane_requires_frozen_binary_and_reference(self):
        root = Path("study")
        dense = {"config.json": {"path": "dense/config.json"}, "model.safetensors": {"path": "dense/model.safetensors"}}
        environment = {"interpreter": {"sha256": "python"}, "modeling_source": {"sha256": "reference"}}
        freeze = {"dense": dense, "packed": {"path": "w3.ptq1"}, "case": {"path": "case.json"},
                  "study": {"path": "study.json"}, "reference": environment, "candle": {"sha256": "selected"}}
        with patch.object(w3_study, "checked_job", return_value=({"mode": "safetensors"}, {"executable_sha256": "stale"})):
            with self.assertRaisesRegex(ValueError, "another mode or executable"):
                w3_study.read_lane(root, freeze, "bf16")
        report = {"mode": "transformers-ptq1-w3", "dense": dense, "packed": freeze["packed"],
                  "reference": environment, "case": preservation.expected_case(), "reset_exact": True}
        job = {"executable_sha256": "python"}
        with patch.object(w3_study, "checked_job", return_value=(report, job)):
            self.assertEqual(w3_study.read_lane(root, freeze, "reference"), (report, job))
        report = {**report, "reference": {**environment, "modeling_source": {"sha256": "stale"}}}
        with patch.object(w3_study, "checked_job", return_value=(report, job)):
            with self.assertRaisesRegex(ValueError, "reference report differs"):
                w3_study.read_lane(root, freeze, "reference")

    def test_decode_rates_use_actual_cached_steps(self):
        cases = [("x", "test", "prompt", "1"), ("y", "test", "prompt", "2")]
        study = {"max_new_tokens": 4, "cases": [
            {"id": name, "prompt_ids": [1, 2], "target_ids": [ord(gold), compression.EOS]}
            for name, _, _, gold in cases
        ]}
        report = {"load_seconds": 1, "cases": [
            {"id": "x", "generated_ids": [ord("1"), compression.EOS], "prompt_tokens": 2,
             "target_nll": [0.25, 0.5], "forced_top_ids": [ord("1"), compression.EOS],
             "prefill_seconds": 0.5, "decode_seconds": 0.25},
            {"id": "y", "generated_ids": [compression.EOS], "prompt_tokens": 2,
             "target_nll": [0.5, 0.75], "forced_top_ids": [ord("2"), compression.EOS],
             "prefill_seconds": 0.5, "decode_seconds": 0},
        ]}
        with patch.object(w3_study, "CASES", cases):
            scored = w3_study.score_study(ByteTokens(), study, report)
        self.assertEqual(scored["prompt_tokens"], 4)
        self.assertEqual(scored["decode_steps"], 1)
        self.assertEqual(scored["decode_steps_per_second"], 4)
        self.assertEqual(scored["mean_target_nll"], 0.5)


class PreservationAdmissionTests(unittest.TestCase):
    def check_resealed_inputs(self, root, changed, error):
        dense = root / "dense"
        dense.mkdir()
        for name in preservation.DENSE_METADATA:
            (dense / name).write_bytes(name.encode())
        metadata = {}
        for path in dense.iterdir():
            data = path.read_bytes()
            metadata[path.name] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        weights = dense / "model.safetensors"
        weights.write_bytes(b"wrong weights" if changed == "weights" else b"fixture weights")
        gguf = root / preservation.GGUF_NAME
        gguf.write_bytes(b"not a GGUF")
        case = preservation.expected_case()
        if changed in case:
            case[changed] = [0] if changed == "prompt_ids" else case[changed] + 1
        case_path = root / "case.json"
        preservation.write(case_path, case)
        files = {path.name: preservation.identity(path) for path in dense.iterdir()}
        if changed == "metadata":
            files.pop("tokenizer.json")
        receipt = root / "assets.json"
        preservation.write(receipt, {
            "case": preservation.identity(case_path),
            "dense": {"repo": preservation.DENSE_REPO, "revision": preservation.DENSE, "files": files},
            "gguf": {"repo": preservation.GGUF_REPO, "revision": preservation.GGUF, "file": preservation.identity(gguf)},
        })
        with (patch.object(preservation, "DENSE_METADATA", metadata),
              patch.object(preservation, "DENSE_WEIGHTS_SHA256", hashlib.sha256(b"fixture weights").hexdigest()),
              patch.object(preservation, "owned_report") as job):
            with self.assertRaisesRegex(ValueError, error):
                preservation.compare(case_path, receipt, *(root / "job.json",) * 4)
            job.assert_not_called()

    def test_resealed_wrong_weights_metadata_and_gguf_are_refused(self):
        for changed, error in (("weights", "BF16 weights differ"), ("metadata", "incomplete or extra dense metadata"),
                               ("gguf", "BF16 GGUF bytes differ")):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as directory:
                self.check_resealed_inputs(Path(directory), changed, error)

    def test_resealed_wrong_case_is_refused(self):
        for field in ("prompt_ids", "eos_id", "context", "max_new_tokens"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                self.check_resealed_inputs(Path(directory), field, "case differs from the published baseline")


class CompressionReplayTests(unittest.TestCase):
    def test_paired_grades_expose_swaps_even_with_equal_totals(self):
        teacher = [
            {"id": "stable", "answer_correct": True, "strict_pass": True},
            {"id": "lost", "answer_correct": True, "strict_pass": True},
            {"id": "gained", "answer_correct": False, "strict_pass": False},
            {"id": "miss", "answer_correct": False, "strict_pass": False},
        ]
        candidate = [teacher[0], {**teacher[1], "strict_pass": False},
                     {**teacher[2], "answer_correct": True, "strict_pass": True}, teacher[3]]
        outcomes = compression.paired_outcomes(teacher, candidate)
        self.assertEqual(outcomes["strict_pass"], {
            "both_pass": {"count": 1, "case_ids": ["stable"]},
            "teacher_only": {"count": 1, "case_ids": ["lost"]},
            "candidate_only": {"count": 1, "case_ids": ["gained"]},
            "neither_pass": {"count": 1, "case_ids": ["miss"]},
        })
        self.assertEqual(outcomes["answer_correct"]["both_pass"]["case_ids"], ["stable", "lost"])

    def test_paired_grades_reject_missing_reordered_and_duplicate_cases(self):
        first, second = {"id": "first"}, {"id": "second"}
        for teacher, candidate in (([first, second], [first]), ([first, second], [second, first]),
                                   ([first, first], [first, first])):
            with self.subTest(teacher=teacher, candidate=candidate):
                with self.assertRaisesRegex(ValueError, "paired grade case IDs differ or repeat"):
                    compression.paired_outcomes(teacher, candidate)

    def test_teacher_receipt_cannot_replace_published_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            weights = root / "model.safetensors"
            baseline = root / "baseline.json"
            config.write_bytes(json.dumps({"hidden_size": 1024, "intermediate_size": 2560,
                                           "num_hidden_layers": 14, "vocab_size": 65536}).encode())
            weights.write_bytes(b"different weights")
            config_bytes = config.read_bytes()
            blob = hashlib.sha1(f"blob {len(config_bytes)}\0".encode() + config_bytes).hexdigest()
            compression.write(baseline, {
                "dense": {"repo": preservation.DENSE_REPO, "revision": preservation.DENSE,
                          "files": {path.name: compression.identity(path) for path in (config, weights)}},
            })
            with patch.object(preservation, "DENSE_METADATA", {"config.json": blob}):
                with self.assertRaisesRegex(ValueError, "BF16 weights differ"):
                    compression.check_assets(baseline, root)

    def test_scoring_rejects_changed_gold_before_reading_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chat_template.jinja").write_text("template", encoding="utf-8")
            for name in ("baseline.json", "parity.json"):
                compression.write(root / name, {"passed": True})
            study_path = root / "development.json"
            prior = [["extract", "extract", "Read 17", "17"]]
            compression.write(study_path, compression.make_study(ByteTokens(), "template", prior))
            artifacts = {"q8": {"path": str(root / "q8.gguf")}}
            compression.write(root / "freeze.json", {
                "baseline": compression.identity(root / "baseline.json"), "artifacts": artifacts,
                "splits": {"development": {"study": compression.identity(study_path),
                                           "cases": [["extract", "extract", "Read 17", "99"]]},
                           "final": {}},
            })
            dense = {"config.json": {"path": str(root / "config.json")}}
            with (patch.object(compression, "check_assets", return_value=(dense, artifacts)),
                  patch.object(compression, "tokenizer", return_value=ByteTokens()),
                  patch.object(compression, "checked_job") as checked_job):
                with self.assertRaisesRegex(ValueError, "gold answers differ from frozen study tokens"):
                    compression.summarize(root, root / "parity.json")
                checked_job.assert_not_called()

    def test_sorting_receipt_keys_preserves_the_frozen_tool_token_order(self):
        cases = [["clock", "tool", "Time in Lima?", {"tool": "time", "city": "Lima"}]]
        restored = json.loads(json.dumps(cases, sort_keys=True))
        study = compression.make_study(ByteTokens(), "template", restored)
        target_ids = study["cases"][0]["target_ids"]
        self.assertEqual(target_ids, [*b'{"tool":"time","city":"Lima"}', compression.EOS])

    def test_llama_mismatch_leaves_a_diagnostic_for_native_qualification(self):
        root = Path("replay")
        case = {"eos_id": 7}
        logits = [0.0] * 65536
        candle_steps = [{"top_id": 1, "logits": logits}, {"top_id": 7, "logits": logits}]
        packed = {"case": case, "reset_exact": True, "steps": candle_steps,
                  "embedding_storage": {"shared_with_output": True, "table_bytes": 71303168,
                                        "additional_bytes": 0}}
        dense = {**packed, "embedding_storage": {"additional_bytes": 268435456}}
        llama = {**packed, "libraries": [], "steps": [{"top_id": 2, "logits": logits}, candle_steps[1]]}
        job = {"executable_sha256": "same-candle"}
        freeze = {"artifacts": {"q8": {"path": "q8.gguf"}}}
        with (patch.object(compression, "read", side_effect=lambda p: freeze if p.name == "freeze.json" else case),
              patch.object(compression, "identity", return_value={"sha256": compression.ARTIFACTS["q8"][2]}),
              patch.object(compression, "checked_job", side_effect=[(llama, {}), (packed, job), (dense, job)]),
              patch.object(compression, "write") as output):
            self.assertFalse(compression.parity(root, root / "case.json", native_q8=True))
        output_path, diagnostic = output.call_args.args
        self.assertEqual(output_path, root / "q8-native-parity.json")
        self.assertIsNone(diagnostic["same_file"])
        self.assertEqual(diagnostic["lookup"]["max_abs"], 0.0)
        self.assertEqual(diagnostic["greedy_mismatch"], {"candle_ids": [1, 7], "llama_ids": [2, 7]})


class OutputContractTests(unittest.TestCase):
    def test_labels_score_shape_and_content_independently(self):
        self.assertEqual(output_contract.score("classify", "Billing", "billing"), (False, True))
        self.assertEqual(output_contract.score("classify", "technical", "billing"), (True, False))
        self.assertEqual(output_contract.score("classify", "technical or billing", "billing"), (False, False))
        self.assertEqual(output_contract.score("extract", "The code is **D17**.", "D17"), (False, True))
        self.assertEqual(output_contract.score("abstain", "R21", "UNKNOWN"), (True, False))
        self.assertEqual(output_contract.score("abstain", " UNKNOWN ", "UNKNOWN"), (True, True))

    def test_json_content_can_pass_with_a_format_failure(self):
        gold = {"tool": "time", "city": "Lima"}
        body = '{"tool":"time","city":"Lima"}'
        self.assertEqual(output_contract.score("tool", body, gold), (True, True))
        self.assertEqual(output_contract.score("tool", f"```json\n{body}\n```", gold), (False, True))
        self.assertEqual(output_contract.score("tool", '{\n"tool":"time","city":"Lima"}', gold), (False, True))
        self.assertEqual(output_contract.score("tool", '{"tool":"time","city":"Oslo"}', gold), (True, False))
        self.assertEqual(output_contract.score("tool", '{"tool":"time","city":"Lima","city":"Oslo"}', gold), (False, False))

    def test_prompt_variant_preserves_case_identity_and_answer(self):
        for original, explicit in zip(*output_contract.variants(compression.CASES["development"]).values(), strict=True):
            self.assertEqual((explicit[0], explicit[1], explicit[3]), (original[0], original[1], original[3]))
            self.assertTrue(explicit[2].startswith(original[2] + "\n\nOutput rules\n"))

    def test_negated_and_ambiguous_text_does_not_assert_a_correct_answer(self):
        for task, text, expected in (
            ("classify", "It is not billing.", "billing"),
            ("classify", "billing or technical", "billing"),
            ("extract", "The code is not D17.", "D17"),
            ("extract", "The shelf code is **D17**, or A22.", "D17"),
            ("abstain", "UNKNOWN or R03", "UNKNOWN"),
        ):
            with self.subTest(text=text):
                self.assertEqual(output_contract.score(task, text, expected), (False, False))
                self.assertIsNone(output_contract.normalize(task, text)[0])

    def test_valid_correct_text_at_budget_stop_is_not_strict_success(self):
        ids = list(b"billing")
        for generated, complete in ((ids, False), ([*ids, compression.EOS], True)):
            with self.subTest(complete=complete):
                response, done = compression.decode_study_response(ByteTokens(), generated, len(generated))
                grades = compression.grade(*compression.score_task("class-billing", response, "billing"), done)
                self.assertTrue(grades["format_valid"] and grades["answer_correct"])
                self.assertEqual(grades["strict_pass"], complete)
                self.assertEqual(grades["truncated"], not complete)

    def test_normalization_preserves_values_and_refuses_invalid_payloads(self):
        self.assertEqual(output_contract.normalize("classify", " Billing "), ("billing", "lowercase-label"))
        self.assertEqual(output_contract.normalize("classify", "technical"), ("technical", "unchanged"))
        valid = '{"tool":"time","city":"Oslo"}'
        fenced = '```json\n{"city":"Oslo","tool":"time"}\n```'
        value, action = output_contract.normalize("tool", fenced)
        self.assertEqual((value, action), (valid, "unwrap-json-fence"))
        self.assertEqual(output_contract.score("tool", value, {"tool": "time", "city": "Lima"}), (True, False))
        for malformed in (f"Answer: {valid}", f"{valid}\n{valid}", '{"tool":"time"}',
                          '{"tool":"time","city":1}', '{"tool":"time","city":"Lima","x":"y"}',
                          '{"tool":"time","city":"Lima","city":"Oslo"}', f'```json\n{valid}'):
            with self.subTest(malformed=malformed):
                self.assertIsNone(output_contract.normalize("tool", malformed)[0])
        self.assertEqual(output_contract.normalize("abstain", "R03"), ("R03", "unchanged"))
        self.assertEqual(output_contract.score("abstain", "R03", "UNKNOWN"), (True, False))
        self.assertIsNone(output_contract.normalize("abstain", "The room is **Room 12**.")[0])
