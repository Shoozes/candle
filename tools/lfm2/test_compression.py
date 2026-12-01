import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.lfm2 import compression, output_contract, preservation


class ByteTokens:
    def apply_chat_template(self, message, **kwargs):
        return {"input_ids": self.encode(message[0]["content"], False)}

    def encode(self, text, add_special_tokens):
        return list(text.encode())


class CompressionReplayTests(unittest.TestCase):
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
