import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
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


class Qad350StudyTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.scratch / "inputs"
        self.root.mkdir()
        self.candle = self.root / "lfm2-preservation.exe"
        self.candle.write_bytes(b"fixture executable")
        dense = self.root / "teacher"
        dense.mkdir()
        for name in ("config.json", "model.safetensors", "chat_template.jinja"):
            (dense / name).write_bytes(b"fixture")
        self.teacher = {"files": {path.name: preservation.identity(path) for path in dense.iterdir()}}
        released = self.root / "released.gguf"
        released.write_bytes(b"fixture QAD")
        self.reference = preservation.identity(released)
        tokens = ByteTokens()
        tokens.eos_token_id = compression.EOS
        tokens.get_vocab = lambda: {str(index): index for index in range(256)}
        header = {"metadata": {
            "tokenizer.chat_template": "fixture", "tokenizer.ggml.eos_token_id": compression.EOS,
            "tokenizer.ggml.tokens": [*tokens.get_vocab(), "[PAD256]"],
            "tokenizer.ggml.token_type": [1] * 256 + [5],
        }}
        self.enterContext(patch.multiple(qad350, TOKENIZER_ENTRIES=256, VOCAB_SIZE=257,
                                         TEMPLATE_SHA=hashlib.sha256(b"fixture").hexdigest()))
        self.enterContext(patch.object(qad350, "admit", return_value=self.teacher))
        self.enterContext(patch.object(qad350, "admit_release", return_value=(self.reference, header)))
        self.enterContext(patch.object(qad350, "tokenizer", return_value=tokens))
        qad350.prepare_study(dense, released, self.root)
        self.study_path = self.root / "study.json"
        self.study = preservation.read(self.study_path)
        self.output = self.root / "comparison.json"

    def write_lane(self, lane, *, jobs=None, change_report=None, **job_fields):
        jobs = self.root if jobs is None else jobs
        rows = []
        for (name, _, _, answer), case in zip(qad350.CASES, self.study["cases"], strict=True):
            generated = [*answer.encode(), compression.EOS]
            if lane == "qad" and name == "350m-delivery":
                generated = [*b"payment", compression.EOS]
            if lane == "qad" and name == "350m-count":
                generated = list(b"4".ljust(self.study["max_new_tokens"]))
            rows.append({"id": name, "generated_ids": generated, "forced_top_ids": case["target_ids"],
                         "target_nll": [0.25 if lane == "bf16" else 0.5] * len(case["target_ids"]),
                         "prompt_tokens": len(case["prompt_ids"]), "prefill_seconds": 0.5,
                         "decode_seconds": (len(generated) - 1) * 0.125})
        report = {"mode": "safetensors" if lane == "bf16" else "gguf",
                  "embedding_storage": {"bytes": 32}, "load_seconds": 1, "cases": rows}
        if change_report:
            change_report(report)
        log = jobs / f"{lane}.log"
        log.write_text(json.dumps(report) + "\n", encoding="utf-8")
        binding = preservation.identity(log)
        files = self.teacher["files"]
        flags = (["--config", files["config.json"]["path"], "--weights", files["model.safetensors"]["path"]]
                 if lane == "bf16" else ["--gguf", self.reference["path"], "--embedding-mode", "dense-f32"])
        receipt = {
            "child_exit_code": 0, "termination_reason": "exited",
            "assigned_before_resume": True, "pid_absent_after_cleanup": True,
            "combined_log_path": binding["path"], "combined_log_sha256": binding["sha256"],
            "combined_log_bytes": binding["bytes"], "arguments_redacted": False,
            "arguments": ["--study", str(self.study_path.resolve()), *flags], "peak_job_memory_bytes": 64,
            "executable_sha256": preservation.identity(self.candle)["sha256"], **job_fields,
        }
        (jobs / f"{lane}.job.json").write_text(json.dumps(receipt), encoding="utf-8")

    def test_compare_study_replays_owned_logs_and_scores_pairing(self):
        for lane in ("bf16", "qad"):
            self.write_lane(lane)
        with patch("sys.argv", ["qad350", "compare-study", str(self.root), str(self.candle), str(self.output)]):
            qad350.main()
        result = preservation.read(self.output)
        base, qad = (result["lanes"][lane] for lane in ("bf16", "qad"))
        self.assertEqual((base["strict_pass"], qad["answer_correct"], qad["strict_pass"], qad["truncated"]), (4, 3, 2, 1))
        self.assertEqual(result["paired_vs_bf16"]["strict_pass"]["teacher_only"]["case_ids"],
                         ["350m-count", "350m-delivery"])
        self.assertEqual((base["mean_target_nll"], qad["mean_target_nll"], result["mean_target_nll_delta"]),
                         (0.25, 0.5, 0.25))
        self.assertEqual(qad["peak_job_bytes"], 64)
        self.assertEqual(qad["prompt_tokens"], sum(len(case["prompt_ids"]) for case in self.study["cases"]))
        self.assertEqual(qad["decode_steps"], 3 + 31 + 7 + 3)
        self.assertEqual(qad["decode_steps_per_second"], 8)
        again = self.root / "replay.json"
        qad350.compare_study(self.root, self.candle, again)
        self.assertEqual(self.output.read_bytes(), again.read_bytes())

    def test_verify_study_prints_bound_commands_without_job_outputs(self):
        before = {path.name: path.read_bytes() for path in self.root.iterdir() if path.is_file()}
        with (patch("sys.argv", ["qad350", "verify-study", str(self.root), str(self.candle)]),
              patch("builtins.print") as stdout, patch.object(qad350, "checked_job") as job):
            qad350.main()
        job.assert_not_called()
        report = json.loads(stdout.call_args.args[0])
        self.assertEqual((report["status"], report["cases"], report["model_jobs"]), ("inputs-verified", 4, 0))
        self.assertEqual(report["executable"], preservation.identity(self.candle))
        study_flag = ["--study", str(self.study_path.resolve())]
        dense = self.teacher["files"]
        self.assertEqual(report["commands"]["bf16"]["arguments"], [
            *study_flag, "--config", dense["config.json"]["path"], "--weights", dense["model.safetensors"]["path"],
        ])
        self.assertEqual(report["commands"]["qad"]["arguments"], [
            *study_flag, "--gguf", self.reference["path"], "--embedding-mode", "dense-f32",
        ])
        self.assertEqual({path.name: path.read_bytes() for path in self.root.iterdir() if path.is_file()}, before)

    def test_compare_study_refuses_resealed_changed_target_before_jobs(self):
        self.study["cases"][0]["target_ids"] = [ord("X"), compression.EOS]
        self.study_path.write_text(json.dumps(self.study), encoding="utf-8")
        inputs = self.root / "study-inputs.json"
        packet = preservation.read(inputs)
        packet["study"] = preservation.identity(self.study_path)
        inputs.write_text(json.dumps(packet), encoding="utf-8")
        with patch.object(qad350, "checked_job") as job:
            with self.assertRaisesRegex(ValueError, "canonical study tokens or targets differ"):
                qad350.compare_study(self.root, self.candle, self.output)
            with (patch("sys.argv", ["qad350", "verify-study", str(self.root), str(self.candle)]),
                  self.assertRaisesRegex(ValueError, "canonical study tokens or targets differ")):
                qad350.main()
            job.assert_not_called()

    def test_verify_study_rejects_equivalent_json_with_invalid_native_types(self):
        self.study["cases"][0]["prompt_ids"][0] = 1
        inputs = self.root / "study-inputs.json"
        packet = preservation.read(inputs)
        float_context = deepcopy(self.study)
        float_context["context"] = float(self.study["context"])
        bool_token = deepcopy(self.study)
        bool_token["cases"][0]["prompt_ids"][0] = True
        native = json.dumps(self.study)
        duplicate_context = native[:-1] + f', "context": {self.study["context"]}' + "}"
        examples = {
            "float context": (json.dumps(float_context), "canonical study"),
            "bool token": (json.dumps(bool_token), "canonical study"),
            "duplicate field": (duplicate_context, "duplicate JSON key"),
        }
        with patch.object(qad350, "study_for", return_value=self.study):
            for name, (payload, error) in examples.items():
                with self.subTest(name=name):
                    self.study_path.write_text(payload, encoding="utf-8")
                    packet["study"] = preservation.identity(self.study_path)
                    inputs.write_text(json.dumps(packet), encoding="utf-8")
                    with (patch("sys.argv", ["qad350", "verify-study", str(self.root), str(self.candle)]),
                          self.assertRaisesRegex(ValueError, error)):
                        qad350.main()

    def test_compare_study_weights_mean_nll_by_each_target_token(self):
        losses = (0.125, 0.25, 0.5, 1.0)

        def add_losses(report):
            for row, loss in zip(report["cases"], losses, strict=True):
                row["target_nll"] = [loss] * len(row["target_nll"])

        self.write_lane("bf16", change_report=add_losses)
        self.write_lane("qad")
        qad350.compare_study(self.root, self.candle, self.output)
        scored = preservation.read(self.output)["lanes"]["bf16"]
        sizes = [len(case["target_ids"]) for case in self.study["cases"]]
        self.assertGreater(len(set(sizes)), 1)
        self.assertEqual(scored["target_tokens"], sum(sizes))
        expected = sum(size * loss for size, loss in zip(sizes, losses, strict=True)) / sum(sizes)
        self.assertNotAlmostEqual(expected, sum(losses) / len(losses))
        self.assertAlmostEqual(scored["mean_target_nll"], expected)

    def test_compare_study_reads_isolated_job_directory_for_frozen_study(self):
        attempt = self.scratch / "attempt"
        attempt.mkdir()
        inputs, study = self.root / "study-inputs.json", self.study_path
        before = {file.name: file.read_bytes() for file in (inputs, study)}
        for lane in ("bf16", "qad"):
            self.write_lane(lane, jobs=attempt)
        output = attempt / "comparison.json"
        with patch("sys.argv", ["qad350", "compare-study", str(self.root), str(self.candle), str(output),
                                "--jobs", str(attempt)]):
            qad350.main()
        result = preservation.read(output)
        for lane in ("bf16", "qad"):
            self.assertEqual(result["lanes"][lane]["proof"]["job"], preservation.identity(attempt / f"{lane}.job.json"))
        self.assertEqual({file.name: file.read_bytes() for file in (inputs, study)}, before)
        self.assertEqual(list(self.root.glob("*.job.json")), [])

        # A byte-identical copy at another path was not the sealed Job input.
        copied_study = attempt / "study.json"
        copied_study.write_bytes(study.read_bytes())
        job_path = attempt / "qad.job.json"
        job = preservation.read(job_path)
        job["arguments"][1] = str(copied_study.resolve())
        job_path.write_text(json.dumps(job), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "command differs"):
            qad350.compare_study(self.root, self.candle, attempt / "rejected.json", jobs=attempt)
        self.assertFalse((attempt / "rejected.json").exists())

    def test_compare_study_refuses_invalid_job_or_result(self):
        cases = (
            ({"child_exit_code": 1}, None, "terminal status"),
            ({"pid_absent_after_cleanup": False}, None, "terminal status"),
            ({"combined_log_sha256": "wrong"}, None, "log binding"),
            ({"arguments": ["--gguf", "wrong"]}, None, "command differs"),
            ({"executable_sha256": "other"}, None, "mode or executable"),
            ({"peak_job_memory_bytes": None}, None, "peak Job memory"),
            ({}, lambda report: report["cases"].reverse(), "case order"),
            ({}, lambda report: report["cases"][0]["target_nll"].pop(), "invalid forced target"),
            ({}, lambda report: report["cases"][0]["target_nll"].__setitem__(0, float("nan")), "invalid forced target"),
            ({}, lambda report: report["cases"][0]["generated_ids"].insert(0, compression.EOS), "invalid generated sequence"),
            ({}, lambda report: report["cases"][0]["generated_ids"].pop(), "lacks EOS"),
        )
        self.write_lane("bf16")
        for fields, change, message in cases:
            with self.subTest(expected_error=message, fields=fields):
                self.write_lane("qad", change_report=change, **fields)
                with self.assertRaisesRegex(ValueError, message):
                    qad350.compare_study(self.root, self.candle, self.output)
                self.assertFalse(self.output.exists())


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

    def check_case_admission(self, change, error, message):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chat_template.jinja").write_text("template", encoding="utf-8")
            for name in ("baseline.json", "parity.json"):
                compression.write(root / name, {"passed": True})
            canonical = {"development": [("extract-shelf", "extract", "Shelf D17", "D17")], "final": []}
            artifacts = {"q8": {"path": str(root / "q8.gguf")}}
            splits = {}
            for split, cases in canonical.items():
                definitions = [list(case) for case in cases]
                if split == "development" and change in ("prompt", "gold"):
                    definitions[0][2 if change == "prompt" else 3] += " altered"
                study = compression.make_study(ByteTokens(), "template", definitions)
                if split == "development" and change == "tokens":
                    study["cases"][0]["target_ids"][0] += 1
                study_path = root / f"{split}.json"
                compression.write(study_path, study)
                splits[split] = {"study": compression.identity(study_path), "cases": definitions}
            compression.write(root / "freeze.json", {
                "baseline": compression.identity(root / "baseline.json"), "artifacts": artifacts, "splits": splits,
            })
            dense = {"config.json": {"path": str(root / "config.json")},
                     "model.safetensors": {"path": str(root / "model.safetensors")}}
            with (patch.object(compression, "check_assets", return_value=(dense, artifacts)),
                  patch.object(compression, "tokenizer", return_value=ByteTokens()),
                  patch.object(compression, "CASES", canonical),
                  patch.object(compression, "checked_job", side_effect=RuntimeError("reached Job intake")) as checked_job):
                with self.assertRaisesRegex(error, message):
                    compression.summarize(root, root / "parity.json")
                self.assertEqual(checked_job.call_count, int(change is None))

    def test_scoring_rejects_resealed_prompt_or_gold_before_reading_jobs(self):
        for change in ("prompt", "gold"):
            with self.subTest(change=change):
                self.check_case_admission(change, ValueError, "case definitions differ from the canonical study")

    def test_scoring_rejects_resealed_tokens_with_canonical_definitions(self):
        self.check_case_admission("tokens", ValueError, "differ from frozen study tokens")

    def test_scoring_accepts_unchanged_canonical_case_definitions(self):
        self.check_case_admission(None, RuntimeError, "reached Job intake")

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
