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

    def packet(self, split, ids, *, paired=False):
        splits = {split: ids}
        if paired:
            splits["calibration"] = ["cal-selected"]
        pins = {}
        for section, names in splits.items():
            cases = [
                {"id": name, "prompt": name, "prompt_utf8_sha256": grade.sha256(name.encode()),
                 "prompt_positions": 1, "max_new_tokens": 2, "expected": "blue", "rule": "word"}
                for name in names
            ]
            filename = f"{section}.json"
            pins[section] = {"path": filename, "sha256": write_json(self.root / filename, cases), "ids": names}
        for section in ("calibration", "holdout"):
            pins.setdefault(section, {"path": f"{section}.json", "sha256": "missing", "ids": ["isolated"]})
        self.packet_path = self.root / "packet.json"
        digest = write_json(self.packet_path, {
            "schema": "candle.qwen4.compression-eval.v1",
            "assets": {"model_revision": "test", "vocab_sha256": "test"},
            "teacher": {"total_context_positions": 32, "cache_chunk_tokens": 5, "job_bytes": self.small_job},
            "splits": pins,
        })
        for section, names in splits.items():
            write_json(self.root / f"{section}-prompt-ids.json", {
                "packet_sha256": digest, "split_sha256": pins[section]["sha256"],
                "tokenizer": {"vocabulary_size": 4, "model_revision": "test", "vocabulary_sha256": "test"},
                "ids": {name: [0] for name in names},
            })
        return digest

    def capture(self, folder, name, text=" Blue. ", decisions=(1, 2), teacher=True):
        folder.mkdir(exist_ok=True)
        stem = folder / name
        rows = [struct.pack("<4f", *(float(i == token) for i in range(4))) for token in decisions]
        (stem.with_suffix(".f32")).write_bytes(b"".join(rows))
        capture = {
            "prompt_token_ids": [0], "context_limit": 32, "max_new_tokens": len(decisions),
            "generated_token_ids": list(decisions), "forwarded_positions": len(decisions),
            "stop_token": None, "stop_reason": "max_new_tokens", "text": text,
            "gguf_q4_k_m": not teacher, "persisted_q8_shared_down": False,
            "packed_shared_down_matmuls": 0, "logits_sha256": [grade.sha256(row) for row in rows],
            "gguf_profile": {"memory_plan": {"max_chunk_tokens": 5}},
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
            "command_executable": "qwen4.exe",
        })

    def ptq1_capture(self, folder, name, identity, *, prefill=0, decode=0, route_rows=None,
                     decisions=(1, 2)):
        self.capture(folder, name, decisions=decisions, teacher=False)
        log = folder / f"{name}.log"
        row = json.loads(log.read_text().splitlines()[0])
        prefill_rows, decode_rows = (prefill, decode) if route_rows is None else route_rows
        row.update(gguf_q4_k_m=False, gguf_gsq_rco=True, gguf_ptq1_expert={
            "identity": identity, "prefill_dispatches": prefill, "decode_dispatches": decode,
            "prefill_route_rows": prefill_rows, "decode_route_rows": decode_rows,
        })
        log.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def runner_receipt(self, packet_digest, split, folder, **profile):
        identity = {
            "format": "q4_k_m", "source_tree": "a" * 40, "binary_sha256": "b" * 64,
            "asset_pins_sha256": "c" * 64, "executable_name": "qwen4.exe",
            "context_limit": 32, "prefill_chunk_tokens": 5, **profile,
        }
        identity_sha = grade.candidate_identity_digest(identity)
        observed = {}
        for log in folder.glob("*.log"):
            observed[log.stem] = {
                "identity_sha256": identity_sha,
                "log_sha256": grade.sha256(log.read_bytes()),
                "job_sha256": grade.sha256(log.with_suffix(".job.json").read_bytes()),
                "logits_sha256": grade.sha256(log.with_suffix(".f32").read_bytes()),
            }
        return {"schema": "candle.qwen4.candidate-run.v1", "packet_sha256": packet_digest,
                "split": split, "identity": identity, "cases": observed}

    def grade_candidate(self, digest, split, folder, teacher_digest, receipt=None, **options):
        runner = self.root / "runner.json"
        if receipt is None:
            receipt = self.runner_receipt(digest, split, folder)
        runner_digest = write_json(runner, receipt)
        return grade.evaluate(self.packet_path, digest, split, folder, teacher_digest,
                              runner_path=runner, runner_digest=runner_digest, **options)

    def seal_calibration(self, digest, **profile):
        self.capture(self.root / "calibration", "cal-selected")
        folder = self.root / "calibration-candidate"
        self.capture(folder, "cal-selected", teacher=False)
        if profile.get("format") == "persisted_q8":
            path = folder / "cal-selected.log"
            row = json.loads(path.read_text().splitlines()[0])
            layers = profile["layer_bytes"]
            row.update(gguf_q4_k_m=False, persisted_q8_shared_down=True, persisted_q8_layer_bytes=layers,
                       packed_shared_down_matmuls=2 * len(layers))
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        if profile.get("format") == "gsq_rco_ptq1":
            self.ptq1_capture(folder, "cal-selected", profile["ternary_expert"])
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        runner = self.runner_receipt(digest, "calibration", folder, **profile)
        verdict = self.grade_candidate(digest, "calibration", folder, teacher_digest, runner)
        calibration = self.root / "selected-calibration.json"
        selection = self.root / "selection.json"
        calibration_digest = write_json(calibration, verdict)
        selected = grade.selection_receipt(digest, calibration, calibration_digest)
        return dict(selection_path=selection, selection_digest=write_json(selection, selected),
                    calibration_path=calibration)

    def test_calibration_never_opens_holdout(self):
        digest = self.packet("calibration", ["cal-selected"])
        self.capture(self.root / "calibration", "cal-selected")
        receipt = grade.evaluate(self.packet_path, digest, "calibration")
        self.assertEqual(receipt["correct"], 1)
        selection = self.seal_calibration(digest)
        calibration = selection["calibration_path"]
        output = self.root / "cli-selection.json"
        argv = ["eval_packet.py", "--packet", str(self.packet_path), "--packet-sha256", digest,
                "--seal-selection", "--calibration-verdict", str(calibration),
                "--calibration-verdict-sha256", grade.sha256(calibration.read_bytes()), "--output", str(output)]
        with patch.object(grade.sys, "argv", argv):
            self.assertEqual(grade.main(), 0)
        self.assertEqual(json.loads(output.read_bytes()), json.loads(selection["selection_path"].read_bytes()))
        self.assertFalse((self.root / "holdout.json").exists())
        with self.assertRaisesRegex(ValueError, "packet digest differs"):
            grade.evaluate(self.packet_path, "wrong", "calibration")

    def test_gsq_rco_requires_an_unambiguous_sealed_profile(self):
        name = "cal-mixed"
        digest = self.packet("calibration", [name])
        self.capture(self.root / "calibration", name)
        candidate = self.root / "mixed-candidate"
        self.capture(candidate, name, teacher=False)
        log = candidate / f"{name}.log"
        row = json.loads(log.read_text().splitlines()[0])
        row.update(gguf_q4_k_m=False, gguf_gsq_rco=True)
        log.write_text(json.dumps(row) + "\n", encoding="utf-8")
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        with self.assertRaisesRegex(ValueError, "requires a sealed runner"):
            grade.read_capture(candidate, {"id": name, "max_new_tokens": 2}, [0], 32,
                               self.small_job, teacher=False)
        with self.assertRaisesRegex(ValueError, "format differs"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest)
        runner = self.runner_receipt(digest, "calibration", candidate, format="gsq_rco")
        verdict = self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)
        self.assertEqual(verdict["candidate_profile"], {"format": "gsq_rco"})
        self.assertEqual(verdict["candidate_correct"], 1)
        row["gguf_q4_k_m"] = True
        log.write_text(json.dumps(row) + "\n", encoding="utf-8")
        runner = self.runner_receipt(digest, "calibration", candidate, format="gsq_rco")
        with self.assertRaisesRegex(ValueError, "ambiguous GSQ-RCO"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

    def test_ptq1_profile_binds_sidecar_and_validates_natural_dispatches(self):
        name = "cal-ternary"
        digest = self.packet("calibration", [name])
        self.capture(self.root / "calibration", name)
        candidate = self.root / "ternary-candidate"
        self.capture(candidate, name, teacher=False)
        log = candidate / f"{name}.log"
        row = json.loads(log.read_text().splitlines()[0])
        sidecar = {"layer": 39, "expert": 90, "sha256": grade.PTQ1_EXPERT_90_SHA}
        row.update(gguf_q4_k_m=False, gguf_gsq_rco=True, gguf_ptq1_expert={
            "identity": sidecar, "prefill_dispatches": 1, "decode_dispatches": 0,
            "prefill_route_rows": 1, "decode_route_rows": 0,
        })
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)

        def score(**identity):
            log.write_text(json.dumps(row) + "\n", encoding="utf-8")
            runner = self.runner_receipt(digest, "calibration", candidate, **identity)
            return self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

        identity = {"format": "gsq_rco_ptq1", "ternary_expert": sidecar}
        verdict = score(**identity)
        self.assertEqual(verdict["candidate_profile"], identity)
        self.assertEqual(verdict["cases"][name]["ptq1_natural_dispatches"], {"prefill": 1, "decode": 0})
        self.assertEqual(verdict["cases"][name]["ptq1_route_rows"], {"prefill": 1, "decode": 0})
        with self.assertRaisesRegex(ValueError, "format differs"):
            score(format="gsq_rco")
        with self.assertRaisesRegex(ValueError, "Unsupported PTQ1_0 expert identity"):
            score(format="gsq_rco_ptq1", ternary_expert={**sidecar, "sha256": "f" * 64})
        successor = {"layer": 39, "expert": 103, "sha256": grade.PTQ1_EXPERT_103["ptq1_sha256"]}
        with self.assertRaisesRegex(ValueError, "expert identity differs"):
            score(format="gsq_rco_ptq1", ternary_expert=successor)
        with self.assertRaisesRegex(ValueError, "Unsupported PTQ1_0 expert identity"):
            score(format="gsq_rco_ptq1", ternary_expert={**successor, "sha256": sidecar["sha256"]})
        row["gguf_ptq1_expert"]["identity"] = successor
        self.assertEqual(score(format="gsq_rco_ptq1", ternary_expert=successor)["candidate_profile"],
                         {"format": "gsq_rco_ptq1", "ternary_expert": successor})
        row["gguf_ptq1_expert"]["identity"] = sidecar
        row["gguf_ptq1_expert"]["decode_dispatches"] = 2
        with self.assertRaisesRegex(ValueError, "invalid PTQ1_0 decode dispatch count"):
            score(**identity)
        row["gguf_ptq1_expert"].update(decode_dispatches=1, decode_route_rows=0)
        with self.assertRaisesRegex(ValueError, "PTQ1_0 decode calls exceed routed rows"):
            score(**identity)
        row["gguf_ptq1_expert"].pop("decode_route_rows")
        with self.assertRaisesRegex(ValueError, "invalid PTQ1_0 decode route-row count"):
            score(**identity)

    def test_holdout_protects_teacher_correct_cases_and_common_histories(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        selection = self.seal_calibration(digest)
        for name in names:
            self.capture(self.root / "holdout", name)
        candidate = self.root / "candidate"
        self.capture(candidate, names[0], text="red", decisions=(3, 2), teacher=False)
        self.capture(candidate, names[1], teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        with self.assertRaisesRegex(ValueError, "teacher captures differ"):
            grade.evaluate(self.packet_path, digest, "holdout", candidate, "wrong")
        result = self.grade_candidate(digest, "holdout", candidate, teacher_digest, **selection)
        self.assertFalse(result["holdout_pass"])
        self.assertEqual(result["regressions"], [names[0]])
        self.assertEqual(len(result["cases"][names[0]]["common_history"]), 1)
        self.assertEqual(len(result["cases"][names[1]]["common_history"]), 2)
        self.capture(candidate, names[0], teacher=False)
        corrected = self.grade_candidate(digest, "holdout", candidate, teacher_digest, **selection)
        self.assertTrue(corrected["holdout_pass"])
        self.assertEqual(corrected["candidate_profile"], {"format": "q4_k_m"})

    def test_ptq1_holdout_requires_dispatch_and_replays_the_selected_verdict(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        identity = {"layer": 39, "expert": 90, "sha256": grade.PTQ1_EXPERT_90_SHA}
        profile = {"format": "gsq_rco_ptq1", "ternary_expert": identity}
        selected = self.seal_calibration(digest, **profile)
        calibration = json.loads(selected["calibration_path"].read_bytes())
        self.assertEqual(calibration["ptq1_usage"], "unexercised")
        self.assertIsNone(calibration["holdout_pass"])
        candidate = self.root / "candidate"
        for name in names:
            self.capture(self.root / "holdout", name)
            self.ptq1_capture(candidate, name, identity)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)

        def score(**options):
            runner = self.runner_receipt(digest, "holdout", candidate, **profile)
            return self.grade_candidate(digest, "holdout", candidate, teacher_digest, runner, **options)

        no_use = score(**selected)
        self.assertEqual(no_use["candidate_correct"], 2)
        self.assertEqual(no_use["regressions"], [])
        self.assertEqual(no_use["ptq1_usage"], "unexercised")
        self.assertIs(no_use["holdout_pass"], False)
        path = self.root / "archive-v3.json"
        legacy = dict(legacy_path=path, legacy_digest=write_json(path, no_use))
        report = score(**selected, **legacy)
        self.assertNotIn("holdout_pass", report)
        self.assertEqual(report["historical_verdict"], no_use)
        with self.assertRaisesRegex(ValueError, "requires a sealed selection"):
            score(**legacy)
        with self.assertRaisesRegex(ValueError, "Selection receipt digest differs"):
            score(**{**selected, "selection_digest": "0" * 64}, **legacy)

        prior = {key: value for key, value in no_use.items() if key != "ptq1_usage"}
        prior["holdout_pass"] = True
        legacy["legacy_digest"] = write_json(path, prior)
        report = score(**selected, **legacy)
        self.assertNotIn("holdout_pass", report)
        self.assertEqual(report["historical_verdict"], prior)

        self.ptq1_capture(candidate, names[1], identity, decode=1)
        self.assertTrue(score(**selected)["holdout_pass"])
        with self.assertRaisesRegex(ValueError, "Historical verdict does not match"):
            score(**selected, **legacy)

    def test_ptq1_holdout_rejects_routed_rows_without_calls_in_either_stage(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        identity = {"layer": 39, "expert": 90, "sha256": grade.PTQ1_EXPERT_90_SHA}
        profile = {"format": "gsq_rco_ptq1", "ternary_expert": identity}
        selection = self.seal_calibration(digest, **profile)
        candidate = self.root / "candidate"
        for name in names:
            self.capture(self.root / "holdout", name)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)

        for phase, mask, routes, first_calls, second_calls in (
            ("prefill", "other stage", (1, 1), (0, 1), (0, 0)),
            ("decode", "other stage", (1, 1), (1, 0), (0, 0)),
            ("prefill", "other case", (1, 0), (0, 0), (1, 0)),
            ("decode", "other case", (0, 1), (0, 0), (0, 1)),
        ):
            with self.subTest(phase=phase, mask=mask):
                self.ptq1_capture(candidate, names[0], identity,
                                  prefill=first_calls[0], decode=first_calls[1], route_rows=routes)
                self.ptq1_capture(candidate, names[1], identity,
                                  prefill=second_calls[0], decode=second_calls[1])
                runner = self.runner_receipt(digest, "holdout", candidate, **profile)
                with self.assertRaisesRegex(ValueError, f"{phase} selected rows have no successful packed calls"):
                    self.grade_candidate(digest, "holdout", candidate, teacher_digest, runner, **selection)

    def test_ptq1_allows_multiple_routed_rows_for_one_successful_call(self):
        name = "batched"
        identity = {"layer": 39, "expert": 90, "sha256": grade.PTQ1_EXPERT_90_SHA}
        profile = {"format": "gsq_rco_ptq1", "ternary_expert": identity}
        candidate = self.root / "batched"
        self.ptq1_capture(candidate, name, identity, prefill=1, route_rows=(2, 0))
        log = candidate / f"{name}.log"
        row = json.loads(log.read_bytes())
        row.update(prompt_token_ids=[0, 0], forwarded_positions=3)
        log.write_text(json.dumps(row) + "\n", encoding="utf-8")
        runner = self.runner_receipt("unit-test", "calibration", candidate, **profile)
        capture, _ = grade.read_capture(candidate, {"id": name, "max_new_tokens": 2, "expected": "blue", "rule": "word"},
                                        [0, 0], 32, self.small_job, teacher=False, runner=runner)
        self.assertEqual(capture["ptq1_route_rows"], {"prefill": 2, "decode": 0})
        self.assertEqual(capture["ptq1_natural_dispatches"], {"prefill": 1, "decode": 0})

    def test_ptq1_fresh_decode_requires_one_call_per_selected_row(self):
        name = "two-decode-rows"
        identity = {"layer": 39, "expert": 103, "sha256": grade.PTQ1_EXPERT_103["ptq1_sha256"]}
        profile = {"format": "gsq_rco_ptq1", "ternary_expert": identity}
        folder = self.root / "candidate"
        case = {"id": name, "max_new_tokens": 3, "expected": "blue", "rule": "word"}
        for calls in (1, 2):
            self.ptq1_capture(folder, name, identity, decode=calls, route_rows=(0, 2),
                              decisions=(1, 2, 1))
            runner = self.runner_receipt("unit-test", "calibration", folder, **profile)
            if calls == 1:
                with self.assertRaisesRegex(ValueError, "PTQ1_0 decode requires one packed call per routed row"):
                    grade.read_capture(folder, case, [0], 32, self.small_job, teacher=False, runner=runner)
                legacy, _ = grade.read_capture(folder, case, [0], 32, self.small_job, teacher=False,
                                               runner=runner, allow_legacy_ptq1=True)
                self.assertEqual(legacy["ptq1_natural_dispatches"]["decode"], 1)
            else:
                fresh, _ = grade.read_capture(folder, case, [0], 32, self.small_job,
                                              teacher=False, runner=runner)
                self.assertEqual(fresh["ptq1_natural_dispatches"]["decode"], 2)

    def test_capture_refuses_non_native_job_terminal_types(self):
        folder = self.root / "teacher"
        name = "terminal"
        case = {"id": name, "max_new_tokens": 2, "expected": "blue", "rule": "word"}
        self.capture(folder, name)
        path = folder / f"{name}.job.json"
        terminal = json.loads(path.read_text(encoding="utf-8"))
        cases = (
            ({"child_exit_code": False}, "cleanup evidence"),
            ({"runner_exit_code": 0.0}, "cleanup evidence"),
            ({"cleanup_verified": "false"}, "cleanup evidence"),
            ({"timed_out": None}, "cleanup evidence"),
            ({"cleanup_forced": 0}, "cleanup evidence"),
            ({"limits": {"job_memory_bytes": float(self.small_job)}}, "memory evidence"),
            ({"peak_job_memory_bytes": True}, "memory evidence"),
        )
        for changes, error in cases:
            with self.subTest(changes=changes):
                write_json(path, terminal | changes)
                with self.assertRaisesRegex(ValueError, error):
                    grade.read_capture(folder, case, [0], 32, self.small_job, teacher=True)
        write_json(path, terminal)
        capture, _ = grade.read_capture(folder, case, [0], 32, self.small_job, teacher=True)
        self.assertTrue(capture["correct"])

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
                profile = {}
                if persisted and not gguf:
                    capture["persisted_q8_layer_bytes"] = {"39": 1_114_112}
                    profile = {"format": "persisted_q8", "layer_bytes": {"39": 1_114_112}}
                path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
                runner = self.runner_receipt(digest, "calibration", packed, **profile)
                if admitted:
                    result = self.grade_candidate(digest, "calibration", packed, teacher_digest, runner)
                    self.assertEqual(result["candidate_correct"], 1)
                    expected = {"format": "q4_k_m"} if gguf else {
                        "format": "persisted_q8", "layer_bytes": {"39": 1_114_112},
                    }
                    self.assertEqual(result["candidate_profile"], expected)
                else:
                    with self.assertRaisesRegex(ValueError, "candidate capture is not a qualified packed mode"):
                        self.grade_candidate(digest, "calibration", packed, teacher_digest, runner)

    def test_rejects_mixed_packed_profiles(self):
        names = ["held-first", "held-second"]
        digest = self.packet("calibration", names)
        candidate = self.root / "candidate"
        logs = []
        for name in names:
            self.capture(self.root / "calibration", name)
            self.capture(candidate, name, teacher=False)
            path = candidate / f"{name}.log"
            logs.append((path, json.loads(path.read_text().splitlines()[0])))
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        legacy = {"gguf_q4_k_m": False, "persisted_q8_shared_down": True,
                  "packed_shared_down_matmuls": 2}
        one_layer = {**legacy, "persisted_q8_layer_bytes": {"39": 1_114_112}}
        two_layers = {**one_layer, "packed_shared_down_matmuls": 4,
                      "persisted_q8_layer_bytes": {"38": 1_114_112, "39": 1_114_112}}

        for first, second in (({}, one_layer), (one_layer, {}), (one_layer, two_layers),
                              (one_layer, legacy), (one_layer, one_layer), (two_layers, two_layers)):
            with self.subTest(first=first, second=second):
                for (path, capture), profile in zip(logs, (first, second), strict=True):
                    path.write_text(json.dumps({**capture, **profile}) + "\n", encoding="utf-8")
                profile = ({"format": "persisted_q8", "layer_bytes": first["persisted_q8_layer_bytes"]}
                           if first else {})
                runner = self.runner_receipt(digest, "calibration", candidate, **profile)
                if first == second:
                    verdict = self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)
                    self.assertIsNone(verdict["holdout_pass"])
                    self.assertEqual(verdict["candidate_profile"], {
                        "format": "persisted_q8", "layer_bytes": first["persisted_q8_layer_bytes"],
                    })
                else:
                    with self.assertRaisesRegex(ValueError, "held-second: .*differ.* from the runner profile"):
                        self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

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
        runner = self.runner_receipt(digest, "calibration", candidate, format="persisted_q8",
                                     layer_bytes=capture["persisted_q8_layer_bytes"])
        with self.assertRaisesRegex(ValueError, "packed dispatch count differs"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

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
        case = {"id": "cal-color", "max_new_tokens": 2, "expected": "blue", "rule": "word"}
        result, _ = grade.read_capture(candidate, case, [0], 32, self.small_job, teacher=False)
        self.assertEqual(result["candidate_profile"], {"format": "persisted_q8", "layer_bytes": None})
        runner = self.runner_receipt(digest, "calibration", candidate, format="persisted_q8",
                                     layer_bytes={"39": 1_114_112})
        with self.assertRaisesRegex(ValueError, "layers differ from the runner profile"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)
        capture["persisted_q8_layer_bytes"] = {"39": 1_114_112}
        path.write_text(json.dumps(capture) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "candidate capture is not a qualified packed mode"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

    def test_impossible_layer_maps_refuse_even_with_matching_dispatches(self):
        digest = self.packet("calibration", ["held-one", "held-two"])
        candidate = self.root / "candidate"
        names = ["held-one", "held-two"]
        for name in names:
            self.capture(self.root / "calibration", name)
            self.capture(candidate, name, teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        for layers in ({"999": 1}, {"38": 1_114_112}, {"39": 1}, {"39": True},
                       {"39": 1_114_112.0}, {"39": "1114112"}, {"039": 1_114_112}):
            with self.subTest(layers=layers):
                for name in names:
                    log = candidate / f"{name}.log"
                    row = json.loads(log.read_text().splitlines()[0])
                    row.update(gguf_q4_k_m=False, persisted_q8_shared_down=True,
                               packed_shared_down_matmuls=2, persisted_q8_layer_bytes=layers)
                    log.write_text(json.dumps(row) + "\n", encoding="utf-8")
                for declared in ({"39": 1_114_112}, layers):
                    runner = self.runner_receipt(digest, "calibration", candidate, format="persisted_q8",
                                                 layer_bytes=declared)
                    with self.assertRaisesRegex(ValueError, "unsupported .*layer|Unsupported .*layer"):
                        self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)

    def test_runner_freezes_case_asset_build_and_capture_identity(self):
        digest = self.packet("calibration", ["held-one", "held-two"])
        candidate = self.root / "candidate"
        for name in ["held-one", "held-two"]:
            self.capture(self.root / "calibration", name)
            self.capture(candidate, name, teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        runner = self.runner_receipt(digest, "calibration", candidate)
        verdict = self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)
        self.assertIsNone(verdict["holdout_pass"])
        self.assertEqual(verdict["candidate_identity"], runner["identity"])
        for key, changed in (("asset_pins_sha256", "f" * 64), ("binary_sha256", "e" * 64),
                             ("source_tree", "d" * 40), ("prefill_chunk_tokens", 4)):
            modified = {**runner, "identity": {**runner["identity"], key: changed}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity differs|chunk size differs"):
                self.grade_candidate(digest, "calibration", candidate, teacher_digest, modified)
        self.capture(candidate, "held-two", text="red", teacher=False)
        with self.assertRaisesRegex(ValueError, "capture bytes differ"):
            self.grade_candidate(digest, "calibration", candidate, teacher_digest, runner)
        path = self.root / "runner.json"
        with self.assertRaisesRegex(ValueError, "runner receipt digest differs"):
            grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest,
                           runner_path=path, runner_digest="0" * 64)

    def test_historical_replay_requires_frozen_verdict_and_cannot_grade_new_pass(self):
        digest = self.packet("calibration", ["cal-color"])
        candidate = self.root / "candidate"
        self.capture(self.root / "calibration", "cal-color")
        self.capture(candidate, "cal-color", teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "calibration")
        teacher_digest = write_json(self.root / "calibration-teacher.json", teacher)
        with self.assertRaisesRegex(ValueError, "explicit historical replay"):
            grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest)
        archived = self.grade_candidate(digest, "calibration", candidate, teacher_digest)
        archived["schema"] = "candle.qwen4.candidate-eval.v1"
        for key in ("candidate_receipt_sha256", "candidate_identity", "candidate_profile"):
            archived.pop(key)
        path = self.root / "archive.json"
        archive_sha = write_json(path, archived)
        legacy = dict(legacy_path=path, legacy_digest=archive_sha)
        report = grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest, **legacy)
        self.assertNotIn("holdout_pass", report)
        self.assertEqual(report["historical_verdict"], archived)
        self.capture(candidate, "cal-color", text="red", teacher=False)
        with self.assertRaisesRegex(ValueError, "Historical verdict does not match"):
            grade.evaluate(self.packet_path, digest, "calibration", candidate, teacher_digest, **legacy)

    def test_holdout_rejects_candidate_identity_changes_before_reading_captures(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        for name in names:
            self.capture(self.root / "holdout", name)
        candidate = self.root / "candidate"
        for name in names:
            self.capture(candidate, name, teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        selected = self.seal_calibration(digest)
        changes = (
            {"source_tree": "d" * 40}, {"binary_sha256": "e" * 64}, {"asset_pins_sha256": "f" * 64},
            {"source_tree": "d" * 40, "binary_sha256": "e" * 64, "asset_pins_sha256": "f" * 64},
            {"format": "persisted_q8", "layer_bytes": {"39": 1_114_112}},
        )
        for profile in changes:
            runner = self.runner_receipt(digest, "holdout", candidate, **profile)
            with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, "Holdout candidate identity differs"):
                self.grade_candidate(digest, "holdout", self.root / "unopened", teacher_digest, runner, **selected)
        selected = self.seal_calibration(digest, format="persisted_q8", layer_bytes={"39": 1_114_112})
        runner = self.runner_receipt(digest, "holdout", candidate, format="persisted_q8",
                                     layer_bytes={"38": 1_114_112, "39": 1_114_112})
        with self.assertRaisesRegex(ValueError, "Holdout candidate identity differs"):
            self.grade_candidate(digest, "holdout", self.root / "unopened", teacher_digest, runner, **selected)

    def test_holdout_requires_authentic_selection_and_calibration(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        candidate = self.root / "candidate"
        for name in names:
            self.capture(self.root / "holdout", name)
            self.capture(candidate, name, teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        selected = self.seal_calibration(digest)
        runner = self.runner_receipt(digest, "holdout", candidate)
        unread = self.root / "unopened"
        with self.assertRaisesRegex(ValueError, "requires a sealed selection"):
            self.grade_candidate(digest, "holdout", unread, teacher_digest, runner)
        with self.assertRaisesRegex(ValueError, "Selection receipt digest differs"):
            self.grade_candidate(digest, "holdout", unread, teacher_digest, runner,
                                 **{**selected, "selection_digest": "0" * 64})

        path = selected["selection_path"]
        original = json.loads(path.read_bytes())
        for edited, message in (
            ([], "malformed"),
            ({**original, "packet_sha256": "0" * 64}, "different packet"),
            ({**original, "candidate_identity_sha256": "0" * 64}, "differs from the authenticated calibration"),
        ):
            with self.subTest(selection=edited), self.assertRaisesRegex(ValueError, message):
                self.grade_candidate(digest, "holdout", unread, teacher_digest, runner,
                                     **{**selected, "selection_digest": write_json(path, edited)})
        write_json(path, original)
        calibration = selected["calibration_path"]
        valid = json.loads(calibration.read_bytes())
        for changes in ({"split": "holdout"}, {"packet_sha256": "0" * 64}):
            with self.subTest(calibration=changes):
                bad_digest = write_json(calibration, {**valid, **changes})
                write_json(path, original)
                with self.assertRaisesRegex(ValueError, "Calibration verdict digest differs"):
                    self.grade_candidate(digest, "holdout", unread, teacher_digest, runner, **selected)
                bad_selection = {**original, "calibration_verdict_sha256": bad_digest}
                with self.assertRaisesRegex(ValueError, "requires a current calibration verdict"):
                    self.grade_candidate(digest, "holdout", unread, teacher_digest, runner,
                                         **{**selected, "selection_digest": write_json(path, bad_selection)})

    def test_historical_v2_holdout_replays_without_a_new_selection(self):
        names = ["held-one", "held-two"]
        digest = self.packet("holdout", names, paired=True)
        candidate = self.root / "candidate"
        for name in names:
            self.capture(self.root / "holdout", name)
            self.capture(candidate, name, teacher=False)
        teacher = grade.evaluate(self.packet_path, digest, "holdout")
        teacher_digest = write_json(self.root / "holdout-teacher.json", teacher)
        selection = self.seal_calibration(digest)
        archived = self.grade_candidate(digest, "holdout", candidate, teacher_digest, **selection)
        self.assertEqual(archived["schema"], "candle.qwen4.candidate-eval.v3")
        self.assertEqual(archived.pop("selection_receipt_sha256"), selection["selection_digest"])
        archived.pop("calibration_verdict_sha256")
        archived["schema"] = grade.CANDIDATE_SCHEMA
        path = self.root / "old-holdout.json"
        old_digest = write_json(path, archived)
        replay = self.grade_candidate(digest, "holdout", candidate, teacher_digest,
                                      legacy_path=path, legacy_digest=old_digest)
        self.assertEqual(replay["historical_verdict"], archived)
        self.assertNotIn("holdout_pass", replay)


if __name__ == "__main__":
    unittest.main()
