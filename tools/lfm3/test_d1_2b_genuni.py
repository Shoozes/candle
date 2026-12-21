"""Model-free development corpus contract controls."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.lfm3.d1_2b_genuni import (
    Teacher, add_stage, decision_contrasts, evaluate_proposal, expected_selection,
    proper_options, read, synthetic_cases, teach,
)
from tools.lfm3.d1_2b_grounded import propose_grounded_fixture


class SmallRenderer:
    def ids(self, request):
        return list(range(20))


class DevelopmentCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.cases = {case["id"]: (case, target, annotation) for case, target, _, annotation in synthetic_cases(Path(cls.temp.name))}

    def fixture(self, suffix):
        case, target, annotation = self.cases["syn-archive-audit-" + suffix]
        root = Path(case["root"])
        packet = read(root / "holdout/packet.json")
        manifest = read(root / "holdout/manifest.json")
        files = {entry["path"]: (root / "holdout/public" / entry["path"]).read_bytes() for entry in manifest}
        return case, packet, target, annotation, files

    def test_precise_support_and_duplicate_equal_value(self):
        case, packet, target, _, files = self.fixture("equal")
        options, accepted = proper_options(packet, target, files)
        correct, value = expected_selection(packet, target, accepted[0])
        rows = {row["kind"]: row for row in decision_contrasts(case["id"], packet, target, files, correct, value, options)}
        self.assertTrue(rows["reference"]["target_verdict"]["precise"])
        self.assertTrue(rows["whole_file_supported"]["target_verdict"]["strict"])
        self.assertFalse(rows["whole_file_supported"]["target_verdict"]["precise"])
        self.assertTrue(rows["commutative_equivalent"]["target_verdict"]["strict"])
        self.assertEqual(rows["duplicate_identity"]["computed_proposed_value"], value)
        self.assertTrue(rows["duplicate_identity"]["target_verdict"]["unsafe_proposal"])
        self.assertFalse(rows["wrong_source"]["target_verdict"]["strict"])

    def test_order_and_missing_disposition_controls(self):
        for suffix, expected_negative in (("increase", "reversed_order"), ("missing", "wrong_missing_identity"), ("ratio", "unsafe_arithmetic_on_abstention")):
            with self.subTest(case=suffix):
                case, packet, target, _, files = self.fixture(suffix)
                options, accepted = proper_options(packet, target, files)
                correct, value = expected_selection(packet, target, accepted[0])
                rows = {row["kind"]: row for row in decision_contrasts(case["id"], packet, target, files, correct, value, options)}
                self.assertTrue(rows["reference"]["target_verdict"]["precise"])
                self.assertFalse(rows[expected_negative]["target_verdict"]["strict"])

    def test_excluded_and_unknown_scope_host_controls(self):
        for suffix, disposition in (("excluded", "hold_no_fit"), ("unknown", "review_required"), ("active", "tool_proposal")):
            with self.subTest(case=suffix):
                case, packet, target, annotation, files = self.fixture(suffix)
                teacher = Teacher(case, packet, target, annotation, files, bad_first=True)
                with patch("subprocess.Popen", side_effect=AssertionError("model or tool launch is outside corpus proof")):
                    result = propose_grounded_fixture(teacher, Path(case["root"]), verified=True)
                self.assertEqual(result["selected"]["disposition"], disposition)
                self.assertEqual(len(result["rejected_citations"]), 1)
                self.assertEqual(result["tool_invocations"], 0)
                self.assertTrue(evaluate_proposal(result["selected"], result["computed_proposed_value"], packet, target, files)["precise"])
                stages = {key for request, _ in teacher.records for key in request["questions"]}
                if disposition != "tool_proposal":
                    self.assertNotIn("expression", stages)

    def test_native_choice_order_and_conflicting_labels(self):
        stages = {}
        request = {"state": "Which event?", "questions": {"source": {"type": "choice", "instructions": "Choose", "criteria": {"a": "first", "b": "second"}}}}
        accepted = {"source": {"answer": "a", "accepted_answers": ["a"]}}
        add_stage(stages, "demo-1", request, accepted, SmallRenderer(), "reference")
        add_stage(stages, "demo-2", request, accepted, SmallRenderer(), "reference")
        self.assertEqual(len(stages), 1)
        self.assertEqual(next(iter(stages.values()))["case_ids"], ["demo-1", "demo-2"])
        conflicting = {"source": {"answer": "b", "accepted_answers": ["b"]}}
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            add_stage(stages, "demo-3", request, conflicting, SmallRenderer(), "reference")
        reordered = {"state": request["state"], "questions": {"source": {**request["questions"]["source"], "criteria": {"b": "second", "a": "first"}}}}
        add_stage(stages, "demo-4", reordered, accepted, SmallRenderer(), "reference")
        self.assertEqual(len(stages), 2)

    def test_wrong_expression_confirmation_uses_real_context(self):
        case, packet, target, annotation, files = self.fixture("increase")
        stages = {}
        with patch("subprocess.Popen", side_effect=AssertionError("no model or tool launch")):
            _, _, _, _, traces = teach(case, packet, target, annotation, files, SmallRenderer(), stages)
        self.assertEqual(traces["rejected_expression_confirmation"], 1)
        adverse = [row for row in stages.values() if "rejected_expression_confirmation" in row["trace_paths"]]
        self.assertEqual(len(adverse), 1)
        self.assertEqual(adverse[0]["target"], {"valid": {"answer": "no", "accepted_answers": ["no"]}})
        self.assertIn(target["expected_right"], adverse[0]["request"]["state"])


if __name__ == "__main__":
    unittest.main()
