from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from tools.lfm3.d1_2b_genace import expression_options, resolve_expression, resolve_missing
from tools.lfm3.d1_2b_dataset import BlindWorker, validate_case, validate_split
from tools.lfm3.d1_2b_grounded import (
    citation_options, citation_slice, confirmed, excerpt, propose_grounded_fixture, resolve_fit,
    resolve_grounded_expression,
)


class StagedDecisionTests(unittest.TestCase):
    def setUp(self):
        self.facts = {"a": {"value": 9, "unit": "ms"}, "b": {"value": 4, "unit": "ms"}}
        self.missing = ["start", "deadline"]
        self.catalog = {"e0": ("a", "b"), "e1": ("a", "start"), "e2": ("a", "unbound")}

    def test_joint_expression_and_missing_fact(self):
        catalog, options = expression_options("difference", {"a": "9 ms", "start": "unavailable"})
        self.assertIn(("a", "start"), catalog.values())
        self.assertEqual(set(options), set(catalog))
        valid = resolve_expression("difference", "e0", self.catalog, self.facts, self.missing, True)
        self.assertEqual(valid["disposition"], "tool_proposal")
        missing = resolve_expression("difference", "e1", self.catalog, self.facts, self.missing, True)
        self.assertEqual(missing["disposition"], "hold_missing")
        self.assertEqual(missing["missing"], ["start"])

    def test_invalid_expression_or_rejected_confirmation_never_proposes_tool(self):
        for operation, name, semantic in (("difference", "unknown", True), ("difference", "e0", False),
                                          ("difference", "e2", True), ("invalid", "e0", True)):
            self.assertEqual(resolve_expression(operation, name, self.catalog, self.facts, self.missing, semantic)["disposition"], "review_required")

    def test_incompatible_units_and_overflow_never_propose_tool(self):
        self.facts["b"]["unit"] = "frames"
        self.assertEqual(resolve_expression("difference", "e0", self.catalog, self.facts, self.missing, True)["disposition"], "review_required")
        self.facts = {"a": {"value": 2**63 - 1, "unit": "ms"}, "b": {"value": 1, "unit": "ms"}}
        self.assertEqual(resolve_expression("sum", "e0", self.catalog, self.facts, self.missing, True)["disposition"], "review_required")

    def test_missing_fact_gate_requires_agreement_and_exact_inventory(self):
        self.assertEqual(resolve_missing("start", "start", self.missing)["missing"], ["start"])
        self.assertEqual(resolve_missing("start", "deadline", self.missing)["disposition"], "review_required")
        self.assertEqual(resolve_missing("unknown", "unknown", self.missing)["disposition"], "review_required")
        self.assertIsNone(resolve_missing("none", "none", self.missing))


class FrozenDatasetTests(unittest.TestCase):
    def test_native_reset_and_precision_are_required(self):
        worker = object.__new__(BlindWorker)
        worker.precision = "bf16"
        valid = {"precision": "bf16", "language_forwards": 2, "reset_verified": True}
        with patch("tools.lfm3.d1_2b_genace.Worker.ask", return_value=valid):
            self.assertEqual(worker.ask({}), valid)
        for key, value in (("precision", "f32"), ("language_forwards", 1), ("reset_verified", False)):
            with patch("tools.lfm3.d1_2b_genace.Worker.ask", return_value={**valid, key: value}):
                with self.assertRaises(ValueError):
                    worker.ask({})

    def test_split_and_case_identity(self):
        cases = [{"id": str(i), "split": "development" if i < 8 else "holdout",
                  "repository": f"owner/repo{i}", "revision": "a" * 40,
                  "root": str(Path.cwd() / f"fixture{i}"),
                  "packet_sha256": "b" * 64, "manifest_sha256": "c" * 64}
                 for i in range(32)]
        self.assertEqual(validate_split(cases), {"development": 8, "holdout": 24})
        self.assertEqual(validate_split(cases[:8], "development"), {"development": 8, "holdout": 0})
        self.assertEqual(validate_split(cases[8:], "holdout"), {"development": 0, "holdout": 24})
        with self.assertRaises(ValueError):
            validate_split(cases, "development")
        with self.assertRaises(ValueError):
            validate_split(cases[:-1])
        with self.assertRaises(ValueError):
            validate_split([*cases[:-1], {**cases[-1], "repository": cases[0]["repository"].upper()}])
        with self.assertRaises(ValueError):
            validate_split([*cases[:-1], {**cases[-1], "id": cases[0]["id"]}])
        with self.assertRaises(ValueError):
            validate_split([*cases[:-1], {**cases[-1], "rubric": {}}])

    def test_public_fixture_rejects_tamper_and_gold_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            public = root / "holdout" / "public"
            public.mkdir(parents=True)
            revision = "1" * 40
            repo = "fixture/project"
            manifest = []
            for name in ("seed.py", "actual.py", "decoy.py"):
                body = (name + "\n").encode()
                (public / name).write_bytes(body)
                manifest.append({"path": name, "repo": repo, "revision": revision,
                                 "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
            packet = {"repo": repo, "revision": revision,
                      "review_proposal": {"question": "What changed?", "citation": "seed.py:1-1", "claim": "A change"},
                      "fixture": {"assumptions": "Two measured values", "facts": [
                          {"reference": "before", "value": 4, "unit": "ms"},
                          {"reference": "after", "value": 9, "unit": "ms"}], "unavailable_fact_ids": []}}

            def write_inputs():
                case = {"root": str(root), "repository": repo, "revision": revision}
                for name, data in (("packet", packet), ("manifest", manifest)):
                    binary = json.dumps(data).encode()
                    (public.parent / f"{name}.json").write_bytes(binary)
                    case[f"{name}_sha256"] = hashlib.sha256(binary).hexdigest()
                return case

            case = write_inputs()
            self.assertEqual(validate_case(case), root)
            (public / "decoy.py").write_bytes(b"stale")
            with self.assertRaises(ValueError):
                validate_case(case)
            (public / "decoy.py").write_bytes(b"decoy.py\n")
            packet["fixture"]["expected_disposition"] = "tool_proposal"
            with self.assertRaises(ValueError):
                validate_case(write_inputs())


class GroundedDecisionTests(unittest.TestCase):
    def test_grounded_no_fit_and_source_disagreement_are_terminal(self):
        class FakeWorker:
            def __init__(self, sources, forms=("no_fit", "no_fit")):
                self.sources = iter(sources)
                self.forms = iter(forms)
                self.questions = []

            def ask(self, request):
                questions = request["questions"]
                self.questions.extend(questions)
                answers = {}
                for key, question in questions.items():
                    if key == "source":
                        answer = next(self.sources)
                    elif key == "citation":
                        answer = list(question["criteria"])[0]
                    elif key == "complete":
                        answer = 0.8
                    elif key in ("operation", "fit"):
                        answer = next(self.forms)
                    else:
                        raise AssertionError(f"unexpected request: {key}")
                    answers[key] = {"answer": answer}
                return {"answers": answers, "wall_ms": 0, "forward_ms": 0, "input_tokens": 1, "load_ms": 0}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            public = root / "holdout" / "public"
            public.mkdir(parents=True)
            manifest = []
            for name in ("seed.py", "actual.py", "decoy.py"):
                body = (name + "\nreturn count\n").encode()
                (public / name).write_bytes(body)
                manifest.append({"path": name, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
            (public.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            packet = {"review_proposal": {"question": "Compute a rate", "citation": "seed.py:1-2", "claim": "Observed counts"},
                      "fixture": {"assumptions": "Two observed quantities", "facts": [
                          {"reference": "count", "value": 10, "unit": "items"},
                          {"reference": "time", "value": 2, "unit": "seconds"}], "unavailable_fact_ids": []}}
            (public.parent / "packet.json").write_text(json.dumps(packet), encoding="utf-8")
            agreed = FakeWorker(["actual.py", "actual.py"])
            result = propose_grounded_fixture(agreed, root)
            self.assertEqual(result["selected"]["disposition"], "hold_no_fit")
            self.assertEqual(result["tool_invocations"], 0)
            self.assertNotIn("expression", agreed.questions)
            disagreed = FakeWorker(["actual.py", "decoy.py"])
            result = propose_grounded_fixture(disagreed, root)
            self.assertEqual(result["selected"]["disposition"], "review_required")
            self.assertNotIn("operation", disagreed.questions)
            three_distinct = FakeWorker(["actual.py", "actual.py"], ("no_fit", "sum", "difference"))
            result = propose_grounded_fixture(three_distinct, root)
            self.assertEqual(result["selected"]["disposition"], "review_required")
            self.assertNotIn("expression", three_distinct.questions)
            two_agree = FakeWorker(["actual.py", "actual.py"], ("no_fit", "sum", "no_fit"))
            result = propose_grounded_fixture(two_agree, root)
            self.assertEqual(result["selected"]["disposition"], "hold_no_fit")
            self.assertNotIn("expression", two_agree.questions)

    def test_public_multiscale_catalog_and_bound_excerpt(self):
        lines = [f"unrelated line {i}" for i in range(1, 201)]
        lines[44] = "def calculate_duration():"
        lines[94] = "return elapsed_seconds"
        options = citation_options("metrics.py", lines, "calculate duration elapsed seconds", "metrics.py:45-95")
        self.assertLessEqual(len(options), 26)
        self.assertIn("metrics.py:45-95", options)
        self.assertIn("metrics.py:1-200", options)
        self.assertIn("return elapsed_seconds", excerpt(lines, "elapsed seconds"))
        narrow = [key for key in options if key != "metrics.py:1-200"
                  and int(key.rsplit(":", 1)[1].split("-")[0]) <= 45
                  and int(key.rsplit("-", 1)[1]) >= 95]
        self.assertTrue(narrow)
        self.assertEqual(citation_slice("metrics.py:45-45", "metrics.py", lines), "45: def calculate_duration():")
        for invalid in ("wrong.py:1-30", "metrics.py:0-50", "metrics.py:198-201"):
            with self.assertRaises(ValueError):
                citation_slice(invalid, "metrics.py", lines)

    def test_no_fit_requires_independent_agreement(self):
        self.assertEqual(resolve_fit("no_fit", False)["disposition"], "hold_no_fit")
        self.assertEqual(resolve_fit("no_fit", True)["disposition"], "review_required")
        self.assertEqual(resolve_fit("difference", False)["disposition"], "review_required")
        self.assertIsNone(resolve_fit("sum", True))
        for invalid in (float("nan"), -1, 1.01, "no", True):
            with self.assertRaises(ValueError):
                confirmed(invalid)

    def test_grounded_missing_and_expression_must_agree(self):
        facts = {"a": {"value": 8, "unit": "ms"}, "b": {"value": 2, "unit": "ms"}}
        missing = ["start", "irrelevant"]
        catalog = {"e0": ("a", "b"), "e1": ("a", "start")}
        self.assertEqual(resolve_grounded_expression("difference", "e0", catalog, facts, missing, [], True)["disposition"], "tool_proposal")
        self.assertEqual(resolve_grounded_expression("difference", "e1", catalog, facts, missing, ["start"], True)["disposition"], "hold_missing")
        for expression, independently_missing, accept in (("e1", [], True), ("e1", ["irrelevant"], True), ("e0", ["start"], True), ("e0", [], False)):
            self.assertEqual(resolve_grounded_expression("difference", expression, catalog, facts, missing, independently_missing, accept)["disposition"], "review_required")


if __name__ == "__main__":
    unittest.main()
