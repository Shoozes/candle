"""Model-free controls for the opt-in evidence and scope gate."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.lfm3.d1_2b_genace import expression_options
from tools.lfm3.d1_2b_grounded import bind_citation, citation_options, explicit_python_branch, propose_grounded_fixture


def sha(body):
    return hashlib.sha256(body).hexdigest()


class ScriptedWorker:
    def __init__(self, answers, root):
        self.answers = {key: iter(values) for key, values in answers.items()}
        self.asked = []
        self.root = root

    def ask(self, request):
        result = {}
        state = request["state"]
        for key, question in request["questions"].items():
            self.asked.append(key)
            if key == "citation":
                for anchor in question["criteria"]:
                    path, span = anchor.rsplit(":", 1)
                    count = len((self.root / "holdout/public" / path).read_bytes().splitlines())
                    assert span != f"1-{count}", "whole-file choice escaped the strict catalog"
            if key == "scope":
                evidence = json.loads(state)
                ref = evidence["citation_binding"]["example"]
                body = (self.root / "holdout/public" / ref["path"]).read_bytes()
                lo, hi = ref["range"]
                assert sha(body) == ref["source_sha256"]
                assert sha(b"".join(body.splitlines(keepends=True)[lo - 1:hi])) == ref["span_sha256"]
            if key not in self.answers:
                raise AssertionError(f"unexpected request {key}")
            answer = next(self.answers[key])
            result[key] = {"answer": answer}
        return {"answers": result, "wall_ms": 0, "forward_ms": 0, "input_tokens": 1, "load_ms": 0}


class VerifiedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        public = self.root / "holdout/public"
        public.mkdir(parents=True)
        # Separate source identities and two real spans. Equal-valued distinct
        # fields make numerical equality insufficient to authorize an operand.
        self.files = {
            "seed.py": b"# Report observations\n# Review release counters\n",
            "actual.py": b"# utility\n\ndef report(mode, before, after):\n    if mode != 'release':\n        return None\n    return before + after\n\ndef delta(before, after):\n    return after - before\n\n# other utility\ndef helper():\n    return 1\n\n# footer\n",
            "decoy.py": b"# unrelated network code\ndef connect():\n    return True\n\n# end\n",
        }
        self.manifest = []
        for path, body in self.files.items():
            (public / path).write_bytes(body)
            self.manifest.append({"path": path, "revision": "a" * 40, "sha256": sha(body), "bytes": len(body)})
        (public.parent / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        self.packet = {"repo": "fixture/project", "revision": "a" * 40,
                       "review_proposal": {"question": "Compute a release report quantity", "citation": "seed.py:1-2", "claim": "Release report counters"},
                       "fixture": {"assumptions": "Hypothetical measurements", "facts": [
                           {"reference": "before", "value": 9, "unit": "items"},
                           {"reference": "after", "value": 9, "unit": "items"}], "unavailable_fact_ids": []}}
        self.write_packet()
        lines = self.files["actual.py"].decode().splitlines()
        catalog = citation_options("actual.py", lines, self.packet["review_proposal"]["question"] + " " + self.packet["review_proposal"]["claim"])
        self.proper = [key for key in catalog if key != f"actual.py:1-{len(lines)}"]
        self.assertGreaterEqual(len(self.proper), 2)

    def write_packet(self):
        (self.root / "holdout/packet.json").write_text(json.dumps(self.packet), encoding="utf-8")

    def expression(self, op, pair):
        options = {fact["reference"]: fact["reference"] for fact in self.packet["fixture"]["facts"]}
        options.update({ref: ref for ref in self.packet["fixture"]["unavailable_fact_ids"]})
        catalog, _ = expression_options(op, options)
        return next(key for key, value in catalog.items() if value == pair or (op == "sum" and value == pair[::-1]))

    def base(self):
        return {"source": ["actual.py", "actual.py"], "citation": [self.proper[0]],
                "support": ["complete"], "scope": ["in_scope", "in_scope"]}

    def arithmetic(self, op="sum", ordered_pair=("before", "after"), chosen_pair=None):
        reports = self.base()
        reports.update(operation=[op], fit=[op], left=[ordered_pair[0]], right=[ordered_pair[1]],
                       expression=[self.expression(op, chosen_pair or ordered_pair)], valid=[0.9])
        return reports

    def run_case(self, answers):
        worker = ScriptedWorker(answers, self.root)
        result = propose_grounded_fixture(worker, self.root, verified=True)
        self.assertEqual(result["tool_invocations"], 0)
        return result, worker.asked

    def test_sum_and_difference_equal_valued_distinct_ids(self):
        for op, pair, value in (("sum", ("before", "after"), 18), ("difference", ("after", "before"), 0)):
            with self.subTest(op=op):
                result, asked = self.run_case(self.arithmetic(op, pair))
                if op == "difference":
                    self.assertLess(asked.index("right"), asked.index("left"))
                self.assertEqual(result["selected"]["disposition"], "tool_proposal")
                self.assertEqual(result["computed_proposed_value"], value)
                self.assertEqual(result["selected"]["left"], pair[0])
                self.assertEqual(result["selected"]["right"], pair[1])
                self.assertTrue(result["operand_agreement"])
                self.assertEqual(result["scope_assessment"], "in_scope")

    def test_duplicate_and_reversed_equal_value_operands_refused(self):
        for pair in (("before", "before"), ("before", "after")):
            result, asked = self.run_case(self.arithmetic("difference", ("after", "before"), pair))
            self.assertEqual(result["selected"]["disposition"], "review_required")
            self.assertIsNone(result["computed_proposed_value"])
            self.assertNotIn("valid", asked)
        duplicated = self.arithmetic("sum", ("before", "before"))
        result, asked = self.run_case(duplicated)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertNotIn("valid", asked)

    def test_necessary_and_irrelevant_missing_are_distinct(self):
        self.packet["fixture"]["unavailable_fact_ids"] = ["necessary", "irrelevant"]
        self.write_packet()
        missing = self.base()
        missing.update(operation=["difference"], fit=["difference"], missing=["necessary", "necessary"])
        result, asked = self.run_case(missing)
        self.assertEqual(result["selected"]["disposition"], "hold_missing")
        self.assertEqual(result["selected"]["missing"], ["necessary"])
        self.assertNotIn("expression", asked)
        missing["missing"] = ["necessary", "irrelevant"]
        result, _ = self.run_case(missing)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        irrelevant = self.arithmetic("difference", ("after", "before"))
        irrelevant["missing"] = ["none", "none"]
        result, _ = self.run_case(irrelevant)
        self.assertEqual(result["selected"]["disposition"], "tool_proposal")

    def test_unsupported_scope_and_operation_stop_before_operands(self):
        denied_scope = self.base()
        denied_scope["scope"] = ["unsupported_scope", "unsupported_scope"]
        result, asked = self.run_case(denied_scope)
        self.assertEqual(result["selected"]["disposition"], "hold_no_fit")
        self.assertNotIn("operation", asked)
        denied_scope["scope"] = ["in_scope", "unsupported_scope"]
        result, asked = self.run_case(denied_scope)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertNotIn("operation", asked)
        unsupported = self.base()
        unsupported.update(operation=["no_fit"], fit=["no_fit"])
        result, asked = self.run_case(unsupported)
        self.assertEqual(result["selected"]["disposition"], "hold_no_fit")
        self.assertNotIn("expression", asked)

    def test_rejected_citation_never_becomes_a_whole_file_claim(self):
        bad = self.base()
        bad.update(citation=self.proper[:2], support=["partial", "unrelated"])
        result, asked = self.run_case(bad)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertEqual(result["rejected_citations"], self.proper[:2])
        self.assertIn(result["selected"]["example_anchor"], self.proper)
        self.assertFalse(result["citation_fallback"])
        self.assertNotIn("scope", asked)
        self.assertNotIn("operation", asked)
        repaired = self.arithmetic()
        repaired.update(citation=self.proper[:2], support=["partial", "complete"])
        result, asked = self.run_case(repaired)
        self.assertEqual(result["selected"]["disposition"], "tool_proposal")
        self.assertEqual(result["selected"]["example_anchor"], self.proper[1])
        self.assertEqual(result["rejected_citations"], self.proper[:1])
        self.assertEqual(asked.count("support"), 2)

    def test_wrong_source_or_unbound_span_cannot_propose(self):
        wrong = self.base()
        wrong["source"] = ["actual.py", "decoy.py"]
        candidates = citation_options("decoy.py", self.files["decoy.py"].decode().splitlines(), "release report")
        wrong["citation"] = [next(key for key in candidates if key != "decoy.py:1-5")]
        result, asked = self.run_case(wrong)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertNotIn("scope", asked)
        invalid = self.base()
        for anchor in ("actual.py:0-5", "actual.py:1-16", "decoy.py:1-2"):
            invalid["citation"] = [anchor]
            with self.assertRaises(ValueError):
                self.run_case(invalid)

    def test_explicit_python_branch_checks_public_condition(self):
        lines = ["def decide(data):", "    mode = data['mode']", "    if mode == 'local':",
                 "        return 'local cached entries'", "    else:", "        return 'remote response errors'"]
        state = {"requested_quantity": "Remote response error count", "assumptions": "Both inputs use mode=local."}
        calls = []

        def answer(selected):
            def ask(context, questions):
                calls.append(questions["branch"]["criteria"])
                self.assertNotIn("assumptions", context)
                return {"branch": selected}
            return ask

        denied = explicit_python_branch(answer("if_branch"), state, "demo.py", lines, "demo.py:1-6")
        self.assertEqual(denied["disposition"], "hold_no_fit")
        self.assertIn("response error", denied["branch_evidence"]["literal_phrase_matches"]["else_branch"])
        self.assertFalse(calls, "excluded literal branch must refuse before a model selection")
        active = {**state, "assumptions": "Both inputs use mode=remote."}
        self.assertIsNone(explicit_python_branch(answer("else_branch"), active, "demo.py", lines, "demo.py:1-6"))
        self.assertIn("remote response errors", calls[-1]["else_branch"])
        self.assertEqual(explicit_python_branch(answer("if_branch"), active, "demo.py", lines,
                         "demo.py:1-6")["disposition"], "review_required")
        with self.assertRaises(ValueError):
            explicit_python_branch(answer("unbound"), active, "demo.py", lines, "demo.py:1-6")
        ambiguous = {**state, "requested_quantity": "Compare cached entries and response errors"}
        self.assertEqual(explicit_python_branch(answer("else_branch"), ambiguous, "demo.py", lines,
                         "demo.py:1-6")["disposition"], "review_required")
        self.assertIsNone(explicit_python_branch(answer("else_branch"), {**state, "assumptions": "No explicit mode."},
                        "demo.py", lines, "demo.py:1-6"))
        self.assertIsNone(explicit_python_branch(answer("else_branch"), state, "demo.ts", lines, "demo.ts:1-6"))

    def test_span_binding_uses_raw_bytes_and_rejects_mutation(self):
        public = self.root / "holdout/public"
        entry = self.manifest[1]
        actual = bind_citation("actual.py:3-6", entry, public)
        self.assertEqual(actual["span_sha256"], sha(b"".join(self.files["actual.py"].splitlines(keepends=True)[2:6])))
        with self.assertRaises(ValueError):
            bind_citation("actual.py:3-99", entry, public)
        (public / "actual.py").write_bytes(b"stale source\n")
        with self.assertRaises(ValueError):
            bind_citation("actual.py:3-6", entry, public)


if __name__ == "__main__":
    unittest.main()
