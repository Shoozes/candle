import unittest

from tools.lfm3.d1_2b_genace import expression_options, resolve_expression, resolve_missing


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


if __name__ == "__main__":
    unittest.main()
