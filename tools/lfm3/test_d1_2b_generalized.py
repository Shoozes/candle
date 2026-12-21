"""Development-only tests for the generalized public witness and shared guard."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.lfm3.d1_2b_generalized_witness import (generalized_binding, generalized_intent,
    python_observations, explicit_intent, role_intent)
from tools.lfm3.d1_2b_guarded import propose_guarded_fixture
from tools.lfm3.d1_2b_genuni import read, synthetic_cases
from tools.lfm3.test_d1_2b_guarded import GuardTeacher


def packet(question, names, assumptions="Observations are from disjoint batches."):
    return {"review_proposal": {"question": question}, "fixture": {"assumptions": assumptions,
                    "facts": [{"reference": name, "value": 7, "unit": "items"} for name in names],
                    "unavailable_fact_ids": []}}


class GeneralizedTests(unittest.TestCase):
    def test_explicit_expression_binds_identity_and_direction(self):
        fields = ["blue.delivered_items", "gold.delivered_items", "silver.delivered_items"]
        p = packet("Subtract gold.delivered_items from blue.delivered_items.", fields)
        self.assertEqual(explicit_intent(p).pair, (fields[0], fields[1]))
        p = packet("Compute the sum of blue.delivered_items and gold.delivered_items.", fields)
        intent = explicit_intent(p)
        self.assertEqual((intent.operation, intent.pair), ("sum", tuple(fields[:2])))
        for question in ("Compute the sum of blue.delivered_items and silver.delivered_items and gold.delivered_items.",
                         "Compute delivered_items plus gold.delivered_items.",
                         "Subtract gold.delivered_items from gold.delivered_items."):
            self.assertIsNone(explicit_intent(packet(question, fields)))

    def test_named_roles_use_public_field_and_group_names(self):
        fields = ["alpha.completed_tasks", "omega.completed_tasks", "omega.skipped_tasks"]
        p = packet("What is the combined count of completed tasks from the Alpha and Omega groups?", fields)
        self.assertEqual(role_intent(p).pair, tuple(fields[:2]))
        for assumptions in ("The groups may overlap.", "The groups are disjoint. Their observations overlap.",
                            "The groups are disjoint only if deduplicated.", "There is no evidence of disjointness."):
            p["fixture"]["assumptions"] = assumptions
            self.assertIsNone(role_intent(p))
        self.assertIsNone(role_intent(packet("Compute combined completed tasks and skipped tasks from Alpha and Omega groups.", fields)))

    def test_temporal_named_observation_does_not_consume_unrelated_missing_fact(self):
        p = packet("By how much did the rejected item count rise from the start to the finish snapshot?",
                   ["start.rejected_items", "finish.accepted_items"], "One ledger, no reset.")
        p["fixture"]["unavailable_fact_ids"] = ["finish.rejected_items", "start.accepted_items"]
        self.assertEqual(role_intent(p).pair, ("finish.rejected_items", "start.rejected_items"))
        p["fixture"]["assumptions"] = "One ledger reset between snapshots."
        self.assertIsNone(role_intent(p))

    def test_straight_line_return_proves_actual_count_predicate(self):
        def observed(expression, before="", after=""):
            source = "def report(rows):\n" + before + f"    removed_items = {expression}\n" + after + "    return result\n"
            return {item.name for item in python_observations(source.splitlines())}
        valid = '    result = {"removed_items": removed_items}\n'
        self.assertIn(("removed", "item"), observed("sum(1 for row in rows if row.removed)", after=valid))
        for expression in ('sum(1 for row in rows if not row.removed)', 'sum(1 for row in rows if row.pending)',
                           'len(rows)', '5', '"removed items"'):
            self.assertFalse(observed(expression, after=valid), expression)
        self.assertFalse(observed("sum(1 for row in rows if row.removed)", before=valid))
        self.assertFalse(observed("sum(1 for row in rows if row.removed)", after=valid + '    result = {"pending": 0}\n'))
        self.assertFalse(observed("sum(1 for row in rows if row.removed)", after=valid + '    if rows:\n        result = {"pending": 0}\n'))

    def test_accessor_and_label_are_distinct_source_evidence(self):
        p = packet("Compute the increase in delivered items from before to after.",
                   ["before.delivered_items", "after.delivered_items"])
        src = "class Ledger:\n    def snapshot(self):\n        return self.delivered_items\n"
        intent, witness = generalized_binding(p, "ledger.py", src.splitlines())
        self.assertEqual(intent.pair, ("after.delivered_items", "before.delivered_items"))
        self.assertEqual(witness["range"], [2, 3])
        _, witness = generalized_binding(p, "label.py", ['def label():', '    return "delivered items"'])
        self.assertIsNone(witness)

    def test_source_formula_must_bind_distinct_same_window_operands(self):
        p = packet("Find the margin amount calculation. Compute margin amount for the cycle.",
                   ["cycle.credit_amount", "cycle.debit_amount", "older.debit_amount"])
        src = "impl Account {\n    pub fn margin_amount(&self) -> i64 {\n        self.credit_amount - self.debit_amount\n    }\n}\n"
        intent, witness = generalized_binding(p, "account.rs", src.splitlines())
        self.assertEqual(intent.pair, ("cycle.credit_amount", "cycle.debit_amount"))
        self.assertEqual(witness["range"], [2, 4])
        p["fixture"]["facts"].append({"reference": "older.credit_amount", "unit": "items", "value": 7})
        self.assertEqual(generalized_binding(p, "account.rs", src.splitlines()), (None, None))

    def test_unrelated_request_and_multiple_operations_do_not_borrow_authority(self):
        names = ["before.delivered_items", "after.delivered_items"]
        p = packet("Compute the increase in delivered items and calculate the increase in pending items.", names)
        self.assertEqual(generalized_binding(p, "ledger.py", ['def snapshot(rows):', '    return {"delivered_items": rows.delivered_items}']), (None, None))
        p = packet("What is the combined missing items from before and after groups?", names)
        self.assertIsNone(generalized_intent(p))

    def test_new_policy_rechecks_unselected_authenticated_source_at_confirmation(self):
        with tempfile.TemporaryDirectory() as temp:
            cases = list(synthetic_cases(Path(temp)))
            case, target, _, annotation = next(row for row in cases if row[0]["id"] == "syn-archive-audit-equal")
            root = Path(case["root"])
            p = read(root/"holdout/packet.json")
            files = {entry["path"]: (root/"holdout/public"/entry["path"]).read_bytes() for entry in read(root/"holdout/manifest.json")}
            decoy = next(path for path in files if path not in (target["seed"]["path"], target["example"]["path"]))

            class MutatingTeacher(GuardTeacher):
                def ask(self, request):
                    response = super().ask(request)
                    if "guarded_confirm" in request["questions"]:
                        path = root/"holdout/public"/decoy
                        path.write_bytes(path.read_bytes()+b"\n")
                    return response

            worker = MutatingTeacher(case, p, target, annotation, files, overrides={"scope": ["insufficient_evidence", "in_scope"]})
            with patch("subprocess.Popen", side_effect=AssertionError("native or actual tool launch prohibited")):
                with self.assertRaisesRegex(ValueError, "source no longer matches manifest"):
                    propose_guarded_fixture(worker, root, generalized=True)


if __name__ == "__main__":
    unittest.main()
