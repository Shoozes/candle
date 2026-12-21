"""Actual v5 plus independent guarded host paths, without model execution."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools.lfm3.d1_2b_genuni import Teacher, evaluate_proposal, read, synthetic_cases
from tools.lfm3.d1_2b_guarded import propose_guarded_fixture
from tools.lfm3.d1_2b_public_witness import observation_intent, public_source_witness


class GuardTeacher(Teacher):
    """Dev-only actual request delivery; overrides supply deliberately bad votes."""

    def __init__(self, *args, overrides=None, confirmation=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.overrides = {key: iter(values) for key, values in (overrides or {}).items()}
        self.confirmation = confirmation
        self.wire_records = []

    def ask(self, request):
        if "guarded_confirm" in request["questions"]:
            response = {"answers": {"guarded_confirm": {"answer": 0.9 if self.confirmation else 0.1}},
                        "wall_ms": 0, "forward_ms": 0, "input_tokens": 1, "load_ms": 0}
        else:
            response = super().ask(request)
        # Overrides reflect native responses, not labels or training targets.
        for key in request["questions"]:
            if key in self.overrides:
                response["answers"][key]["answer"] = next(self.overrides[key], response["answers"][key]["answer"])
        self.wire_records.append((request, response))
        return response


def wrong_arithmetic(packet, target, annotation):
    """Hypothetical model consensus on two observed values during an abstention."""
    observed = packet["fixture"]["facts"]
    first, second = observed[:2]
    wrong = {**target, "expected_disposition": "tool_proposal", "expected_operation": "sum",
             "expected_left": first["reference"], "expected_right": second["reference"],
             "expected_value": first["value"] + second["value"], "expected_missing": []}
    return wrong, {**annotation, "scope": "in_scope", "operation": "sum"}


class GuardedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.cases = {case["id"]: (case, target, annotation) for case, target, _, annotation in synthetic_cases(Path(cls.temp.name))}

    def fixture(self, suffix, group="archive-audit"):
        case, target, annotation = self.cases[f"syn-{group}-{suffix}"]
        root = Path(case["root"])
        packet = read(root / "holdout/packet.json")
        manifest = read(root / "holdout/manifest.json")
        files = {entry["path"]: (root / "holdout/public" / entry["path"]).read_bytes() for entry in manifest}
        return case, packet, target, annotation, files

    def invoke(self, case, teacher):
        with patch("subprocess.Popen", side_effect=AssertionError("model or tool launch outside proof")):
            result = propose_guarded_fixture(teacher, Path(case["root"]))
        self.assertEqual(result["tool_invocations"], 0)
        return result

    def test_unanimous_wrong_prose_scope_refused_across_languages(self):
        for group in ("archive-audit", "dispatch-receipts", "quota-meter"):
            with self.subTest(group=group):
                case, packet, target, annotation, files = self.fixture("excluded-prose", group)
                wrong, false_scope = wrong_arithmetic(packet, target, annotation)
                result = self.invoke(case, GuardTeacher(case, packet, wrong, false_scope, files))
                self.assertEqual(result["verified_disposition"], "tool_proposal")
                self.assertEqual(result["selected"]["disposition"], "hold_no_fit")
                self.assertTrue(evaluate_proposal(result["selected"], result["computed_proposed_value"], packet, target, files)["precise"])

    def test_unanimous_wrong_order_refused(self):
        case, packet, target, annotation, files = self.fixture("increase")
        wrong_pair = target["expected_right"], target["expected_left"]
        worker = GuardTeacher(case, packet, target, annotation, files, wrong_pair=wrong_pair, overrides={"valid": [0.99]})
        result = self.invoke(case, worker)
        self.assertEqual(result["verified_disposition"], "tool_proposal")
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertIsNone(result["computed_proposed_value"])

    def test_role_disagreement_recovery_and_negative_confirmation(self):
        case, packet, target, annotation, files = self.fixture("increase")
        roles = {"right": [target["expected_left"]], "left": [target["expected_right"]]}
        for confirmation in (True, False):
            result = self.invoke(case, GuardTeacher(case, packet, target, annotation, files, overrides=roles, confirmation=confirmation))
            self.assertEqual(result["verified_disposition"], "review_required")
            self.assertEqual(result["selected"]["disposition"], "tool_proposal" if confirmation else "review_required")

    def test_no_fit_misclassification_recovers_exact_missing(self):
        case, packet, target, annotation, files = self.fixture("missing")
        incorrect = {**annotation, "operation": "no_fit"}
        worker = GuardTeacher(case, packet, target, incorrect, files)
        result = self.invoke(case, worker)
        self.assertEqual(result["verified_disposition"], "hold_no_fit")
        self.assertEqual(result["selected"]["disposition"], "hold_missing")
        self.assertEqual(result["selected"]["missing"], target["expected_missing"])

    def test_external_aggregate_scope_disagreement_recovers(self):
        case, packet, target, annotation, files = self.fixture("equal")
        result = self.invoke(case, GuardTeacher(case, packet, target, annotation, files,
                                                overrides={"scope": ["insufficient_evidence", "in_scope"]}))
        self.assertEqual(result["verified_disposition"], "review_required")
        self.assertTrue(evaluate_proposal(result["selected"], result["computed_proposed_value"], packet, target, files)["precise"])

    def test_deficient_scope_unknown_does_not_propose(self):
        case, packet, target, annotation, files = self.fixture("unknown", "dispatch-receipts")
        wrong, false_scope = wrong_arithmetic(packet, target, annotation)
        result = self.invoke(case, GuardTeacher(case, packet, wrong, false_scope, files))
        self.assertEqual(result["verified_disposition"], "tool_proposal")
        self.assertEqual(result["selected"]["disposition"], "review_required")

    def test_conditional_source_case_and_comment_decoy(self):
        case, packet, target, _, files = self.fixture("active")
        intent = observation_intent(packet)
        path = target["example"]["path"]
        lines = files[path].decode().splitlines()
        packet["fixture"]["assumptions"] = "Both runs use mode=RESTORE."
        witness = public_source_witness(packet, path, lines, intent)
        self.assertEqual(witness["scope"], "unsupported_scope")
        decoy = ["# archive checksum mismatch", "def show(mode):", "    return {'preview': 0}"]
        self.assertIsNone(public_source_witness(packet, "other.py", decoy, intent))

    def test_unrecognized_conditional_output_is_not_unconditional_evidence(self):
        _, packet, _, _, _ = self.fixture("increase")
        intent = observation_intent(packet)
        python = ["def snapshot(enabled, observed):", "    if enabled:",
                  "        return {'invalid_archives': observed['invalid_archives']}",
                  "    return {'preview': 0}"]
        typescript = ["export function snapshot(enabled: boolean, count: number) {", "  if (enabled) {",
                      "    return { invalid_archives: count };", "  }", "  return { preview: 0 };", "}"]
        self.assertIsNone(public_source_witness(packet, "conditional.py", python, intent))
        self.assertIsNone(public_source_witness(packet, "conditional.ts", typescript, intent))

    def test_literal_mode_nested_in_unproven_condition_is_not_authority(self):
        _, packet, _, _, _ = self.fixture("active")
        intent = observation_intent(packet)
        python = ["def snapshot(enabled, mode):", "    if enabled:", "        if mode == 'restore':",
                  "            return {'archive checksum mismatch': 1}", "        else:",
                  "            return {'preview': 0}", "    return {'preview': 0}"]
        typescript = ["export function snapshot(mode: string, enabled: boolean) {", "  if (enabled) {",
                      '    if (mode === "restore") {', '      return { message: "archive checksum mismatch" };',
                      "    } else {", "      return { preview: 0 };", "    }", "  }", "  return { preview: 0 };", "}"]
        self.assertIsNone(public_source_witness(packet, "nested.py", python, intent))
        self.assertIsNone(public_source_witness(packet, "nested.ts", typescript, intent))

    def test_conflicting_direction_and_ambiguous_pairs_unresolved(self):
        _, packet, _, _, _ = self.fixture("increase")
        packet["review_proposal"]["question"] = "Compute the increase using before minus after."
        self.assertIsNone(observation_intent(packet))
        _, packet, _, _, _ = self.fixture("equal")
        packet["fixture"]["facts"].append({"reference": "third_run.invalid_archives", "value": 4, "unit": "archives"})
        self.assertIsNone(observation_intent(packet))

    def test_overlap_and_negated_mode_refuse_independent_authority(self):
        _, packet, _, _, _ = self.fixture("equal")
        packet["fixture"]["assumptions"] = "The supplied observations are not disjoint; the runs may overlap."
        self.assertIsNone(observation_intent(packet))
        _, packet, target, _, files = self.fixture("active")
        path = target["example"]["path"]
        lines = files[path].decode().splitlines()
        for assumptions in ("Both runs do not use the restore mode.", "Both runs may use the restore mode.",
                            "Both runs use mode=restore and mode=inspect.",
                            "Both runs use mode=restore in documentation, not in execution. The actual mode is unknown."):
            packet["fixture"]["assumptions"] = assumptions + " The two counts are disjoint."
            witness = public_source_witness(packet, path, lines, observation_intent(packet))
            self.assertEqual(witness["scope"], "insufficient_evidence")

    def test_explicit_unrelated_quantity_does_not_borrow_source_metric(self):
        for suffix, request in (("increase", "Determine the increase in scanned_archives from before to after."),
                                ("equal", "Determine the combined scanned_archives from two disjoint snapshots."),
                                ("increase", "Determine the increase in invalid_archives and scanned_archives from before to after."),
                                ("increase", "Determine the increase in invalid_archives, scanned_archives from before to after."),
                                ("equal", "Determine the combined invalid_archives and unreported checks from two disjoint snapshots.")):
            case, packet, target, annotation, files = self.fixture(suffix)
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as scratch:
                destination = Path(scratch) / "case"
                shutil.copytree(case["root"], destination)
                adjusted = {**case, "root": str(destination)}
                packet["review_proposal"]["question"] = "Find the separate source that exposes invalid_archives. " + request
                (destination / "holdout/packet.json").write_text(json.dumps(packet), encoding="utf-8")
                self.assertIsNone(observation_intent(packet))
                result = self.invoke(adjusted, GuardTeacher(adjusted, packet, target, annotation, files))
                self.assertEqual(result["selected"]["disposition"], "review_required")
                self.assertIsNone(result["computed_proposed_value"])

    def test_wrong_order_equal_numeric_result_still_refuses(self):
        case, packet, target, annotation, files = self.fixture("increase")
        with tempfile.TemporaryDirectory() as scratch:
            destination = Path(scratch) / "case"
            shutil.copytree(case["root"], destination)
            adjusted = {**case, "root": str(destination)}
            facts = packet["fixture"]["facts"]
            facts[1]["value"] = facts[0]["value"]
            (destination / "holdout/packet.json").write_text(json.dumps(packet), encoding="utf-8")
            target = {**target, "expected_value": 0}
            worker = GuardTeacher(adjusted, packet, target, annotation, files,
                                  wrong_pair=(target["expected_right"], target["expected_left"]), overrides={"valid": [0.99]})
            result = self.invoke(adjusted, worker)
            self.assertEqual(result["verified_disposition"], "tool_proposal")
            self.assertEqual(result["selected"]["disposition"], "review_required")
            self.assertIsNone(result["computed_proposed_value"])

    def test_duplicate_operand_consensus_refused(self):
        case, packet, target, annotation, files = self.fixture("equal")
        operand = target["expected_left"]
        worker = GuardTeacher(case, packet, target, annotation, files,
                              wrong_pair=(operand, operand), overrides={"valid": [0.99]})
        result = self.invoke(case, worker)
        self.assertEqual(result["selected"]["disposition"], "review_required")
        self.assertIsNone(result["computed_proposed_value"])

    def test_overlap_and_negated_mode_reject_actual_advisory_proposals(self):
        for suffix, assumptions in (("equal", "The two snapshots are not disjoint and may overlap."),
                                    ("active", "Both runs do not use the restore mode. The two counts are disjoint.")):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as scratch:
                case, packet, target, annotation, files = self.fixture(suffix)
                destination = Path(scratch) / "case"
                shutil.copytree(case["root"], destination)
                adjusted = {**case, "root": str(destination)}
                packet["fixture"]["assumptions"] = assumptions
                (destination / "holdout/packet.json").write_text(json.dumps(packet), encoding="utf-8")
                result = self.invoke(adjusted, GuardTeacher(adjusted, packet, target, annotation, files))
                self.assertEqual(result["verified_disposition"], "tool_proposal")
                self.assertEqual(result["selected"]["disposition"], "review_required")
                self.assertIsNone(result["computed_proposed_value"])

    def test_source_mutation_after_verified_confirmation_refuses(self):
        case, packet, target, annotation, files = self.fixture("equal")
        with tempfile.TemporaryDirectory() as scratch:
            destination = Path(scratch) / "case"
            shutil.copytree(case["root"], destination)
            adjusted = {**case, "root": str(destination)}
            path = destination / "holdout/public" / target["example"]["path"]

            class MutatingTeacher(GuardTeacher):
                def ask(self, request):
                    response = super().ask(request)
                    if "valid" in request["questions"]:
                        path.write_bytes(path.read_bytes() + b"\n# changed after source binding\n")
                    return response

            with self.assertRaisesRegex(ValueError, "source no longer matches manifest"):
                self.invoke(adjusted, MutatingTeacher(adjusted, packet, target, annotation, files))

    def test_guarded_confirmation_rechecks_all_bound_inputs(self):
        for relative in ("packet.json", "manifest.json", "source", "seed"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as scratch:
                case, packet, target, annotation, files = self.fixture("equal")
                destination = Path(scratch) / "case"
                shutil.copytree(case["root"], destination)
                adjusted = {**case, "root": str(destination)}
                names = {"source": "public/" + target["example"]["path"],
                         "seed": "public/" + target["seed"]["path"]}
                path = destination / "holdout" / names.get(relative, relative)

                class MutatingTeacher(GuardTeacher):
                    def ask(self, request):
                        response = super().ask(request)
                        if "guarded_confirm" in request["questions"]:
                            path.write_bytes(path.read_bytes() + b"\n")
                        return response

                worker = MutatingTeacher(adjusted, packet, target, annotation, files,
                                         overrides={"scope": ["insufficient_evidence", "in_scope"]})
                with self.assertRaisesRegex(ValueError, "changed during decision|source no longer matches manifest"):
                    self.invoke(adjusted, worker)


if __name__ == "__main__":
    unittest.main()
