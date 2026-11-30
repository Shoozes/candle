"""Model-free checks for the FFN evaluation and development admission."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import ffn_chat_quality as chat
from . import ffn_parsing_diagnostic as diagnostic
from . import ffn_prompt_breadth as breadth
from . import ffn_prompt_control as prompt_control
from . import ffn_w3_recovery as recovery


def rows():
    return [{"id": family, "family": family, "outcome": "exact", "choice_nll": 0.5} for family in chat.FAMILIES]


class EvaluationTest(unittest.TestCase):
    def test_breadth_pair_adds_only_key_names_and_types(self):
        case = {"id": "duration", "facts": "Duration: 14 ms.", "task": "Report duration and unit.",
                "key_types": {"duration": "integer", "unit": "string"}, "expected": {"duration": 14, "unit": "ms"}}
        prompts = breadth.paired_prompts(case)
        self.assertEqual(prompts["ordinary"][:-1], prompts["required"].split(", with exactly these required keys:")[0])
        self.assertIn('"unit" (string)', prompts["required"])
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            breadth.paired_prompts(dict(case, key_types={"unit": "string"}))

    def test_breadth_lock_refuses_mismatched_pairs_with_valid_arm_counts(self):
        cases = []
        for family in chat.FAMILIES:
            for index, order in enumerate((breadth.ARMS, breadth.ARMS[::-1])):
                pair = f"{family}-{index}"
                expected = {"answer": index}
                prompts = breadth.paired_prompts({"id": pair, "facts": f"Value is {index}.",
                                                 "task": "Report the value.", "expected": expected,
                                                 "key_types": {"answer": "integer"}})
                cases.extend({"id": f"{pair}.{arm}", "pair": pair, "family": family, "arm": arm,
                              "expected": expected, "prompt": prompts[arm]} for arm in order)
        lock = {"profile": breadth.PROFILE, "development": cases}
        with patch.object(breadth.chat, "checked_lock", return_value=lock):
            self.assertEqual(breadth.locked_cases(None), cases)
            for change, message in (
                ({"pair": "unrelated"}, "unmatched"),
                ({"expected": {"answer": False}}, "differs beyond"),
                ({"prompt": cases[1]["prompt"].replace("Value is 0", "Value is 1")}, "differs beyond"),
            ):
                with self.subTest(change=change):
                    lock["development"] = [cases[0], dict(cases[1], **change), *cases[2:]]
                    with self.assertRaisesRegex(ValueError, message):
                        breadth.locked_cases(None)
            lock["development"] = [cases[1], cases[0], *cases[2:]]
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                breadth.locked_cases(None)

    def test_breadth_diagnostics_separate_missing_extra_and_prose(self):
        case = {"id": "call.required", "pair": "call", "arm": "required", "family": "tool-arguments",
                "expected": {"tool": "inspect", "arguments": {"unit": "ms", "value": 14}}}
        text = 'Answer: {"tool":"inspect","arguments":{"value":14,"scale":"ms"}}'
        report = breadth.grade(case, text, [], True)
        self.assertEqual(report["outcome"], "malformed")
        self.assertEqual(report["missing_fields"], ["/arguments/unit"])
        self.assertEqual(report["extra_fields"], ["/arguments/scale"])
        self.assertTrue(report["extra_text"])
        self.assertEqual(breadth.grade(case, '{"tool":', [], False)["missing_fields"], None)

    def test_required_key_intervention_replaces_only_one_instruction(self):
        variant = {"id": "record", "replace": "Return JSON.",
                   "with": 'Return exactly one object with key "unit" (string).'}
        result = prompt_control.apply_instruction("Return JSON. Duration: 14 ms.", variant)
        self.assertEqual(result, variant["with"] + " Duration: 14 ms.")
        for invalid in ("Duration: 14 ms.", "Return JSON. Return JSON. Duration: 14 ms."):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "uniquely replace"):
                prompt_control.apply_instruction(invalid, variant)

    def test_parsing_diagnostic_scores_two_prefixes_against_one_generation(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens):
                return SimpleNamespace(ids=list(map(ord, text)))

        case = {"id": "signed", "family": "parsing", "rendered": "prompt", "ids": list(map(ord, "prompt"))}
        expected = {"debit": -14, "account": "A"}
        alternative = dict(expected, debit=14)
        case["orders"] = {
            "authored": diagnostic.ordered_choice(Tokenizer(), case, expected, alternative, sort_keys=False),
            "sorted": diagnostic.ordered_choice(Tokenizer(), case, expected, alternative, sort_keys=True),
        }
        self.assertNotEqual(case["orders"]["authored"]["prefix"], case["orders"]["sorted"]["prefix"])
        generation = {"text": '{"debit":-14,"account":"A"}', "outcome": "exact"}
        seen = []

        def choice(ids, tokens):
            seen.append((ids, tokens))
            return (-2.0, -1.0) if len(seen) == 1 else (-1.0, -2.0)

        row = diagnostic.score(case, generation, choice)
        self.assertEqual(row["generation"], generation)
        self.assertEqual(row["orders"]["authored"]["margin"], -1.0)
        self.assertEqual(row["orders"]["sorted"]["margin"], 1.0)
        self.assertEqual(seen, [(case["ids"] + order["prefix"], order["choice_ids"])
                                for order in case["orders"].values()])

    def test_generation_grades_order_missing_key_and_wrong_sign_separately(self):
        case = {"expected": {"debit": -14, "unit": "USD"}}
        self.assertEqual(chat.outcome(case, '{"unit":"USD","debit":-14}', True), "exact")
        self.assertEqual(chat.outcome(case, '{"debit":-14}', True), "schema_mismatch")
        self.assertEqual(chat.outcome(case, '{"debit":14,"unit":"USD"}', True), "wrong_value")

    def test_calibration_uses_frozen_answer_tokens_after_key_sort(self):
        case = {"id": "signed", "ids": [10, 20], "prefix": [30], "choice_ids": [40, 41],
                "answer_ids": [30, 40, 50], "expected": {"unit": "USD", "debit": -14}}
        locked = json.loads(json.dumps(case, sort_keys=True))
        self.assertEqual(list(locked["expected"]), ["debit", "unit"])
        self.assertEqual(recovery.answer_positions(locked), ([10, 20, 30, 40], slice(1, 4)))
        with self.assertRaisesRegex(ValueError, "invalid parsing calibration token boundary"):
            recovery.answer_positions(dict(locked, answer_ids=[30, 41, 50]))
        del locked["answer_ids"]
        with self.assertRaisesRegex(ValueError, "refreeze"):
            recovery.answer_positions(locked)

    def test_development_admission_requires_the_complete_ordered_lock_inventory(self):
        args = SimpleNamespace(lock=Path("lock"), retuned=Path("w3.ptq1"), development=Path("report"))
        lock_id = {"bytes": 256, "sha256": "0" * 64}
        lock = {"schema": chat.LOCK_SCHEMA, "development": rows()}
        payload = {"bytes": chat.PACKED["bytes"], "sha256": "1" * 64}
        previous = rows()
        candidate = [dict(row, choice_nll=0.4) for row in previous]
        report = {"schema": recovery.DEVELOPMENT_SCHEMA, "policy": recovery.POLICY, "input_lock": lock_id,
                  "payload": payload, "original_payload": chat.PACKED, "weights": chat.WEIGHTS,
                  "previous": previous, "candidate": candidate, "admission": recovery.admission(previous, candidate)}
        documents = {args.lock: (lock, lock_id["sha256"]), args.development: (report, "report-digest")}
        with patch.object(recovery, "read_object", side_effect=documents.__getitem__), patch.object(
                recovery, "identity", side_effect={args.lock: lock_id, args.retuned: payload}.__getitem__):
            recovery.check_development(args)
            for indices in ([1], [0, 1, 1, 3], [1, 0, 2, 3]):
                with self.subTest(indices=indices):
                    report["previous"] = [previous[i] for i in indices]
                    report["candidate"] = [candidate[i] for i in indices]
                    report["admission"] = recovery.admission(report["previous"], report["candidate"])
                    with self.assertRaisesRegex(ValueError, "incomplete or reordered cases"):
                        recovery.check_development(args)
            report["previous"] = [previous[0], dict(previous[1], id="other"), *previous[2:]]
            report["candidate"] = [candidate[0], dict(candidate[1], id="other"), *candidate[2:]]
            report["admission"] = recovery.admission(report["previous"], report["candidate"])
            with self.assertRaisesRegex(ValueError, "incomplete or reordered cases"):
                recovery.check_development(args)

    def test_comparison_rejects_changed_model_payload_and_server_identities(self):
        args = SimpleNamespace(lock=Path("lock"), reference=Path("ref"), reference_repeat=Path("ref-repeat"),
                               q4=Path("q4"), q4_repeat=Path("q4-repeat"))
        seal = {"bytes": 256, "sha256": "0" * 64}
        header = {"schema": chat.REPORT_SCHEMA, "split": "held_out", "input_lock": seal}
        reference = dict(header, weights=chat.WEIGHTS, candidate_payload=chat.PACKED,
                         teacher=rows(), candidate=rows())
        q4 = dict(header, weights=chat.CHECKPOINT, server={"bytes": 128, "sha256": "2" * 64}, q4=rows())
        documents = {args.lock: ({"schema": chat.LOCK_SCHEMA, "held_out": rows()}, "lock-digest"),
                     args.reference: (reference, "ref-digest"), args.q4: (q4, "q4-digest"),
                     args.reference_repeat: (deepcopy(reference), "repeat-ref-digest"),
                     args.q4_repeat: (deepcopy(q4), "repeat-q4-digest")}
        with patch.object(chat, "read_object", side_effect=documents.__getitem__), patch.object(chat, "identity", return_value=seal):
            self.assertTrue(chat.compare(args)["repeat_exact"])
            for path, field, error in (
                (args.reference_repeat, "candidate_payload", "different or invalid w3 payload"),
                (args.reference_repeat, "weights", "different evaluation weights"),
                (args.q4_repeat, "weights", "different evaluation weights"),
                (args.q4_repeat, "server", "different server binary"),
            ):
                with self.subTest(field=field, path=path):
                    original = documents[path][0][field]
                    documents[path][0][field] = dict(original, sha256="3" * 64)
                    with self.assertRaisesRegex(ValueError, error):
                        chat.compare(args)
                    documents[path][0][field] = original


if __name__ == "__main__":
    unittest.main()
