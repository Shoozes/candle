import unittest

from route_census import score


class RouteCensusTests(unittest.TestCase):
    def setUp(self):
        families = (None, None, "bird", "bird", "fish", "fish")
        self.protocol = {"packet_experts": [42, 90, 5, 8], "cases": []}
        self.traces = []
        for index, family in enumerate(families):
            case = {"id": f"case-{index}", "family": family, "prompt_ids": [70, index],
                    "expected_prefix_ids": [100, 101], "max_new_tokens": 5}
            self.protocol["cases"].append(case)
            hashes = [str(n) * 64 for n in range(4)]
            trace = {"id": case["id"], "prompt_ids": case["prompt_ids"], "eos": 110,
                     "generated_ids": [100, 101, 102], "logits_sha256": hashes,
                     "decode_router_rows": []}
            for row, token in enumerate([101, 102, 110], 1):
                trace["decode_router_rows"].append({
                    "decision_row": row, "input_position": row + 1, "next_token": token,
                    "logits_sha256": hashes[row], "is_ordinary_content": row < 3,
                    "selected_experts": list(range(200, 208)),
                })
            self.traces.append(trace)

    def route(self, case, experts, row=2):
        self.traces[case]["decode_router_rows"][row - 1]["selected_experts"][:len(experts)] = experts

    def noncontent(self, case):
        self.traces[case]["decode_router_rows"][1]["is_ordinary_content"] = False

    def verdict(self):
        return score(self.protocol, self.traces)

    def test_ranks_distinct_cases_before_expert_id_then_uses_lower_id(self):
        for case in (2, 4):
            self.route(case, [42, 5, 90])
        self.route(3, [42])
        self.assertEqual(self.verdict()["selection"]["expert"], 42)
        self.route(3, [42, 5])
        selected = self.verdict()["selection"]
        self.assertEqual((selected["expert"], selected["bf16_matrix_index"]), (5, 2))
        self.assertEqual(selected["distinct_qualifying_cases"], 3)

    def test_requires_matching_history_and_ordinary_token_at_aligned_row(self):
        self.route(2, [5])
        self.route(4, [5], row=1)
        self.route(5, [5])
        self.assertEqual(self.verdict()["selection"]["expert"], 5)
        self.noncontent(5)
        self.assertIsNone(self.verdict()["selection"])
        self.route(4, [5])
        self.traces[4]["generated_ids"][0] = 999
        self.assertIsNone(self.verdict()["selection"])

    def test_requires_a_whole_case_with_no_decode_selection(self):
        for case in range(6):
            self.route(case, [5], row=1)
        for case in (2, 4):
            self.route(case, [5, 90])
        self.assertIsNone(self.verdict()["selection"])
        self.route(0, [202], row=1)
        with self.assertRaisesRegex(ValueError, "invalid census evidence"):
            self.verdict()
        self.route(0, [200], row=1)
        self.assertEqual(self.verdict()["selection"]["natural_decode_miss_cases"], ["case-0"])

    def test_incomplete_or_unbound_trace_refuses_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "six frozen cases"):
            score(self.protocol, self.traces[:-1])
        self.traces[0]["decode_router_rows"][0]["logits_sha256"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "does not match its decision"):
            self.verdict()


if __name__ == "__main__":
    unittest.main()
