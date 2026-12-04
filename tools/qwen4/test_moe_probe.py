import unittest

import torch

from moe_probe import expert_range, routing


class MoEProbeContracts(unittest.TestCase):
    def test_split_rows_keep_exact_parent_offsets(self):
        parent = {
            "file": "pinned.safetensors", "shape": [3, 2, 4], "dtype": "BF16",
            "file_start": 80, "file_end_exclusive": 128,
        }
        self.assertEqual((expert_range(parent, 1)["file_start"], expert_range(parent, 1)["file_end_exclusive"]),
                         (96, 112))
        self.assertEqual(expert_range(parent, 2)["shape"], [2, 4])
        with self.assertRaisesRegex(ValueError, "ID exceeds"):
            expert_range(parent, 3)
        with self.assertRaisesRegex(ValueError, "span exceeds"):
            expert_range({**parent, "file_end_exclusive": 127}, 2)

    def test_tie_order_preserves_reference_choices_and_scores(self):
        class Gate:
            top_k = 2

            def __call__(self, _):
                return (torch.tensor([[3., 3., 1.]], dtype=torch.bfloat16),
                        torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16), torch.tensor([[1, 0]]))

        _, _, scores, native_ids, raw_ids, raw_scores = routing(Gate(), None)
        self.assertEqual(native_ids.tolist(), [[0, 1]])
        self.assertEqual(raw_ids.tolist(), [[1, 0]])
        self.assertEqual(scores.tolist(), raw_scores.tolist())

    def test_refuses_different_choices_at_the_cutoff(self):
        class Gate:
            top_k = 2

            def __call__(self, _):
                return (torch.tensor([[3., 3., 3.]], dtype=torch.bfloat16),
                        torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16), torch.tensor([[1, 2]]))

        with self.assertRaisesRegex(ValueError, "cutoff selects a different set"):
            routing(Gate(), None)


if __name__ == "__main__":
    unittest.main()
