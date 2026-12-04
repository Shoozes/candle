"""Focused model-free controls for the released CPU preflight."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cpu_admission import (
    LIMITS, authenticate_packet, memory_admission, selected_ranges, shard_availability,
)
from intake import sha256
from inventory import TEXT


def row(role, shape, start=16):
    return {"role": role, "dtype": "BF16", "shape": shape, "source_file": "one.safetensors",
            "file_start": start, "file_end_exclusive": start + math.prod(shape) * 2}


CONFIG = {
    "hidden_size": 8, "num_experts": 16, "moe_intermediate_size": 4,
    "shared_expert_intermediate_size": 2, "num_experts_per_tok": 2,
    "max_position_embeddings": 16, "vocab_size": 64,
    "layer_types": ["linear_attention", "full_attention"], "linear_num_value_heads": 4,
    "linear_key_head_dim": 2, "linear_value_head_dim": 2,
    "linear_num_key_heads": 2, "linear_conv_kernel_dim": 4,
    "head_dim": 4, "num_key_value_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 2,
    "ngram_size": 3, "heads_per_ngram": 2, "ple_conv_kernel_size": 4, "hc_count": 4,
}


class ReleasedCpuAdmissionTests(unittest.TestCase):
    def test_residency_uses_only_selected_expert_rows_and_ple_batch(self):
        rows = {
            TEXT + "embed_tokens.weight": row("token_embedding", [64, 8]),
            "lm_head.weight": row("lm_head", [64, 8]),
            TEXT + "layers.0.mlp.experts.gate_up_proj": row("routed_experts", [16, 8, 8]),
            TEXT + "layers.1.mlp.experts.down_proj": row("routed_experts", [16, 8, 4]),
            TEXT + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": row("ple_table", [10000, 4]),
        }
        plan = memory_admission(CONFIG, rows, LIMITS)
        self.assertEqual(plan["profile"]["maximum_active_experts_per_layer"], 10)
        self.assertEqual(plan["serial_stage_weights_bytes"]["layer_00"], 10 * 8 * 8 * (2 + 4))
        self.assertEqual(plan["workspace_known_bytes"]["ple_row_batch"], 5 * 2 * 2 * 4 * 2)
        self.assertEqual(plan["cache_bytes"]["ple"], 2 * 4 + 9 * 4 * 8 * 4)
        self.assertEqual(plan["two_cache_generations_bytes"], 2 * sum(plan["cache_bytes"].values()))
        for category in ("resident_weights", "workspace", "cache_and_transaction", "job_memory"):
            with self.subTest(category=category), self.assertRaisesRegex(ValueError, category):
                memory_admission(CONFIG, rows, {**LIMITS, category: 1})
        with self.assertRaisesRegex(ValueError, "source context"):
            memory_admission({**CONFIG, "max_position_embeddings": 5}, rows, LIMITS)
        name = TEXT + "layers.1.mlp.experts.down_proj"
        with self.assertRaisesRegex(ValueError, "Routed expert geometry"):
            memory_admission(CONFIG, {**rows, name: row("routed_experts", [16, 4, 8])}, LIMITS)

    def test_original_expert_ids_select_exact_nonoverlapping_ranges(self):
        prefix = TEXT + "layers.39.mlp."
        text = {prefix + name: row(role, shape, offset) for name, role, shape, offset in (
            ("gate.weight", "expert_router", [16, 8], 40),
            ("experts.gate_up_proj", "routed_experts", [16, 8, 8], 512),
            ("experts.down_proj", "routed_experts", [16, 8, 4], 4096),
            ("shared_expert.down_proj.weight", "shared_expert", [8, 2], 6000),
            ("shared_expert.gate_proj.weight", "shared_expert", [2, 8], 6040),
            ("shared_expert.up_proj.weight", "shared_expert", [2, 8], 6080),
            ("shared_expert_gate.weight", "shared_expert", [1, 8], 6120),
        )}
        ranges = selected_ranges(CONFIG, text, [2, 7])
        self.assertEqual(len(ranges), 9)
        self.assertEqual(ranges["experts.down_proj/2"]["file_start"], 4096 + 2 * 64)
        self.assertEqual(ranges["experts.down_proj/7"]["file_end_exclusive"], 4096 + 8 * 64)
        self.assertEqual(ranges["gate.weight"]["shape"], [16, 8])
        for bad in ([2, 2], [7, 2], [16], []):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "expert IDs"):
                selected_ranges(CONFIG, text, bad)

    def test_shard_presence_and_digest_are_separate_gates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "one.safetensors"
            raw = b"headROWSrest"
            pin = {"file_bytes": len(raw), "declared_lfs_sha256": sha256(raw)}
            pins = {path.name: pin}
            expected = {"down": {"file": path.name, "file_start": 4, "file_end_exclusive": 8}}
            correct = {"down": {**expected["down"], "sha256": sha256(b"ROWS")}}
            files = {path.name}
            self.assertEqual(shard_availability(files, pins, root)[path.name]["status"], "missing")
            path.write_bytes(raw[:-1])
            self.assertEqual(shard_availability(files, pins, root)[path.name]["status"], "size_mismatch")
            path.write_bytes(raw)
            self.assertEqual(shard_availability(files, pins, root)[path.name]["status"], "present_size_checked")
            self.assertEqual(authenticate_packet(root, pins, expected, correct), correct)
            wrong = {"down": {**correct["down"], "file_start": 5}}
            with self.assertRaisesRegex(ValueError, "Pinned range differs"):
                authenticate_packet(root, pins, expected, wrong)
            wrong = {"down": {**correct["down"], "sha256": sha256(b"WRNG")}}
            with self.assertRaisesRegex(ValueError, "Pinned tensor digest differs"):
                authenticate_packet(root, pins, expected, wrong)
            path.write_bytes(b"HEAD" + raw[4:])
            with self.assertRaisesRegex(ValueError, "Whole-shard SHA-256 mismatch"):
                authenticate_packet(root, pins, expected, correct)


if __name__ == "__main__":
    unittest.main()
