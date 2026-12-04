"""Failure and scope controls for the offline Qwen4 tensor inventory."""

import unittest

from inventory import TEXT, describe_tensors, first_probe, gdn_shapes, q8_cpu_layout, text_roles


def tensor(shape, offset=24):
    size = 2
    for extent in shape:
        size *= extent
    return {
        "dtype": "BF16", "shape": shape, "file": "fixture.safetensors",
        "data_offsets": [0, size], "file_data_offset": offset,
    }


class RoleTests(unittest.TestCase):
    def test_q8_cpu_storage_policy_keeps_precision_sensitive_roles(self):
        prefix = TEXT + "layers.0.mlp."
        down = prefix + "shared_expert.down_proj.weight"
        router = prefix + "gate.weight"
        constant = TEXT + "layers.1.ple.ple_embedding.layer_multipliers"
        current = {
            down: {"component": "text", "role": "shared_expert", "dtype": "BF16", "shape": [2, 32]},
            router: {"component": "text", "role": "expert_router", "dtype": "BF16", "shape": [3, 2]},
            constant: {"component": "text", "role": "ple_constants", "dtype": "I64", "shape": [3]},
            "mtp.foo": {"component": "mtp", "role": "multi_token_prediction", "dtype": "BF16", "shape": [1]},
        }
        report = dict(tensors=current, components={"text": {"tensors": 3}}, model_revision="fixture",
                      source_lock_sha256="fixture", index_sha256="fixture")
        result = q8_cpu_layout(report)
        self.assertEqual({name: row["storage"] for name, row in result["text_tensors"].items()},
                         {down: "gguf_q8_0", router: "safetensors_bf16", constant: "safetensors_i64"})
        for name, changes, error in (
            (down, {"shape": [2, 31]}, "32-aligned"),
            (router, {"role": "unknown"}, "unadmitted"),
            (constant, {"dtype": "BF16"}, "retained as I64"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                q8_cpu_layout({**report, "tensors": {**current, name: {**current[name], **changes}}})

    def test_components_keep_distinct_roles_and_absolute_half_open_spans(self):
        rows, totals = describe_tensors({
            "model.visual.fixture": tensor([1]),
            "mtp.fixture": tensor([2]),
            "lm_head.weight": tensor([4], offset=30),
        }, {"lm_head.weight": "lm_head"})
        self.assertEqual(rows["lm_head.weight"]["file_start"], 30)
        self.assertEqual(rows["lm_head.weight"]["file_end_exclusive"], 38)
        self.assertEqual(totals["text"]["roles"], {"lm_head": {"tensors": 1, "bytes": 8}})
        self.assertEqual(totals["vision"]["bytes"], 2)
        self.assertEqual(totals["mtp"]["bytes"], 4)

    def test_missing_and_unknown_text_tensors_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing required text tensors"):
            describe_tensors({}, {"lm_head.weight": "lm_head"})
        with self.assertRaisesRegex(ValueError, "Unrecognized tensor role"):
            describe_tensors({TEXT + "unexpected.weight": tensor([1])}, {})

    def test_layer_types_control_the_weight_families(self):
        config = {
            "layer_types": ["linear_attention", "full_attention"], "num_hidden_layers": 2,
            "hidden_size": 16, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_conv_kernel_dim": 4,
            "ple_layer_ids": [2], "split_ngram_parts": 3,
        }
        roles = text_roles(config, {"layer_multipliers": {}})
        self.assertEqual(roles[TEXT + "layers.0.linear_attn.out_proj.weight"], "gdn")
        self.assertEqual(roles[TEXT + "layers.1.self_attn.indexer.k_layernorm.weight"], "qsa_indexer")
        self.assertEqual(roles[TEXT + "layers.1.ple.ple_embedding.layer_multipliers"], "ple_constants")
        self.assertEqual(sum(role == "ple_table" for role in roles.values()), 3)
        self.assertNotIn(TEXT + "layers.0.self_attn.q_proj.weight", roles)

    def test_probe_rejects_a_wrong_shape_or_dtype_before_issuing_a_plan(self):
        config = {
            "layer_types": ["linear_attention"], "hidden_size": 16,
            "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_conv_kernel_dim": 4,
        }
        prefix = TEXT + "layers.0.linear_attn."
        tensors = {prefix + name: tensor(shape) for name, shape in gdn_shapes(config).items()}
        rows, _ = describe_tensors(tensors, dict.fromkeys(tensors, "gdn"))
        lock = {
            "transformers_commit": "fixture",
            "artifacts": {"reference/modeling_qwen4_moe.py": {"sha256": "fixture"}},
            "safetensors_files": {"fixture.safetensors": {}},
        }
        plan = first_probe(config, rows, lock)
        self.assertEqual(set(plan["weights"]), set(tensors))
        self.assertEqual(plan["input"]["prefill_and_cached_decode"], [3, 1, 1])
        self.assertEqual(plan["limits"]["one_session_recurrent_f32_bytes"], 1024)
        self.assertEqual(plan["limits"]["one_session_shortconv_bf16_bytes"], 512)
        name = prefix + "in_proj_qkv.weight"
        for key, bad in (("shape", [1]), ("dtype", "I64")):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "in_proj_qkv"):
                first_probe(config, {**rows, name: {**rows[name], key: bad}}, lock)


if __name__ == "__main__":
    unittest.main()
