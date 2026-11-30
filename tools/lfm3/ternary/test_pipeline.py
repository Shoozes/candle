import json
import io
import os
import struct
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tools.lfm3.reference_probe import verify_inputs
from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header

from . import admit, fixture, real_bundle, reference
from .__main__ import inspect, plan, regrade, validate_source_roles
from .contract import MIXED_POLICY, POLICY, ROOT, bind, canonical, check_parameters, identity, require_stage, write_json
from .source import scan_shard


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_real_export_omits_only_w3_and_rejects_changed_inputs(self):
        weights = self.root / "source.safetensors"
        # Put both w3 boundaries away from stream chunk boundaries.
        before, removed, after = b"ab" * 3, b"cd" * (1024 * 1024), b"ef" * 2
        prefix = len(before)
        suffix = prefix + len(removed)
        extents = {name: {"dtype": "BF16", "shape": [(end - start) // 2], "data_offsets": [start, end]}
                   for name, start, end in [(admit.TIED_ROLE, 0, prefix), (admit.SOURCE_ROLE, prefix, suffix),
                                            ("model.norm.weight", suffix, suffix + len(after))]}
        header = canonical(extents)
        weights.write_bytes(struct.pack("<Q", len(header)) + header + before + removed + after)
        source = scan_shard(weights, slice_tensor=admit.SOURCE_ROLE)
        paths = {"weights": str(weights)}
        assets = {}
        for role in real_bundle.ASSETS:
            path = self.root / role
            path.write_bytes(role.encode())
            paths[role], assets[role] = str(path), identity(path)
        candidate = {"source_shard": source["file"], "source_header": source["header"], "tensors": source["tensors"],
                     "assets": assets, "replaced_tensor": {"role": admit.SOURCE_ROLE, "source": {
                         "bytes": len(removed), "sha256": source["slice_sha256"]}}}
        digest = sha256(canonical(candidate)).hexdigest()
        admission = self.root / "admitted.json"
        write_json(admission, {"schema": admit.SCHEMA, "candidate": candidate, "candidate_sha256": digest,
                               "input_paths": paths, "inputs_verified": True})
        bundle = self.root / "bundle"
        with patch.object(real_bundle, "CANDIDATE_SHA256", digest):
            result = real_bundle.export(admission, bundle)
            self.assertEqual((bundle / real_bundle.DENSE).read_bytes(), before + after)
            self.assertEqual(result["files"], real_bundle.export(admission, self.root / "second")["files"])
            self.assertNotIn("input_paths", json.loads((bundle / real_bundle.ADMISSION).read_bytes()))
            with self.assertRaisesRegex(ValueError, "destination already exists"):
                real_bundle.export(admission, bundle)
            weights.write_bytes(weights.read_bytes()[:-1] + b"g")
            with self.assertRaisesRegex(ValueError, "shard SHA-256 mismatch"):
                real_bundle.export(admission, self.root / "rejected")
            self.assertFalse((self.root / "rejected").exists())
            self.assertEqual(list(self.root.glob(".lfm3-real-export-*")), [])

    def test_fixture_is_reproducible_and_reference_uses_packed_weights(self):
        fixture.make_state(self.root / "source")
        models = [self.root / name for name in ("a", "b")]
        for model in models:
            fixture.export(self.root / "source", model)
        self.assertEqual(*(bind(model, fixture.BUNDLE_FILES) for model in models))
        weights = fixture.load_bundle(models[0])
        report = reference.report(weights)
        self.assertEqual(len(report["probe_logits"]), len(fixture.TOKENS))
        self.assertGreater(len(set(report["top_ids"])), 1)
        self.assertEqual(set(reference.rotation_checks()), {"128", "2048", "7680"})

    def test_mixed_fixture_policy_exports_only_w3_packed_and_keeps_legacy_default(self):
        legacy_state = self.root / "legacy-state"
        legacy_default = self.root / "legacy-default"
        legacy_explicit = self.root / "legacy-explicit"
        fixture.make_state(legacy_state)
        fixture.export(legacy_state, legacy_default)
        fixture.export(legacy_state, legacy_explicit, POLICY)
        self.assertEqual(bind(legacy_default, fixture.BUNDLE_FILES), bind(legacy_explicit, fixture.BUNDLE_FILES))

        state, bundle = self.root / "mixed-state", self.root / "mixed-bundle"
        fixture.make_state(state, MIXED_POLICY)
        fixture.export(state, bundle, MIXED_POLICY)
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "candle.lfm3.ternary-bundle.v1")
        self.assertEqual(manifest["policy"], MIXED_POLICY)
        self.assertEqual(manifest["rotation"], fixture.rotation(MIXED_POLICY))
        self.assertEqual(set(manifest["rotation"]["signs_by_width"]), {"128"})
        self.assertEqual(manifest["rotation"]["signs_by_width"]["128"],
                         fixture.rotation(POLICY)["signs_by_width"]["128"])
        records = fixture.layout(MIXED_POLICY)
        self.assertEqual(len(records), len(fixture.layout()))
        for record in records:
            if ".feed_forward." in record["name"]:
                self.assertEqual(record["dtype"], "ptq1_0" if ".feed_forward.w3." in record["name"] else "f32")
        values = fixture.load_bundle(bundle, policy=MIXED_POLICY)
        self.assertEqual(len(values), len(records))
        self.assertEqual(len(reference.report(values, policy=MIXED_POLICY)["probe_logits"]), len(fixture.TOKENS))
        with self.assertRaisesRegex(ValueError, "manifest"):
            fixture.load_bundle(bundle, policy=POLICY)

    def test_mixed_bundle_hash_and_rotation_tampering_are_rejected(self):
        state, bundle = self.root / "state", self.root / "bundle"
        fixture.make_state(state, MIXED_POLICY)
        fixture.export(state, bundle, MIXED_POLICY)
        weights_path = bundle / "weights.gguf"
        raw = bytearray(weights_path.read_bytes())
        raw[-1] ^= 1
        weights_path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "consumed artifact changed"):
            fixture.load_bundle(bundle)

        fixture.export(state, self.root / "second", MIXED_POLICY)
        directory = self.root / "second"
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["rotation"]["signs_by_width"]["128"][0] *= -1
        write_json(manifest_path.with_suffix(".new"), manifest)
        manifest_path.with_suffix(".new").replace(manifest_path)
        with self.assertRaisesRegex(ValueError, "manifest"):
            fixture.load_bundle(directory)

    def test_mixed_ffn_oracle_uses_dense_gate_and_down_with_packed_up(self):
        state, bundle = self.root / "state", self.root / "bundle"
        fixture.make_state(state, MIXED_POLICY)
        fixture.export(state, bundle, MIXED_POLICY)
        weights = fixture.load_bundle(bundle)
        prefix = "model.layers.0.feed_forward."
        x = [((i * 17) % 31 - 15) / 64 for i in range(fixture.HIDDEN)]
        signs = fixture.rotation(MIXED_POLICY)["signs_by_width"][str(fixture.HIDDEN)]
        gate = reference.project(weights[prefix + "w1.weight"], x)
        up = reference.packed_projection(weights[prefix + "w3.weight"], x, signs, fixture.BLOCK)
        product = [reference.f32(reference.f32(a * reference.sigmoid(a)) * b)
                   for a, b in zip(gate, up, strict=True)]
        down = reference.project(weights[prefix + "w2.weight"], product)
        self.assertEqual(len(gate), fixture.INTERMEDIATE)
        self.assertEqual(len(up), fixture.INTERMEDIATE)
        self.assertEqual(len(down), fixture.HIDDEN)
        # The dense projection oracle is independent of GGUF's PTQ decoder.
        self.assertEqual(gate, reference.project(weights[prefix + "w1.weight"], x))
        self.assertEqual(down, reference.project(weights[prefix + "w2.weight"], product))

    def test_direct_export_refuses_file_replaced_at_same_size_and_mtime(self):
        stage = self.root / "source"
        fixture.make_state(stage)
        path = stage / "tensors.bin"
        stamp = path.stat()
        with path.open("r+b") as stream:
            head = stream.read(1)
            stream.seek(0)
            stream.write(bytes([head[0] ^ 1]))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "consumed artifact changed"):
            fixture.export(stage, self.root / "bundle")
        self.assertFalse((self.root / "bundle").exists())

    def test_changed_producer_and_missing_completion_fail(self):
        state = self.root / "source"
        fixture.make_state(state)
        with patch("tools.lfm3.ternary.contract.producer", return_value={}):
            with self.assertRaisesRegex(ValueError, "producer or environment changed"):
                require_stage(state, "fixture-state", fixture.STATE_FILES)
        (state / "stage.json").rename(state / "interrupted.json")
        with self.assertRaises(FileNotFoundError):
            fixture.export(state, self.root / "bundle")

    def test_core_arithmetic_changes_invalidate_stage(self):
        state = self.root / "source"
        fixture.make_state(state)
        codec = ROOT / "candle-core/src/quantized/low_bit.rs"

        def changed_file(path):
            record = identity(path)
            return dict(record, sha256="0" * 64) if path == codec else record

        with patch("tools.lfm3.ternary.contract.identity", side_effect=changed_file):
            with self.assertRaisesRegex(ValueError, "producer or environment changed"):
                require_stage(state, "fixture-state", fixture.STATE_FILES)

    def test_resume_layout_checks_every_named_parameter(self):
        expected = fixture.layout()
        check_parameters(expected, expected)
        for change in (expected[::-1], expected[:-1], [dict(expected[0], shape=[1]), *expected[1:]],
                       [dict(expected[0], dtype="ptq1_0"), *expected[1:]],
                       [dict(expected[0], policy="other"), *expected[1:]]):
            with self.assertRaises(ValueError):
                check_parameters(expected, change)

    def test_bundle_refuses_broken_tie_and_overlapping_directory(self):
        state, bundle = self.root / "source", self.root / "bundle"
        fixture.make_state(state)
        fixture.export(state, bundle)
        cfg, manifest = (bundle / name for name in ("config.json", "manifest.json"))
        original_config = cfg.read_bytes()
        original_manifest = manifest.read_bytes()
        config = json.loads(original_config)
        config["tie_word_embeddings"] = False
        cfg.write_text(json.dumps(config), encoding="utf-8")
        data = json.loads(original_manifest)
        data["files"]["config.json"] = identity(cfg)
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "output tie"):
            fixture.load_bundle(bundle)

        cfg.write_bytes(original_config)
        artifact = bundle / "weights.gguf"
        raw = bytearray(artifact.read_bytes())
        tensor_name = fixture.layout()[1]["name"].encode()
        entry = raw.index(tensor_name) + len(tensor_name)
        rank, = struct.unpack_from("<I", raw, entry)
        struct.pack_into("<Q", raw, entry + 8 + rank * 8, 0)
        artifact.write_bytes(raw)
        data["files"] = bind(bundle, ("config.json", "weights.gguf"))
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlap"):
            fixture.load_bundle(bundle)

    def test_gguf_inspection_uses_contiguous_row_width(self):
        record = {"name": "ptq1", "dtype": "ptq1_0", "shape": [2, 64]}
        bad = self.root / "bad.gguf"
        with bad.open("wb") as output:
            fixture.write_gguf(output, [record], io.BytesIO(bytes(28)))
        with self.assertRaisesRegex(ValueError, "row width 64"):
            inspect_gguf_header(bad, full_file=True)
        good = self.root / "good.gguf"
        with good.open("wb") as output:
            fixture.write_gguf(output, [dict(record, shape=[2, 128])], io.BytesIO(bytes(56)))
        tensor = inspect_gguf_header(good, full_file=True)["gguf"]["tensors"]["ptq1"]
        self.assertEqual((tensor["dtype"], tensor["nbytes"]), ("PTQ1_0", 56))

    def test_reference_requires_each_named_shard(self):
        shard = self.root / "teacher-shard.safetensors"
        shard.write_bytes(b"mock checkpoint")
        bindings = self.root / "bindings.json"
        write_json(bindings, {"schema": "candle.lfm3.reference-inputs.v1",
                              "files": {shard.name: identity(shard)}})
        self.assertEqual(verify_inputs(bindings, [shard]), 1)
        shard.rename(self.root / "moved")
        with self.assertRaises(FileNotFoundError):
            verify_inputs(bindings, [shard])

    def test_inspect_and_plan_use_local_headers_with_tie(self):
        config = {"tie_word_embeddings": True, "vocab_size": 1,
                  "hidden_size": 512, "intermediate_size": 512, "num_hidden_layers": 1}
        write_json(self.root / "config.json", config)
        shapes = {"model.embed_tokens.weight": [1, 512]}
        shapes.update({f"model.layers.0.feed_forward.{name}.weight": [512, 512]
                       for name in ("w1", "w3", "w2")})
        offset = 0
        header = {}
        for name, shape in shapes.items():
            end = offset + 2 * shape[0] * shape[1]
            header[name] = {"shape": shape, "dtype": "BF16", "data_offsets": [offset, end]}
            offset = end
        encoded = json.dumps(header).encode()
        (self.root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
        got = plan(inspect(self.root), "compact-v1")
        self.assertEqual(got["bytes_by_dtype"], {"Q8_0": 544, "PTQ1_0": 3 * 512 * 4 * 28})
        separate = self.root / "source-config"
        separate.mkdir()
        config_path = self.root / "config.json"
        restored = separate / "lfm3.json"
        config_path.rename(restored)
        inventory = inspect(self.root, restored)
        self.assertEqual(plan(inventory, "compact-v1"), got)
        restored.write_text(json.dumps(dict(config, vocab_size=2)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            plan(inventory, "compact-v1")

    def test_source_roles_require_tied_table_and_all_properly_shaped_ffns(self):
        config = {"tie_word_embeddings": True, "vocab_size": 7,
                  "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1}
        parts = {"model.embed_tokens.weight": {"shape": [7, 4]}}
        parts.update({f"model.layers.0.feed_forward.{name}.weight": {"shape": shape}
                      for name, shape in (("w1", [8, 4]), ("w3", [8, 4]), ("w2", [4, 8]))})
        validate_source_roles(config, parts)
        for role, error in (("model.embed_tokens.weight", "shared embedding"),
                            ("model.layers.0.feed_forward.w3.weight", "FFN tensor roles")):
            with self.assertRaisesRegex(ValueError, error):
                validate_source_roles(config, {name: p for name, p in parts.items() if name != role})
        wrong = dict(parts)
        wrong["model.layers.0.feed_forward.w2.weight"] = {"shape": [8, 4]}
        with self.assertRaisesRegex(ValueError, "incorrectly shaped"):
            validate_source_roles(config, wrong)

    def test_source_inventory_binds_the_shard_whose_header_was_parsed(self):
        write_json(self.root / "config.json", {
            "tie_word_embeddings": True, "vocab_size": 1, "hidden_size": 4,
            "intermediate_size": 4, "num_hidden_layers": 1,
        })
        path = self.root / "model.safetensors"
        norm = "model.embedding_norm.weight"
        header = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [1, 4], "data_offsets": [0, 8]},
                  norm: {"dtype": "BF16", "shape": [4], "data_offsets": [8, 16]}}
        for i, role in enumerate(("w1", "w3", "w2")):
            offset = 16 + i * 32
            header[f"model.layers.0.feed_forward.{role}.weight"] = {
                "dtype": "BF16", "shape": [4, 4], "data_offsets": [offset, offset + 32],
            }

        def write_shard(shapes):
            encoded = json.dumps(shapes).encode().ljust(1024, b" ")
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(112))

        write_shard(header)
        original = identity(path)
        replacement = dict(header, **{norm: dict(header[norm], shape=[2, 2])})

        def replace_after_read(config, tensors):
            validate_source_roles(config, tensors)
            write_shard(replacement)

        with patch("tools.lfm3.ternary.__main__.validate_source_roles", side_effect=replace_after_read):
            frozen = inspect(self.root)
        self.assertEqual(frozen["tensors"][norm]["shape"], [4])
        self.assertEqual(frozen["files"][path.name], original)
        self.assertNotEqual(frozen["files"][path.name], identity(path))
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            plan(frozen, "compact-v1")

    def test_checkpoint_admission_pins_payload_roles_extents_and_projection(self):
        args = SimpleNamespace(**{name: self.root / name for name in (
            "config", "tokenizer", "tokenizer_config", "chat_template", "generation_config",
            "packed", "packed_manifest", "weights", "host_report", "output",
        )})
        shape = [1, 512]
        config = {"tie_word_embeddings": True, "vocab_size": 1, "hidden_size": 512,
                  "intermediate_size": 1, "bos_token_id": 0, "pad_token_id": 0}
        write_json(args.config, config)
        pins = {"CONFIG_SHA": identity(args.config)["sha256"]}
        for attr, pin in (("tokenizer", "TOKENIZER_SHA"), ("tokenizer_config", "TOKENIZER_CONFIG_SHA"),
                          ("chat_template", "TEMPLATE_SHA"), ("generation_config", "GENERATION_SHA")):
            path = getattr(args, attr)
            path.write_bytes(attr.encode())
            pins[pin] = identity(path)["sha256"]
        args.packed.write_bytes(bytes(112))
        packed = identity(args.packed)
        w3 = admit.SOURCE_ROLE
        table = admit.TIED_ROLE
        bf16 = bytes(range(256)) * 4
        # Put the chosen tensor across a scanner read boundary with distinct data on either side.
        start = 1024**2 - 512
        dense_role = "model.embedding_norm.weight"
        header = {table: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 1024]},
                  dense_role: {"dtype": "BF16", "shape": [(start - 1024) // 2], "data_offsets": [1024, start]},
                  w3: {"dtype": "BF16", "shape": shape, "data_offsets": [start, start + len(bf16)]}}
        payload = bytes(start) + bf16

        def write_manifest(path, weights_binding):
            write_json(path, {"layout": admit.LAYOUT, "weights": weights_binding,
                              "files": {f"{admit.LAYER}.ptq1": packed},
                              "projections": {admit.LAYER: {"shape": shape}}})

        def write_weights(records, data):
            encoded = json.dumps(records).encode().ljust(4096, b" ")
            prefix = struct.pack("<Q", len(encoded)) + encoded
            args.weights.write_bytes(prefix + data)
            return {"bytes": len(prefix), "sha256": sha256(prefix).hexdigest()}

        pinned_header = write_weights(header, payload)
        weights = identity(args.weights)
        write_manifest(args.packed_manifest, weights)
        write_json(args.host_report, {"schema": "candle-lfm2-vl-resource-preflight-v1",
                   "generated_at_utc": "2026-11-29T00:00:00Z", "physical_memory": {"available_physical_bytes": 1 << 30},
                   "committed_memory": {"headroom_bytes": 1 << 30}, "admission": {"status": "review"}})
        pins.update(PACKED=packed, HEADER=pinned_header, PACKED_MANIFEST_SHA=identity(args.packed_manifest)["sha256"])

        with patch.multiple(admit, **pins, WEIGHTS=weights):
            self.assertFalse(admit.admission(args)["parity_runnable"])
            report = json.loads(args.output.read_bytes())
            self.assertTrue(report["inputs_verified"])
            self.assertEqual(report["model_runs"], 0)
            self.assertEqual(report["parity_status"], "unmeasured")
            self.assertTrue(any("host admission" in item for item in report["missing_prerequisites"]))
            self.assertEqual(report["candidate"]["replaced_tensor"]["source"]["sha256"], sha256(bf16).hexdigest())
            self.assertEqual(report["storage_bytes"]["mixed_resident_weight_bytes_lower_bound"], start * 2 + 112)
            self.assertEqual(report["storage_bytes"]["tied_f32_table_bytes_included_once"], 2048)
            original = args.output.read_bytes()
            with self.assertRaises(FileExistsError):
                admit.admission(args)
            self.assertEqual(args.output.read_bytes(), original)
            args.output = self.root / "refusal"
            write_weights(header, payload[:-1] + b"\x00")
            with self.assertRaisesRegex(ValueError, "source shard SHA-256 mismatch"):
                admit.admission(args)

            wrong_role = {"model.unknown.weight" if key == dense_role else key: value for key, value in header.items()}
            overlap = {**header, w3: {**header[w3], "data_offsets": [start - 2, start + len(bf16) - 2]}}
            wrong_shape = {**header, w3: {**header[w3], "shape": [2, 256]}}
            for bad, message in ((wrong_role, "pinned header"), (overlap, "overlapping"), (wrong_shape, "wrong shape")):
                with self.subTest(message=message):
                    write_weights(bad, payload)
                    altered = identity(args.weights)
                    args.packed_manifest = self.root / "altered-manifest"
                    write_manifest(args.packed_manifest, altered)
                    with patch.multiple(admit, WEIGHTS=altered, PACKED_MANIFEST_SHA=identity(args.packed_manifest)["sha256"]):
                        with self.assertRaisesRegex(ValueError, message):
                            admit.admission(args)
                    args.packed_manifest.unlink()
            self.assertFalse(args.output.exists())
            self.assertFalse((self.root / ".lfm3-output.lock").exists())

    def test_regrading_is_pure_and_preserves_failure_causes(self):
        cases = {"cases": [{"id": str(i), "family": family, "expected": {"ok": True}} for i, family in
                           enumerate(("extract", "tool", "arguments", "continuation", "correction", "grounding",
                                      "abstention", "reasoning"))]}
        outputs = {"outputs": [
            {"id": "0", "status": "complete", "value": {"ok": True}},
            {"id": "1", "status": "complete", "value": {"ok": 1}},
            {"id": "2", "status": "truncated"},
            {"id": "3", "status": "runtime-error"},
            {"id": "4", "status": "malformed"},
        ]}
        result = regrade(cases, outputs)
        self.assertEqual(result, regrade(cases, outputs))
        self.assertEqual(result["passed"], 1)
        self.assertEqual([result["verdicts"][str(i)]["verdict"] for i in range(8)],
                         ["pass", "wrong", "truncated", "runtime-error", "malformed", "missing", "missing", "missing"])
