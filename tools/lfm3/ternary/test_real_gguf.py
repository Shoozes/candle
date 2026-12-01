"""Model-free tests for the standalone BF16 plus single-PTQ1_0 GGUF package."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header
from tools.lfm3.compare_probes import read_object

from . import real_gguf, scale_derivative
from .admit import SCHEMA, SOURCE_ROLE, TIED_ROLE
from .contract import ROOT, bind, canonical, identity, write_json
from .fixture import pack_block, unpack_block
from .real_bundle import ADMISSION, ASSETS, DENSE


class RealGgufTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.bundle = self.root / "source-bundle"
        self.bundle.mkdir()
        self.payload = {
            TIED_ROLE: b"\x80\x3f" * 8,
            SOURCE_ROLE: b"".join(pack_block([0, 1, -1, 1] * 32, 0.25 + index / 16) for index in range(8)),
            "model.norm.weight": b"\x40\x40" * 4,
        }
        dense = self.payload[TIED_ROLE] + self.payload["model.norm.weight"]
        (self.bundle / DENSE).write_bytes(dense)
        (self.bundle / real_gguf.PACKED).write_bytes(self.payload[SOURCE_ROLE])
        tensors, offset = {}, 0
        for name, shape, size in ((TIED_ROLE, [2, 4], 16), (SOURCE_ROLE, [2, 512], 2048),
                                  ("model.norm.weight", [4], 8)):
            tensors[name] = {"shape": shape, "dtype": "BF16", "data_offsets": [offset, offset + size], "bytes": size}
            offset += size
        for name in real_gguf.SIDECARS:
            if name != ADMISSION:
                (self.bundle / name).write_bytes(name.encode())
        candidate = {"tied_embedding_output_role": TIED_ROLE, "source_shard": {"bytes": offset + 24},
                     "source_header": {"bytes": 24}, "tensors": tensors, "replaced_tensor": {"role": SOURCE_ROLE,
                     "packed": identity(self.bundle / real_gguf.PACKED)},
                     "assets": {role: identity(self.bundle / name) for role, name in ASSETS.items()}}
        self.candidate_digest = hashlib.sha256(canonical(candidate)).hexdigest()
        self.enterContext(patch.object(real_gguf, "CANDIDATE_SHA256", self.candidate_digest))
        self.enterContext(patch.object(real_gguf, "DENSE_SHA256", hashlib.sha256(dense).hexdigest()))
        write_json(self.bundle / ADMISSION, {"schema": SCHEMA, "candidate": candidate,
                   "inputs_verified": True, "candidate_sha256": self.candidate_digest})
        self.receipt = self.root / "export.json"
        files = bind(self.bundle, (DENSE, real_gguf.PACKED, *real_gguf.SIDECARS))
        write_json(self.receipt, {"candidate_sha256": self.candidate_digest, "files": files})
        self.receipt_digest = identity(self.receipt)["sha256"]
        self.output = self.root / "gguf"

    def export(self, output=None):
        return real_gguf.export(self.bundle, self.receipt, self.receipt_digest, output or self.output)

    def reseal_for_test(self, weights):
        path = self.output / real_gguf.WEIGHTS
        path.write_bytes(weights)
        manifest_path = self.output / real_gguf.MANIFEST
        manifest, _ = read_object(manifest_path)
        manifest["files"][real_gguf.WEIGHTS] = identity(path)
        manifest_path.write_bytes(canonical(manifest))
        return identity(manifest_path)["sha256"]

    def test_reproducible_gguf_preserves_both_payload_types(self):
        result = self.export()
        self.assertEqual(result, self.export(self.root / "repeated"))
        verified = real_gguf.verify(self.output, result["manifest_sha256"])
        self.assertEqual(verified["tensor_count"], 3)
        self.assertEqual(verified["input_export_sha256"], self.receipt_digest)
        path = self.output / real_gguf.WEIGHTS
        tensors = inspect_gguf_header(path, full_file=True)["gguf"]["tensors"]
        self.assertEqual({name: tensor["dtype_code"] for name, tensor in tensors.items()},
                         {TIED_ROLE: 30, SOURCE_ROLE: 143, "model.norm.weight": 30})
        for name, expected in self.payload.items():
            tensor = tensors[name]
            start = tensor["absolute_offset"]
            self.assertEqual(path.read_bytes()[start:start + tensor["nbytes"]], expected)

    def test_refuses_wrong_receipt_and_cleans_up_changed_input(self):
        with self.assertRaisesRegex(ValueError, "selected single-w3 export receipt"):
            real_gguf.export(self.bundle, self.receipt, "0" * 64, self.output)
        self.export()
        with self.assertRaises(FileExistsError):
            self.export()
        (self.bundle / DENSE).write_bytes(b"\xff" * 24)
        failed = self.root / "changed"
        with self.assertRaisesRegex(ValueError, "payload differs from the pinned input"):
            self.export(failed)
        self.assertFalse(failed.exists())
        self.assertEqual(list(self.root.glob(".lfm3-real-gguf-*")), [])

    def test_refuses_nested_destination_and_preserves_source_members(self):
        before = {path.name for path in self.bundle.iterdir()}
        with self.assertRaisesRegex(ValueError, "destination must be outside the source bundle"):
            self.export(self.bundle / "nested")
        self.assertEqual({path.name for path in self.bundle.iterdir()}, before)

    def test_refuses_resealed_manifest_with_missing_or_invalid_export_identity(self):
        self.export()
        path = self.output / real_gguf.MANIFEST
        manifest, _ = read_object(path)
        for parent_digest in (None, "0" * 63, "z" * 64):
            with self.subTest(parent_digest=parent_digest):
                changed = dict(manifest)
                if parent_digest is None:
                    del changed["input_export_sha256"]
                else:
                    changed["input_export_sha256"] = parent_digest
                path.write_bytes(canonical(changed))
                with self.assertRaisesRegex(ValueError, "selected single-w3 GGUF manifest"):
                    real_gguf.verify(self.output, identity(path)["sha256"])

    def test_refuses_path_bearing_source_admission_even_with_resealed_receipt(self):
        path = self.bundle / ADMISSION
        admission, _ = read_object(path)
        admission["input_paths"] = {"weights": str(self.root / "original.safetensors")}
        path.write_bytes(canonical(admission))
        receipt, _ = read_object(self.receipt)
        receipt["files"][ADMISSION] = identity(path)
        self.receipt.write_bytes(canonical(receipt))
        self.receipt_digest = identity(self.receipt)["sha256"]
        with self.assertRaisesRegex(ValueError, "requires the path-independent bundle admission"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_refuses_wrong_manifest_parent_and_modified_payload(self):
        result = self.export()
        with self.assertRaisesRegex(ValueError, "selected single-w3 GGUF manifest"):
            real_gguf.verify(self.output, "0" * 64)
        path = self.output / real_gguf.WEIGHTS
        packed = inspect_gguf_header(path, full_file=True)["gguf"]["tensors"][SOURCE_ROLE]
        changed = bytearray(path.read_bytes())
        changed[packed["absolute_offset"] + 26] ^= 1
        changed_digest = self.reseal_for_test(changed)
        self.assertNotEqual(changed_digest, result["manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "payload differs from the pinned input"):
            real_gguf.verify(self.output, changed_digest)

    def test_refuses_a_resealed_changed_template(self):
        self.export()
        name = ASSETS["chat_template"]
        path = self.output / name
        path.write_bytes(b"changed template")
        manifest_path = self.output / real_gguf.MANIFEST
        manifest, _ = read_object(manifest_path)
        manifest["files"][name] = identity(path)
        manifest_path.write_bytes(canonical(manifest))
        with self.assertRaisesRegex(ValueError, "sidecar identity differs from the admission"):
            real_gguf.verify(self.output, identity(manifest_path)["sha256"])

    def test_refuses_resealed_wrong_metadata_missing_tail_and_overlap(self):
        self.export()
        weights = (self.output / real_gguf.WEIGHTS).read_bytes()
        overlap = bytearray(weights)
        offset_field = overlap.index(SOURCE_ROLE.encode()) + len(SOURCE_ROLE.encode()) + 4 + 16 + 4
        struct.pack_into("<Q", overlap, offset_field, 0)
        for changed, reason in ((overlap, "aligned extent"), (weights[:-1], "payload length"),
                                (weights.replace(self.candidate_digest.encode(), b"0" * 64), "metadata")):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    real_gguf.verify(self.output, self.reseal_for_test(changed))

    def make_derivative(self):
        parent = self.export()["manifest_sha256"]
        original = self.payload[SOURCE_ROLE]
        retuned = bytearray(original)
        struct.pack_into("<e", retuned, 26, 0.5)
        source = self.root / "retuned.ptq1"
        source.write_bytes(retuned)
        derivative = self.root / "scale-edits.json"
        report = scale_derivative.export(self.output, parent, source, derivative)
        return parent, derivative, report, retuned

    def test_scale_derivative_replays_only_the_declared_slot(self):
        parent, derivative, report, retuned = self.make_derivative()
        self.assertEqual(scale_derivative.verify(self.output, parent, derivative, report["derivative_sha256"]), report)
        self.assertEqual(read_object(derivative)[0]["edits"], [[0, 0x3800]])
        self.assertEqual(report["packed_sha256"], hashlib.sha256(retuned).hexdigest())
        self.assertEqual(report["changed_blocks"], 1)
        self.assertEqual(real_gguf.verify(self.output, parent)["payloads"][real_gguf.PACKED]["sha256"],
                         hashlib.sha256(self.payload[SOURCE_ROLE]).hexdigest())
        before_codes, before_scale = unpack_block(self.payload[SOURCE_ROLE][:28])
        after_codes, after_scale = unpack_block(retuned[:28])
        self.assertEqual(before_codes, after_codes)
        self.assertEqual(sum(before_codes) * before_scale * 127, 1016.0)
        self.assertEqual(sum(after_codes) * after_scale * 127, 2032.0)
        self.assertEqual(self.payload[SOURCE_ROLE][28:], retuned[28:])

    def test_recovery_exchange_exports_identical_bytes_after_checkpoint_reload(self):
        fixtures = ROOT / "tests/fixtures/lfm3_scale_exchange"
        parent = self.export()["manifest_sha256"]
        self.assertEqual((self.output / real_gguf.MANIFEST).read_bytes(), (fixtures / "parent-manifest.json").read_bytes())
        original = self.payload[SOURCE_ROLE]
        self.assertEqual(original, (fixtures / "parent.ptq1").read_bytes())
        codes, initial_scale = unpack_block(original[:28])
        gain = sum(codes) * 127
        target = 2032.0

        def fit_step(scale, rate):
            # Gradient of half the squared projection error, normalized by gain squared.
            return scale - rate * (gain * scale - target) / gain

        def continue_fit(scale):
            next_scale = fit_step(scale, 0.5)
            return next_scale, gain * next_scale

        checkpoint = self.root / "training-fixture.json"
        midpoint = fit_step(initial_scale, 0.5)
        self.assertEqual(midpoint, 0.375)
        write_json(checkpoint, {"parent_manifest_sha256": parent, "active_block": 0, "master_scale": midpoint, "step": 1})
        saved, _ = read_object(checkpoint)
        self.assertEqual((saved["parent_manifest_sha256"], saved["active_block"], saved["step"]), (parent, 0, 1))
        self.assertEqual(saved["master_scale"], 0.375)

        uninterrupted = continue_fit(midpoint)
        resumed = continue_fit(saved["master_scale"])
        self.assertEqual(uninterrupted, (0.4375, 1778.0))
        self.assertEqual(resumed, uninterrupted)
        stale = continue_fit(initial_scale)
        self.assertEqual(stale, (0.375, 1524.0))
        self.assertNotEqual(stale, uninterrupted)

        before = self.root / "retuned.ptq1"
        after = self.root / "reloaded.ptq1"
        for path, start in ((before, uninterrupted[0]), (after, resumed[0])):
            fitted = bytearray(original)
            struct.pack_into("<e", fitted, 26, fit_step(start, 1.0))
            path.write_bytes(fitted)
        self.assertEqual(gain * unpack_block(after.read_bytes()[:28])[1], target)

        derivative = self.root / "derivative.json"
        paired = scale_derivative.export(self.output, parent, before, derivative, reloaded=after)
        exported_after_reload = self.root / "derivative-reloaded.json"
        replay = scale_derivative.export(self.output, parent, after, exported_after_reload)
        self.assertEqual(derivative.read_bytes(), exported_after_reload.read_bytes())
        self.assertEqual(derivative.read_bytes(), (fixtures / "derivative.json").read_bytes())
        self.assertEqual(paired, {**replay, "reloaded_packed_sha256": replay["packed_sha256"]})
        self.assertEqual(scale_derivative.verify(self.output, parent, derivative, paired["derivative_sha256"]), replay)

        supplied = self.root / "supplied-derivative.json"
        command = [sys.executable, "-B", "-m", "tools.lfm3.ternary", "verify-scale-recovery-fixture",
                   "--parent-manifest-sha256", parent, "--retuned", str(before), "--reloaded", str(after),
                   "--output", str(supplied)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True, timeout=20)
        self.assertEqual(json.loads(result.stdout), {"status": "synthetic-exchange-fixture-verified", **paired})
        self.assertEqual(supplied.read_bytes(), derivative.read_bytes())

    def test_recovery_exchange_refuses_mismatched_or_aliased_outputs(self):
        parent, _, _, retuned = self.make_derivative()
        before = self.root / "retuned.ptq1"
        after = self.root / "reloaded.ptq1"
        output = self.root / "paired.json"
        struct.pack_into("<e", retuned, 26, 0.75)
        after.write_bytes(retuned)
        with self.assertRaisesRegex(ValueError, "differs from the pre-reload"):
            scale_derivative.export(self.output, parent, before, output, reloaded=after)
        alias = self.root / "alias.ptq1"
        alias.hardlink_to(before)
        with self.assertRaisesRegex(ValueError, "separately written"):
            scale_derivative.export(self.output, parent, before, output, reloaded=alias)
        self.assertFalse(output.exists())

    def test_exchange_fixture_refuses_another_parent_or_projection(self):
        parent, _, _, retuned = self.make_derivative()
        before = self.root / "supplied-before.ptq1"
        after = self.root / "supplied-after.ptq1"
        output = self.root / "supplied-derivative.json"
        struct.pack_into("<e", retuned, 26, 0.75)
        before.write_bytes(retuned)
        after.write_bytes(retuned)
        with self.assertRaisesRegex(ValueError, "producer parent digest differs"):
            scale_derivative.verify_exchange_fixture("0" * 64, before, after, output)
        with self.assertRaisesRegex(ValueError, "derived bytes differ from the native replay fixture"):
            scale_derivative.verify_exchange_fixture(parent, before, after, output)
        with self.assertRaisesRegex(ValueError, "separately written"):
            scale_derivative.verify_exchange_fixture(parent, before, before, output)
        after.write_bytes(self.payload[SOURCE_ROLE])
        with self.assertRaisesRegex(ValueError, "differs from the pre-reload"):
            scale_derivative.verify_exchange_fixture(parent, before, after, output)
        self.assertFalse(output.exists())

    def test_scale_export_refuses_changed_trits_and_invalid_scale_values(self):
        parent = self.export()["manifest_sha256"]
        original = self.payload[SOURCE_ROLE]
        source = self.root / "retuned.ptq1"
        derivative = self.root / "scale-edits.json"
        for changed, reason in ((bytes([original[0] ^ 1]) + original[1:], "changed PTQ1 trits"),
                                (original[:26] + b"\x00\x7e" + original[28:], "finite and nonnegative"),
                                (original[:26] + b"\x00\xbc" + original[28:], "finite and nonnegative"),
                                (original, "must change at least one block"),
                                (original + b"\x00", "byte limit")):
            with self.subTest(reason=reason):
                source.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, reason):
                    scale_derivative.export(self.output, parent, source, derivative)
                self.assertFalse(derivative.exists())
        with self.assertRaisesRegex(ValueError, "outside the unchanged GGUF"):
            scale_derivative.export(self.output, parent, source, self.output / "scale-edits.json")

    def test_scale_replay_refuses_resealed_malformed_edits(self):
        parent, derivative, report, _ = self.make_derivative()
        record, _ = read_object(derivative)
        for override, reason in (({"role": TIED_ROLE}, "retained w3 role"),
                                 ({"parent_manifest_sha256": "0" * 64}, "selected GGUF parent"),
                                 ({"rotation": {}}, "retained w3 role"),
                                 ({"edits": []}, "edit count"),
                                 ({"edits": [[0, 0x3800], [0, 0x3c00]]}, "strictly increasing"),
                                 ({"edits": [[8, 0x3800]]}, "in-range"),
                                 ({"edits": [[False, 0x3800]]}, "in-range"),
                                 ({"edits": [[0, True]]}, "raw FP16"),
                                 ({"edits": [[0, 0x7c00]]}, "finite and nonnegative"),
                                 ({"edits": [[0, 0x3400]]}, "does not change"),
                                 ({"packed_sha256": "0" * 64}, "payload SHA-256 differs")):
            with self.subTest(override=override):
                derivative.write_bytes(canonical({**record, **override}))
                with self.assertRaisesRegex(ValueError, reason):
                    scale_derivative.verify(self.output, parent, derivative, identity(derivative)["sha256"])
        with self.assertRaisesRegex(ValueError, "selected digest"):
            scale_derivative.verify(self.output, parent, derivative, report["derivative_sha256"])

    def test_scale_replay_refuses_changes_resealed_into_the_parent(self):
        _, derivative, _, _ = self.make_derivative()
        record, _ = read_object(derivative)
        manifest_path = self.output / real_gguf.MANIFEST
        manifest, _ = read_object(manifest_path)
        weights_path = self.output / real_gguf.WEIGHTS
        weights = weights_path.read_bytes()
        tensors = inspect_gguf_header(weights_path, full_file=True)["gguf"]["tensors"]
        admission, _ = read_object(self.output / ADMISSION)
        admission["candidate"]["rotation"] = {"block": 256}
        cases = [
            (ADMISSION, canonical(admission), "pinned single-w3 admission"),
            (ASSETS["chat_template"], b"changed template", "sidecar identity differs"),
            (real_gguf.WEIGHTS, weights.replace(SOURCE_ROLE.encode(), SOURCE_ROLE.replace("w3", "w2").encode()),
             "tensor coverage"),
        ]
        for role in (TIED_ROLE, SOURCE_ROLE):
            modified = bytearray(weights)
            modified[tensors[role]["absolute_offset"]] ^= 1
            cases.append((real_gguf.WEIGHTS, modified, "payload differs from the pinned input"))
        for name, modified, reason in cases:
            with self.subTest(name=name, reason=reason):
                member = self.output / name
                original = member.read_bytes()
                try:
                    member.write_bytes(modified)
                    manifest_path.write_bytes(canonical({**manifest, "files": {**manifest["files"], name: identity(member)}}))
                    parent = identity(manifest_path)["sha256"]
                    derivative.write_bytes(canonical({**record, "parent_manifest_sha256": parent}))
                    with self.assertRaisesRegex(ValueError, reason):
                        scale_derivative.verify(self.output, parent, derivative, identity(derivative)["sha256"])
                finally:
                    member.write_bytes(original)
