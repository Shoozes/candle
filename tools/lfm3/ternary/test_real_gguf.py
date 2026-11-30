"""Model-free tests for the standalone BF16 plus single-PTQ1_0 GGUF package."""

import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header
from tools.lfm3.compare_probes import read_object

from . import real_gguf
from .admit import SCHEMA, SOURCE_ROLE, TIED_ROLE
from .contract import bind, canonical, identity, write_json
from .fixture import pack_block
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
