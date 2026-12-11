import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ternary_expert_export import authenticated_slice, export_103


class ExpertExportTests(unittest.TestCase):
    def test_slice_checks_identity_extent_and_digest(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "slice"
            path.write_bytes(b"0123456789")
            stat = path.stat()
            identity = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "file_id": stat.st_ino}
            region = {"start": 3, "end_exclusive": 7, "bytes": 4,
                      "sha256": hashlib.sha256(b"3456").hexdigest()}
            self.assertEqual(authenticated_slice(path, identity, region), b"3456")
            with self.assertRaisesRegex(ValueError, "file identity changed"):
                authenticated_slice(path, {**identity, "mtime_ns": stat.st_mtime_ns + 1}, region)
            with self.assertRaisesRegex(ValueError, "Invalid authenticated expert range"):
                authenticated_slice(path, identity, {**region, "end_exclusive": 8})
            with self.assertRaisesRegex(ValueError, "expert slice SHA-256 mismatch"):
                authenticated_slice(path, identity, {**region, "sha256": "0" * 64})

    def test_modified_source_receipt_creates_no_output(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = root / "auth.json"
            receipt.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "authentication receipt differs"):
                export_103(receipt, root / "shard", root / "parent", root / "export")
            self.assertFalse((root / "export").exists())


if __name__ == "__main__":
    unittest.main()
