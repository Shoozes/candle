import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gdn_probe import BLOCK, LAYER, authenticated_ranges, prepare, publish_binary
from intake import sha256


class GdnProbeIntake(unittest.TestCase):
    def test_complete_shard_authenticates_cross_block_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.safetensors"
            payload = b"\x19" * (BLOCK - 1) + b"\x31\x42\x53\x64\x75"
            path.write_bytes(payload)
            pin = {"file_bytes": len(payload), "declared_lfs_sha256": sha256(payload)}
            spans = {
                "cross_block": {"file_start": BLOCK - 1, "file_end_exclusive": BLOCK + 2},
                "last": {"file_start": BLOCK + 3, "file_end_exclusive": BLOCK + 4},
            }
            result = authenticated_ranges(path, pin, spans)
            self.assertEqual(result, {"cross_block": b"\x31\x42\x53", "last": b"\x75"})
            # A byte outside all selected intervals still invalidates the result.
            path.write_bytes(b"\x88" + payload[1:])
            with self.assertRaisesRegex(ValueError, "Whole-shard SHA-256 mismatch"):
                authenticated_ranges(path, pin, spans)
            path.write_bytes(payload[:-1])
            with self.assertRaisesRegex(ValueError, "Shard size mismatch"):
                authenticated_ranges(path, pin, spans)

    def test_overlap_is_rejected_before_extracting(self):
        pin = {"file_bytes": 100, "declared_lfs_sha256": ""}
        spans = {
            "a": {"file_start": 0, "file_end_exclusive": 50},
            "b": {"file_start": 49, "file_end_exclusive": 100},
        }
        with self.assertRaisesRegex(ValueError, "Invalid selected span"):
            authenticated_ranges(Path("absent"), pin, spans)

    def test_atomic_output_reuses_only_same_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer0.safetensors"
            self.assertEqual(publish_binary(path, b"source", 8), sha256(b"source"))
            self.assertEqual(publish_binary(path, b"source", 8), sha256(b"source"))
            with self.assertRaisesRegex(ValueError, "collision"):
                publish_binary(path, b"other", 8)
            self.assertEqual(path.read_bytes(), b"source")

    def test_released_preparer_preserves_exact_authenticated_bf16_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "shards"
            source.mkdir()
            pins, rows, expected = {}, {}, {}
            for i in range(3):
                filename = f"shard-{i}"
                data = b"skip" + bytes(range(i * 6, (i + 1) * 6)) + b"end"
                (source / filename).write_bytes(data)
                pins[filename] = {"file_bytes": len(data), "declared_lfs_sha256": sha256(data)}
                for local in range(3):
                    name = f"w{i}-{local}"
                    start = 4 + 2 * local
                    rows[LAYER + name] = {"source_file": filename, "shape": [1],
                                          "file_start": start, "file_end_exclusive": start + 2}
                    expected[name] = data[start:start + 2]
            plan = {"limits": {"tensor_payload_bytes": 18}, "weights": rows, "files": pins}
            with patch("gdn_probe.planned_probe", return_value=(
                {"revision": "fixture", "source_lock_sha256": "fixture"}, {}, plan,
            )):
                output = root / "out"
                prepare(root, source, output, control=False)
            raw = (output / "layer0.safetensors").read_bytes()
            header_size, = struct.unpack_from("<Q", raw)
            header = json.loads(raw[8:8 + header_size])
            self.assertEqual(set(header), set(expected))
            meta = json.loads((output / "prepared.json").read_bytes())
            self.assertEqual(meta["weight_sha256"], sha256(raw))
            self.assertEqual(meta["validated_shards"], pins)
            for name, tensor in header.items():
                start, stop = tensor["data_offsets"]
                self.assertEqual((tensor["dtype"], tensor["shape"]), ("BF16", [1]))
                self.assertEqual(raw[8 + header_size + start:8 + header_size + stop], expected[name])
                self.assertEqual(meta["tensor_sha256"][name], sha256(expected[name]))


if __name__ == "__main__":
    unittest.main()
