"""Tests for the Qwen4 mixed-format header inventory."""

import hashlib
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inventory as inventory
from iq3_xxs_fixture import IQ3_XXS, IQ4_XS, tensor_selection


def gguf_string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def make_header(rows, split=0):
    metadata = (
        gguf_string("general.architecture") + struct.pack("<I", 8) + gguf_string("qwen4exp"),
        gguf_string("split.no") + struct.pack("<IH", 2, split),
        gguf_string("split.count") + struct.pack("<IH", 2, 2),
        gguf_string("split.tensors.count") + struct.pack("<Ii", 5, 2),
    )
    raw = b"GGUF" + struct.pack("<IQQ", 3, len(rows), len(metadata)) + b"".join(metadata)
    for name, dtype, width, offset in rows:
        raw += gguf_string(name) + struct.pack("<IQIQ", 1, width, dtype, offset)
    return raw.ljust((len(raw) + 31) // 32 * 32, b"\0")


ROUTED = "blk.8.ffn_down_exps.weight"
HEAD = "output.weight"


class GgufInventoryTests(unittest.TestCase):
    def test_iq_storage_and_generic_codec_are_accounted_separately(self):
        cases = (
            (16, "IQ2_XXS", 66), (17, "IQ2_XS", 74), (18, "IQ3_XXS", 98),
            (21, "IQ3_S", 110), (22, "IQ2_S", 82), (23, "IQ4_XS", 136), (29, "IQ1_M", 56),
        )
        for code, dtype, size in cases:
            with self.subTest(dtype=dtype):
                header = make_header([(ROUTED, code, 256, 0)])
                stats, rows, _ = inventory.inventory_shard(header, len(header) + size)
                self.assertEqual(stats["tensor_bytes"], size)
                row = rows[ROUTED]
                self.assertEqual(row["dtype"], dtype)
                self.assertEqual(row["qwen4_expected_dtype"], "Q4_K")
                self.assertIs(row["candle_generic_dtype"], True)
                self.assertEqual(row["slot_storage"], "qwen4_slot_type_mismatch")

    def test_span_accounting_and_separate_slot_limit(self):
        header = make_header([(ROUTED, 18, 256, 0), (HEAD, 14, 256, 128)])
        stats, rows, _ = inventory.inventory_shard(header, len(header) + 352)
        self.assertEqual(stats["header_bytes"] + stats["header_padding_bytes"], len(header))
        self.assertEqual(stats["tensor_bytes"], 308)
        self.assertEqual(stats["tensor_padding_bytes"], 30)
        self.assertEqual(stats["trailing_padding_bytes"], 14)
        self.assertEqual(rows[HEAD]["offset"], len(header) + 128)
        self.assertIs(rows[HEAD]["candle_generic_dtype"], True)
        self.assertEqual(rows[HEAD]["slot_storage"], "qwen4_slot_type_mismatch")

    def test_optional_mtp_stays_outside_required_slot_checks(self):
        name = "blk.40.ffn_down_exps.weight"
        header = make_header([(name, 18, 256, 0)])
        _, rows, _ = inventory.inventory_shard(header, len(header) + 98)
        self.assertEqual(rows[name]["slot_storage"], "outside_text_profile")
        self.assertIs(rows[name]["required"], False)
        self.assertEqual(rows[name]["bytes"], 98)

    def test_malformed_header_is_refused(self):
        cases = (
            ([(ROUTED, 18, 256, 0), (ROUTED, 18, 256, 128)], "duplicate GGUF tensor name"),
            ([(ROUTED, 1000, 256, 0)], "unknown storage geometry for GGML type 1000"),
            ([(ROUTED, 18, 255, 0)], "not divisible"),
            ([(HEAD, 14, 2**63, 0)], "tensor span"),
        )
        for rows, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                header = make_header(rows)
                inventory.inventory_shard(header, len(header) + 352)

    def test_overlapping_header_is_refused(self):
        header = make_header([(ROUTED, 18, 256, 0), (HEAD, 14, 256, 96)])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            inventory.inventory_shard(header, len(header) + 96 + 210)

    def test_inexact_http_response_is_not_read(self):
        cases = ((200, None), (416, None), (206, "bytes 1-64/128"))
        with patch.object(inventory, "RANGE_BYTES", 64):
            for status, content_range in cases:
                with self.subTest(status=status, content_range=content_range):
                    response = MagicMock(status=status, headers={"Content-Range": content_range})
                    response.__enter__.return_value = response
                    with self.assertRaisesRegex(ValueError, "Exact HTTP 206"):
                        inventory.fetch_header("https://example.invalid/header", 128,
                                               lambda *args, **kwargs: response)
                    response.read.assert_not_called()

    def test_capture_extends_incomplete_prefix_then_retains_header_only(self):
        header = make_header([(HEAD, 14, 256, 0)])
        data = header + bytes(210)
        requested = []

        def read_range(url, file_bytes, start, size, opener):
            self.assertEqual(file_bytes, len(data))
            requested.append(start)
            return data[start:start + size]

        with patch.multiple(inventory, RANGE_BYTES=95, range_read=read_range):
            self.assertEqual(inventory.fetch_header("fixture", len(data)), header)
            self.assertEqual(requested, list(range(0, len(header), 95)))
            with patch.object(inventory, "MAX_HEADER_BYTES", 95):
                with self.assertRaisesRegex(ValueError, "incomplete header at the 95-byte ceiling"):
                    inventory.fetch_header("fixture", len(data))

    def test_replay_matches_map_and_digests(self):
        inputs = {
            "main.header": make_header([(HEAD, 14, 256, 0)]),
            "ple.header": make_header([(inventory.PLE_TABLE, 30, 32, 0)], split=1),
            "allocation.txt": b"output.weight: Q6_K\n",
        }
        shards = (
            ("main.header", "model.gguf", len(inputs["main.header"]) + 210, "publisher-1"),
            ("ple.header", "ple.gguf", len(inputs["ple.header"]) + 64, "publisher-2"),
        )

        def save_inputs(path):
            for name, raw in inputs.items():
                (path / name).write_bytes(raw)
            (path / "capture.json").write_bytes(inventory.encode({
                "revision": inventory.REVISION,
                "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()},
            }))

        with TemporaryDirectory() as directory, patch.object(inventory, "SHARDS", shards):
            path = Path(directory)
            save_inputs(path)
            allocation = inputs["allocation.txt"]
            with patch.multiple(inventory, ALLOCATION_BYTES=len(allocation),
                                ALLOCATION_SHA=hashlib.sha256(allocation).hexdigest()):
                report = inventory.replay(path)
                self.assertEqual(report["allocation"]["matched_rows"], 1)
                self.assertEqual(report["tensors"][inventory.PLE_TABLE]["slot_storage"],
                                 "qwen4_slot_type_mismatch")
                self.assertEqual(inventory.encode(report), inventory.encode(inventory.replay(path)))
                (path / "ple.header").write_bytes(inputs["ple.header"][:-1])
                with self.assertRaisesRegex(ValueError, "Capture file digests disagree"):
                    inventory.replay(path)
            inputs["allocation.txt"] = b"output.weight: Q8_0\n"
            save_inputs(path)
            allocation = inputs["allocation.txt"]
            with patch.multiple(inventory, ALLOCATION_BYTES=len(allocation),
                                ALLOCATION_SHA=hashlib.sha256(allocation).hexdigest()):
                with self.assertRaisesRegex(ValueError, "Publisher allocation differs at output.weight"):
                    inventory.replay(path)

    def test_duplicate_publisher_assignment_is_refused(self):
        with self.assertRaisesRegex(ValueError, "duplicate allocation row"):
            inventory.parse_allocation(b"output.weight: Q6_K\noutput.weight: Q8_0\n")

    def test_block_receipt_expert_field_follows_tensor_rank(self):
        self.assertIsNone(tensor_selection(IQ4_XS)["expert"])
        self.assertEqual(tensor_selection(IQ3_XXS)["expert"], 0)
