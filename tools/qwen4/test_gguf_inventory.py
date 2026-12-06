"""Tests for the Qwen4 mixed-format header inventory."""

import hashlib
from pathlib import Path
import struct
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inventory as inventory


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


@pytest.mark.parametrize(("code", "dtype", "size"), [
    (16, "IQ2_XXS", 66), (17, "IQ2_XS", 74), (18, "IQ3_XXS", 98),
    (21, "IQ3_S", 110), (22, "IQ2_S", 82), (23, "IQ4_XS", 136), (29, "IQ1_M", 56),
])
def test_iq_storage_is_accounted_but_not_admitted(code, dtype, size):
    header = make_header([(ROUTED, code, 256, 0)])
    stats, rows, _ = inventory.inventory_shard(header, len(header) + size)
    assert stats["tensor_bytes"] == size
    assert rows[ROUTED]["dtype"] == dtype
    assert rows[ROUTED]["qwen4_expected_dtype"] == "Q4_K"
    assert rows[ROUTED]["candle_generic_dtype"] is False
    assert rows[ROUTED]["slot_storage"] == "missing_candle_codec"


def test_span_accounting_and_separate_slot_limit():
    header = make_header([(ROUTED, 18, 256, 0), (HEAD, 14, 256, 128)])
    stats, rows, _ = inventory.inventory_shard(header, len(header) + 352)
    assert stats["header_bytes"] + stats["header_padding_bytes"] == len(header)
    assert stats["tensor_bytes"] == 308
    assert stats["tensor_padding_bytes"] == 30
    assert stats["trailing_padding_bytes"] == 14
    assert rows[HEAD]["offset"] == len(header) + 128
    assert rows[HEAD]["candle_generic_dtype"] is True
    assert rows[HEAD]["slot_storage"] == "qwen4_slot_type_mismatch"


def test_optional_mtp_stays_outside_required_slot_checks():
    name = "blk.40.ffn_down_exps.weight"
    header = make_header([(name, 18, 256, 0)])
    _, rows, _ = inventory.inventory_shard(header, len(header) + 98)
    assert rows[name]["slot_storage"] == "outside_text_profile"
    assert rows[name]["required"] is False
    assert rows[name]["bytes"] == 98


@pytest.mark.parametrize(("rows", "match"), [
    ([(ROUTED, 18, 256, 0), (ROUTED, 18, 256, 128)], "duplicate GGUF tensor name"),
    ([(ROUTED, 18, 256, 0), (HEAD, 14, 256, 96)], "overlapping"),
    ([(ROUTED, 1000, 256, 0)], "unknown storage geometry for GGML type 1000"),
    ([(ROUTED, 18, 255, 0)], "not divisible"),
    ([(HEAD, 14, 2**63, 0)], "tensor span"),
])
def test_malformed_header_is_refused(rows, match):
    header = make_header(rows)
    with pytest.raises(ValueError, match=match):
        inventory.inventory_shard(header, len(header) + 352)


@pytest.mark.parametrize(("status", "content_range"), [
    (200, None), (416, None), (206, "bytes 1-64/128"),
])
def test_inexact_http_response_is_not_read(monkeypatch, status, content_range):
    monkeypatch.setattr(inventory, "RANGE_BYTES", 64)
    response = MagicMock(status=status, headers={"Content-Range": content_range})
    response.__enter__.return_value = response
    with pytest.raises(ValueError, match="Exact HTTP 206"):
        inventory.fetch_header("https://example.invalid/header", 128, lambda *a, **k: response)
    response.read.assert_not_called()


def test_capture_extends_incomplete_prefix_then_retains_header_only(monkeypatch):
    header = make_header([(HEAD, 14, 256, 0)])
    data = header + bytes(210)
    monkeypatch.setattr(inventory, "RANGE_BYTES", 95)
    requested = []

    def read_range(url, file_bytes, start, size, opener):
        assert file_bytes == len(data)
        requested.append(start)
        return data[start:start + size]

    monkeypatch.setattr(inventory, "range_read", read_range)
    assert inventory.fetch_header("fixture", len(data)) == header
    assert requested == list(range(0, len(header), 95))
    monkeypatch.setattr(inventory, "MAX_HEADER_BYTES", 95)
    with pytest.raises(ValueError, match="incomplete header at the 95-byte ceiling"):
        inventory.fetch_header("fixture", len(data))


def test_replay_matches_map_and_digests(tmp_path, monkeypatch):
    inputs = {
        "main.header": make_header([(HEAD, 14, 256, 0)]),
        "ple.header": make_header([(inventory.PLE_TABLE, 30, 32, 0)], split=1),
    }
    monkeypatch.setattr(inventory, "SHARDS", (
        ("main.header", "model.gguf", len(inputs["main.header"]) + 210, "publisher-1"),
        ("ple.header", "ple.gguf", len(inputs["ple.header"]) + 64, "publisher-2"),
    ))
    inputs["allocation.txt"] = b"output.weight: Q6_K\n"

    def save_inputs():
        allocation = inputs["allocation.txt"]
        monkeypatch.setattr(inventory, "ALLOCATION_BYTES", len(allocation))
        monkeypatch.setattr(inventory, "ALLOCATION_SHA", hashlib.sha256(allocation).hexdigest())
        for name, raw in inputs.items():
            (tmp_path / name).write_bytes(raw)
        (tmp_path / "capture.json").write_bytes(inventory.encode({
            "revision": inventory.REVISION,
            "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()},
        }))

    save_inputs()
    report = inventory.replay(tmp_path)
    assert report["allocation"]["matched_rows"] == 1
    assert report["tensors"][inventory.PLE_TABLE]["slot_storage"] == "qwen4_slot_type_mismatch"
    assert inventory.encode(report) == inventory.encode(inventory.replay(tmp_path))
    (tmp_path / "ple.header").write_bytes(inputs["ple.header"][:-1])
    with pytest.raises(ValueError, match="Capture file digests disagree"):
        inventory.replay(tmp_path)
    inputs["allocation.txt"] = b"output.weight: Q8_0\n"
    save_inputs()
    with pytest.raises(ValueError, match="Publisher allocation differs at output.weight"):
        inventory.replay(tmp_path)


def test_duplicate_publisher_assignment_is_refused():
    with pytest.raises(ValueError, match="duplicate allocation row"):
        inventory.parse_allocation(b"output.weight: Q6_K\noutput.weight: Q8_0\n")
