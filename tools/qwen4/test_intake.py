"""Model-free failure and reference tests; no network or optional packages."""

import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import intake
import ngram_oracle


FIXTURES = intake.ROOT / "tests/fixtures/qwen4"


class Response:
    def __init__(self, status, content_range, payload):
        self.status = status
        self.headers = {"Content-Range": content_range}
        self.payload = payload
        self.reads = []

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False

    def read(self, count):
        self.reads.append(count)
        return self.payload[:count]


class MetadataTests(unittest.TestCase):
    def test_duplicate_and_nonfinite_json_are_rejected(self):
        for raw in [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'[]']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                intake.parse_json(raw)

    def test_integral_decimal_payload_total_is_exact(self):
        value = intake.parse_json(b'{"total_size":113646523896.0}')["total_size"]
        self.assertEqual(intake.exact_total(value), 113646523896)
        for value in [True, 12.0, "12", 0, intake.Decimal("12.5")]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                intake.exact_total(value)

    def test_relative_names_cannot_escape_or_use_windows_drive(self):
        for name in ["../x", "/tmp/x", "a/../x", "a//b", "C:/x", "a\\x"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                intake.safe_relative(name)
        self.assertEqual(intake.safe_relative("checkpoint/config.json"), Path("checkpoint/config.json"))

    def test_regular_file_read_is_bounded_and_identity_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample").write_bytes(b"abcdef")
            with self.assertRaises(ValueError):
                intake.read_bounded(root / "sample", 5)
            with self.assertRaises(ValueError):
                intake.checked_artifact(root, "sample", {"bytes": 6, "sha256": "0" * 64})

    def test_range_ignoring_server_is_rejected_without_body_read(self):
        response = Response(200, None, b"whole huge model")
        with self.assertRaises(ValueError):
            intake.range_read("https://example.invalid/file", 100, 8, 4,
                              opener=lambda *a, **k: response)
        self.assertEqual(response.reads, [])

    def test_wrong_range_is_rejected_without_body_read(self):
        response = Response(206, "bytes 0-3/100", b"abcd")
        with self.assertRaises(ValueError):
            intake.range_read("https://example.invalid/file", 100, 8, 4,
                              opener=lambda *a, **k: response)
        self.assertEqual(response.reads, [])

    def test_exact_range_and_short_or_long_body(self):
        for payload, accepted in [(b"abcd", True), (b"abc", False), (b"abcde", False)]:
            response = Response(206, "bytes 8-11/100", payload)
            with self.subTest(payload=payload):
                if accepted:
                    self.assertEqual(intake.range_read("https://example.invalid/file", 100, 8, 4,
                                                      opener=lambda *a, **k: response), payload)
                else:
                    with self.assertRaises(ValueError):
                        intake.range_read("https://example.invalid/file", 100, 8, 4,
                                          opener=lambda *a, **k: response)
                self.assertEqual(response.reads, [5])

    def test_invalid_range_never_opens_connection(self):
        def forbidden(*args, **kwargs):
            self.fail("Invalid range reached opener")
        for start, length in [(-1, 8), (0, 0), (99, 2), (0, intake.MAX_HEADER_BYTES + 1)]:
            with self.subTest(start=start, length=length), self.assertRaises(ValueError):
                intake.range_read("https://example.invalid/file", 100, start, length, opener=forbidden)

    def test_output_rerun_is_idempotent_and_changed_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intake.publish_json_files(root, {"first.json": {"value": 1}})
            before = (root / "first.json").read_bytes()
            self.assertNotIn(b"\r", before)
            intake.publish_json_files(root, {"first.json": {"value": 1}})
            with self.assertRaises(ValueError):
                intake.publish_json_files(root, {"second.json": {}, "first.json": {"value": 2}})
            self.assertEqual((root / "first.json").read_bytes(), before)
            self.assertFalse((root / "second.json").exists())

    def test_audit_output_that_appears_at_publication_is_checked(self):
        link = intake.os.link
        for matches in (True, False):
            with self.subTest(matches=matches), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                destination = root / "audit.json"
                expected = b'{\n  "value": 1\n}\n'
                competing = expected if matches else b"other writer's evidence\n"

                def publish_competing_output(pending, output):
                    self.assertEqual(Path(pending).read_bytes(), expected)
                    self.assertEqual(output, destination)
                    output.write_bytes(competing)
                    link(pending, output)

                with patch.object(intake.os, "link", side_effect=publish_competing_output):
                    if matches:
                        intake.publish_json_files(root, {"audit.json": {"value": 1}})
                    else:
                        with self.assertRaisesRegex(ValueError, "Existing output differs"):
                            intake.publish_json_files(root, {"audit.json": {"value": 1}})
                self.assertEqual(destination.read_bytes(), competing)
                self.assertEqual(list(root.iterdir()), [destination])


class HeaderTests(unittest.TestCase):
    def audit(self, header, data_bytes=16, weight_map=None):
        raw = json.dumps(header).encode()
        expected = {"header_bytes": len(raw), "header_sha256": intake.sha256(raw),
                    "file_bytes": 8 + len(raw) + data_bytes}
        return intake.validate_header(raw, "file", expected, weight_map or {"a": "file", "b": "file"})

    def good(self):
        # JSON order intentionally differs from physical data order.
        return {"b": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [8, 16]},
                "a": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}

    def test_physical_offsets_come_from_header_not_name_order(self):
        tensors = self.audit(self.good())
        self.assertEqual(tensors["b"]["file_data_offset"] - tensors["a"]["file_data_offset"], 8)

    def test_overlap_gap_wrong_shape_dtype_and_index_are_rejected(self):
        mutations = [
            ("b", "data_offsets", [7, 15]), ("b", "data_offsets", [9, 17]),
            ("a", "shape", [2, 3]), ("a", "shape", [True, 4]),
            ("a", "dtype", "F32"), ("a", "data_offsets", [-1, 7]),
        ]
        for name, key, value in mutations:
            header = self.good()
            header[name][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.audit(header)
        with self.assertRaises(ValueError):
            self.audit(self.good(), weight_map={"a": "other", "b": "file"})
        with self.assertRaises(ValueError):
            self.audit(self.good(), data_bytes=17)

    def test_pinned_header_digest_is_checked_before_use(self):
        raw = json.dumps(self.good()).encode()
        with self.assertRaises(ValueError):
            intake.validate_header(raw, "file", {"header_bytes": len(raw), "header_sha256": "0" * 64}, {})


class CheckpointConstantTests(unittest.TestCase):
    def setUp(self):
        self.lock = intake.load_lock()
        self.constants = intake.read_json(FIXTURES / "checkpoint-ple-constants.json")
        self.tensors = {item["tensor_name"]: {"shape": item["shape"], "dtype": item["dtype"],
                                             "data_offsets": item["data_offsets"]}
                        for item in self.constants["constants"].values()}
        self.golden = intake.read_json(FIXTURES / "ngram-golden.json")

    def test_actual_i64_payloads_match_independent_reference(self):
        admitted = intake.validate_constants(self.constants, self.lock, self.tensors)
        for source, destination in [("layer_multipliers", "layer_multipliers"),
                                    ("ngram_heads_offsets", "head_offsets"),
                                    ("ngram_heads_vocab_sizes", "head_vocab_sizes")]:
            self.assertEqual(admitted[source]["values"], self.golden["layout"][destination])

    def test_f32_cast_is_detectably_wrong(self):
        constants = copy.deepcopy(self.constants)
        value = constants["constants"]["layer_multipliers"]
        value["values"] = [int(struct.unpack("<f", struct.pack("<f", n))[0]) for n in value["values"]]
        self.assertNotEqual(value["values"], self.golden["layout"]["layer_multipliers"])
        value["payload_sha256"] = intake.sha256(struct.pack("<3q", *value["values"]))
        with self.assertRaises(ValueError):
            intake.validate_constants(constants, self.lock, self.tensors)

    def test_mutating_value_and_local_digest_cannot_replace_pinned_constant(self):
        constants = copy.deepcopy(self.constants)
        value = constants["constants"]["layer_multipliers"]
        value["values"][0] += 2
        value["payload_sha256"] = intake.sha256(struct.pack("<3q", *value["values"]))
        with self.assertRaises(ValueError):
            intake.validate_constants(constants, self.lock, self.tensors)

    def test_non_integer_constant_is_rejected(self):
        for value in [True, 1.0, -1, 1 << 63]:
            constants = copy.deepcopy(self.constants)
            constants["constants"]["layer_multipliers"]["values"][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                intake.validate_constants(constants, self.lock, self.tensors)

    def test_complete_cached_fetch_never_uses_network_or_replaces_constants(self):
        filename = "model-00033-of-00033.safetensors"
        header = {name: tensor for name, tensor in self.tensors.items()}
        raw_header = json.dumps(header).encode()
        raw_index = json.dumps({"weight_map": {name: filename for name in header}}).encode()
        lock = copy.deepcopy(self.lock)
        lock["artifacts"] = {"checkpoint/model.safetensors.index.json": {
            "bytes": len(raw_index), "sha256": intake.sha256(raw_index), "url": "unused",
        }}
        lock["safetensors_files"] = {filename: {
            "header_bytes": len(raw_header), "header_sha256": intake.sha256(raw_header),
            "file_bytes": 8 + len(raw_header) + 280,
        }}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoint").mkdir()
            (root / "headers").mkdir()
            (root / "checkpoint/model.safetensors.index.json").write_bytes(raw_index)
            (root / "headers" / (filename + ".header.json")).write_bytes(raw_header)
            constant_path = root / "checkpoint-ple-constants.json"
            constant_path.write_bytes(json.dumps(self.constants).encode())
            before = constant_path.read_bytes()
            with patch.object(intake.urllib.request, "urlopen", side_effect=AssertionError("Network used")):
                intake.fetch(root, lock)
                self.assertEqual(constant_path.read_bytes(), before)
                corrupted = copy.deepcopy(self.constants)
                corrupted["constants"]["layer_multipliers"]["values"][0] += 2
                constant_path.write_bytes(json.dumps(corrupted).encode())
                before = constant_path.read_bytes()
                with self.assertRaises(ValueError):
                    intake.fetch(root, lock)
                self.assertEqual(constant_path.read_bytes(), before)

    def test_independent_history_oracles_and_recorded_chunks(self):
        layout = self.golden["layout"]
        for case in self.golden["cases"]:
            result = ngram_oracle.chunk_result(case["input_ids"], case["history_before"], layout)
            self.assertEqual(result["expected_ids"], case["expected_ids"])
            self.assertEqual(result["history_after"], case["history_after"])
            for plan in case["chunk_plans"]:
                history, combined = case["history_before"], []
                for chunk in plan["chunks"]:
                    result = ngram_oracle.chunk_result(chunk["input_ids"], history, layout)
                    self.assertEqual(result["expected_ids"], chunk["expected_ids"])
                    history = result["history_after"]
                    combined.extend(result["expected_ids"])
                self.assertEqual(combined, case["expected_ids"])
        for invalid in [[], [-1], [layout["unigram_vocab_size"]]]:
            with self.assertRaises(ValueError):
                ngram_oracle.chunk_result(invalid, [layout["hash_eos_token_id"]] * 2, layout)


if __name__ == "__main__":
    unittest.main()
