"""Model-free real-width checks for the independent packed w3 reference."""

import math
import json
import struct
import unittest
from types import SimpleNamespace
from hashlib import sha256
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import real_oracle
from tools.lfm3.reference_probe import verify_real_admission
from .contract import identity


def pack_ptq1(codes, scale):
    encoded = bytearray()
    for start, lanes, digits, padding in ((0, 16, 5, 1), (80, 8, 5, 1), (120, 2, 4, 3)):
        for lane in range(lanes):
            value = 0
            for digit in range(digits):
                value = value * 3 + int(codes[start + digit * lanes + lane]) + 1
            encoded.append((value * padding * 256 + 242) // 243)
    encoded.extend(struct.pack("<e", scale))
    return bytes(encoded)


def make_weights(rows, width):
    output = bytearray()
    dense = np.empty((rows, width), dtype=np.float32)
    for row in range(rows):
        for block in range(width // 128):
            codes = np.array([((row * 13 + block * 7 + index * 5) % 3) - 1
                              for index in range(128)], dtype=np.int8)
            scale = np.float32((2 + (row + block) % 4) / 32)
            output.extend(pack_ptq1(codes, scale))
            dense[row, block * 128:(block + 1) * 128] = codes.astype(np.float32) * scale
    return bytes(output), dense


def dense_activation_reference(activations):
    rotated = real_oracle.rotate_signed_hadamard(activations)
    rows = rotated.reshape(-1, rotated.shape[-1])
    output = np.empty_like(rows)
    for row_index, row in enumerate(rows):
        for start in range(0, len(row), 32):
            block = row[start:start + 32]
            maximum = max(abs(float(value)) for value in block)
            scale = np.float32(maximum / 127) if maximum else np.float32(0)
            quantized = [int(math.copysign(math.floor(abs(float(value / scale)) + 0.5), float(value / scale)))
                         if scale else 0 for value in block]
            half_scale = np.float32(np.float16(scale))
            output[row_index, start:start + 32] = np.asarray(quantized, dtype=np.float32) * half_scale
    return output


class RealOracleTest(unittest.TestCase):
    def test_teacher_hook_admission_binds_the_config_checkpoint_and_sidecar(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path, weights_path, packed_path = (root / name for name in ("config.json", "model.safetensors", "w3.ptq1"))
            config = {"tie_word_embeddings": True, "hidden_size": 2048, "intermediate_size": 7680}
            config_path.write_text(json.dumps(config), encoding="utf-8")
            weights_path.write_bytes(b"pinned-shard")
            packed_path.write_bytes(b"packed-w3")
            identities = {"config": identity(config_path), "weights": identity(weights_path),
                          "packed": identity(packed_path)}
            candidate = {
                "assets": {"config": identities["config"], "packed": identities["packed"]},
                "source_shard": identities["weights"],
                "checkpoint": {"revision": "1da06bec6a819da10b54c67e5c90972b46d81871"},
                "replaced_tensor": {"role": "model.layers.0.feed_forward.w3.weight", "packed": identities["packed"],
                                    "source": {"shape": [7680, 2048], "dtype": "BF16"}},
                "tied_embedding_output_role": "model.embed_tokens.weight",
            }
            encoded = (json.dumps(candidate, sort_keys=True, separators=(",", ":")) + "\n").encode()
            admission_path = root / "admission.json"
            admission_path.write_bytes(json.dumps({
                "schema": "candle.lfm3.real-checkpoint-admission.v1", "inputs_verified": True,
                "model_runs": 0, "candidate": candidate, "candidate_sha256": sha256(encoded).hexdigest(),
            }).encode())
            args = SimpleNamespace(real_admission=admission_path, config=config_path,
                                    weights=weights_path, packed_w3=packed_path)
            with self.assertRaisesRegex(ValueError, "candidate hash mismatch"):
                verify_real_admission(args, config)
            with patch("tools.lfm3.reference_probe.REAL_W3_CANDIDATE_SHA", sha256(encoded).hexdigest()):
                self.assertEqual(verify_real_admission(args, config)["sha256"], identities["packed"]["sha256"])
                packed_path.write_bytes(b"altered-w3")
                with self.assertRaisesRegex(ValueError, "packed differs"):
                    verify_real_admission(args, config)

    def test_rotation_is_orthonormal_for_multiple_rows_and_single_decode_row(self):
        values = np.random.default_rng(153).normal(size=(3, 2048)).astype(np.float32)
        rotated = real_oracle.rotate_signed_hadamard(values)
        np.testing.assert_allclose(np.sum(values * values, axis=-1), np.sum(rotated * rotated, axis=-1),
                                   rtol=2e-6, atol=2e-4)
        one = real_oracle.rotate_signed_hadamard(values[-1:])
        np.testing.assert_array_equal(one, rotated[-1:])

    def test_q8_rounds_ties_away_and_zero_groups_stay_zero(self):
        values = np.zeros((1, 512), dtype=np.float32)
        values[0, :3] = np.asarray([1.0, 0.5 / 127, -0.5 / 127], dtype=np.float32)
        codes, scales = real_oracle._q8_0(values)
        self.assertTrue(np.all(codes[0, 1] == 0))
        self.assertEqual(scales[0, 1], 0)
        self.assertEqual(codes[0, 0, :3].tolist(), [127, 1, -1])

    def test_packed_projection_matches_independent_dense_decode_for_prefill_and_decode(self):
        width, output_rows = 2048, 4
        packed, dense_weights = make_weights(output_rows, width)
        activations = np.random.default_rng(92).normal(size=(2, 3, width)).astype(np.float32) * 0.4
        rotated = real_oracle.rotate_signed_hadamard(activations.reshape(-1, width))
        dense_activations = dense_activation_reference(activations)
        expected = (dense_activations @ dense_weights.T).reshape(2, 3, output_rows)
        actual = real_oracle.project_w3(activations, packed, out_features=output_rows, in_features=width,
                                        row_tile=2)
        dense_oracle = real_oracle.project_dense_oracle(activations, packed, out_features=output_rows,
                                                        in_features=width, row_tile=2)
        self.assertEqual(actual.shape, (2, 3, output_rows))
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(dense_oracle, expected, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(actual, dense_oracle, rtol=2e-5, atol=2e-5)
        decoded = real_oracle.project_w3(activations[:, -1:, :], packed, out_features=output_rows,
                                         in_features=width, row_tile=1)
        self.assertEqual(decoded.shape, (2, 1, output_rows))
        np.testing.assert_array_equal(decoded[:, 0], actual[:, -1])
        self.assertEqual(rotated.shape, (6, width))

    def test_malformed_projection_shape_and_payload_are_refused(self):
        with self.assertRaisesRegex(ValueError, "divisible by 512"):
            real_oracle.rotate_signed_hadamard(np.zeros((1, 2048 + 32), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "payload length"):
            real_oracle.project_w3(np.zeros((1, 2048), dtype=np.float32), b"", out_features=2)
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            real_oracle._unpack_trits(bytes(26) + struct.pack("<e", float("nan")))


if __name__ == "__main__":
    unittest.main()
