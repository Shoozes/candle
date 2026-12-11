import struct
import unittest

from ternary_row_oracle import pack_ptq1, quantize_q8, reciprocal_witness, unpack_ptq1


class SelectedPTQ1Tests(unittest.TestCase):
    def test_q8_reciprocal_boundary_uses_native_operation_order(self):
        witness = reciprocal_witness()
        group = struct.unpack_from("<32f", witness["reciprocal-input.f32le"])
        self.assertEqual(struct.unpack("<e32b", quantize_q8(group))[1], 0)
        self.assertEqual(struct.unpack("<e32b", quantize_q8(group, away_ties=True))[1], 1)
        self.assertEqual(witness["reciprocal-dot.f32le"].hex(), "0000000000c01a3b")

    def test_preserves_scale_bits_and_selected_trits_across_rows(self):
        scales = [0x0000, 0x0001, 0x3C01, 0x7BFF]
        trits = [(i * i // 3 + i + (i >> 3)) % 3 - 1 for i in range(512)]
        packed = pack_ptq1(trits, scales, (2, 256))
        self.assertEqual(len(packed), 112)
        for group, bits in enumerate(scales):
            with self.subTest(group=group):
                start = group * 28
                block = packed[start : start + 28]
                self.assertEqual(int.from_bytes(block[26:], "little"), bits)
                self.assertEqual(unpack_ptq1(block)[1], trits[group * 128 : (group + 1) * 128])

    def test_rejects_invalid_shape_and_partial_rows(self):
        for shape in ((1, 127), (2, 64), (0, 128), (True, 128), (1, 128, 1)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                pack_ptq1([0] * 128, [0], shape)
        for length in (127, 129):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "trit count"):
                pack_ptq1([0] * length, [0], (1, 128))
        for scales in ([], [0, 1]):
            with self.subTest(scales=scales), self.assertRaisesRegex(ValueError, "scale count"):
                pack_ptq1([0] * 128, scales, (1, 128))

    def test_rejects_invalid_values_in_later_groups(self):
        for trit in (-2, 2, True, 1.0):
            with self.subTest(trit=trit), self.assertRaisesRegex(ValueError, "trits must"):
                pack_ptq1([0] * 255 + [trit], [0, 0], (1, 256))
        for scale in (0x7C00, 0x7E00, 0x8000, 0xFFFF, 65536, -1, True, 1.0, float("nan")):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "binary16"):
                pack_ptq1([0] * 256, [0, scale], (1, 256))


if __name__ == "__main__":
    unittest.main()
