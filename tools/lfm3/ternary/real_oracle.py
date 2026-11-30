"""Independent NumPy reference for the admitted real LFM3 layer-0 w3 path."""

import math
import struct

import numpy as np

HADAMARD_BLOCK = 512
PTQ1_BLOCK = 128
Q8_BLOCK = 32
PTQ1_BYTES = 28


def _f32(value):
    return np.asarray(value, dtype=np.float32)


def signs(width):
    if type(width) is not int or width <= 0 or width % HADAMARD_BLOCK:
        raise ValueError("real LFM3 w3 width must be divisible by 512")
    index = np.arange(width, dtype=np.int64)
    return np.where((index * 19 + index // 7) % 11 < 5, 1.0, -1.0).astype(np.float32)


def rotate_signed_hadamard(values):
    """Apply the pinned 512-wide signed Walsh-Hadamard transform in f32."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1:
        raise ValueError("rotation input must have a final feature dimension")
    width = values.shape[-1]
    row_signs = signs(width)
    result = (values * row_signs).copy().reshape(-1, width)
    for start in range(0, width, HADAMARD_BLOCK):
        block = result[:, start:start + HADAMARD_BLOCK]
        stride = 1
        while stride < HADAMARD_BLOCK:
            pairs = block.reshape(-1, HADAMARD_BLOCK // (stride * 2), 2, stride)
            left = pairs[:, :, 0, :].copy()
            right = pairs[:, :, 1, :].copy()
            pairs[:, :, 0, :] = _f32(left + right)
            pairs[:, :, 1, :] = _f32(left - right)
            stride *= 2
        block *= np.float32(1.0 / math.sqrt(HADAMARD_BLOCK))
    return result.reshape(values.shape)


def _q8_0(values):
    if values.shape[-1] % Q8_BLOCK:
        raise ValueError("Q8_0 activation width must be divisible by 32")
    blocks = values.reshape(-1, values.shape[-1] // Q8_BLOCK, Q8_BLOCK)
    maxima = np.max(np.abs(blocks), axis=-1)
    scales = _f32(maxima / np.float32(127.0))
    inverse = np.divide(np.float32(1.0), scales, out=np.zeros_like(scales), where=scales != 0)
    unrounded = _f32(blocks * inverse[..., None])
    # Widen the addition so a float32 neighbor below a tie cannot round up to it.
    rounded = np.copysign(np.floor(np.abs(unrounded).astype(np.float64) + 0.5), unrounded)
    codes = np.clip(rounded, -127, 127).astype(np.int8)
    stored_scales = scales.astype(np.float16).astype(np.float32)
    return codes, stored_scales


def _unpack_trits(block):
    if len(block) != PTQ1_BYTES:
        raise ValueError("PTQ1_0 block must contain 28 bytes")
    scale = struct.unpack_from("<e", block, 26)[0]
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("PTQ1_0 block scale must be finite and nonnegative")
    output = np.empty(PTQ1_BLOCK, dtype=np.int8)
    for data, base, lanes, digits in ((block[:16], 0, 16, 5),
                                       (block[16:24], 80, 8, 5),
                                       (block[24:26], 120, 2, 4)):
        packed = np.frombuffer(data, dtype=np.uint8).astype(np.uint16)
        for digit in range(digits):
            shifted = (packed.astype(np.uint8) * np.uint8(3**digit)).astype(np.uint8)
            trit = ((shifted.astype(np.uint16) * 3) >> 8).astype(np.int16) - 1
            output[base + digit * lanes:base + (digit + 1) * lanes] = trit.astype(np.int8)
    return output, np.float32(scale)


def _decode_weight_rows(packed, start, stop, width):
    groups = width // PTQ1_BLOCK
    row_bytes = groups * PTQ1_BYTES
    values = np.empty((stop - start, width), dtype=np.float32)
    scales = np.empty((stop - start, groups), dtype=np.float32)
    for output_row, packed_row in enumerate(range(start, stop)):
        row_start = packed_row * row_bytes
        for group in range(groups):
            offset = row_start + group * PTQ1_BYTES
            codes, scale = _unpack_trits(packed[offset:offset + PTQ1_BYTES])
            values[output_row, group * PTQ1_BLOCK:(group + 1) * PTQ1_BLOCK] = codes
            scales[output_row, group] = scale
    return values.reshape(-1, groups, 4, Q8_BLOCK), scales


def project_w3(activations, packed, *, out_features=7680, in_features=2048, row_tile=64):
    """Run signed-Hadamard, Q8_0 activation and PTQ1_0 w3 projection.

    `activations` is any leading batch/sequence shape ending in 2048. `packed`
    contains row-major PTQ1_0 output rows. Returns float32 with the same leading
    dimensions and a final dimension of `out_features`.
    """
    activations = np.asarray(activations, dtype=np.float32)
    if (activations.ndim < 1 or activations.shape[-1] != in_features
            or in_features <= 0 or in_features % HADAMARD_BLOCK
            or type(out_features) is not int or out_features <= 0
            or type(row_tile) is not int or row_tile <= 0):
        raise ValueError("invalid real w3 activation or output dimensions")
    if not np.isfinite(activations).all():
        raise ValueError("real w3 activations must be finite")
    packed = memoryview(packed).cast("B")
    groups = in_features // PTQ1_BLOCK
    row_bytes = groups * PTQ1_BYTES
    expected_bytes = out_features * row_bytes
    if len(packed) != expected_bytes:
        raise ValueError(f"PTQ1_0 w3 payload length must be {expected_bytes} bytes")

    shape = activations.shape
    flat = activations.reshape(-1, in_features)
    rotated = rotate_signed_hadamard(flat)
    activation_codes, activation_scales = _q8_0(rotated)
    activation_codes = activation_codes.reshape(-1, groups, 4, Q8_BLOCK).astype(np.int32)
    activation_scales = activation_scales.reshape(-1, groups, 4)
    result = np.empty((len(flat), out_features), dtype=np.float32)
    for start in range(0, out_features, row_tile):
        stop = min(start + row_tile, out_features)
        codes, weight_scales = _decode_weight_rows(packed, start, stop, in_features)
        integer_dots = np.einsum("rbgk,nbgk->nrbg", codes.astype(np.int32), activation_codes,
                                 dtype=np.int32, optimize=True)
        accumulated = np.zeros((len(flat), stop - start, groups), dtype=np.float32)
        for subblock in range(4):
            term = _f32(integer_dots[:, :, :, subblock] * activation_scales[:, None, :, subblock])
            accumulated = _f32(accumulated + term)
        row_values = np.zeros((len(flat), stop - start), dtype=np.float32)
        for group in range(groups):
            row_values = _f32(row_values + _f32(accumulated[:, :, group] * weight_scales[None, :, group]))
        result[:, start:stop] = row_values
    return result.reshape(*shape[:-1], out_features)


def project_dense_oracle(activations, packed, *, out_features, in_features, row_tile=32):
    """Compare packed matmul with an independently dequantized dense projection."""
    activations = np.asarray(activations, dtype=np.float32)
    if activations.ndim < 1 or activations.shape[-1] != in_features:
        raise ValueError("dense oracle activation width differs from the weight width")
    flat = activations.reshape(-1, in_features)
    rotated = rotate_signed_hadamard(flat)
    activation_codes, activation_scales = _q8_0(rotated)
    activation_dense = (activation_codes.astype(np.float32)
                        * activation_scales[..., None]).reshape(-1, in_features)
    groups = in_features // PTQ1_BLOCK
    row_bytes = groups * PTQ1_BYTES
    if len(packed) != out_features * row_bytes:
        raise ValueError("dense oracle packed weight payload length differs")
    output = np.empty((len(flat), out_features), dtype=np.float32)
    for start in range(0, out_features, row_tile):
        stop = min(start + row_tile, out_features)
        codes, scales = _decode_weight_rows(memoryview(packed).cast("B"), start, stop, in_features)
        dense = _f32(codes.reshape(stop - start, in_features) * np.repeat(scales, PTQ1_BLOCK, axis=1))
        output[:, start:stop] = _f32(activation_dense @ dense.T)
    return output.reshape(*activations.shape[:-1], out_features)
