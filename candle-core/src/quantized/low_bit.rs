use super::k_quants::{BlockQ8_0, GgmlType, QK8_0};
use super::GgmlDType;
use half::f16;

pub(super) const QK1_0: usize = 128;
pub(super) const QK2_0: usize = 64;
pub(super) const QK_PQ2_0: usize = 128;
pub(super) const QK_PTQ1_0: usize = 128;

// The scale is kept as little-endian bytes. A GGUF block needs no host alignment.
#[derive(Clone)]
#[repr(C)]
pub(super) struct BlockQ1_0 {
    scale: [u8; 2],
    codes: [u8; QK1_0 / 8],
}

#[derive(Clone)]
#[repr(C)]
pub(super) struct BlockQ2_0 {
    scale: [u8; 2],
    codes: [u8; QK2_0 / 4],
}

#[derive(Clone)]
#[repr(C)]
pub(super) struct BlockPQ2_0 {
    scale: [u8; 2],
    codes: [u8; QK_PQ2_0 / 4],
}

#[derive(Clone)]
#[repr(C)]
pub(super) struct BlockPTQ1_0 {
    wide: [u8; 16],
    narrow: [u8; 8],
    tail: [u8; 2],
    scale: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ1_0>() == 18);
const _: () = assert!(std::mem::size_of::<BlockQ2_0>() == 18);
const _: () = assert!(std::mem::size_of::<BlockPQ2_0>() == 34);
const _: () = assert!(std::mem::size_of::<BlockPTQ1_0>() == 28);

// Codec and scalar dot contract: PrismML-Eng/llama.cpp at 41c86f7 (MIT).
fn binary_code(codes: &[u8], idx: usize) -> i32 {
    2 * i32::from((codes[idx / 8] >> (idx % 8)) & 1) - 1
}

fn two_bit_code(codes: &[u8], idx: usize) -> i32 {
    i32::from((codes[idx / 4] >> (2 * (idx % 4))) & 3) - 1
}

fn max_abs(src: &[f32]) -> f32 {
    src.iter().fold(0f32, |max, value| max.max(value.abs()))
}

fn encode_two_bit(src: &[f32], scale_bytes: &mut [u8; 2], codes: &mut [u8]) {
    let scale = max_abs(src);
    let inv_scale = if scale > 0.0 { scale.recip() } else { 0.0 };
    *scale_bytes = f16::from_f32(scale).to_le_bytes();
    for (packed, values) in codes.iter_mut().zip(src.chunks_exact(4)) {
        *packed = 0;
        for (idx, &value) in values.iter().enumerate() {
            let code = (value * inv_scale).round().clamp(-1.0, 2.0) as i8 + 1;
            *packed |= (code as u8) << (2 * idx);
        }
    }
}

fn decode(scale: [u8; 2], dst: &mut [f32], code: impl Fn(usize) -> i32) {
    let scale = f16::from_le_bytes(scale).to_f32();
    for (idx, value) in dst.iter_mut().enumerate() {
        *value = code(idx) as f32 * scale;
    }
}

fn dot_block(scale: [u8; 2], activations: &[BlockQ8_0], code: impl Fn(usize) -> i32) -> f32 {
    let mut sum = 0.0;
    for (block_idx, activation) in activations.iter().enumerate() {
        let integer_dot: i32 = activation
            .qs
            .iter()
            .enumerate()
            .map(|(idx, &value)| code(block_idx * QK8_0 + idx) * i32::from(value))
            .sum();
        sum += activation.d.to_f32() * integer_dot as f32;
    }
    f16::from_le_bytes(scale).to_f32() * sum
}

impl GgmlType for BlockQ1_0 {
    const DTYPE: GgmlDType = GgmlDType::Q1_0;
    const BLCK_SIZE: usize = QK1_0;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, dst) in xs.iter().zip(ys.chunks_exact_mut(QK1_0)) {
            decode(block.scale, dst, |idx| binary_code(&block.codes, idx));
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (src, block) in xs.chunks_exact(QK1_0).zip(ys.iter_mut()) {
            let scale = src.iter().map(|value| value.abs()).sum::<f32>() / QK1_0 as f32;
            block.scale = f16::from_f32(scale).to_le_bytes();
            for (packed, values) in block.codes.iter_mut().zip(src.chunks_exact(8)) {
                *packed = 0;
                for (shift, &value) in values.iter().enumerate() {
                    *packed |= u8::from(value >= 0.0) << shift;
                }
            }
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK1_0));
        xs[..n / QK1_0]
            .iter()
            .zip(ys[..n / QK8_0].chunks_exact(QK1_0 / QK8_0))
            .map(|(block, activations)| {
                dot_block(block.scale, activations, |idx| {
                    binary_code(&block.codes, idx)
                })
            })
            .sum()
    }
}

impl GgmlType for BlockQ2_0 {
    const DTYPE: GgmlDType = GgmlDType::Q2_0;
    const BLCK_SIZE: usize = QK2_0;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, dst) in xs.iter().zip(ys.chunks_exact_mut(QK2_0)) {
            decode(block.scale, dst, |idx| two_bit_code(&block.codes, idx));
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (src, block) in xs.chunks_exact(QK2_0).zip(ys.iter_mut()) {
            encode_two_bit(src, &mut block.scale, &mut block.codes);
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK2_0));
        xs[..n / QK2_0]
            .iter()
            .zip(ys[..n / QK8_0].chunks_exact(QK2_0 / QK8_0))
            .map(|(block, activations)| {
                dot_block(block.scale, activations, |idx| {
                    two_bit_code(&block.codes, idx)
                })
            })
            .sum()
    }
}

impl GgmlType for BlockPQ2_0 {
    const DTYPE: GgmlDType = GgmlDType::PQ2_0;
    const BLCK_SIZE: usize = QK_PQ2_0;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, dst) in xs.iter().zip(ys.chunks_exact_mut(QK_PQ2_0)) {
            decode(block.scale, dst, |idx| two_bit_code(&block.codes, idx));
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (src, block) in xs.chunks_exact(QK_PQ2_0).zip(ys.iter_mut()) {
            encode_two_bit(src, &mut block.scale, &mut block.codes);
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK_PQ2_0));
        xs[..n / QK_PQ2_0]
            .iter()
            .zip(ys[..n / QK8_0].chunks_exact(QK_PQ2_0 / QK8_0))
            .map(|(block, activations)| {
                dot_block(block.scale, activations, |idx| {
                    two_bit_code(&block.codes, idx)
                })
            })
            .sum()
    }
}

fn unpack_trits(lanes: &[u8], dst: &mut [i8]) {
    for (row, multiplier) in dst.chunks_exact_mut(lanes.len()).zip([1, 3, 9, 27, 81]) {
        for (out, &packed) in row.iter_mut().zip(lanes) {
            let shifted = packed.wrapping_mul(multiplier);
            *out = ((u16::from(shifted) * 3) >> 8) as i8 - 1;
        }
    }
}

fn pack_trits(src: &[f32], lanes: &mut [u8], inv_scale: f32) {
    let rows = src.chunks_exact(lanes.len());
    // The four-trit tail leaves the least significant base-3 digit empty.
    let padding = if rows.len() == 4 { 3 } else { 1 };
    for (lane, out) in lanes.iter_mut().enumerate() {
        let packed = rows.clone().fold(0u16, |packed, row| {
            let trit = (row[lane] * inv_scale).round().clamp(-1.0, 1.0) as i8 + 1;
            packed * 3 + trit as u16
        });
        *out = (packed * padding * 256).div_ceil(243) as u8;
    }
}

impl BlockPTQ1_0 {
    fn trits(&self) -> [i8; QK_PTQ1_0] {
        // The pinned scalar format visits 16 lanes, then 8, then the two tail
        // lanes. Each digit spans the whole lane group before the next digit.
        let mut trits = [0; QK_PTQ1_0];
        let (wide, rest) = trits.split_at_mut(80);
        let (narrow, tail) = rest.split_at_mut(40);
        unpack_trits(&self.wide, wide);
        unpack_trits(&self.narrow, narrow);
        unpack_trits(&self.tail, tail);
        trits
    }
}

impl GgmlType for BlockPTQ1_0 {
    const DTYPE: GgmlDType = GgmlDType::PTQ1_0;
    const BLCK_SIZE: usize = QK_PTQ1_0;
    type VecDotType = BlockQ8_0;

    fn to_float(xs: &[Self], ys: &mut [f32]) {
        for (block, dst) in xs.iter().zip(ys.chunks_exact_mut(QK_PTQ1_0)) {
            let trits = block.trits();
            decode(block.scale, dst, |idx| i32::from(trits[idx]));
        }
    }

    fn from_float(xs: &[f32], ys: &mut [Self]) {
        for (src, block) in xs.chunks_exact(QK_PTQ1_0).zip(ys.iter_mut()) {
            let scale = max_abs(src);
            let inv_scale = if scale > 0.0 { scale.recip() } else { 0.0 };
            block.scale = f16::from_f32(scale).to_le_bytes();
            pack_trits(&src[..80], &mut block.wide, inv_scale);
            pack_trits(&src[80..120], &mut block.narrow, inv_scale);
            pack_trits(&src[120..], &mut block.tail, inv_scale);
        }
    }

    fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        Self::vec_dot_unopt(n, xs, ys)
    }

    fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
        debug_assert!(n.is_multiple_of(QK_PTQ1_0));
        xs[..n / QK_PTQ1_0]
            .iter()
            .zip(ys[..n / QK8_0].chunks_exact(QK_PTQ1_0 / QK8_0))
            .map(|(block, activations)| {
                let trits = block.trits();
                dot_block(block.scale, activations, |idx| i32::from(trits[idx]))
            })
            .sum()
    }
}
