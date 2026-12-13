//! IQ4_XS CPU block layout and codebook from the pinned ggml reference.
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use super::iq_cpu::{Codec, Group, IqStorage, PackedDot, GROUP};
use super::GgmlDType;
#[cfg(target_arch = "x86_64")]
use super::{iq_cpu::fold, k_quants::BlockQ8K};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub(super) const BLOCK_BYTES: usize = 136;
pub(super) struct Iq4Codec;
pub(super) type Iq4Xs = IqStorage<Iq4Codec, BLOCK_BYTES>;

const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const PACKED_GROUP_BYTES: usize = GROUP / 2;

fn group_scale(block: &[u8; BLOCK_BYTES], index: usize) -> i32 {
    let high = u16::from_le_bytes([block[2], block[3]]);
    let low = (block[4 + index / 2] >> (4 * (index % 2))) & 15;
    i32::from((((high >> (2 * index)) & 3) << 4) | u16::from(low)) - 32
}

impl Codec<BLOCK_BYTES> for Iq4Codec {
    const DTYPE: GgmlDType = GgmlDType::Iq4Xs;
    const NAME: &'static str = "IQ4_XS";
    const DOT_FACTOR: f32 = 1.0;

    fn packed_dot() -> Option<PackedDot<BLOCK_BYTES>> {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return Some(packed_dot_avx2);
        }
        None
    }

    fn group(block: &[u8; BLOCK_BYTES], index: usize) -> Group {
        let scale = group_scale(block, index);
        let start = 8 + index * PACKED_GROUP_BYTES;
        let mut values = [0; GROUP];
        let (low, high) = values.split_at_mut(PACKED_GROUP_BYTES);
        for ((low, high), &quant) in low
            .iter_mut()
            .zip(high)
            .zip(&block[start..start + PACKED_GROUP_BYTES])
        {
            *low = i32::from(CODEBOOK[usize::from(quant & 15)]);
            *high = i32::from(CODEBOOK[usize::from(quant >> 4)]);
        }
        Group::plain(values, [scale; 2])
    }
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    let mut index = 0;
    while index < CODEBOOK.len() {
        assert!(CODEBOOK[index] != i8::MIN);
        index += 1;
    }
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn group_dot_avx2(packed: &[u8; PACKED_GROUP_BYTES], activation: &[i8; GROUP]) -> __m256i {
    // Input sizes match the vector loads.
    let (codes, table, quants) = unsafe {
        (
            _mm_loadu_si128(packed.as_ptr().cast()),
            _mm_loadu_si128(CODEBOOK.as_ptr().cast()),
            _mm256_loadu_si256(activation.as_ptr().cast()),
        )
    };
    let mask = _mm_set1_epi8(15);
    let low = _mm_shuffle_epi8(table, _mm_and_si128(codes, mask));
    let high = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(codes), mask));
    let weights = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
    // Absolute activation bytes are unsigned, including 128 for -128.
    // Each pair is bounded by 2 * 127 * 128, so maddubs cannot saturate.
    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(quants), _mm256_sign_epi8(weights, quants));
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

#[cfg(target_arch = "x86_64")]
fn packed_dot_avx2(weights: &[[u8; BLOCK_BYTES]], activations: &[BlockQ8K]) -> f32 {
    // Iq4Codec::packed_dot only selects this function on AVX2 hosts.
    unsafe { dot_avx2(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(weights: &[[u8; BLOCK_BYTES]], activations: &[BlockQ8K]) -> f32 {
    let mut accumulators = [0.0f32; 8];
    for (block, activation) in weights.iter().zip(activations) {
        let groups = block[8..].as_chunks::<PACKED_GROUP_BYTES>().0;
        let mut sums = _mm256_setzero_si256();
        for (index, (codes, quants)) in groups
            .iter()
            .zip(activation.qs.as_chunks::<GROUP>().0)
            .enumerate()
        {
            let lanes = unsafe { group_dot_avx2(codes, quants) };
            let scale = _mm256_set1_epi32(group_scale(block, index));
            sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(lanes, scale));
        }
        let mut lanes = [0i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums) };
        let d = Iq4Codec::scale(block) * activation.d;
        for (accumulator, sum) in accumulators.iter_mut().zip(lanes) {
            *accumulator = d.mul_add(sum as f32, *accumulator);
        }
    }
    fold(accumulators)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::{ggml_file::qtensor_from_ggml, QMatMul, QTensor};
    use crate::{Device, Module, Result, Tensor};

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_iq4_xs_integer_lanes_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        assert!(Iq4Codec::packed_dot().is_some());
        let activations = std::array::from_fn(|i| [-128, -128, -127, -1, 0, 1, 63, 127][i % 8]);
        for code in 0..=255u8 {
            let packed = std::array::from_fn(|i| code.wrapping_add(17 * i as u8));
            let mut block = [0; BLOCK_BYTES];
            block[8..8 + PACKED_GROUP_BYTES].copy_from_slice(&packed);
            let values = Iq4Codec::group(&block, 0).values;
            let expected: [i32; 8] = std::array::from_fn(|lane| {
                (0..4)
                    .map(|n| {
                        let i = 4 * lane + n;
                        values[i] * i32::from(activations[i])
                    })
                    .sum()
            });
            let mut lanes = [0; 8];
            // This host passed the AVX2 check and the store covers all eight lanes.
            unsafe {
                let sums = group_dot_avx2(&packed, &activations);
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums);
            }
            assert_eq!(lanes, expected);
        }
    }

    #[test]
    fn iq4_xs_import_decodes_and_runs_packed_cpu() -> Result<()> {
        let fixture = include_bytes!("../../../tests/fixtures/qwen4/iq4_xs_core.bin");
        let reference = include_bytes!("../../../tests/fixtures/qwen4/iq3_xxs_core.bin");
        let dtype = GgmlDType::Iq4Xs;
        let cpu = &Device::Cpu;
        let word = |xs: &[u8]| u32::from_le_bytes([xs[0], xs[1], xs[2], xs[3]]);
        let packed = qtensor_from_ggml(dtype, &fixture[..272], vec![1, 512], cpu)?;
        assert_eq!(packed.storage_size_in_bytes(), 272);
        let actual = packed.dequantize(cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(actual[..256]
            .iter()
            .map(|v| v.to_bits())
            .eq(fixture[272..1296].chunks_exact(4).map(word)));
        let mut x: Vec<_> = reference[1220..3268]
            .chunks_exact(4)
            .map(|x| f32::from_bits(word(x)))
            .collect();
        x.resize(1536, 0.0);
        x[512..521].copy_from_slice(&[127., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, -3.5]);
        x[768..777].copy_from_slice(&[-127., -0.5, -1.5, -2.5, 0.5, 1.5, 2.5, -3.5, 3.5]);
        let input = Tensor::from_vec(x, (3, 512), cpu)?;
        let model = QMatMul::from_qtensor(packed)?;
        assert!(matches!(model, QMatMul::QTensor(_)));
        let out = model.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(out
            .into_iter()
            .map(f32::to_bits)
            .eq(fixture[1296..].chunks_exact(4).map(word)));
        for len in 0..BLOCK_BYTES {
            assert!(qtensor_from_ggml(dtype, &fixture[..len], vec![1, 256], cpu).is_err());
        }
        let mut corrupt = fixture[..BLOCK_BYTES].to_vec();
        corrupt[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(qtensor_from_ggml(dtype, &corrupt, vec![1, 256], cpu).is_err());
        let err = QTensor::quantize(&input, dtype).expect_err("unsupported encoder");
        assert!(err.to_string().contains("IQ4_XS encoding is unsupported"));
        Ok(())
    }
}
