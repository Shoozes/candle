//! IQ3_S block layout and codebook from ggml 59b716523f1b.
//! See iq_codebooks/LICENSE for the upstream MIT notice.

use super::iq_cpu::{Codec, Group, IqStorage, PackedDot, GROUP};
use super::GgmlDType;
#[cfg(target_arch = "x86_64")]
use super::{iq_cpu::fold, k_quants::BlockQ8K};

pub(super) const BLOCK_BYTES: usize = 110;
pub(super) struct Iq3SCodec;
pub(super) type Iq3S = IqStorage<Iq3SCodec, BLOCK_BYTES>;

const GRID_BYTES: &[u8; 512 * 4] = include_bytes!("iq_codebooks/iq3_s.bin");
const GRID: &[[u8; 4]] = GRID_BYTES.as_chunks::<4>().0;

impl Codec<BLOCK_BYTES> for Iq3SCodec {
    const DTYPE: GgmlDType = GgmlDType::Iq3S;
    const NAME: &'static str = "IQ3_S";
    const DOT_FACTOR: f32 = 1.0;

    fn packed_dot() -> Option<PackedDot<BLOCK_BYTES>> {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return Some(packed_dot_avx2);
        }
        None
    }

    fn group(block: &[u8; BLOCK_BYTES], index: usize) -> Group {
        let values = std::array::from_fn::<_, 8, _>(|quad| {
            let low = usize::from(block[2 + index * 8 + quad]);
            let high = usize::from((block[66 + index] >> quad) & 1);
            let signs = block[74 + index * 4 + quad / 2] >> (4 * (quad % 2));
            let magnitudes = GRID[low | (high << 8)];
            std::array::from_fn::<_, 4, _>(|lane| {
                let value = i32::from(magnitudes[lane]);
                if (signs >> lane) & 1 != 0 {
                    -value
                } else {
                    value
                }
            })
        });
        let values = *values.as_flattened().first_chunk::<GROUP>().unwrap();
        let nibble = (block[106 + index / 2] >> (4 * (index % 2))) & 15;
        Group::plain(values, [2 * i32::from(nibble) + 1; 2])
    }
}

#[cfg(target_arch = "x86_64")]
const SIGN_MASKS: [u32; 16] = {
    let mut masks = [0; 16];
    let mut i = 0;
    while i < masks.len() {
        let mut lane = 0;
        while lane < 4 {
            if i & (1 << lane) != 0 {
                masks[i] |= 255 << (8 * lane);
            }
            lane += 1;
        }
        i += 1;
    }
    masks
};

#[cfg(target_arch = "x86_64")]
const _: () = {
    let mut i = 0;
    while i < GRID_BYTES.len() {
        assert!(GRID_BYTES[i] <= 127);
        i += 1;
    }
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn group_dot_avx2(
    block: &[u8; BLOCK_BYTES],
    group: usize,
    activation: &[i8; GROUP],
) -> [i32; 8] {
    use std::arch::x86_64::*;
    let words: [u32; 8] = std::array::from_fn(|quad| {
        let low = usize::from(block[2 + 8 * group + quad]);
        let high = usize::from((block[66 + group] >> quad) & 1);
        u32::from_le_bytes(GRID[low | (high << 8)])
    });
    let masks: [u32; 8] = std::array::from_fn(|quad| {
        let mask = (block[74 + 4 * group + quad / 2] >> (4 * (quad % 2))) & 15;
        SIGN_MASKS[usize::from(mask)]
    });
    let mut lanes = [0; 8];
    // Both inputs and the output have exactly 32 bytes.
    unsafe {
        let magnitude = _mm256_loadu_si256(words.as_ptr().cast());
        let signs = _mm256_loadu_si256(masks.as_ptr().cast());
        let weights = _mm256_sub_epi8(_mm256_xor_si256(magnitude, signs), signs);
        let quants = _mm256_loadu_si256(activation.as_ptr().cast());
        // The byte absolute value is unsigned, including 128 for -128.
        // Each pair is bounded by 2 * 127 * 128, so maddubs cannot saturate.
        let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(quants), _mm256_sign_epi8(weights, quants));
        let sums = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums);
    }
    lanes
}

#[cfg(target_arch = "x86_64")]
fn packed_dot_avx2(weights: &[[u8; BLOCK_BYTES]], activations: &[BlockQ8K]) -> f32 {
    // Iq3SCodec::packed_dot only selects this function on AVX2 hosts.
    unsafe { dot_avx2(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(weights: &[[u8; BLOCK_BYTES]], activations: &[BlockQ8K]) -> f32 {
    let mut accumulators = [0.0f32; 8];
    for (block, activation) in weights.iter().zip(activations) {
        let mut sums = [0i32; 8];
        for (group, quants) in activation.qs.as_chunks::<GROUP>().0.iter().enumerate() {
            let nibble = (block[106 + group / 2] >> (4 * (group % 2))) & 15;
            let scale = 2 * i32::from(nibble) + 1;
            // AVX2 is active for both this row and the group kernel.
            let lanes = unsafe { group_dot_avx2(block, group, quants) };
            for (sum, lane) in sums.iter_mut().zip(lanes) {
                *sum += lane * scale;
            }
        }
        let d = Iq3SCodec::scale(block) * activation.d;
        for (accumulator, sum) in accumulators.iter_mut().zip(sums) {
            *accumulator = d.mul_add(sum as f32, *accumulator);
        }
    }
    fold(accumulators)
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn packed_iq3_s_integer_lanes_match_scalar() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    for grid in 0..512 {
        for sign in [0u8, 1, 15, 85, 127, 128, 170, 240, 254, 255] {
            let mut block = [0u8; BLOCK_BYTES];
            block[2..66].fill(grid as u8);
            block[66..74].fill(if grid >= 256 { 255 } else { 0 });
            block[74..106].fill(sign);
            let activations = std::array::from_fn(|i| [-128, -127, -1, 0, 1, 10, 63, 127][i % 8]);
            for group in 0..8 {
                let values = Iq3SCodec::group(&block, group).values;
                let sums: [i32; 8] = std::array::from_fn(|i| {
                    (0..4)
                        .map(|n| values[4 * i + n] * i32::from(activations[4 * i + n]))
                        .sum()
                });
                assert_eq!(unsafe { group_dot_avx2(&block, group, &activations) }, sums);
            }
        }
    }
}
