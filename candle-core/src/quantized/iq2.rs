//! IQ2 block layouts and codebooks from ggml 59b716523f1b.
//! See iq_codebooks/LICENSE for the upstream MIT notice.

use super::iq_cpu::{Codec, Group, IqStorage, GROUP};
use super::GgmlDType;

const GRID_XXS_BYTES: &[u8; 256 * 8] = include_bytes!("iq_codebooks/iq2_xxs.bin");
const GRID_XXS: &[[u8; 8]] = GRID_XXS_BYTES.as_chunks::<8>().0;
const GRID_XS_BYTES: &[u8; 512 * 8] = include_bytes!("iq_codebooks/iq2_xs.bin");
const GRID_XS: &[[u8; 8]] = GRID_XS_BYTES.as_chunks::<8>().0;
const GRID_S_BYTES: &[u8; 1024 * 8] = include_bytes!("iq_codebooks/iq2_s.bin");
const GRID_S: &[[u8; 8]] = GRID_S_BYTES.as_chunks::<8>().0;

fn signed(grid: [u8; 8], signs: u8) -> [i32; 8] {
    std::array::from_fn(|lane| {
        let value = i32::from(grid[lane]);
        if signs & (1 << lane) != 0 {
            -value
        } else {
            value
        }
    })
}

fn even_parity(seven: u8) -> u8 {
    seven | (((seven.count_ones() & 1) as u8) << 7)
}

fn scales(packed: u8) -> [i32; 2] {
    [i32::from(packed & 15), i32::from(packed >> 4)]
}

macro_rules! iq2_codec {
    ($layout:ident, $storage:ident, $bytes:ident = $size:literal, $dtype:ident, $name:literal, $group:ident $(, $packed:path)?) => {
        pub(super) const $bytes: usize = $size;
        pub(super) struct $layout;
        pub(super) type $storage = IqStorage<$layout, $bytes>;

        impl Codec<$bytes> for $layout {
            const DTYPE: GgmlDType = GgmlDType::$dtype;
            const NAME: &'static str = $name;
            const DOT_FACTOR: f32 = 0.125;
            $(
                fn packed_dot() -> Option<super::iq_cpu::PackedDot<$bytes>> {
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        return Some($packed);
                    }
                    None
                }
            )?

            fn group(block: &[u8; $bytes], index: usize) -> Group {
                $group(block, index)
            }
            fn decode_scale(base: f32, group: i32) -> f32 {
                base * (0.5 + group as f32) * 0.25
            }
            fn dot_scale(group: i32) -> i32 {
                2 * group + 1
            }
        }
    };
}

iq2_codec!(Xxs, Iq2Xxs, XXS_BYTES = 66, Iq2Xxs, "IQ2_XXS", xxs_group);
iq2_codec!(Xs, Iq2Xs, XS_BYTES = 74, Iq2Xs, "IQ2_XS", xs_group);
iq2_codec!(
    S,
    Iq2S,
    S_BYTES = 82,
    Iq2S,
    "IQ2_S",
    s_group,
    packed_dot_avx2
);

fn xxs_group(block: &[u8; XXS_BYTES], group: usize) -> Group {
    let [i0, i1, i2, i3, a, b, c, d] = block[2..].as_chunks::<8>().0[group];
    let word = u32::from_le_bytes([a, b, c, d]);
    let mut values = [0; GROUP];
    for (octet, (dest, index)) in values.chunks_exact_mut(8).zip([i0, i1, i2, i3]).enumerate() {
        let signs = even_parity(((word >> (7 * octet)) & 127) as u8);
        dest.copy_from_slice(&signed(GRID_XXS[usize::from(index)], signs));
    }
    Group::plain(values, [(word >> 28) as i32; 2])
}

fn xs_group(block: &[u8; XS_BYTES], group: usize) -> Group {
    let mut values = [0; GROUP];
    for (octet, dest) in values.chunks_exact_mut(8).enumerate() {
        let offset = 2 + (4 * group + octet) * 2;
        let word = u16::from_le_bytes([block[offset], block[offset + 1]]);
        let index = usize::from(word & 511);
        let signs = even_parity((word >> 9) as u8);
        dest.copy_from_slice(&signed(GRID_XS[index], signs));
    }
    Group::plain(values, scales(block[66 + group]))
}

fn s_group(block: &[u8; S_BYTES], group: usize) -> Group {
    let mut values = [0; GROUP];
    for (octet, dest) in values.chunks_exact_mut(8).enumerate() {
        let index = 4 * group + octet;
        let low = usize::from(block[2 + index]);
        let high = usize::from((block[66 + group] >> (2 * octet)) & 3);
        dest.copy_from_slice(&signed(GRID_S[low | (high << 8)], block[34 + index]));
    }
    Group::plain(values, scales(block[74 + group]))
}

#[cfg(target_arch = "x86_64")]
use super::k_quants::BlockQ8K;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
const _: () = {
    let mut offset = 0;
    while offset < GRID_S_BYTES.len() {
        assert!(GRID_S_BYTES[offset] <= 127);
        offset += 1;
    }
};

#[cfg(target_arch = "x86_64")]
fn packed_dot_avx2(weights: &[[u8; S_BYTES]], activation: &[BlockQ8K]) -> f32 {
    // The codec only returns this function after checking AVX2.
    unsafe { dot_avx2(weights, activation) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn group_dot_avx2(block: &[u8; S_BYTES], group: usize, activation: &[i8; GROUP]) -> __m256i {
    let high = block[66 + group];
    let words: [u64; 4] = std::array::from_fn(|octet| {
        let low = usize::from(block[2 + 4 * group + octet]);
        let index = low | (usize::from((high >> (2 * octet)) & 3) << 8);
        u64::from_le_bytes(GRID_S[index])
    });
    let signs: [u64; 4] = std::array::from_fn(|octet| {
        u64::from(block[34 + 4 * group + octet]) * 0x0101_0101_0101_0101
    });
    // Each input has exactly 32 bytes.
    let (magnitudes, sign_bytes, quants) = unsafe {
        (
            _mm256_loadu_si256(words.as_ptr().cast()),
            _mm256_loadu_si256(signs.as_ptr().cast()),
            _mm256_loadu_si256(activation.as_ptr().cast()),
        )
    };
    let lane = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let negative = _mm256_cmpeq_epi8(_mm256_and_si256(sign_bytes, lane), lane);
    let weights = _mm256_sub_epi8(_mm256_xor_si256(magnitudes, negative), negative);
    // The activation magnitude is unsigned, including 128 for -128.
    // A pair is at most 2 * 127 * 128, so maddubs does not saturate.
    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(quants), _mm256_sign_epi8(weights, quants));
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(weights: &[[u8; S_BYTES]], activation: &[BlockQ8K]) -> f32 {
    let mut accum = [0.0; 8];
    for (block, q8) in weights.iter().zip(activation) {
        let mut sums = _mm256_setzero_si256();
        for (group, quants) in q8.qs.as_chunks::<GROUP>().0.iter().enumerate() {
            let [low, high] = scales(block[74 + group]).map(S::dot_scale);
            let factors = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_set1_epi32(low)),
                _mm_set1_epi32(high),
            );
            let lanes = unsafe { group_dot_avx2(block, group, quants) };
            sums = _mm256_add_epi32(sums, _mm256_mullo_epi32(lanes, factors));
        }
        let mut lanes = [0i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums) };
        let scale = S::scale(block) * q8.d;
        for (value, lane) in accum.iter_mut().zip(lanes) {
            *value = scale.mul_add(lane as f32, *value);
        }
    }
    super::iq_cpu::fold(accum) * S::DOT_FACTOR
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn packed_iq2_s_matches_ggml() {
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let dot = S::packed_dot().expect("AVX2 packed IQ2_S dispatch");
    let fixture = include_bytes!("../../../tests/fixtures/qwen4/iq_routed_core.bin");
    // This is the 2048-wide IQ2_S witness in qwen4_mixed_split.
    let raw_weights = &fixture[4748..5404];
    let reference = &fixture[6428..6464];
    let raw_activation = &fixture[18544..];
    let weights = raw_weights.as_chunks::<S_BYTES>().0;
    let q8: Vec<_> = raw_activation
        .as_chunks::<292>()
        .0
        .iter()
        .map(|b| BlockQ8K {
            d: f32::from_le_bytes(b[..4].try_into().unwrap()),
            qs: std::array::from_fn(|i| b[4 + i] as i8),
            bsums: std::array::from_fn(|i| {
                i16::from_le_bytes(b[260 + 2 * i..262 + 2 * i].try_into().unwrap())
            }),
        })
        .collect();
    let expected = reference.as_chunks::<4>().0;
    assert_eq!(dot(weights, &q8).to_bits(), u32::from_le_bytes(expected[0]));
    for (i, (block, activation)) in weights.iter().zip(&q8).enumerate() {
        assert_eq!(
            dot(
                std::slice::from_ref(block),
                std::slice::from_ref(activation)
            )
            .to_bits(),
            u32::from_le_bytes(expected[i + 1]),
        );
    }
    for (w, x) in weights.iter().zip(&q8) {
        let activation = std::array::from_fn(|i| if i < 8 { -128 } else { x.qs[i] });
        for group in 0..8 {
            let reference = s_group(w, group);
            let expected: [i32; 8] = std::array::from_fn(|lane| {
                (4 * lane..4 * lane + 4)
                    .map(|i| reference.values[i] * i32::from(activation[i]))
                    .sum()
            });
            let mut actual = [0i32; 8];
            unsafe {
                _mm256_storeu_si256(
                    actual.as_mut_ptr().cast(),
                    group_dot_avx2(w, group, &activation),
                )
            };
            assert_eq!(actual, expected);
        }
    }
}
