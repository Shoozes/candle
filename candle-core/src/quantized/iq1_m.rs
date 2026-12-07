//! IQ1_M block layout and codebook from ggml 59b716523f1b.
//! See iq_codebooks/LICENSE for the upstream MIT notice.

use super::iq_cpu::{Codec, Group, IqStorage, GROUP};
use super::GgmlDType;
use half::f16;

pub(super) const BLOCK_BYTES: usize = 56;
pub(super) struct Iq1MCodec;
pub(super) type Iq1M = IqStorage<Iq1MCodec, BLOCK_BYTES>;

const GRID_BYTES: &[u8; 2048 * 8] = include_bytes!("iq_codebooks/iq1_m.bin");
const GRID: &[[u8; 8]] = GRID_BYTES.as_chunks::<8>().0;

impl Codec<BLOCK_BYTES> for Iq1MCodec {
    const DTYPE: GgmlDType = GgmlDType::Iq1M;
    const NAME: &'static str = "IQ1_M";
    const DOT_FACTOR: f32 = 1.0;
    const DELTA: f32 = 0.125;

    fn scale(block: &[u8; BLOCK_BYTES]) -> f32 {
        let bits = block[48..]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .fold(0, |value, (i, &word)| {
                value | ((u16::from_le_bytes(word) >> 12) << (4 * i))
            });
        f16::from_bits(bits).to_f32()
    }

    fn group(block: &[u8; BLOCK_BYTES], group: usize) -> Group {
        let scale_word = u16::from_le_bytes([block[48 + (group & !1)], block[49 + (group & !1)]]);
        let scales = std::array::from_fn(|half| {
            let shift = 6 * (group % 2) + 3 * half;
            i32::from(2 * ((scale_word >> shift) & 7) + 1)
        });
        let mut values = [0; GROUP];
        let mut delta_signs = [0; 4];
        for (octet, (dest, sign)) in values.chunks_exact_mut(8).zip(&mut delta_signs).enumerate() {
            let index = 4 * group + octet;
            let flags = block[32 + index / 2] >> (4 * (index % 2));
            let grid = usize::from(block[index]) | (usize::from(flags & 7) << 8);
            *sign = if flags & 8 == 0 { 1 } else { -1 };
            for (dest, value) in dest.iter_mut().zip(GRID[grid]) {
                *dest = i32::from(value as i8);
            }
        }
        Group {
            values,
            scales,
            delta_signs,
        }
    }
}
