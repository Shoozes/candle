//! IQ3_S block layout and codebook from ggml 59b716523f1b.
//! See iq_codebooks/LICENSE for the upstream MIT notice.

use super::iq_cpu::{Codec, Group, IqStorage, GROUP};
use super::GgmlDType;

pub(super) const BLOCK_BYTES: usize = 110;
pub(super) struct Iq3SCodec;
pub(super) type Iq3S = IqStorage<Iq3SCodec, BLOCK_BYTES>;

const GRID_BYTES: &[u8; 512 * 4] = include_bytes!("iq_codebooks/iq3_s.bin");
const GRID: &[[u8; 4]] = GRID_BYTES.as_chunks::<4>().0;

impl Codec<BLOCK_BYTES> for Iq3SCodec {
    const DTYPE: GgmlDType = GgmlDType::Iq3S;
    const NAME: &'static str = "IQ3_S";
    const DOT_FACTOR: f32 = 1.0;

    fn group(block: &[u8; BLOCK_BYTES], index: usize) -> Group {
        let values = std::array::from_fn(|lane| {
            let lane = index * GROUP + lane;
            let quad = lane / 4;
            let low = usize::from(block[2 + quad]);
            let high = usize::from((block[66 + quad / 8] >> (quad % 8)) & 1);
            let value = i32::from(GRID[low | (high << 8)][lane % 4]);
            if block[74 + lane / 8] & (1 << (lane % 8)) != 0 {
                -value
            } else {
                value
            }
        });
        let nibble = (block[106 + index / 2] >> (4 * (index % 2))) & 15;
        Group::plain(values, [2 * i32::from(nibble) + 1; 2])
    }
}
