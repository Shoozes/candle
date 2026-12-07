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
    ($layout:ident, $storage:ident, $bytes:ident = $size:literal, $dtype:ident, $name:literal, $group:ident) => {
        pub(super) const $bytes: usize = $size;
        pub(super) struct $layout;
        pub(super) type $storage = IqStorage<$layout, $bytes>;

        impl Codec<$bytes> for $layout {
            const DTYPE: GgmlDType = GgmlDType::$dtype;
            const NAME: &'static str = $name;
            const DOT_FACTOR: f32 = 0.125;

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
iq2_codec!(S, Iq2S, S_BYTES = 82, Iq2S, "IQ2_S", s_group);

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
