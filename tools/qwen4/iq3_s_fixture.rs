//! Standalone CPU fixture for the Qwen4 IQ3_S block layout.
//! Format and grid provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq3_s_row)]
mod iq_fixture_dot;
#[cfg(iq3_s_row)]
use iq_fixture_dot::{dot_avx2_order, Q8_K_BYTES};

const VALUES: usize = 256;
const VALUES_PER_GROUP: usize = 32;
const GRID_ENTRIES: usize = 512;
const LOW_INDEX: usize = 2;
const HIGH_INDEX: usize = LOW_INDEX + VALUES / 4;
const SIGNS: usize = HIGH_INDEX + VALUES / 32;
const SCALES: usize = SIGNS + VALUES / 8;
const BLOCK_BYTES: usize = SCALES + VALUES / 64;
const BLOCK_LENGTH_ERROR: &str = "IQ3_S requires exactly 110 packed bytes";

fn group_scale(packed: &[u8; BLOCK_BYTES], group: usize) -> i32 {
    let nibble = (packed[SCALES + group / 2] >> (4 * (group % 2))) & 0x0f;
    2 * i32::from(nibble) + 1
}

fn signed_value(packed: &[u8; BLOCK_BYTES], grid: &[[u8; 4]; GRID_ENTRIES], lane: usize) -> i32 {
    let quad = lane / 4;
    let low = usize::from(packed[LOW_INDEX + quad]);
    let high = usize::from((packed[HIGH_INDEX + quad / 8] >> (quad % 8)) & 1);
    let magnitude = i32::from(grid[low | (high << 8)][lane % 4]);
    let negative = packed[SIGNS + lane / 8] & (1 << (lane % 8)) != 0;
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

fn decode_block(
    packed: &[u8],
    grid: &[[u8; 4]; GRID_ENTRIES],
) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let base = finite_half(u16::from_le_bytes([packed[0], packed[1]]))?;
    let scales: [f32; VALUES / VALUES_PER_GROUP] =
        std::array::from_fn(|group| base * group_scale(packed, group) as f32);
    Ok(std::array::from_fn(|lane| {
        scales[lane / VALUES_PER_GROUP] * signed_value(packed, grid, lane) as f32
    }))
}

#[cfg(iq3_s_row)]
fn packed_dot(iq3: &[u8], q8: &[u8], grid: &[[u8; 4]; GRID_ENTRIES]) -> Result<f32, &'static str> {
    dot_avx2_order(iq3, q8, |weights, group| {
        let start = group * VALUES_PER_GROUP;
        let values = std::array::from_fn(|lane| signed_value(weights, grid, start + lane));
        (values, [group_scale(weights, group); 2])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{env, fs, path::PathBuf};

    fn read_fixture(variable: &str, name: &str) -> Vec<u8> {
        let root = env::var_os(variable).unwrap_or_else(|| panic!("set {variable}"));
        fs::read(PathBuf::from(root).join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    fn artifact(name: &str) -> Vec<u8> {
        read_fixture("CANDLE_QWEN4_IQ3_S_FIXTURE", name)
    }

    fn grid() -> [[u8; 4]; GRID_ENTRIES] {
        let bytes: [u8; GRID_ENTRIES * 4] = artifact("grid.u32le")
            .try_into()
            .expect("512 IQ3_S codebook entries");
        std::array::from_fn(|entry| {
            let start = 4 * entry;
            [
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]
        })
    }

    #[test]
    fn layer_0_routed_down_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), &grid()).expect("complete IQ3_S block");
        for (lane, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ3_S lane {lane}");
        }
    }

    #[test]
    fn rejects_each_truncated_prefix_of_the_real_block() {
        let packed = artifact("block.bin");
        let grid = grid();
        assert_eq!(packed.len(), BLOCK_BYTES);
        for len in 0..BLOCK_BYTES {
            assert_eq!(decode_block(&packed[..len], &grid), Err(BLOCK_LENGTH_ERROR));
        }
    }

    #[cfg(iq3_s_row)]
    #[test]
    fn layer_0_packed_row_and_each_block_match_ggml_avx2_bits() {
        let read = |name| read_fixture("CANDLE_QWEN4_IQ3_S_ROW_FIXTURE", name);
        let weights = read("row.iq3_s");
        let q8 = read("activations.q8_k");
        let expected = read("ggml-dot.f32le");
        assert_eq!(weights.len(), 2 * BLOCK_BYTES);
        assert_eq!(q8.len(), 2 * Q8_K_BYTES);
        assert_eq!(expected.len(), 3 * 4);

        let grid = grid();
        let cases = [
            ("full row", weights.as_slice(), q8.as_slice()),
            ("block 0", &weights[..BLOCK_BYTES], &q8[..Q8_K_BYTES]),
            ("block 1", &weights[BLOCK_BYTES..], &q8[Q8_K_BYTES..]),
        ];
        for ((name, iq3, q8), bits) in cases.into_iter().zip(expected.chunks_exact(4)) {
            let actual = packed_dot(iq3, q8, &grid).expect("complete packed dot inputs");
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "{name}");
        }
    }
}
