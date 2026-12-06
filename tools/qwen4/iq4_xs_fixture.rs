//! Standalone CPU fixture for the Qwen4 IQ4_XS block layout.
//! Format and codebook provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq4_xs_row)]
mod iq_fixture_dot;
#[cfg(iq4_xs_row)]
use iq_fixture_dot::{dot_avx2_order, Q8_K_BYTES};

const VALUES: usize = 256;
const GROUP_VALUES: usize = 32;
const SCALE_LOW: usize = 4;
const QUANTS: usize = SCALE_LOW + VALUES / (GROUP_VALUES * 2);
const BLOCK_BYTES: usize = QUANTS + VALUES / 2;
const BLOCK_LENGTH_ERROR: &str = "IQ4_XS requires exactly 136 packed bytes";

fn group_scale(packed: &[u8; BLOCK_BYTES], group: usize) -> i32 {
    let high_scales = u16::from_le_bytes([packed[2], packed[3]]);
    let low = u16::from((packed[SCALE_LOW + group / 2] >> (4 * (group % 2))) & 0x0f);
    let high = ((high_scales >> (2 * group)) & 3) << 4;
    i32::from(low | high) - 32
}

fn group_values(packed: &[u8; BLOCK_BYTES], grid: &[u8; 16], group: usize) -> [i32; GROUP_VALUES] {
    const HALF: usize = GROUP_VALUES / 2;
    let start = QUANTS + group * HALF;
    std::array::from_fn(|lane| {
        let quant = packed[start + lane % HALF];
        let index = (quant >> (4 * (lane / HALF))) & 0x0f;
        i32::from(grid[usize::from(index)] as i8)
    })
}

fn decode_block(packed: &[u8], grid: &[u8; 16]) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let base = finite_half(u16::from_le_bytes([packed[0], packed[1]]))?;
    let mut decoded = [0.0; VALUES];
    for (group, output) in decoded.chunks_exact_mut(GROUP_VALUES).enumerate() {
        let scale = base * group_scale(packed, group) as f32;
        for (dest, value) in output.iter_mut().zip(group_values(packed, grid, group)) {
            *dest = scale * value as f32;
        }
    }
    Ok(decoded)
}

#[cfg(iq4_xs_row)]
fn packed_dot(iq4: &[u8], q8: &[u8], grid: &[u8; 16]) -> Result<f32, &'static str> {
    dot_avx2_order(iq4, q8, |weights, group| {
        (
            group_values(weights, grid, group),
            [group_scale(weights, group); 2],
        )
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
        read_fixture("CANDLE_QWEN4_IQ4_XS_FIXTURE", name)
    }

    fn grid() -> [u8; 16] {
        artifact("grid.i8le")
            .try_into()
            .expect("16 signed IQ4_XS codebook entries")
    }

    #[test]
    fn layer_1_qkv_gate_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), &grid()).expect("complete IQ4_XS block");
        for (lane, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ4_XS lane {lane}");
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

    #[cfg(iq4_xs_row)]
    #[test]
    fn layer_1_packed_qkv_gate_row_and_each_block_match_ggml_avx2_bits() {
        const ROW_BLOCKS: usize = 8;
        let read = |name| read_fixture("CANDLE_QWEN4_IQ4_XS_ROW_FIXTURE", name);
        let weights = read("row.iq4_xs");
        let q8 = read("activations.q8_k");
        let expected_raw = read("ggml-dot.f32le");
        assert_eq!(weights.len(), ROW_BLOCKS * BLOCK_BYTES);
        assert_eq!(q8.len(), ROW_BLOCKS * Q8_K_BYTES);
        assert_eq!(expected_raw.len(), (ROW_BLOCKS + 1) * 4);
        let (expected, _) = expected_raw.as_chunks::<4>();

        let grid = grid();
        let full = packed_dot(&weights, &q8, &grid).expect("complete packed QKV gate row");
        assert_eq!(full.to_bits(), u32::from_le_bytes(expected[0]), "full row");
        let paired = weights
            .chunks_exact(BLOCK_BYTES)
            .zip(q8.chunks_exact(Q8_K_BYTES));
        for (index, ((iq4, q8), bits)) in paired.zip(&expected[1..]).enumerate() {
            let actual = packed_dot(iq4, q8, &grid).expect("complete packed QKV gate block");
            assert_eq!(actual.to_bits(), u32::from_le_bytes(*bits), "block {index}");
        }
    }
}
