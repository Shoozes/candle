//! Standalone CPU fixture for the Qwen4 IQ1_M block layout.
//! Format and grid provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq1_m_row)]
mod iq_fixture_q8;
#[cfg(iq1_m_row)]
use iq_fixture_q8::{hsum_avx2, paired_blocks, q8_values, Q8_K_BYTES};

const VALUES: usize = 256;
const GRID_ENTRIES: usize = 2048;
const GRID_HIGH: usize = VALUES / 8;
const SCALES: usize = GRID_HIGH + VALUES / 16;
const BLOCK_BYTES: usize = SCALES + VALUES / 32;
const GRID_DELTA: f32 = 0.125;
const BLOCK_LENGTH_ERROR: &str = "IQ1_M requires exactly 56 packed bytes";

fn block_scales(packed: &[u8; BLOCK_BYTES]) -> Result<(f32, [i32; VALUES / 16]), &'static str> {
    let (scale_words, _) = packed[SCALES..].as_chunks::<2>();
    let scale_bits = scale_words
        .iter()
        .enumerate()
        .fold(0, |bits, (index, &word)| {
            bits | ((u16::from_le_bytes(word) >> 12) << (4 * index))
        });
    let base = finite_half(scale_bits)?;
    let factors = std::array::from_fn(|half_group| {
        let word = u16::from_le_bytes(scale_words[half_group / 4]);
        let factor = (word >> (3 * (half_group % 4))) & 7;
        i32::from(2 * factor + 1)
    });
    Ok((base, factors))
}

fn octet_grid(
    packed: &[u8; BLOCK_BYTES],
    grid: &[[u8; 8]; GRID_ENTRIES],
    octet: usize,
) -> ([u8; 8], i32) {
    let flags = packed[GRID_HIGH + octet / 2] >> (4 * (octet % 2));
    let index = usize::from(packed[octet]) | (usize::from(flags & 7) << 8);
    let sign = if flags & 8 == 0 { 1 } else { -1 };
    (grid[index], sign)
}

fn decode_block(
    packed: &[u8],
    grid: &[[u8; 8]; GRID_ENTRIES],
) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let (base, factors) = block_scales(packed)?;
    let scales = factors.map(|factor| base * factor as f32);

    let mut decoded = [0.0; VALUES];
    for (octet, output) in decoded.chunks_exact_mut(8).enumerate() {
        let (values, sign) = octet_grid(packed, grid, octet);
        let delta = sign as f32 * GRID_DELTA;
        for (dest, value) in output.iter_mut().zip(values) {
            *dest = scales[octet / 2] * (f32::from(value as i8) + delta);
        }
    }
    Ok(decoded)
}

#[cfg(iq1_m_row)]
fn packed_dot(iq1: &[u8], q8: &[u8], grid: &[[u8; 8]; GRID_ENTRIES]) -> Result<f32, &'static str> {
    let mut grid_accum = [0.0_f32; 8];
    let mut delta_accum = [0.0_f32; 8];
    for (weights, activations) in paired_blocks::<BLOCK_BYTES>(iq1, q8)? {
        let (base, factors) = block_scales(weights)?;
        let (activation_scale, quants) = q8_values(activations)?;
        let mut grid_sums = [0_i32; 8];
        let mut delta_sums = [0_i32; 8];

        for (octet, quant_octet) in quants.chunks_exact(8).enumerate() {
            let (values, sign) = octet_grid(weights, grid, octet);
            for (lane, (&quant, value)) in quant_octet.iter().zip(values).enumerate() {
                let acc_lane = (octet % 4) * 2 + lane / 4;
                let scaled = i32::from(quant as i8) * factors[octet / 2];
                grid_sums[acc_lane] += scaled * i32::from(value as i8);
                delta_sums[acc_lane] += scaled * sign;
            }
        }

        // ggml keeps the grid and signed delta in distinct FMA accumulators.
        let scale = activation_scale * base;
        for lane in 0..8 {
            grid_accum[lane] = scale.mul_add(grid_sums[lane] as f32, grid_accum[lane]);
            delta_accum[lane] = scale.mul_add(delta_sums[lane] as f32, delta_accum[lane]);
        }
    }
    Ok(hsum_avx2(grid_accum) + GRID_DELTA * hsum_avx2(delta_accum))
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
        read_fixture("CANDLE_QWEN4_IQ1_M_FIXTURE", name)
    }

    fn grid(raw: &[u8]) -> &[[u8; 8]; GRID_ENTRIES] {
        let (words, rest) = raw.as_chunks::<8>();
        assert!(rest.is_empty());
        words.try_into().expect("2048 IQ1_M codebook entries")
    }

    #[test]
    fn layer_1_routed_gate_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), grid(&artifact("grid.u64le")))
            .expect("complete IQ1_M block");
        for (lane, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ1_M lane {lane}");
        }
    }

    #[test]
    fn rejects_each_truncated_prefix_of_the_real_block() {
        let packed = artifact("block.bin");
        let words = artifact("grid.u64le");
        let grid = grid(&words);
        assert_eq!(packed.len(), BLOCK_BYTES);
        for len in 0..BLOCK_BYTES {
            assert_eq!(decode_block(&packed[..len], grid), Err(BLOCK_LENGTH_ERROR));
        }
    }

    #[cfg(iq1_m_row)]
    #[test]
    fn layer_1_packed_gate_row_and_each_block_match_ggml_avx2_bits() {
        const ROW_BLOCKS: usize = 8;
        let read = |name| read_fixture("CANDLE_QWEN4_IQ1_M_ROW_FIXTURE", name);
        let weights = read("row.iq1_m");
        let q8 = read("activations.q8_k");
        let expected_raw = read("ggml-dot.f32le");
        assert_eq!(weights.len(), ROW_BLOCKS * BLOCK_BYTES);
        assert_eq!(q8.len(), ROW_BLOCKS * Q8_K_BYTES);
        assert_eq!(expected_raw.len(), (ROW_BLOCKS + 1) * 4);
        let (expected, _) = expected_raw.as_chunks::<4>();

        let words = artifact("grid.u64le");
        let grid = grid(&words);
        let full = packed_dot(&weights, &q8, grid).expect("complete packed gate row");
        assert_eq!(full.to_bits(), u32::from_le_bytes(expected[0]), "full row");
        let paired = weights
            .chunks_exact(BLOCK_BYTES)
            .zip(q8.chunks_exact(Q8_K_BYTES));
        for (index, ((iq1, q8), bits)) in paired.zip(&expected[1..]).enumerate() {
            let actual = packed_dot(iq1, q8, grid).expect("complete packed gate block");
            assert_eq!(actual.to_bits(), u32::from_le_bytes(*bits), "block {index}");
        }
    }
}
