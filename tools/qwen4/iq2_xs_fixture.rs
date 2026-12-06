//! Standalone CPU fixture for the Qwen4 IQ2_XS block layout.
//! Format and grid provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq2_xs_row)]
mod iq_fixture_dot;
#[cfg(iq2_xs_row)]
use iq_fixture_dot::{dot_avx2_order, Q8_K_BYTES};

const VALUES: usize = 256;
const GROUP_VALUES: usize = 32;
const GRID_ENTRIES: usize = 512;
const QUANTS: usize = 2;
const SCALES: usize = QUANTS + 2 * (VALUES / 8);
const BLOCK_BYTES: usize = SCALES + VALUES / 32;
const BLOCK_LENGTH_ERROR: &str = "IQ2_XS requires exactly 74 packed bytes";

fn scale_nibble(packed: &[u8; BLOCK_BYTES], half_group: usize) -> u8 {
    (packed[SCALES + half_group / 2] >> (4 * (half_group % 2))) & 0x0f
}

fn signed_octet(word: [u8; 2], grid: &[[u8; 8]; GRID_ENTRIES]) -> [i32; 8] {
    let word = u16::from_le_bytes(word);
    let index = usize::from(word & 0x01ff);
    let seven_signs = (word >> 9) as u8;
    // The eighth sign makes the stored seven-bit mask even-parity.
    let signs = seven_signs | (((seven_signs.count_ones() & 1) as u8) << 7);
    std::array::from_fn(|lane| {
        let magnitude = i32::from(grid[index][lane]);
        if signs & (1 << lane) == 0 {
            magnitude
        } else {
            -magnitude
        }
    })
}

fn decode_block(
    packed: &[u8],
    grid: &[[u8; 8]; GRID_ENTRIES],
) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let base = finite_half(u16::from_le_bytes([packed[0], packed[1]]))?;
    let scales: [f32; 2 * VALUES / GROUP_VALUES] =
        std::array::from_fn(|group| base * (0.5 + f32::from(scale_nibble(packed, group))) * 0.25);

    let (octets, _) = packed[QUANTS..SCALES].as_chunks::<2>();
    let mut decoded = [0.0; VALUES];
    for (octet, (&word, output)) in octets.iter().zip(decoded.chunks_exact_mut(8)).enumerate() {
        for (dest, value) in output.iter_mut().zip(signed_octet(word, grid)) {
            *dest = scales[octet / 2] * value as f32;
        }
    }
    Ok(decoded)
}

#[cfg(iq2_xs_row)]
fn packed_dot(iq2: &[u8], q8: &[u8], grid: &[[u8; 8]; GRID_ENTRIES]) -> Result<f32, &'static str> {
    let sum = dot_avx2_order(iq2, q8, |weights, group| {
        let (octets, _) = weights[QUANTS..SCALES].as_chunks::<2>();
        let mut values = [0; GROUP_VALUES];
        for (octet, out) in values.chunks_exact_mut(8).enumerate() {
            out.copy_from_slice(&signed_octet(octets[4 * group + octet], grid));
        }
        let scales =
            std::array::from_fn(|half| 2 * i32::from(scale_nibble(weights, 2 * group + half)) + 1);
        (values, scales)
    })?;
    Ok(sum * 0.125)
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
        read_fixture("CANDLE_QWEN4_IQ2_XS_FIXTURE", name)
    }

    fn grid(raw: &[u8]) -> &[[u8; 8]; GRID_ENTRIES] {
        let (words, rest) = raw.as_chunks::<8>();
        assert!(rest.is_empty());
        words.try_into().expect("512 IQ2_XS codebook entries")
    }

    #[test]
    fn layer_12_routed_gate_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), grid(&artifact("grid.u64le")))
            .expect("complete IQ2_XS block");
        for (lane, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ2_XS lane {lane}");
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

    #[cfg(iq2_xs_row)]
    #[test]
    fn layer_12_packed_gate_row_and_each_block_match_ggml_avx2_bits() {
        const ROW_BLOCKS: usize = 8;
        let read = |name| read_fixture("CANDLE_QWEN4_IQ2_XS_ROW_FIXTURE", name);
        let weights = read("row.iq2_xs");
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
        let paired_blocks = weights
            .chunks_exact(BLOCK_BYTES)
            .zip(q8.chunks_exact(Q8_K_BYTES));
        for (index, ((iq2, q8), bits)) in paired_blocks.zip(&expected[1..]).enumerate() {
            let actual = packed_dot(iq2, q8, grid).expect("complete packed gate block");
            assert_eq!(actual.to_bits(), u32::from_le_bytes(*bits), "block {index}");
        }
    }
}
