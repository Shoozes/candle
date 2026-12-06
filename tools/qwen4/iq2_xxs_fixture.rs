//! Standalone CPU fixture for the Qwen4 IQ2_XXS block layout.
//! Format and grid provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq2_xxs_row)]
mod iq_fixture_dot;
#[cfg(iq2_xxs_row)]
use iq_fixture_dot::{dot_avx2_order, Q8_K_BYTES};

const VALUES: usize = 256;
const GROUP_VALUES: usize = 32;
const GRID_ENTRIES: usize = 256;
const BLOCK_BYTES: usize = 2 + (VALUES / GROUP_VALUES) * 8;
const BLOCK_LENGTH_ERROR: &str = "IQ2_XXS requires exactly 66 packed bytes";

fn unpack_group(
    packed: &[u8; BLOCK_BYTES],
    grid: &[[u8; 8]; GRID_ENTRIES],
    group: usize,
) -> ([i32; GROUP_VALUES], u32) {
    let (groups, _) = packed[2..].as_chunks::<8>();
    let [i0, i1, i2, i3, a, b, c, d] = groups[group];
    let metadata = u32::from_le_bytes([a, b, c, d]);
    let mut signed = [0; GROUP_VALUES];
    for (octet, (index, lanes)) in [i0, i1, i2, i3]
        .into_iter()
        .zip(signed.chunks_exact_mut(8))
        .enumerate()
    {
        let seven_signs = ((metadata >> (7 * octet)) & 0x7f) as u8;
        // The eighth sign makes the stored seven-bit mask even-parity.
        let signs = seven_signs | (((seven_signs.count_ones() & 1) as u8) << 7);
        for (lane, (dest, magnitude)) in lanes.iter_mut().zip(grid[usize::from(index)]).enumerate()
        {
            let sign = if signs & (1 << lane) == 0 { 1 } else { -1 };
            *dest = i32::from(magnitude) * sign;
        }
    }
    (signed, metadata >> 28)
}

fn decode_block(
    packed: &[u8],
    grid: &[[u8; 8]; GRID_ENTRIES],
) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let base = finite_half(u16::from_le_bytes([packed[0], packed[1]]))?;
    let mut decoded = [0.0; VALUES];
    for (group, output) in decoded.chunks_exact_mut(GROUP_VALUES).enumerate() {
        let (values, nibble) = unpack_group(packed, grid, group);
        let scale = base * (0.5 + nibble as f32) * 0.25;
        for (dest, value) in output.iter_mut().zip(values) {
            *dest = scale * value as f32;
        }
    }
    Ok(decoded)
}

#[cfg(iq2_xxs_row)]
fn packed_dot(iq2: &[u8], q8: &[u8], grid: &[[u8; 8]; GRID_ENTRIES]) -> Result<f32, &'static str> {
    let sum = dot_avx2_order(iq2, q8, |weights, group| {
        let (values, nibble) = unpack_group(weights, grid, group);
        (values, [2 * nibble as i32 + 1; 2])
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
        read_fixture("CANDLE_QWEN4_IQ2_XXS_FIXTURE", name)
    }

    fn grid(raw: &[u8]) -> &[[u8; 8]; GRID_ENTRIES] {
        let (words, rest) = raw.as_chunks::<8>();
        assert!(rest.is_empty());
        words.try_into().expect("256 IQ2_XXS codebook entries")
    }

    #[test]
    fn layer_0_routed_gate_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), grid(&artifact("grid.u64le")))
            .expect("complete IQ2_XXS block");
        for (lane, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ2_XXS lane {lane}");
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

    #[cfg(iq2_xxs_row)]
    #[test]
    fn layer_0_packed_gate_row_and_each_block_match_ggml_avx2_bits() {
        const ROW_BLOCKS: usize = 8;
        let read = |name| read_fixture("CANDLE_QWEN4_IQ2_XXS_ROW_FIXTURE", name);
        let weights = read("row.iq2_xxs");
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
