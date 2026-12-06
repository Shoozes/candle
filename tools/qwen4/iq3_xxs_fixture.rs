//! Standalone CPU fixture for the Qwen4 IQ3_XXS block layout.
//! Format and grid provenance: llama.cpp 59b716523f1b (MIT).

mod iq_fixture_float;
use iq_fixture_float::finite_half;
#[cfg(iq3_xxs_row)]
mod iq_fixture_dot;
#[cfg(iq3_xxs_row)]
use iq_fixture_dot::{dot_avx2_order, Q8_K_BYTES};

const BLOCK_BYTES: usize = 98;
const VALUES: usize = 256;
const VALUES_PER_GROUP: usize = 32;
const GRID_BYTES: usize = VALUES / 4;
const SIGNS_OFFSET: usize = 2 + GRID_BYTES;
const BLOCK_LENGTH_ERROR: &str = "IQ3_XXS requires exactly 98 packed bytes";

fn group(packed: &[u8; BLOCK_BYTES], group: usize) -> (&[u8], u32) {
    let index = 2 + group * 8;
    let word = SIGNS_OFFSET + group * 4;
    let metadata = u32::from_le_bytes([
        packed[word],
        packed[word + 1],
        packed[word + 2],
        packed[word + 3],
    ]);
    (&packed[index..index + 8], metadata)
}

fn signed_values(indices: &[u8], word: u32, grid: &[[u8; 4]; VALUES]) -> [i32; VALUES_PER_GROUP] {
    let mut values = [0; VALUES_PER_GROUP];
    for (pair_index, (indices, lanes)) in indices
        .chunks_exact(2)
        .zip(values.chunks_exact_mut(8))
        .enumerate()
    {
        let seven_signs = ((word >> (7 * pair_index)) & 0x7f) as u8;
        // The eighth sign makes the eight-bit mask even-parity.
        let signs = seven_signs | (((seven_signs.count_ones() & 1) as u8) << 7);
        let magnitudes = indices.iter().flat_map(|&index| grid[usize::from(index)]);
        for (lane, (value, magnitude)) in lanes.iter_mut().zip(magnitudes).enumerate() {
            let sign = if signs & (1 << lane) == 0 { 1 } else { -1 };
            *value = i32::from(magnitude) * sign;
        }
    }
    values
}

fn decode_block(packed: &[u8], grid: &[[u8; 4]; VALUES]) -> Result<[f32; VALUES], &'static str> {
    let packed: &[u8; BLOCK_BYTES] = packed.try_into().map_err(|_| BLOCK_LENGTH_ERROR)?;
    let scale = finite_half(u16::from_le_bytes([packed[0], packed[1]]))?;
    let mut decoded = [0.0; VALUES];
    for (index, output) in decoded.chunks_exact_mut(VALUES_PER_GROUP).enumerate() {
        let (indices, word) = group(packed, index);
        let group_scale = scale * (0.5 + (word >> 28) as f32) * 0.5;
        for (dest, value) in output.iter_mut().zip(signed_values(indices, word, grid)) {
            *dest = group_scale * value as f32;
        }
    }
    Ok(decoded)
}

#[cfg(iq3_xxs_row)]
fn packed_dot(iq3: &[u8], q8: &[u8], grid: &[[u8; 4]; VALUES]) -> Result<f32, &'static str> {
    let sum = dot_avx2_order(iq3, q8, |weights, index| {
        let (indices, word) = group(weights, index);
        (
            signed_values(indices, word, grid),
            [2 * (word >> 28) as i32 + 1; 2],
        )
    })?;
    Ok(sum * 0.25)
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
        read_fixture("CANDLE_QWEN4_IQ3_XXS_FIXTURE", name)
    }

    fn grid() -> [[u8; 4]; VALUES] {
        let bytes: [u8; 4 * VALUES] = artifact("grid.u32le")
            .try_into()
            .expect("256 codebook entries");
        std::array::from_fn(|index| {
            let start = 4 * index;
            [
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]
        })
    }

    #[test]
    fn layer_8_routed_down_block_matches_all_ggml_bits() {
        let expected = artifact("ggml.f32le");
        assert_eq!(expected.len(), VALUES * 4);
        let actual = decode_block(&artifact("block.bin"), &grid()).expect("complete IQ3_XXS block");
        for (index, (actual, bits)) in actual.iter().zip(expected.chunks_exact(4)).enumerate() {
            let expected = u32::from_le_bytes([bits[0], bits[1], bits[2], bits[3]]);
            assert_eq!(actual.to_bits(), expected, "IQ3_XXS lane {index}");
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

    #[cfg(iq3_xxs_row)]
    #[test]
    fn layer_8_packed_row_and_each_block_match_ggml_avx2_bits() {
        let read = |name| read_fixture("CANDLE_QWEN4_IQ3_XXS_ROW_FIXTURE", name);
        let weights = read("row.iq3_xxs");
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
