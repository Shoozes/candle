//! CPU arithmetic for the GGUF Gated DeltaNet path.

use crate::models::qwen4::{gguf_router::dot, layer_math::gguf_silu};
use candle::{DType, Device, Result, Tensor, D};
use rayon::prelude::*;

pub(super) fn rms_inverse(input: &Tensor, epsilon: f64) -> Result<Tensor> {
    let mean = input
        .sqr()?
        .to_dtype(DType::F64)?
        .mean_keepdim(D::Minus1)?
        .to_dtype(DType::F32)?;
    ((mean + epsilon)?.sqrt()?).recip()
}

pub(super) fn shortconv(history: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (channels, _, width) = weight.dims3()?;
    let rows = history.to_vec2::<f32>()?;
    let taps = weight.squeeze(1)?.to_vec2::<f32>()?;
    let tokens = rows.len() - width + 1;
    let values: Vec<f32> = rows
        .windows(width)
        .flat_map(|window| {
            taps.iter().enumerate().map(move |(channel, coefficients)| {
                window
                    .iter()
                    .zip(coefficients)
                    .fold(0.0, |sum, (row, &tap)| row[channel].mul_add(tap, sum))
            })
        })
        .collect();
    gguf_silu(&Tensor::from_vec(values, (tokens, channels), &Device::Cpu)?)
}

pub(super) fn scan(
    state: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    beta: &Tensor,
    log_decay: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (tokens, heads, width) = value.dims3()?;
    let query = query.flatten_all()?.to_vec1::<f32>()?;
    let key = key.flatten_all()?.to_vec1::<f32>()?;
    let value = value.flatten_all()?.to_vec1::<f32>()?;
    let beta = beta.flatten_all()?.to_vec1::<f32>()?;
    let decay = log_decay.flatten_all()?.to_vec1::<f32>()?;
    let mut state = state.transpose(1, 2)?.flatten_all()?.to_vec1::<f32>()?;
    let mut output = vec![0.0; value.len()];
    let vector_width = width / 32 * 32;
    for (token, output) in output.chunks_exact_mut(heads * width).enumerate() {
        state
            .par_chunks_exact_mut(width * width)
            .zip(output.par_chunks_exact_mut(width))
            .enumerate()
            .for_each(|(head, (matrix, out))| {
                let index = token * heads + head;
                let range = index * width..(index + 1) * width;
                let q = &query[range.clone()];
                let k = &key[range.clone()];
                let v = &value[range];
                let decay = decay[index].exp();
                for ((row, output), &value) in matrix.chunks_exact_mut(width).zip(out).zip(v) {
                    // The reference keeps one contiguous key row per value channel.
                    for cell in row.iter_mut() {
                        *cell *= decay;
                    }
                    let delta = (value - dot(row, k)) * beta[index];
                    let (body, tail) = row.split_at_mut(vector_width);
                    let (key_body, key_tail) = k.split_at(vector_width);
                    for (cell, &key) in body.iter_mut().zip(key_body) {
                        *cell = key.mul_add(delta, *cell);
                    }
                    for (cell, &key) in tail.iter_mut().zip(key_tail) {
                        *cell += key * delta;
                    }
                    *output = dot(row, q);
                }
            });
    }
    let state = Tensor::from_vec(state, (heads, width, width), &Device::Cpu)?.transpose(1, 2)?;
    let output = Tensor::from_vec(output, (tokens, heads, width), &Device::Cpu)?;
    Ok((output, state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_gdn_recurrence_matches_pinned_scan_and_split_state() -> Result<()> {
        // ggml_gated_delta_net_ext at 59b71652, with two heads and asymmetric state.
        let expected_output = [
            0x3cc0_ce00,
            0x3c8e_1600,
            0x3c36_bc00,
            0xbc18_b400,
            0x3c48_9000,
            0x3c74_7000,
            0x3d29_9400,
            0x3d34_8c00,
            0x3afd_459c,
            0x3b5c_2259,
            0x3b9c_d0f4,
            0xbb24_f20f,
            0xbc63_8388,
            0xbca7_9f7c,
            0x3795_3000,
            0xbcb7_b86c,
            0xba97_4338,
            0xba78_c2c8,
            0xba42_ff10,
            0x3abd_b040,
            0xbced_fb46,
            0xbd0f_b6fe,
            0xbd21_6782,
            0xbd93_cccf,
        ];
        let expected_state = [
            0x3cde_c11d,
            0xbd5d_d184,
            0xbe0a_c0e6,
            0x3d93_b0a3,
            0xbc8b_db7c,
            0xbaa2_71f0,
            0x3c6f_1a7a,
            0xbcbf_e50e,
            0xbd7b_3c0b,
            0x3d53_aa66,
            0x3e28_a436,
            0xbdf3_a32a,
            0x3cf0_f440,
            0xbc55_984a,
            0xbd63_4644,
            0x3d5d_4c42,
            0x3d64_e0c0,
            0x3e22_5023,
            0x3d43_57a0,
            0x3d7c_0b8d,
            0x3e11_46d0,
            0x3d29_915c,
            0x3e72_9577,
            0x3ec7_2c3b,
            0x3e69_d770,
            0x3e69_0de7,
            0x3e4b_4118,
            0x3e71_7876,
            0x3e59_e610,
            0x3ec9_9f8d,
            0x3e50_25a6,
            0x3e52_1009,
        ];
        let tokens = 3;
        let heads = 2;
        let width = 4;
        let input = |row: fn(i32) -> f32| {
            Tensor::from_iter((0..24).map(row), &Device::Cpu)?.reshape((tokens, heads, width))
        };
        // ggml scales q's dot product by 1/sqrt(width). Candle scales q before the scan.
        let query = input(|i| (i % 7 - 3) as f32 / 16.0)?;
        let key = input(|i| (i * 3 % 11 - 5) as f32 / 16.0)?;
        let value = input(|i| (i * 5 % 13 - 6) as f32 / 8.0)?;
        let beta = Tensor::from_iter((1..=6).map(|i| i as f32 / 8.0), &Device::Cpu)?
            .reshape((tokens, heads))?;
        let decay = Tensor::new(&[[-std::f32::consts::LN_2, 0.0]; 3], &Device::Cpu)?;
        // ggml's contiguous state stores one key row per value channel.
        let initial = Tensor::from_iter((0..32).map(|i| (i - 11) as f32 / 64.0), &Device::Cpu)?
            .reshape((heads, width, width))?
            .transpose(1, 2)?;
        let bit_row = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };

        let (output, state) = scan(&initial, &query, &key, &value, &beta, &decay)?;
        assert_eq!(bit_row(&output)?, expected_output);
        assert_eq!(bit_row(&state.transpose(1, 2)?)?, expected_state);

        let split_scan = |state: &Tensor, start, len| {
            scan(
                state,
                &query.narrow(0, start, len)?,
                &key.narrow(0, start, len)?,
                &value.narrow(0, start, len)?,
                &beta.narrow(0, start, len)?,
                &decay.narrow(0, start, len)?,
            )
        };
        let (first, state) = split_scan(&initial, 0, 2)?;
        let (last, state) = split_scan(&state, 2, 1)?;
        assert_eq!(bit_row(&Tensor::cat(&[first, last], 0)?)?, expected_output);
        assert_eq!(bit_row(&state.transpose(1, 2)?)?, expected_state);
        Ok(())
    }
}
