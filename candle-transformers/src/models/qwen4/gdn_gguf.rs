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
    use sha2::{Digest, Sha256};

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

    fn assert_ggml_bits(tensor: &Tensor, expected: &str, label: &str) -> Result<()> {
        let mut digest = Sha256::new();
        for value in tensor.flatten_all()?.to_vec1::<f32>()? {
            digest.update(value.to_le_bytes());
        }
        assert_eq!(format!("{:x}", digest.finalize()), expected, "{label}");
        Ok(())
    }

    fn vector_scan_parity(
        width: usize,
        output: &str,
        state: &str,
        split_states: [&str; 2],
    ) -> Result<()> {
        const HEADS: usize = 2;
        const TOKENS: usize = 3;
        let cpu = &Device::Cpu;
        let input = |row: fn(usize, usize) -> f32| {
            Tensor::from_iter((0..TOKENS * HEADS * width).map(|i| row(i, width)), cpu)?
                .reshape((TOKENS, HEADS, width))
        };
        // Powers of two for the tail query and initial tail state isolate the
        // rank-one update from any difference in rounding the scalar dot.
        let q = input(|i, w| {
            if i % w == 32 {
                if (i / w).is_multiple_of(HEADS) {
                    0.5
                } else {
                    -0.25
                }
            } else {
                (((i * 17 + 11) % 83) as f32 - 41.) / 109.
            }
        })?;
        let k = input(|i, w| {
            if i % w != 32 {
                (((i * 37 + 13) % 97) as f32 - 48.) / 127.
            } else if i < w {
                175. / 256.
            } else if i < 2 * w {
                -125. / 256.
            } else {
                0.
            }
        })?;
        let v = input(|i, _| (((i * 47 + 3) % 113) as f32 - 56.) / 79.)?;
        let beta = Tensor::from_iter((0..TOKENS * HEADS).map(|i| (2 * i + 3) as f32 / 29.), cpu)?
            .reshape((TOKENS, HEADS))?;
        let decay = Tensor::from_iter(
            (0..TOKENS * HEADS).map(|i| {
                if i % 3 == 1 {
                    -std::f32::consts::LN_2
                } else {
                    0.
                }
            }),
            cpu,
        )?
        .reshape((TOKENS, HEADS))?;
        let initial = Tensor::from_iter(
            (0..HEADS * width * width).map(|i| {
                if i % width != 32 {
                    (((i * 53 + 7) % 127) as f32 - 63.) / 251.
                } else if (i / width).is_multiple_of(2) {
                    0.125
                } else {
                    -0.25
                }
            }),
            cpu,
        )?
        .reshape((HEADS, width, width))?
        .transpose(1, 2)?;
        let scale = f64::from((width as f32).sqrt().recip());
        let run = |initial: &Tensor, start, len| {
            scan(
                initial,
                &q.narrow(0, start, len)?,
                &k.narrow(0, start, len)?,
                &v.narrow(0, start, len)?,
                &beta.narrow(0, start, len)?,
                &decay.narrow(0, start, len)?,
            )
        };
        let (full_output, full_state) = run(&initial, 0, TOKENS)?;
        assert_ggml_bits(&full_state.transpose(1, 2)?, state, "full final state")?;
        // Apply the scale after dot reduction, as the GGUF caller does.
        assert_ggml_bits(&(full_output * scale)?, output, "full output")?;

        for (first, intermediate) in (1..TOKENS).zip(split_states) {
            let (prefix, cached) = run(&initial, 0, first)?;
            assert_ggml_bits(
                &cached.transpose(1, 2)?,
                intermediate,
                &format!("state after {first}"),
            )?;
            let (suffix, end) = run(&cached, first, TOKENS - first)?;
            assert_ggml_bits(&end.transpose(1, 2)?, state, "split final state")?;
            assert_ggml_bits(
                &(Tensor::cat(&[prefix, suffix], 0)? * scale)?,
                output,
                "split output",
            )?;
        }
        Ok(())
    }

    // SHA-256 of all little-endian F32 output and state bits from
    // ggml_gated_delta_net_ext at 59b716523f1ba73be12a9f0f51eb4c072b7fa523 (AVX2).
    #[test]
    fn gguf_gdn_width32_matches_pinned_vector_scan() -> Result<()> {
        vector_scan_parity(
            32,
            "b80d6238f1cc03513df64299b201450fee052c98f5a674d0113639558549ebe7",
            "c46510ed773b89352e7e9821dfced2618cd0e7b6969b8999a98f75ea43eadbc2",
            [
                "7cceb32a450f0f41f3f633fbaae7af3d979ee55d74521ea1e341e3fa570c8da9",
                "ff86628b317803a920cb2b6a110581186fc76bdd4a8b1af8dd6771cdb0ec1fa9",
            ],
        )
    }

    #[test]
    fn gguf_gdn_width33_matches_pinned_vector_and_tail_scan() -> Result<()> {
        vector_scan_parity(
            33,
            "d67617443765dadfd356d8873b16caa8c8671d329a2f0cbc451355d0ca54ed01",
            "f7c89c1151f50e260b0f882c6209aacad590fd4495eec760ce5b26441fc06697",
            [
                "8f6b22f3f41e6d584a71640dd81a327bb905c3bebc7379228876fe8c6021dd09",
                "06dab89bae2f220f27e6d9d40c9e10b2594f29eff670512bc4321669fee31b54",
            ],
        )
    }
}
