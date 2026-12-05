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
