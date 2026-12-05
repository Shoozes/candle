//! GGUF CPU router arithmetic at the pinned ggml AVX2 precision.

use super::layer_math::ggml_avx2_exp;
use candle::{bail, Device, Error, Result, Tensor};
use rayon::prelude::*;

pub(super) fn scores(input: &Tensor, weight: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, width) = input.dims2()?;
    let (experts, depth) = weight.dims2()?;
    if width == 0 || experts == 0 || width != depth {
        bail!("qwen4 GGUF: invalid router score geometry")
    }
    let input = input.flatten_all()?.to_vec1::<f32>()?;
    let weights = weight.flatten_all()?.to_vec1::<f32>()?;
    let count = rows
        .checked_mul(experts)
        .ok_or_else(|| Error::msg("qwen4 GGUF: router score count overflow"))?;
    let mut logits = Vec::new();
    logits.try_reserve_exact(count).map_err(Error::wrap)?;
    logits.resize(count, 0.0);
    for (row, output) in input
        .chunks_exact(width)
        .zip(logits.chunks_exact_mut(experts))
    {
        output
            .par_iter_mut()
            .zip(weights.par_chunks_exact(width))
            .for_each(|(out, w)| *out = dot(row, w));
    }
    let mut probabilities = Vec::new();
    probabilities
        .try_reserve_exact(count)
        .map_err(Error::wrap)?;
    for row in logits.chunks_exact(experts) {
        if row.iter().any(|value| !value.is_finite()) {
            bail!("qwen4 GGUF: router produced non-finite logits")
        }
        let start = probabilities.len();
        probabilities.extend_from_slice(row);
        softmax(&mut probabilities[start..]);
    }
    let shape = (rows, experts);
    Ok((
        Tensor::from_vec(logits, shape, &Device::Cpu)?,
        Tensor::from_vec(probabilities, shape, &Device::Cpu)?,
    ))
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 32];
    let a = a.chunks_exact(32);
    let b = b.chunks_exact(32);
    let tails = (a.remainder(), b.remainder());
    for (left, right) in a.zip(b) {
        for ((sum, left), right) in lanes.iter_mut().zip(left).zip(right) {
            *sum = left.mul_add(*right, *sum);
        }
    }
    let vectors = std::array::from_fn::<_, 8, _>(|i| {
        (lanes[i] + lanes[i + 16]) + (lanes[i + 8] + lanes[i + 24])
    });
    let fold = std::array::from_fn::<_, 4, _>(|i| vectors[i] + vectors[i + 4]);
    let sum = (fold[0] + fold[1]) + (fold[2] + fold[3]);
    tails
        .0
        .iter()
        .zip(tails.1)
        .fold(sum, |sum, (a, b)| a.mul_add(*b, sum))
}

pub(super) fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f64;
    let mut blocks = row.chunks_exact_mut(8);
    for block in &mut blocks {
        for x in &mut *block {
            *x = ggml_avx2_exp(*x - max);
        }
        let part = std::array::from_fn::<_, 4, _>(|i| block[i] + block[i + 4]);
        total += f64::from((part[0] + part[2]) + (part[1] + part[3]));
    }
    for x in blocks.into_remainder() {
        *x = (*x - max).exp();
        total += f64::from(*x);
    }
    let inv = (1.0 / total) as f32;
    for x in row {
        *x *= inv;
    }
}
