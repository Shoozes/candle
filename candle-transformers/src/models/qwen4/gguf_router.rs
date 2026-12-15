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
    probabilities(logits, rows, experts)
}

pub(super) fn probabilities(
    logits: Vec<f32>,
    rows: usize,
    experts: usize,
) -> Result<(Tensor, Tensor)> {
    let count = logits.len();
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
    let sum = fold_dot_lanes(|i| lanes[i]);
    tails
        .0
        .iter()
        .zip(tails.1)
        .fold(sum, |sum, (a, b)| a.mul_add(*b, sum))
}

#[inline]
pub(super) fn fold_dot_lanes(lane: impl Fn(usize) -> f32) -> f32 {
    let vectors =
        std::array::from_fn::<_, 8, _>(|i| (lane(i) + lane(i + 16)) + (lane(i + 8) + lane(i + 24)));
    let fold = std::array::from_fn::<_, 4, _>(|i| vectors[i] + vectors[i + 4]);
    (fold[0] + fold[1]) + (fold[2] + fold[3])
}

#[inline]
fn sum_block(block: &[f32]) -> f64 {
    let part = std::array::from_fn::<_, 4, _>(|i| block[i] + block[i + 4]);
    f64::from((part[0] + part[2]) + (part[1] + part[3]))
}

/// Only selected positions are consumed. Empty groups of eight contribute
/// exactly +0, while occupied groups keep their original ggml lane numbers.
/// The caller supplies sorted, unique positions with finite scores.
pub(super) fn selected_softmax(row: &mut [f32], selected: &[u32]) {
    let max = selected
        .iter()
        .fold(f32::NEG_INFINITY, |m, &i| m.max(row[i as usize]));
    let mut total = 0.0;
    for group in selected.chunk_by(|a, b| a / 8 == b / 8) {
        let mut block = [0f32; 8];
        for &i in group {
            let x = &mut row[i as usize];
            *x = ggml_avx2_exp(*x - max);
            block[i as usize % 8] = *x;
        }
        total += sum_block(&block);
    }
    let inv = (1.0 / total) as f32;
    for &i in selected {
        row[i as usize] *= inv;
    }
}

pub(super) fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0f64;
    let mut blocks = row.chunks_exact_mut(8);
    for block in &mut blocks {
        for x in &mut *block {
            *x = ggml_avx2_exp(*x - max);
        }
        total += sum_block(block);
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
