//! Ordered BF16 CPU projection used by the released Qwen4 paths.

use candle::{bail, CpuStorage, DType, Device, Error, Result, Storage, Tensor};
use half::bf16;
use rayon::prelude::*;

// Match the pinned x64 reference's FP32 partial sums before its BF16 cast.
// The pinned single-row path and multi-row path use different K blocks.
const PREFILL_BLOCK: usize = 1024;
const DECODE_BLOCK: usize = 512;

pub(super) fn eligible(weight: &Tensor, width: usize) -> bool {
    weight.dtype() == DType::BF16 && width > PREFILL_BLOCK && !weight.track_op()
}

pub(super) fn project(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let columns = weight.dim(0)?;
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| Error::Msg("qwen4 BF16 projection size overflow".into()))?;
    let block = if rows == 1 {
        DECODE_BLOCK
    } else {
        PREFILL_BLOCK
    };
    let input = input.flatten_all()?.to_vec1::<bf16>()?;
    let (storage, layout) = weight.storage_and_layout();
    let (Storage::Cpu(CpuStorage::BF16(weights)), Some((start, end))) =
        (&*storage, layout.contiguous_offsets())
    else {
        bail!("qwen4 BF16 projection requires contiguous CPU weights");
    };
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(candle::Error::wrap)?;
    output.resize(count, bf16::ZERO);
    for (values, row) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(columns))
    {
        row.par_iter_mut()
            .zip(weights[start..end].par_chunks_exact(width))
            .for_each(|(out, weight)| *out = bf16::from_f32(dot(values, weight, block)));
    }
    Tensor::from_vec(output, (rows, columns), &Device::Cpu)
}

fn dot(values: &[bf16], weights: &[bf16], block: usize) -> f32 {
    values
        .chunks(block)
        .zip(weights.chunks(block))
        .fold(0.0, |sum, (values, weights)| {
            let values = values.chunks_exact(2);
            let weights = weights.chunks_exact(2);
            let tail = values.remainder().first().zip(weights.remainder().first());
            let local = values.zip(weights).fold(0.0, |acc, (values, weights)| {
                let high = values[1].to_f32().mul_add(weights[1].to_f32(), acc);
                values[0].to_f32().mul_add(weights[0].to_f32(), high)
            });
            sum + tail.map_or(local, |(a, b)| a.to_f32().mul_add(b.to_f32(), local))
        })
}
