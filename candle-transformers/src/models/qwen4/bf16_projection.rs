//! Ordered BF16 CPU projection used by the released Qwen4 paths.

use super::layer_math::linear;
use candle::quantized::{
    with_cpu_quantized_matmul_mode, CpuQuantizedMatmulMode, GgmlDType, QMatMul, QTensor,
};
use candle::{bail, CpuStorage, DType, Device, Error, Result, Storage, Tensor, WithDType};
use half::bf16;
use rayon::prelude::*;

// Match the pinned x64 reference's FP32 partial sums before its BF16 cast.
// The pinned single-row path and multi-row path use different K blocks.
const PREFILL_BLOCK: usize = 1024;
const DECODE_BLOCK: usize = 512;

#[derive(Clone, Debug)]
pub(super) enum Projection {
    Matmul(Tensor),
    BlockedBf16(Tensor),
    Gguf(QMatMul),
    #[cfg(feature = "cuda")]
    Cuda(QMatMul, std::sync::Arc<super::gguf_hybrid::Hybrid>, bool),
    #[cfg(feature = "cuda")]
    CudaDense(std::sync::Arc<super::gguf_hybrid::dense::Dense>),
    #[cfg(feature = "cuda")]
    CudaResidual(QMatMul, std::sync::Arc<super::gguf_hybrid::Hybrid>),
    GgufBf16(Tensor),
    TernaryDown(std::sync::Arc<QTensor>),
}

impl Projection {
    pub(super) fn gguf(weight: QTensor) -> Self {
        Self::Gguf(QMatMul::QTensor(std::sync::Arc::new(weight)))
    }

    pub(super) fn matmul(weight: &Tensor) -> Result<Self> {
        Ok(Self::Matmul(weight.to_dtype(DType::F32)?.t()?))
    }

    pub(super) fn new(weight: &Tensor, input_width: usize) -> Result<Self> {
        if eligible(weight, input_width) {
            Ok(Self::BlockedBf16(weight.contiguous()?))
        } else {
            Self::matmul(weight)
        }
    }

    pub(super) fn ordered(weight: &Tensor, enabled: bool) -> Result<Self> {
        if enabled && weight.dtype() == DType::BF16 && !weight.track_op() {
            Ok(Self::BlockedBf16(weight.contiguous()?))
        } else {
            Self::matmul(weight)
        }
    }

    pub(super) fn forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(weight, gpu, head) => gpu.project(weight, *head, input),
            #[cfg(feature = "cuda")]
            Self::CudaDense(dense) => dense.forward(input),
            #[cfg(feature = "cuda")]
            Self::CudaResidual(packed, gpu) => gpu.residual(packed, input),
            Self::Matmul(weight) => linear(input, weight),
            Self::BlockedBf16(weight) if input.track_op() => {
                linear(input, &weight.to_dtype(DType::F32)?.t()?)
            }
            Self::BlockedBf16(weight) => project(input, weight),
            Self::Gguf(weight @ QMatMul::QTensor(packed))
                if matches!(packed.dtype(), GgmlDType::Q4K | GgmlDType::Q6K) =>
            {
                // The generic CPU path preserves ggml's integer groups and AVX2 dot fold.
                with_cpu_quantized_matmul_mode(CpuQuantizedMatmulMode::GenericTiled, || {
                    weight.forward_ggml_q8_0(input)
                })
            }
            Self::Gguf(weight) => weight.forward_ggml_q8_0(input),
            Self::GgufBf16(weight) => project_gguf(input, weight),
            // This profile uses the PTQ1_0 packed CPU kernel with ordinary
            // Q8_0 rounding (ties away from zero) and the identity transform.
            Self::TernaryDown(weight) => input.apply_op1_no_bwd(weight.as_ref()),
        }
    }
}

pub(super) fn eligible(weight: &Tensor, width: usize) -> bool {
    weight.dtype() == DType::BF16 && width > PREFILL_BLOCK && !weight.track_op()
}

pub(super) fn project(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let block = if input.dim(0)? == 1 {
        DECODE_BLOCK
    } else {
        PREFILL_BLOCK
    };
    project_with(input, weight, |values, weight| {
        bf16::from_f32(dot(values, weight, block))
    })
}

/// Accumulate a short BF16 expert projection before the FP32 and BF16 casts.
pub(super) fn expert_down(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    project_with(input, weight, |values, weight| {
        let sum = values
            .iter()
            .zip(weight)
            .fold(0.0f64, |sum, (value, weight)| {
                sum + f64::from(value.to_f32()) * f64::from(weight.to_f32())
            });
        bf16::from_f32(sum as f32)
    })
}

pub(super) fn down_eligible(weight: &Tensor) -> bool {
    let Ok((columns, width)) = weight.dims2() else {
        return false;
    };
    // Keep the default x64 f32 GEMM's wide-output, single K-panel dispatch.
    down_cpu_available()
        && weight.dtype() == DType::BF16
        && weight.device().is_cpu()
        && weight.is_contiguous()
        && !weight.track_op()
        && columns > 256
        && (64..=512).contains(&width)
        && width.is_multiple_of(64)
}

pub(super) fn down(input: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    if input.dtype() != DType::BF16
        || !input.device().is_cpu()
        || input.track_op()
        || !down_eligible(weight)
    {
        return Ok(None);
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(any(feature = "mkl", feature = "accelerate"))
    ))]
    {
        let single = input.dim(0)? == 1;
        // down_eligible checked AVX2/FMA and the width required by the vector loads.
        project_with(input, weight, |values, weight| unsafe {
            bf16::from_f32(x86::down_dot(values, weight, single))
        })
        .map(Some)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(any(feature = "mkl", feature = "accelerate"))
    )))]
    {
        Ok(None)
    }
}

fn down_cpu_available() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(any(feature = "mkl", feature = "accelerate"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(any(feature = "mkl", feature = "accelerate"))
    )))]
    {
        false
    }
}

fn project_with<T: WithDType>(
    input: &Tensor,
    weight: &Tensor,
    dot: impl Fn(&[bf16], &[bf16]) -> T + Sync,
) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let (columns, depth) = weight.dims2()?;
    if width == 0 || columns == 0 || depth != width {
        bail!("qwen4 BF16 projection: incompatible input and weight widths")
    }
    let count = rows
        .checked_mul(columns)
        .ok_or_else(|| Error::Msg("qwen4 BF16 projection size overflow".into()))?;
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
    output.resize(count, T::from_f64(0.0));
    for (values, row) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(columns))
    {
        row.par_iter_mut()
            .zip(weights[start..end].par_chunks_exact(width))
            .for_each(|(out, weight)| *out = dot(values, weight));
    }
    Tensor::from_vec(output, (rows, columns), &Device::Cpu)
}

fn project_gguf(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let input = input.to_dtype(DType::BF16)?;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // Runtime feature admission precedes all parallel dot products.
        return project_with(&input, weight, |a, b| unsafe { x86::gguf_dot(a, b) });
    }
    project_with(&input, weight, gguf_dot)
}

pub(super) const GGUF_BF16_STEP: usize = 32;

fn gguf_dot(a: &[bf16], b: &[bf16]) -> f32 {
    let mut lanes = [0.0f32; GGUF_BF16_STEP];
    let a = a.chunks_exact(GGUF_BF16_STEP);
    let b = b.chunks_exact(GGUF_BF16_STEP);
    let tails = (a.remainder(), b.remainder());
    for (left, right) in a.zip(b) {
        for ((sum, left), right) in lanes.iter_mut().zip(left).zip(right) {
            *sum += left.to_f32() * right.to_f32();
        }
    }
    let vector = std::array::from_fn::<_, 8, _>(|i| {
        (lanes[i] + lanes[i + 16]) + (lanes[i + 8] + lanes[i + 24])
    });
    let halves = std::array::from_fn::<_, 4, _>(|i| vector[i] + vector[i + 4]);
    let sum = (halves[0] + halves[2]) + (halves[1] + halves[3]);
    gguf_dot_tail(sum, tails.0, tails.1)
}

fn gguf_dot_tail(sum: f32, a: &[bf16], b: &[bf16]) -> f32 {
    a.iter().zip(b).fold(f64::from(sum), |sum, (a, b)| {
        sum + f64::from(a.to_f32() * b.to_f32())
    }) as f32
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{bf16, gguf_dot_tail, GGUF_BF16_STEP};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn load_bf16(data: &[bf16], start: usize) -> __m256 {
        let packed = _mm_loadu_si128(data.as_ptr().add(start).cast());
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(packed)))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gguf_dot(a: &[bf16], b: &[bf16]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 4];
        let a = a.chunks_exact(GGUF_BF16_STEP);
        let b = b.chunks_exact(GGUF_BF16_STEP);
        let tails = (a.remainder(), b.remainder());
        for (left, right) in a.zip(b) {
            for (i, sum) in acc.iter_mut().enumerate() {
                // Each chunk has 32 elements and each load takes eight.
                let product = _mm256_mul_ps(load_bf16(left, i * 8), load_bf16(right, i * 8));
                *sum = _mm256_add_ps(product, *sum);
            }
        }
        let vectors = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
        let halves = _mm_add_ps(
            _mm256_castps256_ps128(vectors),
            _mm256_extractf128_ps::<1>(vectors),
        );
        // The pinned ggml AVX2 BF16 dot combines lanes 0+2 and 1+3.
        let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
        let dot = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs)));
        gguf_dot_tail(dot, tails.0, tails.1)
    }

    #[cfg(not(any(feature = "mkl", feature = "accelerate")))]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn down_dot(values: &[bf16], weights: &[bf16], single: bool) -> f32 {
        if !single {
            return values.iter().zip(weights).fold(0., |sum, (value, weight)| {
                value.to_f32().mul_add(weight.to_f32(), sum)
            });
        }
        // The locked default GEMV accumulates eight vectors of eight lanes,
        // then adds the vectors as a tree and the resulting lanes left to right.
        let mut acc = [_mm256_setzero_ps(); 8];
        for (values, weights) in values.chunks_exact(64).zip(weights.chunks_exact(64)) {
            for (i, sum) in acc.iter_mut().enumerate() {
                // Each chunk has 64 BF16 elements. The last 8-element load starts at 56.
                *sum = _mm256_fmadd_ps(load_bf16(values, i * 8), load_bf16(weights, i * 8), *sum);
            }
        }
        let combined = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])),
            _mm256_add_ps(_mm256_add_ps(acc[4], acc[5]), _mm256_add_ps(acc[6], acc[7])),
        );
        let mut lanes = [0.0; 8];
        // lanes is exactly 32 bytes and the store is unaligned.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), combined) };
        lanes[1..].iter().fold(lanes[0], |sum, lane| sum + lane)
    }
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

#[cfg(test)]
#[test]
fn gguf_bf16_projection_preserves_the_horizontal_cancellation_and_tail() -> Result<()> {
    let mut values = vec![0.0f32; GGUF_BF16_STEP + 1];
    values[..4].copy_from_slice(&[134_217_728.0, 1.0, -134_217_728.0, 1.0]);
    values[GGUF_BF16_STEP] = 3.0;
    let weights = vec![bf16::ONE; values.len()];
    let converted: Vec<_> = values.iter().copied().map(bf16::from_f32).collect();
    assert_eq!(gguf_dot(&converted, &weights).to_bits(), 5f32.to_bits());
    let width = values.len();
    let input = Tensor::from_vec(values, (1, width), &Device::Cpu)?;
    let weight = Tensor::from_vec(weights, (1, width), &Device::Cpu)?;
    assert_eq!(project_gguf(&input, &weight)?.to_vec2::<f32>()?, [[5.0]]);
    Ok(())
}

#[cfg(test)]
#[test]
fn expert_down_retains_a_small_term_during_cancellation() -> Result<()> {
    let mut input = vec![bf16::ZERO; 512];
    input[0] = bf16::ONE;
    input[1] = bf16::from_f32(2f32.powi(-25));
    input[2] = -bf16::ONE;
    let input = Tensor::from_vec(input, (1, 512), &Device::Cpu)?;
    let weight = Tensor::ones((1, 512), DType::BF16, &Device::Cpu)?;
    assert_eq!(
        expert_down(&input, &weight)?.to_vec2::<bf16>()?,
        vec![vec![bf16::from_f32(2f32.powi(-25))]],
    );
    Ok(())
}
