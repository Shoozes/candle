//! CPU grouped normalization and gated residuals for Qwen4 hyper-connections.

use super::bf16_projection::Projection;
use candle::{bail, DType, Device, Result, Tensor};

#[cfg(feature = "cuda")]
#[path = "gguf_residual_cuda.rs"]
mod resident;

#[derive(Clone, Copy, Debug)]
pub(super) struct Geometry {
    pub streams: usize,
    pub hidden: usize,
    pub channels: usize,
    pub dtype: DType,
}

impl Geometry {
    pub fn new(streams: usize, hidden: usize, dtype: DType) -> Result<Self> {
        let channels = streams.checked_mul(hidden).unwrap_or(0);
        if channels == 0 || !matches!(dtype, DType::F32 | DType::BF16) {
            bail!("qwen4 layer: invalid stream geometry or CPU dtype {dtype:?}")
        }
        Ok(Self {
            streams,
            hidden,
            channels,
            dtype,
        })
    }

    pub fn check(&self, tensor: &Tensor, dims: &[usize], name: &str) -> Result<()> {
        check_cpu_tensor(tensor, dims, self.dtype, name)
    }
}

pub(super) fn check_cpu_tensor(
    tensor: &Tensor,
    dims: &[usize],
    dtype: DType,
    name: &str,
) -> Result<()> {
    if tensor.dims() != dims || !tensor.device().is_cpu() || tensor.dtype() != dtype {
        bail!(
            "qwen4 layer: {name} must be CPU {dtype:?} with shape {dims:?}, got {:?} {:?} on {:?}",
            tensor.dtype(),
            tensor.shape(),
            tensor.device()
        )
    }
    Ok(())
}

/// Per-stream RMSNorm with the checkpoint format's variance and scale rules.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    geometry: Geometry,
    scale_f32: Tensor,
    epsilon: f64,
    gguf_reduction: bool,
}

impl GroupedRmsNorm {
    pub fn new(streams: usize, hidden: usize, weight: &Tensor, epsilon: f64) -> Result<Self> {
        let geometry = Geometry::new(streams, hidden, weight.dtype())?;
        geometry.check(weight, &[geometry.channels], "grouped norm weight")?;
        Self::from_scale(
            geometry,
            (weight.to_dtype(DType::F32)? + 1.0)?,
            epsilon,
            false,
        )
    }

    /// GGUF stores the effective scale rather than the zero-centred parameter.
    pub(super) fn from_gguf_scale(geometry: Geometry, scale: Tensor, epsilon: f64) -> Result<Self> {
        Self::from_scale(geometry, scale, epsilon, true)
    }

    fn from_scale(
        geometry: Geometry,
        scale: Tensor,
        epsilon: f64,
        gguf_reduction: bool,
    ) -> Result<Self> {
        check_cpu_tensor(
            &scale,
            &[geometry.channels],
            DType::F32,
            "grouped norm scale",
        )?;
        if !(epsilon as f32).is_finite() || epsilon as f32 <= 0.0 {
            bail!("qwen4 layer: grouped norm epsilon must be positive and finite in F32")
        }
        let scale_f32 = scale.reshape((geometry.streams, geometry.hidden))?;
        Ok(Self {
            geometry,
            scale_f32,
            epsilon,
            gguf_reduction,
        })
    }

    /// Normalize rows of concatenated streams and cast after applying the scale.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let rows = input.dim(0)?;
        let g = self.geometry;
        g.check(input, &[rows, g.channels], "grouped norm input")?;
        let grouped = input
            .to_dtype(DType::F32)?
            .reshape((rows, g.streams, g.hidden))?;
        let variance = if self.gguf_reduction {
            // ggml squares in F32, accumulates the mean in F64, then casts the mean
            // back before taking the square root. The following Q8 pack depends on
            // the resulting bits near half-way points.
            grouped
                .sqr()?
                .to_dtype(DType::F64)?
                .mean_keepdim(2)?
                .to_dtype(DType::F32)?
        } else {
            grouped_variance(&grouped, g, false)?
        };
        let inverse = ((variance + self.epsilon)?.sqrt()?).recip()?;
        let output = grouped
            .broadcast_mul(&inverse)?
            .broadcast_mul(&self.scale_f32)?;
        output.reshape((rows, g.channels))?.to_dtype(g.dtype)
    }
}

pub(super) fn grouped_variance(
    grouped: &Tensor,
    geometry: Geometry,
    allow_partial_tile: bool,
) -> Result<Tensor> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    if geometry.dtype == DType::BF16 && !grouped.track_op() {
        let width = geometry.hidden;
        // The pinned Windows publisher's contiguous FP32 reduction uses eight
        // lanes and four interleaved accumulators. Use that order for complete
        // blocks in the first cascade level, including the released 2,048-wide
        // streams. Keep the native reduction for other layouts.
        // The shorter GDN heads use complete lane groups within a single tile.
        let supported = width.is_multiple_of(MEAN_TILE)
            || (allow_partial_tile && width.is_multiple_of(MEAN_STRIDE));
        if supported && width <= MEAN_TILE * MEAN_GROUP {
            let (storage, layout) = grouped.storage_and_layout();
            if let (candle::Storage::Cpu(candle::CpuStorage::F32(data)), Some((start, end))) =
                (&*storage, layout.contiguous_offsets())
            {
                let means: Vec<_> = data[start..end]
                    .chunks_exact(width)
                    .map(mean_square)
                    .collect();
                return Tensor::from_vec(
                    means,
                    (grouped.dim(0)?, geometry.streams, 1),
                    &Device::Cpu,
                );
            }
        }
    }
    let _ = (geometry, allow_partial_tile);
    grouped.sqr()?.mean_keepdim(2)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const MEAN_LANES: usize = 8;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const MEAN_STRIDE: usize = 4 * MEAN_LANES;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const MEAN_GROUP: usize = 16;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const MEAN_TILE: usize = MEAN_GROUP * MEAN_STRIDE;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn mean_square(row: &[f32]) -> f32 {
    sum_square(row) / row.len() as f32
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn sum_square(row: &[f32]) -> f32 {
    let mut total = [0.0f32; MEAN_STRIDE];
    for tile in row.chunks(MEAN_TILE) {
        let mut partial = [0.0f32; MEAN_STRIDE];
        for group in tile.chunks_exact(MEAN_STRIDE) {
            for (sum, &value) in partial.iter_mut().zip(group) {
                *sum += value * value;
            }
        }
        for (sum, value) in total.iter_mut().zip(partial) {
            *sum += value;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..MEAN_LANES {
        sum += ((total[i] + total[i + MEAN_LANES]) + total[i + 2 * MEAN_LANES])
            + total[i + 3 * MEAN_LANES];
    }
    sum
}

/// Inverse vector norms in the released publisher's FP32 reduction order.
pub(super) fn ordered_inverse_l2(rows: &Tensor, width: usize, enabled: bool) -> Result<Tensor> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    if enabled
        && (MEAN_STRIDE..=MEAN_TILE).contains(&width)
        && width.is_multiple_of(MEAN_STRIDE)
        && !rows.track_op()
    {
        let (storage, layout) = rows.storage_and_layout();
        if let (candle::Storage::Cpu(candle::CpuStorage::F32(data)), Some((start, end))) =
            (&*storage, layout.contiguous_offsets())
        {
            let (tokens, heads, _) = rows.dims3()?;
            let inverse: Vec<_> = data[start..end]
                .chunks_exact(width)
                .map(|row| 1.0f32 / (sum_square(row) + 1e-6f32).sqrt())
                .collect();
            return Tensor::from_vec(inverse, (tokens, heads, 1), &Device::Cpu);
        }
    }
    let _ = (width, enabled);
    ((rows.sqr()?.sum_keepdim(2)? + 1e-6)?.sqrt()?).recip()
}

#[cfg(all(test, target_os = "windows", target_arch = "x86_64"))]
#[test]
fn grouped_bf16_rmsnorm_replays_publisher_reduction() -> Result<()> {
    use half::bf16;

    let width = 2_048;
    let values: Vec<_> = (0..width)
        .map(|i| {
            let bits = (i as u32).wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let exponent = 120 + ((bits >> 24) & 7);
            let mantissa = (bits >> 17) & 127;
            bf16::from_bits(((exponent << 7) | mantissa) as u16)
        })
        .collect();
    let input = Tensor::from_vec(values, (1, width), &Device::Cpu)?;
    let norm = GroupedRmsNorm::new(
        1,
        width,
        &Tensor::zeros(width, DType::BF16, &Device::Cpu)?,
        1e-6,
    )?;
    let promoted = input.to_dtype(DType::F32)?.reshape((1, 1, width))?;
    let variance = grouped_variance(&promoted, norm.geometry, false)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    // Pinned publisher CPU mean and one rounded normalized value.
    assert_eq!(variance[0].to_bits(), 0x3ec8_5015);
    let normalized = norm.forward(&input)?.flatten_all()?.to_vec1::<bf16>()?;
    assert_eq!(normalized[149].to_bits(), 0x3c91);
    Ok(())
}

/// Bias-free CPU projection with F32 accumulation and one output cast.
pub(super) fn linear(input: &Tensor, transposed_weight_f32: &Tensor) -> Result<Tensor> {
    input
        .to_dtype(DType::F32)?
        .matmul(transposed_weight_f32)?
        .to_dtype(input.dtype())
}

pub(super) fn sum_activations(input: &Tensor, axis: usize) -> Result<Tensor> {
    input
        .to_dtype(DType::F32)?
        .sum_keepdim(axis)?
        .to_dtype(input.dtype())
}

// Match PyTorch CPU opmath: compute each operation in FP32 and cast once at
// its output, including scalar division.
pub(super) fn sigmoid(input: &Tensor) -> Result<Tensor> {
    candle_nn::ops::sigmoid(&input.to_dtype(DType::F32)?)?.to_dtype(input.dtype())
}

// Keep the host expf rounding used by the ordinary sigmoid. Large independent
// gates use the CPU pool while the producer is queued on CUDA.
#[cfg(feature = "cuda")]
pub(super) fn resident_sigmoid(gate: &Tensor) -> Result<Tensor> {
    use rayon::prelude::*;
    if gate.elem_count() < 8192 || gate.track_op() || gate.dtype() != candle::DType::F32 {
        return sigmoid(gate);
    }
    let gate = gate.contiguous()?;
    let (storage, layout) = gate.storage_and_layout();
    let (candle::Storage::Cpu(candle::CpuStorage::F32(source)), Some((start, end))) =
        (&*storage, layout.contiguous_offsets())
    else {
        return sigmoid(&gate);
    };
    let values = source
        .get(start..end)
        .ok_or_else(|| candle::Error::msg("qwen4 CUDA: truncated host sigmoid gate"))?;
    let gates = values
        .par_iter()
        .with_min_len(4096)
        .map(|v| ((-v).exp() + 1.0).recip())
        .collect::<Vec<_>>();
    Tensor::from_vec(gates, gate.shape(), &Device::Cpu)
}

pub(super) fn silu(input: &Tensor) -> Result<Tensor> {
    input.to_dtype(DType::F32)?.silu()?.to_dtype(input.dtype())
}

pub(super) fn gguf_silu(input: &Tensor) -> Result<Tensor> {
    let (_, width) = input.dims2()?;
    if width == 0 {
        bail!("qwen4 GGUF: SwiGLU gate width must be positive")
    }
    let mut values = input.flatten_all()?.to_vec1::<f32>()?;
    let vector_width = width / 8 * 8;
    for row in values.chunks_exact_mut(width) {
        let (body, tail) = row.split_at_mut(vector_width);
        for x in body {
            *x /= 1.0 + ggml_avx2_exp(0.0 - *x);
        }
        for x in tail {
            *x /= 1.0 + (-*x).exp();
        }
    }
    Tensor::from_vec(values, input.shape(), &Device::Cpu)
}

// Scalar reconstruction of ggml's AVX2 exponential, adapted upstream from
// Arm's optimized routines. See SOURCES.md for the pinned source and notice.
pub(super) fn ggml_avx2_exp(x: f32) -> f32 {
    if !x.is_finite() {
        return x.exp();
    }
    let f = f32::from_bits;
    let shift = f(0x4b40_0000);
    let z = x.mul_add(f(0x3fb8_aa3b), shift);
    let n = z - shift;
    if n.abs() > 192.0 {
        return if n < 0.0 { 0.0 } else { f32::INFINITY };
    }
    let b = (-n).mul_add(f(0x35bf_be8e), (-n).mul_add(f(0x3f31_7200), x));
    let u = b * b;
    let hi = f(0x3c07_2010).mul_add(b, f(0x3d2b_9f17));
    let lo = f(0x3e2a_af33).mul_add(b, f(0x3eff_fedb));
    let j = hi.mul_add(u, lo).mul_add(u, f(0x3f7f_fff6) * b);
    let exponent = z.to_bits() << 23;
    if n.abs() > 126.0 {
        let split = if n < 0.0 { 0x8200_0000 } else { 0 };
        let scale = f(exponent.wrapping_sub(split));
        scale.mul_add(j, scale) * f(0x7f00_0000_u32.wrapping_add(split))
    } else {
        let scale = f(exponent.wrapping_add(0x3f80_0000));
        j.mul_add(scale, scale)
    }
}

pub(super) fn divide(input: &Tensor, divisor: f64) -> Result<Tensor> {
    (input.to_dtype(DType::F32)? / divisor)?.to_dtype(input.dtype())
}

/// Learned hyper-connection mix and residual injection.
#[derive(Debug)]
pub struct GatedResidual {
    norm: GroupedRmsNorm,
    down: Projection,
    prefill_down: Option<Projection>,
    up: Projection,
    inject_t: Option<Tensor>,
    gguf_down: Option<GgufDown>,
}

#[derive(Clone, Copy, Debug)]
enum GgufDown {
    WithInjection(usize),
    MixOnly,
}

/// Per-call mix output and state for the matching residual combine.
#[derive(Debug)]
pub struct MixedResidual {
    pub mixed: Tensor,
    residual: Tensor,
    injection: Option<Tensor>,
    geometry: Geometry,
    #[cfg(feature = "cuda")]
    resident: bool,
    #[cfg(feature = "cuda")]
    resident_input: Option<candle::cuda::cudarc::driver::CudaSlice<f32>>,
}

impl GatedResidual {
    /// Omit the injection matrix for the final mix-only hyper-connection.
    pub fn new(
        norm: GroupedRmsNorm,
        down: &Tensor,
        up: &Tensor,
        inject: Option<&Tensor>,
    ) -> Result<Self> {
        Self::build(norm, down, up, inject, false, false)
    }

    pub(super) fn new_released(
        norm: GroupedRmsNorm,
        down: &Tensor,
        up: &Tensor,
        inject: Option<&Tensor>,
        ordered_prefill_down: bool,
    ) -> Result<Self> {
        Self::build(
            norm,
            down,
            up,
            inject,
            cfg!(all(target_os = "windows", target_arch = "x86_64")),
            ordered_prefill_down,
        )
    }

    fn build(
        norm: GroupedRmsNorm,
        down: &Tensor,
        up: &Tensor,
        inject: Option<&Tensor>,
        ordered: bool,
        ordered_prefill_down: bool,
    ) -> Result<Self> {
        let g = norm.geometry;
        let (rank, _) = down.dims2()?;
        if rank == 0 {
            bail!("qwen4 layer: gated residual rank must be positive")
        }
        g.check(down, &[rank, g.channels], "mix-down weight")?;
        g.check(up, &[g.channels, rank], "mix-up weight")?;
        let inject_t = if let Some(weight) = inject {
            g.check(weight, &[g.streams, g.channels], "injection weight")?;
            Some(weight.to_dtype(DType::F32)?.t()?)
        } else {
            None
        };
        Ok(Self {
            norm,
            down: Projection::matmul(down)?,
            prefill_down: (ordered && ordered_prefill_down)
                .then(|| Projection::ordered(down, true))
                .transpose()?,
            up: Projection::ordered(up, ordered)?,
            inject_t,
            gguf_down: None,
        })
    }

    pub(super) fn from_gguf(
        norm: GroupedRmsNorm,
        down_inject: Projection,
        up: Projection,
        rank: usize,
    ) -> Self {
        Self::gguf(norm, down_inject, up, GgufDown::WithInjection(rank))
    }

    pub(super) fn from_gguf_mix_only(
        norm: GroupedRmsNorm,
        down: Projection,
        up: Projection,
    ) -> Self {
        Self::gguf(norm, down, up, GgufDown::MixOnly)
    }

    fn gguf(norm: GroupedRmsNorm, down: Projection, up: Projection, format: GgufDown) -> Self {
        Self {
            norm,
            down,
            prefill_down: None,
            up,
            inject_t: None,
            gguf_down: Some(format),
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        gpu.upload_residual(&mut self.down)?;
        gpu.upload_residual(&mut self.up)
    }

    pub fn mix(&self, residual: &Tensor) -> Result<MixedResidual> {
        #[cfg(feature = "cuda")]
        if let (Projection::CudaResidual(..), Some(GgufDown::WithInjection(rank))) =
            (&self.down, self.gguf_down)
        {
            return self.mix_resident(residual, rank, false);
        }
        self.mix_observed(residual, |_, _| {})
    }

    #[cfg(feature = "cuda")]
    pub(super) fn mix_for_resident_consumer(&self, residual: &Tensor) -> Result<MixedResidual> {
        if let (Projection::CudaResidual(..), Some(GgufDown::WithInjection(rank))) =
            (&self.down, self.gguf_down)
        {
            return self.mix_resident(residual, rank, true);
        }
        self.mix(residual)
    }

    pub(super) fn mix_observed(
        &self,
        residual: &Tensor,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<MixedResidual> {
        let g = self.norm.geometry;
        let rows = residual.dim(0)?;
        let normalized = self.norm.forward(residual)?;
        observe("normalized", &normalized);
        let down = if rows > 1 {
            self.prefill_down.as_ref().unwrap_or(&self.down)
        } else {
            &self.down
        };
        let projection = divide(&down.forward(&normalized)?, g.streams as f64)?;
        observe("low_inject", &projection);
        let (projection, injection) = match self.gguf_down {
            Some(GgufDown::WithInjection(rank)) => {
                let injection = (sigmoid(&projection.narrow(1, rank, g.streams)?)? * 2.0)?;
                (
                    projection.narrow(1, 0, rank)?.contiguous()?,
                    Some(injection),
                )
            }
            Some(GgufDown::MixOnly) => (projection, None),
            None => {
                let injection = self
                    .inject_t
                    .as_ref()
                    .map(|weight| {
                        sigmoid(&divide(&linear(&normalized, weight)?, g.streams as f64)?)? * 2.0
                    })
                    .transpose()?;
                (projection, injection)
            }
        };
        let lowrank = if self.gguf_down.is_some() {
            gguf_silu(&projection)?
        } else {
            silu(&projection)?
        };
        observe("lowrank", &lowrank);
        let gate = sigmoid(&self.up.forward(&lowrank)?)?;
        observe("hc_gate", &gate);
        let weighted = normalized
            .mul(&gate)?
            .reshape((rows, g.streams, g.hidden))?;
        let mixed = if matches!(self.gguf_down, Some(GgufDown::MixOnly)) {
            // The GGUF output mixer uses the unfused, ordered stream sum.
            let mut sum = weighted.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?;
            for stream in 1..g.streams {
                sum = (sum + weighted.narrow(1, stream, 1)?.squeeze(1)?)?;
            }
            (sum * f64::from((g.streams as f32).recip()))?
        } else {
            weighted.to_dtype(DType::F32)?.mean(1)?.to_dtype(g.dtype)?
        };
        Ok(MixedResidual {
            mixed,
            residual: residual.clone(),
            injection,
            geometry: g,
            #[cfg(feature = "cuda")]
            resident: false,
            #[cfg(feature = "cuda")]
            resident_input: None,
        })
    }
}

impl MixedResidual {
    #[cfg(feature = "cuda")]
    pub(super) fn resident_input(&self) -> Option<&candle::cuda::cudarc::driver::CudaSlice<f32>> {
        self.resident_input.as_ref()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_resident_input(
        &mut self,
    ) -> Option<candle::cuda::cudarc::driver::CudaSlice<f32>> {
        self.resident_input.take()
    }

    pub fn injection_weights(&self) -> Option<&Tensor> {
        self.injection.as_ref()
    }

    pub fn combine(&self, block_output: &Tensor) -> Result<Tensor> {
        let Some(injection) = &self.injection else {
            bail!("qwen4 layer: mix-only hyper-connection has no injection weights")
        };
        let rows = self.residual.dim(0)?;
        let g = self.geometry;
        g.check(block_output, &[rows, g.hidden], "residual block output")?;
        #[cfg(feature = "cuda")]
        if self.resident {
            return self.combine_resident(block_output, injection);
        }
        let delta = block_output
            .unsqueeze(1)?
            .broadcast_mul(&injection.unsqueeze(2)?)?;
        self.residual.add(&delta.reshape((rows, g.channels))?)
    }
}

pub(super) fn cpu_zeros(rows: usize, columns: usize, dtype: DType) -> Result<Tensor> {
    rows.checked_mul(columns)
        .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
        .ok_or_else(|| candle::Error::Msg("qwen4 layer: convolution state size overflow".into()))?;
    Tensor::zeros((rows, columns), dtype, &Device::Cpu)
}

#[cfg(all(test, target_os = "windows", target_arch = "x86_64"))]
#[test]
fn gated_head_variance_matches_publisher_with_partial_tile() -> Result<()> {
    use half::bf16;

    let values: Vec<_> = (0..128u32)
        .map(|index| {
            let mixed = index.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            bf16::from_bits(0x3600 + ((mixed >> 12) % 0x600) as u16)
        })
        .collect();
    let grouped = Tensor::from_vec(values, (1, 1, 128), &Device::Cpu)?.to_dtype(DType::F32)?;
    let geometry = Geometry::new(1, 128, DType::BF16)?;
    let variance = grouped_variance(&grouped, geometry, true)?;
    assert_eq!(
        variance
            .flatten_all()?
            .get(0)?
            .to_scalar::<f32>()?
            .to_bits(),
        0x3685_0169
    );
    let fallback = grouped_variance(&grouped, geometry, false)?;
    assert_eq!(
        fallback.to_vec3::<f32>()?,
        grouped.sqr()?.mean_keepdim(2)?.to_vec3::<f32>()?
    );
    Ok(())
}
