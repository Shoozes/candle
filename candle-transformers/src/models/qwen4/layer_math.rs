//! CPU grouped normalization and gated residuals for Qwen4 hyper-connections.

use candle::{bail, DType, Device, Result, Tensor};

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

/// Per-stream RMSNorm with FP32 variance and the Qwen4 one-plus scale.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    geometry: Geometry,
    scale_f32: Tensor,
    epsilon: f64,
}

impl GroupedRmsNorm {
    pub fn new(streams: usize, hidden: usize, weight: &Tensor, epsilon: f64) -> Result<Self> {
        let geometry = Geometry::new(streams, hidden, weight.dtype())?;
        geometry.check(weight, &[geometry.channels], "grouped norm weight")?;
        if !(epsilon as f32).is_finite() || epsilon as f32 <= 0.0 {
            bail!("qwen4 layer: grouped norm epsilon must be positive and finite in F32")
        }
        let scale_f32 = (weight.to_dtype(DType::F32)? + 1.0)?.reshape((streams, hidden))?;
        Ok(Self {
            geometry,
            scale_f32,
            epsilon,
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
        let variance = grouped.sqr()?.mean_keepdim(2)?;
        let inverse = ((variance + self.epsilon)?.sqrt()?).recip()?;
        let output = grouped
            .broadcast_mul(&inverse)?
            .broadcast_mul(&self.scale_f32)?;
        output.reshape((rows, g.channels))?.to_dtype(g.dtype)
    }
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

pub(super) fn silu(input: &Tensor) -> Result<Tensor> {
    input.to_dtype(DType::F32)?.silu()?.to_dtype(input.dtype())
}

pub(super) fn divide(input: &Tensor, divisor: f64) -> Result<Tensor> {
    (input.to_dtype(DType::F32)? / divisor)?.to_dtype(input.dtype())
}

/// Learned hyper-connection mix and residual injection.
#[derive(Debug)]
pub struct GatedResidual {
    norm: GroupedRmsNorm,
    down_t: Tensor,
    up_t: Tensor,
    inject_t: Option<Tensor>,
}

/// Per-call mix output and state for the matching residual combine.
#[derive(Debug)]
pub struct MixedResidual {
    pub mixed: Tensor,
    residual: Tensor,
    injection: Option<Tensor>,
    geometry: Geometry,
}

impl GatedResidual {
    /// Omit the injection matrix for the final mix-only hyper-connection.
    pub fn new(
        norm: GroupedRmsNorm,
        down: &Tensor,
        up: &Tensor,
        inject: Option<&Tensor>,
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
            down_t: down.to_dtype(DType::F32)?.t()?,
            up_t: up.to_dtype(DType::F32)?.t()?,
            inject_t,
        })
    }

    pub fn mix(&self, residual: &Tensor) -> Result<MixedResidual> {
        let g = self.norm.geometry;
        let rows = residual.dim(0)?;
        let normalized = self.norm.forward(residual)?;
        let lowrank = silu(&divide(
            &linear(&normalized, &self.down_t)?,
            g.streams as f64,
        )?)?;
        let gate = sigmoid(&linear(&lowrank, &self.up_t)?)?;
        let weighted = normalized
            .mul(&gate)?
            .reshape((rows, g.streams, g.hidden))?;
        let mixed = weighted.to_dtype(DType::F32)?.mean(1)?.to_dtype(g.dtype)?;
        let injection = self
            .inject_t
            .as_ref()
            .map(|weight| sigmoid(&divide(&linear(&normalized, weight)?, g.streams as f64)?)? * 2.0)
            .transpose()?;
        Ok(MixedResidual {
            mixed,
            residual: residual.clone(),
            injection,
            geometry: g,
        })
    }
}

impl MixedResidual {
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
