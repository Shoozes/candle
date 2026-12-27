//! Single-sequence PLE projection, gating and causal convolution.

use super::bf16_projection::{Projection, GGUF_BF16_STEP};
use super::layer_math::{
    cpu_zeros, divide, gguf_silu, sigmoid, silu, sum_activations, Geometry, GroupedRmsNorm,
};
use super::{
    gguf_ple_rows::{self, PackedTable},
    gguf_ple_weights::LoadedWeights,
    ngram,
    ple_rows::{ReadStats, RowReader},
};
use candle::{bail, DType, Device, Result, Tensor};
use half::bf16;
use std::borrow::BorrowMut;

pub struct Weights {
    pub key: Tensor,
    pub value: Tensor,
    pub key_norm: Tensor,
    pub query_norm: Tensor,
    pub conv_norm: Tensor,
    /// PyTorch depthwise order: channel, one input channel, oldest-to-newest tap.
    pub conv: Tensor,
}

#[derive(Debug)]
pub struct Layer {
    geometry: Geometry,
    embedding_width: usize,
    key: Projection,
    value: Projection,
    key_norm: GroupedRmsNorm,
    query_norm: GroupedRmsNorm,
    conv_norm: GroupedRmsNorm,
    conv_f32: Tensor,
    conv_input_dtype: DType,
    gguf_reductions: bool,
    #[cfg(feature = "cuda")]
    gpu: Option<std::sync::Arc<super::gguf_hybrid::Hybrid>>,
    kernel: usize,
}

/// A session owns one bounded reader and independently resettable decoder state.
pub struct State<'layer, 'layout, R = RowReader<'layout>> {
    layer: &'layer Layer,
    reader: R,
    hash: ngram::State<'layout>,
    conv: Tensor,
    context: usize,
    dilation: usize,
}

/// A PLE session reading only the requested rows from an admitted GGUF table.
pub struct PackedState<'layer, 'reader> {
    #[cfg(all(windows, feature = "cuda"))]
    resident: Option<gguf_ple_rows::ResidentRows>,
    inner: State<'layer, 'reader, &'reader mut PackedTable>,
}

#[derive(Clone)]
pub(super) struct Snapshot<'layout> {
    hash: ngram::State<'layout>,
    conv: Tensor,
}

impl Snapshot<'_> {
    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self.hash.history())
            + self.conv.elem_count() * self.conv.dtype().size_in_bytes()
    }

    #[cfg(test)]
    pub(super) fn tensors(&self) -> (&[u32], &Tensor) {
        (self.hash.history(), &self.conv)
    }
}

impl Layer {
    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        if !self.gguf_reductions || self.kernel >= GGUF_BF16_STEP {
            candle::bail!("qwen4 CUDA: expected short GGUF PLE convolution")
        }
        if gpu.options.batched_iq && gpu.options.fused_residual {
            if !matches!(
                (&self.key, &self.value),
                (Projection::GgufBf16(_), Projection::GgufBf16(_))
            ) {
                bail!("qwen4 CUDA: expected BF16 GSQ-RCO PLE projections")
            }
            self.key.offload_dense(&gpu)?;
            self.value.offload_dense(&gpu)?;
        }
        self.gpu = Some(gpu);
        Ok(())
    }

    pub fn new(streams: usize, hidden: usize, epsilon: f64, weights: Weights) -> Result<Self> {
        Self::build(streams, hidden, epsilon, weights, false)
    }

    pub(super) fn new_released(
        streams: usize,
        hidden: usize,
        epsilon: f64,
        weights: Weights,
    ) -> Result<Self> {
        Self::build(streams, hidden, epsilon, weights, true)
    }

    fn build(
        streams: usize,
        hidden: usize,
        epsilon: f64,
        weights: Weights,
        released: bool,
    ) -> Result<Self> {
        let g = Geometry::new(streams, hidden, weights.key.dtype())?;
        let (_, embedding_width) = weights.key.dims2()?;
        let (_, _, kernel) = weights.conv.dims3()?;
        if embedding_width == 0 || kernel == 0 {
            bail!("qwen4 PLE: empty embedding width or convolution kernel")
        }
        g.check(
            &weights.key,
            &[g.channels, embedding_width],
            "PLE key weight",
        )?;
        g.check(
            &weights.value,
            &[g.hidden, embedding_width],
            "PLE value weight",
        )?;
        g.check(
            &weights.conv,
            &[g.channels, 1, kernel],
            "PLE convolution weight",
        )?;
        g.check(&weights.key_norm, &[g.channels], "PLE key norm weight")?;
        g.check(&weights.query_norm, &[g.channels], "PLE query norm weight")?;
        g.check(
            &weights.conv_norm,
            &[g.channels],
            "PLE convolution norm weight",
        )?;

        let projection = |weight| {
            if released && cfg!(all(target_os = "windows", target_arch = "x86_64")) {
                Projection::new(weight, embedding_width)
            } else {
                Projection::matmul(weight)
            }
        };
        Ok(Self {
            geometry: g,
            embedding_width,
            kernel,
            key: projection(&weights.key)?,
            value: projection(&weights.value)?,
            key_norm: GroupedRmsNorm::new(streams, hidden, &weights.key_norm, epsilon)?,
            query_norm: GroupedRmsNorm::new(streams, hidden, &weights.query_norm, epsilon)?,
            conv_norm: GroupedRmsNorm::new(streams, hidden, &weights.conv_norm, epsilon)?,
            conv_f32: weights.conv.to_dtype(DType::F32)?,
            conv_input_dtype: DType::F32,
            gguf_reductions: false,
            #[cfg(feature = "cuda")]
            gpu: None,
        })
    }

    pub(super) fn from_gguf(
        geometry: Geometry,
        embedding_width: usize,
        kernel: usize,
        epsilon: f64,
        weights: LoadedWeights,
    ) -> Result<Self> {
        let norm = |scale| GroupedRmsNorm::from_gguf_scale(geometry, scale, epsilon);
        Ok(Self {
            geometry,
            embedding_width,
            kernel,
            key: weights.key,
            value: weights.value,
            key_norm: norm(weights.key_norm)?,
            query_norm: norm(weights.query_norm)?,
            conv_norm: norm(weights.conv_norm)?,
            conv_f32: weights.conv.reshape((geometry.channels, 1, kernel))?,
            // ggml's BF16-weight dot converts the im2col input to BF16.
            conv_input_dtype: DType::BF16,
            gguf_reductions: true,
            #[cfg(feature = "cuda")]
            gpu: None,
        })
    }

    #[cfg(test)]
    pub(super) fn packed_projections(&self) -> [&candle::quantized::QTensor; 2] {
        fn weight(projection: &Projection) -> &candle::quantized::QTensor {
            match projection {
                Projection::Gguf(candle::quantized::QMatMul::QTensor(tensor)) => tensor.as_ref(),
                _ => panic!("expected a retained Q8_0 projection"),
            }
        }
        [weight(&self.key), weight(&self.value)]
    }

    pub fn start<'layer, 'layout>(
        &'layer self,
        reader: RowReader<'layout>,
    ) -> Result<State<'layer, 'layout>> {
        self.start_with(reader)
    }

    pub(super) fn start_with<'layer, 'layout, R: BorrowMut<RowReader<'layout>>>(
        &'layer self,
        reader: R,
    ) -> Result<State<'layer, 'layout, R>> {
        let layout = reader.borrow().layout();
        self.start_state(layout, reader)
    }

    /// Attach an admitted IQ4_NL or BF16 table to the PLE projection and cache path.
    pub fn start_gguf<'layer, 'reader>(
        &'layer self,
        reader: &'reader mut gguf_ple_rows::RowReader,
    ) -> Result<PackedState<'layer, 'reader>> {
        if u32::try_from(self.kernel).ok() != Some(reader.convolution_kernel()) {
            bail!("qwen4 PLE: GGUF convolution kernel does not match the layer weights")
        }
        let (table, layout) = reader.table_and_layout();
        Ok(PackedState {
            #[cfg(all(windows, feature = "cuda"))]
            resident: matches!(self.key, Projection::CudaDense(_))
                .then(|| gguf_ple_rows::ResidentRows::new(table))
                .transpose()?,
            inner: self.start_state(layout, table)?,
        })
    }

    fn start_state<'layer, 'layout, R>(
        &'layer self,
        layout: &'layout ngram::Layout,
        reader: R,
    ) -> Result<State<'layer, 'layout, R>> {
        if layout.head_count().checked_mul(layout.row_width()) != Some(self.embedding_width) {
            bail!("qwen4 PLE: row layout does not match layer embedding width")
        }
        let dilation = layout.ngram_size();
        let context = (self.kernel - 1)
            .checked_mul(dilation)
            .ok_or_else(|| candle::Error::Msg("qwen4 PLE: convolution context overflow".into()))?;
        Ok(State {
            layer: self,
            hash: layout.new_state()?,
            conv: cpu_zeros(context, self.geometry.channels, self.geometry.dtype)?,
            reader,
            context,
            dilation,
        })
    }
}

impl<'layout, R> State<'_, 'layout, R> {
    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (&[u32], &Tensor) {
        (self.hash.history(), &self.conv)
    }

    pub(super) fn snapshot(&self) -> Snapshot<'layout> {
        Snapshot {
            hash: self.hash.clone(),
            conv: self.conv.clone(),
        }
    }

    pub(super) fn restore(&mut self, snapshot: Snapshot<'layout>) {
        self.hash = snapshot.hash;
        self.conv = snapshot.conv;
    }

    pub fn reset(&mut self) -> Result<()> {
        let g = self.layer.geometry;
        let conv = cpu_zeros(self.context, g.channels, g.dtype)?;
        self.hash.reset();
        self.conv = conv;
        Ok(())
    }

    fn forward_rows(
        &mut self,
        tokens: &[u32],
        hidden: &Tensor,
        read: impl FnOnce(&mut R, &ngram::Layout, &[u64], (usize, usize)) -> Result<Tensor>,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        let layer = self.layer;
        let g = layer.geometry;
        let count = tokens.len();
        g.check(hidden, &[count, g.channels], "PLE hidden input")?;
        #[cfg(feature = "cuda")]
        let (ids, next_hash) = match &layer.gpu {
            Some(gpu) => self.hash.preview_cuda(tokens, gpu)?,
            None => self.hash.preview_chunk(tokens)?,
        };
        #[cfg(not(feature = "cuda"))]
        let (ids, next_hash) = self.hash.preview_chunk(tokens)?;
        let embeddings = read(
            &mut self.reader,
            self.hash.layout(),
            &ids,
            (count, layer.embedding_width),
        )?
        .to_dtype(g.dtype)?;
        observe("embeddings", &embeddings);

        let normalize = |norm: &GroupedRmsNorm, input: &Tensor| {
            #[cfg(feature = "cuda")]
            if layer
                .gpu
                .as_ref()
                .is_some_and(|gpu| gpu.options.batched_iq && gpu.options.fused_residual)
            {
                return norm.forward_resident_cpu(input);
            }
            norm.forward(input)
        };
        #[cfg(feature = "cuda")]
        let (keys, value) = match (&layer.key, &layer.value) {
            (Projection::CudaDense(k), Projection::CudaDense(v)) => {
                let (keys, value) = k.ple_pair(v, &embeddings)?;
                (keys, Some(value))
            }
            (Projection::CudaDense(..), _) | (_, Projection::CudaDense(..)) => {
                bail!("qwen4 CUDA: incompatible PLE projection placement")
            }
            _ => (layer.key.forward(&embeddings)?, None),
        };
        #[cfg(not(feature = "cuda"))]
        let (keys, value) = (layer.key.forward(&embeddings)?, None);
        observe("key", &keys);
        let keys = normalize(&layer.key_norm, &keys)?;
        observe("key_norm", &keys);
        let query = normalize(&layer.query_norm, hidden)?;
        observe("query_norm", &query);
        let value = match value {
            Some(value) => value,
            None => layer.value.forward(&embeddings)?,
        };
        observe("value", &value);

        let products = (keys * query)?.reshape((count, g.streams, g.hidden))?;
        let score = if layer.gguf_reductions {
            // ggml sum_rows accumulates the FP32 products in F64 and scales the F32 result.
            (products
                .to_dtype(DType::F64)?
                .sum_keepdim(2)?
                .to_dtype(DType::F32)?
                * f64::from((g.hidden as f32).sqrt().recip()))?
        } else {
            divide(&sum_activations(&products, 2)?, (g.hidden as f64).sqrt())?
        };
        let signed_root = (score.abs()?.maximum(1e-6f32)?.sqrt()? * score.sign()?)?;
        let gate = sigmoid(&signed_root)?;
        let gated = gate
            .broadcast_mul(&value.unsqueeze(1)?)?
            .reshape((count, g.channels))?;
        observe("gated", &gated);
        let normalized = normalize(&layer.conv_norm, &gated)?;
        observe("conv_norm", &normalized);

        let context = Tensor::cat(&[&self.conv, &normalized], 0)?;
        let input = context
            .t()?
            .unsqueeze(0)?
            .to_dtype(layer.conv_input_dtype)?;
        let conv = if layer.gguf_reductions && layer.kernel < GGUF_BF16_STEP {
            let cpu = || {
                gguf_short_conv(
                    &input.to_dtype(DType::F32)?,
                    &layer.conv_f32,
                    self.context,
                    self.dilation,
                )
            };
            #[cfg(feature = "cuda")]
            let result = match &layer.gpu {
                Some(gpu) if gpu.options.batched_iq => {
                    gpu.conv(&input, &layer.conv_f32, self.context, self.dilation)
                }
                Some(gpu) => gpu.conv(
                    &input.to_dtype(DType::F32)?,
                    &layer.conv_f32,
                    self.context,
                    self.dilation,
                ),
                None => cpu(),
            };
            #[cfg(not(feature = "cuda"))]
            let result = cpu();
            result?
        } else {
            input
                .to_dtype(DType::F32)?
                .conv1d(&layer.conv_f32, 0, 1, self.dilation, g.channels)?
        }
        .to_dtype(g.dtype)?;
        let conv = if layer.gguf_reductions {
            gguf_silu(&conv.squeeze(0)?.t()?)?
        } else {
            silu(&conv)?.squeeze(0)?.t()?
        };
        observe("conv", &conv);
        let output = (gated + conv)?;
        // Materialize only the inference tail with no dependency on the chunk.
        let next_conv = context
            .narrow(0, count, self.context)?
            .detach()
            .force_contiguous()?;
        self.hash = next_hash;
        self.conv = next_conv;
        Ok(output)
    }
}

pub(super) fn gguf_short_conv(
    input: &Tensor,
    weights: &Tensor,
    history: usize,
    dilation: usize,
) -> Result<Tensor> {
    // The short ggml BF16 dot accumulates FP32 products in FP64 before rounding.
    let samples = input.squeeze(0)?.t()?.to_vec2::<f32>()?;
    let taps = weights.squeeze(1)?.to_vec2::<f32>()?;
    let values = samples
        .windows(history + 1)
        .flat_map(|window| {
            taps.iter().enumerate().map(move |(channel, taps)| {
                window
                    .iter()
                    .step_by(dilation)
                    .zip(taps)
                    .map(|(row, tap)| f64::from(row[channel] * tap))
                    .sum::<f64>() as f32
            })
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (samples.len() - history, taps.len()), &Device::Cpu)?
        .t()?
        .unsqueeze(0)
}

impl<'layout, R: BorrowMut<RowReader<'layout>>> State<'_, 'layout, R> {
    pub(super) fn stats(&self) -> ReadStats {
        self.reader.borrow().stats()
    }

    /// Return the PLE delta for an unpadded CPU sequence chunk. Both state
    /// updates are staged until the complete chunk has succeeded.
    pub fn forward(&mut self, tokens: &[u32], hidden: &Tensor) -> Result<Tensor> {
        self.forward_with(tokens, hidden, |_, _| {})
    }

    fn forward_with(
        &mut self,
        tokens: &[u32],
        hidden: &Tensor,
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_rows(
            tokens,
            hidden,
            |reader, _, ids, shape| {
                let bytes = reader.borrow_mut().read_rows(ids)?;
                let rows: Vec<_> = bytes
                    .chunks_exact(2)
                    .map(|word| bf16::from_bits(u16::from_le_bytes([word[0], word[1]])))
                    .collect();
                Tensor::from_vec(rows, shape, &Device::Cpu)
            },
            observe,
        )
    }
}

impl<'reader> PackedState<'_, 'reader> {
    pub(super) fn snapshot(&self) -> Snapshot<'reader> {
        self.inner.snapshot()
    }

    pub(super) fn restore(&mut self, state: &Snapshot<'reader>) {
        self.inner.restore(state.clone());
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (&[u32], &Tensor) {
        self.inner.cache_tensors()
    }

    /// Return the PLE delta and commit state only after the complete chunk succeeds.
    pub fn forward(&mut self, tokens: &[u32], hidden: &Tensor) -> Result<Tensor> {
        self.forward_with(tokens, hidden, |_, _| {})
    }

    pub(super) fn forward_with(
        &mut self,
        tokens: &[u32],
        hidden: &Tensor,
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        self.inner.forward_rows(
            tokens,
            hidden,
            |table, layout, ids, shape| {
                #[cfg(all(windows, feature = "cuda"))]
                if let Some(reader) = &mut self.resident {
                    return Tensor::from_vec(reader.read(layout, ids)?, shape, &Device::Cpu);
                }
                let rows = table.read_rows(layout, ids)?;
                Tensor::from_vec(rows, shape, &Device::Cpu)
            },
            observe,
        )
    }

    pub(super) fn add_through<T>(
        &mut self,
        tokens: &[u32],
        hidden: &Tensor,
        next: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        let prior = self.inner.snapshot();
        let delta = self.forward(tokens, hidden)?;
        let output = (hidden + delta).and_then(next);
        if output.is_err() {
            self.inner.restore(prior);
        }
        output
    }

    pub fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }
}

#[cfg(test)]
#[path = "ple_tests.rs"]
mod tests;
