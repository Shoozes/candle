//! Single-sequence CPU PLE projection, gating and causal convolution.

use super::bf16_projection::Projection;
use super::layer_math::{
    cpu_zeros, divide, sigmoid, silu, sum_activations, Geometry, GroupedRmsNorm,
};
use super::{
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
        })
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

impl<'layout, R: BorrowMut<RowReader<'layout>>> State<'_, 'layout, R> {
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

    pub(super) fn stats(&self) -> ReadStats {
        self.reader.borrow().stats()
    }

    pub fn reset(&mut self) -> Result<()> {
        let g = self.layer.geometry;
        let conv = cpu_zeros(self.context, g.channels, g.dtype)?;
        self.hash.reset();
        self.conv = conv;
        Ok(())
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
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        let layer = self.layer;
        let g = layer.geometry;
        let count = tokens.len();
        g.check(hidden, &[count, g.channels], "PLE hidden input")?;
        let (ids, next_hash) = self.hash.preview_chunk(tokens)?;
        let bytes = self.reader.borrow_mut().read_rows(&ids)?;
        let rows: Vec<_> = bytes
            .chunks_exact(2)
            .map(|word| bf16::from_bits(u16::from_le_bytes([word[0], word[1]])))
            .collect();
        let embeddings = Tensor::from_vec(rows, (count, layer.embedding_width), &Device::Cpu)?
            .to_dtype(g.dtype)?;
        observe("embeddings", &embeddings);

        let keys = layer.key.forward(&embeddings)?;
        observe("key", &keys);
        let keys = layer.key_norm.forward(&keys)?;
        observe("key_norm", &keys);
        let query = layer.query_norm.forward(hidden)?;
        observe("query_norm", &query);
        let value = layer.value.forward(&embeddings)?;
        observe("value", &value);

        let products = (keys * query)?.reshape((count, g.streams, g.hidden))?;
        let score = divide(&sum_activations(&products, 2)?, (g.hidden as f64).sqrt())?;
        let signed_root = (score.abs()?.maximum(1e-6f32)?.sqrt()? * score.sign()?)?;
        let gate = sigmoid(&signed_root)?;
        let gated = gate
            .broadcast_mul(&value.unsqueeze(1)?)?
            .reshape((count, g.channels))?;
        observe("gated", &gated);
        let normalized = layer.conv_norm.forward(&gated)?;
        observe("conv_norm", &normalized);

        let context = Tensor::cat(&[&self.conv, &normalized], 0)?;
        let input = context.t()?.unsqueeze(0)?.to_dtype(DType::F32)?;
        let conv = input
            .conv1d(&layer.conv_f32, 0, 1, self.dilation, g.channels)?
            .to_dtype(g.dtype)?;
        let conv = silu(&conv)?.squeeze(0)?.t()?;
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

#[cfg(test)]
#[path = "ple_tests.rs"]
mod tests;
