//! Released Qwen4-Exp GGUF token rows and reusable recurrent attention.

use super::{
    bf16_projection::Projection,
    gdn,
    gguf_split::{self, Parts},
    gguf_weight::{require_weight_budget, Location},
    layer_math::{GatedResidual, Geometry, GroupedRmsNorm},
};
use candle::quantized::{gguf_file::Value, GgmlDType};
use candle::{bail, DType, Error, Result, Tensor};
use std::path::PathBuf;

/// One CPU mixer, with on-demand Q8_0 reads from its admitted token table.
pub struct LayerZero {
    parts: Parts,
    embedding: Location,
    attention: Recurrent,
    max_tokens: usize,
}

impl LayerZero {
    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.attention.offload(gpu)
    }

    /// Admit the released split layout. File authentication is supplied by the caller.
    pub fn open(paths: &[PathBuf], max_weight_bytes: usize, max_tokens: usize) -> Result<Self> {
        if max_tokens == 0 {
            bail!("qwen4 GGUF GDN: token limit must be positive")
        }
        let (parts, _) = gguf_split::open(paths)?;
        Self::from_split(parts, max_weight_bytes, max_tokens)
    }

    pub(super) fn from_split(
        mut parts: Parts,
        max_weight_bytes: usize,
        max_tokens: usize,
    ) -> Result<Self> {
        let attention = Recurrent::open(&mut parts, 0, max_weight_bytes)?;
        let metadata = &parts[0].1.metadata;
        let vocab = match metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array(values)) if !values.is_empty() => values.len(),
            _ => bail!("qwen4 GGUF GDN: missing tokenizer vocabulary"),
        };
        let embedding = Location::find_for(
            &parts,
            "token_embd.weight".into(),
            GgmlDType::Q8_0,
            &[vocab, attention.hidden],
        )?;
        Ok(Self {
            parts,
            embedding,
            attention,
            max_tokens,
        })
    }

    /// Resident packed bytes for the merged QKV/gate and output projections.
    pub fn packed_projection_bytes(&self) -> usize {
        self.attention.packed_projection_bytes
    }

    /// Decode only the requested token rows in order. The table remains on disk.
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Tensor> {
        embed(&mut self.parts, &self.embedding, self.max_tokens, tokens)
    }

    /// Start the first attention block, including the token table and residual mix.
    pub fn start(&mut self) -> Result<State<'_>> {
        Ok(State {
            parts: &mut self.parts,
            embedding: &self.embedding,
            attention: self.attention.start()?,
            streams: self.attention.streams,
            max_tokens: self.max_tokens,
        })
    }

    pub(super) fn borrow_split(&mut self) -> &mut Parts {
        &mut self.parts
    }
}

/// Single-sequence CPU state through layer 0's attention residual.
pub struct State<'a> {
    parts: &'a mut Parts,
    embedding: &'a Location,
    attention: RecurrentState<'a>,
    streams: usize,
    max_tokens: usize,
}

impl<'a> State<'a> {
    pub(super) fn snapshot(&self) -> RecurrentState<'a> {
        self.attention.clone()
    }

    pub(super) fn restore(&mut self, state: &RecurrentState<'a>) {
        self.attention.clone_from(state);
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (&Tensor, &Tensor) {
        self.attention.cache_tensors()
    }

    /// Return the wide residual with the causal mixer contribution applied.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.forward_through(tokens, |_, residual| Ok(residual))
    }

    pub(super) fn forward_through<T>(
        &mut self,
        tokens: &[u32],
        next: impl FnOnce(&mut Parts, Tensor) -> Result<T>,
    ) -> Result<T> {
        let embedding = embed(self.parts, self.embedding, self.max_tokens, tokens)?;
        let (rows, width) = embedding.dims2()?;
        let residual = embedding
            .unsqueeze(1)?
            .broadcast_as((rows, self.streams, width))?
            .reshape((rows, ()))?;
        let mut staged = self.attention.clone();
        let output = next(self.parts, staged.forward(&residual)?)?;
        self.attention = staged;
        Ok(output)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_through(|| Ok(()))
    }

    pub(super) fn reset_through(&mut self, next: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut staged = self.attention.clone();
        staged.reset()?;
        next()?;
        self.attention = staged;
        Ok(())
    }
}

pub(super) struct Recurrent {
    attention: GatedResidual,
    mixer: gdn::Layer,
    hidden: usize,
    streams: usize,
    packed_projection_bytes: usize,
}

impl Recurrent {
    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.attention.offload(gpu)?;
        self.mixer.offload(gpu)
    }

    pub(super) fn open(parts: &mut Parts, layer: usize, max_weight_bytes: usize) -> Result<Self> {
        let metadata = &parts[0].1.metadata;
        let dim = |role| {
            let key = format!("qwen4exp.{role}");
            match metadata.get(&key) {
                Some(Value::U32(n)) if *n > 0 => usize::try_from(*n).map_err(Error::wrap),
                _ => Err(Error::msg(format!(
                    "qwen4 GGUF GDN: expected positive U32 {key}"
                ))),
            }
        };
        let hidden = dim("embedding_length")?;
        let width = dim("ssm.state_size")?;
        let key_heads = dim("ssm.group_count")?;
        let value_heads = dim("ssm.time_step_rank")?;
        let kernel = dim("ssm.conv_kernel")?;
        let streams = dim("hyper_connection.count")?;
        let rank = dim("hyper_connection.low_rank")?;
        let epsilon = match metadata.get("qwen4exp.attention.layer_norm_rms_epsilon") {
            Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => *value,
            _ => bail!("qwen4 GGUF GDN: expected positive F32 RMS epsilon"),
        };
        let bad_dimensions = || Error::msg("qwen4 GGUF GDN: inconsistent or overflowing geometry");
        let value_features = value_heads.checked_mul(width).ok_or_else(bad_dimensions)?;
        let merged_gate = key_heads
            .checked_add(value_heads)
            .and_then(|heads| heads.checked_mul(2))
            .and_then(|heads| heads.checked_mul(width))
            .ok_or_else(bad_dimensions)?;
        let conv_features = merged_gate - value_features;
        let merged_decay = value_heads.checked_mul(2).ok_or_else(bad_dimensions)?;
        let merged_attention = rank.checked_add(streams).ok_or_else(bad_dimensions)?;
        let geometry = Geometry::new(streams, hidden, DType::F32)?;
        let interval = dim("full_attention_interval")?;
        if layer >= dim("block_count")? || layer % interval == interval - 1 {
            bail!("qwen4 GGUF GDN: layer {layer} is outside the recurrent text blocks")
        }
        if !value_heads.is_multiple_of(key_heads)
            || value_features != dim("ssm.inner_size")?
            || streams < 2
            || kernel < 2
            || value_features
                .checked_mul(width)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .is_none()
        {
            return Err(bad_dimensions());
        }
        let locate = |role, dtype, shape: &[usize]| {
            Location::find_for(parts, format!("blk.{layer}.{role}"), dtype, shape)
        };
        let qkv_gate = locate(
            "attn_qkv_gate.weight",
            GgmlDType::Q8_0,
            &[merged_gate, hidden],
        )?;
        let beta_alpha = locate(
            "ssm_beta_alpha.weight",
            GgmlDType::BF16,
            &[merged_decay, hidden],
        )?;
        let conv = locate(
            "ssm_conv1d.weight",
            GgmlDType::F32,
            &[conv_features, kernel],
        )?;
        let negative_a = locate("ssm_a", GgmlDType::F32, &[value_heads])?;
        let dt_bias = locate("ssm_dt.bias", GgmlDType::F32, &[value_heads])?;
        let norm = locate("ssm_norm.weight", GgmlDType::F32, &[width])?;
        let out = locate("ssm_out.weight", GgmlDType::Q8_0, &[hidden, value_features])?;
        let attention_norm = locate("hc_attn_norm.weight", GgmlDType::F32, &[geometry.channels])?;
        let attention_down = locate(
            "hc_attn_down_inject.weight",
            GgmlDType::Q8_0,
            &[merged_attention, geometry.channels],
        )?;
        let attention_up = locate(
            "hc_attn_up.weight",
            GgmlDType::Q8_0,
            &[geometry.channels, rank],
        )?;
        require_weight_budget(
            &[
                &qkv_gate,
                &beta_alpha,
                &conv,
                &negative_a,
                &dt_bias,
                &norm,
                &out,
                &attention_norm,
                &attention_down,
                &attention_up,
            ],
            max_weight_bytes,
        )?;
        let attention = GatedResidual::from_gguf(
            GroupedRmsNorm::from_gguf_scale(
                geometry,
                attention_norm.read_f32(parts)?,
                f64::from(epsilon),
            )?,
            Projection::gguf(attention_down.read_q8(parts)?),
            Projection::gguf(attention_up.read_q8(parts)?),
            rank,
        );
        let qkv_gate = qkv_gate.read_packed(parts)?;
        let out = out.read_packed(parts)?;
        let packed_projection_bytes =
            qkv_gate.storage_size_in_bytes() + out.storage_size_in_bytes();
        let mixer = gdn::Layer::from_gguf(
            gdn::Config {
                hidden,
                key_heads,
                value_heads,
                key_width: width,
                value_width: width,
                conv_kernel: kernel,
                rms_epsilon: epsilon,
                output_gate: gdn::OutputGate::Sigmoid,
            },
            gdn::GgufWeights {
                qkv_gate,
                beta_alpha: beta_alpha.read_bf16(parts)?,
                conv: conv.read_f32(parts)?,
                negative_a: negative_a.read_f32(parts)?,
                dt_bias: dt_bias.read_f32(parts)?,
                norm: norm.read_f32(parts)?,
                out,
            },
        )?;
        Ok(Self {
            attention,
            mixer,
            hidden,
            streams,
            packed_projection_bytes,
        })
    }

    pub(super) fn start(&self) -> Result<RecurrentState<'_>> {
        Ok(RecurrentState {
            attention: &self.attention,
            mixer: self.mixer.start()?,
        })
    }
}

#[derive(Clone)]
pub(super) struct RecurrentState<'a> {
    attention: &'a GatedResidual,
    mixer: gdn::State<'a>,
}

impl RecurrentState<'_> {
    pub(super) fn forward(&mut self, residual: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = self.mixer.resident_gpu() {
            let mut mixed = self.attention.mix_for_resident_consumer(residual)?;
            let update = self
                .mixer
                .forward_resident(&mixed.mixed, mixed.resident_input())?;
            if let Some(input) = mixed.take_resident_input() {
                gpu.recycle_mixed(input)?;
            }
            return mixed.combine(&update);
        }
        let mixed = self.attention.mix(residual)?;
        let update = self.mixer.forward(&mixed.mixed)?;
        mixed.combine(&update)
    }

    pub(super) fn reset(&mut self) -> Result<()> {
        self.mixer.reset()
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (&Tensor, &Tensor) {
        self.mixer.cache_tensors()
    }
}

fn embed(parts: &mut Parts, embedding: &Location, limit: usize, tokens: &[u32]) -> Result<Tensor> {
    if tokens.len() > limit {
        bail!("qwen4 GGUF: token embedding request exceeds the configured limit")
    }
    embedding.embedding(parts, tokens)
}

#[cfg(test)]
#[path = "gguf_gdn_tests.rs"]
mod tests;
