//! Packed Qwen4-Exp GGUF text attention with a pooled QSA index.

use super::{
    attention,
    bf16_projection::Projection,
    gguf_split::Parts,
    gguf_weight::{require_weight_budget, Location},
    layer_math::{GatedResidual, Geometry, GroupedRmsNorm},
    qsa,
};
use candle::quantized::{gguf_file::Value, GgmlDType};
use candle::{bail, DType, Device, Error, Result, Tensor};

pub(super) struct Layer {
    mix: GatedResidual,
    attention: attention::Layer,
    max_tokens: usize,
    rotary_width: usize,
    theta_scale: f32,
}

impl Layer {
    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.mix.offload(gpu)?;
        self.attention.offload(gpu)
    }

    pub(super) fn open(
        parts: &mut Parts,
        layer: usize,
        budget: usize,
        max_tokens: usize,
    ) -> Result<Self> {
        let metadata = &parts[0].1.metadata;
        let size = |role| {
            let key = format!("qwen4exp.{role}");
            match metadata.get(&key) {
                Some(Value::U32(value)) if *value > 0 => Ok(*value as usize),
                _ => Err(Error::msg(format!(
                    "qwen4 GGUF QSA: expected positive U32 {key}"
                ))),
            }
        };
        let float = |role| {
            let key = format!("qwen4exp.{role}");
            match metadata.get(&key) {
                Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => Ok(*value),
                _ => Err(Error::msg(format!(
                    "qwen4 GGUF QSA: expected positive F32 {key}"
                ))),
            }
        };
        let array = |role| {
            let key = format!("qwen4exp.{role}");
            match metadata.get(&key) {
                Some(Value::Array(values)) => Ok(values),
                _ => Err(Error::msg(format!("qwen4 GGUF QSA: missing {key}"))),
            }
        };
        let block_count = size("block_count")?;
        let interval = size("full_attention_interval")?;
        let groups = array("attention.compress_ratios")?;
        let group_size = match groups.get(layer) {
            Some(Value::U32(value)) if *value >= 2 => *value as usize,
            Some(Value::I32(value)) if *value >= 2 => *value as usize,
            _ => bail!("qwen4 GGUF QSA: layer {layer} has no pooled index"),
        };
        if groups.len() != block_count || layer >= block_count || layer % interval != interval - 1 {
            bail!("qwen4 GGUF QSA: layer {layer} is outside the indexed attention blocks")
        }
        let head_width = size("attention.key_length")?;
        if head_width != size("attention.value_length")? {
            bail!("qwen4 GGUF QSA: key and value head widths differ")
        }
        let rotary_width = size("rope.dimension_count")?;
        let theta = float("rope.freq_base")?;
        let sections = array("rope.dimension_sections")?;
        let section_sizes: Option<Vec<_>> = sections
            .iter()
            .map(|section| match section {
                Value::I32(value) if *value >= 0 => Some(*value as usize),
                Value::U32(value) => Some(*value as usize),
                _ => None,
            })
            .collect();
        let pairs = rotary_width / 2;
        let text_sections = [pairs.div_ceil(3), (pairs + 1) / 3, pairs / 3, 0];
        if section_sizes.as_deref() != Some(text_sections.as_slice()) || theta <= 1.0 {
            bail!("qwen4 GGUF QSA: invalid text IMRoPE geometry")
        }
        let token_budget = size("attention.indexer.top_k")?;
        if max_tokens == 0
            || max_tokens > size("context_length")?
            || !token_budget.is_multiple_of(group_size)
        {
            bail!("qwen4 GGUF QSA: invalid context or selection budget")
        }
        let config = attention::Config {
            query_heads: size("attention.head_count")?,
            kv_heads: size("attention.head_count_kv")?,
            head_width,
            indexer: qsa::Config {
                hidden: size("embedding_length")?,
                query_heads: size("attention.indexer.head_count")?,
                head_width: size("attention.indexer.key_length")?,
                rotary_width,
                group_size,
                token_budget,
                max_tokens,
                rms_epsilon: f64::from(float("attention.layer_norm_rms_epsilon")?),
            },
        };
        let hidden = config.indexer.hidden;
        let rank = size("hyper_connection.low_rank")?;
        let geometry = Geometry::new(size("hyper_connection.count")?, hidden, DType::F32)?;
        let bad_shape = || Error::msg("qwen4 GGUF QSA: unsupported projection geometry");
        let merged = rank.checked_add(geometry.streams).ok_or_else(bad_shape)?;
        let query_width = config
            .query_heads
            .checked_mul(head_width)
            .ok_or_else(bad_shape)?;
        let query_gate_width = query_width.checked_mul(2).ok_or_else(bad_shape)?;
        let kv_width = config
            .kv_heads
            .checked_mul(head_width)
            .ok_or_else(bad_shape)?;
        let index_width = config.indexer.head_width;
        let index_query_width = config
            .indexer
            .query_heads
            .checked_mul(index_width)
            .ok_or_else(bad_shape)?;
        let locate = |role, dtype, shape: &[usize]| {
            Location::find_for(parts, format!("blk.{layer}.{role}.weight"), dtype, shape)
        };
        let hc_norm = locate("hc_attn_norm", GgmlDType::F32, &[geometry.channels])?;
        let hc_down = locate(
            "hc_attn_down_inject",
            GgmlDType::Q8_0,
            &[merged, geometry.channels],
        )?;
        let hc_up = locate("hc_attn_up", GgmlDType::Q8_0, &[geometry.channels, rank])?;
        let query = locate("attn_q", GgmlDType::Q8_0, &[query_gate_width, hidden])?;
        let key = locate("attn_k", GgmlDType::Q8_0, &[kv_width, hidden])?;
        let value = locate("attn_v", GgmlDType::Q8_0, &[kv_width, hidden])?;
        let output = locate("attn_output", GgmlDType::Q8_0, &[hidden, query_width])?;
        let query_norm = locate("attn_q_norm", GgmlDType::F32, &[head_width])?;
        let key_norm = locate("attn_k_norm", GgmlDType::F32, &[head_width])?;
        let index_query = locate(
            "indexer.q_proj",
            GgmlDType::BF16,
            &[index_query_width, hidden],
        )?;
        let index_key = locate("indexer.k_proj", GgmlDType::BF16, &[index_width, hidden])?;
        let index_query_norm = locate("indexer.q_norm", GgmlDType::F32, &[index_width])?;
        let index_key_norm = locate("indexer.k_norm", GgmlDType::F32, &[index_width])?;
        require_weight_budget(
            &[
                &hc_norm,
                &hc_down,
                &hc_up,
                &query,
                &key,
                &value,
                &output,
                &query_norm,
                &key_norm,
                &index_query,
                &index_key,
                &index_query_norm,
                &index_key_norm,
            ],
            budget,
        )?;
        let mix = GatedResidual::from_gguf(
            GroupedRmsNorm::from_gguf_scale(
                geometry,
                hc_norm.read_f32(parts)?,
                config.indexer.rms_epsilon,
            )?,
            Projection::gguf(hc_down.read_q8(parts)?),
            Projection::gguf(hc_up.read_q8(parts)?),
            rank,
        );
        let indexer = qsa::Indexer::from_gguf(
            config.indexer,
            qsa::Weights {
                query_key: Tensor::cat(
                    &[index_query.read_bf16(parts)?, index_key.read_bf16(parts)?],
                    0,
                )?,
                query_norm: index_query_norm.read_f32(parts)?,
                key_norm: index_key_norm.read_f32(parts)?,
            },
        )?;
        let attention = attention::Layer::from_gguf(
            config,
            attention::GgufWeights {
                query_gate: query.read_projection(parts)?,
                key: key.read_projection(parts)?,
                value: value.read_projection(parts)?,
                output: output.read_projection(parts)?,
                query_norm: query_norm.read_f32(parts)?,
                key_norm: key_norm.read_f32(parts)?,
                indexer,
            },
            parts.kv_pages(max_tokens),
        )?;
        Ok(Self {
            mix,
            attention,
            max_tokens,
            rotary_width,
            theta_scale: theta.powf(-2.0 / rotary_width as f32),
        })
    }

    pub(super) fn start(&self) -> State<'_> {
        State {
            layer: self,
            attention: self.attention.start(),
        }
    }

    fn rotary(&self, position: usize, tokens: usize) -> Result<(Tensor, Tensor)> {
        let end = position
            .checked_add(tokens)
            .filter(|end| *end <= self.max_tokens)
            .ok_or_else(|| Error::msg("qwen4 GGUF QSA: context exceeds its admitted limit"))?;
        if tokens == 0 {
            bail!("qwen4 GGUF QSA: empty chunk")
        }
        let width = self.rotary_width;
        let count = tokens
            .checked_mul(width)
            .ok_or_else(|| Error::msg("qwen4 GGUF QSA: rotary shape overflow"))?;
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        cos.try_reserve_exact(count).map_err(Error::wrap)?;
        sin.try_reserve_exact(count).map_err(Error::wrap)?;
        for pos in position..end {
            // Text repeats the position on the three admitted axes. The reference
            // advances the angle by a rounded FP32 multiplication per pair.
            let mut theta = pos as f32;
            let start = cos.len();
            for _ in 0..width / 2 {
                cos.push(theta.cos());
                sin.push(theta.sin());
                theta *= self.theta_scale;
            }
            cos.extend_from_within(start..);
            sin.extend_from_within(start..);
        }
        let cos = Tensor::from_vec(cos, (tokens, width), &Device::Cpu)?;
        let sin = Tensor::from_vec(sin, (tokens, width), &Device::Cpu)?;
        Ok((cos, sin))
    }
}

#[derive(Clone)]
pub(super) struct State<'a> {
    layer: &'a Layer,
    pub(super) attention: attention::State<'a>,
}

impl State<'_> {
    pub(super) fn forward(&mut self, residual: &Tensor) -> Result<Tensor> {
        self.forward_impl(residual, false, |_, _| Ok(()))
    }

    pub(super) fn forward_with(
        &mut self,
        residual: &Tensor,
        observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.forward_impl(residual, true, observe)
    }

    fn forward_impl(
        &mut self,
        residual: &Tensor,
        _trace_attention: bool,
        mut observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let (cos, sin) = self
            .layer
            .rotary(self.attention.position(), residual.dim(0)?)?;
        #[cfg(feature = "cuda")]
        let gpu = self.attention.resident_gpu();
        #[cfg(feature = "cuda")]
        let mut mixed = if gpu.is_some() {
            self.layer.mix.mix_for_resident_consumer(residual)?
        } else {
            self.layer.mix.mix(residual)?
        };
        #[cfg(not(feature = "cuda"))]
        let mixed = self.layer.mix.mix(residual)?;
        observe("mixed", &mixed.mixed)?;
        let mut staged = self.attention.clone();
        #[cfg(feature = "cuda")]
        let update = if let Some(gpu) = gpu {
            let result = staged.forward_resident(
                &mixed.mixed,
                &cos,
                &sin,
                mixed.resident_input(),
                !_trace_attention,
                &mut observe,
            )?;
            if let Some(input) = mixed.take_resident_input() {
                gpu.recycle_mixed(input)?;
            }
            result
        } else {
            staged.forward_with(&mixed.mixed, &cos, &sin, &mut observe)?
        };
        #[cfg(not(feature = "cuda"))]
        let update = staged.forward_with(&mixed.mixed, &cos, &sin, &mut observe)?;
        observe("projected", &update)?;
        let output = mixed.combine(&update)?;
        self.attention = staged;
        Ok(output)
    }

    pub(super) fn reset(&mut self) {
        self.attention.reset();
    }
}

#[cfg(test)]
#[path = "gguf_qsa_tests.rs"]
mod tests;
