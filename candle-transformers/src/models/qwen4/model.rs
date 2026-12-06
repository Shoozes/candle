//! Weight and session ownership for the bounded Qwen4 CPU text profile.

use super::config::{Config, LayerKind};
use super::layer_math::{check_cpu_tensor, linear, GatedResidual, GroupedRmsNorm};
use super::{attention, gdn, moe, ngram, ple, ple_rows, q8, qsa};
use candle::{bail, safetensors, DType, Device, Error, Result, Tensor};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_CHECKPOINT_BYTES: u64 = 16 * 1024 * 1024;
pub const PLE_SHARD_PREFIX: &str = "layers.1.ple.ple_embedding.ngram_embedding.";

pub(super) fn require_finite(tensor: &Tensor, name: &str) -> Result<()> {
    const CHECK_CHUNK: usize = 1024 * 1024;
    let values = tensor.flatten_all()?;
    for start in (0..values.elem_count()).step_by(CHECK_CHUNK) {
        let len = (values.elem_count() - start).min(CHECK_CHUNK);
        let chunk = values
            .narrow(0, start, len)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if chunk.iter().any(|value| !value.is_finite()) {
            bail!("qwen4 CPU text: non-finite {name}")
        }
    }
    Ok(())
}

enum Branch {
    Gdn(Box<gdn::Layer>),
    Indexed(Box<attention::Layer>),
}

struct Decoder {
    attention: Branch,
    attention_mix: GatedResidual,
    experts: moe::Block,
    expert_mix: GatedResidual,
}

#[derive(Clone)]
enum Cache<'a> {
    Gdn(gdn::State<'a>),
    Indexed(attention::State<'a>),
}

struct Weights(HashMap<String, Tensor>);

impl Weights {
    fn take(&mut self, prefix: &str, name: &str) -> Result<Tensor> {
        let key = format!("{prefix}{name}");
        let tensor = self
            .0
            .remove(&key)
            .ok_or_else(|| Error::Msg(format!("qwen4 tiny text: missing tensor {key}")))?;
        require_finite(&tensor, &key)?;
        Ok(tensor)
    }

    fn mix<L>(
        &mut self,
        c: &Config<L>,
        prefix: &str,
        combine: bool,
        released: bool,
        ordered_prefill_down: bool,
    ) -> Result<GatedResidual> {
        let norm = self.take(prefix, "hc_norm.weight")?;
        let down = self.take(prefix, "input_mix_weight_down.weight")?;
        let up = self.take(prefix, "input_mix_weight_up.weight")?;
        check_cpu_tensor(
            &down,
            &[c.hc_lowrank, c.hc_count * c.hidden_size],
            norm.dtype(),
            "Qwen4 mix rank",
        )?;
        let inject = combine
            .then(|| self.take(prefix, "block_inject_weight.weight"))
            .transpose()?;
        let norm = GroupedRmsNorm::new(c.hc_count, c.hidden_size, &norm, c.rms_norm_eps)?;
        if released {
            GatedResidual::new_released(norm, &down, &up, inject.as_ref(), ordered_prefill_down)
        } else {
            GatedResidual::new(norm, &down, &up, inject.as_ref())
        }
    }

    fn gdn<L>(&mut self, prefix: &str, c: &Config<L>, released: bool) -> Result<gdn::Layer> {
        let weights = gdn::Weights {
            qkv: self.take(prefix, "in_proj_qkv.weight")?,
            z: self.take(prefix, "in_proj_z.weight")?,
            beta: self.take(prefix, "in_proj_b.weight")?,
            alpha: self.take(prefix, "in_proj_a.weight")?,
            conv: self.take(prefix, "conv1d.weight")?,
            a_log: self.take(prefix, "A_log")?,
            dt_bias: self.take(prefix, "dt_bias")?,
            norm: self.take(prefix, "norm.weight")?,
            out: self.take(prefix, "out_proj.weight")?,
        };
        if released {
            gdn::Layer::new_released(c.gdn(), weights)
        } else {
            gdn::Layer::new(c.gdn(), weights)
        }
    }

    fn selected<L>(
        &mut self,
        prefix: &str,
        c: &Config<L>,
        released_bf16: bool,
        ordered_input: bool,
    ) -> Result<attention::Layer> {
        let weights = attention::Weights {
            query_gate: self.take(prefix, "q_proj.weight")?,
            key: self.take(prefix, "k_proj.weight")?,
            value: self.take(prefix, "v_proj.weight")?,
            output: self.take(prefix, "o_proj.weight")?,
            query_norm: self.take(prefix, "q_norm.weight")?,
            key_norm: self.take(prefix, "k_norm.weight")?,
            indexer: qsa::Weights {
                query_key: self.take(prefix, "indexer.index_qk_proj.weight")?,
                query_norm: self.take(prefix, "indexer.q_layernorm.weight")?,
                key_norm: self.take(prefix, "indexer.k_layernorm.weight")?,
            },
        };
        if released_bf16 {
            attention::Layer::new_released(c.attention(), weights, ordered_input)
        } else {
            attention::Layer::new(c.attention(), weights)
        }
    }

    fn expert_weights<D>(
        &mut self,
        prefix: &str,
        c: &Config,
        router: Tensor,
        shared_down: D,
    ) -> Result<moe::Weights<D>> {
        let gate_up = self.take(prefix, "experts.gate_up_proj")?;
        let shared_gate = self.take(prefix, "shared_expert.gate_proj.weight")?;
        let dtype = router.dtype();
        check_cpu_tensor(
            &router,
            &[c.num_experts, c.hidden_size],
            dtype,
            "Qwen4 expert router",
        )?;
        check_cpu_tensor(
            &gate_up,
            &[c.num_experts, c.moe_intermediate_size * 2, c.hidden_size],
            dtype,
            "Qwen4 fused expert projection",
        )?;
        check_cpu_tensor(
            &shared_gate,
            &[c.shared_expert_intermediate_size, c.hidden_size],
            dtype,
            "Qwen4 shared gate",
        )?;
        Ok(moe::Weights {
            router,
            expert_gate_up: gate_up,
            expert_down: self.take(prefix, "experts.down_proj")?,
            shared_gate,
            shared_up: self.take(prefix, "shared_expert.up_proj.weight")?,
            shared_down,
            shared_router: self.take(prefix, "shared_expert_gate.weight")?,
        })
    }

    fn ple<L>(&mut self, prefix: &str, c: &Config<L>, released: bool) -> Result<ple::Layer> {
        let conv = self.take(prefix, "conv1d.weight")?;
        check_cpu_tensor(
            &conv,
            &[c.hc_count * c.hidden_size, 1, c.ple_conv_kernel_size],
            conv.dtype(),
            "Qwen4 PLE convolution",
        )?;
        let weights = ple::Weights {
            key: self.take(prefix, "key_proj.weight")?,
            value: self.take(prefix, "value_proj.weight")?,
            key_norm: self.take(prefix, "norm_key.weight")?,
            query_norm: self.take(prefix, "norm_query.weight")?,
            conv_norm: self.take(prefix, "norm_conv.weight")?,
            conv,
        };
        if released {
            ple::Layer::new_released(c.hc_count, c.hidden_size, c.rms_norm_eps, weights)
        } else {
            ple::Layer::new(c.hc_count, c.hidden_size, c.rms_norm_eps, weights)
        }
    }
}

pub struct Model {
    config: Config,
    dtype: DType,
    embed: Tensor,
    layers: Vec<Decoder>,
    ple: ple::Layer,
    layout: ngram::Layout,
    mixer: GatedResidual,
    logits: Tensor,
    inverse_frequency: Vec<f32>,
}

pub struct Session<'a> {
    model: &'a Model,
    caches: Vec<Cache<'a>>,
    ple: ple::State<'a, 'a>,
    position: usize,
}

impl Model {
    /// Load one bounded synthetic Safetensors checkpoint. The independently
    /// admitted BF16 PLE shard is supplied when starting a session.
    pub fn load(config: Config, path: &Path) -> Result<Self> {
        Self::load_impl(config, path, None)
    }

    /// Load the bounded BF16 checkpoint with one packed shared down projection.
    /// The selected layer's router and down weight come from the admitted slice.
    pub fn load_with_q8_shared(config: Config, path: &Path, slice: &q8::CpuSlice) -> Result<Self> {
        Self::load_impl(config, path, Some(slice))
    }

    fn load_impl(config: Config, path: &Path, packed: Option<&q8::CpuSlice>) -> Result<Self> {
        config.validate()?;
        let layout = config.ple_layout()?;
        if let Some(slice) = packed {
            let (layer, ple_layer) = slice.placement();
            if layer >= config.layer_types.len() || config.ple_layer_ids[0] - 1 != ple_layer {
                bail!(
                    "qwen4 tiny text: packed slice has incompatible expert or PLE layer placement"
                )
            }
            for (tensor, expected, name) in [
                (&slice.multipliers, &config.ple.multipliers, "multipliers"),
                (
                    &slice.head_offsets,
                    &config.ple.head_offsets,
                    "head offsets",
                ),
                (
                    &slice.head_vocab_sizes,
                    &config.ple.head_vocab_sizes,
                    "head vocabulary sizes",
                ),
            ] {
                let retained = tensor.to_vec1::<i64>()?;
                if retained.len() != expected.len()
                    || retained
                        .into_iter()
                        .zip(expected)
                        .any(|(a, &b)| u64::try_from(a).ok() != Some(b))
                {
                    bail!("qwen4 tiny text: packed slice PLE {name} differ from the model config")
                }
            }
        }
        let file = std::fs::File::open(path).map_err(Error::wrap)?;
        let mut raw = Vec::new();
        file.take(MAX_CHECKPOINT_BYTES + 1)
            .read_to_end(&mut raw)
            .map_err(Error::wrap)?;
        if raw.len() as u64 > MAX_CHECKPOINT_BYTES {
            bail!("qwen4 tiny text: checkpoint exceeds the synthetic weight byte limit")
        }
        let mut weights = Weights(safetensors::load_buffer(&raw, &Device::Cpu)?);
        let embed = weights.take("", "embed_tokens.weight")?;
        let dtype = embed.dtype();
        if packed.is_some() && dtype != DType::BF16 {
            bail!("qwen4 tiny text: packed shared down requires a BF16 checkpoint")
        }
        if !matches!(dtype, DType::F32 | DType::BF16)
            || weights.0.values().any(|weight| weight.dtype() != dtype)
        {
            bail!("qwen4 tiny text: weights must share an FP32 or BF16 dtype")
        }
        check_cpu_tensor(
            &embed,
            &[config.vocab_size as usize, config.hidden_size],
            dtype,
            "Qwen4 token embedding",
        )?;
        let logits = weights.take("", "lm_head.weight")?;
        check_cpu_tensor(&logits, embed.dims(), dtype, "Qwen4 LM head")?;
        let logits = logits.to_dtype(DType::F32)?.t()?;
        let mut layers = Vec::with_capacity(config.layer_types.len());
        for (index, kind) in config.layer_types.iter().enumerate() {
            let prefix = format!("layers.{index}.");
            let attention = match kind {
                LayerKind::LinearAttention => Branch::Gdn(Box::new(weights.gdn(
                    &format!("{prefix}linear_attn."),
                    &config,
                    false,
                )?)),
                LayerKind::IndexedAttention => Branch::Indexed(Box::new(weights.selected(
                    &format!("{prefix}self_attn."),
                    &config,
                    false,
                    false,
                )?)),
            };
            let mlp = format!("{prefix}mlp.");
            let (top_k, renormalize) = (config.num_experts_per_tok, config.norm_topk_prob);
            let experts = if let Some(slice) = packed.filter(|slice| slice.placement().0 == index) {
                let params = weights.expert_weights(&mlp, &config, slice.router.clone(), slice)?;
                moe::Block::new_q8(params, top_k, renormalize)?
            } else {
                let router = weights.take(&mlp, "gate.weight")?;
                let down = weights.take(&mlp, "shared_expert.down_proj.weight")?;
                let params = weights.expert_weights(&mlp, &config, router, down)?;
                moe::Block::new(params, top_k, renormalize)?
            };
            layers.push(Decoder {
                attention,
                attention_mix: weights.mix(
                    &config,
                    &format!("{prefix}attn_hyper_connection."),
                    true,
                    false,
                    false,
                )?,
                experts,
                expert_mix: weights.mix(
                    &config,
                    &format!("{prefix}mlp_hyper_connection."),
                    true,
                    false,
                    false,
                )?,
            });
        }
        let ple = weights.ple("layers.1.ple.", &config, false)?;
        let mixer = weights.mix(&config, "hyper_connection_mixer.", false, false, false)?;
        if let Some(name) = weights.0.keys().min() {
            bail!("qwen4 tiny text: unexpected tensor {name}")
        }
        let inverse_frequency = (0..config.rotary_width)
            .step_by(2)
            .map(|lane| {
                (config.rope_theta as f32)
                    .powf(lane as f32 / config.rotary_width as f32)
                    .recip()
            })
            .collect();
        Ok(Self {
            config,
            dtype,
            embed,
            layers,
            ple,
            layout,
            mixer,
            logits,
            inverse_frequency,
        })
    }

    fn caches(&self) -> Result<Vec<Cache<'_>>> {
        self.layers
            .iter()
            .map(|layer| match &layer.attention {
                Branch::Gdn(branch) => Ok(Cache::Gdn(branch.start()?)),
                Branch::Indexed(branch) => Ok(Cache::Indexed(branch.start())),
            })
            .collect()
    }

    pub fn start<'a>(&'a self, shard: &Path, limits: ple_rows::Limits) -> Result<Session<'a>> {
        let reader = ple_rows::RowReader::open(
            &self.layout,
            PLE_SHARD_PREFIX,
            &[PathBuf::from(shard)],
            limits,
        )?;
        Ok(Session {
            model: self,
            caches: self.caches()?,
            ple: self.ple.start(reader)?,
            position: 0,
        })
    }

    fn rope(&self, begin: usize, len: usize) -> Result<(Tensor, Tensor)> {
        let shape = (len, self.config.rotary_width);
        let mut cos = Vec::with_capacity(shape.0 * shape.1);
        let mut sin = Vec::with_capacity(shape.0 * shape.1);
        for pos in begin..begin + len {
            for &inv in self.inverse_frequency.iter().chain(&self.inverse_frequency) {
                let angle = pos as f32 * inv;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let tensor = |values| Tensor::from_vec(values, shape, &Device::Cpu)?.to_dtype(self.dtype);
        Ok((tensor(cos)?, tensor(sin)?))
    }
}

impl Session<'_> {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn ple_read_stats(&self) -> ple_rows::ReadStats {
        self.ple.stats()
    }

    pub fn reset(&mut self) -> Result<()> {
        let caches = self.model.caches()?;
        self.ple.reset()?;
        self.caches = caches;
        self.position = 0;
        Ok(())
    }

    /// Run one contiguous chunk. Only an absent mask or an all-valid mask is admitted.
    pub fn forward(&mut self, tokens: &[u32], mask: Option<&[bool]>) -> Result<Tensor> {
        self.forward_observed(tokens, mask, |_, _, _| Ok(()))
            .map(|(logits, _)| logits)
    }

    fn forward_observed(
        &mut self,
        tokens: &[u32],
        mask: Option<&[bool]>,
        mut observe: impl FnMut(usize, &'static str, &Tensor) -> Result<()>,
    ) -> Result<(Tensor, u64)> {
        let c = &self.model.config;
        if tokens.is_empty()
            || tokens.len() > c.max_position_embeddings - self.position
            || tokens.iter().any(|&id| id >= c.vocab_size)
            || mask.is_some_and(|mask| mask.len() != tokens.len() || mask.contains(&false))
        {
            bail!("qwen4 tiny text: empty, out-of-range, over-context or padded input")
        }
        let caches = self.caches.clone();
        let ple = self.ple.snapshot();
        let result = (|| {
            let (cos, sin) = self.model.rope(self.position, tokens.len())?;
            let ids = Tensor::new(tokens, &Device::Cpu)?;
            let mut residual = self.model.embed.embedding(&ids)?.repeat((1, c.hc_count))?;
            let mut cpu_q8_matmuls = 0;
            for (index, (cache, layer)) in
                self.caches.iter_mut().zip(&self.model.layers).enumerate()
            {
                if c.ple_layer_ids.contains(&(index + 1)) {
                    residual = residual.add(&self.ple.forward(tokens, &residual)?)?;
                    observe(index, "after_ple", &residual)?;
                }
                let mixed = layer.attention_mix.mix(&residual)?;
                observe(index, "attention_input", &mixed.mixed)?;
                let block = match cache {
                    Cache::Gdn(state) => state.forward(&mixed.mixed)?,
                    Cache::Indexed(state) => {
                        state.forward_with(&mixed.mixed, &cos, &sin, |name, tensor| {
                            if name == "selected_ids" {
                                observe(index, name, tensor)?;
                            }
                            Ok(())
                        })?
                    }
                };
                residual = mixed.combine(&block)?;
                observe(index, "after_attention", &residual)?;
                let mixed = layer.expert_mix.mix(&residual)?;
                let (experts, packed) = layer.experts.forward_with(&mixed.mixed, |routing| {
                    observe(index, "expert_ids", &routing.expert_ids)
                })?;
                cpu_q8_matmuls += packed;
                residual = mixed.combine(&experts)?;
                observe(index, "after_experts", &residual)?;
            }
            let hidden = self.model.mixer.mix(&residual)?.mixed;
            observe(self.caches.len(), "final_mix", &hidden)?;
            let logits = linear(&hidden, &self.model.logits)?;
            require_finite(&logits, "final logits")?;
            observe(self.caches.len(), "logits", &logits)?;
            Ok((logits, cpu_q8_matmuls))
        })();
        match result {
            Ok(logits) => {
                self.position += tokens.len();
                Ok(logits)
            }
            Err(error) => {
                self.caches = caches;
                self.ple.restore(ple);
                Err(error)
            }
        }
    }
}

#[path = "serial.rs"]
pub mod serial;

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
