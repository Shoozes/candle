//! LFM3 inference operations, separate from the LFM2 architecture.
//!
//! The initial execution lane is F32, with caller-bounded single-sequence caches.
//! Reference: LiquidAI/LFM3-Audio-2B at 9d49701c372d6011d900f6abb40c6b296fb706dd.

mod config;
mod decision;
mod layers;
mod packed;
mod real;

pub use config::{Config, LayerType, RopeParameters};
pub use decision::DecisionLayout;
use layers::Layer;
pub(super) use packed::rotate_retained_w3;
pub use packed::{Bundle as PackedBundle, PackedMetadata};
pub use real::RealW3Checkpoint;

use candle::{DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};

#[derive(Debug, Clone, Default)]
pub(crate) struct LayerState {
    pub kv: Option<(Tensor, Tensor)>,
    pub conv: Option<Tensor>,
}

/// A bounded, append-only sequence. Clear it before reusing a model for a new request.
#[derive(Debug, Clone)]
pub struct Cache {
    config: Config,
    states: Vec<LayerState>,
    position: usize,
    max_length: usize,
}

impl Cache {
    pub fn new(config: &Config, max_length: usize) -> Result<Self> {
        config.validate()?;
        if !config.is_causal {
            candle::bail!("LFM3 bidirectional execution does not accept a persistent cache")
        }
        if max_length == 0 || max_length > config.max_position_embeddings {
            candle::bail!("LFM3 cache limit must be in 1..=max_position_embeddings")
        }
        config.checked_cache_elements(max_length)?;
        Ok(Self {
            config: config.clone(),
            states: vec![LayerState::default(); config.num_hidden_layers],
            position: 0,
            max_length,
        })
    }

    pub fn clear(&mut self) {
        self.states.fill(LayerState::default());
        self.position = 0;
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// Retained attention positions, excluding constant-size convolution windows.
    pub fn attention_lengths(&self) -> Result<Vec<usize>> {
        self.states
            .iter()
            .map(|s| s.kv.as_ref().map_or(Ok(0), |(k, _)| k.dim(2)))
            .collect()
    }
}

/// Transformer/convolution body; its variable root contains `layers` and `embedding_norm`.
#[derive(Debug, Clone)]
pub struct Backbone {
    config: Config,
    layers: Vec<Layer>,
    norm: RmsNorm,
    device: Device,
    dtype: DType,
}

impl Backbone {
    pub fn new(config: &Config, vb: VarBuilder) -> Result<Self> {
        Self::new_with_packed(config, vb, None)
    }

    fn new_with_packed(
        config: &Config,
        vb: VarBuilder,
        packed_ffns: Option<Vec<Option<packed::PackedMlp>>>,
    ) -> Result<Self> {
        Self::new_inner(config, vb, packed_ffns, false)
    }

    fn new_inner(
        config: &Config,
        vb: VarBuilder,
        packed_ffns: Option<Vec<Option<packed::PackedMlp>>>,
        decision_only: bool,
    ) -> Result<Self> {
        config.validate()?;
        let dtype = vb.dtype();
        if dtype != DType::F32
            && !(decision_only
                && dtype == DType::BF16
                && vb.device().is_cuda()
                && packed_ffns.is_none())
        {
            candle::bail!("LFM3 currently requires F32 execution")
        }
        if packed_ffns
            .as_ref()
            .is_some_and(|ffns| ffns.len() != config.num_hidden_layers)
        {
            candle::bail!("LFM3 packed FFN count does not match configured layers")
        }
        let layers = (0..config.num_hidden_layers)
            .map(|i| {
                let layer_vb = vb.pp("layers").pp(i);
                match packed_ffns.as_ref().and_then(|ffns| ffns[i].as_ref()) {
                    Some(ffn) => Layer::new_packed(config, i, layer_vb, ffn.clone()),
                    None => Layer::new(config, i, layer_vb),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            config: config.clone(),
            layers,
            norm: candle_nn::rms_norm(
                config.hidden_size,
                config.norm_eps,
                vb.pp("embedding_norm"),
            )?,
            device: vb.device().clone(),
            dtype,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn validate_input(&self, input: &Tensor) -> Result<usize> {
        let (batch, length, hidden) = input.dims3()?;
        if batch != 1 || length == 0 || hidden != self.config.hidden_size {
            candle::bail!(
                "LFM3 expects nonempty [1, sequence, {}] embeddings",
                self.config.hidden_size
            )
        }
        if input.dtype() != self.dtype || !input.device().same_device(&self.device) {
            candle::bail!(
                "LFM3 embeddings must use the model's device and {:?} dtype",
                self.dtype
            )
        }
        Ok(length)
    }

    /// Append a contiguous chunk. On error, the caller's cache remains unchanged.
    pub fn forward_embeds(&self, input: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        if self.dtype != DType::F32 {
            candle::bail!("BF16 LFM3 is admitted only for stateless d1 decisions")
        }
        let length = self.validate_input(input)?;
        if cache.config != self.config || !self.config.is_causal {
            candle::bail!("LFM3 cache configuration does not match this causal backbone")
        }
        let end = cache
            .position
            .checked_add(length)
            .ok_or_else(|| candle::Error::Msg("LFM3 sequence position overflow".into()))?;
        if end > cache.max_length {
            candle::bail!(
                "LFM3 sequence would exceed the caller's cache limit {}",
                cache.max_length
            )
        }
        let mut next = cache.states.clone();
        let mut hidden = input.clone();
        for (layer, state) in self.layers.iter().zip(next.iter_mut()) {
            hidden = layer.forward(&hidden, cache.position, Some(state), &self.config)?;
        }
        let output = self.norm.forward(&hidden)?;
        cache.states = next;
        cache.position = end;
        Ok(output)
    }

    /// Fresh sequence execution, including the bidirectional depth decoder.
    pub fn forward_uncached(&self, input: &Tensor) -> Result<Tensor> {
        if self.dtype != DType::F32 {
            candle::bail!("BF16 LFM3 is admitted only for stateless d1 decisions")
        }
        let length = self.validate_input(input)?;
        if length > self.config.max_position_embeddings {
            candle::bail!("LFM3 input exceeds max_position_embeddings")
        }
        let mut hidden = input.clone();
        for layer in &self.layers {
            hidden = layer.forward(&hidden, 0, None, &self.config)?;
        }
        self.norm.forward(&hidden)
    }

    /// D1 set attention is a complete, stateless prefill. Full-attention layers
    /// see the state and their question; sliding and convolution layers stay causal.
    pub fn forward_decision_embeds(
        &self,
        input: &Tensor,
        layout: &DecisionLayout,
    ) -> Result<Tensor> {
        let length = self.validate_input(input)?;
        if !self.config.is_causal
            || length != layout.len()
            || length > self.config.max_position_embeddings
        {
            candle::bail!("D1 decision layout does not match the causal LFM3 backbone or context")
        }
        let mut hidden = input.clone();
        for layer in &self.layers {
            hidden = layer.forward_decision(&hidden, layout, &self.config)?;
        }
        self.norm.forward(&hidden)
    }
}

/// Standalone LFM3 text model, also usable as the audio model's text backbone.
#[derive(Debug, Clone)]
pub struct Model {
    pub backbone: Backbone,
    embedding: Embedding,
    lm_head: Linear,
}

impl Model {
    /// `vb` is the direct Lfm3Model root; an untied head must be supplied separately.
    pub fn new(config: &Config, vb: VarBuilder, head: Option<VarBuilder>) -> Result<Self> {
        Self::new_with_packed(config, vb, head, None)
    }

    /// Opt-in CUDA BF16 storage and execution for the complete d1 set layout.
    pub fn new_decision(config: &Config, vb: VarBuilder, head: Option<VarBuilder>) -> Result<Self> {
        if !config.is_causal {
            candle::bail!("D1 set attention requires the causal LFM3 text configuration")
        }
        let backbone = Backbone::new_inner(config, vb.clone(), None, true)?;
        Self::with_backbone(config, vb, head, backbone)
    }

    fn new_with_packed(
        config: &Config,
        vb: VarBuilder,
        head: Option<VarBuilder>,
        packed_ffns: Option<Vec<Option<packed::PackedMlp>>>,
    ) -> Result<Self> {
        let backbone = Backbone::new_with_packed(config, vb.clone(), packed_ffns)?;
        Self::with_backbone(config, vb, head, backbone)
    }

    fn with_backbone(
        config: &Config,
        vb: VarBuilder,
        head: Option<VarBuilder>,
        backbone: Backbone,
    ) -> Result<Self> {
        let embedding =
            candle_nn::embedding(config.vocab_size, config.hidden_size, vb.pp("embed_tokens"))?;
        let lm_head = if config.tie_word_embeddings {
            Linear::new(embedding.embeddings().clone(), None)
        } else {
            let head = head
                .ok_or_else(|| candle::Error::Msg("untied LFM3 requires an output head".into()))?;
            candle_nn::linear_no_bias(config.hidden_size, config.vocab_size, head)?
        };
        Ok(Self {
            backbone,
            embedding,
            lm_head,
        })
    }

    pub fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        self.embedding.forward(ids)
    }

    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden)
    }

    pub fn forward(&self, ids: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let hidden = self
            .backbone
            .forward_embeds(&self.embed_tokens(ids)?, cache)?;
        self.project_logits(&hidden)
    }

    /// Project only the answer slots of a complete set, without allocating a
    /// sequence-length by vocabulary logit tensor or retaining a cache.
    pub fn decision_logits(&self, ids: &Tensor, layout: &DecisionLayout) -> Result<Tensor> {
        let hidden = self
            .backbone
            .forward_decision_embeds(&self.embed_tokens(ids)?, layout)?;
        let slots = Tensor::from_slice(layout.slots(), layout.slots().len(), hidden.device())?;
        self.project_logits(&hidden.index_select(&slots, 1)?)?
            .squeeze(0)?
            .to_dtype(DType::F32)
    }
}

#[cfg(test)]
pub(crate) mod tests;
