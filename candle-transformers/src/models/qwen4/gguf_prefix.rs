//! A bounded Qwen4-Exp GGUF CPU decoder prefix.

pub use super::gguf_split::PartPin;
use super::{
    gguf_gdn, gguf_moe, gguf_ple_rows, gguf_ple_weights, gguf_qsa, gguf_split, gguf_ternary, ngram,
    ple,
};
use candle::{bail, Error, Result, Tensor};
use std::path::PathBuf;

#[path = "gguf_prefix_memory.rs"]
pub(super) mod memory;
pub use memory::{MemoryLimits, MemoryPlan};

#[derive(Clone, Copy)]
pub struct Limits {
    pub attention_weight_bytes: usize,
    pub fixed_expert_weight_bytes: usize,
    pub selected_expert_bytes: usize,
    /// Total tokens admitted in one prefix session, across all chunks.
    pub max_tokens: usize,
}

#[derive(Clone, Copy)]
struct TokenLimits {
    chunk: usize,
    sequence: usize,
}

impl TokenLimits {
    fn end(self, position: usize, tokens: usize) -> Result<usize> {
        if tokens == 0 || tokens > self.chunk {
            bail!(
                "qwen4 GGUF prefix: chunk needs 1 to {} tokens, got {tokens}",
                self.chunk
            );
        }
        position
            .checked_add(tokens)
            .filter(|end| *end <= self.sequence)
            .ok_or_else(|| {
                Error::msg(format!(
                    "qwen4 GGUF prefix: context exceeds the {} token limit at position {position} with a {tokens} token chunk",
                    self.sequence
                ))
            })
    }
}

pub struct Prefix {
    attention: gguf_gdn::LayerZero,
    experts: gguf_moe::Layer,
    ple: gguf_ple_weights::GgufLayer,
    following: Vec<Block>,
    token_limits: TokenLimits,
    memory_plan: Option<MemoryPlan>,
}

struct Block {
    attention: Mixer,
    experts: gguf_moe::Layer,
}

enum Mixer {
    Recurrent(Box<gguf_gdn::Recurrent>),
    Qsa(Box<gguf_qsa::Layer>),
}

#[derive(Clone)]
enum MixerState<'a> {
    Recurrent(gguf_gdn::RecurrentState<'a>),
    Qsa(gguf_qsa::State<'a>),
}

impl Mixer {
    fn start(&self) -> Result<MixerState<'_>> {
        match self {
            Self::Recurrent(attention) => Ok(MixerState::Recurrent(attention.start()?)),
            Self::Qsa(attention) => Ok(MixerState::Qsa(attention.start())),
        }
    }
}

impl MixerState<'_> {
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::Recurrent(state) => state.reset(),
            Self::Qsa(state) => {
                state.reset();
                Ok(())
            }
        }
    }
}

impl Prefix {
    #[cfg(feature = "cuda")]
    pub(super) fn routed_costs(&self) -> Result<Vec<usize>> {
        let mut grids = std::collections::HashSet::new();
        std::iter::once(&self.experts)
            .chain(self.following.iter().map(|b| &b.experts))
            .map(|layer| layer.routed_cost(&mut grids))
            .collect()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn stream_costs(&self) -> Result<(Vec<usize>, usize, usize)> {
        let mut grids = std::collections::HashSet::new();
        let mut codes = 0;
        let mut slot = 0;
        let mut banks = Vec::new();
        for layer in std::iter::once(&self.experts).chain(self.following.iter().map(|b| &b.experts))
        {
            let bytes = layer.matrix_bytes();
            let bank = memory::sum(&bytes)?;
            let extra = layer
                .routed_cost(&mut grids)?
                .checked_sub(bank)
                .ok_or_else(|| candle::Error::msg("qwen4 CUDA: invalid grid estimate"))?;
            codes = memory::sum(&[codes, extra])?;
            slot = slot.max(bytes.into_iter().max().unwrap_or(0));
            banks.push(bank);
        }
        Ok((banks, codes, slot))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload_routed(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
        layers: usize,
        slot: usize,
    ) -> Result<()> {
        if slot > 0 {
            super::gguf_hybrid::routed::reserve_stream(gpu, slot)?;
        }
        self.attention.offload(gpu)?;
        let parts = self.attention.borrow_split();
        let mut grids = super::gguf_hybrid::routed::Grids::new();
        self.experts
            .offload_routed(gpu, &mut grids, parts, layers > 0, slot > 0)?;
        for (i, block) in self.following.iter_mut().enumerate() {
            match &mut block.attention {
                Mixer::Recurrent(layer) => layer.offload(gpu)?,
                Mixer::Qsa(layer) => layer.offload(gpu)?,
            }
            block
                .experts
                .offload_routed(gpu, &mut grids, parts, i + 1 < layers, slot > 0)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.experts.offload_shared(gpu)?;
        for block in &mut self.following {
            block.experts.offload_shared(gpu)?;
        }
        self.ple.offload(gpu.clone())
    }

    /// Open the first complete decoder block followed by PLE at zero-based layer 1.
    /// Use this path-based constructor when the caller already controls file integrity.
    pub fn open(
        paths: &[PathBuf],
        limits: Limits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        Self::open_with(
            || gguf_split::open(paths),
            limits,
            hash,
            hash_limits,
            rows,
            weights,
        )
    }

    /// Authenticate all split parts before reading any weights.
    ///
    /// A prefix reads from the same opened files for its lifetime, including
    /// sparse PLE, embedding, and expert reads. Keep the backing files immutable.
    pub fn open_authenticated(
        pins: &[PartPin],
        limits: Limits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        Self::open_with(
            || gguf_split::open_authenticated(pins),
            limits,
            hash,
            hash_limits,
            rows,
            weights,
        )
    }

    /// Authenticate and admit the entire requested CPU prefix before loading weights.
    /// The selected block range and maximum chunk length are bound by the plan.
    pub fn open_authenticated_with_budget(
        pins: &[PartPin],
        limits: Limits,
        memory: MemoryLimits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        Self::check_open(&rows, limits.max_tokens)?;
        memory::validate_limits(memory, limits.max_tokens)?;
        Self::from_budgeted_split(
            gguf_split::open_authenticated(pins)?,
            limits,
            memory,
            hash,
            hash_limits,
            rows,
            weights,
        )
    }

    pub(super) fn from_budgeted_split(
        split: (gguf_split::Parts, Option<gguf_split::Table>),
        limits: Limits,
        memory_limits: MemoryLimits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        let (plan, interval) = memory::admit(
            &split.0,
            limits,
            memory_limits,
            &hash,
            hash_limits,
            &rows,
            &weights,
        )?;
        let mut prefix = Self::from_split(split, limits, hash, hash_limits, rows, weights)?;
        for layer in 1..memory_limits.blocks {
            prefix = if layer % interval == interval - 1 {
                prefix.through_qsa(limits)?
            } else {
                prefix.through_recurrent(
                    layer + 1,
                    limits.attention_weight_bytes,
                    limits.fixed_expert_weight_bytes,
                    limits.selected_expert_bytes,
                )?
            };
        }
        prefix.token_limits.chunk = memory_limits.max_chunk_tokens;
        prefix.memory_plan = Some(plan);
        Ok(prefix)
    }

    /// Returns the aggregate payload plan for a prefix opened with a memory budget.
    pub fn memory_plan(&self) -> Option<MemoryPlan> {
        self.memory_plan
    }

    pub(super) fn retained_parts(&mut self) -> &mut gguf_split::Parts {
        self.attention.borrow_split()
    }

    fn open_with(
        split: impl FnOnce() -> Result<(gguf_split::Parts, Option<gguf_split::Table>)>,
        limits: Limits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        Self::check_open(&rows, limits.max_tokens)?;
        Self::from_split(split()?, limits, hash, hash_limits, rows, weights)
    }

    fn check_open(rows: &gguf_ple_rows::Spec, max_tokens: usize) -> Result<()> {
        if rows.layer != 1 {
            bail!("qwen4 GGUF prefix: expected PLE at zero-based layer 1")
        }
        if max_tokens == 0 {
            bail!("qwen4 GGUF GDN: token limit must be positive")
        }
        Ok(())
    }

    fn from_split(
        (parts, table): (gguf_split::Parts, Option<gguf_split::Table>),
        limits: Limits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        let mut attention = gguf_gdn::LayerZero::from_split(
            parts,
            limits.attention_weight_bytes,
            limits.max_tokens,
        )?;
        let parts = attention.borrow_split();
        let experts = gguf_moe::Layer::open(
            parts,
            0,
            limits.fixed_expert_weight_bytes,
            limits.selected_expert_bytes,
        )?;
        let ple = gguf_ple_weights::GgufLayer::from_split(
            parts,
            table,
            hash,
            hash_limits,
            rows,
            weights,
        )?;
        Ok(Self {
            attention,
            experts,
            ple,
            following: Vec::new(),
            token_limits: TokenLimits {
                chunk: limits.max_tokens,
                sequence: limits.max_tokens,
            },
            memory_plan: None,
        })
    }

    /// Apply a per-call token limit. The default permits a chunk up to the full sequence limit.
    pub fn with_chunk_limit(mut self, max_chunk_tokens: usize) -> Result<Self> {
        let ceiling = self
            .memory_plan
            .map_or(self.token_limits.sequence, |plan| plan.max_chunk_tokens);
        if max_chunk_tokens == 0 || max_chunk_tokens > ceiling {
            bail!("qwen4 GGUF prefix: chunk limit must be in 1..={ceiling}");
        }
        self.token_limits.chunk = max_chunk_tokens;
        Ok(self)
    }

    /// Include complete recurrent blocks up to, but excluding, `end_layer`.
    /// Each block gets independent weight and selected-expert budgets and causal caches.
    pub fn through_recurrent(
        mut self,
        end_layer: usize,
        attention_weight_bytes: usize,
        fixed_expert_weight_bytes: usize,
        selected_expert_bytes: usize,
    ) -> Result<Self> {
        if self.memory_plan.is_some() {
            bail!("qwen4 GGUF prefix: the block range is fixed by its memory plan")
        }
        let next_layer = self.following.len() + 1;
        if end_layer < next_layer {
            bail!("qwen4 GGUF prefix: end layer cannot precede layer {next_layer}")
        }
        for layer in next_layer..end_layer {
            let parts = self.attention.borrow_split();
            let attention = gguf_gdn::Recurrent::open(parts, layer, attention_weight_bytes)?;
            let experts = gguf_moe::Layer::open(
                parts,
                layer,
                fixed_expert_weight_bytes,
                selected_expert_bytes,
            )?;
            self.following.push(Block {
                attention: Mixer::Recurrent(Box::new(attention)),
                experts,
            });
        }
        Ok(self)
    }

    /// Extend the prefix through the next indexed-attention block and its MoE.
    /// The supplied total token limit must match the prefix-wide limit.
    pub fn through_qsa(mut self, limits: Limits) -> Result<Self> {
        if self.memory_plan.is_some() {
            bail!("qwen4 GGUF prefix: the block range is fixed by its memory plan")
        }
        if limits.max_tokens != self.token_limits.sequence {
            bail!(
                "qwen4 GGUF prefix: QSA token limit {} must match the prefix limit {}",
                limits.max_tokens,
                self.token_limits.sequence
            );
        }
        let layer = self.following.len() + 1;
        let parts = self.attention.borrow_split();
        let attention = gguf_qsa::Layer::open(
            parts,
            layer,
            limits.attention_weight_bytes,
            self.token_limits.sequence,
        )?;
        let experts = gguf_moe::Layer::open(
            parts,
            layer,
            limits.fixed_expert_weight_bytes,
            limits.selected_expert_bytes,
        )?;
        self.following.push(Block {
            attention: Mixer::Qsa(Box::new(attention)),
            experts,
        });
        Ok(self)
    }

    pub fn start(&mut self) -> Result<State<'_>> {
        self.start_with_cache(None)
    }

    pub(super) fn start_with_cache(
        &mut self,
        plans: Option<&[gguf_moe::cache::Plan]>,
    ) -> Result<State<'_>> {
        Ok(State {
            cache: plans.map(|plans| plans.iter().map(gguf_moe::cache::Plan::start).collect()),
            attention: self.attention.start()?,
            experts: &self.experts,
            ple: self.ple.start()?,
            following: self
                .following
                .iter()
                .map(|block| Ok((block.attention.start()?, &block.experts)))
                .collect::<Result<_>>()?,
            forward: ForwardAccounting::default(),
            token_limits: self.token_limits,
        })
    }

    pub(super) fn install_ternary_down(
        &mut self,
        layer: usize,
        expert: u32,
        weight: std::sync::Arc<candle::quantized::QTensor>,
    ) -> Result<()> {
        let block = layer
            .checked_sub(1)
            .and_then(|index| self.following.get_mut(index))
            .ok_or_else(|| Error::msg("Qwen4 PTQ1_0 expert: replacement layer is absent"))?;
        block.experts.install_ternary_down(expert, weight);
        Ok(())
    }
}

pub struct State<'a> {
    cache: Option<Vec<gguf_moe::cache::LayerCache>>,
    attention: gguf_gdn::State<'a>,
    experts: &'a gguf_moe::Layer,
    ple: ple::PackedState<'a, 'a>,
    following: Vec<(MixerState<'a>, &'a gguf_moe::Layer)>,
    forward: ForwardAccounting,
    token_limits: TokenLimits,
}

#[derive(Default)]
struct ForwardAccounting {
    expert_read_bytes: usize,
    ternary: gguf_ternary::Activity,
    position: usize,
}

impl ForwardAccounting {
    fn commit<T>(
        &mut self,
        position: usize,
        result: Result<(T, usize, gguf_ternary::Activity)>,
    ) -> Result<T> {
        let (output, expert_read_bytes, ternary) = result?;
        *self = Self {
            expert_read_bytes,
            ternary,
            position,
        };
        Ok(output)
    }
}

// A checkpoint is private to the borrowing text session. None of the
// authenticated readers, weights or expert dispatch counts is rewound.
pub(super) struct Checkpoint<'a> {
    first: gguf_gdn::RecurrentState<'a>,
    ple: ple::Snapshot<'a>,
    following: Vec<(MixerState<'a>, &'a gguf_moe::Layer)>,
    position: usize,
}

impl<'a> State<'a> {
    pub(super) fn checkpoint(&self) -> Checkpoint<'a> {
        Checkpoint {
            first: self.attention.snapshot(),
            ple: self.ple.snapshot(),
            following: self.following.clone(),
            position: self.position(),
        }
    }

    pub(super) fn resume(&mut self, checkpoint: &Checkpoint<'a>) {
        self.attention.restore(&checkpoint.first);
        self.ple.restore(&checkpoint.ple);
        self.following.clone_from(&checkpoint.following);
        self.forward = ForwardAccounting {
            position: checkpoint.position,
            ..Default::default()
        };
    }

    /// Return the wide residual at the end of this prefix and commit its causal states together.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.forward_through(tokens, false, |_, _, _| {}, Ok)
    }

    #[cfg(test)]
    fn forward_with(
        &mut self,
        tokens: &[u32],
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_observed(tokens, |layer, stage, value| {
            if layer == 0 {
                observe(stage, value);
            }
        })
    }

    #[cfg(test)]
    fn forward_observed(
        &mut self,
        tokens: &[u32],
        observe: impl FnMut(usize, &'static str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_through(tokens, true, observe, Ok)
    }

    pub(super) fn forward_through<T>(
        &mut self,
        tokens: &[u32],
        trace_attention: bool,
        mut observe: impl FnMut(usize, &'static str, &Tensor),
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        let end = self.token_limits.end(self.forward.position, tokens.len())?;
        let mut following = self.following.clone();
        // Stage ranks and shared handles alongside the tentative attention
        // state. Even a failure in the final head must leave no cache changes.
        let mut cache = self.cache.clone();
        if cache
            .as_ref()
            .is_some_and(|layers| layers.len() != following.len() + 1)
        {
            bail!("qwen4 expert cache: layer count differs from decoder")
        }
        let result = self.attention.forward_through(tokens, |parts, attention| {
            let (residual, bytes, mut ternary) = self.experts.forward_cached(
                parts,
                &attention,
                cache.as_mut().and_then(|c| c.first_mut()),
                |stage, value| observe(0, stage, value),
            )?;
            observe(0, "layer0", &residual);
            self.ple.add_through(tokens, &residual, |mut output| {
                let mut read_bytes = bytes;
                for (index, (state, experts)) in following.iter_mut().enumerate() {
                    let layer = index + 1;
                    let attention = match state {
                        MixerState::Recurrent(state) => state.forward(&output)?,
                        MixerState::Qsa(state) if !trace_attention => state.forward(&output)?,
                        MixerState::Qsa(state) => state.forward_with(&output, |stage, value| {
                            observe(layer, stage, value);
                            Ok(())
                        })?,
                    };
                    observe(layer, "attention", &attention);
                    let (residual, bytes, activity) = experts.forward_cached(
                        parts,
                        &attention,
                        cache.as_mut().and_then(|c| c.get_mut(layer)),
                        |stage, value| {
                            observe(layer, stage, value);
                        },
                    )?;
                    observe(layer, "residual", &residual);
                    output = residual;
                    read_bytes = read_bytes.checked_add(bytes).ok_or_else(|| {
                        Error::msg("qwen4 GGUF prefix: expert byte count overflow")
                    })?;
                    ternary.route_rows += activity.route_rows;
                    ternary.dispatches += activity.dispatches;
                }
                Ok((finish(output)?, read_bytes, ternary))
            })
        });
        let output = self.forward.commit(end, result)?;
        self.following = following;
        self.cache = cache;
        Ok(output)
    }

    pub(super) fn expert_cache_stats(&self) -> Option<gguf_moe::cache::ExpertCacheStats> {
        self.cache
            .as_deref()
            .map(gguf_moe::cache::ExpertCacheStats::total)
    }

    /// Number of tokens committed across successful chunks in this sequence.
    pub fn position(&self) -> usize {
        self.forward.position
    }

    /// Packed routed expert bytes read across the prefix by the last successful chunk.
    pub fn expert_read_bytes(&self) -> usize {
        self.forward.expert_read_bytes
    }

    pub(super) fn ternary_activity(&self) -> gguf_ternary::Activity {
        self.forward.ternary
    }

    pub fn reset(&mut self) -> Result<()> {
        let mut following = self.following.clone();
        for (attention, _) in &mut following {
            attention.reset()?;
        }
        self.attention.reset_through(|| self.ple.reset())?;
        if let Some(layers) = &mut self.cache {
            for layer in layers {
                layer.reset();
            }
        }
        self.following = following;
        self.forward = ForwardAccounting::default();
        Ok(())
    }
}

#[cfg(test)]
#[path = "gguf_prefix_tests.rs"]
pub(super) mod tests;
