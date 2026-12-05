//! A bounded Qwen4-Exp GGUF CPU decoder prefix.

use super::{gguf_gdn, gguf_moe, gguf_ple_rows, gguf_ple_weights, gguf_qsa, ngram, ple};
use candle::{bail, Error, Result, Tensor};
use std::path::PathBuf;

pub struct Limits {
    pub attention_weight_bytes: usize,
    pub fixed_expert_weight_bytes: usize,
    pub selected_expert_bytes: usize,
    pub max_tokens: usize,
}

pub struct Prefix {
    attention: gguf_gdn::LayerZero,
    experts: gguf_moe::Layer,
    ple: gguf_ple_weights::GgufLayer,
    following: Vec<Block>,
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
    /// Open the first complete decoder block followed by PLE at zero-based layer 1.
    /// The caller supplies authenticated GGUF paths and the admitted PLE metadata.
    pub fn open(
        paths: &[PathBuf],
        limits: Limits,
        hash: ngram::Config,
        hash_limits: ngram::Limits,
        rows: gguf_ple_rows::Spec,
        weights: gguf_ple_weights::LayerSpec,
    ) -> Result<Self> {
        if rows.layer != 1 {
            bail!("qwen4 GGUF prefix: expected PLE at zero-based layer 1")
        }
        let mut attention =
            gguf_gdn::LayerZero::open(paths, limits.attention_weight_bytes, limits.max_tokens)?;
        let experts = gguf_moe::Layer::open(
            attention.borrow_split(),
            0,
            limits.fixed_expert_weight_bytes,
            limits.selected_expert_bytes,
        )?;
        let ple = gguf_ple_weights::GgufLayer::open(paths, hash, hash_limits, rows, weights)?;
        Ok(Self {
            attention,
            experts,
            ple,
            following: Vec::new(),
        })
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
    pub fn through_qsa(mut self, limits: Limits) -> Result<Self> {
        let layer = self.following.len() + 1;
        let parts = self.attention.borrow_split();
        let attention = gguf_qsa::Layer::open(
            parts,
            layer,
            limits.attention_weight_bytes,
            limits.max_tokens,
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
        Ok(State {
            attention: self.attention.start()?,
            experts: &self.experts,
            ple: self.ple.start()?,
            following: self
                .following
                .iter()
                .map(|block| Ok((block.attention.start()?, &block.experts)))
                .collect::<Result<_>>()?,
            expert_read_bytes: 0,
        })
    }
}

pub struct State<'a> {
    attention: gguf_gdn::State<'a>,
    experts: &'a gguf_moe::Layer,
    ple: ple::PackedState<'a, 'a>,
    following: Vec<(MixerState<'a>, &'a gguf_moe::Layer)>,
    expert_read_bytes: usize,
}

impl State<'_> {
    /// Return the wide residual at the end of this prefix and commit its causal states together.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.forward_observed(tokens, |_, _, _| {})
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

    fn forward_observed(
        &mut self,
        tokens: &[u32],
        mut observe: impl FnMut(usize, &'static str, &Tensor),
    ) -> Result<Tensor> {
        let mut following = self.following.clone();
        let (output, read_bytes) = self.attention.forward_through(tokens, |parts, attention| {
            let (residual, bytes) = self
                .experts
                .forward(parts, &attention, |stage, value| observe(0, stage, value))?;
            observe(0, "layer0", &residual);
            self.ple.add_through(tokens, &residual, |mut output| {
                let mut read_bytes = bytes;
                for (index, (state, experts)) in following.iter_mut().enumerate() {
                    let layer = index + 1;
                    let attention = match state {
                        MixerState::Recurrent(state) => state.forward(&output)?,
                        MixerState::Qsa(state) => state.forward_with(&output, |stage, value| {
                            observe(layer, stage, value);
                            Ok(())
                        })?,
                    };
                    observe(layer, "attention", &attention);
                    let (residual, bytes) =
                        experts.forward(parts, &attention, |stage, value| {
                            observe(layer, stage, value);
                        })?;
                    observe(layer, "residual", &residual);
                    output = residual;
                    read_bytes = read_bytes.checked_add(bytes).ok_or_else(|| {
                        Error::msg("qwen4 GGUF prefix: expert byte count overflow")
                    })?;
                }
                Ok((output, read_bytes))
            })
        })?;
        self.following = following;
        self.expert_read_bytes = read_bytes;
        Ok(output)
    }

    /// Packed routed expert bytes read across the prefix by the last successful chunk.
    pub fn expert_read_bytes(&self) -> usize {
        self.expert_read_bytes
    }

    pub fn reset(&mut self) -> Result<()> {
        let mut following = self.following.clone();
        for (attention, _) in &mut following {
            attention.reset()?;
        }
        self.attention.reset_through(|| self.ple.reset())?;
        self.following = following;
        self.expert_read_bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
#[path = "gguf_prefix_tests.rs"]
mod tests;
