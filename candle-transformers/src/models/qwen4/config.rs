//! Admitted configuration for the bounded four-layer CPU reference profile.

use super::{attention, gdn, ngram, qsa};
use candle::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    #[serde(alias = "full_attention")]
    IndexedAttention,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gate {
    Sigmoid,
    Silu,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config<L = [LayerKind; 4]> {
    pub layer_types: L,
    pub hidden_size: usize,
    pub vocab_size: u32,
    pub eos_token_id: u32,
    pub max_position_embeddings: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    pub output_gate_type: Gate,
    pub attention_bias: bool,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_width: usize,
    pub rope_theta: f64,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    pub ple_layer_ids: [usize; 1],
    pub ple_conv_kernel_size: usize,
    pub ple: PleConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PleConfig {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub row_width: usize,
    pub padded_rows: u64,
    pub multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

impl Config {
    pub(super) fn validate(&self) -> Result<()> {
        use LayerKind::{IndexedAttention, LinearAttention};
        if self.layer_types
            != [
                LinearAttention,
                LinearAttention,
                LinearAttention,
                IndexedAttention,
            ]
            || self.ple_layer_ids != [2]
            || self.hc_count != 4
            || self.attention_bias
            || self.hidden_act != "silu"
            || self.indexer_kv_heads != 1
        {
            bail!("qwen4 tiny text: unsupported layer, activation, bias or PLE layout")
        }
        // The synthetic profile bounds the tensors it may allocate before loading weights.
        let widths = [
            self.hidden_size,
            self.hc_lowrank,
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.linear_key_head_dim,
            self.linear_value_head_dim,
            self.linear_conv_kernel_dim,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.indexer_n_heads,
            self.indexer_head_dim,
            self.indexer_compress_ratio,
            self.ple_conv_kernel_size,
        ];
        if widths.iter().any(|&n| n == 0 || n > 512)
            || !(1..=1024).contains(&self.max_position_embeddings)
            || !(1..=4096).contains(&self.vocab_size)
            || self.eos_token_id >= self.vocab_size
            || !(1..=512).contains(&self.num_experts)
            || !(1..=self.num_experts).contains(&self.num_experts_per_tok)
            || !(1..=1024).contains(&self.moe_intermediate_size)
            || !(1..=1024).contains(&self.shared_expert_intermediate_size)
            || !(1..=1024).contains(&self.indexer_budget)
            || self.rotary_width == 0
            || !self.rotary_width.is_multiple_of(2)
            || self.rotary_width > self.head_dim.min(self.indexer_head_dim)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !self
                .linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads)
            || !(self.rope_theta as f32).is_finite()
            || self.rope_theta < 1.
            || !(self.rms_norm_eps as f32).is_finite()
            || self.rms_norm_eps as f32 <= 0.
        {
            bail!("qwen4 tiny text: invalid or unbounded dimensions, EOS, rotary base or epsilon")
        }
        Ok(())
    }
}

impl<L> Config<L> {
    pub(super) fn attention(&self) -> attention::Config {
        attention::Config {
            query_heads: self.num_attention_heads,
            kv_heads: self.num_key_value_heads,
            head_width: self.head_dim,
            indexer: qsa::Config {
                hidden: self.hidden_size,
                query_heads: self.indexer_n_heads,
                head_width: self.indexer_head_dim,
                rotary_width: self.rotary_width,
                group_size: self.indexer_compress_ratio,
                token_budget: self.indexer_budget,
                max_tokens: self.max_position_embeddings,
                rms_epsilon: self.rms_norm_eps,
            },
        }
    }

    pub(super) fn gdn(&self) -> gdn::Config {
        gdn::Config {
            hidden: self.hidden_size,
            key_heads: self.linear_num_key_heads,
            value_heads: self.linear_num_value_heads,
            key_width: self.linear_key_head_dim,
            value_width: self.linear_value_head_dim,
            conv_kernel: self.linear_conv_kernel_dim,
            rms_epsilon: self.rms_norm_eps as f32,
            output_gate: match self.output_gate_type {
                Gate::Sigmoid => gdn::OutputGate::Sigmoid,
                Gate::Silu => gdn::OutputGate::Silu,
            },
        }
    }

    pub(super) fn ple_layout(&self) -> Result<ngram::Layout> {
        self.ple_layout_for(1)
    }

    pub(super) fn ple_layout_for(&self, shard_count: usize) -> Result<ngram::Layout> {
        ngram::Layout::new(
            ngram::Config {
                vocab_size: self.vocab_size,
                eos_token_id: self.eos_token_id,
                ngram_size: self.ple.ngram_size,
                heads_per_ngram: self.ple.heads_per_ngram,
                row_width: self.ple.row_width,
                padded_rows: self.ple.padded_rows,
                shard_count,
            },
            ngram::Constants {
                multipliers: self.ple.multipliers.clone(),
                head_vocab_sizes: self.ple.head_vocab_sizes.clone(),
                head_offsets: self.ple.head_offsets.clone(),
            },
            ngram::Limits {
                max_ngram_size: 8,
                max_heads: 32,
                max_shards: 128,
                max_row_width: 512,
                max_chunk_tokens: self.max_position_embeddings,
                max_output_ids: self.max_position_embeddings * 32,
            },
        )
    }
}
