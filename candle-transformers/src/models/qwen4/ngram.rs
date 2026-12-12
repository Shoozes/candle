//! Exact integer indexing for Qwen4's per-layer n-gram embeddings (PLE).
//!
//! Semantics follow the Apache-2.0 Qwen/Transformers reference at
//! `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c` (Qwen team and Hugging Face, 2026).
//! Constants come from the checkpoint's I64 buffers, never a floating-point
//! cast. This component handles one logical, unpadded sequence per state. The
//! caller must normalize masked padding to the model's hash EOS and reset state
//! between independent sequences; packed `seq_idx` batches are not supported.

use candle::quantized::gguf_file::Value;
use candle::{bail, Result};
use std::{collections::HashMap, ops::Range};

/// Geometry from the admitted text configuration and embedding tensor headers.
#[derive(Clone, Debug)]
pub struct Config {
    pub vocab_size: u32,
    pub eos_token_id: u32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub row_width: usize,
    pub padded_rows: u64,
    pub shard_count: usize,
}

/// Exact nonnegative values decoded from the checkpoint's signed I64 buffers.
#[derive(Clone, Debug)]
pub struct Constants {
    pub multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

/// Caller-selected bounds on construction and each hash operation.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_ngram_size: usize,
    pub max_heads: usize,
    pub max_shards: usize,
    pub max_row_width: usize,
    pub max_chunk_tokens: usize,
    pub max_output_ids: usize,
}

/// Validated integer layout, independent of the large embedding payload.
#[derive(Clone, Debug)]
pub struct Layout {
    config: Config,
    constants: Constants,
    limits: Limits,
    head_count: usize,
    logical_rows: u64,
    rows_per_shard: u64,
    bf16_row_bytes: u64,
}

/// A row within an admitted, uniformly split BF16 tensor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16RowAddress {
    pub shard_index: usize,
    pub row_in_shard: u64,
    pub byte_offset_in_tensor: u64,
    pub byte_len: u64,
}

impl Bf16RowAddress {
    /// Resolve the row against a separately validated tensor start and file size.
    ///
    /// `tensor_data_start` includes the Safetensors prefix, header, and tensor
    /// data offset. This check does not authenticate a file or admit its header.
    pub fn file_range(&self, tensor_data_start: u64, file_bytes: u64) -> Result<Range<u64>> {
        let start = tensor_data_start
            .checked_add(self.byte_offset_in_tensor)
            .ok_or_else(|| error("row file offset overflow"))?;
        let end = start
            .checked_add(self.byte_len)
            .ok_or_else(|| error("row file end overflow"))?;
        if end > file_bytes {
            bail!("qwen4 PLE: row exceeds file boundary")
        }
        Ok(start..end)
    }
}

fn error(message: &str) -> candle::Error {
    candle::Error::Msg(format!("qwen4 PLE: {message}"))
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|err| error(&format!("allocation rejected: {err}")))?;
    Ok(values)
}

impl Layout {
    /// Open the hash layout in released Qwen4-Exp GGUF metadata.
    ///
    /// The caller supplies admitted vocabulary and embedding geometry. This
    /// validates the hash contract only; it does not admit the layer mapping,
    /// tensor payloads, or GGUF row encoding.
    pub fn from_gguf_metadata(
        config: Config,
        metadata: &HashMap<String, Value>,
        limits: Limits,
    ) -> Result<Self> {
        if !matches!(metadata.get("general.architecture"), Some(Value::String(arch)) if arch == "qwen4exp")
        {
            bail!("qwen4 PLE: expected qwen4exp GGUF architecture")
        }

        // The converter writes the geometry as U32 and the exact I64 checkpoint
        // buffers as U64 arrays. Preserve those types at the GGUF boundary.
        for (key, expected) in [
            ("qwen4exp.ple.ngram_size", config.ngram_size as u64),
            (
                "qwen4exp.ple.heads_per_ngram",
                config.heads_per_ngram as u64,
            ),
            ("qwen4exp.ple.eos_token_id", u64::from(config.eos_token_id)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                config.row_width as u64,
            ),
        ] {
            if !matches!(metadata.get(key), Some(Value::U32(actual)) if u64::from(*actual) == expected)
            {
                bail!("qwen4 PLE: GGUF metadata {key} must equal admitted U32 value {expected}")
            }
        }

        let read_array = |key, limit| {
            let Some(Value::Array(values)) = metadata.get(key) else {
                bail!("qwen4 PLE: missing GGUF U64 array {key}")
            };
            if values.len() > limit {
                bail!("qwen4 PLE: GGUF array {key} exceeds caller bound {limit}")
            }
            let mut decoded = reserved(values.len())?;
            for value in values {
                let Value::U64(value) = value else {
                    bail!("qwen4 PLE: GGUF array {key} must contain only U64 values")
                };
                decoded.push(*value);
            }
            Ok(decoded)
        };
        let constants = Constants {
            multipliers: read_array("qwen4exp.ple.layer_multipliers", limits.max_ngram_size)?,
            head_vocab_sizes: read_array("qwen4exp.ple.head_vocab_sizes", limits.max_heads)?,
            head_offsets: read_array("qwen4exp.ple.head_offsets", limits.max_heads)?,
        };
        Self::new(config, constants, limits)
    }

    /// Validate already-read metadata without allocating any embedding weights.
    pub fn new(config: Config, constants: Constants, limits: Limits) -> Result<Self> {
        if config.vocab_size == 0 || config.eos_token_id >= config.vocab_size {
            bail!("qwen4 PLE: invalid vocabulary or hash EOS")
        }
        if config.ngram_size < 2 || config.ngram_size > limits.max_ngram_size {
            bail!("qwen4 PLE: n-gram order is outside caller bounds")
        }
        let head_count = (config.ngram_size - 1)
            .checked_mul(config.heads_per_ngram)
            .ok_or_else(|| error("head count overflow"))?;
        if head_count == 0 || head_count > limits.max_heads {
            bail!("qwen4 PLE: head count is outside caller bounds")
        }
        if config.row_width == 0 || config.row_width > limits.max_row_width {
            bail!("qwen4 PLE: row width is outside caller bounds")
        }
        if config.shard_count == 0 || config.shard_count > limits.max_shards {
            bail!("qwen4 PLE: shard count is outside caller bounds")
        }
        if limits.max_chunk_tokens == 0 || limits.max_output_ids < head_count {
            bail!("qwen4 PLE: input/output limits cannot hold one token")
        }
        if constants.multipliers.len() != config.ngram_size
            || constants.head_vocab_sizes.len() != head_count
            || constants.head_offsets.len() != head_count
        {
            bail!("qwen4 PLE: constant buffer lengths do not match the layout")
        }
        let max_token = u64::from(config.vocab_size - 1);
        for &multiplier in &constants.multipliers {
            if multiplier == 0 || multiplier % 2 == 0 || multiplier > i64::MAX as u64 {
                bail!("qwen4 PLE: multipliers must be positive odd I64 values")
            }
            match max_token.checked_mul(multiplier) {
                Some(product) if product <= i64::MAX as u64 => {}
                _ => bail!("qwen4 PLE: token multiplication exceeds signed I64"),
            }
        }
        let mut logical_rows = 0u64;
        for (&size, &offset) in constants
            .head_vocab_sizes
            .iter()
            .zip(&constants.head_offsets)
        {
            if size == 0 || offset != logical_rows {
                bail!("qwen4 PLE: head offsets must be contiguous with positive sizes")
            }
            logical_rows = logical_rows
                .checked_add(size)
                .ok_or_else(|| error("logical row count overflow"))?;
            if logical_rows > i64::MAX as u64 {
                bail!("qwen4 PLE: row indices exceed signed I64")
            }
        }
        let shard_count =
            u64::try_from(config.shard_count).map_err(|_| error("shard count exceeds u64"))?;
        if config.padded_rows < logical_rows
            || config.padded_rows > i64::MAX as u64
            || !config.padded_rows.is_multiple_of(shard_count)
        {
            bail!("qwen4 PLE: invalid padding or nonuniform shard geometry")
        }
        let rows_per_shard = config.padded_rows / shard_count;
        if rows_per_shard == 0 {
            bail!("qwen4 PLE: empty shard")
        }
        let bf16_row_bytes = u64::try_from(config.row_width)
            .ok()
            .and_then(|width| width.checked_mul(2))
            .ok_or_else(|| error("BF16 row byte count overflow"))?;
        config
            .padded_rows
            .checked_mul(bf16_row_bytes)
            .ok_or_else(|| error("BF16 table byte count overflow"))?;
        Ok(Self {
            config,
            constants,
            limits,
            head_count,
            logical_rows,
            rows_per_shard,
            bf16_row_bytes,
        })
    }

    pub fn head_count(&self) -> usize {
        self.head_count
    }

    pub fn logical_rows(&self) -> u64 {
        self.logical_rows
    }

    pub fn rows_per_shard(&self) -> u64 {
        self.rows_per_shard
    }

    pub(super) fn shard_count(&self) -> usize {
        self.config.shard_count
    }

    pub(super) fn row_width(&self) -> usize {
        self.config.row_width
    }

    pub(super) fn ngram_size(&self) -> usize {
        self.config.ngram_size
    }

    /// Address one hash-reachable row. Padded rows are explicitly rejected.
    pub fn bf16_row_address(&self, global_row: u64) -> Result<Bf16RowAddress> {
        if global_row >= self.logical_rows {
            bail!("qwen4 PLE: row is padding or outside the table")
        }
        let row_in_shard = global_row % self.rows_per_shard;
        let shard_index = usize::try_from(global_row / self.rows_per_shard)
            .map_err(|_| error("shard index exceeds usize"))?;
        let byte_offset_in_tensor = row_in_shard
            .checked_mul(self.bf16_row_bytes)
            .ok_or_else(|| error("row byte offset overflow"))?;
        Ok(Bf16RowAddress {
            shard_index,
            row_in_shard,
            byte_offset_in_tensor,
            byte_len: self.bf16_row_bytes,
        })
    }

    /// Create independent history initialized to the model's hash EOS token.
    pub fn new_state(&self) -> Result<State<'_>> {
        let mut history = reserved(self.config.ngram_size - 1)?;
        history.resize(self.config.ngram_size - 1, self.config.eos_token_id);
        Ok(State {
            layout: self,
            history,
        })
    }
}

/// Single logical sequence state, tied to its immutable validated layout.
#[derive(Clone, Debug)]
pub struct State<'a> {
    layout: &'a Layout,
    // Raw token IDs in oldest-to-newest order, matching upstream cache contents.
    history: Vec<u32>,
}

impl State<'_> {
    pub(super) fn layout(&self) -> &Layout {
        self.layout
    }

    pub fn reset(&mut self) {
        self.history.fill(self.layout.config.eos_token_id);
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Return token-major, then n-gram-order/head-major row IDs.
    ///
    /// An EOS token still hashes its preceding history; subsequent tokens see
    /// EOS padding across that boundary. Generation stop IDs are not used here.
    /// Validation and allocation complete before state changes; failures leave
    /// the previous history intact. Empty chunks are rejected.
    pub fn hash_chunk(&mut self, tokens: &[u32]) -> Result<Vec<u64>> {
        let (rows, next) = self.preview_chunk(tokens)?;
        *self = next;
        Ok(rows)
    }

    fn check_chunk(&self, tokens: &[u32]) -> Result<usize> {
        let layout = self.layout;
        if tokens.is_empty() || tokens.len() > layout.limits.max_chunk_tokens {
            bail!("qwen4 PLE: input token count is outside caller bounds")
        }
        if tokens
            .iter()
            .any(|&token| token >= layout.config.vocab_size)
        {
            bail!("qwen4 PLE: token ID is outside the vocabulary")
        }
        let output_count = tokens
            .len()
            .checked_mul(layout.head_count)
            .ok_or_else(|| error("output ID count overflow"))?;
        if output_count > layout.limits.max_output_ids {
            bail!("qwen4 PLE: output ID count exceeds caller limit")
        }
        Ok(output_count)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn preview_cuda(
        &self,
        tokens: &[u32],
        gpu: &super::gguf_hybrid::Hybrid,
    ) -> Result<(Vec<u64>, Self)> {
        let count = self.check_chunk(tokens)?;
        let layout = self.layout;
        let (rows, history) = gpu.hash(
            &layout.config,
            &layout.constants,
            &self.history,
            tokens,
            count,
        )?;
        Ok((rows, Self { layout, history }))
    }

    /// Stage the hash history so a downstream row read can still fail atomically.
    pub(super) fn preview_chunk(&self, tokens: &[u32]) -> Result<(Vec<u64>, Self)> {
        let output_count = self.check_chunk(tokens)?;
        let layout = self.layout;
        let mut output = reserved(output_count)?;
        let mut history = reserved(self.history.len())?;
        history.extend_from_slice(&self.history);
        let eos = layout.config.eos_token_id;
        for &token in tokens {
            let mut mixed = u64::from(token) * layout.constants.multipliers[0];
            let mut crossed_eos = false;
            for shift in 1..layout.config.ngram_size {
                let prior = history[history.len() - shift];
                crossed_eos |= prior == eos;
                let prior = if crossed_eos { eos } else { prior };
                mixed ^= u64::from(prior) * layout.constants.multipliers[shift];
                let first_head = (shift - 1) * layout.config.heads_per_ngram;
                for head in first_head..first_head + layout.config.heads_per_ngram {
                    output.push(
                        mixed % layout.constants.head_vocab_sizes[head]
                            + layout.constants.head_offsets[head],
                    );
                }
            }
            history.rotate_left(1);
            let last = history.len() - 1;
            history[last] = token;
        }
        Ok((output, Self { layout, history }))
    }
}

#[cfg(test)]
#[path = "ngram_tests.rs"]
mod tests;
