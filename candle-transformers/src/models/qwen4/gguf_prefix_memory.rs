use super::super::attention::{gguf_reduction_width, paged};
use super::gguf_split::Parts;
use super::{gguf_ple_rows, gguf_ple_weights, ngram, Limits};
use candle::quantized::gguf_file::{Directory, Value};
use candle::{bail, Error, Result};
use std::collections::BTreeMap;

/// Memory and topology limits for a complete bounded CPU prefix.
#[derive(Clone, Copy)]
pub struct MemoryLimits {
    /// Number of decoder blocks, including block zero.
    pub blocks: usize,
    pub max_chunk_tokens: usize,
    /// Ceiling for model tensor payloads, caches, and temporary buffers.
    pub max_bytes: usize,
}

/// Conservative CPU payload admission for one prefix and one active chunk.
/// Process overhead, file caching, and outputs retained by the caller need
/// separate headroom.
#[derive(Debug, Clone, Copy)]
pub struct MemoryPlan {
    pub fixed_weight_bytes: usize,
    pub committed_cache_bytes: usize,
    pub tentative_cache_bytes: usize,
    pub peak_workspace_bytes: usize,
    pub required_bytes: usize,
    pub max_chunk_tokens: usize,
}

pub(super) fn validate_limits(memory: MemoryLimits, sequence: usize) -> Result<()> {
    if memory.blocks == 0 || memory.max_chunk_tokens == 0 || memory.max_chunk_tokens > sequence {
        bail!("qwen4 GGUF memory: expected a nonempty block range and a chunk limit within the sequence limit")
    }
    Ok(())
}

pub(in crate::models::qwen4) fn admit(
    parts: &Parts,
    limits: Limits,
    memory: MemoryLimits,
    hash: &ngram::Config,
    hash_limits: ngram::Limits,
    rows: &gguf_ple_rows::Spec,
    ple: &gguf_ple_weights::LayerSpec,
) -> Result<(MemoryPlan, usize)> {
    validate_limits(memory, limits.max_tokens)?;
    let directory = &parts[0].1;
    let dim = |name| dimension(directory, name);
    let interval = dim("full_attention_interval")?;
    let sequence = limits.max_tokens;
    let chunk = memory.max_chunk_tokens;
    if interval < 2 || memory.blocks > dim("block_count")? || sequence > dim("context_length")? {
        bail!("qwen4 GGUF memory: requested blocks or sequence exceed the admitted text topology")
    }
    let (fixed_weight_bytes, largest_block) = fixed_weights(parts, memory.blocks)?;

    let hidden = dim("embedding_length")?;
    let streams = dim("hyper_connection.count")?;
    if ple.hidden != hidden
        || ple.streams != streams
        || hash.ngram_size < 2
        || rows.convolution_kernel < 2
    {
        bail!("qwen4 GGUF memory: PLE configuration differs from the prefix geometry")
    }
    let wide = product(&[hidden, streams])?;
    let rank = sum(&[dim("hyper_connection.low_rank")?, streams])?;
    let expert_count = dim("expert_count")?;
    let expert_width = dim("expert_feed_forward_length")?;
    let shared_width = dim("expert_shared_feed_forward_length")?;

    let ngram_tail = hash.ngram_size - 1;
    let ple_kernel = rows.convolution_kernel as usize;
    let ple_context = product(&[ple_kernel - 1, hash.ngram_size])?;
    let ple_heads = product(&[ngram_tail, hash.heads_per_ngram])?;
    if chunk > hash_limits.max_chunk_tokens
        || product(&[chunk, ple_heads])? > hash_limits.max_output_ids
        || f32s(&[chunk, ple_heads, hash.row_width])? > rows.max_decoded_bytes
    {
        bail!("qwen4 GGUF memory: requested chunk exceeds the PLE hash or decoded-row budget")
    }
    let ple_cache = sum(&[
        f32s(&[ple_context, wide])?,
        product(&[ngram_tail, size_of::<u32>()])?,
    ])?;

    let recurrent_width = dim("ssm.state_size")?;
    let value_heads = dim("ssm.time_step_rank")?;
    let value_width = product(&[value_heads, recurrent_width])?;
    let conv_width = product(&[
        sum(&[product(&[2, dim("ssm.group_count")?])?, value_heads])?,
        recurrent_width,
    ])?;
    let conv_kernel = dim("ssm.conv_kernel")?;
    let recurrent_cache = sum(&[
        f32s(&[conv_kernel - 1, conv_width])?,
        f32s(&[value_width, recurrent_width])?,
    ])?;
    let indexed_blocks = memory.blocks / interval;
    let mut cache = sum(&[
        ple_cache,
        product(&[memory.blocks - indexed_blocks, recurrent_cache])?,
    ])?;
    let mut tentative = cache;

    // Charge the outer residual, the current block's hyper-connection inputs,
    // RMS (including F64 accumulation), intermediate gates, and residual merge.
    let common = f32s(&[
        chunk,
        sum(&[
            product(&[16, wide])?,
            product(&[8, hidden])?,
            product(&[8, rank])?,
        ])?,
    ])?;
    let recurrent_workspace = sum(&[
        product(&[2, recurrent_cache])?,
        f32s(&[2, conv_kernel, conv_width])?,
        f32s(&[chunk, 8, conv_width])?,
        f32s(&[chunk, 16, value_width])?,
    ])?;
    let ple_workspace = sum(&[
        f32s(&[chunk, ple_heads, hash.row_width, 4])?,
        product(&[chunk, ple_heads, size_of::<u64>(), 2])?,
        f32s(&[sum(&[chunk, ple_context])?, wide, 16])?,
        f32s(&[chunk, wide, ple_kernel, 2])?,
    ])?;
    let moe_workspace = sum(&[
        // Layer::load_experts retains the bank but stages one matrix
        // per read. Reserve one full expert for all three temporary reads.
        limits.selected_expert_bytes,
        parts.expert_staging_bytes(limits.selected_expert_bytes),
        f32s(&[chunk, 8, expert_count])?,
        f32s(&[chunk, 12, expert_width.max(shared_width)])?,
    ])?;
    let mut workspace = recurrent_workspace.max(ple_workspace).max(moe_workspace);

    if indexed_blocks != 0 {
        let ratios = match directory.metadata.get("qwen4exp.attention.compress_ratios") {
            Some(Value::Array(values)) => values,
            _ => bail!("qwen4 GGUF memory: missing attention compression ratios"),
        };
        let head_width = dim("attention.key_length")?;
        let kv_width = product(&[head_width, dim("attention.head_count_kv")?])?;
        let query_width = product(&[head_width, dim("attention.head_count")?])?;
        let index_width = dim("attention.indexer.key_length")?;
        let index_heads = dim("attention.indexer.head_count")?;
        let tail_width = sum(&[index_width, product(&[2, dim("rope.dimension_count")?])?])?;
        let budget = dim("attention.indexer.top_k")?;
        let reduction_width = gguf_reduction_width(sequence)?;
        for layer in (interval - 1..memory.blocks).step_by(interval) {
            let group = match ratios.get(layer) {
                Some(Value::U32(n)) if *n >= 2 => *n as usize,
                Some(Value::I32(n)) if *n >= 2 => *n as usize,
                _ => bail!("qwen4 GGUF memory: invalid pooled group at layer {layer}"),
            };
            let slots = sum(&[budget, group - 1])?;
            let pools = sequence / group;
            let batch = super::super::qsa::scoring_rows(chunk);
            let tail = sequence.min(group - 1);
            let pool_cache = sum(&[f32s(&[pools, index_width])?, f32s(&[tail, tail_width])?])?;
            let pages = parts.kv_pages(sequence);
            let (staged_rows, directory) = if pages.is_some() {
                // Shared sealed pages are never duplicated. Allow a new partial
                // page, both reference tables and page/allocator metadata.
                (
                    sequence.min(sum(&[chunk, paged::ROWS - 1])?),
                    product(&[sequence.div_ceil(paged::ROWS), 192])?,
                )
            } else {
                (sequence, 0)
            };
            // Only committed K/V rows shrink. Keep the F32 append, indexer,
            // gather and replay allowances for every storage format.
            let row_bytes = match pages {
                Some(storage) => product(&[
                    storage.row_bytes(head_width)?,
                    dim("attention.head_count_kv")?,
                ])?,
                None => f32s(&[kv_width])?,
            };
            let index_cache = sum(&[pool_cache, directory, f32s(&[2, staged_rows, kv_width])?])?;
            cache = sum(&[
                cache,
                pool_cache,
                directory,
                product(&[2, sequence, row_bytes])?,
            ])?;
            tentative = sum(&[tentative, index_cache])?;
            // Cover the append/rotation buffers, per-chunk IDs and per-row
            // scores, and K/V gather and masked reduction at maximum visibility.
            let qsa_workspace = sum(&[
                product(&[2, index_cache])?,
                f32s(&[chunk, 12, query_width])?,
                f32s(&[chunk, 8, kv_width])?,
                f32s(&[chunk, 12, index_width, index_heads])?,
                f32s(&[sum(&[chunk, tail])?, 8, tail_width])?,
                product(&[chunk, 4, slots, size_of::<i32>()])?,
                f32s(&[batch, pools, 8, index_heads])?,
                product(&[batch, pools, size_of::<usize>()])?,
                f32s(&[6, sequence.min(slots), kv_width])?,
                f32s(&[2, reduction_width])?,
            ])?;
            workspace = workspace.max(qsa_workspace);
        }
    }

    // Fixed loading may briefly hold packed storage, its raw bytes, and a
    // converted/concatenated tensor. It runs before any session caches exist.
    let load_workspace = product(&[2, largest_block])?.max(1024 * 1024);
    let peak_workspace_bytes = sum(&[common, workspace])?.max(load_workspace);
    let required_bytes = sum(&[fixed_weight_bytes, cache, tentative, peak_workspace_bytes])?;
    if required_bytes > memory.max_bytes {
        bail!(
            "qwen4 GGUF memory: prefix requires {required_bytes} bytes, budget is {}",
            memory.max_bytes
        )
    }
    Ok((
        MemoryPlan {
            fixed_weight_bytes,
            committed_cache_bytes: cache,
            tentative_cache_bytes: tentative,
            peak_workspace_bytes,
            required_bytes,
            max_chunk_tokens: chunk,
        },
        interval,
    ))
}

fn fixed_weights(parts: &Parts, blocks: usize) -> Result<(usize, usize)> {
    let mut by_layer = BTreeMap::new();
    for (_, directory) in parts.iter() {
        for (name, info) in &directory.tensor_infos {
            let Some((layer, role)) = name
                .strip_prefix("blk.")
                .and_then(|name| name.split_once('.'))
            else {
                continue;
            };
            let Some(layer) = layer.parse::<usize>().ok().filter(|layer| *layer < blocks) else {
                continue;
            };
            if matches!(
                role,
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
            ) {
                continue;
            }
            let packed = info.packed_size()?;
            let resident = if role == "ple_conv1d.weight" {
                // BF16 convolution coefficients are converted to F32 by the PLE loader.
                product(&[2, packed])?
            } else {
                packed
            };
            let bytes = by_layer.entry(layer).or_insert(0);
            *bytes = sum(&[*bytes, resident])?;
        }
    }
    if by_layer.len() != blocks {
        bail!("qwen4 GGUF memory: missing fixed tensors in the requested block range")
    }
    let total = by_layer.values().try_fold(0usize, |sum, &bytes| {
        sum.checked_add(bytes).ok_or_else(overflow)
    })?;
    Ok((total, by_layer.into_values().max().unwrap_or(0)))
}

pub(in crate::models::qwen4) fn dimension(directory: &Directory, name: &str) -> Result<usize> {
    let key = format!("qwen4exp.{name}");
    match directory.metadata.get(&key) {
        Some(Value::U32(value)) if *value != 0 => Ok(*value as usize),
        _ => bail!("qwen4 GGUF memory: expected positive U32 {key}"),
    }
}

fn f32s(factors: &[usize]) -> Result<usize> {
    product(factors)?
        .checked_mul(size_of::<f32>())
        .ok_or_else(overflow)
}

pub(in crate::models::qwen4) fn product(factors: &[usize]) -> Result<usize> {
    factors.iter().try_fold(1usize, |n, &factor| {
        n.checked_mul(factor).ok_or_else(overflow)
    })
}

pub(in crate::models::qwen4) fn sum(terms: &[usize]) -> Result<usize> {
    terms
        .iter()
        .try_fold(0usize, |n, &term| n.checked_add(term).ok_or_else(overflow))
}

fn overflow() -> Error {
    Error::msg("qwen4 GGUF memory: byte count overflow")
}
