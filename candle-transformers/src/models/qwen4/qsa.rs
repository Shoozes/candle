//! Standalone CPU QSA indexer for a contiguous, unpadded text sequence.

use super::bf16_projection::Projection;
use super::layer_math::{check_cpu_tensor, GroupedRmsNorm};
use candle::{bail, DType, Device, Error, Result, Tensor, D};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub hidden: usize,
    pub query_heads: usize,
    pub head_width: usize,
    pub rotary_width: usize,
    pub group_size: usize,
    pub token_budget: usize,
    pub max_tokens: usize,
    pub rms_epsilon: f64,
}

pub struct Weights {
    /// Bias-free projection with query rows followed by one raw key head.
    pub query_key: Tensor,
    pub query_norm: Tensor,
    pub key_norm: Tensor,
}

#[derive(Debug)]
pub struct Indexer {
    config: Config,
    dtype: DType,
    query_width: usize,
    selection_width: usize,
    query_key: Projection,
    query_norm: GroupedRmsNorm,
    key_norm: GroupedRmsNorm,
}

/// Completed keys and unfinished raw rows are kept in separate buffers.
#[derive(Clone)]
pub struct State<'a> {
    indexer: &'a Indexer,
    tokens: usize,
    pooled: Option<Tensor>,
    tail: Option<Tensor>,
}

#[derive(Clone)]
pub(super) struct Cache {
    tokens: usize,
    pooled: Option<Tensor>,
    tail: Option<Tensor>,
}

impl Cache {
    pub(super) fn bytes(&self) -> usize {
        [&self.pooled, &self.tail]
            .into_iter()
            .flatten()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum()
    }

    #[cfg(test)]
    pub(super) fn tensors(&self) -> (usize, Option<&Tensor>, Option<&Tensor>) {
        (self.tokens, self.pooled.as_ref(), self.tail.as_ref())
    }
}

impl Indexer {
    pub fn new(config: Config, weights: Weights) -> Result<Self> {
        Self::build(config, weights, false)
    }

    pub(super) fn from_gguf(config: Config, weights: Weights) -> Result<Self> {
        Self::build(config, weights, true)
    }

    fn build(config: Config, weights: Weights, gguf: bool) -> Result<Self> {
        let c = config;
        if c.hidden == 0
            || c.query_heads == 0
            || c.head_width == 0
            || c.rotary_width == 0
            || !c.rotary_width.is_multiple_of(2)
            || c.rotary_width > c.head_width
            || c.group_size == 0
            || c.token_budget == 0
            || c.max_tokens == 0
            || i32::try_from(c.max_tokens).is_err()
        {
            bail!("qwen4 QSA: invalid CPU head, rotary, group, budget or context geometry")
        }
        let query_width = c
            .query_heads
            .checked_mul(c.head_width)
            .ok_or_else(overflow)?;
        let projection_rows = query_width.checked_add(c.head_width).ok_or_else(overflow)?;
        let selection_width = c
            .token_budget
            .checked_add(c.group_size - 1)
            .ok_or_else(overflow)?;
        let dtype = if gguf {
            DType::F32
        } else {
            weights.query_key.dtype()
        };
        check_cpu_tensor(
            &weights.query_key,
            &[projection_rows, c.hidden],
            if gguf { DType::BF16 } else { dtype },
            "QSA query/key projection",
        )?;
        check_cpu_tensor(
            &weights.query_norm,
            &[c.head_width],
            dtype,
            "QSA query norm",
        )?;
        check_cpu_tensor(&weights.key_norm, &[c.head_width], dtype, "QSA key norm")?;
        for (tensor, stage) in [
            (&weights.query_key, "projection weight"),
            (&weights.query_norm, "query norm weight"),
            (&weights.key_norm, "key norm weight"),
        ] {
            require_finite(tensor, stage)?;
        }
        let geometry = super::layer_math::Geometry::new(1, c.head_width, dtype)?;
        let norm = |scale: Tensor| {
            if gguf {
                GroupedRmsNorm::from_gguf_scale(geometry, scale, c.rms_epsilon)
            } else {
                GroupedRmsNorm::new(1, c.head_width, &scale, c.rms_epsilon)
            }
        };
        let query_key = if gguf {
            Projection::GgufBf16(weights.query_key)
        } else {
            Projection::matmul(&weights.query_key)?
        };
        Ok(Self {
            config,
            dtype,
            query_width,
            selection_width,
            query_key,
            query_norm: norm(weights.query_norm)?,
            key_norm: norm(weights.key_norm)?,
        })
    }

    pub fn start(&self) -> State<'_> {
        State {
            indexer: self,
            tokens: 0,
            pooled: None,
            tail: None,
        }
    }

    pub(super) fn resume(
        &self,
        Cache {
            tokens,
            pooled,
            tail,
        }: Cache,
    ) -> State<'_> {
        State {
            indexer: self,
            tokens,
            pooled,
            tail,
        }
    }
}

impl State<'_> {
    pub(super) fn into_cache(self) -> Cache {
        Cache {
            tokens: self.tokens,
            pooled: self.pooled,
            tail: self.tail,
        }
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (usize, Option<&Tensor>, Option<&Tensor>) {
        (self.tokens, self.pooled.as_ref(), self.tail.as_ref())
    }

    pub fn reset(&mut self) {
        *self = self.indexer.start();
    }

    /// Return I32 KV indices of shape `[tokens, token_budget + group_size - 1]`.
    /// Indices are absolute within this sequence and unused slots are -1.
    /// Equal scores favor earlier groups. RoPE inputs must match the chunk's
    /// positions and have shape `[tokens, rotary_width]`.
    pub fn forward(&mut self, hidden: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        self.forward_with(hidden, cos, sin, |_, _| {})
    }

    pub(super) fn forward_with(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        let indexer = self.indexer;
        let c = indexer.config;
        let tokens = hidden.dim(0)?;
        let end = self.tokens.checked_add(tokens).ok_or_else(overflow)?;
        if tokens == 0 || end > c.max_tokens {
            bail!(
                "qwen4 QSA: empty chunk or context exceeds {} tokens",
                c.max_tokens
            )
        }
        check_cpu_tensor(
            hidden,
            &[tokens, c.hidden],
            indexer.dtype,
            "QSA hidden input",
        )?;
        require_finite(hidden, "hidden input")?;
        for (input, name) in [(cos, "QSA cosine"), (sin, "QSA sine")] {
            check_cpu_tensor(input, &[tokens, c.rotary_width], indexer.dtype, name)?;
            require_finite(input, name)?;
        }
        let width = indexer.selection_width;
        let selection_size = tokens.checked_mul(width).ok_or_else(overflow)?;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(selection_size)
            .map_err(Error::wrap)?;
        selected.resize(selection_size, -1i32);

        let qk = indexer.query_key.forward(hidden)?;
        observe("query_key", &qk);
        require_finite(&qk, "query/key projection")?;
        let query = qk
            .narrow(1, 0, indexer.query_width)?
            .reshape(((), c.head_width))?;
        let query =
            indexer
                .query_norm
                .forward(&query)?
                .reshape((tokens, c.query_heads, c.head_width))?;
        observe("query_norm", &query);
        let query = rotate(
            &query,
            &cos.unsqueeze(1)?,
            &sin.unsqueeze(1)?,
            c.rotary_width,
        )?;
        require_finite(&query, "rotated query")?;
        observe("query", &query);
        let keys = qk.narrow(1, indexer.query_width, c.head_width)?;
        observe("raw_keys", &keys);
        let rows = Tensor::cat(&[&keys, cos, sin], 1)?;
        let rows = match &self.tail {
            Some(tail) => Tensor::cat(&[tail, &rows], 0)?,
            None => rows,
        };
        let rows_len = rows.dim(0)?;
        let ready_rows = rows_len / c.group_size * c.group_size;
        let pooled = if ready_rows == 0 {
            self.pooled.clone()
        } else {
            let fresh = rows.narrow(0, 0, ready_rows)?.reshape((
                ready_rows / c.group_size,
                c.group_size,
                (),
            ))?;
            let means = fresh
                .narrow(2, 0, c.head_width)?
                .to_dtype(DType::F32)?
                .mean(1)?;
            observe("mean_f32", &means);
            let means = means.to_dtype(indexer.dtype)?;
            require_finite(&means, "group mean")?;
            observe("mean_cast", &means);
            let normalized = indexer.key_norm.forward(&means)?;
            observe("key_norm", &normalized);
            let group_start = fresh.narrow(1, 0, 1)?.squeeze(1)?;
            let cos = group_start.narrow(1, c.head_width, c.rotary_width)?;
            let sin = group_start.narrow(1, c.head_width + c.rotary_width, c.rotary_width)?;
            let fresh = rotate(&normalized, &cos, &sin, c.rotary_width)?;
            require_finite(&fresh, "rotated pooled keys")?;
            observe("new_pooled", &fresh);
            let all = match &self.pooled {
                Some(previous) => Tensor::cat(&[previous, &fresh], 0)?,
                None => fresh,
            };
            Some(all.detach())
        };
        let tail = if ready_rows == rows_len {
            None
        } else {
            Some(
                rows.narrow(0, ready_rows, rows_len - ready_rows)?
                    .detach()
                    .force_contiguous()?,
            )
        };

        let scoring_keys = pooled
            .as_ref()
            .map(|keys| keys.to_dtype(DType::F32)?.t())
            .transpose()?;
        for (offset, row) in selected.chunks_exact_mut(width).enumerate() {
            let visible_tokens = self.tokens + offset + 1;
            let full_groups = visible_tokens / c.group_size;
            if let Some(keys) = scoring_keys
                .as_ref()
                .filter(|_| full_groups != 0 && c.token_budget >= c.group_size)
            {
                let keys = keys.narrow(1, 0, full_groups)?;
                let dot_products = query.get(offset)?.to_dtype(DType::F32)?.matmul(&keys)?;
                // CPU ReLU can map NaN to zero.
                require_finite(&dot_products, "raw group dot product")?;
                let scores = dot_products.relu()?.sum(0)?;
                let scores = (scores / (c.head_width as f64).sqrt())?;
                observe("scores", &scores);
                let scores = scores.to_vec1::<f32>()?;
                let winners = ranked_groups(&scores, c.token_budget / c.group_size)?;
                for (&group, output) in winners.iter().zip(row.chunks_exact_mut(c.group_size)) {
                    let start = group * c.group_size;
                    for (index, token) in output.iter_mut().enumerate() {
                        *token = (start + index) as i32;
                    }
                }
            }
            for (index, token) in row[c.token_budget..]
                .iter_mut()
                .take(visible_tokens % c.group_size)
                .enumerate()
            {
                *token = (full_groups * c.group_size + index) as i32;
            }
        }
        let output = Tensor::from_vec(selected, (tokens, width), &Device::Cpu)?;
        self.pooled = pooled;
        self.tail = tail;
        self.tokens = end;
        Ok(output)
    }
}

pub(super) fn rotate(input: &Tensor, cos: &Tensor, sin: &Tensor, width: usize) -> Result<Tensor> {
    let head_width = input.dim(D::Minus1)?;
    let prefix = input.narrow(D::Minus1, 0, width)?;
    let half = width / 2;
    let first = prefix.narrow(D::Minus1, 0, half)?;
    let second = prefix.narrow(D::Minus1, half, half)?.neg()?;
    let rotated = Tensor::cat(&[&second, &first], D::Minus1)?;
    let prefix = prefix
        .broadcast_mul(cos)?
        .add(&rotated.broadcast_mul(sin)?)?;
    if width == head_width {
        Ok(prefix)
    } else {
        let suffix = input.narrow(D::Minus1, width, head_width - width)?;
        Tensor::cat(&[&prefix, &suffix], D::Minus1)
    }
}

fn require_finite(value: &Tensor, stage: &str) -> Result<()> {
    let values = value
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if values.iter().any(|value| !value.is_finite()) {
        bail!("qwen4 QSA: non-finite {stage}")
    }
    Ok(())
}

fn ranked_groups(scores: &[f32], budget: usize) -> Result<Vec<usize>> {
    if scores.iter().any(|score| !score.is_finite()) {
        bail!("qwen4 QSA: non-finite group score")
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(scores.len()).map_err(Error::wrap)?;
    ids.extend(0..scores.len());
    ids.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    ids.truncate(budget);
    Ok(ids)
}

fn overflow() -> Error {
    Error::Msg("qwen4 QSA: index or buffer size overflow".into())
}

#[cfg(test)]
#[path = "qsa_tests.rs"]
mod tests;
