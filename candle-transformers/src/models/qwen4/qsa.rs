//! Standalone CPU QSA indexer for a contiguous, unpadded text sequence.

use super::bf16_projection::Projection;
use super::layer_math::{check_cpu_tensor, GroupedRmsNorm};
use candle::{bail, DType, Device, Error, Result, Tensor, D};
use rayon::prelude::*;

// Bound the score matrix independently of the Rayon pool size. The
// planner charges every live query row, including the last partial tile.
const TILES: usize = 8;

pub(super) fn scoring_rows(chunk: usize) -> usize {
    if chunk < TILES {
        1
    } else {
        chunk.min(TILES * TILES)
    }
}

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

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.query_key.offload_dense(gpu)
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
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_impl(
            hidden,
            cos,
            sin,
            #[cfg(feature = "cuda")]
            None,
            observe,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn dense_projection(
        &self,
    ) -> Result<&std::sync::Arc<super::gguf_hybrid::dense::Dense>> {
        let Projection::CudaDense(dense) = &self.indexer.query_key else {
            bail!("qwen4 CUDA: missing dense QSA index projection");
        };
        Ok(dense)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_preprojected(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        projected: &Tensor,
    ) -> Result<Tensor> {
        self.forward_impl(hidden, cos, sin, Some(projected), |_, _| {})
    }

    fn forward_impl(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        #[cfg(feature = "cuda")] projected: Option<&Tensor>,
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

        #[cfg(feature = "cuda")]
        let qk = match projected {
            Some(qk) => {
                check_cpu_tensor(
                    qk,
                    &[tokens, indexer.query_width + c.head_width],
                    indexer.dtype,
                    "QSA grouped projection",
                )?;
                qk.clone()
            }
            None => indexer.query_key.forward(hidden)?,
        };
        #[cfg(not(feature = "cuda"))]
        let qk = indexer.query_key.forward(hidden)?;
        let normalize = |norm: &GroupedRmsNorm, input: &Tensor| {
            #[cfg(feature = "cuda")]
            if projected.is_some() {
                return norm.forward_resident_cpu(input);
            }
            norm.forward(input)
        };
        observe("query_key", &qk);
        require_finite(&qk, "query/key projection")?;
        let query = qk
            .narrow(1, 0, indexer.query_width)?
            .reshape(((), c.head_width))?;
        let query = normalize(&indexer.query_norm, &query)?.reshape((
            tokens,
            c.query_heads,
            c.head_width,
        ))?;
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
            let normalized = normalize(&indexer.key_norm, &means)?;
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
        let batch = match &indexer.query_key {
            Projection::GgufBf16(_) => scoring_rows(tokens),
            #[cfg(feature = "cuda")]
            Projection::CudaDense(_) => scoring_rows(tokens),
            _ => 1,
        };
        Scoring {
            past: self.tokens,
            query: &query,
            keys: scoring_keys.as_ref(),
            config: c,
            #[cfg(feature = "cuda")]
            resident: projected.is_some(),
        }
        .fill(&mut selected, width, batch, observe)?;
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

struct Scoring<'a> {
    past: usize,
    query: &'a Tensor,
    keys: Option<&'a Tensor>,
    config: Config,
    #[cfg(feature = "cuda")]
    resident: bool,
}

// One GEMM for adjacent queries. Only completed groups as of the tile's
// last position can be present. Narrow again before validation, ranking
// and observation to preserve the causal span of each individual row.
impl Scoring<'_> {
    fn tile(&self, start: usize, n: usize, dst: &mut [i32], width: usize) -> Result<Vec<Tensor>> {
        let c = self.config;
        let past = self.past + start;
        let groups = (past + n) / c.group_size;
        let dots = match self.keys {
            Some(keys) if groups > 0 && c.token_budget >= c.group_size => {
                let keys = keys.narrow(1, 0, groups)?;
                let query = self.query.narrow(0, start, n)?.to_dtype(DType::F32)?;
                Some(
                    query
                        .flatten_to(1)?
                        .matmul(&keys)?
                        .reshape((n, c.query_heads, groups))?,
                )
            }
            _ => None,
        };
        let mut observed = Vec::with_capacity(n);
        for (i, row) in dst.chunks_exact_mut(width).enumerate() {
            let visible = past + i + 1;
            let full = visible / c.group_size;
            if let Some(dots) = dots.as_ref().filter(|_| full > 0) {
                let products = dots.get(i)?.narrow(1, 0, full)?;
                let scores = self.scores(&products)?;
                let winners =
                    ranked_groups(&scores.to_vec1::<f32>()?, c.token_budget / c.group_size)?;
                for (&group, output) in winners.iter().zip(row.chunks_exact_mut(c.group_size)) {
                    let first = group * c.group_size;
                    for (index, token) in output.iter_mut().enumerate() {
                        *token = (first + index) as i32;
                    }
                }
                observed.push(scores);
            }
            for (index, token) in row[c.token_budget..]
                .iter_mut()
                .take(visible % c.group_size)
                .enumerate()
            {
                *token = (full * c.group_size + index) as i32;
            }
        }
        Ok(observed)
    }

    fn scores(&self, products: &Tensor) -> Result<Tensor> {
        let width = self.config.head_width;
        #[cfg(feature = "cuda")]
        if self.resident && !products.track_op() {
            let scores = resident_scores(products, width)?;
            return Tensor::from_vec(scores, products.dim(1)?, &Device::Cpu);
        }
        // CPU ReLU can map NaN to zero.
        require_finite(products, "raw group dot product")?;
        products.relu()?.sum(0)? / (width as f64).sqrt()
    }

    fn fill(
        &self,
        selected: &mut [i32],
        width: usize,
        rows: usize,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<()> {
        // gemm 0.19 uses horizontal reductions for <= 16 * 16 outputs.
        // Stacking queries across this cutoff changes F32 scores. Keep
        // the original matrix shape until even the first row is larger.
        let heads = self.config.query_heads;
        let groups = (self.past + 1) / self.config.group_size;
        let rows = if heads == 1
            || groups <= 1
            || groups <= 256 / heads
            || cfg!(any(feature = "mkl", feature = "accelerate"))
        {
            1
        } else {
            rows
        };
        let tile = rows.div_ceil(TILES);
        for (b, chunk) in selected.chunks_mut(rows * width).enumerate() {
            if rows == 1 {
                for scores in self.tile(b, 1, chunk, width)? {
                    observe("scores", &scores);
                }
                continue;
            }
            let scores = chunk
                .par_chunks_mut(tile * width)
                .enumerate()
                .map(|(i, dst)| self.tile(b * rows + i * tile, dst.len() / width, dst, width))
                .collect::<Result<Vec<_>>>()?;
            for row in scores.into_iter().flatten() {
                observe("scores", &row);
            }
        }
        Ok(())
    }
}

// The resident indexer has already computed F32 dots on the host. Fold
// visible columns directly in the original head order, ignoring future
// columns in the tile even for finite checks. Keep the affine F32 scale.
#[cfg(any(test, feature = "cuda"))]
fn resident_scores(products: &Tensor, width: usize) -> Result<Vec<f32>> {
    use candle::{CpuStorage, Storage};

    let (heads, groups) = products.dims2()?;
    let (storage, layout) = products.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        bail!("qwen4 QSA: expected host F32 products")
    };
    let stride = layout.stride()[0];
    if groups == 0 || heads == 0 || layout.stride()[1] != 1 || stride < groups || width == 0 {
        bail!("qwen4 QSA: invalid group score layout")
    }
    let mut scores = vec![0f32; groups];
    let values = values.get(layout.start_offset()..).ok_or_else(overflow)?;
    let mut rows = values.chunks(stride);
    for _ in 0..heads {
        let row = rows
            .next()
            .and_then(|r| r.get(..groups))
            .ok_or_else(overflow)?;
        if row.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 QSA: non-finite raw group dot product")
        }
        for (score, &value) in scores.iter_mut().zip(row) {
            *score += value.max(0.);
        }
    }
    let scale = (1. / (width as f64).sqrt()) as f32;
    for score in &mut scores {
        *score *= scale;
    }
    Ok(scores)
}

fn ranked_groups(scores: &[f32], budget: usize) -> Result<Vec<usize>> {
    if scores.iter().any(|score| !score.is_finite()) {
        bail!("qwen4 QSA: non-finite group score")
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(scores.len()).map_err(Error::wrap)?;
    ids.extend(0..scores.len());
    let order = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b));
    // The index tie-breaker gives a total order even at the cutoff.
    if budget < ids.len() {
        ids.select_nth_unstable_by(budget, order);
        ids.truncate(budget);
    }
    ids.sort_unstable_by(order);
    Ok(ids)
}

fn overflow() -> Error {
    Error::Msg("qwen4 QSA: index or buffer size overflow".into())
}

#[cfg(test)]
#[path = "qsa_tests.rs"]
mod tests;
