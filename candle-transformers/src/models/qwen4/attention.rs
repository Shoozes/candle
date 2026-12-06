//! CPU grouped-query attention over the tokens selected by the QSA indexer.

use super::bf16_projection::Projection;
use super::gguf_router::{dot, softmax};
use super::layer_math::{check_cpu_tensor, sigmoid, Geometry, GroupedRmsNorm};
use super::qsa;
use candle::{bail, DType, Device, Error, Result, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub indexer: qsa::Config,
}

pub struct Weights {
    pub query_gate: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    pub output: Tensor,
    pub query_norm: Tensor,
    pub key_norm: Tensor,
    pub indexer: qsa::Weights,
}

pub(super) struct GgufWeights {
    pub query_gate: Projection,
    pub key: Projection,
    pub value: Projection,
    pub output: Projection,
    pub query_norm: Tensor,
    pub key_norm: Tensor,
    pub indexer: qsa::Indexer,
}

#[derive(Debug)]
pub struct Layer {
    config: Config,
    dtype: DType,
    gguf: bool,
    query_width: usize,
    query_gate: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
    query_norm: GroupedRmsNorm,
    key_norm: GroupedRmsNorm,
    indexer: qsa::Indexer,
}

#[derive(Clone)]
struct Kv {
    key: Tensor,
    value: Tensor,
}

#[derive(Clone)]
pub struct State<'a> {
    layer: &'a Layer,
    kv: Option<Kv>,
    indexer: qsa::State<'a>,
}

#[derive(Clone)]
pub(super) struct Cache {
    kv: Option<Kv>,
    indexer: qsa::Cache,
}

impl Cache {
    pub(super) fn bytes(&self) -> usize {
        self.kv.as_ref().map_or(0, |kv| {
            [&kv.key, &kv.value]
                .into_iter()
                .map(|t| t.elem_count() * t.dtype().size_in_bytes())
                .sum()
        }) + self.indexer.bytes()
    }

    #[cfg(test)]
    pub(super) fn tensors(&self) -> (Option<(&Tensor, &Tensor)>, &qsa::Cache) {
        (
            self.kv.as_ref().map(|kv| (&kv.key, &kv.value)),
            &self.indexer,
        )
    }
}

impl Layer {
    pub fn new(config: Config, weights: Weights) -> Result<Self> {
        Self::build(config, weights, false, false)
    }

    pub(super) fn new_released(
        config: Config,
        weights: Weights,
        ordered_input: bool,
    ) -> Result<Self> {
        Self::build(
            config,
            weights,
            cfg!(all(target_os = "windows", target_arch = "x86_64")),
            ordered_input,
        )
    }

    pub(super) fn from_gguf(config: Config, weights: GgufWeights) -> Result<Self> {
        let dtype = DType::F32;
        let (query_width, _, _) = widths(config, dtype)?;
        let geometry = Geometry::new(1, config.head_width, dtype)?;
        let norm =
            |scale| GroupedRmsNorm::from_gguf_scale(geometry, scale, config.indexer.rms_epsilon);
        Ok(Self {
            config,
            dtype,
            gguf: true,
            query_width,
            query_gate: weights.query_gate,
            key: weights.key,
            value: weights.value,
            output: weights.output,
            query_norm: norm(weights.query_norm)?,
            key_norm: norm(weights.key_norm)?,
            indexer: weights.indexer,
        })
    }

    fn build(
        config: Config,
        weights: Weights,
        ordered_output: bool,
        ordered_input: bool,
    ) -> Result<Self> {
        let c = config;
        let h = c.indexer.hidden;
        let dtype = weights.query_gate.dtype();
        let (query_width, gate_width, kv_width) = widths(c, dtype)?;
        for (weight, shape, name) in [
            (
                &weights.query_gate,
                [gate_width, h],
                "query/gate projection",
            ),
            (&weights.key, [kv_width, h], "key projection"),
            (&weights.value, [kv_width, h], "value projection"),
            (&weights.output, [h, query_width], "output projection"),
        ] {
            check_cpu_tensor(weight, &shape, dtype, name)?;
        }
        check_cpu_tensor(
            &weights.query_norm,
            &[c.head_width],
            dtype,
            "attention query norm",
        )?;
        check_cpu_tensor(
            &weights.key_norm,
            &[c.head_width],
            dtype,
            "attention key norm",
        )?;
        if weights.indexer.query_key.dtype() != dtype {
            bail!("qwen4 attention: indexer and attention dtypes differ")
        }
        let projection =
            |weight: &Tensor| Projection::ordered(weight, ordered_output && ordered_input);
        let norm = |weight| GroupedRmsNorm::new(1, c.head_width, weight, c.indexer.rms_epsilon);
        Ok(Self {
            config,
            dtype,
            gguf: false,
            query_width,
            query_gate: projection(&weights.query_gate)?,
            key: projection(&weights.key)?,
            value: projection(&weights.value)?,
            output: Projection::ordered(&weights.output, ordered_output)?,
            query_norm: norm(&weights.query_norm)?,
            key_norm: norm(&weights.key_norm)?,
            indexer: qsa::Indexer::new(c.indexer, weights.indexer)?,
        })
    }

    pub fn start(&self) -> State<'_> {
        State {
            layer: self,
            kv: None,
            indexer: self.indexer.start(),
        }
    }

    #[cfg(test)]
    pub(super) fn indexer(&self) -> &qsa::Indexer {
        &self.indexer
    }

    pub(super) fn resume(&self, Cache { kv, indexer }: Cache) -> State<'_> {
        State {
            layer: self,
            kv,
            indexer: self.indexer.resume(indexer),
        }
    }
}

impl State<'_> {
    pub(super) fn into_cache(self) -> Cache {
        Cache {
            kv: self.kv,
            indexer: self.indexer.into_cache(),
        }
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (Option<(&Tensor, &Tensor)>, &qsa::State<'_>) {
        (
            self.kv.as_ref().map(|kv| (&kv.key, &kv.value)),
            &self.indexer,
        )
    }

    pub fn reset(&mut self) {
        *self = self.layer.start();
    }

    pub(super) fn position(&self) -> usize {
        self.kv.as_ref().map_or(0, |kv| kv.key.dims()[0])
    }

    pub fn forward(&mut self, hidden: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        self.forward_with(hidden, cos, sin, |_, _| Ok(()))
    }

    pub(super) fn forward_with(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mut observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let layer = self.layer;
        let c = layer.config;
        let n = hidden.dim(0)?;
        let past = self.position();

        // Work against tentative index and KV states until output projection succeeds.
        let mut next_indexer = self.indexer.clone();
        let ids = next_indexer.forward(hidden, cos, sin)?;
        observe("selected_ids", &ids)?;
        let qg = layer.query_gate.forward(hidden)?;
        observe("query_gate", &qg)?;
        let qg = qg.reshape((n, c.query_heads, c.head_width * 2))?;
        let query = qg.narrow(2, 0, c.head_width)?.reshape(((), c.head_width))?;
        let gate = qg
            .narrow(2, c.head_width, c.head_width)?
            .reshape((n, layer.query_width))?;
        let query = layer
            .query_norm
            .forward(&query)?
            .reshape((n, c.query_heads, c.head_width))?;
        let key = layer.key.forward(hidden)?;
        observe("key_raw", &key)?;
        let key = key.reshape(((), c.head_width))?;
        let key = layer
            .key_norm
            .forward(&key)?
            .reshape((n, c.kv_heads, c.head_width))?;
        observe("query_norm", &query)?;
        observe("key_norm", &key)?;
        let (query, key) = if layer.gguf {
            (
                rotate_gguf(&query, cos, sin, c.indexer.rotary_width)?,
                rotate_gguf(&key, cos, sin, c.indexer.rotary_width)?,
            )
        } else {
            let cos = cos.unsqueeze(1)?;
            let sin = sin.unsqueeze(1)?;
            (
                qsa::rotate(&query, &cos, &sin, c.indexer.rotary_width)?,
                qsa::rotate(&key, &cos, &sin, c.indexer.rotary_width)?,
            )
        };
        let value = layer
            .value
            .forward(hidden)?
            .reshape((n, c.kv_heads, c.head_width))?;
        let append = |new: Tensor, old: Option<&Tensor>| -> Result<Tensor> {
            let all = match old {
                Some(old) => Tensor::cat(&[old, &new], 0)?,
                None => new,
            };
            Ok(all.detach())
        };
        let next_kv = Kv {
            key: append(key, self.kv.as_ref().map(|kv| &kv.key))?,
            value: append(value, self.kv.as_ref().map(|kv| &kv.value))?,
        };
        observe("query", &query)?;
        observe("gate", &gate)?;
        observe("keys", &next_kv.key)?;
        observe("values", &next_kv.value)?;
        let mut context = Vec::new();
        context.try_reserve_exact(n).map_err(Error::wrap)?;
        for (offset, ids) in ids.to_vec2::<i32>()?.into_iter().enumerate() {
            context.push(layer.attend(&query.get(offset)?, &next_kv, ids, past + offset + 1)?);
        }
        let context = Tensor::stack(&context, 0)?;
        observe("context", &context)?;
        let context = context.mul(&sigmoid(&gate)?)?;
        observe("gated", &context)?;
        let output = layer.output.forward(&context)?;
        self.kv = Some(next_kv);
        self.indexer = next_indexer;
        Ok(output)
    }
}

impl Layer {
    fn attend(&self, query: &Tensor, kv: &Kv, indices: Vec<i32>, visible: usize) -> Result<Tensor> {
        let c = self.config;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(indices.len())
            .map_err(Error::wrap)?;
        for index in indices {
            if index == -1 {
                continue;
            }
            if index < 0 || index as usize >= visible {
                bail!("qwen4 attention: invalid causal selection {index} at length {visible}")
            }
            selected.push(index as u32);
        }
        // Preserve the key order of the reference's masked attention reduction.
        selected.sort_unstable();
        if selected.is_empty() || selected.windows(2).any(|pair| pair[0] == pair[1]) {
            bail!("qwen4 attention: empty or duplicate selection")
        }
        let selection = Tensor::new(selected.as_slice(), &Device::Cpu)?;
        let gather = |tensor: &Tensor| {
            tensor
                .index_select(&selection, 0)?
                .transpose(0, 1)?
                .to_dtype(DType::F32)
        };
        let q = query
            .reshape((c.kv_heads, c.query_heads / c.kv_heads, c.head_width))?
            .to_dtype(DType::F32)?;
        let k = gather(&kv.key)?;
        let v = gather(&kv.value)?;
        if self.gguf {
            return attend_gguf(&q, &k, &v, &selected, visible);
        }
        let score = q
            .matmul(&k.transpose(1, 2)?)?
            .to_dtype(self.dtype)?
            .to_dtype(DType::F32)?;
        let scaled = (score * (c.head_width as f64).sqrt().recip())?.to_dtype(self.dtype)?;
        let probabilities = candle_nn::ops::softmax_last_dim(&scaled.to_dtype(DType::F32)?)?
            .to_dtype(self.dtype)?
            .to_dtype(DType::F32)?;
        probabilities
            .matmul(&v)?
            .to_dtype(self.dtype)?
            .reshape(self.query_width)
    }
}

fn rotate_gguf(input: &Tensor, cos: &Tensor, sin: &Tensor, rotary_width: usize) -> Result<Tensor> {
    let (_, heads, width) = input.dims3()?;
    let cos = cos.to_vec2::<f32>()?;
    let sin = sin.to_vec2::<f32>()?;
    let mut data = input.flatten_all()?.to_vec1::<f32>()?;
    let half = rotary_width / 2;
    for ((token, cos), sin) in data.chunks_exact_mut(heads * width).zip(&cos).zip(&sin) {
        for head in token.chunks_exact_mut(width) {
            for i in 0..half {
                let x = head[i];
                let y = head[i + half];
                // The pinned ggml CPU rotation rounds the products before combining them.
                head[i] = x * cos[i] - y * sin[i];
                head[i + half] = x * sin[i] + y * cos[i];
            }
        }
    }
    Tensor::from_vec(data, input.shape(), &Device::Cpu)
}

fn attend_gguf(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    selected: &[u32],
    visible: usize,
) -> Result<Tensor> {
    let (_, per_head, width) = query.dims3()?;
    let queries = query.flatten_all()?.to_vec1::<f32>()?;
    let keys = key.flatten_all()?.to_vec1::<f32>()?;
    let values = value.flatten_all()?.to_vec1::<f32>()?;
    // The padded ggml cache keeps partial rows in the AVX2 reduction. Masked
    // slots make every later 32-position block neutral for softmax and the dot.
    let reduction_width = gguf_reduction_width(visible)?;
    let mut probabilities = vec![0f32; reduction_width];
    let mut column = vec![0f32; reduction_width];
    let mut output = Vec::new();
    output
        .try_reserve_exact(queries.len())
        .map_err(Error::wrap)?;
    let scale = (width as f32).sqrt().recip();
    let bank_width = selected.len() * width;
    for ((queries, keys), values) in queries
        .chunks_exact(per_head * width)
        .zip(keys.chunks_exact(bank_width))
        .zip(values.chunks_exact(bank_width))
    {
        for query in queries.chunks_exact(width) {
            probabilities.fill(f32::NEG_INFINITY);
            for (&position, key) in selected.iter().zip(keys.chunks_exact(width)) {
                probabilities[position as usize] = dot(key, query) * scale;
            }
            // Keep logical positions for both the softmax reduction and the value dot.
            softmax(&mut probabilities);
            for channel in 0..width {
                for (&position, value) in selected.iter().zip(values.chunks_exact(width)) {
                    column[position as usize] = value[channel];
                }
                output.push(dot(&column, &probabilities));
            }
        }
    }
    Tensor::from_vec(output, query.elem_count(), &Device::Cpu)
}

pub(super) fn gguf_reduction_width(visible: usize) -> Result<usize> {
    visible.checked_next_multiple_of(32).ok_or_else(overflow)
}

fn overflow() -> Error {
    Error::Msg("qwen4 attention: shape overflow".into())
}

fn widths(c: Config, dtype: DType) -> Result<(usize, usize, usize)> {
    if c.kv_heads == 0
        || c.query_heads == 0
        || !c.query_heads.is_multiple_of(c.kv_heads)
        || c.head_width == 0
        || c.indexer.rotary_width > c.head_width
        || !matches!(dtype, DType::F32 | DType::BF16)
    {
        bail!("qwen4 attention: unsupported CPU head geometry or dtype")
    }
    let query = c
        .query_heads
        .checked_mul(c.head_width)
        .ok_or_else(overflow)?;
    let gate = query.checked_mul(2).ok_or_else(overflow)?;
    let kv = c.kv_heads.checked_mul(c.head_width).ok_or_else(overflow)?;
    Ok((query, gate, kv))
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
