//! Grouped-query attention over the tokens selected by the QSA indexer.

use super::bf16_projection::Projection;
use super::gguf_router::{dot, fold_dot_lanes, selected_softmax, softmax};
use super::layer_math::{check_cpu_tensor, sigmoid, Geometry, GroupedRmsNorm};
use super::qsa;
use candle::{bail, DType, Device, Error, Result, Tensor};

#[path = "gguf_kv.rs"]
pub(super) mod paged;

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
    paged: Option<paged::KvStorage>,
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
enum Kv {
    Dense { key: Tensor, value: Tensor },
    Paged(paged::Pages<f32>),
    Half(paged::Pages<half::f16>),
    Q8(paged::Pages<u8>),
}

impl Kv {
    fn len(&self) -> usize {
        match self {
            Self::Dense { key, .. } => key.dims()[0],
            Self::Paged(pages) => pages.len,
            Self::Half(pages) => pages.len,
            Self::Q8(pages) => pages.len,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Dense { key, value } => [key, value]
                .into_iter()
                .map(|t| t.elem_count() * t.dtype().size_in_bytes())
                .sum(),
            Self::Paged(pages) => pages.bytes(),
            Self::Half(pages) => pages.bytes(),
            Self::Q8(pages) => pages.bytes(),
        }
    }

    #[cfg(test)]
    fn tensors(&self) -> (&Tensor, &Tensor) {
        match self {
            Self::Dense { key, value } => (key, value),
            Self::Paged(pages) => pages.tensors(),
            Self::Half(pages) => pages.tensors(),
            Self::Q8(pages) => pages.tensors(),
        }
    }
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
        self.kv.as_ref().map_or(0, Kv::bytes) + self.indexer.bytes()
    }

    #[cfg(test)]
    pub(super) fn tensors(&self) -> (Option<(&Tensor, &Tensor)>, &qsa::Cache) {
        (self.kv.as_ref().map(Kv::tensors), &self.indexer)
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

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.indexer.offload(gpu)?;
        self.query_gate.offload_dense(gpu)?;
        self.key.offload_dense(gpu)?;
        self.value.offload_dense(gpu)?;
        self.output.offload_dense(gpu)?;
        self.paged.get_or_insert(paged::KvStorage::F32);
        Ok(())
    }

    pub(super) fn from_gguf(
        config: Config,
        weights: GgufWeights,
        paged: Option<paged::KvStorage>,
    ) -> Result<Self> {
        let dtype = DType::F32;
        let (query_width, _, _) = widths(config, dtype)?;
        let geometry = Geometry::new(1, config.head_width, dtype)?;
        let norm =
            |scale| GroupedRmsNorm::from_gguf_scale(geometry, scale, config.indexer.rms_epsilon);
        Ok(Self {
            config,
            dtype,
            gguf: true,
            paged,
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
            paged: None,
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
        (self.kv.as_ref().map(Kv::tensors), &self.indexer)
    }

    pub fn reset(&mut self) {
        *self = self.layer.start();
    }

    pub(super) fn position(&self) -> usize {
        self.kv.as_ref().map_or(0, Kv::len)
    }

    pub fn forward(&mut self, hidden: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        self.forward_with(hidden, cos, sin, |_, _| Ok(()))
    }

    pub(super) fn forward_with(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.forward_impl(
            hidden,
            cos,
            sin,
            #[cfg(feature = "cuda")]
            None,
            #[cfg(feature = "cuda")]
            false,
            observe,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn resident_gpu(&self) -> Option<std::sync::Arc<super::gguf_hybrid::Hybrid>> {
        match &self.layer.query_gate {
            Projection::CudaDense(dense)
                if dense.gpu.options.batched_iq && dense.gpu.options.fused_residual =>
            {
                Some(dense.gpu.clone())
            }
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_resident(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        resident: Option<&candle::cuda::cudarc::driver::CudaSlice<f32>>,
        project_resident: bool,
        observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let (
            Projection::CudaDense(query),
            Projection::CudaDense(key),
            Projection::CudaDense(value),
        ) = (&self.layer.query_gate, &self.layer.key, &self.layer.value)
        else {
            bail!("qwen4 CUDA: resident QSA requires dense projections");
        };
        let (query, key, value) = (query.clone(), key.clone(), value.clone());
        let index = self.indexer.dense_projection()?.clone();
        query.with_qsa_input(hidden, resident, |input| {
            let projections = query.qsa_group(
                [index.as_ref(), query.as_ref(), key.as_ref(), value.as_ref()],
                hidden,
                input,
            )?;
            self.forward_impl(
                hidden,
                cos,
                sin,
                Some(&projections),
                project_resident,
                observe,
            )
        })
    }

    fn forward_impl(
        &mut self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        #[cfg(feature = "cuda")] grouped: Option<&[Tensor; 4]>,
        #[cfg(feature = "cuda")] project_resident: bool,
        mut observe: impl FnMut(&'static str, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let layer = self.layer;
        let c = layer.config;
        let n = hidden.dim(0)?;
        let past = self.position();

        // Work against tentative index and KV states until output projection succeeds.
        let mut next_indexer = self.indexer.clone();
        #[cfg(feature = "cuda")]
        let ids = if let Some(grouped) = grouped {
            next_indexer.forward_preprojected(hidden, cos, sin, &grouped[0])?
        } else {
            next_indexer.forward(hidden, cos, sin)?
        };
        #[cfg(not(feature = "cuda"))]
        let ids = next_indexer.forward(hidden, cos, sin)?;
        observe("selected_ids", &ids)?;
        let project = |_index: usize, projection: &Projection| {
            #[cfg(feature = "cuda")]
            if let Some(grouped) = grouped {
                return Ok(grouped[_index].clone());
            }
            projection.forward(hidden)
        };
        let normalize = |norm: &GroupedRmsNorm, input: &Tensor| {
            #[cfg(feature = "cuda")]
            if grouped.is_some() {
                return norm.forward_resident_cpu(input);
            }
            norm.forward(input)
        };
        let qg = project(1, &layer.query_gate)?;
        observe("query_gate", &qg)?;
        let qg = qg.reshape((n, c.query_heads, c.head_width * 2))?;
        let query = qg.narrow(2, 0, c.head_width)?.reshape(((), c.head_width))?;
        let gate = qg
            .narrow(2, c.head_width, c.head_width)?
            .reshape((n, layer.query_width))?;
        let query =
            normalize(&layer.query_norm, &query)?.reshape((n, c.query_heads, c.head_width))?;
        let key = project(2, &layer.key)?;
        observe("key_raw", &key)?;
        let key = key.reshape(((), c.head_width))?;
        let key = normalize(&layer.key_norm, &key)?.reshape((n, c.kv_heads, c.head_width))?;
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
        let value = project(3, &layer.value)?.reshape((n, c.kv_heads, c.head_width))?;
        let mut next_kv = match &self.kv {
            Some(Kv::Paged(history)) => {
                Kv::Paged(paged::Pages::append(Some(history), &key, &value)?)
            }
            Some(Kv::Half(history)) => Kv::Half(paged::Pages::append(Some(history), &key, &value)?),
            Some(Kv::Q8(history)) => Kv::Q8(paged::Pages::append(Some(history), &key, &value)?),
            None if layer.paged == Some(paged::KvStorage::Q8_0) => {
                Kv::Q8(paged::Pages::append(None, &key, &value)?)
            }
            None if layer.paged == Some(paged::KvStorage::F16) => {
                Kv::Half(paged::Pages::append(None, &key, &value)?)
            }
            None if layer.paged.is_some() => Kv::Paged(paged::Pages::append(None, &key, &value)?),
            Some(Kv::Dense { key: k, value: v }) => Kv::Dense {
                key: Tensor::cat(&[k, &key], 0)?.detach(),
                value: Tensor::cat(&[v, &value], 0)?.detach(),
            },
            None => Kv::Dense {
                key: key.detach(),
                value: value.detach(),
            },
        };
        observe("query", &query)?;
        observe("gate", &gate)?;
        if let Kv::Dense { key, value } = &next_kv {
            observe("keys", key)?;
            observe("values", value)?;
        }
        #[cfg(feature = "cuda")]
        if project_resident && grouped.is_some() {
            if let (Projection::CudaDense(query_weight), Projection::CudaDense(output_weight)) =
                (&layer.query_gate, &layer.output)
            {
                if output_weight.is_packed() {
                    let gpu = &query_weight.gpu;
                    let output = match &mut next_kv {
                        Kv::Paged(pages) => Some(pages.attend_projected(
                            gpu,
                            &query,
                            &ids,
                            past,
                            &gate,
                            output_weight,
                        )?),
                        Kv::Half(pages) => Some(pages.attend_projected(
                            gpu,
                            &query,
                            &ids,
                            past,
                            &gate,
                            output_weight,
                        )?),
                        Kv::Q8(pages) => Some(pages.attend_projected(
                            gpu,
                            &query,
                            &ids,
                            past,
                            &gate,
                            output_weight,
                        )?),
                        Kv::Dense { .. } => None,
                    };
                    if let Some(output) = output {
                        self.kv = Some(next_kv);
                        self.indexer = next_indexer;
                        return Ok(output);
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        let overlapped_gate = grouped.is_some().then_some(&gate);
        let (context, prepared_gate) = match (&layer.query_gate, &mut next_kv) {
            #[cfg(feature = "cuda")]
            (Projection::CudaDense(dense), Kv::Paged(pages)) => {
                pages.attend_cuda(&dense.gpu, &query, &ids, past, overlapped_gate)?
            }
            #[cfg(feature = "cuda")]
            (Projection::CudaDense(dense), Kv::Half(pages)) => {
                pages.attend_cuda(&dense.gpu, &query, &ids, past, overlapped_gate)?
            }
            #[cfg(feature = "cuda")]
            (Projection::CudaDense(dense), Kv::Q8(pages)) => {
                pages.attend_cuda(&dense.gpu, &query, &ids, past, overlapped_gate)?
            }
            _ => {
                let mut context = Vec::new();
                let mut gathered = paged::Selection::default();
                context.try_reserve_exact(n).map_err(Error::wrap)?;
                for (offset, ids) in ids.to_vec2::<i32>()?.into_iter().enumerate() {
                    context.push(layer.attend(
                        &query.get(offset)?,
                        &next_kv,
                        ids,
                        past + offset + 1,
                        &mut gathered,
                    )?);
                }
                (Tensor::stack(&context, 0)?, None)
            }
        };
        observe("context", &context)?;
        let gate = match prepared_gate {
            Some(value) => value,
            None => sigmoid(&gate)?,
        };
        let context = context.mul(&gate)?;
        observe("gated", &context)?;
        let output = layer.output.forward(&context)?;
        self.kv = Some(next_kv);
        self.indexer = next_indexer;
        Ok(output)
    }
}

impl Layer {
    fn attend(
        &self,
        query: &Tensor,
        kv: &Kv,
        indices: Vec<i32>,
        visible: usize,
        gathered: &mut paged::Selection,
    ) -> Result<Tensor> {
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
        let q = query
            .reshape((c.kv_heads, c.query_heads / c.kv_heads, c.head_width))?
            .to_dtype(DType::F32)?;
        let (key, value) = match kv {
            Kv::Dense { key, value } => (key, value),
            Kv::Paged(pages) => {
                pages.gather(&selected, gathered)?;
                return attend_gguf_rows(&q, &gathered.keys, &gathered.values, &selected, visible);
            }
            Kv::Half(pages) => {
                pages.gather(&selected, gathered)?;
                return attend_gguf_rows(&q, &gathered.keys, &gathered.values, &selected, visible);
            }
            Kv::Q8(pages) => {
                pages.gather(&selected, gathered)?;
                return attend_gguf_rows(&q, &gathered.keys, &gathered.values, &selected, visible);
            }
        };
        let selection = Tensor::new(selected.as_slice(), &Device::Cpu)?;
        let gather = |tensor: &Tensor| {
            tensor
                .index_select(&selection, 0)?
                .transpose(0, 1)?
                .to_dtype(DType::F32)
        };
        let k = gather(key)?;
        let v = gather(value)?;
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
    let keys = key.flatten_all()?.to_vec1::<f32>()?;
    let values = value.flatten_all()?.to_vec1::<f32>()?;
    attend_gguf_rows(query, &keys, &values, selected, visible)
}

fn attend_gguf_rows(
    query: &Tensor,
    keys: &[f32],
    values: &[f32],
    selected: &[u32],
    visible: usize,
) -> Result<Tensor> {
    let (_, per_head, width) = query.dims3()?;
    let queries = query.flatten_all()?.to_vec1::<f32>()?;
    // The padded ggml cache keeps partial rows in the AVX2 reduction. Masked
    // slots make every later 32-position block neutral for softmax and the dot.
    let reduction_width = gguf_reduction_width(visible)?;
    let mut probabilities = vec![0f32; reduction_width];
    let mut scratch = vec![0f32; reduction_width];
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
        let finite_values = values.iter().all(|value| value.is_finite());
        for query in queries.chunks_exact(width) {
            probabilities.fill(f32::NEG_INFINITY);
            for (&position, key) in selected.iter().zip(keys.chunks_exact(width)) {
                probabilities[position as usize] = dot(key, query) * scale;
            }
            let finite_scores = selected
                .iter()
                .all(|&position| probabilities[position as usize].is_finite());
            if finite_scores && finite_values && selected.len() <= reduction_width / 4 {
                selected_softmax(&mut probabilities, selected);
            } else {
                softmax(&mut probabilities);
            }
            if finite_scores && finite_values {
                sparse_gguf_values(
                    values,
                    selected,
                    &probabilities,
                    width,
                    &mut scratch,
                    &mut output,
                );
            } else {
                // Preserve the dense arithmetic for exceptional values and scores.
                scratch.fill(0.0);
                for channel in 0..width {
                    for (&position, value) in selected.iter().zip(values.chunks_exact(width)) {
                        scratch[position as usize] = value[channel];
                    }
                    output.push(dot(&scratch, &probabilities));
                }
            }
        }
    }
    Tensor::from_vec(output, query.elem_count(), &Device::Cpu)
}

fn sparse_gguf_values(
    values: &[f32],
    selected: &[u32],
    probabilities: &[f32],
    width: usize,
    scratch: &mut [f32],
    output: &mut Vec<f32>,
) {
    // Process channels in tiles so the existing padded-column budget also
    // covers the 32 accumulators per channel. Each lane sees its selected
    // positions in the same order as the dense ggml value dot.
    let max_tile = (scratch.len() / 32).min(width);
    for start in (0..width).step_by(max_tile) {
        let tile = max_tile.min(width - start);
        let lanes = &mut scratch[..32 * tile];
        lanes.fill(0.0);
        let mut next = [0; 32];
        for (&position, row) in selected.iter().zip(values.chunks_exact(width)) {
            let position = position as usize;
            let lane = position % 32;
            let sums = &mut lanes[lane * tile..(lane + 1) * tile];
            if position > next[lane] {
                // Masked +0 products leave nonzero sums alone and clear -0.
                for sum in &mut *sums {
                    *sum += 0.0;
                }
            }
            let factor = probabilities[position];
            for (sum, &value) in sums.iter_mut().zip(&row[start..start + tile]) {
                *sum = value.mul_add(factor, *sum);
            }
            next[lane] = position + 32;
        }
        for (lane, &position) in next.iter().enumerate() {
            if position < probabilities.len() {
                for sum in &mut lanes[lane * tile..(lane + 1) * tile] {
                    *sum += 0.0;
                }
            }
        }
        for channel in 0..tile {
            output.push(fold_dot_lanes(|lane| lanes[lane * tile + channel]));
        }
    }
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
