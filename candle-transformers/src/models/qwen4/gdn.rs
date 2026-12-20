//! Qwen4 CPU Gated DeltaNet for one unpadded sequence.

use super::layer_math::{
    check_cpu_tensor, cpu_zeros, grouped_variance, linear, ordered_inverse_l2, sigmoid, silu,
    Geometry,
};
use candle::quantized::QTensor;
use candle::{bail, DType, Device, Error, Result, Tensor};

use super::bf16_projection::Projection;

#[cfg(test)]
#[path = "gdn_qkv.rs"]
mod qkv;

#[derive(Clone, Copy, Debug)]
pub enum OutputGate {
    Sigmoid,
    Silu,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub hidden: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub conv_kernel: usize,
    pub rms_epsilon: f32,
    pub output_gate: OutputGate,
}

pub struct Weights {
    pub qkv: Tensor,
    pub z: Tensor,
    pub beta: Tensor,
    pub alpha: Tensor,
    /// Channel, one input channel, and taps from oldest to newest.
    pub conv: Tensor,
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
    pub out: Tensor,
}

pub(super) struct GgufWeights {
    pub qkv_gate: QTensor,
    pub beta_alpha: Tensor,
    pub conv: Tensor,
    pub negative_a: Tensor,
    pub dt_bias: Tensor,
    pub norm: Tensor,
    pub out: QTensor,
}

#[derive(Debug)]
enum InputWeights {
    Split {
        qkv: Projection,
        z: Projection,
        beta: Projection,
        alpha_t: Tensor,
    },
    Gguf {
        qkv_gate: Projection,
        beta_alpha: Projection,
    },
}

#[derive(Debug)]
pub struct Layer {
    config: Config,
    dtype: DType,
    key_features: usize,
    value_features: usize,
    conv_features: usize,
    input: InputWeights,
    conv_f32: Tensor,
    negative_a: Tensor,
    dt_f32: Tensor,
    norm: Tensor,
    out: Projection,
    released_bf16: bool,
    ordered_prefill_norm: bool,
    ordered_cached_query: bool,
}

/// Inference state uses a fixed ShortConv tail and an independent FP32 matrix
/// per value head. Successful chunks replace both together.
#[derive(Clone)]
pub struct State<'a> {
    layer: &'a Layer,
    conv: Tensor,
    recurrent: Tensor,
    has_history: bool,
}

pub(super) type Cache = (Tensor, Tensor);

impl Layer {
    pub fn new(config: Config, weights: Weights) -> Result<Self> {
        Self::build(config, weights, false)
    }

    pub(super) fn new_released(config: Config, weights: Weights) -> Result<Self> {
        Self::build(config, weights, true)
    }

    fn build(config: Config, weights: Weights, released: bool) -> Result<Self> {
        let dtype = weights.qkv.dtype();
        let released_bf16 = released
            && cfg!(all(target_os = "windows", target_arch = "x86_64"))
            && dtype == DType::BF16;
        if !matches!(dtype, DType::F32 | DType::BF16)
            || config.hidden == 0
            || config.key_heads == 0
            || config.value_heads == 0
            || !config.value_heads.is_multiple_of(config.key_heads)
            || config.key_width == 0
            || config.value_width == 0
            || config.conv_kernel == 0
            || !config.rms_epsilon.is_finite()
            || config.rms_epsilon <= 0.0
        {
            bail!("qwen4 GDN: invalid CPU dtype, head geometry, kernel or epsilon")
        }
        let key_features = product(config.key_heads, config.key_width)?;
        let value_features = product(config.value_heads, config.value_width)?;
        let conv_features = product(key_features, 2)?
            .checked_add(value_features)
            .ok_or_else(shape_overflow)?;
        product(
            product(config.key_width, value_features)?,
            DType::F32.size_in_bytes(),
        )?;
        product(
            product(config.conv_kernel, conv_features)?,
            dtype.size_in_bytes(),
        )?;
        for (tensor, shape, label) in [
            (
                &weights.qkv,
                &[conv_features, config.hidden][..],
                "GDN QKV weight",
            ),
            (
                &weights.z,
                &[value_features, config.hidden],
                "GDN output gate weight",
            ),
            (
                &weights.beta,
                &[config.value_heads, config.hidden],
                "GDN beta weight",
            ),
            (
                &weights.alpha,
                &[config.value_heads, config.hidden],
                "GDN alpha weight",
            ),
            (
                &weights.conv,
                &[conv_features, 1, config.conv_kernel],
                "GDN ShortConv weight",
            ),
            (&weights.a_log, &[config.value_heads], "GDN A_log"),
            (&weights.dt_bias, &[config.value_heads], "GDN dt_bias"),
            (
                &weights.norm,
                &[config.value_width],
                "GDN direct norm weight",
            ),
            (
                &weights.out,
                &[config.hidden, value_features],
                "GDN output weight",
            ),
        ] {
            check_cpu_tensor(tensor, shape, dtype, label)?;
        }
        let transposed = |matrix: &Tensor| matrix.to_dtype(DType::F32)?.t();
        Ok(Self {
            config,
            dtype,
            key_features,
            value_features,
            conv_features,
            input: InputWeights::Split {
                qkv: Projection::new(&weights.qkv, config.hidden)?,
                z: Projection::ordered(&weights.z, released_bf16)?,
                beta: Projection::ordered(&weights.beta, released_bf16)?,
                alpha_t: transposed(&weights.alpha)?,
            },
            conv_f32: weights.conv.to_dtype(DType::F32)?,
            negative_a: weights.a_log.to_dtype(DType::F32)?.exp()?.neg()?,
            dt_f32: weights.dt_bias.to_dtype(DType::F32)?,
            norm: weights.norm,
            out: if released_bf16 {
                Projection::new(&weights.out, value_features)?
            } else {
                Projection::matmul(&weights.out)?
            },
            released_bf16,
            ordered_prefill_norm: false,
            ordered_cached_query: false,
        })
    }

    pub(super) fn from_gguf(config: Config, weights: GgufWeights) -> Result<Self> {
        // The GGUF loader admitted the tensor shapes before reading the payloads.
        let key_features = product(config.key_heads, config.key_width)?;
        let value_features = product(config.value_heads, config.value_width)?;
        let conv_features = product(key_features, 2)?
            .checked_add(value_features)
            .ok_or_else(shape_overflow)?;
        Ok(Self {
            config,
            dtype: DType::F32,
            key_features,
            value_features,
            conv_features,
            input: InputWeights::Gguf {
                qkv_gate: Projection::gguf(weights.qkv_gate),
                beta_alpha: Projection::GgufBf16(weights.beta_alpha),
            },
            conv_f32: weights
                .conv
                .reshape((conv_features, 1, config.conv_kernel))?,
            negative_a: weights.negative_a,
            dt_f32: weights.dt_bias,
            norm: weights.norm,
            out: Projection::gguf(weights.out),
            released_bf16: false,
            ordered_prefill_norm: false,
            ordered_cached_query: false,
        })
    }

    fn gguf(&self) -> bool {
        matches!(self.input, InputWeights::Gguf { .. })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        let InputWeights::Gguf {
            qkv_gate,
            beta_alpha,
        } = &mut self.input
        else {
            bail!("qwen4 CUDA: expected packed GGUF GDN inputs")
        };
        qkv_gate.offload_dense(gpu)?;
        beta_alpha.offload_dense(gpu)?;
        let bytes = self
            .conv_f32
            .elem_count()
            .checked_mul(4)
            .ok_or_else(shape_overflow)?;
        gpu.check_upload(bytes)?;
        self.conv_f32 = self.conv_f32.contiguous()?.to_device(&gpu.device)?;
        gpu.update(|s| {
            s.resident_scalar_bytes += bytes;
            s.upload_bytes += bytes as u64;
        });
        self.out.offload_dense(gpu)
    }

    fn project_input(
        &self,
        input: &Tensor,
        #[cfg(feature = "cuda")] resident: Option<&candle::cuda::cudarc::driver::CudaSlice<f32>>,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if resident.is_some()
            && !matches!(
                &self.input,
                InputWeights::Gguf {
                    qkv_gate: Projection::CudaDense(_),
                    beta_alpha: Projection::CudaDense(_),
                }
            )
        {
            bail!("qwen4 CUDA: resident GDN input requires dense projections");
        }
        match &self.input {
            InputWeights::Split {
                qkv,
                z,
                beta,
                alpha_t,
            } => Ok((
                qkv.forward(input)?,
                z.forward(input)?,
                beta.forward(input)?,
                linear(input, alpha_t)?,
            )),
            InputWeights::Gguf {
                qkv_gate,
                beta_alpha,
            } => {
                #[cfg(feature = "cuda")]
                if let (Projection::CudaDense(qkv), Projection::CudaDense(ba)) =
                    (qkv_gate, beta_alpha)
                {
                    let (qkv, z, controls) =
                        qkv.gdn_input(ba, input, self.conv_features, resident)?;
                    return Ok((
                        qkv,
                        z,
                        controls.narrow(1, 0, self.config.value_heads)?,
                        controls.narrow(1, self.config.value_heads, self.config.value_heads)?,
                    ));
                }
                let qkv_gate = qkv_gate.forward(input)?;
                let beta_alpha = beta_alpha.forward(input)?;
                Ok((
                    qkv_gate.narrow(1, 0, self.conv_features)?,
                    qkv_gate.narrow(1, self.conv_features, self.value_features)?,
                    beta_alpha.narrow(1, 0, self.config.value_heads)?,
                    beta_alpha.narrow(1, self.config.value_heads, self.config.value_heads)?,
                ))
            }
        }
    }

    pub(super) fn with_ordered_prefill_norm(mut self, enabled: bool) -> Self {
        self.ordered_prefill_norm = self.released_bf16 && enabled;
        self
    }

    pub fn start(&self) -> Result<State<'_>> {
        let c = self.config;
        Ok(State {
            layer: self,
            conv: match &self.out {
                #[cfg(feature = "cuda")]
                Projection::CudaDense(dense) => Tensor::zeros(
                    (c.conv_kernel - 1, self.conv_features),
                    self.dtype,
                    &dense.gpu.device,
                )?,
                _ => cpu_zeros(
                    c.conv_kernel - usize::from(self.gguf()),
                    self.conv_features,
                    self.dtype,
                )?,
            },
            recurrent: match &self.out {
                #[cfg(feature = "cuda")]
                Projection::CudaDense(dense) => Tensor::zeros(
                    (c.value_heads, c.value_width, c.key_width),
                    DType::F32,
                    &dense.gpu.device,
                )?
                .transpose(1, 2)?,
                _ => Tensor::zeros(
                    (c.value_heads, c.key_width, c.value_width),
                    DType::F32,
                    &Device::Cpu,
                )?,
            },
            has_history: false,
        })
    }

    pub(super) fn resume(&self, (conv, recurrent): Cache) -> State<'_> {
        State {
            layer: self,
            conv,
            recurrent,
            has_history: true,
        }
    }

    // The pinned CPU cached query uses a rounded FP32 norm and true division.
    pub(super) fn with_ordered_cached_query(mut self, enabled: bool) -> Self {
        self.ordered_cached_query = self.released_bf16 && enabled;
        self
    }

    fn grouped_qk(&self, projected: &Tensor, query: bool, cached_decode: bool) -> Result<Tensor> {
        let c = self.config;
        let tokens = projected.dim(0)?;
        #[cfg(feature = "cuda")]
        if let Projection::CudaDense(dense) = &self.out {
            return dense
                .gpu
                .normalize_heads(projected, c.key_heads, c.value_heads, c.rms_epsilon);
        }
        let rows = projected
            .to_dtype(DType::F32)?
            .reshape((tokens, c.key_heads, c.key_width))?;
        if self.gguf() {
            let width = c.key_width as f32;
            let inverse = gguf::rms_inverse(&rows, f64::from(c.rms_epsilon / width))?;
            let rows = (rows.broadcast_mul(&inverse)? * f64::from(width.sqrt().recip()))?;
            // The GGUF fused kernel tiles the key heads, unlike Safetensors' consecutive repeats.
            return rows
                .unsqueeze(1)?
                .broadcast_as((
                    tokens,
                    c.value_heads / c.key_heads,
                    c.key_heads,
                    c.key_width,
                ))?
                .reshape((tokens, c.value_heads, c.key_width));
        }
        // The prefill query norm affects reads, while the key norm also updates the cache.
        let ordered_query = query && cached_decode && self.ordered_cached_query;
        let norm = ordered_inverse_l2(
            &rows,
            c.key_width,
            self.released_bf16 && (tokens > 1 || (!query && cached_decode) || ordered_query),
        )?;
        let rows = rows.broadcast_mul(&norm)?;
        let rows = if ordered_query {
            let scale = Tensor::new((c.key_width as f64).sqrt() as f32, &Device::Cpu)?;
            rows.broadcast_div(&scale)?
        } else if query {
            (rows / (c.key_width as f64).sqrt())?
        } else {
            rows
        };
        // Each key head serves consecutive value heads.
        rows.unsqueeze(2)?
            .broadcast_as((
                tokens,
                c.key_heads,
                c.value_heads / c.key_heads,
                c.key_width,
            ))?
            .reshape((tokens, c.value_heads, c.key_width))
    }

    fn log_decay(&self, alpha: &Tensor) -> Result<Tensor> {
        let values = alpha.to_dtype(DType::F32)?.broadcast_add(&self.dt_f32)?;
        let softplus = values
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|x| if x > 20.0 { x } else { x.exp().ln_1p() })
            .collect::<Vec<_>>();
        Tensor::from_vec(softplus, values.shape(), &Device::Cpu)?.broadcast_mul(&self.negative_a)
    }

    fn gated_norm(&self, attention: &Tensor, z: &Tensor) -> Result<Tensor> {
        let c = self.config;
        #[cfg(feature = "cuda")]
        if matches!(self.out, Projection::CudaDense(_))
            && matches!(c.output_gate, OutputGate::Sigmoid)
        {
            return gguf::resident_gate(attention, z, &self.norm, c.rms_epsilon);
        }
        let input = attention.reshape(((), c.value_width))?;
        // The reference casts the normalized vector before applying the direct weight.
        let weighted = if self.gguf() {
            input
                .broadcast_mul(&gguf::rms_inverse(&input, f64::from(c.rms_epsilon))?)?
                .broadcast_mul(&self.norm)?
        } else if self.ordered_prefill_norm && attention.dim(0)? > 1 {
            let promoted = input.to_dtype(DType::F32)?;
            let geometry = Geometry::new(1, c.value_width, input.dtype())?;
            let variance = grouped_variance(&promoted.unsqueeze(1)?, geometry, true)?.squeeze(1)?;
            let sigma = (variance + c.rms_epsilon as f64)?.sqrt()?;
            promoted
                .broadcast_div(&sigma)?
                .to_dtype(input.dtype())?
                .broadcast_mul(&self.norm)?
        } else {
            candle_nn::ops::rms_norm_slow(&input, &self.norm, c.rms_epsilon)?
        };
        let z = z.reshape(((), c.value_width))?.to_dtype(DType::F32)?;
        let gate = match c.output_gate {
            OutputGate::Sigmoid => sigmoid(&z)?,
            OutputGate::Silu => silu(&z)?,
        };
        weighted
            .to_dtype(DType::F32)?
            .mul(&gate)?
            .to_dtype(self.dtype)
    }
}

impl State<'_> {
    pub(super) fn into_cache(self) -> Cache {
        (self.conv, self.recurrent)
    }

    #[cfg(test)]
    pub(super) fn cache_tensors(&self) -> (&Tensor, &Tensor) {
        (&self.conv, &self.recurrent)
    }

    pub fn reset(&mut self) -> Result<()> {
        *self = self.layer.start()?;
        Ok(())
    }

    /// Apply the causal recurrence to a contiguous logical chunk of tokens.
    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        self.forward_with(input, |_, _| {})
    }

    pub(super) fn forward_with(
        &mut self,
        input: &Tensor,
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        self.forward_impl(
            input,
            #[cfg(feature = "cuda")]
            None,
            #[cfg(feature = "cuda")]
            false,
            observe,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn resident_gpu(&self) -> Option<std::sync::Arc<super::gguf_hybrid::Hybrid>> {
        match &self.layer.out {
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
        input: &Tensor,
        resident: Option<&candle::cuda::cudarc::driver::CudaSlice<f32>>,
    ) -> Result<Tensor> {
        self.forward_impl(input, resident, true, |_, _| {})
    }

    fn forward_impl(
        &mut self,
        input: &Tensor,
        #[cfg(feature = "cuda")] resident: Option<&candle::cuda::cudarc::driver::CudaSlice<f32>>,
        #[cfg(feature = "cuda")] project_resident: bool,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        let layer = self.layer;
        let c = layer.config;
        let tokens = input.dim(0)?;
        check_cpu_tensor(input, &[tokens, c.hidden], layer.dtype, "GDN input")?;
        if tokens == 0 {
            bail!("qwen4 GDN: empty sequence chunk")
        }
        let input_rows = tokens
            .checked_add(c.conv_kernel - 1)
            .ok_or_else(shape_overflow)?;
        let (qkv, z, beta, alpha) = layer.project_input(
            input,
            #[cfg(feature = "cuda")]
            resident,
        )?;
        observe("qkv", &qkv);
        observe("z", &z);
        if layer.gguf() {
            observe("alpha", &alpha);
        }
        let beta = sigmoid(&beta)?;
        observe("beta", &beta);
        let log_decay = layer.log_decay(&alpha)?;
        observe("log_decay", &log_decay);

        let history = Tensor::cat(&[&self.conv, &qkv], 0)?;
        #[cfg(feature = "cuda")]
        let resident_output = match &layer.out {
            Projection::CudaDense(dense)
                if project_resident
                    && layer.gguf()
                    && matches!(c.output_gate, OutputGate::Sigmoid)
                    && dense.is_packed() =>
            {
                Some(dense)
            }
            _ => None,
        };
        #[cfg(feature = "cuda")]
        let mut conv_bad = None;
        // GGUF holds K-1 rows. The Safetensors cache also retains the preceding row.
        let conv = if layer.gguf() {
            match &layer.out {
                #[cfg(feature = "cuda")]
                Projection::CudaDense(dense) => {
                    if resident_output.is_some() {
                        let (conv, bad) = dense.gpu.shortconv_device(&history, &layer.conv_f32)?;
                        conv_bad = Some(bad);
                        conv
                    } else {
                        dense.gpu.shortconv(&history, &layer.conv_f32)?
                    }
                }
                _ => gguf::shortconv(&history, &layer.conv_f32)?,
            }
        } else {
            let window = history
                .narrow(0, 1, input_rows)?
                .t()?
                .unsqueeze(0)?
                .to_dtype(DType::F32)?;
            let conv = window
                .conv1d(&layer.conv_f32, 0, 1, 1, layer.conv_features)?
                .to_dtype(layer.dtype)?;
            silu(&conv)?.squeeze(0)?.t()?
        };
        observe("shortconv", &conv);

        let cached_decode = layer.released_bf16 && self.has_history && tokens == 1;
        let q = layer.grouped_qk(&conv.narrow(1, 0, layer.key_features)?, true, cached_decode)?;
        let k = layer.grouped_qk(
            &conv.narrow(1, layer.key_features, layer.key_features)?,
            false,
            cached_decode,
        )?;
        let v = conv
            .narrow(1, 2 * layer.key_features, layer.value_features)?
            .to_dtype(DType::F32)?
            .reshape((tokens, c.value_heads, c.value_width))?;
        observe("query_f32", &q);
        observe("key_f32", &k);
        let beta = beta.to_dtype(DType::F32)?;
        #[cfg(feature = "cuda")]
        let resident_result = if let Some(dense) = resident_output {
            let (context, next) =
                dense
                    .gpu
                    .scan_device(&self.recurrent, &q, &k, &v, &beta, &log_decay)?;
            let gate = super::layer_math::resident_sigmoid(&z)?;
            let bad = conv_bad
                .as_ref()
                .ok_or_else(|| candle::Error::msg("missing recurrent convolution status"))?;
            let output = dense.forward_gdn_context(
                context,
                &gate,
                &layer.norm,
                c.value_width,
                c.rms_epsilon,
                bad,
            )?;
            Some((output, next))
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let resident_result: Option<(Tensor, Tensor)> = None;
        let (output, recurrent) = if let Some(result) = resident_result {
            result
        } else {
            let (attention, recurrent) = if layer.gguf() {
                match &layer.out {
                    #[cfg(feature = "cuda")]
                    Projection::CudaDense(dense) => {
                        dense
                            .gpu
                            .scan(&self.recurrent, &q, &k, &v, &beta, &log_decay)?
                    }
                    _ => gguf::scan(&self.recurrent, &q, &k, &v, &beta, &log_decay)?,
                }
            } else if layer.released_bf16 && tokens > 1 {
                prefill::scan(&self.recurrent, &q, &k, &v, &beta, &log_decay)?
            } else {
                scan(
                    &self.recurrent,
                    &q,
                    &k,
                    &v,
                    &beta,
                    &log_decay.exp()?,
                    cached_decode,
                )?
            };
            let attention = if layer.gguf() {
                (attention * f64::from((c.value_width as f32).sqrt().recip()))?
            } else {
                attention.to_dtype(layer.dtype)?
            };
            observe("attention", &attention);
            let normalized = layer.gated_norm(&attention, &z)?;
            observe("gated_norm", &normalized);
            let output = layer
                .out
                .forward(&normalized.reshape((tokens, layer.value_features))?)?;
            if layer.gguf() {
                observe("projected", &output);
            }
            (output, recurrent)
        };

        let next_conv = history
            .narrow(0, tokens, self.conv.dim(0)?)?
            .detach()
            .force_contiguous()?;
        self.conv = next_conv;
        self.recurrent = recurrent.detach();
        self.has_history = true;
        Ok(output)
    }
}

#[path = "gdn_prefill.rs"]
mod prefill;

#[path = "gdn_gguf.rs"]
mod gguf;

fn scan(
    initial: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    beta: &Tensor,
    decay: &Tensor,
    cached_decode: bool,
) -> Result<(Tensor, Tensor)> {
    let tokens = query.dim(0)?;
    let mut state = initial.clone();
    let mut outputs = Vec::new();
    let reduce = |tensor: Tensor| {
        if cached_decode {
            decode_sum(&tensor)
        } else {
            tensor.sum(1)
        }
    };
    outputs.try_reserve_exact(tokens).map_err(Error::wrap)?;
    for token in 0..tokens {
        let k = key.get(token)?.unsqueeze(2)?;
        let q = query.get(token)?.unsqueeze(2)?;
        state = state.broadcast_mul(&decay.get(token)?.unsqueeze(1)?.unsqueeze(2)?)?;
        let prediction = reduce(state.broadcast_mul(&k)?)?;
        let delta =
            (value.get(token)? - prediction)?.broadcast_mul(&beta.get(token)?.unsqueeze(1)?)?;
        state = state.add(&k.broadcast_mul(&delta.unsqueeze(1)?)?)?;
        outputs.push(reduce(state.broadcast_mul(&q)?)?);
    }
    Ok((Tensor::stack(&outputs, 0)?, state))
}

// The pinned PyTorch CPU outer reduction sums contiguous output columns in
// panels of 16 key rows before adding panel totals. Use this first cascade
// level for complete vector groups and up to 16 panels.
fn decode_sum(input: &Tensor) -> Result<Tensor> {
    const PANEL: usize = 16;
    let (heads, keys, columns) = input.dims3()?;
    if !(PANEL..=PANEL * PANEL).contains(&keys)
        || !keys.is_multiple_of(PANEL)
        || columns == 0
        || !columns.is_multiple_of(64)
        || input.track_op()
    {
        return input.sum(1);
    }
    let values = input.flatten_all()?.to_vec1::<f32>()?;
    let mut output = vec![0f32; heads * columns];
    let mut partial = vec![0f32; columns];
    for (matrix, row) in values
        .chunks_exact(keys * columns)
        .zip(output.chunks_exact_mut(columns))
    {
        for panel in matrix.chunks_exact(PANEL * columns) {
            partial.fill(0.0);
            for terms in panel.chunks_exact(columns) {
                for (acc, &term) in partial.iter_mut().zip(terms) {
                    *acc += term;
                }
            }
            for (total, &part) in row.iter_mut().zip(&partial) {
                *total += part;
            }
        }
    }
    Tensor::from_vec(output, (heads, columns), input.device())
}

fn shape_overflow() -> Error {
    Error::Msg("qwen4 GDN: shape or state size overflow".into())
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(shape_overflow)
}

#[cfg(test)]
#[path = "gdn_tests.rs"]
mod tests;
