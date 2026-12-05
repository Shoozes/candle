//! Qwen4 CPU Gated DeltaNet for one unpadded sequence.

use super::layer_math::{check_cpu_tensor, cpu_zeros, linear, ordered_inverse_l2, sigmoid, silu};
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

#[derive(Debug)]
pub struct Layer {
    config: Config,
    dtype: DType,
    key_features: usize,
    value_features: usize,
    conv_features: usize,
    qkv: Projection,
    z: Projection,
    beta: Projection,
    alpha_t: Tensor,
    conv_f32: Tensor,
    negative_a: Tensor,
    dt_f32: Tensor,
    norm: Tensor,
    out: Projection,
    released_bf16: bool,
}

/// Inference state uses a fixed ShortConv tail and an independent FP32 matrix
/// per value head. Successful chunks replace both together.
#[derive(Clone)]
pub struct State<'a> {
    layer: &'a Layer,
    conv: Tensor,
    recurrent: Tensor,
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
            qkv: Projection::new(&weights.qkv, config.hidden)?,
            z: Projection::ordered(&weights.z, released_bf16)?,
            beta: Projection::ordered(&weights.beta, released_bf16)?,
            alpha_t: transposed(&weights.alpha)?,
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
        })
    }

    pub fn start(&self) -> Result<State<'_>> {
        let c = self.config;
        Ok(State {
            layer: self,
            conv: cpu_zeros(c.conv_kernel, self.conv_features, self.dtype)?,
            recurrent: Tensor::zeros(
                (c.value_heads, c.key_width, c.value_width),
                DType::F32,
                &Device::Cpu,
            )?,
        })
    }

    pub(super) fn resume(&self, (conv, recurrent): Cache) -> State<'_> {
        State {
            layer: self,
            conv,
            recurrent,
        }
    }

    fn grouped_qk(&self, projected: &Tensor, query: bool) -> Result<Tensor> {
        let c = self.config;
        let tokens = projected.dim(0)?;
        let rows = projected
            .to_dtype(DType::F32)?
            .reshape((tokens, c.key_heads, c.key_width))?;
        // The prefill query norm affects reads, while the key norm also updates the cache.
        let norm = ordered_inverse_l2(
            &rows,
            c.key_width,
            self.released_bf16 && query && tokens > 1,
        )?;
        let rows = rows.broadcast_mul(&norm)?;
        let rows = if query {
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
        let input = attention.reshape(((), c.value_width))?;
        // The reference casts the normalized vector before applying the direct weight.
        let weighted = candle_nn::ops::rms_norm_slow(&input, &self.norm, c.rms_epsilon)?;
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

    fn forward_with(
        &mut self,
        input: &Tensor,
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
        let qkv = layer.qkv.forward(input)?;
        observe("qkv", &qkv);
        let z = layer.z.forward(input)?;
        observe("z", &z);
        let beta = sigmoid(&layer.beta.forward(input)?)?;
        observe("beta", &beta);
        let log_decay = layer.log_decay(&linear(input, &layer.alpha_t)?)?;
        observe("log_decay", &log_decay);

        let history = Tensor::cat(&[&self.conv, &qkv], 0)?;
        // The checkpoint cache retains K rows. A valid convolution needs K-1
        // prior rows, so skip its oldest row and emit exactly this chunk.
        let window = history
            .narrow(0, 1, input_rows)?
            .t()?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;
        let conv = window
            .conv1d(&layer.conv_f32, 0, 1, 1, layer.conv_features)?
            .to_dtype(layer.dtype)?;
        let conv = silu(&conv)?.squeeze(0)?.t()?;
        observe("shortconv", &conv);

        let q = layer.grouped_qk(&conv.narrow(1, 0, layer.key_features)?, true)?;
        let k = layer.grouped_qk(
            &conv.narrow(1, layer.key_features, layer.key_features)?,
            false,
        )?;
        let v = conv
            .narrow(1, 2 * layer.key_features, layer.value_features)?
            .to_dtype(DType::F32)?
            .reshape((tokens, c.value_heads, c.value_width))?;
        observe("query_f32", &q);
        observe("key_f32", &k);
        let beta = beta.to_dtype(DType::F32)?;
        let (attention, recurrent) = if layer.released_bf16 && tokens > 1 {
            prefill::scan(&self.recurrent, &q, &k, &v, &beta, &log_decay)?
        } else {
            scan(&self.recurrent, &q, &k, &v, &beta, &log_decay.exp()?)?
        };
        let attention = attention.to_dtype(layer.dtype)?;
        observe("attention", &attention);
        let normalized = layer.gated_norm(&attention, &z)?;
        observe("gated_norm", &normalized);
        let output = layer
            .out
            .forward(&normalized.reshape((tokens, layer.value_features))?)?;

        let next_conv = history
            .narrow(0, tokens, c.conv_kernel)?
            .detach()
            .force_contiguous()?;
        self.conv = next_conv;
        self.recurrent = recurrent.detach();
        Ok(output)
    }
}

#[path = "gdn_prefill.rs"]
mod prefill;

fn scan(
    initial: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    beta: &Tensor,
    decay: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let tokens = query.dim(0)?;
    let mut state = initial.clone();
    let mut outputs = Vec::new();
    outputs.try_reserve_exact(tokens).map_err(Error::wrap)?;
    for token in 0..tokens {
        let k = key.get(token)?.unsqueeze(2)?;
        let q = query.get(token)?.unsqueeze(2)?;
        state = state.broadcast_mul(&decay.get(token)?.unsqueeze(1)?.unsqueeze(2)?)?;
        let prediction = state.broadcast_mul(&k)?.sum(1)?;
        let delta =
            (value.get(token)? - prediction)?.broadcast_mul(&beta.get(token)?.unsqueeze(1)?)?;
        state = state.add(&k.broadcast_mul(&delta.unsqueeze(1)?)?)?;
        outputs.push(state.broadcast_mul(&q)?.sum(1)?);
    }
    Ok((Tensor::stack(&outputs, 0)?, state))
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
