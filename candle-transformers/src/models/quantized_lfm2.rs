use crate::quantized_nn::RmsNorm;
use crate::utils::repeat_kv;
use candle::quantized::gguf_file;
use candle::quantized::QMatMul;
use candle::{bail, DType, Device, IndexOp, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Module};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

mod embedding;
mod lora;
pub(crate) mod mixer;
mod shortconv;
use embedding::TokenEmbedding;
pub use embedding::{Lfm2EmbeddingLoadMode, Lfm2EmbeddingStorage};
use lora::{AdaptedLinear, PreparedPair};
pub use lora::{Lfm2LoraAdapter, Lfm2LoraPair, Lfm2LoraTarget};

fn get_qtensor<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    reader: &mut R,
    device: &Device,
    names: &[String],
) -> Result<candle::quantized::QTensor> {
    for name in names {
        if ct.tensor_infos.contains_key(name) {
            return ct.tensor(reader, name, device);
        }
    }
    bail!("cannot find tensor info for {}", names.join(" | "))
}

fn get_dequantized<R: std::io::Seek + std::io::Read>(
    ct: &gguf_file::Content,
    reader: &mut R,
    device: &Device,
    names: &[String],
) -> Result<Tensor> {
    get_qtensor(ct, reader, device, names)?.dequantize(device)
}

#[derive(Debug, Clone)]
struct Mlp {
    w1: AdaptedLinear,
    w2: AdaptedLinear,
    w3: AdaptedLinear,
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let w1 = self.w1.forward(xs)?;
        let w3 = self.w3.forward(xs)?;
        self.w2.forward(&(candle_nn::ops::silu(&w1)? * w3)?)
    }
}

#[derive(Debug, Clone)]
struct AttentionLayer {
    wq: AdaptedLinear,
    wk: AdaptedLinear,
    wv: AdaptedLinear,
    wo: AdaptedLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
    neg_inf: Tensor,
    kv_cache: Option<(Tensor, Tensor)>,
    span_attn: tracing::Span,
    span_rot: tracing::Span,
}

#[derive(Debug, Clone)]
struct ShortConvLayer {
    in_proj: AdaptedLinear,
    out_proj: AdaptedLinear,
    conv: Tensor,
    l_cache: usize,
    cache: Option<Tensor>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum LayerKind {
    Attention(AttentionLayer),
    ShortConv(ShortConvLayer),
}

#[derive(Debug, Clone)]
struct LayerWeights {
    operator_norm: RmsNorm,
    ffn_norm: RmsNorm,
    mlp: Mlp,
    kind: LayerKind,
    span_mlp: tracing::Span,
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    let m = mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)?;
    Ok(m)
}

fn precomput_freqs_cis(
    head_dim: usize,
    freq_base: f32,
    context_length: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, context_length as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((context_length, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    let cos = idx_theta.cos()?;
    let sin = idx_theta.sin()?;
    Ok((cos, sin))
}

impl AttentionLayer {
    fn apply_rotary_emb(
        &self,
        x: &Tensor,
        index_pos: usize,
        rotate: impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let _enter = self.span_rot.enter();
        let (_b, _n, seq_len, _d) = x.dims4()?;
        let cos = self.cos.narrow(0, index_pos, seq_len)?;
        let sin = self.sin.narrow(0, index_pos, seq_len)?;
        rotate(&x.contiguous()?, &cos, &sin)
    }

    fn forward(&mut self, xs: &Tensor, mask: Option<&Tensor>, index_pos: usize) -> Result<Tensor> {
        self.forward_with(
            xs,
            mask,
            index_pos,
            (QMatMul::forward, QMatMul::forward),
            (RmsNorm::forward, candle_nn::rotary_emb::rope),
            |_, _, _, _| Ok(None),
        )
    }

    fn forward_with(
        &mut self,
        xs: &Tensor,
        mask: Option<&Tensor>,
        index_pos: usize,
        (project, project_output): (
            impl Fn(&QMatMul, &Tensor) -> Result<Tensor> + Copy,
            impl Fn(&QMatMul, &Tensor) -> Result<Tensor>,
        ),
        (norm, rotate): (
            impl Fn(&RmsNorm, &Tensor) -> Result<Tensor>,
            impl Fn(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
        ),
        attend: impl Fn(&Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<Option<Tensor>>,
    ) -> Result<Tensor> {
        let _enter = self.span_attn.enter();
        let (b_sz, seq_len, n_embd) = xs.dims3()?;

        let q = self.wq.forward_with(xs, project)?;
        let k = self.wk.forward_with(xs, project)?;
        let v = self.wv.forward_with(xs, project)?;

        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = norm(&self.q_norm, &q.contiguous()?)?;
        let k = norm(&self.k_norm, &k.contiguous()?)?;

        let q = self.apply_rotary_emb(&q, index_pos, &rotate)?;
        let k = self.apply_rotary_emb(&k, index_pos, rotate)?;

        let (k, v) = match &self.kv_cache {
            None => (k, v),
            Some((k_cache, v_cache)) => {
                if index_pos == 0 {
                    (k, v)
                } else {
                    let k = Tensor::cat(&[k_cache, &k], 2)?;
                    let v = Tensor::cat(&[v_cache, &v], 2)?;
                    (k, v)
                }
            }
        };
        self.kv_cache = Some((k.clone(), v.clone()));

        let y = match attend(&q, &k, &v, mask)? {
            Some(y) => y,
            None => self.stock_attention(&q, k, v, mask)?,
        };
        let y = y.transpose(1, 2)?.reshape(&[b_sz, seq_len, n_embd])?;
        self.wo.forward_with(&y, project_output)
    }

    fn stock_attention(
        &self,
        q: &Tensor,
        k: Tensor,
        v: Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let k = repeat_kv(k, self.n_head / self.n_kv_head)?;
        let v = repeat_kv(v, self.n_head / self.n_kv_head)?;

        let att = (q.matmul(&k.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = match mask {
            None => att,
            Some(mask) => {
                let mask = mask.broadcast_as(att.shape())?;
                masked_fill(&att, &mask, &self.neg_inf)?
            }
        };
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        att.matmul(&v.contiguous()?)
    }
}

impl ShortConvLayer {
    fn forward(&mut self, xs: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.forward_with(xs, index_pos, (QMatMul::forward, QMatMul::forward), false)
    }

    fn forward_with(
        &mut self,
        xs: &Tensor,
        index_pos: usize,
        (project_input, project_output): (
            impl FnOnce(&QMatMul, &Tensor) -> Result<Tensor>,
            impl FnOnce(&QMatMul, &Tensor) -> Result<Tensor>,
        ),
        ordered_cpu_taps: bool,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, hidden) = xs.dims3()?;
        let ordered_cpu_taps = ordered_cpu_taps && xs.device().is_cpu() && xs.dtype() == DType::F32;
        let bcx = self
            .in_proj
            .forward_with(xs, project_input)?
            .transpose(1, 2)?;
        let b = bcx.narrow(1, 0, hidden)?;
        let c = bcx.narrow(1, hidden, hidden)?;
        let x = bcx.narrow(1, 2 * hidden, hidden)?;
        let bx = (b * &x)?.contiguous()?;

        // conv_weight shape -> [hidden, l_cache]
        let mut conv_weight = self.conv.clone();
        if conv_weight.dims().len() == 3 {
            conv_weight = conv_weight.squeeze(1)?;
        } else if hidden != self.l_cache && conv_weight.dims() == [self.l_cache, hidden] {
            conv_weight = conv_weight.t()?;
        }
        let conv_weight = conv_weight.contiguous()?;
        let cached_state = if index_pos > 0 {
            self.cache.clone()
        } else {
            None
        };

        let mut conv_out = if seq_len == 1 && !ordered_cpu_taps {
            let mut state = if let Some(cache) = cached_state {
                cache
            } else {
                Tensor::zeros((b_sz, hidden, self.l_cache), bx.dtype(), bx.device())?
            };

            if self.l_cache > 1 {
                let tail = state.narrow(2, 1, self.l_cache - 1)?;
                state = Tensor::cat(&[tail, bx.clone()], 2)?;
            } else {
                state = bx.clone();
            }
            self.cache = Some(state.clone());

            (state * &conv_weight.unsqueeze(0)?)?
                .sum_keepdim(2)?
                .contiguous()?
        } else {
            let (conv_input, prefix_len) = match cached_state {
                Some(state) if self.l_cache > 1 => (
                    Tensor::cat(&[state.narrow(2, 1, self.l_cache - 1)?, bx.clone()], 2)?,
                    self.l_cache - 1,
                ),
                _ => (bx.clone(), 0),
            };
            let conv = Conv1d::new(
                conv_weight
                    .reshape((hidden, 1, self.l_cache))?
                    .contiguous()?,
                None,
                Conv1dConfig {
                    padding: self.l_cache.saturating_sub(1),
                    groups: hidden,
                    ..Default::default()
                },
            );
            let out = if ordered_cpu_taps
                || (conv_input.device().is_cuda() && conv_input.dtype() == DType::F32)
            {
                shortconv::causal_depthwise(&conv_input, &conv_weight)?
            } else {
                conv.forward(&conv_input.contiguous()?)?
            }
            .narrow(2, prefix_len, seq_len)?;

            if self.l_cache > 0 {
                let cur_len = conv_input.dim(2)?;
                let start = cur_len.saturating_sub(self.l_cache);
                let mut cache_src = conv_input.narrow(2, start, cur_len - start)?;
                if cache_src.dims3()?.2 < self.l_cache {
                    let pad = self.l_cache - cache_src.dims3()?.2;
                    let zeros =
                        Tensor::zeros((b_sz, hidden, pad), cache_src.dtype(), cache_src.device())?;
                    cache_src = Tensor::cat(&[zeros, cache_src], 2)?;
                }
                self.cache = Some(cache_src);
            }

            out
        };

        conv_out = (c * &conv_out)?;
        let conv_out = conv_out.transpose(1, 2)?.contiguous()?;
        self.out_proj.forward_with(&conv_out, project_output)
    }
}

pub struct ModelWeights {
    tok_embeddings: TokenEmbedding,
    layers: Vec<LayerWeights>,
    norm: RmsNorm,
    output: QMatMul,
    metadata: Lfm2GgufMetadata,
    masks: HashMap<(usize, usize), Tensor>,
    span: tracing::Span,
    span_output: tracing::Span,
    base_sha256: Option<String>,
    active_adapter_sha256: Option<String>,
    adapter_generation: u64,
}

/// Header metadata required to construct and pair a quantized LFM2 text model.
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm2GgufMetadata {
    pub architecture: String,
    pub embedding_length: usize,
    pub context_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub head_count_kv: Vec<usize>,
    pub rms_norm_eps: f64,
    pub rope_freq_base: f32,
    pub shortconv_l_cache: usize,
    pub eos_token_id: Option<u32>,
    pub tied_output: bool,
}

const MAX_LFM2_GGUF_BLOCKS: usize = 512;
const MAX_LFM2_GGUF_EMBEDDING: usize = 1 << 16;
const MAX_LFM2_GGUF_CONTEXT: usize = 1 << 22;
const MAX_LFM2_GGUF_ROPE_ELEMENTS: usize = 1 << 26;

fn value_to_usize(v: &gguf_file::Value) -> Result<usize> {
    use gguf_file::Value::*;
    match v {
        U8(x) => Ok(*x as usize),
        I8(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        U16(x) => Ok(*x as usize),
        I16(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        U32(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        I32(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        U64(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        I64(x) => usize::try_from(*x).map_err(candle::Error::wrap),
        F32(x) if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 => {
            usize::try_from(*x as u64).map_err(candle::Error::wrap)
        }
        F64(x) if x.is_finite() && *x >= 0.0 && x.fract() == 0.0 => {
            usize::try_from(*x as u64).map_err(candle::Error::wrap)
        }
        F32(_) | F64(_) => bail!("metadata value is not a non-negative integer"),
        Bool(_) => bail!("unexpected boolean metadata"),
        String(_) => bail!("unexpected string metadata"),
        Array(_) => bail!("array should be handled separately"),
    }
}

fn read_usize_list(v: &gguf_file::Value, len: usize) -> Result<Vec<usize>> {
    use gguf_file::Value::Array;
    match v {
        Array(arr) => {
            if arr.len() > MAX_LFM2_GGUF_BLOCKS {
                bail!(
                    "quantized LFM2 metadata array length {} exceeds {MAX_LFM2_GGUF_BLOCKS}",
                    arr.len()
                )
            }
            let mut out = Vec::new();
            out.try_reserve_exact(arr.len()).map_err(|_| {
                candle::Error::Msg("quantized LFM2 metadata allocation failed".into())
            })?;
            for item in arr {
                out.push(value_to_usize(item)?);
            }
            if out.len() == len {
                Ok(out)
            } else if out.len() == 1 {
                Ok(vec![out[0]; len])
            } else {
                bail!(
                    "unexpected array length in metadata, expected {len} got {}",
                    out.len()
                )
            }
        }
        _ => Ok(vec![value_to_usize(v)?; len]),
    }
}

/// Inspect and validate quantized LFM2 GGUF metadata before tensor allocation.
pub fn inspect_gguf_metadata(ct: &gguf_file::Content) -> Result<Lfm2GgufMetadata> {
    let md_get = |name: &str| match ct.metadata.get(name) {
        None => bail!("cannot find {name} in metadata"),
        Some(value) => Ok(value),
    };
    let architecture = md_get("general.architecture")?.to_string()?.clone();
    if architecture != "lfm2" {
        bail!("unsupported quantized LFM2 GGUF architecture {architecture:?}")
    }
    let head_count = md_get("lfm2.attention.head_count")?.to_u32()? as usize;
    let embedding_length = md_get("lfm2.embedding_length")?.to_u32()? as usize;
    let context_length = md_get("lfm2.context_length")?.to_u32()? as usize;
    let block_count = md_get("lfm2.block_count")?.to_u32()? as usize;
    let rms_norm_eps = md_get("lfm2.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
    let rope_freq_base = match ct.metadata.get("lfm2.rope.freq_base") {
        Some(value) => value.to_f32()?,
        None => 1_000_000f32,
    };
    let shortconv_l_cache = md_get("lfm2.shortconv.l_cache")?.to_u32()? as usize;
    let eos_token_id = ct
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .map(value_to_usize)
        .transpose()?
        .map(|token_id| u32::try_from(token_id).map_err(candle::Error::wrap))
        .transpose()?;
    if head_count == 0 || embedding_length == 0 || embedding_length > MAX_LFM2_GGUF_EMBEDDING {
        bail!(
            "invalid quantized LFM2 embedding/head dimensions: embedding_length={embedding_length}, head_count={head_count}"
        )
    }
    if !embedding_length.is_multiple_of(head_count) {
        bail!(
            "quantized LFM2 embedding length {embedding_length} is not divisible by head count {head_count}"
        )
    }
    if block_count == 0 || block_count > MAX_LFM2_GGUF_BLOCKS {
        bail!("invalid quantized LFM2 block count {block_count}")
    }
    if context_length == 0 || context_length > MAX_LFM2_GGUF_CONTEXT {
        bail!("invalid quantized LFM2 context length {context_length}")
    }
    let rotary_width = (embedding_length / head_count).div_ceil(2);
    let rotary_elements = context_length
        .checked_mul(rotary_width)
        .ok_or_else(|| candle::Error::Msg("quantized LFM2 RoPE table size overflows".into()))?;
    if rotary_elements > MAX_LFM2_GGUF_ROPE_ELEMENTS {
        bail!(
            "quantized LFM2 RoPE table requires {rotary_elements} elements, limit is {MAX_LFM2_GGUF_ROPE_ELEMENTS}"
        )
    }
    if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
        bail!("invalid quantized LFM2 RMS norm epsilon {rms_norm_eps}")
    }
    if !rope_freq_base.is_finite() || rope_freq_base <= 0.0 {
        bail!("invalid quantized LFM2 RoPE frequency base {rope_freq_base}")
    }
    if shortconv_l_cache == 0 || shortconv_l_cache > context_length {
        bail!(
            "invalid quantized LFM2 short-convolution cache length {shortconv_l_cache} for context {context_length}"
        )
    }
    let head_count_kv = read_usize_list(md_get("lfm2.attention.head_count_kv")?, block_count)?;
    for (layer, &kv_heads) in head_count_kv.iter().enumerate() {
        if kv_heads != 0 && (kv_heads > head_count || !head_count.is_multiple_of(kv_heads)) {
            bail!(
                "invalid quantized LFM2 key/value head count {kv_heads} at layer {layer} for {head_count} attention heads"
            )
        }
    }
    let tied_output = ![
        "output.weight",
        "lm_head.weight",
        "model.output.weight",
        "model.lm_head.weight",
    ]
    .iter()
    .any(|name| ct.tensor_infos.contains_key(*name));

    Ok(Lfm2GgufMetadata {
        architecture,
        embedding_length,
        context_length,
        block_count,
        head_count,
        head_count_kv,
        rms_norm_eps,
        rope_freq_base,
        shortconv_l_cache,
        eos_token_id,
        tied_output,
    })
}

impl ModelWeights {
    /// Hash the complete retained GGUF reader before binding an adapter base identity.
    pub fn from_gguf_with_base_sha256<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
        expected_sha256: &str,
        max_file_bytes: u64,
    ) -> Result<Self> {
        if !lora::valid_sha256(expected_sha256)
            || max_file_bytes == 0
            || max_file_bytes > 8_000_000_000
        {
            bail!("quantized LFM2 LoRA requires a SHA-256 and a 1..=8 GB file ceiling")
        }
        let saved = reader.stream_position().map_err(candle::Error::wrap)?;
        let length = reader.seek(SeekFrom::End(0)).map_err(candle::Error::wrap)?;
        if length > max_file_bytes {
            bail!("quantized LFM2 GGUF exceeds caller file ceiling")
        }
        reader
            .seek(SeekFrom::Start(0))
            .map_err(candle::Error::wrap)?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        let mut remaining = length;
        while remaining > 0 {
            let count =
                usize::try_from(remaining.min(buffer.len() as u64)).map_err(candle::Error::wrap)?;
            reader
                .read_exact(&mut buffer[..count])
                .map_err(candle::Error::wrap)?;
            digest.update(&buffer[..count]);
            remaining -= count as u64;
        }
        reader
            .seek(SeekFrom::Start(saved))
            .map_err(candle::Error::wrap)?;
        let actual = format!("{:x}", digest.finalize());
        if !actual.eq_ignore_ascii_case(expected_sha256) {
            bail!("quantized LFM2 GGUF SHA-256 does not match the admitted adapter base")
        }
        let mut model = Self::from_gguf(ct, reader, device)?;
        model.base_sha256 = Some(actual);
        Ok(model)
    }

    pub fn from_gguf<R: std::io::Seek + std::io::Read>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        Self::from_gguf_with_embedding_mode(ct, reader, device, Lfm2EmbeddingLoadMode::DenseF32)
    }

    /// Load with an explicit lookup-storage choice; language activations remain F32.
    pub fn from_gguf_with_embedding_mode<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
        embedding_mode: Lfm2EmbeddingLoadMode,
    ) -> Result<Self> {
        let metadata = inspect_gguf_metadata(&ct)?;
        embedding::validate_header(
            &ct,
            device,
            embedding_mode,
            metadata.embedding_length,
            metadata.eos_token_id,
        )?;
        let head_count = metadata.head_count;
        let head_count_kv = &metadata.head_count_kv;
        let embedding_length = metadata.embedding_length;
        let context_length = metadata.context_length;
        let block_count = metadata.block_count;
        let rms_norm_eps = metadata.rms_norm_eps;
        let rope_freq_base = metadata.rope_freq_base;
        let l_cache = metadata.shortconv_l_cache;
        let head_dim = embedding_length / head_count;
        let (cos, sin) = precomput_freqs_cis(head_dim, rope_freq_base, context_length, device)?;
        let neg_inf = Tensor::new(f32::NEG_INFINITY, device)?;

        let tok_embeddings_q = Arc::new(get_qtensor(
            &ct,
            reader,
            device,
            &embedding::NAMES
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
        )?);
        let tok_embeddings = TokenEmbedding::new(Arc::clone(&tok_embeddings_q), embedding_mode)?;
        let (vocab_size, loaded_embedding_length) = tok_embeddings_q.shape().dims2()?;
        if loaded_embedding_length != embedding_length {
            bail!(
                "quantized LFM2 token embedding width {loaded_embedding_length} does not match GGUF metadata {embedding_length}"
            )
        }
        if let Some(eos_token_id) = metadata.eos_token_id {
            let eos_index = usize::try_from(eos_token_id).map_err(candle::Error::wrap)?;
            if eos_index >= vocab_size {
                bail!(
                    "quantized LFM2 EOS token ID {eos_token_id} is outside vocabulary size {vocab_size}"
                )
            }
        }
        tracing::debug!(
            tok_embd_shape = ?tok_embeddings_q.shape().dims(),
            "loaded lfm2 token embeddings"
        );

        let norm = RmsNorm::from_qtensor(
            get_qtensor(
                &ct,
                reader,
                device,
                &[
                    "output_norm.weight",
                    "embedding_norm.weight",
                    "model.embedding_norm.weight",
                    "model.embedding_norm",
                    "token_embd_norm.weight",
                ]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
            )?,
            rms_norm_eps,
        )?;
        let output_q = if metadata.tied_output {
            tok_embeddings_q
        } else {
            Arc::new(get_qtensor(
                &ct,
                reader,
                device,
                &[
                    "output.weight",
                    "lm_head.weight",
                    "model.output.weight",
                    "model.lm_head.weight",
                ]
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>(),
            )?)
        };
        if output_q.shape().dims() != [vocab_size, embedding_length] {
            bail!(
                "quantized LFM2 output tensor shape {:?} does not match [{vocab_size}, {embedding_length}]",
                output_q.shape().dims()
            )
        }
        tracing::debug!(
            output_shape = ?output_q.shape().dims(),
            "loaded lfm2 output weight (using tok_embd if missing)"
        );

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(block_count)
            .map_err(|_| candle::Error::Msg("quantized LFM2 layer allocation failed".into()))?;
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let is_attention = head_count_kv.get(layer_idx).copied().unwrap_or(head_count) > 0;

            let operator_norm = get_qtensor(
                &ct,
                reader,
                device,
                &[
                    format!("{prefix}.attn_norm.weight"),
                    format!("{prefix}.operator_norm.weight"),
                    format!("{prefix}.attention_norm.weight"),
                ],
            )?;
            let ffn_norm = get_qtensor(
                &ct,
                reader,
                device,
                &[
                    format!("{prefix}.ffn_norm.weight"),
                    format!("{prefix}.ffn_norm"),
                ],
            )?;
            let mlp = {
                let w1 = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.ffn_gate.weight"),
                        format!("{prefix}.feed_forward.w1.weight"),
                        format!("{prefix}.mlp.gate_proj.weight"),
                    ],
                )?;
                let w2 = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.ffn_down.weight"),
                        format!("{prefix}.feed_forward.w2.weight"),
                        format!("{prefix}.mlp.down_proj.weight"),
                    ],
                )?;
                let w3 = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.ffn_up.weight"),
                        format!("{prefix}.feed_forward.w3.weight"),
                        format!("{prefix}.mlp.up_proj.weight"),
                    ],
                )?;
                Mlp {
                    w1: AdaptedLinear::new(
                        format!("{prefix}.ffn_gate.weight"),
                        QMatMul::from_qtensor(w1)?,
                    )?,
                    w2: AdaptedLinear::new(
                        format!("{prefix}.ffn_down.weight"),
                        QMatMul::from_qtensor(w2)?,
                    )?,
                    w3: AdaptedLinear::new(
                        format!("{prefix}.ffn_up.weight"),
                        QMatMul::from_qtensor(w3)?,
                    )?,
                }
            };

            let kind = if is_attention {
                let n_kv_head = head_count_kv[layer_idx];
                let wq = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_q.weight"),
                        format!("{prefix}.self_attn.q_proj.weight"),
                    ],
                )?;
                let wk = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_k.weight"),
                        format!("{prefix}.self_attn.k_proj.weight"),
                    ],
                )?;
                let wv = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_v.weight"),
                        format!("{prefix}.self_attn.v_proj.weight"),
                    ],
                )?;
                let wo = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_output.weight"),
                        format!("{prefix}.self_attn.out_proj.weight"),
                    ],
                )?;
                let q_norm = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_q_norm.weight"),
                        format!("{prefix}.self_attn.q_layernorm.weight"),
                        format!("{prefix}.attention.q_norm.weight"),
                    ],
                )?;
                let k_norm = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.attn_k_norm.weight"),
                        format!("{prefix}.self_attn.k_layernorm.weight"),
                        format!("{prefix}.attention.k_norm.weight"),
                    ],
                )?;

                LayerKind::Attention(AttentionLayer {
                    wq: AdaptedLinear::new(
                        format!("{prefix}.attn_q.weight"),
                        QMatMul::from_qtensor(wq)?,
                    )?,
                    wk: AdaptedLinear::new(
                        format!("{prefix}.attn_k.weight"),
                        QMatMul::from_qtensor(wk)?,
                    )?,
                    wv: AdaptedLinear::new(
                        format!("{prefix}.attn_v.weight"),
                        QMatMul::from_qtensor(wv)?,
                    )?,
                    wo: AdaptedLinear::new(
                        format!("{prefix}.attn_output.weight"),
                        QMatMul::from_qtensor(wo)?,
                    )?,
                    q_norm: RmsNorm::from_qtensor(q_norm, rms_norm_eps)?,
                    k_norm: RmsNorm::from_qtensor(k_norm, rms_norm_eps)?,
                    n_head: head_count,
                    n_kv_head,
                    head_dim,
                    cos: cos.clone(),
                    sin: sin.clone(),
                    neg_inf: neg_inf.clone(),
                    kv_cache: None,
                    span_attn: tracing::span!(tracing::Level::TRACE, "attn"),
                    span_rot: tracing::span!(tracing::Level::TRACE, "attn-rot"),
                })
            } else {
                let in_proj = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.shortconv.in_proj.weight"),
                        format!("{prefix}.conv.in_proj.weight"),
                    ],
                )?;
                let out_proj = get_qtensor(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.shortconv.out_proj.weight"),
                        format!("{prefix}.conv.out_proj.weight"),
                    ],
                )?;
                let conv = get_dequantized(
                    &ct,
                    reader,
                    device,
                    &[
                        format!("{prefix}.shortconv.conv.weight"),
                        format!("{prefix}.conv.conv.weight"),
                        format!("{prefix}.shortconv.conv"),
                    ],
                )?;
                LayerKind::ShortConv(ShortConvLayer {
                    in_proj: AdaptedLinear::new(
                        format!("{prefix}.shortconv.in_proj.weight"),
                        QMatMul::from_qtensor(in_proj)?,
                    )?,
                    out_proj: AdaptedLinear::new(
                        format!("{prefix}.shortconv.out_proj.weight"),
                        QMatMul::from_qtensor(out_proj)?,
                    )?,
                    conv,
                    l_cache,
                    cache: None,
                })
            };

            layers.push(LayerWeights {
                operator_norm: RmsNorm::from_qtensor(operator_norm, rms_norm_eps)?,
                ffn_norm: RmsNorm::from_qtensor(ffn_norm, rms_norm_eps)?,
                mlp,
                kind,
                span_mlp: tracing::span!(tracing::Level::TRACE, "ffn"),
            });
        }

        Ok(Self {
            tok_embeddings,
            layers,
            norm,
            output: QMatMul::from_arc(output_q)?,
            metadata,
            masks: HashMap::new(),
            span: tracing::span!(tracing::Level::TRACE, "model"),
            span_output: tracing::span!(tracing::Level::TRACE, "output"),
            base_sha256: None,
            active_adapter_sha256: None,
            adapter_generation: 0,
        })
    }

    fn mask(&mut self, seq_len: usize, index_pos: usize, device: &Device) -> Result<Tensor> {
        let kv_len = index_pos.checked_add(seq_len).ok_or_else(|| {
            candle::Error::Msg("quantized LFM2 sequence position overflow".into())
        })?;
        if let Some(mask) = self.masks.get(&(seq_len, kv_len)) {
            Ok(mask.clone())
        } else {
            let mask = crate::utils::build_causal_mask(seq_len, index_pos, device)?;
            self.masks.insert((seq_len, kv_len), mask.clone());
            Ok(mask)
        }
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.tok_embeddings.forward(input_ids)
    }

    pub fn metadata(&self) -> &Lfm2GgufMetadata {
        &self.metadata
    }

    /// Validate retained Q8_0 storage for all language-model major linears.
    pub fn require_native_q8_linears(&self) -> Result<usize> {
        if !matches!(&self.output, QMatMul::QTensor(weight) if weight.dtype() == candle::quantized::GgmlDType::Q8_0)
        {
            bail!("native Q8 LFM2 requires a retained Q8_0 output matrix")
        }
        if self.active_lora_identity().0.is_some() {
            bail!("native Q8 base-model admission does not accept an active LoRA adapter")
        }
        let mut count = 1usize;
        for layer in &self.layers {
            let mut linears = vec![&layer.mlp.w1, &layer.mlp.w2, &layer.mlp.w3];
            match &layer.kind {
                LayerKind::Attention(layer) => {
                    linears.extend([&layer.wq, &layer.wk, &layer.wv, &layer.wo])
                }
                LayerKind::ShortConv(layer) => linears.extend([&layer.in_proj, &layer.out_proj]),
            }
            for linear in linears {
                if !linear.is_native_q8() {
                    bail!("native Q8 LFM2 requires retained Q8_0 major linear weights")
                }
                count = count
                    .checked_add(1)
                    .ok_or_else(|| candle::Error::Msg("Q8 linear count overflow".into()))?;
            }
        }
        Ok(count)
    }

    pub fn hidden_size(&self) -> usize {
        self.tok_embeddings.hidden_size()
    }

    pub fn vocab_size(&self) -> usize {
        self.tok_embeddings.vocab_size()
    }

    pub fn device(&self) -> &Device {
        self.tok_embeddings.device()
    }

    pub fn embedding_storage(&self) -> Result<Lfm2EmbeddingStorage> {
        self.tok_embeddings.storage(&self.output)
    }

    pub fn lora_base_sha256(&self) -> Option<&str> {
        self.base_sha256.as_deref()
    }

    pub fn active_lora_identity(&self) -> (Option<&str>, u64) {
        (
            self.active_adapter_sha256.as_deref(),
            self.adapter_generation,
        )
    }

    /// Canonical linear names and shapes supported by the additive adapter path.
    pub fn lora_targets(&self) -> Vec<Lfm2LoraTarget> {
        let mut targets = Vec::new();
        for layer in &self.layers {
            targets.extend([
                layer.mlp.w1.target(),
                layer.mlp.w2.target(),
                layer.mlp.w3.target(),
            ]);
            match &layer.kind {
                LayerKind::Attention(attn) => targets.extend([
                    attn.wq.target(),
                    attn.wk.target(),
                    attn.wv.target(),
                    attn.wo.target(),
                ]),
                LayerKind::ShortConv(conv) => {
                    targets.extend([conv.in_proj.target(), conv.out_proj.target()]);
                }
            }
        }
        targets
    }

    /// Validate the complete caller-admitted tensor set before replacing any active pair.
    pub fn replace_lora_adapter(
        &mut self,
        adapter: Lfm2LoraAdapter,
        max_bytes: usize,
    ) -> Result<()> {
        let base = self.base_sha256.as_deref().ok_or_else(|| {
            candle::Error::Msg("quantized LFM2 LoRA requires a hash-verified base load".into())
        })?;
        if self.tok_embeddings.dtype() != DType::F32 {
            bail!("quantized LFM2 LoRA currently requires an F32 execution graph")
        }
        let next_generation = self
            .adapter_generation
            .checked_add(1)
            .ok_or_else(|| candle::Error::Msg("quantized LFM2 LoRA generation overflow".into()))?;
        let (adapter_sha256, prepared) = lora::prepare(
            adapter,
            base,
            &self.lora_targets(),
            self.device(),
            max_bytes,
        )?;
        self.set_lora_pairs(&prepared);
        self.active_adapter_sha256 = Some(adapter_sha256);
        self.adapter_generation = next_generation;
        self.clear_cache();
        Ok(())
    }

    pub fn clear_lora_adapter(&mut self) -> Result<()> {
        let next_generation = self
            .adapter_generation
            .checked_add(1)
            .ok_or_else(|| candle::Error::Msg("quantized LFM2 LoRA generation overflow".into()))?;
        self.set_lora_pairs(&HashMap::new());
        self.active_adapter_sha256 = None;
        self.adapter_generation = next_generation;
        self.clear_cache();
        Ok(())
    }

    fn set_lora_pairs(&mut self, pairs: &HashMap<String, PreparedPair>) {
        let set = |linear: &mut AdaptedLinear| {
            linear.set(pairs.get(linear.name()).cloned());
        };
        for layer in &mut self.layers {
            set(&mut layer.mlp.w1);
            set(&mut layer.mlp.w2);
            set(&mut layer.mlp.w3);
            match &mut layer.kind {
                LayerKind::Attention(attn) => {
                    set(&mut attn.wq);
                    set(&mut attn.wk);
                    set(&mut attn.wv);
                    set(&mut attn.wo);
                }
                LayerKind::ShortConv(conv) => {
                    set(&mut conv.in_proj);
                    set(&mut conv.out_proj);
                }
            }
        }
    }

    pub fn clear_cache(&mut self) {
        self.masks.clear();
        for layer in &mut self.layers {
            match &mut layer.kind {
                LayerKind::Attention(attn) => attn.kv_cache = None,
                LayerKind::ShortConv(conv) => conv.cache = None,
            }
        }
    }

    pub fn forward_embeds(&mut self, input_embeds: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (_b_sz, seq_len, _) = input_embeds.dims3()?;
        if seq_len == 0 {
            candle::bail!("quantized LFM2 cannot forward an empty sequence")
        }
        let end_pos = index_pos.checked_add(seq_len).ok_or_else(|| {
            candle::Error::Msg("quantized LFM2 sequence position overflow".into())
        })?;
        if end_pos > self.metadata.context_length {
            candle::bail!(
                "quantized LFM2 sequence positions [{index_pos}, {end_pos}) exceed context_length {}",
                self.metadata.context_length
            )
        }
        let mask = if seq_len == 1 {
            None
        } else {
            Some(self.mask(seq_len, index_pos, input_embeds.device())?)
        };

        let _enter = self.span.enter();
        let mut hidden = input_embeds.clone();
        for layer in self.layers.iter_mut() {
            let residual = hidden.clone();
            let normed = layer.operator_norm.forward(&hidden)?;
            hidden = match &mut layer.kind {
                LayerKind::Attention(attn) => attn.forward(&normed, mask.as_ref(), index_pos)?,
                LayerKind::ShortConv(conv) => conv.forward(&normed, index_pos)?,
            };
            hidden = (hidden + residual)?;

            let residual = hidden.clone();
            let ff = layer.ffn_norm.forward(&hidden)?;
            let _enter = layer.span_mlp.enter();
            let ff = layer.mlp.forward(&ff)?;
            hidden = (ff + residual)?;
        }
        let hidden = self.norm.forward(&hidden)?;
        let hidden = hidden.i((.., seq_len - 1, ..))?;
        let _enter = self.span_output.enter();
        self.output.forward(&hidden)
    }

    pub fn forward(&mut self, input_ids: &Tensor, index_pos: usize) -> Result<Tensor> {
        input_ids.dims2()?;
        let input_embeds = self.embed_tokens(input_ids)?;
        self.forward_embeds(&input_embeds, index_pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lfm2_vl::{merge_projected_embeddings, EncodedImages, ImageTokenSpan};
    use candle::quantized::{GgmlDType, QMatMul, QTensor};
    use candle::{DType, Device, Tensor};
    use candle_nn::Embedding;
    use std::collections::HashMap;
    use std::io::Cursor;

    const TINY_TEXT_SHA256: &str =
        "a26fa36c415b740a9fc508ed83401368957fe736dd7f77d3bf497da92d394875";

    fn tiny_verified_model() -> Result<ModelWeights> {
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm2_vl_loader_tiny/text.gguf"
        ));
        let mut reader = Cursor::new(bytes.as_slice());
        let gguf = gguf_file::Content::read(&mut reader)?;
        ModelWeights::from_gguf_with_base_sha256(
            gguf,
            &mut reader,
            &Device::Cpu,
            TINY_TEXT_SHA256,
            bytes.len() as u64,
        )
    }

    fn tiny_adapter(
        target: &Lfm2LoraTarget,
        value: f32,
        hash_digit: char,
    ) -> Result<Lfm2LoraAdapter> {
        let down = Tensor::from_vec(
            vec![0.25f32; target.input_size],
            (1, target.input_size),
            &Device::Cpu,
        )?;
        let up = Tensor::from_vec(
            vec![value; target.output_size],
            (target.output_size, 1),
            &Device::Cpu,
        )?;
        Ok(Lfm2LoraAdapter {
            base_sha256: TINY_TEXT_SHA256.to_owned(),
            adapter_sha256: hash_digit.to_string().repeat(64),
            declared_targets: vec![target.name.clone()],
            pairs: vec![Lfm2LoraPair {
                target: target.name.clone(),
                down,
                up,
                alpha: 1.0,
            }],
        })
    }

    #[test]
    fn verified_tiny_lfm2_lora_switches_without_mutating_base_or_cache() -> Result<()> {
        let mut model = tiny_verified_model()?;
        assert_eq!(model.lora_base_sha256(), Some(TINY_TEXT_SHA256));
        let target = model
            .lora_targets()
            .into_iter()
            .find(|target| target.name == "blk.1.ffn_down.weight")
            .ok_or_else(|| candle::Error::Msg("tiny FFN target absent".into()))?;
        let ids = Tensor::from_slice(&[1u32, 2], (1, 2), &Device::Cpu)?;
        let base = model.forward(&ids, 0)?.to_vec2::<f32>()?;
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm2_vl_loader_tiny/text.gguf"
        ));
        let mut reader = Cursor::new(bytes.as_slice());
        let gguf = gguf_file::Content::read(&mut reader)?;
        let mut unbound = ModelWeights::from_gguf(gguf, &mut reader, &Device::Cpu)?;
        assert_eq!(unbound.forward(&ids, 0)?.to_vec2::<f32>()?, base);
        assert!(unbound
            .replace_lora_adapter(tiny_adapter(&target, 0.5, 'a')?, 4096)
            .is_err());
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_some())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_some())
        );

        model.replace_lora_adapter(tiny_adapter(&target, 0.5, 'a')?, 4096)?;
        assert_eq!(
            model.active_lora_identity(),
            (
                Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                1
            )
        );
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_none())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_none())
        );
        let a = model.forward(&ids, 0)?.to_vec2::<f32>()?;
        assert_ne!(a, base);

        let mut invalid = tiny_adapter(&target, 0.75, 'c')?;
        invalid.base_sha256 = "0".repeat(64);
        assert!(model.replace_lora_adapter(invalid, 4096).is_err());
        assert_eq!(model.active_lora_identity().1, 1);
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_some())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_some())
        );

        model.replace_lora_adapter(tiny_adapter(&target, -0.5, 'b')?, 4096)?;
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_none())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_none())
        );
        let b = model.forward(&ids, 0)?.to_vec2::<f32>()?;
        assert_ne!(b, a);
        model.clear_lora_adapter()?;
        assert_eq!(model.active_lora_identity(), (None, 3));
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_none())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_none())
        );
        assert_eq!(model.forward(&ids, 0)?.to_vec2::<f32>()?, base);
        Ok(())
    }

    #[test]
    fn tiny_lfm2_lora_admission_rejects_wrong_inventory_and_tensors() -> Result<()> {
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm2_vl_loader_tiny/text.gguf"
        ));
        let mut reader = Cursor::new(bytes.as_slice());
        let gguf = gguf_file::Content::read(&mut reader)?;
        assert!(ModelWeights::from_gguf_with_base_sha256(
            gguf,
            &mut reader,
            &Device::Cpu,
            &"0".repeat(64),
            bytes.len() as u64,
        )
        .is_err());
        let mut model = tiny_verified_model()?;
        let target = model
            .lora_targets()
            .into_iter()
            .find(|target| target.name == "blk.1.ffn_down.weight")
            .ok_or_else(|| candle::Error::Msg("tiny FFN target absent".into()))?;
        let mut missing = tiny_adapter(&target, 0.5, 'a')?;
        missing.declared_targets = vec!["blk.0.shortconv.conv.weight".into()];
        assert!(model.replace_lora_adapter(missing, 4096).is_err());
        let mut wrong_shape = tiny_adapter(&target, 0.5, 'a')?;
        wrong_shape.pairs[0].down =
            Tensor::ones((1, target.input_size + 1), DType::F32, &Device::Cpu)?;
        assert!(model.replace_lora_adapter(wrong_shape, 4096).is_err());
        let mut nonfinite = tiny_adapter(&target, 0.5, 'a')?;
        nonfinite.pairs[0].up = Tensor::from_vec(
            vec![f32::NAN; target.output_size],
            (target.output_size, 1),
            &Device::Cpu,
        )?;
        assert!(model.replace_lora_adapter(nonfinite, 4096).is_err());
        let mut bad_alpha = tiny_adapter(&target, 0.5, 'a')?;
        bad_alpha.pairs[0].alpha = f64::NAN;
        assert!(model.replace_lora_adapter(bad_alpha, 4096).is_err());
        let mut bad_dtype = tiny_adapter(&target, 0.5, 'a')?;
        bad_dtype.pairs[0].down = bad_dtype.pairs[0].down.to_dtype(DType::F16)?;
        assert!(model.replace_lora_adapter(bad_dtype, 4096).is_err());
        let mut unsupported = tiny_adapter(&target, 0.5, 'a')?;
        unsupported.pairs[0].target = "blk.0.shortconv.conv.weight".into();
        unsupported.declared_targets = vec!["blk.0.shortconv.conv.weight".into()];
        assert!(model.replace_lora_adapter(unsupported, 4096).is_err());
        let mut duplicate = tiny_adapter(&target, 0.5, 'a')?;
        duplicate.pairs.push(duplicate.pairs[0].clone());
        duplicate.declared_targets.push(target.name.clone());
        assert!(model.replace_lora_adapter(duplicate, 4096).is_err());
        assert!(model
            .replace_lora_adapter(tiny_adapter(&target, 0.5, 'a')?, 1)
            .is_err());
        assert_eq!(model.active_lora_identity(), (None, 0));
        Ok(())
    }

    fn assert_lora_scale_rejected_without_mutating_state(alpha: f64) -> Result<()> {
        let mut reference = tiny_verified_model()?;
        let target = reference
            .lora_targets()
            .into_iter()
            .find(|target| target.name == "blk.1.ffn_down.weight")
            .ok_or_else(|| candle::Error::Msg("tiny FFN target absent".into()))?;
        let ids = Tensor::from_slice(&[1u32, 2], (1, 2), &Device::Cpu)?;
        let next = Tensor::from_slice(&[3u32], (1, 1), &Device::Cpu)?;
        reference.replace_lora_adapter(tiny_adapter(&target, 0.5, 'a')?, 4096)?;
        reference.forward(&ids, 0)?;
        let expected = reference.forward(&next, 2)?;

        let mut model = tiny_verified_model()?;
        model.replace_lora_adapter(tiny_adapter(&target, 0.5, 'a')?, 4096)?;
        model.forward(&ids, 0)?;
        let mask_count = model.masks.len();
        let mut invalid = tiny_adapter(&target, 0.75, 'b')?;
        invalid
            .pairs
            .first_mut()
            .ok_or_else(|| candle::Error::Msg("tiny adapter pair absent".into()))?
            .alpha = alpha;
        let error = model
            .replace_lora_adapter(invalid, 4096)
            .expect_err("an unrepresentable F32 scale must fail before adapter/cache mutation");
        assert!(error.to_string().contains("F32 scale"), "{error}");
        assert_eq!(
            model.active_lora_identity(),
            reference.active_lora_identity()
        );
        assert_eq!(model.masks.len(), mask_count);
        assert!(
            matches!(&model.layers[0].kind, LayerKind::ShortConv(conv) if conv.cache.is_some())
        );
        assert!(
            matches!(&model.layers[1].kind, LayerKind::Attention(attn) if attn.kv_cache.is_some())
        );
        assert_close(&model.forward(&next, 2)?, &expected, 0.0)
    }

    #[test]
    fn tiny_lfm2_lora_rejects_f32_scale_overflow_without_mutating_state() -> Result<()> {
        assert_lora_scale_rejected_without_mutating_state(f64::MAX)
    }

    #[test]
    fn tiny_lfm2_lora_rejects_f32_scale_underflow_without_mutating_state() -> Result<()> {
        assert_lora_scale_rejected_without_mutating_state(f64::MIN_POSITIVE)
    }

    #[test]
    fn tiny_lfm2_lora_admits_representable_f32_scale_boundaries() -> Result<()> {
        for alpha in [f64::from(f32::MAX), f64::from(f32::from_bits(1))] {
            let mut model = tiny_verified_model()?;
            let target = model
                .lora_targets()
                .into_iter()
                .find(|target| target.name == "blk.1.ffn_down.weight")
                .ok_or_else(|| candle::Error::Msg("tiny FFN target absent".into()))?;
            let mut adapter = tiny_adapter(&target, 0.5, 'a')?;
            adapter
                .pairs
                .first_mut()
                .ok_or_else(|| candle::Error::Msg("tiny adapter pair absent".into()))?
                .alpha = alpha;
            model.replace_lora_adapter(adapter, 4096)?;
            assert_eq!(model.active_lora_identity().1, 1);
            assert!(model.active_lora_identity().0.is_some());
        }
        Ok(())
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, tolerance: f32) -> Result<()> {
        let max_abs = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_abs <= tolerance, "max absolute error {max_abs}");
        Ok(())
    }

    #[test]
    fn cached_forward_keeps_short_convolution_history() -> Result<()> {
        check_short_convolution_history(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cached_cuda_forward_keeps_short_convolution_history() -> Result<()> {
        check_short_convolution_history(&Device::new_cuda(0)?)
    }

    fn check_short_convolution_history(device: &Device) -> Result<()> {
        let projection = Tensor::from_slice(
            &[1f32, 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1.],
            (6, 2),
            device,
        )?;
        let identity = Tensor::from_slice(&[1f32, 0., 0., 1.], (2, 2), device)?;
        let input = Tensor::from_slice(
            &[
                1f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14.,
            ],
            (1, 7, 2),
            device,
        )?;
        // Each output is x times the sum of the last three squared inputs.
        let expected = Tensor::from_slice(
            &[
                1f32, 8., 30., 80., 175., 336., 581., 928., 1395., 2000., 2761., 3696., 4823.,
                6160.,
            ],
            (1, 7, 2),
            device,
        )?;
        for chunks in [vec![1, 2, 2, 2], vec![2, 1, 3, 1], vec![3, 2, 2]] {
            let mut conv = ShortConvLayer {
                in_proj: AdaptedLinear::new("in".into(), QMatMul::Tensor(projection.clone()))?,
                out_proj: AdaptedLinear::new("out".into(), QMatMul::Tensor(identity.clone()))?,
                conv: Tensor::ones((2, 3), DType::F32, device)?,
                l_cache: 3,
                cache: None,
            };
            let mut position = 0;
            for length in chunks {
                let actual = conv.forward(&input.narrow(1, position, length)?, position)?;
                assert_close(&actual, &expected.narrow(1, position, length)?, 0.0)?;
                position += length;
            }
            assert_close(
                &conv.forward(&input.narrow(1, 0, 1)?, 0)?,
                &expected.narrow(1, 0, 1)?,
                0.0,
            )?;
        }
        Ok(())
    }

    #[test]
    fn short_convolution_preserves_square_channel_major_weights() -> Result<()> {
        let device = &Device::Cpu;
        let identity = Tensor::new(&[[1f32, 0.], [0., 1.]], device)?;
        let mut conv = ShortConvLayer {
            in_proj: AdaptedLinear::new(
                "in".into(),
                QMatMul::Tensor(Tensor::cat(&[&identity, &identity, &identity], 0)?),
            )?,
            out_proj: AdaptedLinear::new("out".into(), QMatMul::Tensor(identity))?,
            conv: Tensor::new(&[[2f32, 3.], [5., 7.]], device)?,
            l_cache: 2,
            cache: None,
        };
        let input = Tensor::new(&[[[1f32, 2.], [3., 4.], [5., 6.]]], device)?;
        let expected = Tensor::new(&[[[3f32, 56.], [87., 528.], [465., 1992.]]], device)?;
        assert_close(&conv.forward(&input, 0)?, &expected, 0.)?;
        assert_close(
            &conv.forward(&input.narrow(1, 0, 2)?, 0)?,
            &expected.narrow(1, 0, 2)?,
            0.,
        )?;
        assert_close(
            &conv.forward(&input.narrow(1, 2, 1)?, 2)?,
            &expected.narrow(1, 2, 1)?,
            0.,
        )
    }

    #[test]
    fn cached_forward_matches_quantized_prefixes() -> Result<()> {
        let ids = Tensor::from_slice(&[1u32, 4, 7, 3, 8, 12, 2], (1, 7), &Device::Cpu)?;
        let mut reference = tiny_verified_model()?;
        for chunks in [vec![1, 2, 2, 2], vec![2, 1, 3, 1], vec![3, 2, 2]] {
            let mut model = tiny_verified_model()?;
            let mut position = 0;
            for length in chunks {
                reference.clear_cache();
                let expected = reference.forward(&ids.narrow(1, 0, position + length)?, 0)?;
                let chunk = model.embed_tokens(&ids.narrow(1, position, length)?)?;
                let actual = model.forward_embeds(&chunk, position)?;
                assert_close(&actual, &expected, 1e-4)?;
                position += length;
            }
            assert_eq!(position, ids.dim(1)?);
        }
        Ok(())
    }

    #[test]
    fn cached_forward_rejects_invalid_positions_without_mutating_state() -> Result<()> {
        let ids = Tensor::from_slice(&[1u32, 2], (1, 2), &Device::Cpu)?;
        let next = Tensor::from_slice(&[3u32], (1, 1), &Device::Cpu)?;
        let mut reference = tiny_verified_model()?;
        reference.forward(&ids, 0)?;
        let expected = reference.forward(&next, 2)?;
        let context = reference.metadata().context_length;
        for (position, length, message) in [
            (usize::MAX, 2, "sequence position overflow"),
            (context - 1, 2, "exceed context_length"),
            (context, 1, "exceed context_length"),
        ] {
            let mut model = tiny_verified_model()?;
            model.forward(&ids, 0)?;
            let mask_count = model.masks.len();
            let embeds = model.embed_tokens(&ids.narrow(1, 0, length)?)?;
            let error = model.forward_embeds(&embeds, position).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
            assert_eq!(model.masks.len(), mask_count);
            assert_close(&model.forward(&next, 2)?, &expected, 0.0)?;
        }
        let mut model = tiny_verified_model()?;
        let full_context = Tensor::ones((1, context), DType::U32, &Device::Cpu)?;
        assert_eq!(
            model.forward(&full_context, 0)?.dims(),
            [1, model.vocab_size()]
        );
        Ok(())
    }

    #[test]
    fn embedding_driven_forward_matches_quantized_token_forward() -> Result<()> {
        let device = Device::Cpu;
        let values: Vec<f32> = (0..(32 * 32)).map(|idx| (idx % 17) as f32 / 17.0).collect();
        let embedding_weights = Tensor::from_slice(&values, (32, 32), &device)?;
        let output_weights = Tensor::from_slice(&values, (32, 32), &device)?;
        let norm_weights = Tensor::ones(32, DType::F32, &device)?;

        let embedding = Embedding::new(embedding_weights, 32);
        let norm = RmsNorm::from_qtensor(QTensor::quantize(&norm_weights, GgmlDType::Q8_0)?, 1e-5)?;
        let output = QMatMul::from_qtensor(QTensor::quantize(&output_weights, GgmlDType::Q8_0)?)?;
        let mut model = ModelWeights {
            tok_embeddings: TokenEmbedding::Dense(embedding),
            layers: Vec::new(),
            norm,
            output,
            metadata: Lfm2GgufMetadata {
                architecture: "lfm2".to_string(),
                embedding_length: 32,
                context_length: 32,
                block_count: 0,
                head_count: 1,
                head_count_kv: Vec::new(),
                rms_norm_eps: 1e-5,
                rope_freq_base: 10_000.0,
                shortconv_l_cache: 1,
                eos_token_id: Some(2),
                tied_output: false,
            },
            masks: HashMap::new(),
            span: tracing::span!(tracing::Level::TRACE, "test-model"),
            span_output: tracing::span!(tracing::Level::TRACE, "test-output"),
            base_sha256: None,
            active_adapter_sha256: None,
            adapter_generation: 0,
        };

        let input_ids = Tensor::from_slice(&[1u32, 2u32], (1, 2), &device)?;
        let token_logits = model.forward(&input_ids, 0)?;
        let input_embeds = model.embed_tokens(&input_ids)?;
        let embed_logits = model.forward_embeds(&input_embeds, 0)?;
        assert_close(&token_logits, &embed_logits, 1e-5)?;

        model.clear_cache();
        let reset_logits = model.forward_embeds(&input_embeds, 0)?;
        assert_close(&embed_logits, &reset_logits, 1e-5)?;

        let image_input_ids = Tensor::from_slice(&[1u32, 3u32, 3u32, 2u32], (1, 4), &device)?;
        let image_input_embeds = model.embed_tokens(&image_input_ids)?;
        let encoded = EncodedImages {
            embeddings: Tensor::ones((2, 32), DType::F32, &device)?,
            per_image_ranges: std::iter::once(0..2).collect(),
            per_crop_ranges: std::iter::once(0..2).collect(),
        };
        let merged = merge_projected_embeddings(
            &image_input_ids,
            &image_input_embeds,
            3,
            &[ImageTokenSpan::new(0, 1, 3)],
            &encoded,
        )?;
        assert_close(&merged.i((0, 1..3, ..))?, &encoded.embeddings, 0.0)?;
        model.clear_cache();
        let image_logits = model.forward_embeds(&merged, 0)?;
        assert_eq!(image_logits.dims(), [1, 32]);
        assert!(image_logits
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?
            .iter()
            .flatten()
            .all(|value| value.is_finite()));
        Ok(())
    }
}
