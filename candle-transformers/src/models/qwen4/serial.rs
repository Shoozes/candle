//! Bounded CPU execution with one live weight stage and detached sequence caches.

use super::{
    attention, check_cpu_tensor, gdn, linear, moe, ngram, ple, ple_rows, require_finite, Config,
    LayerKind, Weights,
};
use candle::{bail, DType, Device, Error, Result, Tensor};
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

#[path = "serial_files.rs"]
mod files;
use files::{Shards, Stage};

const WEIGHT_LIMIT: usize = 3 * 1024 * 1024 * 1024;
const CACHE_LIMIT: usize = 256 * 1024 * 1024;
const CONTEXT: usize = 6;
const MAX_CHUNK: usize = 5;
const RELEASED_PLE_PREFIX: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
const PLE_PREFIX: &str = "layers.1.ple.ple_embedding.ngram_embedding.";
const RELEASED_LOCK_SHA256: &str =
    "8906b61cbb38be746236f39d12881d2bbaab29997cf7188cdb662b68c842627f";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Bf16,
    Q8SharedDown,
}

/// One released text configuration with six-token context and one live CPU weight stage.
pub struct Model {
    config: Config<Vec<LayerKind>>,
    layout: ngram::Layout,
    dtype: DType,
    precision: Precision,
    pins: Option<files::ReleasePins>,
}

#[derive(Clone)]
enum Cache {
    Gdn(gdn::Cache),
    Indexed(attention::Cache),
}

pub struct Session<'a> {
    model: &'a Model,
    source: Shards,
    reader: ple_rows::RowReader<'a>,
    caches: Vec<Option<Cache>>,
    ple: Option<ple::Snapshot<'a>>,
    position: usize,
}

impl Model {
    /// Bind the published source lock, original checkpoint configuration and PLE constants.
    /// Shards are authenticated when opening a session.
    pub fn released(
        source_lock: &[u8],
        checkpoint_config: &[u8],
        ple_constants: &[u8],
        precision: Precision,
    ) -> Result<Self> {
        let (config, shard_count) = released_config(source_lock, checkpoint_config, ple_constants)?;
        let mut model = Self::new(config, shard_count, precision)?;
        model.pins = Some(serde_json::from_slice(source_lock).map_err(Error::wrap)?);
        Ok(model)
    }

    fn new(
        config: Config<Vec<LayerKind>>,
        ple_shards: usize,
        precision: Precision,
    ) -> Result<Self> {
        let layout = config.ple_layout_for(ple_shards)?;
        Ok(Self {
            config,
            layout,
            dtype: DType::BF16,
            precision,
            pins: None,
        })
    }

    /// Hold the pinned files read-only and authenticate them before admitting any inference state.
    pub fn start(&self, shard_directory: &Path) -> Result<Session<'_>> {
        let pins = self
            .pins
            .as_ref()
            .ok_or_else(|| Error::Msg("qwen4 serial text: missing released shard pins".into()))?;
        let source = Shards::open_released(shard_directory, pins)?;
        let paths = source.ple_paths(PLE_PREFIX);
        self.attach(source, &paths, RELEASED_PLE_PREFIX)
    }

    fn attach(&self, source: Shards, ple_paths: &[PathBuf], prefix: &str) -> Result<Session<'_>> {
        let row_bytes =
            usize::try_from(self.layout.bf16_row_address(0)?.byte_len).map_err(Error::wrap)?;
        let max_batch_bytes = MAX_CHUNK
            * (self.config.ple.ngram_size - 1)
            * self.config.ple.heads_per_ngram
            * row_bytes;
        let reader = ple_rows::RowReader::open(
            &self.layout,
            prefix,
            ple_paths,
            ple_rows::Limits {
                max_header_bytes: 128 * 1024,
                max_batch_bytes,
            },
        )?;
        Ok(Session {
            model: self,
            source,
            reader,
            caches: vec![None; self.config.layer_types.len()],
            ple: None,
            position: 0,
        })
    }
}

impl Session<'_> {
    pub fn position(&self) -> usize {
        self.position
    }

    pub fn reset(&mut self) {
        self.caches.fill(None);
        self.ple = None;
        self.position = 0;
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        self.forward_observed(tokens, |_, _, _| Ok(()))
            .map(|(logits, _)| logits)
    }

    /// Observe stage boundaries and native Q8 dispatches from the same inference path.
    /// An error leaves the logical caches and sequence position at the prior commit.
    pub fn forward_observed(
        &mut self,
        tokens: &[u32],
        mut observe: impl FnMut(usize, &'static str, &Tensor) -> Result<()>,
    ) -> Result<(Tensor, u64)> {
        let model = self.model;
        let released_bf16 = model.pins.is_some() && model.precision == Precision::Bf16;
        let c = &model.config;
        let n = tokens.len();
        if n == 0
            || n > MAX_CHUNK
            || self.position + n > CONTEXT
            || tokens.iter().any(|&id| id >= c.vocab_size)
        {
            bail!("qwen4 serial text: empty chunk, invalid token or context exceeds the six-token profile")
        }
        let mut residual = {
            let mut stage = self.source.stage(WEIGHT_LIMIT, model.dtype);
            let embed = stage.tensor("embed_tokens.weight", None)?;
            check_cpu_tensor(
                &embed,
                &[c.vocab_size as usize, c.hidden_size],
                model.dtype,
                "token embedding",
            )?;
            let ids = Tensor::new(tokens, &Device::Cpu)?;
            embed.embedding(&ids)?.repeat((1, c.hc_count))?
        };
        let (cos, sin) = rope(c, self.position, n, model.dtype)?;
        let mut pending = Vec::with_capacity(self.caches.len());
        let mut ple_pending = self.ple.clone();
        let mut dispatches = 0;
        for (index, kind) in c.layer_types.iter().enumerate() {
            let mut stage = self.source.stage(WEIGHT_LIMIT, model.dtype);
            let prefix = format!("layers.{index}.");
            if c.ple_layer_ids.contains(&(index + 1)) {
                let name = format!("{prefix}ple.");
                let mut w =
                    stage_weights(&mut stage, &name, |name| !name.contains(".ple_embedding."))?;
                let layer = w.ple(&name, c, released_bf16)?;
                let mut state = layer.start_with(&mut self.reader)?;
                if let Some(saved) = &self.ple {
                    state.restore(saved.clone());
                }
                residual = residual.add(&state.forward(tokens, &residual)?)?;
                ple_pending = Some(state.snapshot());
                observe(index, "after_ple", &residual)?;
            }
            let mix_name = format!("{prefix}attn_hyper_connection.");
            let mix = stage_weights(&mut stage, &mix_name, |_| true)?.mix(
                c,
                &mix_name,
                true,
                released_bf16,
            )?;
            let mixed = mix.mix(&residual)?;
            observe(index, "attention_input", &mixed.mixed)?;
            let (block, cache) = match kind {
                LayerKind::LinearAttention => {
                    let name = format!("{prefix}linear_attn.");
                    let layer =
                        stage_weights(&mut stage, &name, |_| true)?.gdn(&name, c, released_bf16)?;
                    let mut state = match &self.caches[index] {
                        Some(Cache::Gdn(cache)) => layer.resume(cache.clone()),
                        None => layer.start()?,
                        _ => bail!("qwen4 serial text: wrong GDN cache at layer {index}"),
                    };
                    (state.forward(&mixed.mixed)?, Cache::Gdn(state.into_cache()))
                }
                LayerKind::IndexedAttention => {
                    let name = format!("{prefix}self_attn.");
                    let layer = stage_weights(&mut stage, &name, |_| true)?.selected(&name, c)?;
                    let mut state = match &self.caches[index] {
                        Some(Cache::Indexed(cache)) => layer.resume(cache.clone()),
                        None => layer.start(),
                        _ => bail!("qwen4 serial text: wrong indexed cache at layer {index}"),
                    };
                    let output = state.forward_with(&mixed.mixed, &cos, &sin, |name, tensor| {
                        if name == "selected_ids" {
                            observe(index, name, tensor)?;
                        }
                        Ok(())
                    })?;
                    (output, Cache::Indexed(state.into_cache()))
                }
            };
            pending.push(Some(cache));
            residual = mixed.combine(&block)?;
            observe(index, "after_attention", &residual)?;
            let name = format!("{prefix}mlp_hyper_connection.");
            let mix =
                stage_weights(&mut stage, &name, |_| true)?.mix(c, &name, true, released_bf16)?;
            let mixed = mix.mix(&residual)?;
            let mlp = format!("{prefix}mlp.");
            let mut w = stage_weights(&mut stage, &mlp, |name| !name.contains(".experts."))?;
            let gate = w.take(&mlp, "gate.weight")?;
            check_cpu_tensor(
                &gate,
                &[c.num_experts, c.hidden_size],
                model.dtype,
                "full expert router",
            )?;
            let route = moe::Router::new(&gate, c.num_experts_per_tok, c.norm_topk_prob)?
                .forward(&mixed.mixed)?;
            observe(index, "expert_ids", &route.expert_ids)?;
            let ids: Vec<_> = route
                .expert_ids
                .flatten_all()?
                .to_vec1::<u32>()?
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let gate_up = gather(&mut stage, &format!("{mlp}experts.gate_up_proj"), &ids)?;
            let down = gather(&mut stage, &format!("{mlp}experts.down_proj"), &ids)?;
            let experts = moe::Block::new_serial(
                moe::Weights {
                    router: gate,
                    expert_gate_up: gate_up,
                    expert_down: down,
                    shared_gate: w.take(&mlp, "shared_expert.gate_proj.weight")?,
                    shared_up: w.take(&mlp, "shared_expert.up_proj.weight")?,
                    shared_down: w.take(&mlp, "shared_expert.down_proj.weight")?,
                    shared_router: w.take(&mlp, "shared_expert_gate.weight")?,
                },
                ids,
                c.num_experts_per_tok,
                c.norm_topk_prob,
                model.precision == Precision::Q8SharedDown,
                released_bf16,
            )?;
            let (out, packed) = experts.forward_routed(&mixed.mixed, &route)?;
            residual = mixed.combine(&out)?;
            dispatches += packed;
            observe(index, "after_experts", &residual)?;
        }
        let bytes = cache_bytes(&self.caches, self.ple.as_ref())
            + cache_bytes(&pending, ple_pending.as_ref());
        if bytes > CACHE_LIMIT {
            bail!("qwen4 serial text: transactional sequence caches exceed {CACHE_LIMIT} bytes")
        }
        let logits = {
            let mut stage = self.source.stage(WEIGHT_LIMIT, model.dtype);
            let prefix = "hyper_connection_mixer.";
            let mixer = stage_weights(&mut stage, prefix, |_| true)?.mix(
                c,
                prefix,
                false,
                released_bf16,
            )?;
            let hidden = mixer.mix(&residual)?.mixed;
            observe(c.layer_types.len(), "final_mix", &hidden)?;
            let head = stage.tensor("lm_head.weight", None)?;
            check_cpu_tensor(
                &head,
                &[c.vocab_size as usize, c.hidden_size],
                model.dtype,
                "LM head",
            )?;
            require_finite(&head, "LM head weight")?;
            let logits = linear(&hidden, &head.to_dtype(DType::F32)?.t()?)?;
            require_finite(&logits, "final logits")?;
            observe(c.layer_types.len(), "logits", &logits)?;
            logits
        };
        self.caches = pending;
        self.ple = ple_pending;
        self.position += n;
        Ok((logits, dispatches))
    }
}

fn stage_weights(
    stage: &mut Stage<'_>,
    prefix: &str,
    include: impl Fn(&str) -> bool,
) -> Result<Weights> {
    let mut tensors = HashMap::new();
    for name in stage.prefix(prefix) {
        if include(&name) {
            let tensor = stage.tensor(&name, None)?;
            tensors.insert(name, tensor);
        }
    }
    Ok(Weights(tensors))
}

fn gather(stage: &mut Stage<'_>, name: &str, ids: &[u32]) -> Result<Tensor> {
    let mut tensors = Vec::with_capacity(ids.len());
    for &id in ids {
        let tensor = stage.tensor(name, Some(id))?;
        require_finite(&tensor, name)?;
        tensors.push(tensor);
    }
    Tensor::stack(&tensors, 0)
}

fn tensor_bytes(tensor: &Tensor) -> usize {
    tensor.elem_count() * tensor.dtype().size_in_bytes()
}

fn cache_bytes(caches: &[Option<Cache>], ple: Option<&ple::Snapshot<'_>>) -> usize {
    caches
        .iter()
        .flatten()
        .map(|cache| match cache {
            Cache::Gdn((a, b)) => tensor_bytes(a) + tensor_bytes(b),
            Cache::Indexed(cache) => cache.bytes(),
        })
        .sum::<usize>()
        + ple.map_or(0, ple::Snapshot::bytes)
}

fn rope(
    c: &Config<Vec<LayerKind>>,
    position: usize,
    n: usize,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let factors: Vec<_> = (0..c.rotary_width)
        .step_by(2)
        .map(|lane| {
            (c.rope_theta as f32)
                .powf(lane as f32 / c.rotary_width as f32)
                .recip()
        })
        .collect();
    let mut cos = Vec::with_capacity(n * c.rotary_width);
    let mut sin = Vec::with_capacity(n * c.rotary_width);
    for pos in position..position + n {
        for factor in factors.iter().chain(&factors) {
            let angle = pos as f32 * factor;
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    let shape = (n, c.rotary_width);
    let tensor = |values| Tensor::from_vec(values, shape, &Device::Cpu)?.to_dtype(dtype);
    Ok((tensor(cos)?, tensor(sin)?))
}

fn released_config(
    source_lock: &[u8],
    checkpoint_config: &[u8],
    ple_constants: &[u8],
) -> Result<(Config<Vec<LayerKind>>, usize)> {
    use sha2::{Digest, Sha256};

    if format!("{:x}", Sha256::digest(source_lock)) != RELEASED_LOCK_SHA256 {
        bail!("qwen4 serial text: unexpected released source lock")
    }
    let lock: Value = serde_json::from_slice(source_lock).map_err(Error::wrap)?;
    if lock["artifacts"]["checkpoint/config.json"]["sha256"]
        != format!("{:x}", Sha256::digest(checkpoint_config))
    {
        bail!("qwen4 serial text: released config differs from the source lock")
    }
    let source: Value = serde_json::from_slice(checkpoint_config).map_err(Error::wrap)?;
    let text = &source["text_config"];
    let constants: Value = serde_json::from_slice(ple_constants).map_err(Error::wrap)?;
    let values = &constants["constants"];
    if constants["revision"] != lock["model_revision"] {
        bail!("qwen4 serial text: PLE constants refer to a different source revision")
    }
    for name in [
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    ] {
        let signed: Vec<i64> =
            serde_json::from_value(values[name]["values"].clone()).map_err(Error::wrap)?;
        let bytes: Vec<_> = signed.into_iter().flat_map(i64::to_le_bytes).collect();
        if lock["i64_constants"][name]["payload_sha256"] != format!("{:x}", Sha256::digest(&bytes))
        {
            bail!("qwen4 serial text: pinned PLE constant digest mismatch: {name}")
        }
    }
    let natural = |value: &Value| {
        value
            .as_u64()
            .ok_or_else(|| Error::Msg("qwen4 serial text: invalid pinned dimension".into()))
    };
    let offsets: Vec<u64> = serde_json::from_value(values["ngram_heads_offsets"]["values"].clone())
        .map_err(Error::wrap)?;
    let sizes: Vec<u64> =
        serde_json::from_value(values["ngram_heads_vocab_sizes"]["values"].clone())
            .map_err(Error::wrap)?;
    let heads = (natural(&text["ngram_size"])? - 1) * natural(&text["heads_per_ngram"])?;
    let embedding = natural(&text["ple_embed_dim"])?;
    let logical_rows = offsets
        .last()
        .zip(sizes.last())
        .map(|(offset, size)| offset + size)
        .ok_or_else(|| Error::Msg("qwen4 serial text: empty pinned PLE constants".into()))?;
    let alignment = natural(&text["make_ngram_vocab_size_divisible_by"])?;
    let padded_rows = logical_rows.div_ceil(alignment) * alignment;
    let head = natural(&text["head_dim"])?;
    let factor = text["rope_parameters"]["partial_rotary_factor"]
        .as_f64()
        .ok_or_else(|| Error::Msg("qwen4 serial text: missing pinned rotary fraction".into()))?;
    let rotary = head as f64 * factor;
    if rotary.fract() != 0.
        || rotary <= 0.
        || rotary > head as f64
        || !embedding.is_multiple_of(heads)
    {
        bail!("qwen4 serial text: incompatible pinned rotary or PLE geometry")
    }
    let fields = [
        "layer_types",
        "hidden_size",
        "vocab_size",
        "eos_token_id",
        "hc_count",
        "hc_lowrank",
        "rms_norm_eps",
        "hidden_act",
        "output_gate_type",
        "attention_bias",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_compress_ratio",
        "indexer_budget",
        "ple_layer_ids",
        "ple_conv_kernel_size",
    ];
    let mut normalized: Map<_, _> = fields
        .into_iter()
        .map(|key| (key.into(), text[key].clone()))
        .collect();
    normalized.insert("max_position_embeddings".into(), CONTEXT.into());
    // The pinned reference configuration defaults to normalized top-k.
    normalized.insert("norm_topk_prob".into(), true.into());
    normalized.insert(
        "rope_theta".into(),
        text["rope_parameters"]["rope_theta"].clone(),
    );
    normalized.insert("rotary_width".into(), (rotary as u64).into());
    normalized.insert(
        "ple".into(),
        serde_json::json!({
            "ngram_size": text["ngram_size"], "heads_per_ngram": text["heads_per_ngram"],
            "row_width": embedding / heads, "padded_rows": padded_rows,
            "multipliers": values["layer_multipliers"]["values"],
            "head_vocab_sizes": values["ngram_heads_vocab_sizes"]["values"],
            "head_offsets": values["ngram_heads_offsets"]["values"],
        }),
    );
    let config = serde_json::from_value(Value::Object(normalized)).map_err(Error::wrap)?;
    Ok((
        config,
        usize::try_from(natural(&text["split_ngram_parts"])?).map_err(Error::wrap)?,
    ))
}

#[cfg(test)]
#[path = "serial_tests.rs"]
mod tests;
