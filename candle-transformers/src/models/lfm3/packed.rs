//! Strict loader for the model-free LFM3 ternary fixture bundle.

use super::{Config, LayerType, Model};
use candle::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle::{bail, DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

const SCHEMA: &str = "candle.lfm3.ternary-bundle.v1";
const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 384;
const MAX_CONFIG_BYTES: u64 = 1 << 20;
const MAX_GGUF_BYTES: u64 = 8 << 20;
pub(super) const RETAINED_W3_BLOCK: usize = 512;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    policy: String,
    files: ManifestFiles,
    rotation: Rotation,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFiles {
    #[serde(rename = "config.json")]
    config: FileDigest,
    #[serde(rename = "weights.gguf")]
    weights: FileDigest,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileDigest {
    pub(super) bytes: u64,
    pub(super) sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rotation {
    block: usize,
    signs_by_width: HashMap<String, Vec<i8>>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PackedMetadata {
    pub packed_tensor_count: usize,
    pub packed_weight_bytes: usize,
    pub shared_embedding_head: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_tensor_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_weight_bytes: Option<usize>,
}

#[derive(Clone, Copy)]
enum FixturePolicy {
    AllPacked,
    PackedW3,
}

#[derive(Debug, Clone)]
struct RotationSigns {
    hidden: Vec<f32>,
    intermediate: Vec<f32>,
}

#[derive(Debug, Clone)]
enum SurroundingProjections {
    Packed {
        gate: QMatMul,
        down: QMatMul,
        intermediate_signs: Vec<f32>,
    },
    Dense {
        gate: Linear,
        down: Linear,
    },
}

/// A fixture FFN with an explicitly packed up projection.
#[derive(Debug, Clone)]
pub(super) struct PackedMlp {
    up: QMatMul,
    hidden_signs: Vec<f32>,
    surrounding: SurroundingProjections,
    retained_w3: bool,
}

impl PackedMlp {
    fn new(
        gate: Arc<QTensor>,
        up: Arc<QTensor>,
        down: Arc<QTensor>,
        signs: &RotationSigns,
    ) -> Self {
        Self {
            up: QMatMul::QTensor(up),
            hidden_signs: signs.hidden.clone(),
            surrounding: SurroundingProjections::Packed {
                gate: QMatMul::QTensor(gate),
                down: QMatMul::QTensor(down),
                intermediate_signs: signs.intermediate.clone(),
            },
            retained_w3: false,
        }
    }

    fn mixed(gate: Tensor, up: Arc<QTensor>, down: Tensor, hidden_signs: &[f32]) -> Self {
        Self {
            up: QMatMul::QTensor(up),
            hidden_signs: hidden_signs.to_vec(),
            surrounding: SurroundingProjections::Dense {
                gate: Linear::new(gate, None),
                down: Linear::new(down, None),
            },
            retained_w3: false,
        }
    }

    pub(super) fn retained_w3(gate: Tensor, up: Arc<QTensor>, down: Tensor, hidden: usize) -> Self {
        let signs = (0..hidden)
            .map(|i| if (i * 19 + i / 7) % 11 < 5 { 1.0 } else { -1.0 })
            .collect::<Vec<_>>();
        let mut mlp = Self::mixed(gate, up, down, &signs);
        mlp.retained_w3 = true;
        mlp
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let rotated = if self.retained_w3 {
            rotate_retained_w3(x, &self.hidden_signs)?
        } else {
            rotate_last_dim(x, &self.hidden_signs)?
        };
        match &self.surrounding {
            SurroundingProjections::Packed {
                gate,
                down,
                intermediate_signs,
            } => {
                let gate = gate.forward(&rotated)?;
                let up = self.up.forward(&rotated)?;
                let intermediate = (candle_nn::ops::silu(&gate)? * up)?;
                down.forward(&rotate_last_dim(&intermediate, intermediate_signs)?)
            }
            SurroundingProjections::Dense { gate, down } => {
                let gate = gate.forward(x)?;
                let up = self.up.forward(&rotated)?;
                down.forward(&(candle_nn::ops::silu(&gate)? * up)?)
            }
        }
    }
}

/// A validated, CPU-only fixture bundle. Files are fixed siblings of manifest.json.
pub struct Bundle {
    config: Config,
    tensors: HashMap<String, Tensor>,
    packed_ffns: Vec<PackedMlp>,
    metadata: PackedMetadata,
}

impl Bundle {
    /// Load and fully validate a `manifest.json` or its containing directory.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let manifest_path = if path.is_dir() {
            path.join("manifest.json")
        } else {
            path.to_path_buf()
        };
        let directory = manifest_path
            .parent()
            .ok_or_else(|| candle::Error::Msg("packed bundle has no parent directory".into()))?;
        let manifest_bytes = read_bounded(&manifest_path, 64 * 1024)?;
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| candle::Error::Msg(format!("invalid packed manifest: {error}")))?;
        let policy = match (manifest.schema.as_str(), manifest.policy.as_str()) {
            (SCHEMA, "fixture-ffn-v1") => FixturePolicy::AllPacked,
            (SCHEMA, "fixture-w3-v1") => FixturePolicy::PackedW3,
            _ => bail!("unsupported packed bundle schema or policy"),
        };
        let signs = fixture_signs(&manifest.rotation, policy)?;

        let config_path = directory.join("config.json");
        let weights_path = directory.join("weights.gguf");
        let mut config_file =
            open_verified(&config_path, &manifest.files.config, MAX_CONFIG_BYTES)?;
        let config_bytes = read_bounded_file(&mut config_file, MAX_CONFIG_BYTES as usize)?;
        let config: Config = serde_json::from_slice(&config_bytes)
            .map_err(|error| candle::Error::Msg(format!("invalid LFM3 config: {error}")))?;
        config.validate()?;
        validate_fixture_config(&config)?;
        let mixed = matches!(policy, FixturePolicy::PackedW3);
        if mixed && !config.tie_word_embeddings {
            bail!("fixture-w3-v1 requires a tied F32 embedding and output head")
        }
        if mixed && !config.is_causal {
            bail!("fixture-w3-v1 requires a causal configuration")
        }

        let expected = expected_tensors(&config, policy)?;
        let mut file = open_verified(&weights_path, &manifest.files.weights, MAX_GGUF_BYTES)?;
        let content = gguf_file::Content::read_with_limits(
            &mut file,
            gguf_file::ContentReadLimits {
                max_tensor_count: 256,
                max_metadata_count: 256,
                max_string_length: 4096,
                max_array_elements: 4096,
                max_header_bytes: 4 << 20,
            },
        )?;
        let payload_bytes = manifest
            .files
            .weights
            .bytes
            .checked_sub(content.tensor_data_offset)
            .ok_or_else(|| candle::Error::Msg("packed GGUF tensor payload is missing".into()))?;
        validate_coverage(&content.tensor_infos, &expected, payload_bytes)?;

        let mut tensors = HashMap::with_capacity(expected.len());
        let mut packed_by_layer = vec![None; config.num_hidden_layers];
        let mut packed_tensor_count = 0usize;
        let mut packed_weight_bytes = 0usize;
        let mut dense_weight_bytes = 0usize;
        for (name, (_, is_packed)) in &expected {
            let info = content
                .tensor_infos
                .get(name)
                .ok_or_else(|| candle::Error::Msg(format!("missing GGUF tensor {name}")))?;
            let tensor = info.read(&mut file, content.tensor_data_offset, &Device::Cpu)?;
            if *is_packed {
                let layer = layer_index(name)?;
                let component = packed_component(name)?;
                let row = packed_by_layer
                    .get_mut(layer)
                    .ok_or_else(|| {
                        candle::Error::Msg("packed FFN layer index out of range".into())
                    })?
                    .get_or_insert_with(|| [None, None, None]);
                let slot = match component {
                    "w1" => 0,
                    "w3" => 1,
                    "w2" => 2,
                    _ => bail!("unsupported packed FFN component {component}"),
                };
                row[slot] = Some(Arc::new(tensor));
                packed_tensor_count = packed_tensor_count
                    .checked_add(1)
                    .ok_or_else(|| candle::Error::Msg("packed tensor count overflow".into()))?;
                let packed_tensor = row[slot]
                    .as_ref()
                    .ok_or_else(|| candle::Error::Msg("packed tensor insertion failed".into()))?;
                packed_weight_bytes = packed_weight_bytes
                    .checked_add(packed_tensor.storage_size_in_bytes())
                    .ok_or_else(|| candle::Error::Msg("packed byte count overflow".into()))?;
            } else {
                let dense = tensor.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
                let bytes = dense.elem_count().checked_mul(DType::F32.size_in_bytes());
                dense_weight_bytes = bytes
                    .and_then(|bytes| dense_weight_bytes.checked_add(bytes))
                    .ok_or_else(|| candle::Error::Msg("dense byte count overflow".into()))?;
                let variable_name = name.strip_prefix("model.").unwrap_or(name);
                tensors.insert(variable_name.to_owned(), dense);
            }
        }

        let dense_tensor_count = tensors.len();
        let packed_ffns = packed_by_layer
            .into_iter()
            .enumerate()
            .map(|(index, row)| {
                let row = row.ok_or_else(|| {
                    candle::Error::Msg("packed layer has no FFN tensor set".into())
                })?;
                match (policy, row) {
                    (FixturePolicy::AllPacked, [Some(gate), Some(up), Some(down)]) => {
                        Ok(PackedMlp::new(gate, up, down, &signs))
                    }
                    (FixturePolicy::PackedW3, [None, Some(up), None]) => {
                        let mut take = |role| {
                            let name = format!("layers.{index}.feed_forward.{role}.weight");
                            tensors.remove(&name).ok_or_else(|| {
                                candle::Error::Msg(format!("missing dense FFN weight {name}"))
                            })
                        };
                        Ok(PackedMlp::mixed(
                            take("w1")?,
                            up,
                            take("w2")?,
                            &signs.hidden,
                        ))
                    }
                    _ => bail!("packed layer does not match the declared fixture FFN roles"),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let metadata = PackedMetadata {
            packed_tensor_count,
            packed_weight_bytes,
            shared_embedding_head: config.tie_word_embeddings,
            dense_tensor_count: mixed.then_some(dense_tensor_count),
            dense_weight_bytes: mixed.then_some(dense_weight_bytes),
        };
        Ok(Self {
            config,
            tensors,
            packed_ffns,
            metadata,
        })
    }

    /// Build the validated model and return its config and packed accounting.
    pub fn into_model(self) -> Result<(Config, Model, PackedMetadata)> {
        let Self {
            config,
            tensors,
            packed_ffns,
            metadata,
        } = self;
        let builder = VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu);
        let head = (!config.tie_word_embeddings).then(|| builder.pp("lm_head"));
        let ffns = packed_ffns.into_iter().map(Some).collect();
        let model = Model::new_with_packed(&config, builder, head, Some(ffns))?;
        if metadata.shared_embedding_head
            != (model.embedding.embeddings().id() == model.lm_head.weight().id())
        {
            bail!("packed fixture embedding and output head residency does not match its configuration")
        }
        Ok((config, model, metadata))
    }
}

fn fixture_signs(rotation: &Rotation, policy: FixturePolicy) -> Result<RotationSigns> {
    let widths = &rotation.signs_by_width;
    if rotation.block != HIDDEN {
        bail!("packed fixture rotation requires block 128")
    }
    let hidden = widths.get("128").ok_or_else(|| {
        candle::Error::Msg("packed fixture rotation requires 128-wide signs".into())
    })?;
    let intermediate = match (policy, widths.get("384"), widths.len()) {
        (FixturePolicy::AllPacked, Some(signs), 2) => parse_signs(signs, INTERMEDIATE)?,
        (FixturePolicy::PackedW3, None, 1) => {
            if hidden
                .iter()
                .enumerate()
                .any(|(i, &sign)| sign != if (i * 19 + i / 7) % 11 < 5 { 1 } else { -1 })
            {
                bail!("fixture-w3-v1 rotation signs differ from the frozen policy")
            }
            Vec::new()
        }
        _ => bail!("packed fixture rotation widths do not match the declared policy"),
    };
    Ok(RotationSigns {
        hidden: parse_signs(hidden, HIDDEN)?,
        intermediate,
    })
}

fn validate_fixture_config(config: &Config) -> Result<()> {
    if config.hidden_size != HIDDEN
        || config.intermediate_size != INTERMEDIATE
        || config.vocab_size != 64
        || config.num_hidden_layers != 3
        || config.layer_types
            != [
                LayerType::Conv,
                LayerType::SlidingAttention,
                LayerType::FullAttention,
            ]
        || config.max_position_embeddings != 16
        || config.sliding_window != 4
        || config.conv_kernel_size != 3
        || !config.conv_bias
        || !config.use_sandwich_norm
        || config.num_attention_heads != 4
        || config.num_key_value_heads != 2
        || config.head_dim != 32
    {
        bail!("packed fixture policies require the declared 128/384, three-layer configuration")
    }
    Ok(())
}

fn parse_signs(input: &[i8], width: usize) -> Result<Vec<f32>> {
    if input.len() != width || input.iter().any(|sign| !matches!(sign, -1 | 1)) {
        bail!("rotation signs must contain exactly {width} values in {{-1, 1}}")
    }
    Ok(input.iter().map(|sign| *sign as f32).collect())
}

fn rotate_last_dim(input: &Tensor, signs: &[f32]) -> Result<Tensor> {
    let width = input.dim(candle::D::Minus1)?;
    if width != signs.len() || !width.is_multiple_of(HIDDEN) {
        bail!("LFM3 packed rotation width mismatch")
    }
    let shape = input.dims().to_vec();
    let values = input
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut output = vec![0.0f32; values.len()];
    let scale = (HIDDEN as f32).sqrt().recip();
    let rows = values.len() / width;
    for row in 0..rows {
        let row_start = row * width;
        for block in 0..(width / HIDDEN) {
            let start = row_start + block * HIDDEN;
            for basis in 0..HIDDEN {
                let mut sum = 0.0f32;
                for input_index in 0..HIDDEN {
                    let sign = if (basis & input_index).count_ones().is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    sum += values[start + input_index] * signs[block * HIDDEN + input_index] * sign;
                }
                output[start + basis] = sum * scale;
            }
        }
    }
    Tensor::from_vec(output, shape, input.device())
}

pub(in crate::models) fn rotate_retained_w3(input: &Tensor, signs: &[f32]) -> Result<Tensor> {
    let width = input.dim(candle::D::Minus1)?;
    let block = RETAINED_W3_BLOCK;
    if width == 0 || width != signs.len() || !width.is_multiple_of(block) {
        bail!("signed 512-wide Hadamard rotation width mismatch")
    }
    let mut values = input.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    let scale = (1.0f64 / (block as f64).sqrt()) as f32;
    for row in values.chunks_exact_mut(width) {
        for (value, sign) in row.iter_mut().zip(signs) {
            *value *= sign;
        }
        for group in row.chunks_exact_mut(block) {
            let mut stride = 1;
            while stride < block {
                for pair in group.chunks_exact_mut(2 * stride) {
                    let (left, right) = pair.split_at_mut(stride);
                    for (a, b) in left.iter_mut().zip(right) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                stride *= 2;
            }
            for value in group {
                *value *= scale;
            }
        }
    }
    Tensor::from_vec(values, input.dims(), input.device())
}

fn expected_tensors(
    config: &Config,
    policy: FixturePolicy,
) -> Result<HashMap<String, (Vec<usize>, bool)>> {
    let mut expected = HashMap::new();
    let pack_all = matches!(policy, FixturePolicy::AllPacked);
    let mut add = |name: String, shape: Vec<usize>, packed: bool| -> Result<()> {
        let elements = shape
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .ok_or_else(|| candle::Error::Msg(format!("LFM3 tensor shape overflow for {name}")))?;
        if elements == 0 || expected.insert(name.clone(), (shape, packed)).is_some() {
            bail!("invalid or duplicate expected LFM3 tensor {name}")
        }
        Ok(())
    };
    add(
        "model.embed_tokens.weight".into(),
        vec![config.vocab_size, config.hidden_size],
        false,
    )?;
    add(
        "model.embedding_norm.weight".into(),
        vec![config.hidden_size],
        false,
    )?;
    if !config.tie_word_embeddings {
        add(
            "lm_head.weight".into(),
            vec![config.vocab_size, config.hidden_size],
            false,
        )?;
    }
    for (index, kind) in config.layer_types.iter().enumerate() {
        let prefix = format!("model.layers.{index}");
        for norm in ["operator_norm", "ffn_norm"] {
            add(
                format!("{prefix}.{norm}.weight"),
                vec![config.hidden_size],
                false,
            )?;
        }
        if config.use_sandwich_norm {
            for norm in ["post_operator_norm", "post_ffn_norm"] {
                add(
                    format!("{prefix}.{norm}.weight"),
                    vec![config.hidden_size],
                    false,
                )?;
            }
        }
        let ffn = format!("{prefix}.feed_forward");
        add(
            format!("{ffn}.w1.weight"),
            vec![config.intermediate_size, config.hidden_size],
            pack_all,
        )?;
        add(
            format!("{ffn}.w3.weight"),
            vec![config.intermediate_size, config.hidden_size],
            true,
        )?;
        add(
            format!("{ffn}.w2.weight"),
            vec![config.hidden_size, config.intermediate_size],
            pack_all,
        )?;
        match kind {
            LayerType::Conv => {
                let conv = format!("{prefix}.conv");
                add(
                    format!("{conv}.in_proj.weight"),
                    vec![3 * config.hidden_size, config.hidden_size],
                    false,
                )?;
                add(
                    format!("{conv}.in_proj.bias"),
                    vec![3 * config.hidden_size],
                    false,
                )?;
                add(
                    format!("{conv}.out_proj.weight"),
                    vec![config.hidden_size, config.hidden_size],
                    false,
                )?;
                add(
                    format!("{conv}.out_proj.bias"),
                    vec![config.hidden_size],
                    false,
                )?;
                add(
                    format!("{conv}.conv.weight"),
                    vec![config.hidden_size, 1, config.conv_kernel_size],
                    false,
                )?;
                add(format!("{conv}.conv.bias"), vec![config.hidden_size], false)?;
            }
            LayerType::FullAttention | LayerType::SlidingAttention => {
                let attn = format!("{prefix}.self_attn");
                for (name, rows, cols) in [
                    (
                        "q_proj",
                        config.num_attention_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    (
                        "k_proj",
                        config.num_key_value_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    (
                        "v_proj",
                        config.num_key_value_heads * config.head_dim,
                        config.hidden_size,
                    ),
                    (
                        "o_proj",
                        config.hidden_size,
                        config.num_attention_heads * config.head_dim,
                    ),
                    ("gate_proj", config.num_attention_heads, config.hidden_size),
                ] {
                    add(format!("{attn}.{name}.weight"), vec![rows, cols], false)?;
                }
                add(
                    format!("{attn}.q_norm.weight"),
                    vec![config.head_dim],
                    false,
                )?;
                add(
                    format!("{attn}.k_norm.weight"),
                    vec![config.head_dim],
                    false,
                )?;
            }
        }
    }
    Ok(expected)
}

fn validate_coverage(
    infos: &HashMap<String, gguf_file::TensorInfo>,
    expected: &HashMap<String, (Vec<usize>, bool)>,
    payload_bytes: u64,
) -> Result<()> {
    let names = infos.keys().collect::<HashSet<_>>();
    let expected_names = expected.keys().collect::<HashSet<_>>();
    if names != expected_names {
        let missing = expected_names
            .difference(&names)
            .map(|name| name.as_str())
            .collect::<Vec<_>>();
        let extra = names
            .difference(&expected_names)
            .map(|name| name.as_str())
            .collect::<Vec<_>>();
        bail!("packed GGUF tensor coverage mismatch; missing={missing:?}, extra={extra:?}")
    }
    for (name, (shape, packed)) in expected {
        let info = &infos[name];
        if info.shape.dims() != shape {
            bail!(
                "packed GGUF tensor {name} has shape {:?}, expected {shape:?}",
                info.shape.dims()
            )
        }
        let dtype_ok = if *packed {
            info.ggml_dtype == GgmlDType::PTQ1_0
        } else {
            info.ggml_dtype == GgmlDType::F32
        };
        if !dtype_ok {
            bail!(
                "packed GGUF tensor {name} has dtype {:?}, expected {}",
                info.ggml_dtype,
                if *packed { "PTQ1_0" } else { "F32" }
            )
        }
    }
    let mut by_offset: Vec<_> = infos.iter().collect();
    by_offset.sort_unstable_by_key(|(_, info)| info.offset);
    let mut previous_end = 0;
    for (name, info) in by_offset {
        if info.offset < previous_end {
            bail!("packed GGUF tensor payload overlaps another tensor: {name}")
        }
        let dtype = info.ggml_dtype;
        let bytes = (info.shape.elem_count() / dtype.block_size())
            .checked_mul(dtype.type_size())
            .ok_or_else(|| {
                candle::Error::Msg(format!("packed GGUF tensor {name} byte size overflow"))
            })?;
        previous_end = info
            .offset
            .checked_add(bytes as u64)
            .filter(|&end| end <= payload_bytes)
            .ok_or_else(|| {
                candle::Error::Msg(format!("packed GGUF tensor {name} exceeds payload bounds"))
            })?;
    }
    Ok(())
}

fn layer_index(name: &str) -> Result<usize> {
    let rest = name
        .strip_prefix("model.layers.")
        .ok_or_else(|| candle::Error::Msg(format!("not an LFM3 layer tensor: {name}")))?;
    let (index, _) = rest
        .split_once('.')
        .ok_or_else(|| candle::Error::Msg(format!("invalid LFM3 layer tensor: {name}")))?;
    index.parse().map_err(candle::Error::msg)
}

fn packed_component(name: &str) -> Result<&str> {
    let component = name
        .strip_prefix("model.layers.")
        .and_then(|rest| rest.split_once(".feed_forward."))
        .map(|(_, rest)| rest)
        .and_then(|rest| rest.strip_suffix(".weight"))
        .ok_or_else(|| candle::Error::Msg(format!("invalid packed FFN tensor name {name}")))?;
    if matches!(component, "w1" | "w2" | "w3") {
        Ok(component)
    } else {
        bail!("unexpected packed FFN component in {name}")
    }
}

pub(super) fn open_verified(path: &Path, expected: &FileDigest, max_bytes: u64) -> Result<File> {
    if expected.bytes == 0 || expected.bytes > max_bytes || expected.sha256.len() != 64 {
        bail!("invalid size or SHA-256 declaration for {}", path.display())
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Keep the verified bytes stable while reading tensors from the same handle.
        options.share_mode(1); // FILE_SHARE_READ
    }
    let mut file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != expected.bytes {
        bail!("packed bundle byte length mismatch for {}", path.display())
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut bytes_seen = 0u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        bytes_seen = bytes_seen
            .checked_add(read as u64)
            .ok_or_else(|| candle::Error::Msg("bundle byte count overflow".into()))?;
        if bytes_seen > max_bytes || bytes_seen > expected.bytes {
            bail!("packed bundle grew while hashing: {}", path.display())
        }
        hasher.update(&buffer[..read]);
    }
    let actual = format!("{:x}", hasher.finalize());
    if bytes_seen != expected.bytes || actual != expected.sha256 {
        bail!("packed bundle SHA-256 mismatch for {}", path.display())
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(file)
}

pub(super) fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let metadata = std::fs::metadata(path)?;
    if !metadata.is_file() || metadata.len() > max_bytes as u64 {
        bail!(
            "file is not regular or exceeds the size limit: {}",
            path.display()
        )
    }
    let mut file = File::open(path)?;
    read_bounded_file(&mut file, max_bytes)
}

pub(super) fn read_bounded_file(file: &mut File, max_bytes: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.take(max_bytes as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        bail!("file grew beyond the size limit while reading")
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_coverage_rejects_overlapping_dense_roles() -> Result<()> {
        let expected = HashMap::from([
            ("left".to_string(), (vec![8], false)),
            ("right".to_string(), (vec![8], false)),
        ]);
        let info = |offset| gguf_file::TensorInfo {
            ggml_dtype: GgmlDType::F32,
            shape: candle::Shape::from(8),
            offset,
        };
        let mut infos = HashMap::from([
            ("left".to_string(), info(0)),
            ("right".to_string(), info(32)),
        ]);
        validate_coverage(&infos, &expected, 64)?;
        assert!(validate_coverage(&infos, &expected, 63).is_err());
        infos.insert("right".to_string(), info(0));
        assert!(validate_coverage(&infos, &expected, 64).is_err());
        Ok(())
    }
    use candle::quantized::QStorage;
    use half::f16;
    use std::borrow::Cow;

    fn values(count: usize, modulus: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 37 % modulus) as i32 - (modulus / 2) as i32) as f32 / 512.)
            .collect()
    }

    fn rotate_reference(input: &Tensor, signs: &[f32]) -> Result<Tensor> {
        let width = input.dim(candle::D::Minus1)?;
        let shape = input.dims().to_vec();
        let values = input.flatten_all()?.to_vec1::<f32>()?;
        let mut output = vec![0.0f32; values.len()];
        let scale = (HIDDEN as f32).sqrt().recip();
        for (source, destination) in values
            .chunks_exact(width)
            .zip(output.chunks_exact_mut(width))
        {
            for (block, signs) in signs.chunks_exact(HIDDEN).enumerate() {
                for basis in 0..HIDDEN {
                    let mut sum = 0.0f32;
                    for input_index in 0..HIDDEN {
                        let hadamard = if (basis & input_index).count_ones().is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        sum += source[block * HIDDEN + input_index] * signs[input_index] * hadamard;
                    }
                    destination[block * HIDDEN + basis] = sum * scale;
                }
            }
        }
        Tensor::from_vec(output, shape, input.device())
    }

    fn reference_projection(input: &Tensor, weight: &QTensor) -> Result<Tensor> {
        let (batch, sequence, _) = input.dims3()?;
        let input_width = input.dim(candle::D::Minus1)?;
        let flat = input.reshape((batch * sequence, input_width))?;
        let activation = QTensor::quantize(&flat, GgmlDType::Q8_0)?.dequantize(&Device::Cpu)?;
        let dense = weight.dequantize(&Device::Cpu)?;
        let output = activation.matmul(&dense.t()?)?;
        output.reshape((batch, sequence, dense.dim(0)?))
    }

    fn max_abs(left: &Tensor, right: &Tensor) -> Result<f32> {
        (left - right)?.abs()?.max_all()?.to_scalar::<f32>()
    }

    fn q8_dequantize_reference(input: &Tensor) -> Result<Tensor> {
        const BLOCK: usize = 32;
        let shape = input.dims().to_vec();
        let values = input.flatten_all()?.to_vec1::<f32>()?;
        if !values.len().is_multiple_of(BLOCK) {
            candle::bail!("reference Q8_0 input is not block aligned")
        }
        let mut output = Vec::with_capacity(values.len());
        for block in values.chunks_exact(BLOCK) {
            let max = block
                .iter()
                .fold(0f32, |current, value| current.max(value.abs()));
            let scale = if max == 0.0 { 0.0 } else { max / 127.0 };
            let stored_scale = f16::from_f32(scale).to_f32();
            let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            output.extend(
                block
                    .iter()
                    .map(|value| (value * inverse).round().clamp(-127.0, 127.0) * stored_scale),
            );
        }
        Tensor::from_vec(output, shape, input.device())
    }

    fn load_raw_ptq1(values: Vec<f32>, shape: (usize, usize)) -> Result<(QTensor, Vec<u8>)> {
        let source = Tensor::from_vec(values, shape, &Device::Cpu)?;
        let encoded = QTensor::quantize(&source, GgmlDType::PTQ1_0)?
            .data()?
            .into_owned();
        let malformed = encoded[..encoded.len() - 1].to_vec();
        assert!(
            QStorage::from_data(Cow::Owned(malformed), &Device::Cpu, GgmlDType::PTQ1_0).is_err()
        );
        let storage =
            QStorage::from_data(Cow::Owned(encoded.clone()), &Device::Cpu, GgmlDType::PTQ1_0)?;
        Ok((QTensor::new(storage, shape)?, encoded))
    }

    #[test]
    fn retained_w3_2048_matches_scalar_projection_for_prompt_and_decode() -> Result<()> {
        let device = &Device::Cpu;
        let hidden = 2048;
        let intermediate = 8;
        let (packed, _) = load_raw_ptq1(values(hidden * intermediate, 47), (intermediate, hidden))?;
        let packed = Arc::new(packed);
        let gate = Tensor::from_vec(
            values(hidden * intermediate, 29),
            (intermediate, hidden),
            device,
        )?;
        let down = Tensor::from_vec(
            values(hidden * intermediate, 19),
            (hidden, intermediate),
            device,
        )?;
        let mlp = PackedMlp::retained_w3(gate.clone(), packed.clone(), down.clone(), hidden);
        for rows in [4, 1] {
            let activations = values(rows * hidden, 59);
            let input = Tensor::from_slice(&activations, (1, rows, hidden), device)?;
            let block = RETAINED_W3_BLOCK;
            let mut oracle = Vec::with_capacity(activations.len());
            for (index, part) in activations.chunks_exact(block).enumerate() {
                let start = index * block % hidden;
                for lane in 0..block {
                    let sum: f64 = part
                        .iter()
                        .enumerate()
                        .map(|(i, &value)| {
                            let index = start + i;
                            let positive_sign = (index * 19 + index / 7) % 11 < 5;
                            let positive_basis = (i & lane).count_ones() % 2 == 0;
                            if positive_sign == positive_basis {
                                f64::from(value)
                            } else {
                                -f64::from(value)
                            }
                        })
                        .sum();
                    oracle.push((sum / (block as f64).sqrt()) as f32);
                }
            }
            let oracle = Tensor::from_vec(oracle, input.dims(), device)?;
            let rotated = rotate_retained_w3(&input, &mlp.hidden_signs)?;
            assert!(max_abs(&rotated, &oracle)? < 2e-5);
            // Use native-order rotations here so the comparison isolates quantized dot arithmetic.
            let q8 = q8_dequantize_reference(&rotated)?;
            let up = q8
                .reshape((rows, hidden))?
                .matmul(&packed.dequantize(device)?.t()?)?
                .reshape((1, rows, intermediate))?;
            let actual = mlp.up.forward(&rotated)?;
            assert!(max_abs(&actual, &up)? < 2e-4);
            let gate = Linear::new(gate.clone(), None).forward(&input)?;
            let expected =
                Linear::new(down.clone(), None).forward(&(candle_nn::ops::silu(&gate)? * up)?)?;
            assert!(max_abs(&mlp.forward(&input)?, &expected)? < 2e-3);
        }
        Ok(())
    }

    #[test]
    fn packed_gate_up_down_match_dense_dequantized_reference_at_512_by_2048() -> Result<()> {
        let device = &Device::Cpu;
        let hidden = 512;
        let intermediate = 2048;
        let signs = RotationSigns {
            hidden: (0..hidden)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect(),
            intermediate: (0..intermediate)
                .map(|i| if i % 5 < 2 { -1.0 } else { 1.0 })
                .collect(),
        };
        let gate = Arc::new(QTensor::quantize(
            &Tensor::from_vec(
                values(intermediate * hidden, 251),
                (intermediate, hidden),
                device,
            )?,
            GgmlDType::PTQ1_0,
        )?);
        let up = Arc::new(QTensor::quantize(
            &Tensor::from_vec(
                values(intermediate * hidden, 239),
                (intermediate, hidden),
                device,
            )?,
            GgmlDType::PTQ1_0,
        )?);
        let down = Arc::new(QTensor::quantize(
            &Tensor::from_vec(
                values(hidden * intermediate, 227),
                (hidden, intermediate),
                device,
            )?,
            GgmlDType::PTQ1_0,
        )?);
        let packed = PackedMlp::new(gate.clone(), up.clone(), down.clone(), &signs);
        let input = Tensor::from_vec(values(3 * hidden, 233), (1, 3, hidden), device)?;

        let gate_input = rotate_reference(&input, &signs.hidden)?;
        let gate = reference_projection(&gate_input, &gate)?;
        let up = reference_projection(&gate_input, &up)?;
        let activated = (candle_nn::ops::silu(&gate)? * up)?;
        let down_input = rotate_reference(&activated, &signs.intermediate)?;
        let expected = reference_projection(&down_input, &down)?;
        let actual = packed.forward(&input)?;
        assert_eq!(actual.dims(), [1, 3, hidden]);
        let error = max_abs(&actual, &expected)?;
        assert!(error <= 2e-4, "packed gate/up/down max_abs={error}");

        let tail = packed.forward(&input.narrow(1, 2, 1)?)?;
        let expected_tail = expected.narrow(1, 2, 1)?;
        assert_eq!(tail.dims(), [1, 1, hidden]);
        let tail_error = max_abs(&tail, &expected_tail)?;
        assert!(
            tail_error <= 2e-4,
            "packed output-tail max_abs={tail_error}"
        );
        Ok(())
    }

    #[test]
    fn mixed_dense_gate_down_and_raw_packed_w3_match_independent_q8_reference() -> Result<()> {
        let device = &Device::Cpu;
        let hidden = 512;
        let intermediate = 2048;
        let signs = RotationSigns {
            hidden: (0..hidden)
                .map(|i| if i % 7 < 3 { -1.0 } else { 1.0 })
                .collect(),
            intermediate: (0..intermediate)
                .map(|i| if i % 11 < 5 { -1.0 } else { 1.0 })
                .collect(),
        };
        let gate = candle_nn::Linear::new(
            Tensor::from_vec(
                values(intermediate * hidden, 241),
                (intermediate, hidden),
                device,
            )?,
            None,
        );
        let down = candle_nn::Linear::new(
            Tensor::from_vec(
                values(hidden * intermediate, 229),
                (hidden, intermediate),
                device,
            )?,
            None,
        );
        let (raw_w3, bytes) =
            load_raw_ptq1(values(intermediate * hidden, 223), (intermediate, hidden))?;
        let expected_bytes = (intermediate * hidden / 128) * 28;
        assert_eq!(raw_w3.dtype(), GgmlDType::PTQ1_0);
        assert_eq!(raw_w3.storage_size_in_bytes(), expected_bytes);
        assert_eq!(bytes.len(), expected_bytes);
        let dense_w3 = raw_w3.dequantize(device)?;
        let w3 = QMatMul::QTensor(Arc::new(raw_w3));
        assert!(matches!(&w3, QMatMul::QTensor(_)));

        let input = Tensor::from_vec(values(3 * hidden, 211), (1, 3, hidden), device)?;
        let rotated = rotate_last_dim(&input, &signs.hidden)?;
        let gate_value = gate.forward(&input)?;
        let actual_w3 = w3.forward(&rotated)?;
        let expected_rotated = rotate_reference(&input, &signs.hidden)?;
        let expected_w3 = q8_dequantize_reference(&expected_rotated)?
            .reshape((3, hidden))?
            .matmul(&dense_w3.t()?)?
            .reshape((1, 3, intermediate))?;
        let expected =
            down.forward(&(candle_nn::ops::silu(&gate_value)? * expected_w3.clone())?)?;
        let actual = down.forward(&(candle_nn::ops::silu(&gate_value)? * actual_w3)?)?;
        assert_eq!(actual.dims(), [1, 3, hidden]);
        let error = max_abs(&actual, &expected)?;
        assert!(error <= 2e-4, "mixed w3 FFN max_abs={error}");

        let tail = w3.forward(&rotated.narrow(1, 2, 1)?)?;
        let expected_tail = expected_w3.narrow(1, 2, 1)?;
        assert_eq!(tail.dims(), [1, 1, intermediate]);
        let tail_error = max_abs(&tail, &expected_tail)?;
        assert!(
            tail_error <= 2e-4,
            "mixed w3 output-tail max_abs={tail_error}"
        );

        for (input_width, output_width) in [(512, 2048), (2048, 512)] {
            check_raw_w3_width(input_width, output_width)?;
        }
        Ok(())
    }

    fn check_raw_w3_width(input_width: usize, output_width: usize) -> Result<()> {
        let source = Tensor::from_vec(
            values(output_width * input_width, 199),
            (output_width, input_width),
            &Device::Cpu,
        )?;
        let encoded = QTensor::quantize(&source, GgmlDType::PTQ1_0)?
            .data()?
            .into_owned();
        let expected_bytes = output_width * input_width / 128 * 28;
        assert_eq!(encoded.len(), expected_bytes);
        assert!(QStorage::from_data(
            Cow::Owned(encoded[..encoded.len() - 1].to_vec()),
            &Device::Cpu,
            GgmlDType::PTQ1_0,
        )
        .is_err());
        let storage = QStorage::from_data(Cow::Owned(encoded), &Device::Cpu, GgmlDType::PTQ1_0)?;
        let packed = QTensor::new(storage, (output_width, input_width))?;
        assert_eq!(packed.dtype(), GgmlDType::PTQ1_0);
        assert_eq!(packed.storage_size_in_bytes(), expected_bytes);
        let dense = packed.dequantize(&Device::Cpu)?;
        let qmatmul = QMatMul::QTensor(Arc::new(packed));
        assert!(matches!(&qmatmul, QMatMul::QTensor(_)));
        let input = Tensor::from_vec(
            values(2 * input_width, 197),
            (1, 2, input_width),
            &Device::Cpu,
        )?;
        let signs = (0..input_width)
            .map(|index| if index % 5 < 2 { -1.0 } else { 1.0 })
            .collect::<Vec<_>>();
        let rotated = rotate_last_dim(&input, &signs)?;
        let packed_output = qmatmul.forward(&rotated)?;
        let reference_input = q8_dequantize_reference(&rotate_reference(&input, &signs)?)?
            .reshape((2, input_width))?;
        let expected = reference_input
            .matmul(&dense.t()?)?
            .reshape((1, 2, output_width))?;
        assert_eq!(packed_output.dims(), [1, 2, output_width]);
        let error = max_abs(&packed_output, &expected)?;
        assert!(error <= 2e-4, "raw w3 width {input_width} max_abs={error}");
        Ok(())
    }
}
