//! Loader for the admitted standalone LFM3 checkpoint with one retained packed projection.

use super::packed::{open_verified, read_bounded, read_bounded_file, FileDigest, PackedMlp};
use super::{Config, Model, PackedMetadata};
use candle::quantized::{GgmlDType, QStorage, QTensor};
use candle::{bail, DType, Device, Error, Result, Tensor};
use candle_nn::VarBuilder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

mod gguf;

const SCHEMA: &str = "candle.lfm3.real-checkpoint-admission.v1";
pub const REAL_W3_CANDIDATE_SHA256: &str =
    "06d7f8b112f007991a9dc9f12a179b908ce43367ea8a6d92c07ae5927e46b343";
// Hash of the audited source payload in extent order with only the original w3 omitted.
const BUNDLE_DENSE_SHA256: &str =
    "08b78d9b2ee62ea5586c59363cb42375b49fd5881c8bcd6762a180f9ab0ad56d";
const W3: &str = "model.layers.0.feed_forward.w3.weight";
const TABLE: &str = "model.embed_tokens.weight";
const PROMPT_ASSETS: [(&str, &str); 5] = [
    ("tokenizer", "tokenizer.json"),
    ("tokenizer_config", "tokenizer_config.json"),
    ("chat_template", "chat_template.jinja"),
    ("generation_config", "generation_config.json"),
    ("packed_manifest", "packed-manifest.json"),
];

#[derive(Debug, Deserialize, PartialEq)]
struct Extent {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Deserialize)]
struct Replacement {
    role: String,
    packed: FileDigest,
}

#[derive(Deserialize)]
struct Candidate {
    source_shard: FileDigest,
    source_header: FileDigest,
    assets: HashMap<String, FileDigest>,
    tensors: HashMap<String, Extent>,
    replaced_tensor: Replacement,
    tied_embedding_output_role: String,
}

fn decode_admission(mut value: serde_json::Value) -> Result<Candidate> {
    if value["schema"].as_str() != Some(SCHEMA)
        || value["candidate_sha256"].as_str() != Some(REAL_W3_CANDIDATE_SHA256)
        || value["inputs_verified"].as_bool() != Some(true)
    {
        bail!("expected the verified LFM3 single-w3 checkpoint admission")
    }
    let mut candidate = value["candidate"].take();
    candidate.sort_all_objects();
    let mut encoded = serde_json::to_vec(&candidate).map_err(Error::wrap)?;
    encoded.push(b'\n');
    if format!("{:x}", Sha256::digest(encoded)) != REAL_W3_CANDIDATE_SHA256 {
        bail!("LFM3 retained candidate SHA-256 mismatch (role, precision, extent, rotation or tie)")
    }
    serde_json::from_value(candidate).map_err(Error::wrap)
}

fn validate_extents(
    tensors: &HashMap<String, Extent>,
    payload_bytes: usize,
) -> Result<Vec<String>> {
    let mut records = tensors.iter().collect::<Vec<_>>();
    records.sort_unstable_by_key(|(_, extent)| extent.data_offsets[0]);
    let mut previous = 0;
    for (name, extent) in &records {
        let [start, end] = extent.data_offsets;
        let bytes = extent
            .shape
            .iter()
            .try_fold(2usize, |size, &dim| size.checked_mul(dim));
        if extent.dtype != "BF16"
            || extent.shape.is_empty()
            || start != previous
            || end <= start
            || end > payload_bytes
            || Some(end - start) != bytes
        {
            bail!("invalid BF16 tensor extent for {name}")
        }
        previous = end;
    }
    if previous != payload_bytes {
        bail!("unaccounted bytes in the LFM3 source shard")
    }
    Ok(records.into_iter().map(|(name, _)| name.clone()).collect())
}

fn verify_header(source: &mut File, candidate: &Candidate) -> Result<usize> {
    let header_bytes = usize::try_from(candidate.source_header.bytes).map_err(Error::wrap)?;
    if !(8..=1 << 20).contains(&header_bytes) {
        bail!("invalid LFM3 safetensors header size")
    }
    let mut header = vec![0u8; header_bytes];
    source.read_exact(&mut header)?;
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&header[..8]);
    if u64::from_le_bytes(prefix) != header_bytes as u64 - 8
        || format!("{:x}", Sha256::digest(&header)) != candidate.source_header.sha256
    {
        bail!("LFM3 safetensors header differs from the audited header")
    }
    let mut value: serde_json::Value = serde_json::from_slice(&header[8..]).map_err(Error::wrap)?;
    value
        .as_object_mut()
        .ok_or_else(|| Error::Msg("invalid LFM3 safetensors header object".into()))?
        .remove("__metadata__");
    let observed: HashMap<String, Extent> = serde_json::from_value(value).map_err(Error::wrap)?;
    if observed != candidate.tensors {
        bail!("LFM3 source tensor roles, precisions, shapes or extents differ")
    }
    Ok(header_bytes)
}

fn compact_extents(tensors: &mut HashMap<String, Extent>) -> Result<usize> {
    let removed = tensors
        .remove(W3)
        .ok_or_else(|| Error::Msg("missing original LFM3 w3 extent".into()))?;
    let [start, end] = removed.data_offsets;
    let gap = end - start;
    for extent in tensors.values_mut() {
        if extent.data_offsets[0] >= end {
            extent.data_offsets = extent.data_offsets.map(|offset| offset - gap);
        }
    }
    Ok(gap)
}

fn read_dense(
    source: &mut impl Read,
    buffer: &mut [u8],
    extent: &Extent,
    device: &Device,
) -> Result<Tensor> {
    let [start, end] = extent.data_offsets;
    let mut values = Vec::with_capacity((end - start) / 2);
    let mut remaining = end - start;
    while remaining > 0 {
        let len = remaining.min(buffer.len());
        source.read_exact(&mut buffer[..len])?;
        values.extend(
            buffer[..len].chunks_exact(2).map(|pair| {
                f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16)
            }),
        );
        remaining -= len;
    }
    Tensor::from_vec(values, extent.shape.as_slice(), device)
}

/// Retains a verified read handle and weight extents. `open` does not allocate model tensors.
pub struct RealW3Checkpoint {
    config: Config,
    candidate: Candidate,
    source: File,
    header_bytes: usize,
    order: Vec<String>,
    raw_w3: Vec<u8>,
}

impl RealW3Checkpoint {
    /// Admit the exact standalone checkpoint, dense config, and the layer-0 `w3` sidecar.
    pub fn open(admission: &Path, config: &Path, weights: &Path, packed_w3: &Path) -> Result<Self> {
        let candidate = Self::read_admission(admission)?;
        let (config, raw_w3) = Self::read_config_and_packed(&candidate, config, packed_w3)?;
        let mut source = open_verified(weights, &candidate.source_shard, 4 << 30)?;
        let header_bytes = verify_header(&mut source, &candidate)?;
        let payload_bytes =
            usize::try_from(candidate.source_shard.bytes).map_err(Error::wrap)? - header_bytes;
        let order = validate_extents(&candidate.tensors, payload_bytes)?;
        Ok(Self {
            config,
            candidate,
            source,
            header_bytes,
            order,
            raw_w3,
        })
    }

    /// Open the independent pinned bundle exported by `tools.lfm3.ternary export-real`.
    pub fn open_bundle(root: &Path) -> Result<Self> {
        let mut candidate = Self::read_admission(&root.join("admission.json"))?;
        let (config, raw_w3) = Self::read_config_and_packed(
            &candidate,
            &root.join("config.json"),
            &root.join("w3.ptq1"),
        )?;
        for (role, name) in PROMPT_ASSETS {
            open_verified(&root.join(name), &candidate.assets[role], 32 << 20)?;
        }
        let source_payload =
            usize::try_from(candidate.source_shard.bytes - candidate.source_header.bytes)
                .map_err(Error::wrap)?;
        validate_extents(&candidate.tensors, source_payload)?;
        let dense_bytes = source_payload - compact_extents(&mut candidate.tensors)?;
        let order = validate_extents(&candidate.tensors, dense_bytes)?;
        let dense = FileDigest {
            bytes: dense_bytes as u64,
            sha256: BUNDLE_DENSE_SHA256.to_owned(),
        };
        let source = open_verified(&root.join("dense.bf16"), &dense, 4 << 30)?;
        Ok(Self {
            config,
            candidate,
            source,
            header_bytes: 0,
            order,
            raw_w3,
        })
    }

    fn read_admission(admission: &Path) -> Result<Candidate> {
        if !cfg!(windows) {
            bail!("the retained LFM3 checkpoint requires Windows read-only file sharing")
        }
        let bytes = read_bounded(admission, 128 * 1024)?;
        decode_admission(serde_json::from_slice(&bytes).map_err(Error::wrap)?)
    }

    fn read_config_and_packed(
        candidate: &Candidate,
        config: &Path,
        packed_w3: &Path,
    ) -> Result<(Config, Vec<u8>)> {
        let (config, packed_len) = Self::read_config(candidate, config)?;
        let mut packed_file = open_verified(packed_w3, &candidate.replaced_tensor.packed, 8 << 20)?;
        let raw_w3 = read_bounded_file(&mut packed_file, packed_len)?;
        Ok((config, raw_w3))
    }

    fn read_config(candidate: &Candidate, config: &Path) -> Result<(Config, usize)> {
        let mut config_file = open_verified(config, &candidate.assets["config"], 1 << 20)?;
        let config: Config = serde_json::from_slice(&read_bounded_file(&mut config_file, 1 << 20)?)
            .map_err(Error::wrap)?;
        config.validate()?;
        if !config.is_causal
            || !config.tie_word_embeddings
            || candidate.tied_embedding_output_role != TABLE
            || candidate.tensors.contains_key("lm_head.weight")
            || candidate.tensors.get(TABLE).map(|t| t.shape.as_slice())
                != Some(&[config.vocab_size, config.hidden_size])
        {
            bail!("retained LFM3 requires one tied F32 embedding/output table")
        }
        let shape = [config.intermediate_size, config.hidden_size];
        let packed = &candidate.replaced_tensor.packed;
        let packed_len =
            GgmlDType::PTQ1_0.type_size() * shape[0] * (shape[1] / GgmlDType::PTQ1_0.block_size());
        if candidate.replaced_tensor.role != W3
            || candidate.tensors.get(W3).map(|t| t.shape.as_slice()) != Some(&shape)
            || !shape[1].is_multiple_of(super::packed::RETAINED_W3_BLOCK)
            || packed.bytes != packed_len as u64
        {
            bail!("retained LFM3 requires the declared layer-0 w3 PTQ1_0 projection")
        }
        Ok((config, packed_len))
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Count the admitted dense tensors and the one packed replacement.
    pub fn retained_tensor_count(&self) -> usize {
        self.order.iter().filter(|name| name.as_str() != W3).count() + 1
    }

    /// Load the admitted model on CPU.
    pub fn into_model(self) -> Result<(Config, Model, PackedMetadata)> {
        self.into_model_on_device(&Device::Cpu)
    }

    /// Load the dense F32 extents and retained PTQ1_0 projection on one device.
    /// The replaced dense projection is never read into model storage.
    pub fn into_model_on_device(self, device: &Device) -> Result<(Config, Model, PackedMetadata)> {
        if !device.is_cpu() && !device.is_cuda() {
            bail!("the retained LFM3 checkpoint supports CPU and CUDA devices")
        }
        let Self {
            config,
            candidate,
            mut source,
            header_bytes,
            order,
            raw_w3,
        } = self;
        let mut tensors = HashMap::new();
        let mut dense_weight_bytes = 0;
        let mut buffer = vec![0u8; 64 * 1024];
        for name in order {
            if name == W3 {
                continue;
            }
            let extent = &candidate.tensors[&name];
            source.seek(SeekFrom::Start(
                (header_bytes + extent.data_offsets[0]) as u64,
            ))?;
            let tensor = read_dense(&mut source, &mut buffer, extent, device)?;
            dense_weight_bytes += tensor.elem_count() * DType::F32.size_in_bytes();
            let variable = name
                .strip_prefix("model.")
                .ok_or_else(|| Error::Msg(format!("invalid LFM3 role {name}")))?;
            tensors.insert(variable.to_owned(), tensor);
        }
        let dense_tensor_count = tensors.len();
        let mut take = |role| {
            let name = format!("layers.0.feed_forward.{role}.weight");
            tensors
                .remove(&name)
                .ok_or_else(|| Error::Msg(format!("missing real LFM3 weight {name}")))
        };
        let storage = QStorage::from_data(Cow::Owned(raw_w3), device, GgmlDType::PTQ1_0)?;
        let up = Arc::new(QTensor::new(
            storage,
            (config.intermediate_size, config.hidden_size),
        )?);
        if !up.device().same_device(device) {
            bail!("retained LFM3 w3 storage differs from the selected device")
        }
        let packed_weight_bytes = up.storage_size_in_bytes();
        let first = PackedMlp::retained_w3(take("w1")?, up, take("w2")?, config.hidden_size);
        let mut ffns = vec![None; config.num_hidden_layers];
        ffns[0] = Some(first);
        let builder = VarBuilder::from_tensors(tensors, DType::F32, device);
        let model = Model::new_with_packed(&config, builder, None, Some(ffns))?;
        if model.embedding.embeddings().id() != model.lm_head.weight().id() {
            bail!("retained LFM3 embedding and output table are not shared")
        }
        let metadata = PackedMetadata {
            packed_tensor_count: 1,
            packed_weight_bytes,
            shared_embedding_head: true,
            dense_tensor_count: Some(dense_tensor_count),
            dense_weight_bytes: Some(dense_weight_bytes),
        };
        Ok((config, model, metadata))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_compacts_offsets_around_only_the_replaced_projection() -> Result<()> {
        let mut tensors = HashMap::from([
            (
                TABLE.to_owned(),
                Extent {
                    dtype: "BF16".into(),
                    shape: vec![1, 2],
                    data_offsets: [0, 4],
                },
            ),
            (
                W3.to_owned(),
                Extent {
                    dtype: "BF16".into(),
                    shape: vec![2, 2],
                    data_offsets: [4, 12],
                },
            ),
            (
                "model.norm.weight".to_owned(),
                Extent {
                    dtype: "BF16".into(),
                    shape: vec![2],
                    data_offsets: [12, 16],
                },
            ),
        ]);
        validate_extents(&tensors, 16)?;
        assert_eq!(compact_extents(&mut tensors)?, 8);
        let order = validate_extents(&tensors, 8)?;
        assert_eq!(order, [TABLE, "model.norm.weight"]);
        assert_eq!(tensors[TABLE].data_offsets, [0, 4]);
        assert_eq!(tensors["model.norm.weight"].data_offsets, [4, 8]);
        Ok(())
    }

    #[test]
    fn streams_bf16_extents_to_f32_on_the_selected_cpu() -> Result<()> {
        let bytes = [0x3f80u16, 0xc000, 0x0001, 0x8000].map(u16::to_le_bytes);
        let mut bytes = bytes.as_flattened();
        let extent = Extent {
            dtype: "BF16".into(),
            shape: vec![2, 2],
            data_offsets: [0, bytes.len()],
        };
        let tensor = read_dense(&mut bytes, &mut [0; 4], &extent, &Device::Cpu)?;
        assert!(tensor.device().is_cpu());
        assert_eq!(tensor.dims(), &[2, 2]);
        assert_eq!(
            tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0x3f80_0000, 0xc000_0000, 0x0001_0000, 0x8000_0000]
        );
        Ok(())
    }
}
