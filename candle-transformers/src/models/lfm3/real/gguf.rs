//! Admission of the unchanged single-w3 GGUF package on a retained read handle.

use super::{
    decode_admission, validate_extents, Candidate, RealW3Checkpoint, BUNDLE_DENSE_SHA256,
    PROMPT_ASSETS, REAL_W3_CANDIDATE_SHA256, W3,
};
use crate::models::lfm3::packed::{open_verified, read_bounded, read_bounded_file, FileDigest};
use candle::quantized::gguf_file::{Content, ContentReadLimits, Value, VersionedMagic};
use candle::quantized::GgmlDType;
use candle::{bail, Error, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;

mod scale_derivative;

const SCHEMA: &str = "candle.lfm3.single-w3-gguf.v1";
const ALIGNMENT: usize = 32;
const MANIFEST: &str = "manifest.json";
const WEIGHTS: &str = "weights.gguf";
const ADMISSION: &str = "admission.json";
const CONFIG: &str = "config.json";
const MAX_ADMISSION_BYTES: usize = 128 << 10;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    candidate_sha256: String,
    input_export_sha256: String,
    files: HashMap<String, FileDigest>,
    payloads: Payloads,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Payloads {
    #[serde(rename = "dense.bf16")]
    dense: FileDigest,
    #[serde(rename = "w3.ptq1")]
    packed: FileDigest,
}

fn is_sha256(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn require_digest(expected: &FileDigest, observed: &FileDigest, name: &str) -> Result<()> {
    if expected.bytes != observed.bytes || expected.sha256 != observed.sha256 {
        bail!("LFM3 GGUF identity differs from the pinned input: {name}")
    }
    Ok(())
}

fn decode_manifest(bytes: &[u8], expected_sha256: &str) -> Result<Manifest> {
    if !is_sha256(expected_sha256) || format!("{:x}", Sha256::digest(bytes)) != expected_sha256 {
        bail!("LFM3 GGUF manifest SHA-256 differs from the selected digest")
    }
    let manifest: Manifest = serde_json::from_slice(bytes).map_err(Error::wrap)?;
    if manifest.schema != SCHEMA
        || manifest.candidate_sha256 != REAL_W3_CANDIDATE_SHA256
        || !is_sha256(&manifest.input_export_sha256)
        || manifest.files.len() != PROMPT_ASSETS.len() + 3
        || [ADMISSION, CONFIG, WEIGHTS]
            .iter()
            .any(|name| !manifest.files.contains_key(*name))
        || PROMPT_ASSETS
            .iter()
            .any(|(_, name)| !manifest.files.contains_key(*name))
    {
        bail!("expected the pinned single-w3 GGUF manifest and complete member list")
    }
    Ok(manifest)
}

impl RealW3Checkpoint {
    /// Open a verified GGUF package by its independently selected manifest SHA-256.
    /// This step allocates no model tensors.
    pub fn open_gguf_bundle(root: &Path, manifest_sha256: &str) -> Result<Self> {
        if !cfg!(windows) {
            bail!("the retained LFM3 checkpoint requires Windows read-only file sharing")
        }
        let manifest = decode_manifest(
            &read_bounded(&root.join(MANIFEST), 16 << 10)?,
            manifest_sha256,
        )?;
        let expected_members = manifest.files.len() + 1;
        let mut seen = 0;
        for member in root.read_dir()? {
            let member = member?;
            let name = member.file_name();
            if !member.file_type()?.is_file()
                || name
                    .to_str()
                    .is_none_or(|name| name != MANIFEST && !manifest.files.contains_key(name))
            {
                bail!(
                    "invalid LFM3 GGUF package member: {}",
                    member.path().display()
                )
            }
            seen += 1;
            if seen > expected_members {
                bail!("unexpected LFM3 GGUF package members")
            }
        }
        if seen != expected_members {
            bail!("incomplete LFM3 GGUF package members")
        }

        let mut admission_file = open_verified(
            &root.join(ADMISSION),
            &manifest.files[ADMISSION],
            MAX_ADMISSION_BYTES as u64,
        )?;
        let value: serde_json::Value = serde_json::from_slice(&read_bounded_file(
            &mut admission_file,
            MAX_ADMISSION_BYTES,
        )?)
        .map_err(Error::wrap)?;
        if !value
            .as_object()
            .is_some_and(|fields| fields.len() == 4 && fields.contains_key("candidate"))
        {
            bail!("LFM3 GGUF package requires the path-independent bundle admission")
        }
        let mut candidate = decode_admission(value)?;
        require_digest(&candidate.assets["config"], &manifest.files[CONFIG], CONFIG)?;
        let (config, packed_len) = Self::read_config(&candidate, &root.join(CONFIG))?;
        for (role, name) in PROMPT_ASSETS {
            require_digest(&candidate.assets[role], &manifest.files[name], name)?;
            open_verified(&root.join(name), &manifest.files[name], 32 << 20)?;
        }
        require_digest(
            &candidate.replaced_tensor.packed,
            &manifest.payloads.packed,
            W3,
        )?;
        let payload_bytes = candidate
            .source_shard
            .bytes
            .checked_sub(candidate.source_header.bytes)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| Error::Msg("invalid retained LFM3 source byte count".into()))?;
        let order = validate_extents(&candidate.tensors, payload_bytes)?;
        let w3 = &candidate.tensors[W3];
        let dense = FileDigest {
            bytes: (payload_bytes - (w3.data_offsets[1] - w3.data_offsets[0])) as u64,
            sha256: BUNDLE_DENSE_SHA256.to_owned(),
        };
        require_digest(&dense, &manifest.payloads.dense, "dense BF16 payload")?;

        let weights = &manifest.files[WEIGHTS];
        let mut source = open_verified(&root.join(WEIGHTS), weights, 4 << 30)?;
        let (header_bytes, raw_w3) = bind_weights(
            &mut source,
            &mut candidate,
            &order,
            packed_len,
            weights.bytes,
            &dense,
        )?;
        Ok(Self {
            config,
            candidate,
            source,
            header_bytes,
            order,
            raw_w3,
        })
    }
}

fn require_zero_padding(source: &mut impl Read, length: usize) -> Result<()> {
    let mut padding = [0u8; ALIGNMENT];
    if length >= padding.len() {
        bail!("invalid LFM3 GGUF alignment")
    }
    source.read_exact(&mut padding[..length])?;
    if padding[..length].iter().any(|&byte| byte != 0) {
        bail!("nonzero LFM3 GGUF alignment padding")
    }
    Ok(())
}

fn bind_weights(
    source: &mut (impl Read + Seek),
    candidate: &mut Candidate,
    order: &[String],
    packed_len: usize,
    file_bytes: u64,
    dense: &FileDigest,
) -> Result<(usize, Vec<u8>)> {
    let metadata = [
        ("general.architecture", "lfm3"),
        ("candle.lfm3.schema", SCHEMA),
        ("candle.lfm3.candidate_sha256", REAL_W3_CANDIDATE_SHA256),
    ];
    let content = Content::read_with_limits(
        source,
        ContentReadLimits {
            max_tensor_count: order.len() as u64,
            max_metadata_count: metadata.len() as u64,
            max_string_length: 1024,
            max_array_elements: 0,
            max_header_bytes: MAX_ADMISSION_BYTES as u64,
        },
    )?;
    if !matches!(content.magic, VersionedMagic::GgufV3)
        || content.metadata.len() != metadata.len()
        || metadata.into_iter().any(|(key, value)| !matches!(content.metadata.get(key), Some(Value::String(actual)) if actual == value))
        || content.tensor_infos.len() != order.len()
    {
        bail!("LFM3 GGUF version, metadata or tensor coverage differs from the pinned layout")
    }
    let header_bytes = usize::try_from(content.tensor_data_offset).map_err(Error::wrap)?;
    let mut offset = 0usize;
    for name in order {
        let extent = candidate
            .tensors
            .get_mut(name)
            .ok_or_else(|| Error::Msg(format!("missing admitted extent for {name}")))?;
        let info = content
            .tensor_infos
            .get(name)
            .ok_or_else(|| Error::Msg(format!("missing LFM3 GGUF tensor: {name}")))?;
        let (dtype, size) = if name == W3 {
            (GgmlDType::PTQ1_0, packed_len)
        } else {
            (
                GgmlDType::BF16,
                extent.data_offsets[1] - extent.data_offsets[0],
            )
        };
        if info.ggml_dtype != dtype
            || info.shape.dims() != extent.shape
            || info.offset != offset as u64
        {
            bail!("LFM3 GGUF type, shape or aligned extent differs: {name}")
        }
        let end = offset
            .checked_add(size)
            .ok_or_else(|| Error::Msg("LFM3 GGUF extent overflow".into()))?;
        extent.data_offsets = [offset, end];
        offset = end
            .checked_next_multiple_of(ALIGNMENT)
            .ok_or_else(|| Error::Msg("LFM3 GGUF alignment overflow".into()))?;
    }
    if header_bytes.checked_add(offset).map(|size| size as u64) != Some(file_bytes) {
        bail!("LFM3 GGUF payload length differs from the pinned layout")
    }

    let position = usize::try_from(source.stream_position()?).map_err(Error::wrap)?;
    let header_padding = header_bytes
        .checked_sub(position)
        .ok_or_else(|| Error::Msg("invalid LFM3 GGUF header extent".into()))?;
    require_zero_padding(source, header_padding)?;
    let mut raw_w3 = vec![0u8; packed_len];
    let mut dense_hash = Sha256::new();
    let mut buffer = [0u8; 64 << 10];
    for name in order {
        let [start, end] = candidate.tensors[name].data_offsets;
        if name == W3 {
            source.read_exact(&mut raw_w3)?;
        } else {
            let mut remaining = end - start;
            while remaining > 0 {
                let len = remaining.min(buffer.len());
                source.read_exact(&mut buffer[..len])?;
                dense_hash.update(&buffer[..len]);
                remaining -= len;
            }
        }
        require_zero_padding(source, (ALIGNMENT - end % ALIGNMENT) % ALIGNMENT)?;
    }
    if format!("{:x}", dense_hash.finalize()) != dense.sha256
        || format!("{:x}", Sha256::digest(&raw_w3)) != candidate.replaced_tensor.packed.sha256
    {
        bail!("LFM3 GGUF payload bytes differ from the pinned inputs")
    }
    Ok((header_bytes, raw_w3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lfm3::real::{Extent, Replacement, TABLE};
    use candle::quantized::{gguf_file, QMatMul, QStorage, QTensor};
    use candle::{Device, Module, Tensor};
    use scale_derivative::ScaleDerivative;
    use std::borrow::Cow;
    use std::io::Cursor;
    use std::sync::Arc;

    fn digest(bytes: &[u8]) -> FileDigest {
        FileDigest {
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    }

    fn fixture() -> Result<(Cursor<Vec<u8>>, Candidate, FileDigest, Vec<u8>)> {
        let dense = [0, 0, 0x80, 0x3f];
        let packed = vec![0; 112];
        let dense_tensor = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&dense), &Device::Cpu, GgmlDType::BF16)?,
            (1, 2),
        )?;
        let packed_tensor = QTensor::new(
            QStorage::from_data(Cow::Borrowed(&packed), &Device::Cpu, GgmlDType::PTQ1_0)?,
            (1, 512),
        )?;
        let mut source = Cursor::new(Vec::new());
        gguf_file::write(
            &mut source,
            &[
                ("general.architecture", &Value::String("lfm3".into())),
                ("candle.lfm3.schema", &Value::String(SCHEMA.into())),
                (
                    "candle.lfm3.candidate_sha256",
                    &Value::String(REAL_W3_CANDIDATE_SHA256.into()),
                ),
            ],
            &[(TABLE, &dense_tensor), (W3, &packed_tensor)],
        )?;
        // V2 and V3 use the same directory fields for this fixture.
        source.get_mut()[4..8].copy_from_slice(&3u32.to_le_bytes());
        source.set_position(0);
        let candidate = Candidate {
            source_shard: digest(&[]),
            source_header: digest(&[]),
            assets: HashMap::new(),
            tensors: HashMap::from([
                (
                    TABLE.into(),
                    Extent {
                        dtype: "BF16".into(),
                        shape: vec![1, 2],
                        data_offsets: [0, 4],
                    },
                ),
                (
                    W3.into(),
                    Extent {
                        dtype: "BF16".into(),
                        shape: vec![1, 512],
                        data_offsets: [4, 1028],
                    },
                ),
            ]),
            replaced_tensor: Replacement {
                role: W3.into(),
                packed: digest(&packed),
            },
            tied_embedding_output_role: TABLE.into(),
        };
        Ok((source, candidate, digest(&dense), packed))
    }

    #[test]
    fn binds_exact_bf16_and_packed_bytes_with_padded_extents() -> Result<()> {
        let (mut file, mut candidate, dense, packed) = fixture()?;
        let length = file.get_ref().len() as u64;
        let order = vec![TABLE.to_owned(), W3.to_owned()];
        let (header, observed) = bind_weights(
            &mut file,
            &mut candidate,
            &order,
            packed.len(),
            length,
            &dense,
        )?;
        assert_eq!(header % ALIGNMENT, 0);
        assert_eq!(candidate.tensors[TABLE].data_offsets, [0, 4]);
        assert_eq!(candidate.tensors[W3].data_offsets, [32, 144]);
        assert_eq!(observed, packed);
        Ok(())
    }

    #[test]
    fn rejects_changed_extents_and_payloads() -> Result<()> {
        let order = vec![TABLE.to_owned(), W3.to_owned()];
        let (mut file, mut candidate, dense, packed) = fixture()?;
        let length = file.get_ref().len() as u64;
        candidate.tensors.get_mut(TABLE).unwrap().shape = vec![2, 1];
        let error = bind_weights(
            &mut file,
            &mut candidate,
            &order,
            packed.len(),
            length,
            &dense,
        )
        .unwrap_err();
        assert!(error.to_string().contains("type, shape or aligned extent"));

        let (mut file, mut candidate, dense, packed) = fixture()?;
        let header = Content::read(&mut file)?.tensor_data_offset as usize;
        file.get_mut()[header] ^= 1;
        file.set_position(0);
        let error = bind_weights(
            &mut file,
            &mut candidate,
            &order,
            packed.len(),
            length,
            &dense,
        )
        .unwrap_err();
        assert!(error.to_string().contains("payload bytes differ"));
        Ok(())
    }

    const PARENT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    // Canonical v1 record for four identical fixture blocks encoded by the Python packer.
    const DERIVATIVE: &str = concat!(
        r#"{"edits":[[0,14336]],"packed_sha256":"0dd5719ab3704079388ccd2d3fc2986f8e3d6279ffba160accc039735e7247f6","parent_manifest_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","role":"model.layers.0.feed_forward.w3.weight","schema":"candle.lfm3.single-w3-gguf-scale-derivative.v1"}"#,
        "\n"
    );
    const FIXTURE_BLOCK: [u8; 28] = [
        128, 255, 0, 255, 128, 255, 0, 255, 128, 255, 0, 255, 128, 255, 0, 255, 128, 255, 0, 255,
        128, 255, 0, 255, 95, 253, 0, 52,
    ];

    fn replay_packed_projection(bytes: &[u8], rows: usize) -> Result<Vec<Vec<f32>>> {
        let mut input = vec![0f32; 2 * 512];
        input[..128].fill(127.0);
        input[512 + 128..512 + 256].fill(127.0);
        let input = Tensor::from_vec(input, (2, 512), &Device::Cpu)?;
        let storage = QStorage::from_data(Cow::Borrowed(bytes), &Device::Cpu, GgmlDType::PTQ1_0)?;
        let weights = QTensor::new(storage, (rows, 512))?;
        assert_eq!(weights.storage_size_in_bytes(), bytes.len());
        QMatMul::QTensor(Arc::new(weights))
            .forward(&input)?
            .to_vec2()
    }

    #[test]
    fn scale_derivative_preserves_parent_bytes_and_changes_only_one_projection_block() -> Result<()>
    {
        let (mut file, mut candidate, dense, _) = fixture()?;
        let parent = FIXTURE_BLOCK.repeat(4);
        let header = Content::read(&mut file)?.tensor_data_offset as usize;
        let packed_offset = header + ALIGNMENT;
        file.get_mut()[packed_offset..packed_offset + parent.len()].copy_from_slice(&parent);
        file.set_position(0);
        candidate.replaced_tensor.packed = digest(&parent);
        let length = file.get_ref().len() as u64;
        let order = vec![TABLE.to_owned(), W3.to_owned()];
        let (_, mut packed) = bind_weights(
            &mut file,
            &mut candidate,
            &order,
            parent.len(),
            length,
            &dense,
        )?;
        let derivative = ScaleDerivative::decode(
            DERIVATIVE.as_bytes(),
            "12233a5cbebbd712f53881f9a577652b9ae5d55aeecc187b544e7004a9f91b5e",
            PARENT,
        )?;
        derivative.apply(&mut packed)?;
        assert_eq!(&packed[..26], &parent[..26]);
        assert_eq!(&packed[26..28], &[0, 56]);
        assert_eq!(&packed[28..], &parent[28..]);
        assert_eq!(
            &file.get_ref()[packed_offset..packed_offset + parent.len()],
            &parent
        );

        assert_eq!(
            replay_packed_projection(&parent, 1)?,
            vec![vec![1016.0], vec![1016.0]]
        );
        assert_eq!(
            replay_packed_projection(&packed, 1)?,
            vec![vec![2032.0], vec![1016.0]]
        );

        file.get_mut()[packed_offset] ^= 1;
        file.set_position(0);
        assert!(bind_weights(
            &mut file,
            &mut candidate,
            &order,
            parent.len(),
            length,
            &dense
        )
        .unwrap_err()
        .to_string()
        .contains("payload bytes differ"));
        Ok(())
    }

    #[test]
    fn scale_derivative_replays_the_python_recovery_exchange() -> Result<()> {
        let manifest = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm3_scale_exchange/parent-manifest.json"
        ));
        let derivative = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm3_scale_exchange/derivative.json"
        ));
        let original = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/lfm3_scale_exchange/parent.ptq1"
        ));
        let parent: Manifest = serde_json::from_slice(manifest).map_err(Error::wrap)?;
        require_digest(&parent.payloads.packed, &digest(original), W3)?;
        let edit = ScaleDerivative::decode(
            derivative,
            &digest(derivative).sha256,
            &digest(manifest).sha256,
        )?;
        let mut reloaded = original.to_vec();
        edit.apply(&mut reloaded)?;
        assert_eq!(&reloaded[..26], &original[..26]);
        assert_eq!(&reloaded[28..], &original[28..]);
        assert_eq!(
            replay_packed_projection(original, 2)?,
            vec![vec![1016.0, 2032.0], vec![1270.0, 2286.0]]
        );
        assert_eq!(
            replay_packed_projection(&reloaded, 2)?,
            vec![vec![2032.0, 2032.0], vec![1270.0, 2286.0]]
        );
        Ok(())
    }

    #[test]
    fn scale_derivative_refuses_wrong_parent_role_and_invalid_edits() {
        let valid = digest(DERIVATIVE.as_bytes());
        assert!(
            ScaleDerivative::decode(DERIVATIVE.as_bytes(), &valid.sha256, &"0".repeat(64)).is_err()
        );
        for text in [
            DERIVATIVE.replace(W3, TABLE),
            DERIVATIVE.replace(r#""edits":"#, r#""transform":{},"edits":"#),
        ] {
            assert!(ScaleDerivative::decode(
                text.as_bytes(),
                &digest(text.as_bytes()).sha256,
                PARENT
            )
            .is_err());
        }
        for (edits, diagnostic) in [
            ("[]", "edit count"),
            ("[[0,14336],[0,15360]]", "strictly increasing"),
            ("[[1,14336],[0,15360]]", "strictly increasing"),
            ("[[4,14336]]", "in-range"),
            ("[[0,31744]]", "finite and nonnegative"),
            ("[[0,48128]]", "finite and nonnegative"),
            ("[[0,0]]", "does not change"),
            ("[[0,14336]]", "payload SHA-256 differs"),
        ] {
            let text = DERIVATIVE.replace("[[0,14336]]", edits);
            let record =
                ScaleDerivative::decode(text.as_bytes(), &digest(text.as_bytes()).sha256, PARENT)
                    .unwrap();
            let error = record.apply(&mut [0; 112]).unwrap_err();
            assert!(error.to_string().contains(diagnostic), "{edits}: {error}");
        }
    }

    #[test]
    fn scale_derivative_requires_a_json_object() -> Result<()> {
        let record: serde_json::Value = serde_json::from_str(DERIVATIVE).map_err(Error::wrap)?;
        let positional = serde_json::to_vec(&serde_json::json!([
            record["schema"],
            record["parent_manifest_sha256"],
            record["role"],
            record["packed_sha256"],
            record["edits"],
        ]))
        .map_err(Error::wrap)?;
        let error = ScaleDerivative::decode(&positional, &digest(&positional).sha256, PARENT)
            .err()
            .expect("a positional derivative must be refused");
        assert!(error.to_string().contains("JSON object"), "{error}");
        let with_whitespace = format!("\n\t {DERIVATIVE}");
        ScaleDerivative::decode(
            with_whitespace.as_bytes(),
            &digest(with_whitespace.as_bytes()).sha256,
            PARENT,
        )?;
        Ok(())
    }
}
