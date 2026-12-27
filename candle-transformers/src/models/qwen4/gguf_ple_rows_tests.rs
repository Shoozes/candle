use super::*;
use crate::models::qwen4::gguf_split::{DIRECTORY_LIMITS, IQ4_NL, TABLE};
use candle::quantized::gguf_file::ContentReadLimits;
use candle::quantized::{gguf_file, GgmlDType, QTensor};
use candle::{DType, Device, Tensor};
use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};

pub(in crate::models::qwen4) struct Fixture {
    root: PathBuf,
    parts: Vec<PathBuf>,
}

fn metadata_refs<'a>(entries: &'a [(&'static str, Value)]) -> Vec<(&'static str, &'a Value)> {
    entries.iter().map(|(name, value)| (*name, value)).collect()
}

impl Fixture {
    fn new() -> Result<Self> {
        Self::with_scales([1., 2., 3., 4.])
    }

    pub(in crate::models::qwen4) fn with_scales(scales: [f32; 4]) -> Result<Self> {
        Self::with_weights(scales, &[])
    }

    pub(in crate::models::qwen4) fn with_weights(
        scales: [f32; 4],
        weights: &[(&str, &QTensor)],
    ) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(Error::wrap)?
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "candle-qwen4-ple-{}-{timestamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root)?;
        let fixture = Self {
            parts: vec![root.join("0.gguf"), root.join("1.gguf")],
            root,
        };
        let metadata = [
            ("split.count", Value::U16(2)),
            ("split.tensors.count", Value::I32(1 + weights.len() as i32)),
        ];
        let mut first = metadata.to_vec();
        first.extend([
            ("split.no", Value::U16(0)),
            ("general.architecture", Value::String("qwen4exp".into())),
            ("qwen4exp.ple.layers", Value::Array(vec![Value::I32(1)])),
            ("qwen4exp.ple.conv_kernel", Value::U32(4)),
            ("qwen4exp.ple.ngram_size", Value::U32(2)),
            ("qwen4exp.ple.heads_per_ngram", Value::U32(1)),
            ("qwen4exp.ple.eos_token_id", Value::U32(0)),
            ("qwen4exp.embedding_length_per_layer_input", Value::U32(32)),
            (
                "qwen4exp.ple.layer_multipliers",
                Value::Array(vec![Value::U64(1), Value::U64(3)]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                Value::Array(vec![Value::U64(3)]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                Value::Array(vec![Value::U64(0)]),
            ),
        ]);
        let mut second = metadata.to_vec();
        second.push(("split.no", Value::U16(1)));
        let mut header = Cursor::new(Vec::new());
        gguf_file::write(&mut header, &metadata_refs(&first), weights)?;
        std::fs::write(&fixture.parts[0], header.into_inner())?;

        let placeholder = Tensor::zeros((4, 32), DType::F32, &Device::Cpu)?;
        let placeholder = QTensor::quantize(&placeholder, GgmlDType::F32)?;
        let mut part = Cursor::new(Vec::new());
        gguf_file::write(&mut part, &metadata_refs(&second), &[(TABLE, &placeholder)])?;
        part.set_position(0);
        let header = Directory::read_with_limits(&mut part, ContentReadLimits::default())?;
        let mut bytes = part.into_inner();
        let position = bytes
            .windows(TABLE.len())
            .position(|window| window == TABLE.as_bytes())
            .ok_or_else(|| Error::msg("fixture is missing the PLE table name"))?;
        let type_position =
            position + TABLE.len() + std::mem::size_of::<u32>() + 2 * std::mem::size_of::<u64>();
        assert_eq!(
            &bytes[type_position..type_position + 4],
            &0u32.to_le_bytes()
        );
        bytes[type_position..type_position + 4].copy_from_slice(&IQ4_NL.to_le_bytes());
        bytes.truncate(usize::try_from(header.tensor_data_offset).map_err(Error::wrap)?);
        for scale in scales {
            bytes.extend(f16::from_f32(scale).to_bits().to_le_bytes());
            bytes.extend([0xf0; 16]);
        }
        std::fs::write(&fixture.parts[1], bytes)?;
        Ok(fixture)
    }

    pub(in crate::models::qwen4) fn open(&self, layer: i32, bound: usize) -> Result<RowReader> {
        let (paths, config, limits) = self.inputs();
        RowReader::open(
            paths,
            config,
            limits,
            Spec {
                layer,
                convolution_kernel: 4,
                max_decoded_bytes: bound,
            },
        )
    }

    pub(in crate::models::qwen4) fn inputs(&self) -> (&[PathBuf], ngram::Config, ngram::Limits) {
        let config = ngram::Config {
            vocab_size: 8,
            eos_token_id: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            row_width: 32,
            padded_rows: 4,
            shard_count: 1,
        };
        let limits = ngram::Limits {
            max_ngram_size: 4,
            max_heads: 8,
            max_shards: 3,
            max_row_width: 128,
            max_chunk_tokens: 8,
            max_output_ids: 16,
        };
        (&self.parts, config, limits)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for part in &self.parts {
            let _ = std::fs::remove_file(part);
            let _ = std::fs::remove_file(part.with_extension("retained"));
        }
        let _ = std::fs::remove_dir(&self.root);
    }
}

#[cfg(all(windows, feature = "cuda"))]
#[test]
fn resident_bf16_uses_original_file_and_preserves_row_order_and_limits() -> Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    let fixture = Fixture::new()?;
    let reader = fixture.open(1, 128)?;
    assert!(ResidentRows::new(&reader.table).is_err());
    let layout = reader.layout;
    let path = &fixture.parts[0];
    let width = layout.row_width();
    let mut bytes = vec![0xff; 13];
    for i in 0..3 * width {
        bytes.extend(bf16::from_f32(i as f32 - 30.).to_le_bytes());
    }
    std::fs::write(path, &bytes)?;
    let open = || -> Result<PackedTable> {
        Ok(PackedTable {
            file: File::options().read(true).share_mode(5).open(path)?,
            offset: 13,
            stride: width * 2,
            bf16: true,
            max_decoded_bytes: 16384 * width * 4,
        })
    };
    let mut table = open()?;
    std::fs::rename(path, path.with_extension("retained"))?;
    std::fs::write(path, vec![0; bytes.len()])?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .map_err(Error::wrap)?;
    pool.install(|| -> Result<()> {
        let mut resident = ResidentRows::new(&table)?;
        assert_eq!(resident.lanes.len(), 4);
        for n in [1, 15, 16, 17, 16384] {
            let ids: Vec<_> = (0..n).map(|i| [2, 1, 0, 2, 0][i % 5]).collect();
            let expected = table.read_rows(&layout, &ids)?;
            let cursor = table.file.stream_position()?;
            let actual = resident.read(&layout, &ids)?;
            assert_eq!(table.file.stream_position()?, cursor);
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(actual.len(), n * width);
        }
        for bad in [&[][..], &[0, 3], &[u64::MAX], &vec![0; 16385]] {
            assert!(resident.read(&layout, bad).is_err());
        }
        Ok(())
    })?;
    std::fs::write(path, &bytes[..bytes.len() - 1])?;
    assert!(ResidentRows::new(&open()?)?
        .read(&layout, &[0, 1, 2])
        .is_err());
    bytes[13..15].copy_from_slice(&bf16::NAN.to_le_bytes());
    std::fs::write(path, bytes)?;
    let mut nonfinite = ResidentRows::new(&open()?)?;
    assert!(nonfinite.read(&layout, &[2, 0, 1]).is_err());
    assert!(nonfinite.read(&layout, &[2, 1]).is_ok());
    Ok(())
}

fn fixture_pins(paths: &[PathBuf]) -> Result<Vec<gguf_split::PartPin>> {
    use sha2::{Digest, Sha256};
    paths
        .iter()
        .map(|path| {
            let bytes = std::fs::read(path)?;
            Ok(gguf_split::PartPin {
                path: path.clone(),
                bytes: bytes.len() as u64,
                sha256: Sha256::digest(&bytes).into(),
            })
        })
        .collect()
}

#[test]
fn authenticated_prefix_checks_all_pins_before_parsing() -> Result<()> {
    use crate::models::qwen4::{
        gguf_ple_weights::LayerSpec,
        gguf_prefix::{Limits, Prefix},
        gguf_weight::read_attempts,
    };
    let fixture = Fixture::new()?;
    let (paths, config, limits) = fixture.inputs();
    // The later part's pin must fail even when the first authenticated part
    // could not be parsed as a GGUF directory.
    std::fs::write(&paths[0], b"not a GGUF directory")?;
    let pins = fixture_pins(paths)?;
    let mut wrong_size = pins.clone();
    wrong_size[1].bytes += 1;
    let mut wrong_digest = pins;
    wrong_digest[1].sha256[0] ^= 1;
    for (pins, error) in [
        (wrong_size, "must be a regular file of"),
        (wrong_digest, "SHA-256 mismatch"),
    ] {
        let reads = read_attempts::snapshot();
        let result = Prefix::open_authenticated(
            &pins,
            Limits {
                attention_weight_bytes: 1024,
                fixed_expert_weight_bytes: 1024,
                selected_expert_bytes: 1024,
                max_tokens: 4,
            },
            config.clone(),
            limits,
            Spec {
                layer: 1,
                convolution_kernel: 4,
                max_decoded_bytes: 128,
            },
            LayerSpec {
                streams: 1,
                hidden: 32,
                epsilon: 1e-6,
                max_weight_bytes: 1024,
            },
        );
        let message = result
            .err()
            .expect("invalid pin must be refused")
            .to_string();
        assert!(
            message.contains(error) && message.contains("1.gguf"),
            "{message}"
        );
        assert_eq!(read_attempts::snapshot(), reads);
    }
    Ok(())
}

#[test]
fn authenticated_split_keeps_sparse_reads_on_retained_files() -> Result<()> {
    use crate::models::qwen4::gguf_weight::{read_attempts, Location};
    let token = |value| {
        QTensor::quantize(
            &Tensor::full(value, (2, 32), &Device::Cpu)?,
            GgmlDType::Q8_0,
        )
    };
    let expert = |value| {
        let mixed = (0..512)
            .map(|index| value * ((index % 29) as f32 - 14.0) / 7.0)
            .collect::<Vec<_>>();
        QTensor::quantize(
            &Tensor::from_vec(mixed, (2, 1, 256), &Device::Cpu)?,
            GgmlDType::Q4K,
        )
    };
    let (original_token, alternate_token) = (token(1f32)?, token(2f32)?);
    let (original_expert, alternate_expert) = (expert(1f32)?, expert(2f32)?);
    let fixture = Fixture::with_weights(
        [1., 2., 3., 4.],
        &[
            ("token_embd.weight", &original_token),
            ("expert.weight", &original_expert),
        ],
    )?;
    let alternate = Fixture::with_weights(
        [5., 6., 7., 8.],
        &[
            ("token_embd.weight", &alternate_token),
            ("expert.weight", &alternate_expert),
        ],
    )?;
    let (paths, config, limits) = fixture.inputs();
    let pins = fixture_pins(paths)?;
    let before = read_attempts::snapshot();
    let (mut parts, table) = gguf_split::open_authenticated(&pins)?;
    for (path, replacement) in paths.iter().zip(&alternate.parts) {
        #[cfg(windows)]
        assert!(std::fs::OpenOptions::new().write(true).open(path).is_err());
        std::fs::rename(path, path.with_extension("retained"))?;
        std::fs::rename(replacement, path)?;
    }
    let (mut reader, ()) = RowReader::from_split(
        &mut parts,
        table,
        config,
        limits,
        Spec {
            layer: 1,
            convolution_kernel: 4,
            max_decoded_bytes: 128,
        },
        |_, _| Ok(()),
    )?;
    let token = Location::find(
        &parts,
        "token_embd.weight".into(),
        GgmlDType::Q8_0,
        &[2, 32],
    )?;
    let expert = Location::find(&parts, "expert.weight".into(), GgmlDType::Q4K, &[2, 1, 256])?;
    let unpack = |weight: &QTensor| {
        weight
            .dequantize(&Device::Cpu)?
            .narrow(0, 0, 1)?
            .to_vec2::<f32>()
    };
    let result = token.embedding(&mut parts, &[0])?.to_vec2::<f32>()?;
    assert_eq!(result, unpack(&original_token)?);
    assert_ne!(result, unpack(&alternate_token)?);
    assert_eq!(&reader.read_rows(&[0])?[..16], &[-127.0; 16]);
    let expected = original_expert.data()?;
    let replacement = alternate_expert.data()?;
    let retained = expert.read_q4k_expert(&mut parts, 1)?;
    let bytes = retained.data()?;
    assert_eq!(bytes.as_ref(), &expected[expected.len() / 2..]);
    assert_ne!(bytes.as_ref(), &replacement[replacement.len() / 2..]);
    assert_eq!(read_attempts::snapshot(), before.map(|count| count + 1));
    assert!(gguf_split::open_authenticated(&pins).is_err());
    Ok(())
}

#[test]
fn split_reader_matches_iq4_nl_rows_in_request_order() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut reader = fixture.open(1, 3 * 32 * 4)?;
    assert_eq!(reader.layout().logical_rows(), 3);
    let rows = reader.read_rows(&[2, 0, 2])?;
    assert_eq!(&rows[..16], &[-381.0; 16]);
    assert_eq!(&rows[16..32], &[339.0; 16]);
    assert_eq!(&rows[32..48], &[-127.0; 16]);
    assert_eq!(&rows[48..64], &[113.0; 16]);
    assert_eq!(&rows[..32], &rows[64..]);
    assert!(reader.read_rows(&[3]).is_err());
    assert!(reader.read_rows(&[0; 4]).is_err());
    assert_eq!(reader.read_rows(&[2, 0, 2])?, rows);
    assert!(gguf_file::Content::read(&mut File::open(&fixture.parts[1])?).is_err());
    Ok(())
}

#[test]
fn split_reader_refuses_wrong_layer_missing_part_and_truncated_table() -> Result<()> {
    let fixture = Fixture::new()?;
    assert!(fixture.open(2, 128).is_err());
    let part = &fixture.parts[1];
    let raw = std::fs::read(part)?;
    std::fs::remove_file(part)?;
    assert!(fixture.open(1, 128).is_err());
    std::fs::write(part, &raw[..raw.len() - 1])?;
    assert!(fixture.open(1, 128).is_err());
    let mut corrupt = raw;
    let invalid_scale = corrupt.len() - 2 * BLOCK_BYTES;
    corrupt[invalid_scale..invalid_scale + 2].copy_from_slice(&f16::NAN.to_bits().to_le_bytes());
    std::fs::write(part, corrupt)?;
    let mut reader = fixture.open(1, 128)?;
    let control = reader.read_rows(&[1])?;
    assert_eq!(control.len(), 32);
    assert!(reader.read_rows(&[2]).is_err());
    assert_eq!(reader.read_rows(&[1])?, control);
    Ok(())
}

#[test]
#[ignore = "requires the retained released Qwen4 IQ4_NL row ranges"]
fn released_iq4_nl_row_witness_matches_reference_bytes() -> Result<()> {
    let path = std::env::var_os("QWEN4_IQ4_WITNESS")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_IQ4_WITNESS is missing"))?;
    let data = std::fs::read(path.join("selected-rows.iq4_nl"))?;
    let expected = std::fs::read(path.join("selected-rows.f32"))?;
    let directory: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("directory-proof.json"))?)
            .map_err(Error::wrap)?;
    let receipt: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("selected-rows.json"))?)
            .map_err(Error::wrap)?;
    let field = |value: &serde_json::Value| {
        value
            .as_u64()
            .ok_or_else(|| Error::msg("missing row witness field"))
    };
    let table = field(&directory["table"]["absolute_offset"])?;
    let stride = field(&directory["table"]["stride_bytes"])?;
    let part_one = path
        .parent()
        .ok_or_else(|| Error::msg("missing witness parent"))?
        .join(
            "qwen4-upstream-harvest-20261205/sources/hf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        );
    let header = Directory::read_with_limits(&mut File::open(part_one)?, DIRECTORY_LIMITS)?;
    assert!(header.tensor_infos.is_empty());
    assert!(
        matches!(header.metadata.get("qwen4exp.ple.layers"), Some(Value::Array(layers)) if matches!(layers.as_slice(), [Value::I32(1)]))
    );
    let part_two = Directory::read_with_limits(
        &mut File::open(path.join("part-2.header"))?,
        DIRECTORY_LIMITS,
    )?;
    let part_three = Directory::read_with_limits(
        &mut File::open(path.join("part-3.header"))?,
        DIRECTORY_LIMITS,
    )?;
    assert_eq!(
        part_two.tensor_infos.len() + part_three.tensor_infos.len(),
        882
    );
    assert!(!part_three.tensor_infos.contains_key(TABLE));
    let info = part_two
        .tensor_infos
        .get(TABLE)
        .ok_or_else(|| Error::msg("missing released PLE table"))?;
    assert_eq!(info.ggml_type, IQ4_NL);
    assert_eq!(info.shape.dims(), &[160_003_584, 128]);
    assert_eq!(part_two.tensor_data_offset + info.offset, table);
    for name in [
        "first",
        "publisher_first_hash_head_0",
        "publisher_first_hash_head_15",
        "last_logical",
    ] {
        let witness = &receipt["rows"][name];
        assert_eq!(
            row_offset(table, stride, field(&witness["row_id"])?)?,
            field(&witness["byte_start"])?
        );
    }
    assert_eq!(data.len(), 4 * 72);
    let mut decoded = Vec::new();
    decode_row(&data, &mut decoded)?;
    let raw: Vec<_> = decoded.into_iter().flat_map(f32::to_le_bytes).collect();
    assert_eq!(raw.len(), 4 * 128 * 4);
    assert_eq!(raw, expected);
    Ok(())
}

#[test]
#[ignore = "requires all three authenticated Qwen4 Q4_K_M parts and the released row witness"]
fn released_q4km_split_reads_iq4_nl_witness() -> Result<()> {
    let (parts, config, limits) = released_inputs()?;
    let witness = std::env::var_os("QWEN4_IQ4_WITNESS")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_IQ4_WITNESS is missing"))?;
    let rows = [0, 2_868_500, 152_254_715, 160_003_085];
    let mut reader = RowReader::open(
        &parts,
        config,
        limits,
        Spec {
            layer: 1,
            convolution_kernel: 4,
            max_decoded_bytes: rows.len() * 128 * size_of::<f32>(),
        },
    )?;
    assert_eq!(reader.layout().logical_rows(), 160_003_086);
    let expected = std::fs::read(witness.join("selected-rows.f32"))?;
    let actual: Vec<_> = reader
        .read_rows(&rows)?
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(actual, expected);
    Ok(())
}

pub(in crate::models::qwen4) fn released_inputs(
) -> Result<(Vec<PathBuf>, ngram::Config, ngram::Limits)> {
    let root = std::env::var_os("QWEN4_Q4KM_SPLIT")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_Q4KM_SPLIT is missing"))?;
    let parts: Vec<_> = (1..=3)
        .map(|part| root.join(format!("Qwen4-35B-A3B-Q4_K_M-{part:05}-of-00003.gguf")))
        .collect();
    Ok((
        parts,
        ngram::Config {
            vocab_size: 248_320,
            eos_token_id: 248_044,
            ngram_size: 3,
            heads_per_ngram: 8,
            row_width: 128,
            padded_rows: 160_003_584,
            shard_count: 1,
        },
        ngram::Limits {
            max_ngram_size: 3,
            max_heads: 16,
            max_shards: 1,
            max_row_width: 128,
            max_chunk_tokens: 6,
            max_output_ids: 6 * 16,
        },
    ))
}
