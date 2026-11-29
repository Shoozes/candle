//! Single-image GGUF vision projection for the Qwen3.5-family text model.

use crate::models::qwen3_vl::{config::VisionConfig, vision::Qwen3VLVisionModel};
use candle::quantized::{gguf_file, GgmlDType};
use candle::{bail, DType, Device, Result, Tensor};
use candle_nn::{Activation, VarBuilder};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[cfg(windows)]
use std::os::windows::fs::OpenOptionsExt;

pub struct ImageProjector {
    config: VisionConfig,
    model: Qwen3VLVisionModel,
    device: Device,
    max_patches: usize,
}

pub struct ImageEmbeddings {
    pub(super) values: Tensor,
    pub(super) height: usize,
    pub(super) width: usize,
}

impl ImageEmbeddings {
    /// Projected rows are in merged-grid order, with shape `(height * width, hidden_size)`.
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    pub fn grid(&self) -> (usize, usize) {
        (self.height, self.width)
    }
}

impl ImageProjector {
    /// Loads a verified BF16/F32 Qwen projector with no deepstack layers.
    pub fn load(
        path: &Path,
        expected_sha256: &str,
        text_hidden_size: usize,
        max_patches: usize,
        device: &Device,
    ) -> Result<Self> {
        if !device.is_cpu() || !reference_cpu_available() {
            bail!("qwen vision: the GGUF projector requires an AVX-512 BF16 CPU")
        }
        if max_patches == 0 || max_patches > 4096 {
            bail!("qwen vision: patch ceiling must be in 1..=4096")
        }
        let (mut file, file_size) = open_verified(path, expected_sha256)?;
        let content = gguf_file::Content::read_with_limits(
            &mut file,
            gguf_file::ContentReadLimits {
                max_tensor_count: 800,
                max_metadata_count: 128,
                max_string_length: 16_384,
                max_array_elements: 256,
                max_header_bytes: 1024 * 1024,
            },
        )?;
        let get = |key: &str| {
            content.metadata.get(key).ok_or_else(|| {
                candle::Error::Msg(format!("qwen vision: missing GGUF metadata {key}"))
            })
        };
        let size = |key| Ok::<_, candle::Error>(get(key)?.to_u32()? as usize);
        let rgb_norm = |key| -> Result<bool> {
            let values = get(key)?.to_vec()?;
            Ok(values.len() == 3 && values.iter().all(|v| v.to_f32().ok() == Some(0.5)))
        };
        let norm_epsilon = get("clip.vision.attention.layer_norm_epsilon")?.to_f32()?;
        if get("general.architecture")?.to_string()? != "clip"
            || get("clip.projector_type")?.to_string()? != "qwen3vl_merger"
            || !get("clip.has_vision_encoder")?.to_bool()?
            || !get("clip.use_gelu")?.to_bool()?
            || !rgb_norm("clip.vision.image_mean")?
            || !rgb_norm("clip.vision.image_std")?
            || !norm_epsilon.is_finite()
            || (norm_epsilon - 1e-6).abs() > 1e-12
        {
            bail!("qwen vision: unsupported projector or pixel normalization")
        }
        let depth = size("clip.vision.block_count")?;
        let hidden = size("clip.vision.embedding_length")?;
        let heads = size("clip.vision.attention.head_count")?;
        let intermediate = size("clip.vision.feed_forward_length")?;
        let patch = size("clip.vision.patch_size")?;
        let merge = size("clip.vision.spatial_merge_size")?;
        let output = size("clip.vision.projection_dim")?;
        let side = size("clip.vision.image_size")?;
        let deepstack = get("clip.vision.is_deepstack_layers")?.to_vec()?;
        if !(1..=48).contains(&depth)
            || !(1..=2048).contains(&hidden)
            || heads == 0
            || !hidden.is_multiple_of(16)
            || !hidden.is_multiple_of(heads)
            || !(hidden / heads).is_multiple_of(4)
            || !(1..=8192).contains(&intermediate)
            || !(1..=32).contains(&patch)
            || !patch.is_multiple_of(4)
            || merge != 2
            || !(1..=8192).contains(&output)
            || output != text_hidden_size
            || side == 0
            || side > 2048
            || !side.is_multiple_of(patch)
            || deepstack.len() != depth
            || deepstack.iter().any(|v| v.to_bool().ok() != Some(false))
        {
            bail!("qwen vision: unsupported geometry or incompatible text width")
        }
        let positions = (side / patch).pow(2);
        let config = VisionConfig {
            depth,
            hidden_size: hidden,
            out_hidden_size: output,
            hidden_act: Activation::GeluPytorchTanh,
            intermediate_size: intermediate,
            num_heads: heads,
            in_chans: 3,
            patch_size: patch,
            spatial_merge_size: merge,
            temporal_patch_size: 2,
            num_position_embeddings: positions,
            deepstack_visual_indexes: Vec::new(),
        };
        let bindings = weight_bindings(&config);
        validate_directory(&content, &bindings, file_size)?;

        let mut tensors = HashMap::with_capacity(bindings.len() - 1);
        let mut read = |name: &str| -> Result<Tensor> {
            content
                .tensor(&mut file, name, &Device::Cpu)?
                .dequantize(device)
        };
        let first = read("v.patch_embd.weight")?;
        let second = read("v.patch_embd.weight.1")?;
        tensors.insert(
            "patch_embed.proj.weight".into(),
            Tensor::stack(&[first, second], 2)?,
        );
        for binding in bindings {
            if let Some(target) = binding.target {
                tensors.insert(target, read(&binding.source)?);
            }
        }
        let model = Qwen3VLVisionModel::new(
            &config,
            VarBuilder::from_tensors(tensors, DType::F32, device),
        )?;
        Ok(Self {
            config,
            model,
            device: device.clone(),
            max_patches,
        })
    }

    /// Encodes one RGB8 image already resized to a multiple of the projector stride.
    pub fn encode_rgb8(&self, width: usize, height: usize, rgb: &[u8]) -> Result<ImageEmbeddings> {
        let patch = self.config.patch_size;
        let merge = self.config.spatial_merge_size;
        let stride = patch * merge;
        let byte_len = width
            .checked_mul(height)
            .and_then(|area| area.checked_mul(3));
        if width == 0
            || height == 0
            || !width.is_multiple_of(stride)
            || !height.is_multiple_of(stride)
            || byte_len != Some(rgb.len())
        {
            bail!("qwen vision: expected an RGB8 image aligned to {stride} pixels")
        }
        let (h, w) = (height / patch, width / patch);
        let n = h * w;
        if n > self.max_patches {
            bail!("qwen vision: image exceeds the admitted patch ceiling")
        }
        let width_per_patch = 3 * 2 * patch * patch;
        let mut packed = Vec::with_capacity(n * width_per_patch);
        for gy in 0..h / merge {
            for gx in 0..w / merge {
                for py in 0..merge {
                    for px in 0..merge {
                        for channel in 0..3 {
                            for _ in 0..2 {
                                for y in 0..patch {
                                    for x in 0..patch {
                                        let row = (gy * merge + py) * patch + y;
                                        let col = (gx * merge + px) * patch + x;
                                        let value = rgb[(row * width + col) * 3 + channel];
                                        packed.push((f32::from(value) / 255.0 - 0.5) / 0.5);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let input = Tensor::from_vec(packed, (n, width_per_patch), &self.device)?;
        let grid = Tensor::new(&[[1u32, h as u32, w as u32]], &self.device)?;
        let values = self.model.forward_gguf_image(&input, &grid)?;
        Ok(ImageEmbeddings {
            values,
            height: h / merge,
            width: w / merge,
        })
    }
}

pub(super) fn reference_cpu_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bf16")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

struct WeightBinding {
    source: String,
    target: Option<String>,
    shape: Vec<usize>,
    dtype: GgmlDType,
}

fn weight_bindings(config: &VisionConfig) -> Vec<WeightBinding> {
    let hidden = config.hidden_size;
    let patch = config.patch_size;
    let mut bindings = Vec::with_capacity(12 * config.depth + 10);
    for source in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        bindings.push(WeightBinding {
            source: source.into(),
            target: None,
            shape: vec![hidden, config.in_chans, patch, patch],
            dtype: GgmlDType::F32,
        });
    }
    for (source, target, shape) in [
        ("v.patch_embd.bias", "patch_embed.proj.bias", vec![hidden]),
        (
            "v.position_embd.weight",
            "pos_embed.weight",
            vec![config.num_position_embeddings, hidden],
        ),
    ] {
        bindings.push(WeightBinding {
            source: source.into(),
            target: Some(target.into()),
            shape,
            dtype: GgmlDType::F32,
        });
    }
    let mut affine = |source: &str, target: &str, rows, columns: Option<usize>| {
        bindings.push(WeightBinding {
            source: format!("{source}.bias"),
            target: Some(format!("{target}.bias")),
            shape: vec![rows],
            dtype: GgmlDType::F32,
        });
        let (shape, dtype) = match columns {
            Some(n) => (vec![rows, n], GgmlDType::BF16),
            None => (vec![rows], GgmlDType::F32),
        };
        bindings.push(WeightBinding {
            source: format!("{source}.weight"),
            target: Some(format!("{target}.weight")),
            shape,
            dtype,
        });
    };
    let merge_width = hidden * config.spatial_merge_size.pow(2);
    affine("v.post_ln", "merger.norm", hidden, None);
    affine("mm.0", "merger.linear_fc1", merge_width, Some(merge_width));
    affine(
        "mm.2",
        "merger.linear_fc2",
        config.out_hidden_size,
        Some(merge_width),
    );
    for i in 0..config.depth {
        for (source, target, rows, columns) in [
            ("ln1", "norm1", hidden, None),
            ("ln2", "norm2", hidden, None),
            ("attn_qkv", "attn.qkv", hidden * 3, Some(hidden)),
            ("attn_out", "attn.proj", hidden, Some(hidden)),
            (
                "ffn_up",
                "mlp.linear_fc1",
                config.intermediate_size,
                Some(hidden),
            ),
            (
                "ffn_down",
                "mlp.linear_fc2",
                hidden,
                Some(config.intermediate_size),
            ),
        ] {
            affine(
                &format!("v.blk.{i}.{source}"),
                &format!("blocks.{i}.{target}"),
                rows,
                columns,
            );
        }
    }
    bindings
}

fn validate_directory(
    content: &gguf_file::Content,
    bindings: &[WeightBinding],
    file_size: u64,
) -> Result<()> {
    use gguf_file::Value;

    let alignment = match content.metadata.get("general.alignment") {
        None => gguf_file::DEFAULT_ALIGNMENT,
        Some(Value::I8(n)) if *n > 0 => *n as u64,
        Some(Value::I16(n)) if *n > 0 => *n as u64,
        Some(Value::I32(n)) if *n > 0 => *n as u64,
        Some(Value::I64(n)) if *n > 0 => *n as u64,
        Some(value) => value.to_u64()?,
    };
    if !alignment.is_power_of_two() || content.tensor_infos.len() != bindings.len() {
        bail!("qwen vision: invalid tensor directory alignment or count")
    }
    let mut ranges = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let name = &binding.source;
        let info = content.tensor_infos.get(name).ok_or_else(|| {
            candle::Error::Msg(format!("qwen vision: missing projector tensor {name}"))
        })?;
        if info.shape.dims() != binding.shape || info.ggml_dtype != binding.dtype {
            bail!("qwen vision: unsupported projector tensor {name}")
        }
        let size = binding
            .shape
            .iter()
            .try_fold(binding.dtype.type_size() as u64, |bytes, &dim| {
                bytes.checked_mul(dim as u64)
            });
        let Some((start, end)) = content
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| {
                let end = start.checked_add(size?)?;
                (end <= file_size && end > start && info.offset.is_multiple_of(alignment))
                    .then_some((start, end))
            })
        else {
            bail!("qwen vision: invalid projector tensor range for {name}")
        };
        ranges.push((start, end, name));
    }
    ranges.sort_unstable_by_key(|range| range.0);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            bail!(
                "qwen vision: projector tensors {} and {} overlap",
                pair[0].2,
                pair[1].2
            )
        }
    }
    Ok(())
}

fn open_verified(path: &Path, expected_sha256: &str) -> Result<(File, u64)> {
    if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        bail!("qwen vision: expected SHA-256 must be 64 hexadecimal characters")
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    options.share_mode(0x0000_0001);
    let mut file = options.open(path)?;
    let info = file.metadata()?;
    if !info.is_file() || info.len() == 0 || info.len() > 1024 * 1024 * 1024 {
        bail!("qwen vision: projector exceeds the file ceiling")
    }
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    let mut hashed = 0u64;
    loop {
        let len = file.read(&mut buffer)?;
        if len == 0 {
            break;
        }
        hashed += len as u64;
        if hashed > info.len() {
            bail!("qwen vision: projector size changed during verification")
        }
        hash.update(&buffer[..len]);
    }
    if hashed != info.len() {
        bail!("qwen vision: projector size changed during verification")
    }
    if !format!("{:x}", hash.finalize()).eq_ignore_ascii_case(expected_sha256) {
        bail!("qwen vision: projector SHA-256 mismatch")
    }
    file.seek(SeekFrom::Start(0))?;
    Ok((file, info.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_file::{Content, TensorInfo, VersionedMagic};

    #[test]
    fn validates_projector_directory_before_any_tensor_read() -> Result<()> {
        let binding = |source: &str| WeightBinding {
            source: source.into(),
            target: None,
            shape: vec![8],
            dtype: GgmlDType::F32,
        };
        let info = |offset| TensorInfo {
            ggml_dtype: GgmlDType::F32,
            shape: candle::Shape::from(vec![8]),
            offset,
        };
        let bindings = [binding("first"), binding("second")];
        let mut content = Content {
            magic: VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos: HashMap::from([("first".into(), info(0)), ("second".into(), info(32))]),
            tensor_data_offset: 128,
        };

        validate_directory(&content, &bindings, 192)?;
        assert!(validate_directory(&content, &bindings, 191)
            .unwrap_err()
            .to_string()
            .contains("invalid projector tensor range for second"));
        content.tensor_infos.insert("second".into(), info(4));
        assert!(validate_directory(&content, &bindings, 192)
            .unwrap_err()
            .to_string()
            .contains("invalid projector tensor range for second"));
        content.tensor_infos.insert("second".into(), info(0));
        assert!(validate_directory(&content, &bindings, 192)
            .unwrap_err()
            .to_string()
            .contains("overlap"));
        content.tensor_infos.remove("second");
        content.tensor_infos.insert("unknown".into(), info(32));
        assert!(validate_directory(&content, &bindings, 192)
            .unwrap_err()
            .to_string()
            .contains("missing projector tensor second"));
        Ok(())
    }
}
