//! Bounded CPU loaders for Qwen4 shared and routed Q8_0 down projections.

use super::layer_math::check_cpu_tensor;
use candle::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle::{bail, safetensors, DType, Device, Error, Module, Result, Tensor};
use half::bf16;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;

const MAX_PACKED_BYTES: u64 = 16 * 1024 * 1024;
const MAX_RETAINED_BYTES: usize = 8 * 1024 * 1024;
const MAX_ROUTED_EXPERTS: usize = 48;
const MAX_ROUTED_BYTES: u64 = 64 * 1024 * 1024;
pub(super) const RELEASED_SHARED_DOWN_LAYER: usize = 39;

/// Expected geometry and exact PLE constants from a caller's pinned text configuration.
/// Layer indices are zero-based tensor indices.
pub struct SliceSpec<'a> {
    pub layer: usize,
    pub ple_layer: usize,
    pub hidden: usize,
    pub shared_width: usize,
    pub experts: usize,
    pub multipliers: &'a [i64],
    pub head_offsets: &'a [i64],
    pub head_vocab_sizes: &'a [i64],
}

/// Resident CPU tensors from one shared-down slice. The projection stays packed.
pub struct CpuSlice {
    down: Arc<QTensor>,
    placement: (usize, usize),
    pub router: Tensor,
    pub multipliers: Tensor,
    pub head_offsets: Tensor,
    pub head_vocab_sizes: Tensor,
}

impl CpuSlice {
    pub(super) fn load_released_shared_down(
        packed: &[u8],
        retained: &[u8],
        spec: &SliceSpec<'_>,
    ) -> Result<Self> {
        let (packed_sha, retained_sha, payload_sha) = match spec.layer {
            38 => (
                "aa3c8a8668317781ce7b29303de3c28bb998d01615386d6328584acd84ac7709",
                "6c350127cc538187cb21027faedde3b1fdafd91b1413c01aad28e3a779d760f0",
                "bbe9da6bed182c174b0888af1f4b946f1d65ae86eda756c2ce5a46692820823f",
            ),
            RELEASED_SHARED_DOWN_LAYER => (
                "0899843e40b8012052f86c233837ca9bc61fe2366721c7794122b32d4d07a23f",
                "fc245ca3a0e7b55eeec22e9c1505be7dce08a29161bb4aac72a9f9ac6622f913",
                "84e50fa93bbf1dab5562ce533018c66826822a13819bddf12e66cdb8ac5ed38e",
            ),
            layer => bail!("qwen4 generation: no pinned Q8_0 shared down for layer {layer}"),
        };
        if packed.len() != 1_114_272 || format!("{:x}", Sha256::digest(packed)) != packed_sha {
            bail!(
                "qwen4 generation: layer {} shared-down.gguf differs from the pinned Q8_0 file",
                spec.layer
            )
        }
        if retained.len() != 1_049_352 || format!("{:x}", Sha256::digest(retained)) != retained_sha
        {
            bail!(
                "qwen4 generation: layer {} retained.safetensors differs from the pinned sidecar",
                spec.layer
            )
        }
        let slice = Self::load(&mut Cursor::new(packed), retained, spec)?;
        let readback = slice.packed_down().data()?;
        if readback.len() != 1_114_112 || format!("{:x}", Sha256::digest(&readback)) != payload_sha
        {
            bail!(
                "qwen4 generation: layer {} shared-down packed readback differs from the pinned Q8_0 payload",
                spec.layer
            )
        }
        drop(readback);
        Ok(slice)
    }

    /// Open a one-projection GGUF and a SafeTensors sidecar in publisher tensor names.
    pub fn load<R: Read + Seek>(
        packed: &mut R,
        retained: &[u8],
        spec: &SliceSpec<'_>,
    ) -> Result<Self> {
        let dtype = GgmlDType::Q8_0;
        let block = dtype.block_size();
        if spec.hidden == 0
            || spec.shared_width == 0
            || !spec.shared_width.is_multiple_of(block)
            || spec.experts == 0
            || spec.multipliers.is_empty()
            || spec.head_offsets.is_empty()
            || spec.head_offsets.len() != spec.head_vocab_sizes.len()
        {
            bail!("qwen4 Q8 CPU slice: invalid expected geometry or PLE constant dimensions")
        }
        if packed.seek(SeekFrom::End(0))? > MAX_PACKED_BYTES || retained.len() > MAX_RETAINED_BYTES
        {
            bail!("qwen4 Q8 CPU slice: packed or retained input exceeds the byte limit")
        }
        packed.rewind()?;
        let mut gguf = gguf_file::Content::read_with_limits(
            packed,
            gguf_file::ContentReadLimits {
                max_tensor_count: 1,
                max_metadata_count: 4,
                max_string_length: 256,
                max_array_elements: 0,
                max_header_bytes: 8192,
            },
        )?;
        let prefix = format!("model.language_model.layers.{}.mlp.", spec.layer);
        let name = format!("{prefix}shared_expert.down_proj.weight");
        let info = gguf
            .tensor_infos
            .remove(&name)
            .ok_or_else(|| missing(&name))?;
        if info.ggml_dtype != dtype || info.shape.dims() != [spec.hidden, spec.shared_width] {
            bail!(
                "qwen4 Q8 CPU slice: {name} requires Q8_0 and shape [{}, {}]",
                spec.hidden,
                spec.shared_width
            )
        }
        let down = info.read(packed, gguf.tensor_data_offset, &Device::Cpu)?;
        let data = down.data()?;
        check_scales(&data, &name)?;
        drop(data);

        let mut retained = safetensors::load_buffer(retained, &Device::Cpu)?;
        let router_name = format!("{prefix}gate.weight");
        let router = retained
            .remove(&router_name)
            .ok_or_else(|| missing(&router_name))?;
        check_cpu_tensor(
            &router,
            &[spec.experts, spec.hidden],
            DType::BF16,
            &router_name,
        )?;
        if router
            .flatten_all()?
            .to_vec1::<bf16>()?
            .iter()
            .any(|v| !v.is_finite())
        {
            bail!("qwen4 Q8 CPU slice: {router_name} has a non-finite value")
        }
        let ple = format!(
            "model.language_model.layers.{}.ple.ple_embedding.",
            spec.ple_layer
        );
        let mut constant = |suffix, expected: &[i64]| -> Result<Tensor> {
            let name = format!("{ple}{suffix}");
            let tensor = retained.remove(&name).ok_or_else(|| missing(&name))?;
            check_cpu_tensor(&tensor, &[expected.len()], DType::I64, &name)?;
            if tensor.to_vec1::<i64>()? != expected {
                bail!("qwen4 Q8 CPU slice: {name} differs from the pinned I64 values")
            }
            Ok(tensor)
        };
        let multipliers = constant("layer_multipliers", spec.multipliers)?;
        let head_offsets = constant("ngram_heads_offsets", spec.head_offsets)?;
        let head_vocab_sizes = constant("ngram_heads_vocab_sizes", spec.head_vocab_sizes)?;
        if let Some(name) = retained.keys().min() {
            bail!("qwen4 Q8 CPU slice: unexpected retained tensor {name}")
        }
        Ok(Self {
            down: Arc::new(down),
            placement: (spec.layer, spec.ple_layer),
            router,
            multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    pub fn packed_down(&self) -> &QTensor {
        &self.down
    }

    pub(super) fn placement(&self) -> (usize, usize) {
        self.placement
    }

    pub(super) fn packed_matmul(&self) -> QMatMul {
        QMatMul::QTensor(self.down.clone())
    }

    /// Project contiguous CPU F32 rows `[tokens, shared_width]` with the packed weights.
    pub fn project_down(&self, input: &Tensor) -> Result<Tensor> {
        let (rows, width) = input.dims2()?;
        if rows == 0
            || width != self.down.shape().dims2()?.1
            || !input.is_contiguous()
            || input.dtype() != DType::F32
            || !input.device().is_cpu()
        {
            bail!(
                "qwen4 Q8 CPU slice: expected nonempty contiguous CPU F32 rows of the shared width"
            )
        }
        self.packed_matmul().forward(input)
    }
}

/// Packed down matrices for a compact BF16 expert packet, in publisher ID order.
#[derive(Debug)]
pub struct RoutedDown {
    shape: [usize; 3],
    experts: Vec<u32>,
    weights: Vec<Arc<QTensor>>,
}

impl RoutedDown {
    /// Read exact Q8_0 matrices for ascending publisher IDs. Compact gate/up
    /// rows supplied to the MoE block must have the same ordering.
    pub fn load<R: Read + Seek>(
        packed: &mut R,
        layer: usize,
        experts: &[u32],
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self> {
        let dtype = GgmlDType::Q8_0;
        if experts.is_empty()
            || experts.len() > MAX_ROUTED_EXPERTS
            || !experts.windows(2).all(|pair| pair[0] < pair[1])
            || hidden == 0
            || intermediate == 0
            || !intermediate.is_multiple_of(dtype.block_size())
        {
            bail!("qwen4 Q8 routed down: expected sorted unique expert IDs and valid Q8 geometry")
        }
        let payload = (intermediate / dtype.block_size())
            .checked_mul(dtype.type_size())
            .and_then(|row| row.checked_mul(hidden))
            .and_then(|matrix| matrix.checked_mul(experts.len()));
        if payload.is_none_or(|bytes| bytes as u64 > MAX_ROUTED_BYTES) {
            bail!("qwen4 Q8 routed down: resident weights exceed the byte limit")
        }
        if packed.seek(SeekFrom::End(0))? > MAX_ROUTED_BYTES {
            bail!("qwen4 Q8 routed down: packed input exceeds the byte limit")
        }
        packed.rewind()?;
        let mut gguf = gguf_file::Content::read_with_limits(
            packed,
            gguf_file::ContentReadLimits {
                max_tensor_count: MAX_ROUTED_EXPERTS as u64,
                max_metadata_count: 4,
                max_string_length: 256,
                max_array_elements: 0,
                max_header_bytes: 16 * 1024,
            },
        )?;
        if gguf.tensor_infos.len() != experts.len() {
            bail!("qwen4 Q8 routed down: GGUF must contain exactly the selected expert matrices")
        }
        let mut weights = Vec::with_capacity(experts.len());
        for expert in experts {
            let name =
                format!("model.language_model.layers.{layer}.mlp.experts.down_proj.{expert}");
            let info = gguf
                .tensor_infos
                .remove(&name)
                .ok_or_else(|| missing(&name))?;
            if info.ggml_dtype != dtype || info.shape.dims() != [hidden, intermediate] {
                bail!("qwen4 Q8 routed down: {name} requires Q8_0 and shape [{hidden}, {intermediate}]")
            }
            let down = info.read(packed, gguf.tensor_data_offset, &Device::Cpu)?;
            check_scales(&down.data()?, &name)?;
            weights.push(Arc::new(down));
        }
        Ok(Self {
            shape: [experts.len(), hidden, intermediate],
            experts: experts.to_vec(),
            weights,
        })
    }

    pub fn packed_bytes(&self) -> usize {
        self.weights
            .iter()
            .map(|matrix| matrix.storage_size_in_bytes())
            .sum()
    }

    pub(super) fn shape(&self) -> [usize; 3] {
        self.shape
    }

    pub(super) fn experts(&self) -> &[u32] {
        &self.experts
    }

    pub(super) fn matmul(&self, expert: usize) -> Result<QMatMul> {
        let weight = self.weights.get(expert).ok_or_else(|| {
            Error::Msg(format!(
                "qwen4 Q8 routed down: expert row {expert} is outside the packet"
            ))
        })?;
        Ok(QMatMul::QTensor(weight.clone()))
    }

    #[cfg(test)]
    pub(super) fn weight(&self, expert: usize) -> &QTensor {
        &self.weights[expert]
    }
}

fn check_scales(data: &[u8], name: &str) -> Result<()> {
    if data.chunks_exact(GgmlDType::Q8_0.type_size()).any(|block| {
        let scale = half::f16::from_le_bytes([block[0], block[1]]);
        !scale.is_finite() || scale.to_f32() < 0.0
    }) {
        bail!("qwen4 Q8 CPU slice: {name} has an invalid block scale")
    }
    Ok(())
}

fn missing(name: &str) -> Error {
    Error::Msg(format!("qwen4 Q8 CPU slice: missing tensor {name}"))
}

#[cfg(test)]
#[path = "q8_tests.rs"]
mod tests;
