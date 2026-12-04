//! Bounded CPU loader for a Qwen4 shared-expert Q8_0 projection and its retained inputs.

use super::layer_math::check_cpu_tensor;
use candle::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle::{bail, safetensors, DType, Device, Error, Module, Result, Tensor};
use half::bf16;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

const MAX_PACKED_BYTES: u64 = 16 * 1024 * 1024;
const MAX_RETAINED_BYTES: usize = 8 * 1024 * 1024;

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
        if data.chunks_exact(dtype.type_size()).any(|block| {
            let scale = half::f16::from_le_bytes([block[0], block[1]]);
            !scale.is_finite() || scale.to_f32() < 0.0
        }) {
            bail!("qwen4 Q8 CPU slice: {name} has an invalid block scale")
        }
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

fn missing(name: &str) -> Error {
    Error::Msg(format!("qwen4 Q8 CPU slice: missing tensor {name}"))
}

#[cfg(test)]
#[path = "q8_tests.rs"]
mod tests;
