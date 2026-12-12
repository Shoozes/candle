//! Packed GGUF CUDA operations with synchronous CPU session boundaries.
#[cfg(test)]
#[path = "gguf_hybrid_tests.rs"]
mod tests;
use super::{bf16_projection::Projection, ngram};
use candle::cuda::{
    cudarc::driver::{LaunchConfig, PushKernelArg},
    kernels,
};
use candle::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle::{bail, CpuStorage, DType, Device, Error, Result, Storage, Tensor};
use std::sync::{Arc, Mutex};

/// Completed GPU work, including any discarded chunk and reset replay.
/// Transfer counters cover payloads, excluding driver bookkeeping.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CudaStats {
    pub resident_packed_bytes: usize,
    pub shared_projections: u64,
    pub shared_gate_up_uploads: u64,
    pub q8_heads: u64,
    pub q6_heads: u64,
    pub hashes: u64,
    pub convolutions: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
}

#[derive(Debug)]
pub(super) struct Hybrid {
    device: Device,
    stats: Mutex<CudaStats>,
}

impl Hybrid {
    pub(super) fn new(device: &Device) -> Result<Arc<Self>> {
        device.as_cuda_device()?;
        Ok(Arc::new(Self {
            device: device.clone(),
            stats: Mutex::default(),
        }))
    }

    fn update(&self, apply: impl FnOnce(&mut CudaStats)) {
        apply(&mut self.stats.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn snapshot(&self) -> CudaStats {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn upload(self: &Arc<Self>, projection: &mut Projection, head: bool) -> Result<()> {
        let Projection::Gguf(QMatMul::QTensor(source)) = projection else {
            bail!("qwen4 CUDA: expected a packed GGUF projection")
        };
        let dtype = source.dtype();
        if dtype != GgmlDType::Q8_0 && !(head && dtype == GgmlDType::Q6K) {
            bail!("qwen4 CUDA: unexpected projection type {dtype:?}")
        }
        let (n, k) = source.shape().dims2()?;
        let bytes = source.storage_size_in_bytes();
        if n == 0
            || k == 0
            || !k.is_multiple_of(dtype.block_size())
            || n.checked_mul(k / dtype.block_size())
                .and_then(|v| v.checked_mul(dtype.type_size()))
                != Some(bytes)
        {
            bail!("qwen4 CUDA: inconsistent packed dimensions")
        }
        let storage = QStorage::from_data(source.data()?, &self.device, dtype)?;
        let gpu = QTensor::new(storage, source.shape().clone())?;
        *projection = Projection::Cuda(QMatMul::QTensor(Arc::new(gpu)), self.clone(), head);
        self.update(|s| {
            s.resident_packed_bytes += bytes;
            s.upload_bytes += bytes as u64;
        });
        Ok(())
    }

    fn projection_weight<'a>(weight: &'a QMatMul, xs: &Tensor) -> Result<&'a QTensor> {
        let QMatMul::QTensor(packed) = weight else {
            bail!("qwen4 CUDA: expected packed weights")
        };
        let (batch, width) = xs.dims2()?;
        if !xs.device().is_cpu()
            || xs.dtype() != DType::F32
            || batch == 0
            || batch > u16::MAX as usize
            || width != packed.shape().dims2()?.1
        {
            bail!("qwen4 CUDA: invalid CPU projection input")
        }
        Ok(packed)
    }

    fn compact_cpu_input(xs: &Tensor) -> Result<Tensor> {
        let compact = {
            let (storage, layout) = xs.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
                bail!("qwen4 CUDA: expected F32 CPU storage");
            };
            layout.contiguous_offsets() == Some((0, values.len()))
        };
        if compact {
            Ok(xs.clone())
        } else {
            // A contiguous view can still name only a slice of its storage.
            xs.force_contiguous()
        }
    }

    pub(super) fn project_shared_gate_up(
        &self,
        gate: &QMatMul,
        up: &QMatMul,
        xs: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        for weight in [gate, up] {
            if Self::projection_weight(weight, xs)?.dtype() != GgmlDType::Q8_0 {
                bail!("qwen4 CUDA: shared gate/up requires Q8_0");
            }
        }
        let input = Self::compact_cpu_input(xs)?.to_device(&self.device)?;
        self.update(|s| {
            s.shared_gate_up_uploads += 1;
            s.upload_bytes += input.elem_count() as u64 * 4;
        });
        let project = |weight: &QMatMul| -> Result<Tensor> {
            let out = weight.forward_ggml_q8_0(&input)?.to_device(&Device::Cpu)?;
            self.update(|s| {
                s.shared_projections += 1;
                s.download_bytes += out.elem_count() as u64 * 4;
            });
            Ok(out)
        };
        Ok((project(gate)?, project(up)?))
    }

    pub(super) fn project(&self, weight: &QMatMul, head: bool, xs: &Tensor) -> Result<Tensor> {
        let packed = Self::projection_weight(weight, xs)?;
        let q6 = packed.dtype() == GgmlDType::Q6K;
        let out = if q6 {
            self.q6_head(packed, xs)?
        } else {
            let input = xs.contiguous()?.to_device(&self.device)?;
            weight.forward_ggml_q8_0(&input)?.to_device(&Device::Cpu)?
        };
        self.update(|s| {
            if !head {
                s.shared_projections += 1
            } else if q6 {
                s.q6_heads += 1
            } else {
                s.q8_heads += 1
            }
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += out.elem_count() as u64 * 4;
        });
        Ok(out)
    }

    fn q6_head(&self, weight: &QTensor, input: &Tensor) -> Result<Tensor> {
        let dev = self.device.as_cuda_device()?;
        let (rows, width) = weight.shape().dims2()?;
        let batch = input.dim(0)?;
        let blocks = u32::try_from(width / 256)?;
        let n = u32::try_from(input.elem_count() / 256)?;
        let cols = u32::try_from(rows)?;
        let x = dev.clone_htod(&input.flatten_all()?.to_vec1::<f32>()?)?;
        let mut activation = dev.alloc_zeros::<u8>(n as usize * GgmlDType::Q8K.type_size())?;
        let mut out = dev.alloc_zeros::<f32>(
            batch
                .checked_mul(rows)
                .ok_or_else(|| Error::msg("qwen4 CUDA: output overflow"))?,
        )?;
        let encode = dev.get_or_load_func("qwen4_encode", &kernels::QWEN4)?;
        let dot = dev.get_or_load_func("qwen4_head", &kernels::QWEN4)?;
        let stream = dev.cuda_stream();
        let (ptr, _guard) = weight.device_ptr_with_guard(&stream)?;
        let address = ptr as u64;
        // Each validated 256-column block has 210 weight and 292 activation bytes.
        // Both launches and the readback use the weight's stream.
        unsafe {
            encode
                .builder()
                .arg(&x)
                .arg(&mut activation)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))
                .map_err(Error::wrap)?;
            dot.builder()
                .arg(&address)
                .arg(&activation)
                .arg(&mut out)
                .arg(&blocks)
                .arg(&cols)
                .launch(LaunchConfig {
                    grid_dim: (cols.div_ceil(32), batch as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Tensor::from_vec(dev.clone_dtoh(&out)?, (batch, rows), &Device::Cpu)
    }

    pub(super) fn hash(
        &self,
        config: &ngram::Config,
        constants: &ngram::Constants,
        history: &[u32],
        tokens: &[u32],
        entries: usize,
    ) -> Result<(Vec<u64>, Vec<u32>)> {
        let dev = self.device.as_cuda_device()?;
        let count = u32::try_from(tokens.len())?;
        let hist = u32::try_from(history.len())?;
        let group = u32::try_from(config.heads_per_ngram)?;
        let ids = dev.clone_htod(&[history, tokens].concat())?;
        let factors = dev.clone_htod(&constants.multipliers)?;
        let sizes = dev.clone_htod(&constants.head_vocab_sizes)?;
        let offsets = dev.clone_htod(&constants.head_offsets)?;
        let mut rows = dev.alloc_zeros::<u64>(entries)?;
        let mut next = dev.alloc_zeros::<u32>(history.len())?;
        let f = dev.get_or_load_func("qwen4_hash", &kernels::QWEN4)?;
        // Layout admission bounds history, head count, constants and output length.
        unsafe {
            f.builder()
                .arg(&ids)
                .arg(&factors)
                .arg(&sizes)
                .arg(&offsets)
                .arg(&mut rows)
                .arg(&mut next)
                .arg(&count)
                .arg(&hist)
                .arg(&group)
                .arg(&config.eos_token_id)
                .launch(LaunchConfig::for_num_elems(count.max(hist)))
                .map_err(Error::wrap)?;
        }
        let result = (dev.clone_dtoh(&rows)?, dev.clone_dtoh(&next)?);
        self.update(|s| {
            s.hashes += 1;
            s.upload_bytes +=
                (ids.len() * 4 + (factors.len() + sizes.len() + offsets.len()) * 8) as u64;
            s.download_bytes += (entries * 8 + history.len() * 4) as u64;
        });
        Ok(result)
    }

    pub(super) fn conv(
        &self,
        input: &Tensor,
        weights: &Tensor,
        history: usize,
        dilation: usize,
    ) -> Result<Tensor> {
        let (batch, channels, length) = input.dims3()?;
        let (outputs, groups, kernel) = weights.dims3()?;
        if batch != 1
            || outputs != channels
            || groups != 1
            || channels == 0
            || history >= length
            || kernel.checked_sub(1).and_then(|n| n.checked_mul(dilation)) != Some(history)
        {
            bail!("qwen4 CUDA: invalid PLE convolution geometry")
        }
        let dev = self.device.as_cuda_device()?;
        let count = length - history;
        let total = u32::try_from(count * channels)?;
        let c = u32::try_from(channels)?;
        let k = u32::try_from(kernel)?;
        let d = u32::try_from(dilation)?;
        let samples = dev.clone_htod(&input.squeeze(0)?.t()?.flatten_all()?.to_vec1::<f32>()?)?;
        let taps = dev.clone_htod(&weights.flatten_all()?.to_vec1::<f32>()?)?;
        let mut output = dev.alloc_zeros::<f32>(total as usize)?;
        let f = dev.get_or_load_func("qwen4_conv", &kernels::QWEN4)?;
        // The final tap addresses the final complete channel row.
        unsafe {
            f.builder()
                .arg(&samples)
                .arg(&taps)
                .arg(&mut output)
                .arg(&total)
                .arg(&c)
                .arg(&k)
                .arg(&d)
                .launch(LaunchConfig::for_num_elems(total))
                .map_err(Error::wrap)?;
        }
        let out = Tensor::from_vec(dev.clone_dtoh(&output)?, (count, channels), &Device::Cpu)?;
        self.update(|s| {
            s.convolutions += 1;
            s.upload_bytes += ((samples.len() + taps.len()) * 4) as u64;
            s.download_bytes += u64::from(total) * 4;
        });
        out.t()?.unsqueeze(0)
    }
}
