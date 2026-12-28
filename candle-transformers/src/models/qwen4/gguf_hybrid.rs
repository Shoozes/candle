//! Packed GGUF CUDA operations with synchronous CPU session boundaries.
#[path = "gguf_dense_cuda.rs"]
pub(super) mod dense;
#[path = "gguf_q8_cuda.rs"]
mod q8;
#[path = "gguf_routed_cuda.rs"]
pub(super) mod routed;
#[path = "gguf_scan_cuda.rs"]
mod scan;
#[cfg(test)]
#[path = "gguf_hybrid_tests.rs"]
mod tests;
use super::{bf16_projection::Projection, ngram};
use candle::cuda::{
    cudarc::driver::{
        CudaSlice, CudaView, CudaViewMut, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
    },
    kernels,
};
use candle::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle::{bail, CpuStorage, CudaDevice, DType, Device, Error, Result, Storage, Tensor};
use std::sync::{Arc, Mutex};

pub(super) const RESIDENT_CONTEXT: usize = super::gguf_text::MAX_Q8_CONTEXT;
pub(super) const WEIGHT_LIMIT: usize = 16 << 30;

/// Opt-in operations for the fully resident GSQ-RCO path.
#[derive(Debug, Default, Clone, Copy)]
pub struct ResidentOptions {
    /// Apply the residual pre-gate on the device, with sparse host repair.
    pub fused_residual: bool,
    /// Keep top-k selection, mixture weights and expert indices on CUDA.
    pub gpu_routing: bool,
    /// Group prefill columns by expert for packed IQ matrix multiplication.
    pub batched_iq: bool,
}

/// Cumulative one-row work. The first launch of each executable counts as a
/// launch, subsequent submissions also count as replays. Setup includes
/// capture and instantiation and is never subtracted from step time.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ExpertGraphStats {
    pub primers: u64,
    pub captures: u64,
    pub launches: u64,
    pub replays: u64,
    pub setup_us: u64,
}

/// Completed GPU work, including any discarded chunk and reset replay.
/// Transfer counters cover payloads, excluding driver bookkeeping.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CudaStats {
    /// Quantized weights. Add scalar and grid bytes for static residency.
    pub resident_packed_bytes: usize,
    pub resident_scalar_bytes: usize,
    /// Subset of the resident payload used by the routed IQ projections.
    pub resident_routed_bytes: usize,
    pub resident_grid_bytes: usize,
    /// Mixer, router and PLE weights (a subset of packed plus scalar bytes).
    pub resident_dense_bytes: usize,
    pub dense_projections: u64,
    pub residual_projections: u64,
    /// Residual pairs whose mix completed on device without a full gate readback.
    pub fused_residual_batches: u64,
    pub qsa_batches: u64,
    pub kv_upload_bytes: u64,
    pub recurrent_scans: u64,
    pub gdn_convolutions: u64,
    pub routed_batches: u64,
    pub routed_selections: u64,
    pub gpu_routing_batches: u64,
    pub batched_iq_projections: u64,
    /// Subset of routed work using the temporary packed matrix slot.
    pub streamed_batches: u64,
    pub streamed_weight_bytes: u64,
    pub shared_projections: u64,
    pub shared_gate_up_uploads: u64,
    /// Shared projections consume the live routed input and return one sum.
    pub joined_expert_batches: u64,
    /// Fused residual results reused by the resident FFN on the same stream.
    pub mixed_reuse_batches: u64,
    pub mixed_reuse_bytes: u64,
    pub mixed_repair_upload_bytes: u64,
    /// Sparse host-expf corrections evaluated by independent parallel columns.
    pub parallel_sparse_repair_records: u64,
    /// GDN input projections consuming the live fused attention mix.
    pub gdn_mixed_reuse_batches: u64,
    pub gdn_mixed_reuse_bytes: u64,
    /// Resident GDN scan/gate/projection with merged convolution status.
    pub gdn_resident_output_batches: u64,
    pub gdn_scan_readback_avoided_bytes: u64,
    pub gdn_norm_upload_bytes: u64,
    pub gdn_status_merged_batches: u64,
    /// QSA index/query/key/value projection-local uploads avoided.
    pub qsa_input_reuse_projections: u64,
    pub qsa_input_reuse_bytes: u64,
    /// A single shared upload when the QSA mix is only on the host.
    pub qsa_input_staged_batches: u64,
    pub qsa_input_staged_bytes: u64,
    /// Four QSA input projections sharing one device readback.
    pub qsa_grouped_readbacks: u64,
    /// Host QSA gates computed after attention submission, before readback.
    pub qsa_gate_overlap_batches: u64,
    /// Gated context projected on the device without intermediate readback.
    pub qsa_resident_output_batches: u64,
    pub qsa_context_readback_avoided_bytes: u64,
    /// PLE convolution uploads of already rounded BF16 samples.
    pub ple_bf16_convolutions: u64,
    /// BF16 PLE key/value pairs sharing one embedding upload and readback.
    pub ple_projection_batches: u64,
    pub ple_embedding_upload_bytes: u64,
    pub q8_heads: u64,
    pub q6_heads: u64,
    pub hashes: u64,
    pub convolutions: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
}

#[derive(Debug)]
pub(super) struct Hybrid {
    pub(super) device: Device,
    pub(super) options: ResidentOptions,
    // Only scratch, never a KV cache. Every active element is overwritten
    // before use. One allocation serves all layers on the model stream.
    pub(super) attention_scores: Mutex<Option<CudaSlice<f32>>>,
    pairs: Mutex<q8::Buffers>,
    dense: Mutex<dense::Buffers>,
    routed: Mutex<routed::Workspace>,
    pub(super) graph_stats: Option<Mutex<ExpertGraphStats>>,
    graph_session: std::sync::atomic::AtomicU64,
    stats: Mutex<CudaStats>,
}

// Reuse one allocation per scratch slot on this model's stream. Pass
// only the active view to kernels and readbacks after a larger prefill.
fn ensure<'a, T: DeviceRepr + ValidAsZeroBits>(
    slot: &'a mut Option<CudaSlice<T>>,
    dev: &CudaDevice,
    size: usize,
) -> Result<&'a mut CudaSlice<T>> {
    if slot.as_ref().is_none_or(|x| x.len() < size) {
        *slot = Some(dev.alloc_zeros::<T>(size)?);
    }
    slot.as_mut()
        .ok_or_else(|| Error::msg("qwen4 CUDA: missing workspace"))
}

fn scratch<'a, T: DeviceRepr + ValidAsZeroBits>(
    slot: &'a mut Option<CudaSlice<T>>,
    dev: &CudaDevice,
    size: usize,
) -> Result<CudaViewMut<'a, T>> {
    Ok(ensure(slot, dev, size)?.slice_mut(..size))
}
fn stage<'a, T: DeviceRepr + ValidAsZeroBits + 'static>(
    slot: &'a mut Option<CudaSlice<T>>,
    dev: &CudaDevice,
    data: &[T],
) -> Result<CudaView<'a, T>> {
    let out = ensure(slot, dev, data.len())?;
    dev.memcpy_htod(data, &mut out.slice_mut(..data.len()))?;
    Ok(out.slice(..data.len()))
}
fn stage_input<'a>(
    slot: &'a mut Option<CudaSlice<f32>>,
    dev: &CudaDevice,
    xs: &Tensor,
) -> Result<CudaView<'a, f32>> {
    let input = xs.contiguous()?;
    let (storage, layout) = input.storage_and_layout();
    let (Storage::Cpu(CpuStorage::F32(values)), Some((start, end))) =
        (&*storage, layout.contiguous_offsets())
    else {
        bail!("qwen4 CUDA: expected contiguous F32 CPU input")
    };
    let Some(data) = values.get(start..end) else {
        bail!("qwen4 CUDA: truncated input")
    };
    if data.iter().any(|v| !v.is_finite()) {
        bail!("qwen4 CUDA: nonfinite input")
    }
    stage(slot, dev, data)
}

impl Hybrid {
    #[cfg(test)]
    pub(super) fn new(device: &Device) -> Result<Arc<Self>> {
        Self::with_options(device, ResidentOptions::default())
    }

    pub(super) fn with_options(device: &Device, options: ResidentOptions) -> Result<Arc<Self>> {
        if options.batched_iq && !options.gpu_routing {
            bail!("qwen4 CUDA: batched IQ requires device routing")
        }
        device.as_cuda_device()?;
        Ok(Arc::new(Self {
            options,
            device: device.clone(),
            attention_scores: Mutex::default(),
            pairs: Mutex::default(),
            dense: Mutex::default(),
            routed: Mutex::default(),
            graph_stats: None,
            graph_session: Default::default(),
            stats: Mutex::default(),
        }))
    }

    pub(super) fn enable_expert_graph(gpu: &mut Arc<Self>) -> Result<()> {
        let gpu = Arc::get_mut(gpu).ok_or_else(|| {
            Error::msg("qwen4 CUDA: graph selection requires exclusive placement")
        })?;
        if !gpu.options.batched_iq {
            bail!("qwen4 CUDA: expert graph requires joined experts")
        }
        gpu.graph_stats = Some(Mutex::default());
        Ok(())
    }

    // Model::start is exclusive. A reset within the same session keeps the
    // scratch and executable, a new session invalidates them before reuse.
    pub(super) fn start_graph_session(&self) -> Result<()> {
        if let Some(stats) = &self.graph_stats {
            use std::sync::atomic::Ordering;
            let mut stats = stats
                .lock()
                .map_err(|_| Error::msg("qwen4 CUDA: poisoned graph counters"))?;
            self.graph_session
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
                .map_err(|_| Error::msg("qwen4 CUDA: graph session overflow"))?;
            *stats = ExpertGraphStats::default();
        }
        Ok(())
    }

    pub(super) fn update(&self, apply: impl FnOnce(&mut CudaStats)) {
        apply(&mut self.stats.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(super) fn snapshot(&self) -> CudaStats {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }

    // The single-owner placement phase ends before any inference begins.
    pub(super) fn check_upload(&self, bytes: usize) -> Result<()> {
        let stats = self.snapshot();
        if bytes
            > WEIGHT_LIMIT
                .saturating_sub(stats.resident_packed_bytes)
                .saturating_sub(stats.resident_scalar_bytes)
                .saturating_sub(stats.resident_grid_bytes)
        {
            bail!("qwen4 CUDA: resident weights and codebooks exceed the 16 GiB limit")
        }
        Ok(())
    }

    pub(super) fn upload(self: &Arc<Self>, projection: &mut Projection, head: bool) -> Result<()> {
        let packed = self.upload_packed(projection, head)?;
        *projection = Projection::Cuda(packed, self.clone(), head);
        Ok(())
    }

    pub(super) fn upload_residual(self: &Arc<Self>, projection: &mut Projection) -> Result<()> {
        let packed = self.upload_packed(projection, false)?;
        *projection = Projection::CudaResidual(packed, self.clone());
        Ok(())
    }

    fn upload_packed(&self, projection: &Projection, head: bool) -> Result<QMatMul> {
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
        self.check_upload(bytes)?;
        let storage = QStorage::from_data(source.data()?, &self.device, dtype)?;
        let gpu = QTensor::new(storage, source.shape().clone())?;
        self.update(|s| {
            s.resident_packed_bytes += bytes;
            s.upload_bytes += bytes as u64;
        });
        Ok(QMatMul::QTensor(Arc::new(gpu)))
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

    pub(super) fn residual(&self, weight: &QMatMul, xs: &Tensor) -> Result<Tensor> {
        let input = Self::compact_cpu_input(xs)?.to_device(&self.device)?;
        let result = weight.forward_ggml_q8_0(&input)?.to_device(&Device::Cpu)?;
        self.update(|s| {
            s.residual_projections += 1;
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += result.elem_count() as u64 * 4;
        });
        Ok(result)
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
        let rows = input.squeeze(0)?.t()?.flatten_all()?;
        let (samples, compact, name, sample_bytes) = match input.dtype() {
            DType::F32 => (
                Some(dev.clone_htod(&rows.to_vec1::<f32>()?)?),
                None,
                "qwen4_conv",
                4,
            ),
            DType::BF16 => {
                let bits: Vec<_> = rows
                    .to_vec1::<half::bf16>()?
                    .into_iter()
                    .map(half::bf16::to_bits)
                    .collect();
                (None, Some(dev.clone_htod(&bits)?), "qwen4_conv_bf16", 2)
            }
            _ => bail!("qwen4 CUDA: invalid PLE sample dtype"),
        };
        let taps = dev.clone_htod(&weights.flatten_all()?.to_vec1::<f32>()?)?;
        let mut output = dev.alloc_zeros::<f32>(total as usize)?;
        let f = dev.get_or_load_func(name, &kernels::QWEN4)?;
        let mut launch = f.builder();
        match (&samples, &compact) {
            (Some(samples), None) => {
                launch.arg(samples);
            }
            (None, Some(samples)) => {
                launch.arg(samples);
            }
            _ => bail!("qwen4 CUDA: invalid PLE sample storage"),
        }
        // The final tap addresses the final complete channel row.
        unsafe {
            launch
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
            s.ple_bf16_convolutions += u64::from(compact.is_some());
            s.upload_bytes += (rows.elem_count() * sample_bytes + taps.len() * 4) as u64;
            s.download_bytes += u64::from(total) * 4;
        });
        out.t()?.unsqueeze(0)
    }
}
