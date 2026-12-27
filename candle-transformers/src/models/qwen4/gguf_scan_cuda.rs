//! The recurrent matrix remains on the GPU. Transposing the logical cache
//! view keeps the same contiguous key rows as the GGUF CPU scan.

use super::super::gguf_text::MAX_CUDA_PREFILL;
use super::{kernels, Hybrid, LaunchConfig, PushKernelArg};
use candle::cuda::cudarc::driver::{CudaSlice, CudaView};
use candle::{bail, CudaStorage, Device, Error, Layout, Result, Storage, Tensor};

pub(super) fn compact<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
    if let (Storage::Cuda(storage), Some((start, end))) = (storage, layout.contiguous_offsets()) {
        let buf = storage.as_cuda_slice::<f32>()?;
        if start < end && end <= buf.len() {
            return Ok(buf.slice(start..end));
        }
    }
    bail!("qwen4 CUDA: expected compact recurrent input on device")
}

impl Hybrid {
    pub(crate) fn shortconv(&self, history: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let (output, bad) = self.shortconv_device(history, weight)?;
        if self.device.as_cuda_device()?.clone_dtoh(&bad)? != [0] {
            bail!("qwen4 CUDA: nonfinite short convolution")
        }
        self.update(|s| s.download_bytes += 4);
        Ok(output)
    }

    pub(crate) fn shortconv_device(
        &self,
        history: &Tensor,
        weight: &Tensor,
    ) -> Result<(Tensor, CudaSlice<u32>)> {
        let (channels, one, width) = weight.dims3()?;
        let (samples, features) = history.dims2()?;
        if channels == 0
            || channels != features
            || !channels.is_multiple_of(8)
            || one != 1
            || width == 0
            || samples < width
            || samples - width >= MAX_CUDA_PREFILL
            || weight.elem_count() > u32::MAX as usize
            || history.elem_count() > u32::MAX as usize
            || !self.device.same_device(weight.device())
        {
            bail!("qwen4 CUDA: invalid short convolution layout")
        }
        let dev = self.device.as_cuda_device()?;
        let (storage, layout) = weight.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            bail!("qwen4 CUDA: missing convolution weights")
        };
        let taps = storage.as_cuda_slice::<f32>()?;
        if layout.contiguous_offsets() != Some((0, taps.len())) {
            bail!("qwen4 CUDA: expected contiguous short convolution taps")
        }
        if !self.device.same_device(history.device()) {
            bail!("qwen4 CUDA: convolution history must stay on the model device")
        }
        let (state, layout) = history.storage_and_layout();
        let input = compact(&state, layout)?;
        let n = samples - width + 1;
        let count = n * channels;
        // SAFETY: gdn_conv unconditionally stores one result per input window
        // and channel. Only the atomic error flag needs an initial value.
        let mut output = unsafe { dev.alloc::<f32>(count)? };
        let mut bad = dev.alloc_zeros::<u32>(1)?;
        let kernel = dev.get_or_load_func("qwen4_gdn_conv", &kernels::QWEN4)?;
        let (c, k, total) = (channels as u32, width as u32, count as u32);
        // The input has n + width - 1 rows. Each output owns one complete
        // filter traversal of the matching input channel.
        unsafe {
            kernel
                .builder()
                .arg(&input)
                .arg(taps)
                .arg(&mut output)
                .arg(&c)
                .arg(&k)
                .arg(&total)
                .arg(&mut bad)
                .launch(LaunchConfig::for_num_elems(total))
                .map_err(Error::wrap)?;
        }
        self.update(|s| s.gdn_convolutions += 1);
        Ok((
            Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
                (n, channels),
                candle::op::BackpropOp::none(),
                false,
            ),
            bad,
        ))
    }

    pub(crate) fn normalize_heads(
        &self,
        projected: &Tensor,
        heads: usize,
        values: usize,
        epsilon: f32,
    ) -> Result<Tensor> {
        let (tokens, columns) = projected.dims2()?;
        let stride = projected.stride()[0];
        if !(1..=MAX_CUDA_PREFILL).contains(&tokens)
            || heads == 0
            || values == 0
            || !values.is_multiple_of(heads)
            || !columns.is_multiple_of(heads)
            || projected.stride()[1] != 1
            || stride < columns
            || !epsilon.is_finite()
            || epsilon < 0.0
            || !self.device.same_device(projected.device())
        {
            bail!("qwen4 CUDA: invalid GDN normalization geometry")
        }
        let width = columns / heads;
        let overflow = || Error::msg("qwen4 CUDA: GDN index overflow");
        let count = tokens
            .checked_mul(values)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(overflow)?;
        let len = (tokens - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(columns))
            .ok_or_else(overflow)?;
        if !(32..=128).contains(&width)
            || !width.is_multiple_of(32)
            || count > u32::MAX as usize
            || len > u32::MAX as usize
        {
            bail!("qwen4 CUDA: unsupported GDN head extent")
        }
        let (storage, layout) = projected.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            bail!("qwen4 CUDA: expected convolution on device")
        };
        let conv = storage.as_cuda_slice::<f32>()?;
        let start = layout.start_offset();
        let end = start.checked_add(len).ok_or_else(overflow)?;
        if end > conv.len() {
            bail!("qwen4 CUDA: truncated GDN projection")
        }
        let src = conv.slice(start..end);
        let dev = self.device.as_cuda_device()?;
        // SAFETY: gdn_norm writes every 32-wide tile, including every
        // repeated value head. Both divisibility checks precede allocation.
        let mut dst = unsafe { dev.alloc::<f32>(count)? };
        let kernel = dev.get_or_load_func("qwen4_gdn_norm", &kernels::QWEN4)?;
        let (s, w, h, v, n) = (
            u32::try_from(stride)?,
            width as u32,
            heads as u32,
            values as u32,
            tokens as u32,
        );
        let eps = epsilon / width as f32;
        let scale = (width as f32).sqrt().recip();
        // One warp per (token, source head), tiled without overlapping writes.
        unsafe {
            kernel
                .builder()
                .arg(&src)
                .arg(&mut dst)
                .arg(&s)
                .arg(&w)
                .arg(&h)
                .arg(&v)
                .arg(&n)
                .arg(&eps)
                .arg(&scale)
                .launch(LaunchConfig {
                    grid_dim: ((h * n).div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, dev.clone())),
            (tokens, values, width),
            candle::op::BackpropOp::none(),
            false,
        ))
    }

    pub(crate) fn scan(
        &self,
        state: &Tensor,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (output, next) = self.scan_device(state, query, key, value, beta, log_decay)?;
        let result = self.device.as_cuda_device()?.clone_dtoh(&output)?;
        if result.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite recurrent result")
        }
        self.update(|s| s.download_bytes += result.len() as u64 * 4);
        Ok((Tensor::from_vec(result, value.shape(), &Device::Cpu)?, next))
    }

    pub(crate) fn scan_device(
        &self,
        state: &Tensor,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        beta: &Tensor,
        log_decay: &Tensor,
    ) -> Result<(CudaSlice<f32>, Tensor)> {
        let (tokens, heads, width) = value.dims3()?;
        if !(1..=MAX_CUDA_PREFILL).contains(&tokens)
            || heads == 0
            || !(32..=128).contains(&width)
            || !width.is_multiple_of(32)
            || query.dims() != value.dims()
            || key.dims() != value.dims()
            || beta.elem_count() != tokens * heads
            || log_decay.elem_count() != tokens * heads
            || state.dims() != [heads, width, width]
            || state.elem_count() > u32::MAX as usize
            || value.elem_count() > u32::MAX as usize
            || !self.device.same_device(state.device())
            || [query, key, value]
                .iter()
                .any(|x| !self.device.same_device(x.device()))
        {
            bail!("qwen4 CUDA: invalid recurrent scan layout")
        }
        let dev = self.device.as_cuda_device()?;
        let prev = state.transpose(1, 2)?;
        let (storage, layout) = prev.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else {
            bail!("qwen4 CUDA: recurrent cache must stay on device")
        };
        let src = storage.as_cuda_slice::<f32>()?;
        if layout.contiguous_offsets() != Some((0, src.len())) {
            bail!("qwen4 CUDA: expected compact transposed state")
        }
        let (qs, ql) = query.storage_and_layout();
        let (ks, kl) = key.storage_and_layout();
        let value = value.contiguous()?;
        let (vs, vl) = value.storage_and_layout();
        let q = compact(&qs, ql)?;
        let k = compact(&ks, kl)?;
        let v = compact(&vs, vl)?;
        // Stage both per-head controls in one transfer, preserving host exp.
        let mut controls = beta.flatten_all()?.to_vec1::<f32>()?;
        let split = controls.len();
        let logs = log_decay.flatten_all()?.to_vec1::<f32>()?;
        controls
            .try_reserve_exact(logs.len())
            .map_err(Error::wrap)?;
        controls.extend(logs.into_iter().map(f32::exp));
        // The input projection has finished reading its beta/alpha slot.
        // Reuse it on the same stream until the scan has been enqueued.
        let mut workspace = self
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let controls = super::stage(&mut workspace.controls, dev, &controls)?;
        let b = controls.slice(..split);
        let decay = controls.slice(split..);
        // SAFETY: lane zero writes each token's output for its row. All lanes
        // store that row's full final state in 32-wide tiles. Neither buffer
        // aliases the previous state or is read before a successful launch.
        let mut output = unsafe { dev.alloc::<f32>(value.elem_count())? };
        let mut next = unsafe { dev.alloc::<f32>(state.elem_count())? };
        let kernel = dev.get_or_load_func("qwen4_scan", &kernels::QWEN4)?;
        let (n, h, w) = (tokens as u32, heads as u32, width as u32);
        // One warp owns a complete state row. The old cache remains read-only
        // until the enclosing decoder transaction commits the new tensor.
        unsafe {
            kernel
                .builder()
                .arg(src)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&b)
                .arg(&decay)
                .arg(&mut output)
                .arg(&mut next)
                .arg(&n)
                .arg(&h)
                .arg(&w)
                .launch(LaunchConfig {
                    grid_dim: ((h * w).div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        drop(workspace);
        let next = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(next, dev.clone())),
            (heads, width, width),
            candle::op::BackpropOp::none(),
            false,
        )
        .transpose(1, 2)?;
        self.update(|s| {
            s.recurrent_scans += 1;
            s.upload_bytes += 2 * beta.elem_count() as u64 * 4;
        });
        Ok((output, next))
    }
}
