//! GPU-resident GSQ-RCO mixer projections and F32 expert router.
//! Keep the Q8_K staging shared with the packed experts. No dense
//! dequantization or change to generic Candle quantized dispatch.

use super::{
    kernels, routed, scratch, stage_input, Arc, CudaView, CudaViewMut, GgmlDType, Hybrid,
    LaunchConfig, Projection, PushKernelArg, QMatMul,
};
use candle::cuda::cudarc::driver::CudaSlice;
use candle::{bail, Device, Error, Result, Tensor};

#[derive(Debug, Default)]
pub(super) struct Buffers {
    input: Option<CudaSlice<f32>>,
    encoded: Option<CudaSlice<u8>>,
    output: Option<CudaSlice<f32>>,
    pub(super) controls: Option<CudaSlice<f32>>,
    host: Option<CudaSlice<f32>>,
}

#[derive(Debug)]
enum Format {
    Packed(&'static str, usize),
    Bf16,
    Router,
}

#[derive(Debug)]
pub(crate) struct Dense {
    pub(crate) gpu: Arc<Hybrid>,
    pub(super) data: Arc<CudaSlice<u8>>,
    format: Format,
    rows: u32,
    width: u32,
}

impl Dense {
    fn upload(
        gpu: &Arc<Hybrid>,
        data: &[u8],
        dims: (usize, usize),
        format: Format,
    ) -> Result<Self> {
        let (rows, width) = dims;
        let (block, bytes) = match format {
            Format::Packed(_, bytes) => (256, bytes),
            Format::Bf16 => (32, 64),
            Format::Router => (32, 128),
        };
        if rows == 0
            || width == 0
            || !width.is_multiple_of(block)
            || rows
                .checked_mul(width / block)
                .and_then(|n| n.checked_mul(bytes))
                != Some(data.len())
        {
            bail!("qwen4 CUDA: invalid dense matrix")
        }
        gpu.check_upload(data.len())?;
        let (rows, width) = (u32::try_from(rows)?, u32::try_from(width)?);
        let data = gpu.device.as_cuda_device()?.clone_htod(data)?;
        gpu.update(|s| {
            s.resident_dense_bytes += data.len();
            if matches!(format, Format::Packed(..)) {
                s.resident_packed_bytes += data.len();
            } else {
                s.resident_scalar_bytes += data.len();
            }
            s.upload_bytes += data.len() as u64;
        });
        Ok(Self {
            gpu: gpu.clone(),
            data: Arc::new(data),
            format,
            rows,
            width,
        })
    }

    pub(crate) fn router(gpu: &Arc<Hybrid>, weight: &Tensor) -> Result<Self> {
        let data: Vec<_> = weight
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        Self::upload(gpu, &data, weight.dims2()?, Format::Router)
    }

    fn input<'a>(
        &self,
        input: &Tensor,
        slot: &'a mut Option<CudaSlice<f32>>,
        resident: Option<&'a CudaSlice<f32>>,
    ) -> Result<(usize, CudaView<'a, f32>)> {
        let (batch, width) = input.dims2()?;
        if !input.device().is_cpu()
            || input.dtype() != candle::DType::F32
            || width != self.width as usize
            || !(1..=super::super::gguf_text::MAX_CUDA_PREFILL).contains(&batch)
        {
            bail!("qwen4 CUDA: invalid dense projection input")
        }
        let dev = self.gpu.device.as_cuda_device()?;
        let x = if let Some(resident) = resident {
            if resident.len() < input.elem_count()
                || !Arc::ptr_eq(resident.stream(), &dev.cuda_stream())
            {
                bail!("qwen4 CUDA: incompatible resident dense input");
            }
            resident.slice(..input.elem_count())
        } else {
            stage_input(slot, dev, input)?
        };
        Ok((batch, x))
    }

    fn project<'a>(
        &self,
        x: &CudaView<'_, f32>,
        batch: usize,
        encoded_slot: &mut Option<CudaSlice<u8>>,
        output: &'a mut Option<CudaSlice<f32>>,
    ) -> Result<CudaView<'a, f32>> {
        let dev = self.gpu.device.as_cuda_device()?;
        let count = batch
            .checked_mul(self.rows as usize)
            .ok_or_else(|| Error::msg("qwen4 CUDA: dense staging overflow"))?;
        let out = super::ensure(output, dev, count)?;
        let encoded = if matches!(self.format, Format::Packed(..)) {
            Some(routed::encode(dev, x, encoded_slot)?)
        } else {
            None
        };
        self.project_into(x, batch, encoded.as_ref(), &mut out.slice_mut(..count))?;
        Ok(out.slice(..count))
    }

    fn project_into(
        &self,
        x: &CudaView<'_, f32>,
        batch: usize,
        encoded: Option<&CudaView<'_, u8>>,
        dst: &mut CudaViewMut<'_, f32>,
    ) -> Result<()> {
        let dev = self.gpu.device.as_cuda_device()?;
        if batch.checked_mul(self.rows as usize) != Some(dst.len()) {
            bail!("qwen4 CUDA: invalid dense output view");
        }
        // Reuse packed weight decoding across four independent prompt columns.
        // Keep the existing kernels for decode, incomplete tiles and Q6_K.
        let tiled = self.gpu.options.batched_iq && batch >= 8 && batch.is_multiple_of(4);
        let (name, stride, rows_per_block, columns, threads) = match self.format {
            Format::Packed(_, 144) if tiled => ("qwen4_q4_k_tile4", self.width / 256, 16, 4, 128),
            Format::Packed(_, 176) if tiled => ("qwen4_q5_k_tile4", self.width / 256, 16, 4, 128),
            Format::Packed(_, 136) if tiled => ("qwen4_iq4_xs_tile4", self.width / 256, 16, 4, 128),
            Format::Packed(name, _) => (name, self.width / 256, 32, 1, 256),
            Format::Bf16 => ("qwen4_bf16", self.width, 8, 1, 256),
            Format::Router => ("qwen4_router", self.width, 8, 1, 256),
        };
        let kernel = dev.get_or_load_func(name, &kernels::QWEN4)?;
        let mut builder = kernel.builder();
        builder.arg(&*self.data);
        if matches!(self.format, Format::Packed(..)) {
            builder
                .arg(encoded.ok_or_else(|| Error::msg("qwen4 CUDA: missing packed activation"))?);
        } else {
            builder.arg(x);
        }
        // The format fixes bytes per block, input representation and threads
        // per row. Launch and consume these buffers on the same stream.
        unsafe {
            builder
                .arg(dst)
                .arg(&stride)
                .arg(&self.rows)
                .launch(LaunchConfig {
                    grid_dim: (
                        self.rows.div_ceil(rows_per_block),
                        batch as u32 / columns,
                        1,
                    ),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }

        Ok(())
    }

    /// Consume the expert input already on this stream. No host logits, IDs
    /// or mixture weights cross the routing boundary.
    pub(super) fn select(
        &self,
        x: &CudaView<'_, f32>,
        shape: (usize, usize, usize),
        logits: &mut Option<CudaSlice<f32>>,
        ids: &mut super::CudaViewMut<'_, u32>,
        weights: &mut super::CudaViewMut<'_, f32>,
    ) -> Result<()> {
        let (tokens, experts, k) = shape;
        if !matches!(self.format, Format::Router)
            || !(1..=u16::MAX as usize).contains(&tokens)
            || experts != self.rows as usize
            || experts > 256
            || !experts.is_multiple_of(8)
            || !(1..=experts).contains(&k)
            || tokens.checked_mul(self.width as usize) != Some(x.len())
            || tokens * k != ids.len()
            || ids.len() != weights.len()
        {
            bail!("qwen4 CUDA: incompatible device routing dimensions")
        }
        let projected = self.project(x, tokens, &mut None, logits)?;
        let dev = self.gpu.device.as_cuda_device()?;
        let select = dev.get_or_load_func("qwen4_route_topk", &kernels::QWEN4)?;
        let k = k as u32;
        // Each warp consumes one complete row of <=32 groups of eight.
        unsafe {
            select
                .builder()
                .arg(&projected)
                .arg(ids)
                .arg(weights)
                .arg(&self.rows)
                .arg(&k)
                .launch(LaunchConfig {
                    grid_dim: (tokens as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(())
    }

    /// Both GDN projections consume the same activation. Only the sigmoid
    /// gate and decay controls need the host's transcendental functions.
    pub(crate) fn gdn_input(
        &self,
        controls: &Self,
        input: &Tensor,
        channels: usize,
        resident: Option<&CudaSlice<f32>>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if !Arc::ptr_eq(&self.gpu, &controls.gpu)
            || self.width != controls.width
            || !matches!(self.format, Format::Packed(..))
            || !matches!(controls.format, Format::Bf16)
            || channels == 0
            || channels >= self.rows as usize
        {
            bail!("qwen4 CUDA: incompatible GDN projections")
        }
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let Buffers {
            input: slot,
            encoded,
            output,
            controls: params_slot,
            host: host_slot,
        } = &mut *workspace;
        let (batch, x) = self.input(input, slot, resident)?;
        let dev = self.gpu.device.as_cuda_device()?;
        let gate_width = self.rows as usize - channels;
        let count = batch
            .checked_mul(self.rows as usize)
            .ok_or_else(|| Error::msg("qwen4 CUDA: GDN staging overflow"))?;
        let count = u32::try_from(count)?;
        let channels_u32 = u32::try_from(channels)?;
        let gates = batch * gate_width;
        let params = batch * controls.rows as usize;
        let merged = self.project(&x, batch, encoded, output)?;
        let ba = controls.project(&x, batch, encoded, params_slot)?;
        // SAFETY: gdn_split writes every column below channels for every row.
        // The full merged count was checked above and no output escapes on error.
        let mut qkv = unsafe { dev.alloc::<f32>(batch * channels)? };
        let mut host = scratch(host_slot, dev, gates + params)?;
        let split = dev.get_or_load_func("qwen4_gdn_split", &kernels::QWEN4)?;
        // One thread per merged element. The final slice receives beta/alpha.
        unsafe {
            split
                .builder()
                .arg(&merged)
                .arg(&mut qkv)
                .arg(&mut host)
                .arg(&self.rows)
                .arg(&channels_u32)
                .arg(&count)
                .launch(LaunchConfig::for_num_elems(count))
                .map_err(Error::wrap)?;
        }
        dev.memcpy_dtod(&ba, &mut host.slice_mut(gates..))?;
        let mut values = dev.clone_dtoh(&host.as_view())?;
        if values.iter().any(|x| !x.is_finite()) {
            bail!("qwen4 CUDA: nonfinite GDN control")
        }
        let ba = values.split_off(gates);
        self.gpu.update(|s| {
            s.dense_projections += 2;
            let bytes = 4 * x.len() as u64;
            if resident.is_some() {
                s.gdn_mixed_reuse_batches += 1;
                s.gdn_mixed_reuse_bytes += bytes;
            } else {
                s.upload_bytes += bytes;
            }
            s.download_bytes += 4 * host.len() as u64;
        });
        let qkv = Tensor::from_storage(
            candle::Storage::Cuda(candle::CudaStorage::wrap_cuda_slice(qkv, dev.clone())),
            (batch, channels),
            candle::op::BackpropOp::none(),
            false,
        );
        Ok((
            qkv,
            Tensor::from_vec(values, (batch, gate_width), &Device::Cpu)?,
            Tensor::from_vec(ba, (batch, controls.rows as usize), &Device::Cpu)?,
        ))
    }

    /// Stage once for all QSA input projections, including cached decode.
    /// The workspace moves out under the lock so each projection can acquire
    /// the lock independently. It returns only after successful consumption.
    pub(crate) fn with_qsa_input<T>(
        &self,
        input: &Tensor,
        resident: Option<&CudaSlice<f32>>,
        consume: impl FnOnce(&CudaSlice<f32>) -> Result<T>,
    ) -> Result<T> {
        if let Some(resident) = resident {
            return consume(resident);
        }
        let staged = {
            let mut workspace = self
                .gpu
                .dense
                .lock()
                .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
            self.input(input, &mut workspace.input, None)?;
            workspace
                .input
                .take()
                .ok_or_else(|| Error::msg("qwen4 CUDA: missing QSA input"))?
        };
        let bytes = input.elem_count() as u64 * 4;
        self.gpu.update(|s| {
            s.qsa_input_staged_batches += 1;
            s.qsa_input_staged_bytes += bytes;
            s.upload_bytes += bytes;
        });
        let result = consume(&staged)?;
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        if workspace
            .input
            .as_ref()
            .is_none_or(|old| old.len() < staged.len())
        {
            workspace.input = Some(staged);
        }
        Ok(result)
    }

    /// GSQ-RCO PLE projects the same embedding twice. Keep the ggml BF16
    /// fold and read both matrices back before the ordered host gate.
    pub(crate) fn ple_pair(&self, value: &Self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        if !matches!((&self.format, &value.format), (Format::Bf16, Format::Bf16))
            || !Arc::ptr_eq(&self.gpu, &value.gpu)
            || self.width != value.width
            || !self.rows.is_multiple_of(value.rows)
        {
            bail!("qwen4 CUDA: incompatible PLE projection pair")
        }
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let Buffers {
            input: slot, host, ..
        } = &mut *workspace;
        let (batch, x) = self.input(input, slot, None)?;
        let dev = self.gpu.device.as_cuda_device()?;
        let channels = self.rows as usize;
        let hidden = value.rows as usize;
        let count = channels
            .checked_add(hidden)
            .and_then(|cols| cols.checked_mul(batch))
            .ok_or_else(|| Error::msg("qwen4 CUDA: PLE output overflow"))?;
        let split = batch * channels;
        let mut output = scratch(host, dev, count)?;
        self.project_into(&x, batch, None, &mut output.slice_mut(..split))?;
        value.project_into(&x, batch, None, &mut output.slice_mut(split..))?;
        let values = dev.clone_dtoh(&output.as_view())?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite PLE result")
        }
        self.gpu.update(|s| {
            s.dense_projections += 2;
            s.ple_projection_batches += 1;
            s.ple_embedding_upload_bytes += x.len() as u64 * 4;
            s.upload_bytes += x.len() as u64 * 4;
            s.download_bytes += count as u64 * 4;
        });
        let pair = Tensor::from_vec(values, count, &Device::Cpu)?;
        Ok((
            pair.narrow(0, 0, split)?.reshape((batch, channels))?,
            pair.narrow(0, split, count - split)?
                .reshape((batch, hidden))?,
        ))
    }

    /// All four attention projections consume the same exact input. Pack
    /// Q8_K once, write disjoint output ranges and read them back together.
    pub(crate) fn qsa_group(
        &self,
        matrices: [&Self; 4],
        input: &Tensor,
        resident: &CudaSlice<f32>,
    ) -> Result<[Tensor; 4]> {
        if !matches!(matrices[0].format, Format::Bf16)
            || matrices[1..]
                .iter()
                .any(|m| matches!(m.format, Format::Router))
            || matrices
                .iter()
                .any(|m| m.width != self.width || !Arc::ptr_eq(&m.gpu, &self.gpu))
        {
            bail!("qwen4 CUDA: incompatible grouped QSA projections");
        }
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let Buffers {
            input: slot,
            encoded,
            host,
            ..
        } = &mut *workspace;
        let (batch, x) = self.input(input, slot, Some(resident))?;
        let dev = self.gpu.device.as_cuda_device()?;
        let sizes = matrices.map(|m| batch.checked_mul(m.rows as usize));
        let [Some(a), Some(b), Some(c), Some(d)] = sizes else {
            bail!("qwen4 CUDA: grouped QSA output overflow");
        };
        let ab = a
            .checked_add(b)
            .ok_or_else(|| Error::msg("qwen4 CUDA: grouped QSA output overflow"))?;
        let abc = ab
            .checked_add(c)
            .ok_or_else(|| Error::msg("qwen4 CUDA: grouped QSA output overflow"))?;
        let total = abc
            .checked_add(d)
            .ok_or_else(|| Error::msg("qwen4 CUDA: grouped QSA output overflow"))?;
        let mut result = scratch(host, dev, total)?;
        let packed = if matrices
            .iter()
            .any(|m| matches!(m.format, Format::Packed(..)))
        {
            Some(routed::encode(dev, &x, encoded)?)
        } else {
            None
        };
        for (matrix, range) in matrices.into_iter().zip([0..a, a..ab, ab..abc, abc..total]) {
            matrix.project_into(&x, batch, packed.as_ref(), &mut result.slice_mut(range))?;
        }
        let mut values = dev.clone_dtoh(&result.as_view())?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite grouped QSA result");
        }
        let value = values.split_off(abc);
        let key = values.split_off(ab);
        let query_gate = values.split_off(a);
        self.gpu.update(|s| {
            s.dense_projections += 4;
            s.qsa_input_reuse_projections += 4;
            s.qsa_input_reuse_bytes += 16 * x.len() as u64;
            s.qsa_grouped_readbacks += 1;
            s.download_bytes += total as u64 * 4;
        });
        Ok([
            Tensor::from_vec(values, (batch, a / batch), &Device::Cpu)?,
            Tensor::from_vec(query_gate, (batch, b / batch), &Device::Cpu)?,
            Tensor::from_vec(key, (batch, c / batch), &Device::Cpu)?,
            Tensor::from_vec(value, (batch, d / batch), &Device::Cpu)?,
        ])
    }

    /// Consume the attention result directly, with the exact host sigmoid.
    /// The last F32 slot is a device status word, read with the projected rows.
    pub(crate) fn forward_qsa_context(
        &self,
        context: CudaSlice<f32>,
        gate: &Tensor,
    ) -> Result<Tensor> {
        let len = u32::try_from(context.len())?;
        let result = self.forward_gated_context(context, gate, |context, gate, status| {
            let dev = self.gpu.device.as_cuda_device()?;
            let kernel = dev.get_or_load_func("qwen4_qsa_gate", &kernels::QWEN4)?;
            unsafe {
                kernel
                    .builder()
                    .arg(context)
                    .arg(gate)
                    .arg(&len)
                    .arg(status)
                    .launch(LaunchConfig::for_num_elems(len))
                    .map_err(Error::wrap)?;
            }
            Ok(())
        })?;
        self.gpu.update(|s| {
            s.qsa_resident_output_batches += 1;
            s.qsa_context_readback_avoided_bytes += u64::from(len) * 4;
        });
        Ok(result)
    }

    pub(crate) fn forward_gdn_context(
        &self,
        context: CudaSlice<f32>,
        gate: &Tensor,
        norm: &Tensor,
        width: usize,
        epsilon: f32,
        conv_bad: &CudaSlice<u32>,
    ) -> Result<Tensor> {
        let dev = self.gpu.device.as_cuda_device()?;
        if !(32..=128).contains(&width)
            || !width.is_multiple_of(32)
            || norm.dims() != [width]
            || !(self.width as usize).is_multiple_of(width)
            || !context.len().is_multiple_of(width)
            || conv_bad.len() != 1
            || !Arc::ptr_eq(conv_bad.stream(), &dev.cuda_stream())
            || !epsilon.is_finite()
            || epsilon < 0.0
        {
            bail!("qwen4 CUDA: invalid resident GDN gate geometry")
        }
        let len = u32::try_from(context.len())?;
        let rows = len / width as u32;
        let weights = norm.to_vec1::<f32>()?;
        let scale = (width as f32).sqrt().recip();
        let reciprocal = 1.0 / width as f64;
        let width = u32::try_from(width)?;
        let result = self.forward_gated_context(context, gate, |context, gate, status| {
            let weights = dev.clone_htod(&weights)?;
            let kernel = dev.get_or_load_func("qwen4_gdn_output_gate", &kernels::QWEN4)?;
            unsafe {
                kernel
                    .builder()
                    .arg(context)
                    .arg(gate)
                    .arg(&weights)
                    .arg(conv_bad)
                    .arg(&rows)
                    .arg(&width)
                    .arg(&scale)
                    .arg(&epsilon)
                    .arg(&reciprocal)
                    .arg(status)
                    .launch(LaunchConfig {
                        grid_dim: (rows.div_ceil(8), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(Error::wrap)?;
            }
            Ok(())
        })?;
        self.gpu.update(|s| {
            s.gdn_resident_output_batches += 1;
            s.gdn_scan_readback_avoided_bytes += u64::from(len) * 4;
            s.gdn_status_merged_batches += 1;
            s.gdn_norm_upload_bytes += u64::from(width) * 4;
            s.upload_bytes += u64::from(width) * 4;
        });
        Ok(result)
    }

    fn forward_gated_context(
        &self,
        mut context: CudaSlice<f32>,
        gate: &Tensor,
        apply: impl FnOnce(
            &mut CudaSlice<f32>,
            &CudaView<'_, f32>,
            &mut CudaViewMut<'_, f32>,
        ) -> Result<()>,
    ) -> Result<Tensor> {
        let dev = self.gpu.device.as_cuda_device()?;
        if !matches!(self.format, Format::Packed(..))
            || context.len() != gate.elem_count()
            || !Arc::ptr_eq(context.stream(), &dev.cuda_stream())
        {
            bail!("qwen4 CUDA: invalid resident attention output layout")
        }
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let Buffers {
            input: slot,
            encoded,
            output,
            ..
        } = &mut *workspace;
        let (batch, gate) = self.input(gate, slot, None)?;
        let len = u32::try_from(context.len())?;
        let count = batch
            .checked_mul(self.rows as usize)
            .ok_or_else(|| Error::msg("qwen4 CUDA: resident attention output overflow"))?;
        let end = count
            .checked_add(1)
            .ok_or_else(|| Error::msg("qwen4 CUDA: resident attention status overflow"))?;
        let dst = super::ensure(output, dev, end)?;
        let mut status = dst.slice_mut(count..end);
        dev.cuda_stream()
            .memset_zeros(&mut status)
            .map_err(Error::wrap)?;
        // Both inputs have the same validated span. The separate status word
        // cannot be overwritten by the packed output projection.
        apply(&mut context, &gate, &mut status)?;
        let context = context.as_view();
        let packed = routed::encode(dev, &context, encoded)?;
        self.project_into(&context, batch, Some(&packed), &mut dst.slice_mut(..count))?;
        let mut result = dev.clone_dtoh(&dst.slice(..end))?;
        if result.pop().is_none_or(|bad| bad.to_bits() != 0)
            || result.iter().any(|v| !v.is_finite())
        {
            bail!("qwen4 CUDA: nonfinite resident context or projected output")
        }
        self.gpu.update(|s| {
            let bytes = u64::from(len) * 4;
            s.dense_projections += 1;
            s.upload_bytes += bytes;
            s.download_bytes += end as u64 * 4;
        });
        Tensor::from_vec(result, (batch, self.rows as usize), &Device::Cpu)
    }

    pub(crate) fn is_packed(&self) -> bool {
        matches!(self.format, Format::Packed(..))
    }

    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_resident(input, None)
    }

    pub(crate) fn forward_resident(
        &self,
        input: &Tensor,
        resident: Option<&CudaSlice<f32>>,
    ) -> Result<Tensor> {
        let mut workspace = self
            .gpu
            .dense
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable dense workspace"))?;
        let Buffers {
            input: slot,
            encoded,
            output,
            ..
        } = &mut *workspace;
        let (batch, x) = self.input(input, slot, resident)?;
        let dev = self.gpu.device.as_cuda_device()?;
        let out = self.project(&x, batch, encoded, output)?;
        let result = dev.clone_dtoh(&out)?;
        if result.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite dense result")
        }
        self.gpu.update(|s| {
            s.dense_projections += 1;
            let bytes = (x.len() * 4) as u64;
            if resident.is_some() {
                s.qsa_input_reuse_projections += 1;
                s.qsa_input_reuse_bytes += bytes;
            } else {
                s.upload_bytes += bytes;
            }
            s.download_bytes += (result.len() * 4) as u64;
        });
        Tensor::from_vec(result, (batch, self.rows as usize), &Device::Cpu)
    }
}

impl Projection {
    pub(crate) fn offload_dense(&mut self, gpu: &Arc<Hybrid>) -> Result<()> {
        let device = match self {
            Self::Gguf(QMatMul::QTensor(source)) => {
                let (kernel, bytes) = match source.dtype() {
                    GgmlDType::Q4K => ("qwen4_q4_k", 144),
                    GgmlDType::Q5K => ("qwen4_q5_k", 176),
                    GgmlDType::Q6K => ("qwen4_head", 210),
                    GgmlDType::Iq4Xs => ("qwen4_iq4_xs", 136),
                    other => bail!("qwen4 CUDA: unsupported dense type {other:?}"),
                };
                Dense::upload(
                    gpu,
                    &source.data()?,
                    source.shape().dims2()?,
                    Format::Packed(kernel, bytes),
                )?
            }
            Self::GgufBf16(weight) => {
                let values = weight.flatten_all()?.to_vec1::<half::bf16>()?;
                let bytes: Vec<_> = values
                    .into_iter()
                    .flat_map(|x| x.to_bits().to_le_bytes())
                    .collect();
                Dense::upload(gpu, &bytes, weight.dims2()?, Format::Bf16)?
            }
            _ => bail!("qwen4 CUDA: expected an admitted GSQ-RCO projection"),
        };
        *self = Self::CudaDense(Arc::new(device));
        Ok(())
    }
}
