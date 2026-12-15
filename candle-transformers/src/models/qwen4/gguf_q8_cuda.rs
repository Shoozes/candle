//! Resident Q8_0 pairs. The hidden activation is encoded in place on the
//! device and only the final projection and injection logits return to CPU.
use super::{ensure, kernels, GgmlDType, Hybrid, LaunchConfig, PushKernelArg, QMatMul, QTensor};
use candle::cuda::cudarc::driver::CudaSlice;
use candle::{bail, CpuStorage, Device, Error, Result, Storage, Tensor};

// One workspace per model stream. All kernels take active lengths, so a
// short decode never consumes the tail of a preceding prefill.
#[derive(Debug, Default)]
pub(super) struct Buffers {
    input: Option<CudaSlice<f32>>,
    encoded: Option<CudaSlice<u32>>,
    gate: Option<CudaSlice<f32>>,
    up: Option<CudaSlice<f32>>,
    activated: Option<CudaSlice<u32>>,
    output: Option<CudaSlice<f32>>,
}

fn overflow() -> Error {
    Error::msg("qwen4 CUDA: Q8 pair dimension overflow")
}

fn words(elements: u32) -> usize {
    // Each 32-value activation block stores one scale and eight int8x4 words.
    elements as usize / 32 * 9
}

impl Hybrid {
    fn q8_project(
        &self,
        weight: &QTensor,
        encoded: &CudaSlice<u32>,
        batch: u32,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let dev = self.device.as_cuda_device()?;
        let (rows, width) = weight.shape().dims2()?;
        let rows = u32::try_from(rows)?;
        let blocks = u32::try_from(width / 32)?;
        // A long narrow projection is latency-bound during decode.
        // Larger prompt batches can reuse paired blocks across four tokens.
        // Incomplete tiles and odd block counts keep the single-row kernel.
        let (op, threads, lanes, tile) = if batch <= 4 && blocks >= 128 && blocks.is_multiple_of(4)
        {
            ("qwen4_q8_long", 128, 32, 1)
        } else if batch.is_multiple_of(4)
            && blocks.is_multiple_of(2)
            && u64::from(batch) * u64::from(rows) >= 12_288
        {
            ("qwen4_q8_tile", 128, 8, 4)
        } else {
            let threads = if rows < 1024 { 64 } else { 256 };
            ("qwen4_q8_project", threads, 8, 1)
        };
        let kernel = dev.get_or_load_func(op, &kernels::QWEN4)?;
        let stream = dev.cuda_stream();
        let (ptr, _guard) = weight.device_ptr_with_guard(&stream)?;
        let address = ptr as u64;
        // The pair validates both matrices and all u32 element counts.
        // Even block counts keep the 68-byte pairs aligned in the CUDA allocation.
        unsafe {
            kernel
                .builder()
                .arg(&address)
                .arg(encoded)
                .arg(out)
                .arg(&blocks)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(threads / lanes), batch / tile, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(())
    }

    fn q8_pair(
        &self,
        first: &QMatMul,
        parallel: Option<&QMatMul>,
        last: &QMatMul,
        xs: &Tensor,
        extra: usize,
    ) -> Result<Vec<f32>> {
        let a = Self::projection_weight(first, xs)?;
        let b = parallel
            .map(|w| Self::projection_weight(w, xs))
            .transpose()?;
        let QMatMul::QTensor(c) = last else {
            bail!("qwen4 CUDA: expected packed Q8 output")
        };
        let (batch, width) = xs.dims2()?;
        let (stride, _) = a.shape().dims2()?;
        let rank = stride.checked_sub(extra).ok_or_else(overflow)?;
        if rank == 0
            || width == 0
            || !rank.is_multiple_of(32)
            || !width.is_multiple_of(32)
            || b.is_some() != (extra == 0)
            || extra > rank
            || b.is_some_and(|w| w.shape() != a.shape() || w.dtype() != GgmlDType::Q8_0)
            || a.dtype() != GgmlDType::Q8_0
            || c.dtype() != GgmlDType::Q8_0
            || c.shape().dims2()? != (width, rank)
        {
            bail!("qwen4 CUDA: incompatible Q8 pair geometry")
        }
        let elements = |n: usize| -> Result<u32> {
            Ok(u32::try_from(batch.checked_mul(n).ok_or_else(overflow)?)?)
        };
        let n = elements(width)?;
        let hidden = elements(rank)?;
        let intermediate = elements(stride)?;
        let count = n.checked_add(elements(extra)?).ok_or_else(overflow)?;
        let dev = self.device.as_cuda_device()?;
        let mut buffers = self
            .pairs
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable pair workspace"))?;
        let Buffers {
            input,
            encoded,
            gate,
            up,
            activated,
            output,
        } = &mut *buffers;
        let x = ensure(input, dev, n as usize)?;
        {
            let input = Self::compact_cpu_input(xs)?;
            let (storage, _) = input.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
                bail!("qwen4 CUDA: expected compact F32 input")
            };
            dev.memcpy_htod(values.as_slice(), &mut x.slice_mut(..n as usize))?;
        }
        let packed = ensure(encoded, dev, words(n))?;
        let low = ensure(gate, dev, intermediate as usize)?;
        let out = ensure(output, dev, count as usize)?;
        let encode = dev.get_or_load_func("qwen4_q8_encode", &kernels::QWEN4)?;
        let activate = dev.get_or_load_func("qwen4_q8_activate_encode", &kernels::QWEN4)?;
        let batch = u32::try_from(batch)?;
        // Each warp handles one complete F32 block. Neither the intermediate
        // nor the injection tail can cross the checked allocation boundaries.
        unsafe {
            encode
                .builder()
                .arg(&*x)
                .arg(&mut *packed)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))
                .map_err(Error::wrap)?;
        }
        self.q8_project(a, packed, batch, low)?;
        let right = if let Some(w) = b {
            let other = ensure(up, dev, intermediate as usize)?;
            self.q8_project(w, packed, batch, other)?;
            &*other
        } else {
            &*low
        };
        let activation = ensure(activated, dev, words(hidden))?;
        let scale = if extra == 0 {
            1.0
        } else {
            (1.0 / extra as f64) as f32
        };
        unsafe {
            activate
                .builder()
                .arg(&*low)
                .arg(right)
                .arg(&mut *activation)
                .arg(&mut *out)
                .arg(&(rank as u32))
                .arg(&(extra as u32))
                .arg(&hidden)
                .arg(&n)
                .arg(&scale)
                .launch(LaunchConfig::for_num_elems(hidden))
                .map_err(Error::wrap)?;
        }
        self.q8_project(c, activation, batch, out)?;
        dev.clone_dtoh(&out.slice(..count as usize))
    }

    pub(in crate::models::qwen4) fn shared(
        &self,
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let output = self.q8_pair(gate, Some(up), down, xs, 0)?;
        self.update(|s| {
            s.shared_gate_up_uploads += 1;
            s.shared_projections += 3;
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += output.len() as u64 * 4;
        });
        Tensor::from_vec(output, xs.shape(), &Device::Cpu)
    }

    pub(in crate::models::qwen4) fn residual_pair(
        &self,
        down: &QMatMul,
        up: &QMatMul,
        xs: &Tensor,
        rank: usize,
        streams: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (rows, channels) = xs.dims2()?;
        if !matches!(up,QMatMul::QTensor(w) if w.shape().dims2()?.1 == rank) {
            bail!("qwen4 CUDA: invalid residual rank")
        }
        let mut output = self.q8_pair(down, None, up, xs, streams)?;
        let tail = output.split_off(xs.elem_count());
        self.update(|s| {
            s.residual_projections += 2;
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += (output.len() + tail.len()) as u64 * 4;
        });
        Ok((
            Tensor::from_vec(output, (rows, channels), &Device::Cpu)?,
            Tensor::from_vec(tail, (rows, streams), &Device::Cpu)?,
        ))
    }
}
