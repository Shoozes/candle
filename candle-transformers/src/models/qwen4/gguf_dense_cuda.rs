//! GPU-resident GSQ-RCO mixer projections and F32 expert router.
//! Keep the Q8_K staging shared with the packed experts. No dense
//! dequantization or change to generic Candle quantized dispatch.

use super::{
    kernels, routed, scratch, stage_input, Arc, CudaView, GgmlDType, Hybrid, LaunchConfig,
    Projection, PushKernelArg, QMatMul,
};
use candle::cuda::cudarc::driver::CudaSlice;
use candle::{bail, Device, Error, Result, Tensor};

#[derive(Debug, Default)]
pub(super) struct Buffers {
    input: Option<CudaSlice<f32>>,
    encoded: Option<CudaSlice<u8>>,
    output: Option<CudaSlice<f32>>,
    controls: Option<CudaSlice<f32>>,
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
    data: CudaSlice<u8>,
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
            data,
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
    ) -> Result<(usize, CudaView<'a, f32>)> {
        let (batch, width) = input.dims2()?;
        if !input.device().is_cpu()
            || width != self.width as usize
            || !(1..=super::super::gguf_text::MAX_CUDA_PREFILL).contains(&batch)
        {
            bail!("qwen4 CUDA: invalid dense projection input")
        }
        Ok((
            batch,
            stage_input(slot, self.gpu.device.as_cuda_device()?, input)?,
        ))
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
        let mut dst = out.slice_mut(..count);
        let (name, stride, tile) = match self.format {
            Format::Packed(name, _) => (name, self.width / 256, 32),
            Format::Bf16 => ("qwen4_bf16", self.width, 8),
            Format::Router => ("qwen4_router", self.width, 8),
        };
        let kernel = dev.get_or_load_func(name, &kernels::QWEN4)?;
        let encoded;
        let mut builder = kernel.builder();
        builder.arg(&self.data);
        if matches!(self.format, Format::Packed(..)) {
            encoded = routed::encode(dev, x, encoded_slot)?;
            builder.arg(&encoded);
        } else {
            builder.arg(x);
        }
        // The format fixes bytes per block, input representation and threads
        // per row. Launch and consume these buffers on the same stream.
        unsafe {
            builder
                .arg(&mut dst)
                .arg(&stride)
                .arg(&self.rows)
                .launch(LaunchConfig {
                    grid_dim: (self.rows.div_ceil(tile), batch as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }

        Ok(out.slice(..count))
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
        let (batch, x) = self.input(input, slot)?;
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
        let mut qkv = dev.alloc_zeros::<f32>(batch * channels)?;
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
            s.upload_bytes += 4 * x.len() as u64;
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

    pub(crate) fn forward(&self, input: &Tensor) -> Result<Tensor> {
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
        let (batch, x) = self.input(input, slot)?;
        let dev = self.gpu.device.as_cuda_device()?;
        let out = self.project(&x, batch, encoded, output)?;
        let result = dev.clone_dtoh(&out)?;
        if result.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite dense result")
        }
        self.gpu.update(|s| {
            s.dense_projections += 1;
            s.upload_bytes += (x.len() * 4) as u64;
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
