//! Resident Q8_0 pairs. The hidden activation is encoded in place on the
//! device and only the final projection and injection logits return to CPU.
use super::{ensure, kernels, GgmlDType, Hybrid, LaunchConfig, PushKernelArg, QMatMul, QTensor};
use candle::cuda::cudarc::driver::{CudaSlice, CudaView};
use candle::{bail, CpuStorage, Device, Error, Result, Storage, Tensor};
use rayon::prelude::*;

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
    mixed: Option<CudaSlice<f32>>,
    scales: Option<CudaSlice<f32>>,
}

/// Both views borrow the current routed workspace under its lock. Neither
/// can survive the shared projection or be reused for a later request.
pub(super) struct Join<'a, 'b> {
    pub(super) input: &'a CudaView<'b, f32>,
    pub(super) routed: &'a CudaView<'b, f32>,
    pub(super) scales: &'a Tensor,
}

fn overflow() -> Error {
    Error::msg("qwen4 CUDA: Q8 pair dimension overflow")
}

fn words(elements: u32) -> usize {
    // Each 32-value activation block stores one scale and eight int8x4 words.
    elements as usize / 32 * 9
}

// Every record owns a uniquely flagged output column. Compute independent
// columns in parallel, retaining the original per-column stream order and
// scalar host expf. Apply corrected values and device patches in record order.
const PARALLEL_REPAIR_MIN: usize = 512;

fn repair_columns(
    records: &mut [f32],
    norm: &[f32],
    hidden: usize,
    streams: usize,
) -> Result<bool> {
    let width = hidden * streams;
    let size = norm.len() / streams;
    let stride = streams + 1;
    let inv = (streams as f32).recip();
    let repair = |entry: &mut [f32]| -> Result<()> {
        let i = entry[0].to_bits() as usize;
        if i >= size {
            bail!("qwen4 CUDA: invalid residual repair index")
        }
        let base = (i / hidden) * width + i % hidden;
        let mut sum = 0f32;
        for (j, w) in entry[1..].iter().enumerate() {
            sum += norm[base + j * hidden] * ((-w).exp() + 1.0).recip();
        }
        entry[1] = sum * inv;
        Ok(())
    };
    let parallel = records.len() / stride >= PARALLEL_REPAIR_MIN;
    if parallel {
        records
            .par_chunks_exact_mut(stride)
            .with_min_len(128)
            .try_for_each(repair)?;
    } else {
        records.chunks_exact_mut(stride).try_for_each(repair)?;
    }
    Ok(parallel)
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

    fn enqueue_pair(
        &self,
        first: &QMatMul,
        parallel: Option<&QMatMul>,
        last: &QMatMul,
        xs: &Tensor,
        extra: usize,
        joined: Option<&CudaView<'_, f32>>,
        buffers: &mut Buffers,
    ) -> Result<u32> {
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
        let Buffers {
            input,
            encoded,
            gate,
            up,
            activated,
            output,
            ..
        } = buffers;
        let staged;
        let x = if let Some(input) = joined {
            input
        } else {
            let x = ensure(input, dev, n as usize)?;
            let input = Self::compact_cpu_input(xs)?;
            let (storage, _) = input.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
                bail!("qwen4 CUDA: expected compact F32 input")
            };
            dev.memcpy_htod(values.as_slice(), &mut x.slice_mut(..n as usize))?;
            staged = x.slice(..n as usize);
            &staged
        };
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
                .arg(x)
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
        Ok(count)
    }

    pub(super) fn enqueue_shared(
        &self,
        weights: [&QMatMul; 3],
        xs: &Tensor,
        x: &CudaView<'_, f32>,
        buffers: &mut Buffers,
    ) -> Result<()> {
        if x.len() != xs.elem_count() {
            bail!("qwen4 CUDA: incompatible joined input")
        }
        self.enqueue_pair(
            weights[0],
            Some(weights[1]),
            weights[2],
            xs,
            0,
            Some(x),
            buffers,
        )?;
        Ok(())
    }

    fn q8_pair(
        &self,
        first: &QMatMul,
        parallel: Option<&QMatMul>,
        last: &QMatMul,
        xs: &Tensor,
        extra: usize,
        resident_output: Option<&mut Option<CudaSlice<f32>>>,
    ) -> Result<Vec<f32>> {
        let mut buffers = self
            .pairs
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable pair workspace"))?;
        let count = self.enqueue_pair(first, parallel, last, xs, extra, None, &mut buffers)?;
        let dev = self.device.as_cuda_device()?;
        let (batch, _) = xs.dims2()?;
        let Buffers {
            input,
            output,
            mixed,
            ..
        } = &mut *buffers;
        let out = output.as_mut().ok_or_else(overflow)?;
        if extra <= 1 || !self.options.fused_residual || batch <= 4 {
            return dev.clone_dtoh(&out.slice(..count as usize));
        }
        let x = input
            .as_ref()
            .ok_or_else(overflow)?
            .slice(..xs.elem_count());
        self.mix_readback(xs, extra, &x, out, mixed, resident_output)
    }

    fn mix_readback(
        &self,
        xs: &Tensor,
        extra: usize,
        x: &CudaView<'_, f32>,
        out: &CudaSlice<f32>,
        mixed: &mut Option<CudaSlice<f32>>,
        resident_output: Option<&mut Option<CudaSlice<f32>>>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_cuda_device()?;
        let (batch, width) = xs.dims2()?;
        let n = u32::try_from(xs.elem_count())?;
        let count = n
            .checked_add(u32::try_from(
                batch.checked_mul(extra).ok_or_else(overflow)?,
            )?)
            .ok_or_else(overflow)?;
        if extra <= 1
            || width == 0
            || batch == 0
            || x.len() < n as usize
            || out.len() < count as usize
            || !width.is_multiple_of(extra)
        {
            bail!("qwen4 CUDA: invalid residual mixer geometry or truncated buffers")
        }
        let features = u32::try_from(width / extra)?;
        let streams = u32::try_from(extra)?;
        let size = n / streams;
        let tail = count - n;
        let active = size + tail;
        let capacity = size / 32;
        let stride = streams.checked_add(1).ok_or_else(overflow)?;
        let payload = capacity
            .checked_mul(stride)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(overflow)?;
        let total = active.checked_add(payload).ok_or_else(overflow)?;
        let dst = ensure(mixed, dev, total as usize)?;
        dev.cuda_stream()
            .memset_zeros(&mut dst.slice_mut(active as usize..active as usize + 1))
            .map_err(Error::wrap)?;
        let mix = dev.get_or_load_func("qwen4_mix_streams", &kernels::QWEN4)?;
        // size * streams == n and n + tail was checked above.
        unsafe {
            mix.builder()
                .arg(x)
                .arg(out)
                .arg(&mut *dst)
                .arg(&features)
                .arg(&streams)
                .arg(&size)
                .arg(&tail)
                .arg(&capacity)
                .launch(LaunchConfig::for_num_elems(active))
                .map_err(Error::wrap)?;
        }
        let mut values = dev.clone_dtoh(&dst.slice(..total as usize))?;
        let used = values[active as usize].to_bits();
        if used > capacity {
            // The original gate tensor is still live. Replay on the CPU.
            self.update(|s| s.download_bytes += u64::from(total) * 4);
            return dev.clone_dtoh(&out.slice(..count as usize));
        }
        self.update(|s| s.download_bytes += u64::from(payload) * 4);
        let mut repairs = Vec::new();
        if used > 0 {
            let input = Self::compact_cpu_input(xs)?;
            let (storage, _) = input.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(norm)) = &*storage else {
                bail!("qwen4 CUDA: expected F32 mixer input")
            };
            let (output, records) = values.split_at_mut(active as usize);
            let records = &mut records[1..1 + used as usize * stride as usize];
            let parallel = repair_columns(records, norm, features as usize, streams as usize)?;
            if parallel {
                self.update(|s| s.parallel_sparse_repair_records += u64::from(used));
            }
            if resident_output.is_some() {
                repairs.reserve_exact(2 * used as usize);
            }
            for entry in records.chunks_exact(stride as usize) {
                let i = entry[0].to_bits() as usize;
                output[i] = entry[1];
                if resident_output.is_some() {
                    repairs.extend([i as u32, entry[1].to_bits()]);
                }
            }
        }
        if let Some(output) = resident_output {
            if values[..size as usize].iter().any(|v| !v.is_finite()) {
                bail!("qwen4 CUDA: nonfinite resident mixed input");
            }
            // The CPU consumer uses the corrected host values. Preserve the
            // same active device values for the adjacent resident FFN.
            if !repairs.is_empty() {
                let count = u32::try_from(repairs.len() / 2)?;
                let patch = dev.clone_htod(&repairs)?;
                let repair = dev.get_or_load_func("qwen4_patch_mix", &kernels::QWEN4)?;
                // The host checked every column index against size.
                unsafe {
                    repair
                        .builder()
                        .arg(&mut dst.slice_mut(..size as usize))
                        .arg(&patch)
                        .arg(&count)
                        .launch(LaunchConfig::for_num_elems(count))
                        .map_err(Error::wrap)?;
                }
                self.update(|s| {
                    s.mixed_repair_upload_bytes += repairs.len() as u64 * 4;
                    s.upload_bytes += repairs.len() as u64 * 4;
                });
            }
            // Lend the live workspace to the FFN after releasing the pair
            // lock. Routing returns it once the shared projection finishes.
            *output = mixed.take();
        }
        values.truncate(active as usize);
        Ok(values)
    }

    pub(in crate::models::qwen4) fn shared(
        &self,
        gate: &QMatMul,
        up: &QMatMul,
        down: &QMatMul,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let output = self.q8_pair(gate, Some(up), down, xs, 0, None)?;
        self.update(|s| {
            s.shared_gate_up_uploads += 1;
            s.shared_projections += 3;
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += output.len() as u64 * 4;
        });
        Tensor::from_vec(output, xs.shape(), &Device::Cpu)
    }

    pub(super) fn joined_shared(
        &self,
        weights: [&QMatMul; 3],
        xs: &Tensor,
        join: Join<'_, '_>,
        #[cfg(test)] observe: Option<&mut dyn FnMut(&'static str, &Tensor)>,
    ) -> Result<Vec<f32>> {
        let mut buffers = self
            .pairs
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable pair workspace"))?;
        self.enqueue_shared(weights, xs, join.input, &mut buffers)?;
        self.finish_joined(
            xs,
            join.routed,
            join.scales,
            &mut buffers,
            #[cfg(test)]
            observe,
        )
    }

    pub(super) fn finish_joined(
        &self,
        xs: &Tensor,
        routed: &CudaView<'_, f32>,
        factors: &Tensor,
        buffers: &mut Buffers,
        #[cfg(test)] observe: Option<&mut dyn FnMut(&'static str, &Tensor)>,
    ) -> Result<Vec<f32>> {
        let dev = self.device.as_cuda_device()?;
        let (batch, width) = xs.dims2()?;
        let n = u32::try_from(xs.elem_count())?;
        let Buffers { output, scales, .. } = buffers;
        let out = output.as_mut().ok_or_else(overflow)?;
        if routed.len() != n as usize || out.len() < n as usize || factors.dims() != [batch, 1] {
            bail!("qwen4 CUDA: incompatible joined expert geometry")
        }
        let values = factors.flatten_all()?.to_vec1::<f32>()?;
        if values.len() != batch || values.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: invalid joined expert scales")
        }
        #[cfg(test)]
        if let Some(observe) = observe {
            let routed = Tensor::from_vec(dev.clone_dtoh(routed)?, xs.shape(), &Device::Cpu)?;
            let shared = Tensor::from_vec(
                dev.clone_dtoh(&out.slice(..n as usize))?,
                xs.shape(),
                &Device::Cpu,
            )?;
            observe("routed", &routed);
            observe("shared", &shared.broadcast_mul(factors)?);
        }
        let scales = super::stage(scales, dev, &values)?;
        let merge = dev.get_or_load_func("qwen4_join_experts", &kernels::QWEN4)?;
        let width = u32::try_from(width)?;
        unsafe {
            merge
                .builder()
                .arg(&mut out.slice_mut(..n as usize))
                .arg(routed)
                .arg(&scales)
                .arg(&width)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(n))
                .map_err(Error::wrap)?;
        }
        let values = dev.clone_dtoh(&out.slice(..n as usize))?;
        if values.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite joined expert result")
        }
        self.update(|s| {
            s.shared_projections += 3;
            s.joined_expert_batches += 1;
            s.upload_bytes += factors.elem_count() as u64 * 4;
        });
        Ok(values)
    }

    pub(in crate::models::qwen4) fn recycle_mixed(&self, mixed: CudaSlice<f32>) -> Result<()> {
        if !std::sync::Arc::ptr_eq(mixed.stream(), &self.device.as_cuda_device()?.cuda_stream()) {
            bail!("qwen4 CUDA: mixed workspace spans streams");
        }
        let mut buffers = self
            .pairs
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable pair workspace"))?;
        if buffers
            .mixed
            .as_ref()
            .is_none_or(|old| old.len() < mixed.len())
        {
            buffers.mixed = Some(mixed);
        }
        Ok(())
    }

    pub(in crate::models::qwen4) fn residual_pair(
        &self,
        down: &QMatMul,
        up: &QMatMul,
        xs: &Tensor,
        rank: usize,
        streams: usize,
        keep_mixed: bool,
    ) -> Result<(Tensor, Tensor, Option<CudaSlice<f32>>)> {
        let (rows, channels) = xs.dims2()?;
        if streams == 0 || !matches!(up,QMatMul::QTensor(w) if w.shape().dims2()?.1 == rank) {
            bail!("qwen4 CUDA: invalid residual rank")
        }
        let mut resident_output = None;
        let mut output = self.q8_pair(
            down,
            None,
            up,
            xs,
            streams,
            keep_mixed.then_some(&mut resident_output),
        )?;
        let width =
            if self.options.fused_residual && output.len() != xs.elem_count() + rows * streams {
                channels / streams
            } else {
                channels
            };
        let tail = output.split_off(rows * width);
        self.update(|s| {
            s.residual_projections += 2;
            s.fused_residual_batches += u64::from(width != channels);
            s.upload_bytes += xs.elem_count() as u64 * 4;
            s.download_bytes += (output.len() + tail.len()) as u64 * 4;
        });
        Ok((
            Tensor::from_vec(output, (rows, width), &Device::Cpu)?,
            Tensor::from_vec(tail, (rows, streams), &Device::Cpu)?,
            resident_output,
        ))
    }
}

#[test]
fn parallel_sparse_repair_matches_ordered_host_reference() -> Result<()> {
    let (hidden, streams, rows) = (2048, 4, 7);
    let width = hidden * streams;
    let norm: Vec<_> = (0..rows * width)
        .map(|i| ((i * 131 % 509) as f32 - 254.0) / 307.0)
        .collect();
    for count in [1, PARALLEL_REPAIR_MIN - 1, PARALLEL_REPAIR_MIN, 2048] {
        let mut records: Vec<_> = (0..count)
            .flat_map(|i| {
                let column = (i * 997) % (rows * hidden);
                [f32::from_bits(column as u32), -7.57584, 0.3, 45.0, -97.0]
            })
            .collect();
        let expected: Vec<_> = records
            .chunks_exact(streams + 1)
            .map(|record| {
                let i = record[0].to_bits() as usize;
                let base = (i / hidden) * width + i % hidden;
                let mut sum = 0f32;
                for j in 0..streams {
                    sum += norm[base + j * hidden] * ((-record[j + 1]).exp() + 1.0).recip();
                }
                (sum * (streams as f32).recip()).to_bits()
            })
            .collect();
        assert_eq!(
            repair_columns(&mut records, &norm, hidden, streams)?,
            count >= PARALLEL_REPAIR_MIN
        );
        assert!(records
            .chunks_exact(streams + 1)
            .map(|r| r[1].to_bits())
            .eq(expected));
        records[0] = f32::from_bits((rows * hidden) as u32);
        assert!(repair_columns(&mut records, &norm, hidden, streams).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_mixer_replays_midpoints_and_overflow() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let dev = gpu.device.as_cuda_device()?;
    let mut slot = None;
    let mut input = vec![0f32; 128];
    input[0] = 1.;
    let xs = Tensor::from_vec(input.clone(), (1, 128), &Device::Cpu)?;
    let x = dev.clone_htod(&input)?;
    // Windows expf and rounded double exp disagree at this gate.
    // Avoid constant folding the reference through double precision.
    let w = std::hint::black_box(-7.57584f32);
    for count in [1, 2, 1] {
        let mut gates = vec![0f32; 132];
        gates[..count].fill(w);
        gates[128..].copy_from_slice(&[1., 2., 3., 4.]);
        let out = dev.clone_htod(&gates)?;
        let mut resident = None;
        let got = gpu.mix_readback(&xs, 4, &x.as_view(), &out, &mut slot, Some(&mut resident))?;
        if count == 2 {
            assert_eq!(got, gates);
            assert!(resident.is_none());
        } else {
            assert_eq!(got.len(), 36);
            let resident = resident.ok_or_else(|| Error::msg("missing repaired device values"))?;
            assert_eq!(
                dev.clone_dtoh(&resident.slice(..32))?
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                got[..32].iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                got[0].to_bits(),
                (0.25 * ((-w).exp() + 1.).recip()).to_bits()
            );
            assert_eq!(&got[32..], &gates[128..]);
        }
    }
    assert!(gpu
        .mix_readback(&xs, 4, &x.as_view(), &x, &mut slot, None)
        .is_err());
    input[0] = f32::NAN;
    let invalid = Tensor::from_vec(input.clone(), (1, 128), &Device::Cpu)?;
    let bad = dev.clone_htod(&input)?;
    let gates = dev.alloc_zeros::<f32>(132)?;
    let mut resident = None;
    assert!(gpu
        .mix_readback(
            &invalid,
            4,
            &bad.as_view(),
            &gates,
            &mut slot,
            Some(&mut resident),
        )
        .is_err());
    assert!(resident.is_none());
    Ok(())
}
