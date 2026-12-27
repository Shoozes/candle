//! CUDA Q8 projections with host sigmoid by default and optional device mixing.

use super::{divide, sigmoid, GatedResidual, GroupedRmsNorm, MixedResidual, Projection};
use candle::{bail, CpuStorage, Device, Error, Layout, Result, Storage, Tensor};
use rayon::prelude::*;

fn slice<'a>(storage: &'a Storage, layout: &Layout) -> Result<&'a [f32]> {
    if let (Storage::Cpu(CpuStorage::F32(values)), Some((start, end))) =
        (storage, layout.contiguous_offsets())
    {
        if let Some(data) = values.get(start..end) {
            return Ok(data);
        }
    }
    bail!("qwen4 CUDA: expected compact F32 mixer input")
}

impl GroupedRmsNorm {
    pub(in crate::models::qwen4) fn forward_resident_cpu(&self, input: &Tensor) -> Result<Tensor> {
        let g = self.geometry;
        if !self.gguf_reduction
            || g.dtype != candle::DType::F32
            || !g.hidden.is_power_of_two()
            || input.track_op()
            || self.scale_f32.track_op()
        {
            return self.forward(input);
        }
        let rows = input.dim(0)?;
        g.check(input, &[rows, g.channels], "resident grouped norm input")?;
        self.normalize_direct(input)
    }

    fn normalize_direct(&self, residual: &Tensor) -> Result<Tensor> {
        let g = self.geometry;
        let dense = residual.contiguous()?;
        let (storage, layout) = dense.storage_and_layout();
        let source = slice(&storage, layout)?;
        let (weights, layout) = self.scale_f32.storage_and_layout();
        let scale = slice(&weights, layout)?;
        let mut out = vec![0.0f32; source.len()];
        let epsilon = self.epsilon as f32;
        let inverse_width = 1.0 / g.hidden as f64;
        // Keep short decode heads together. Prefill still divides into
        // independent whole rows, with at least 16 KiB of input per task.
        let rows_per_task = 4096usize.div_ceil(g.channels).max(4);
        // Preserve square in F32, ordered F64 mean, F32 inverse RMS.
        out.par_chunks_exact_mut(g.channels)
            .with_min_len(rows_per_task)
            .zip(source.par_chunks_exact(g.channels))
            .for_each(|(dst, row)| {
                for ((dst, row), scale) in dst
                    .chunks_exact_mut(g.hidden)
                    .zip(row.chunks_exact(g.hidden))
                    .zip(scale.chunks_exact(g.hidden))
                {
                    let sum = row.iter().fold(0.0f64, |s, x| s + f64::from(x * x));
                    let inv = ((sum * inverse_width) as f32 + epsilon).sqrt().recip();
                    for ((y, x), s) in dst.iter_mut().zip(row).zip(scale) {
                        *y = (x * inv) * s;
                    }
                }
            });
        Tensor::from_vec(out, residual.shape(), &Device::Cpu)
    }
}

impl GatedResidual {
    fn normalized(&self, residual: &Tensor) -> Result<Tensor> {
        self.norm.normalize_direct(residual)
    }

    pub(super) fn mix_resident(
        &self,
        residual: &Tensor,
        rank: usize,
        keep_mixed: bool,
    ) -> Result<MixedResidual> {
        let g = self.norm.geometry;
        let rows = residual.dim(0)?;
        g.check(residual, &[rows, g.channels], "residual input")?;
        let normalized = self.normalized(residual)?;

        let (Projection::CudaResidual(down, gpu), Projection::CudaResidual(up, other)) =
            (&self.down, &self.up)
        else {
            bail!("qwen4 CUDA: missing residual pair")
        };
        if !std::sync::Arc::ptr_eq(gpu, other) {
            bail!("qwen4 CUDA: residual pair spans devices")
        }
        let (gate, tail, resident_input) =
            gpu.residual_pair(down, up, &normalized, rank, g.streams, keep_mixed)?;
        let injection = (sigmoid(&divide(&tail, g.streams as f64)?)? * 2.0)?;
        let mixed = if gpu.options.fused_residual && gate.dims() == [rows, g.hidden] {
            g.check(&gate, &[rows, g.hidden], "mixed residual")?;
            gate
        } else {
            g.check(&gate, &[rows, g.channels], "residual gates")?;
            let (x_storage, x_layout) = normalized.storage_and_layout();
            let (gate_storage, gate_layout) = gate.storage_and_layout();
            let normalized = slice(&x_storage, x_layout)?;
            let gates = slice(&gate_storage, gate_layout)?;
            let mut mixed = vec![
                0.0f32;
                rows.checked_mul(g.hidden).ok_or_else(|| Error::msg(
                    "qwen4 CUDA: residual shape overflow"
                ))?
            ];
            let inv = (g.streams as f32).recip();
            mixed
                .par_chunks_exact_mut(g.hidden)
                .with_min_len(4)
                .zip(normalized.par_chunks_exact(g.channels))
                .zip(gates.par_chunks_exact(g.channels))
                .for_each(|((out, x), logits)| {
                    for (stream, weights) in
                        x.chunks_exact(g.hidden).zip(logits.chunks_exact(g.hidden))
                    {
                        for ((y, v), w) in out.iter_mut().zip(stream).zip(weights) {
                            *y += v * ((-w).exp() + 1.0).recip();
                        }
                    }
                    for v in out {
                        *v *= inv;
                    }
                });
            Tensor::from_vec(mixed, (rows, g.hidden), &Device::Cpu)?
        };
        Ok(MixedResidual {
            mixed,
            residual: residual.clone(),
            injection: Some(injection),
            geometry: g,
            resident: true,
            resident_input,
        })
    }
}

impl MixedResidual {
    // Avoid materializing a second streams-by-hidden tensor on every
    // readback. The multiplication still rounds before the addition.
    pub(super) fn combine_resident(&self, output: &Tensor, injection: &Tensor) -> Result<Tensor> {
        let g = self.geometry;
        let residual = self.residual.contiguous()?;
        let output = output.contiguous()?;
        let (r, rl) = residual.storage_and_layout();
        let (o, ol) = output.storage_and_layout();
        let (i, il) = injection.storage_and_layout();
        let source = slice(&r, rl)?;
        let block = slice(&o, ol)?;
        let weights = slice(&i, il)?;
        let rows = residual.dim(0)?;
        if injection.dims() != [rows, g.streams] {
            bail!("qwen4 CUDA: incompatible injection weights")
        }
        let mut out = vec![0f32; source.len()];
        out.par_chunks_exact_mut(g.channels)
            .with_min_len(4)
            .zip(source.par_chunks_exact(g.channels))
            .zip(block.par_chunks_exact(g.hidden))
            .zip(weights.par_chunks_exact(g.streams))
            .for_each(|(((dst, src), row), gates)| {
                for ((y, x), a) in dst
                    .chunks_exact_mut(g.hidden)
                    .zip(src.chunks_exact(g.hidden))
                    .zip(gates)
                {
                    for ((out, v), delta) in y.iter_mut().zip(x).zip(row) {
                        *out = *v + *delta * *a;
                    }
                }
            });
        Tensor::from_vec(out, residual.shape(), &Device::Cpu)
    }
}

#[test]
#[ignore = "requires CUDA-enabled Qwen4 normalization"]
fn resident_grouped_norm_matches_generic() -> Result<()> {
    use super::Geometry;
    for (streams, width) in [(1, 32), (1, 128), (1, 256), (4, 2048)] {
        let g = Geometry::new(streams, width, candle::DType::F32)?;
        let scale: Vec<_> = (0..g.channels)
            .map(|i| ((i % 53) as f32 - 11.) / 29.)
            .collect();
        let norm = GroupedRmsNorm::from_gguf_scale(
            g,
            Tensor::from_vec(scale, g.channels, &Device::Cpu)?,
            1e-6,
        )?;
        for rows in [1, 7, 16, 64] {
            let values: Vec<_> = (0..rows * (g.channels + 1))
                .map(|i| {
                    (((i * 117 + 19) % 509) as f32 - 254.) / 307.
                        * 2.0f32.powi((i % 21) as i32 - 10)
                })
                .collect();
            let input = Tensor::from_vec(values, (rows, g.channels + 1), &Device::Cpu)?
                .narrow(1, 1, g.channels)?;
            let expected = norm.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
            let actual = norm
                .forward_resident_cpu(&input)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{rows}x{streams}x{width}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_mixer_matches_gguf_and_scoped_budget() -> Result<()> {
    check_mixer(false)?;
    check_mixer(true)
}

#[cfg(test)]
fn check_mixer(fused: bool) -> Result<()> {
    use super::{Geometry, GroupedRmsNorm, Projection};
    use crate::models::qwen4::gguf_hybrid::Hybrid;
    use candle::{
        quantized::{GgmlDType, QTensor},
        DType,
    };
    let gpu = Hybrid::with_options(
        &Device::new_cuda(0)?,
        crate::models::qwen4::gguf_hybrid::ResidentOptions {
            fused_residual: fused,
            ..Default::default()
        },
    )?;
    assert!(gpu.check_upload(usize::MAX).is_err());
    let g = Geometry::new(4, 2048, DType::F32)?;
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * seed % 509) as f32 - 254.) / 307.)
            .collect::<Vec<_>>()
    };
    let make = |a, b, seed| -> Result<Projection> {
        let w = Tensor::from_vec(values(a * b, seed), (a, b), &Device::Cpu)?;
        Ok(Projection::gguf(QTensor::quantize(&w, GgmlDType::Q8_0)?))
    };
    let norm = GroupedRmsNorm::from_gguf_scale(
        g,
        Tensor::from_vec(values(g.channels, 131), g.channels, &Device::Cpu)?,
        1e-6,
    )?;
    let down = make(260, g.channels, 143)?;
    let up = make(g.channels, 256, 91)?;
    let cpu = GatedResidual::from_gguf(norm.clone(), down.clone(), up.clone(), 256);
    let mut resident = GatedResidual::from_gguf(norm, down, up, 256);
    resident.offload(&gpu)?;
    let bits = |t: &Tensor| -> Result<Vec<_>> {
        Ok(t.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    // Include a multi-row long dot, fallback, full tiles, and a
    // one-token decode from the high-water workspace.
    for n in [1, 4, 5, 64, 7, 64, 1] {
        let x = Tensor::from_vec(
            values(n * (g.channels + 1), 127),
            (n, g.channels + 1),
            &Device::Cpu,
        )?
        .narrow(1, 1, g.channels)?;
        assert!(bits(&cpu.norm.forward(&x)?)? == bits(&resident.normalized(&x)?)?);
        let a = cpu.mix(&x)?;
        let b = resident.mix(&x)?;
        let lhs = bits(&a.mixed)?;
        let rhs = bits(&b.mixed)?;
        let mismatches = lhs.iter().zip(&rhs).filter(|(x, y)| x != y).count();
        assert_eq!(mismatches, 0, "mixed rows={n}");
        assert_eq!(
            bits(a.injection_weights().unwrap())?,
            bits(b.injection_weights().unwrap())?,
            "rows={n}"
        );
        assert!(bits(&a.combine(&a.mixed)?)? == bits(&b.combine(&b.mixed)?)?);
    }
    let counts = gpu.snapshot();
    assert_eq!(counts.residual_projections, 14);
    assert_eq!(counts.fused_residual_batches, if fused { 4 } else { 0 });
    assert_eq!(
        counts.upload_bytes - counts.resident_packed_bytes as u64,
        146 * g.channels as u64 * 4
    );
    assert_eq!(
        counts.download_bytes,
        if fused {
            let payload = 140 * (g.hidden / 32) * (g.streams + 1) + 4;
            (6 * g.channels + 140 * g.hidden + 146 * g.streams + payload) as u64 * 4
        } else {
            146 * (g.channels + g.streams) as u64 * 4
        }
    );
    // After the existing counter witness, check that the corrected device
    // activation is bit-identical to the host across prefill and decode.
    for n in [8, 7, 1, 64, 1] {
        let x = Tensor::from_vec(values(n * g.channels, 113), (n, g.channels), &Device::Cpu)?;
        let expected = cpu.mix(&x)?;
        let mut actual = resident.mix_for_resident_consumer(&x)?;
        assert_eq!(bits(&actual.mixed)?, bits(&expected.mixed)?);
        if fused && n > 4 {
            let device = actual
                .resident_input()
                .ok_or_else(|| Error::msg("missing retained mix"))?;
            let uploaded = gpu
                .device
                .as_cuda_device()?
                .clone_dtoh(&device.slice(..n * g.hidden))?;
            assert_eq!(
                uploaded.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                bits(&expected.mixed)?
            );
            let device = actual
                .take_resident_input()
                .ok_or_else(|| Error::msg("missing borrowed mix"))?;
            gpu.recycle_mixed(device)?;
        } else {
            assert!(actual.resident_input().is_none());
        }
    }
    Ok(())
}
