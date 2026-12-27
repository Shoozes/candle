//! CPU arithmetic for the GGUF Gated DeltaNet path.

use crate::models::qwen4::{gguf_router::dot, layer_math::gguf_silu};
use candle::{DType, Device, Result, Tensor, D};
use rayon::prelude::*;

pub(super) fn rms_inverse(input: &Tensor, epsilon: f64) -> Result<Tensor> {
    let mean = input
        .sqr()?
        .to_dtype(DType::F64)?
        .mean_keepdim(D::Minus1)?
        .to_dtype(DType::F32)?;
    ((mean + epsilon)?.sqrt()?).recip()
}

// At the device readback boundary, normalize and gate independent heads
// directly. The publisher uses the host sigmoid, with one F32 rounding
// per operation and an ordered F64 mean of already-rounded squares.
#[cfg(feature = "cuda")]
pub(super) fn resident_gate(
    attention: &Tensor,
    z: &Tensor,
    weight: &Tensor,
    epsilon: f32,
) -> Result<Tensor> {
    use candle::{bail, CpuStorage, Storage};
    let (tokens, heads, width) = attention.dims3()?;
    if width == 0
        || heads == 0
        || tokens == 0
        || weight.elem_count() != width
        || z.dims() != [tokens, heads * width]
        || z.stride()[1] != 1
    {
        bail!("qwen4 CUDA: incompatible GDN output gate")
    }
    let mut result = attention.flatten_all()?.to_vec1::<f32>()?;
    let weights = weight.flatten_all()?.to_vec1::<f32>()?;
    let (storage, layout) = z.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
        bail!("qwen4 CUDA: expected F32 host sigmoid gates")
    };
    let stride = layout.stride()[0];
    let len = (tokens - 1)
        .checked_mul(stride)
        .and_then(|x| x.checked_add(heads * width))
        .and_then(|x| layout.start_offset().checked_add(x))
        .ok_or_else(super::shape_overflow)?;
    let Some(logits) = values.get(layout.start_offset()..len) else {
        bail!("qwen4 CUDA: truncated GDN gates")
    };
    if stride < heads * width {
        bail!("qwen4 CUDA: overlapping GDN gates")
    }
    let reciprocal = 1.0 / width as f64;
    result
        .par_chunks_exact_mut(width)
        // A single token has too little work to justify waking the pool.
        .with_min_len(heads.max(8))
        .enumerate()
        .for_each(|(i, row)| {
            let sum = row.iter().fold(0.0f64, |acc, x| acc + f64::from(x * x));
            let inv = ((sum * reciprocal) as f32 + epsilon).sqrt().recip();
            let start = (i / heads) * stride + (i % heads) * width;
            for ((v, s), z) in row.iter_mut().zip(&weights).zip(&logits[start..][..width]) {
                *v = ((*v * inv) * s) * ((-z).exp() + 1.0).recip();
            }
        });
    Tensor::from_vec(result, (tokens * heads, width), &Device::Cpu)
}

pub(super) fn shortconv(history: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (channels, _, width) = weight.dims3()?;
    let rows = history.to_vec2::<f32>()?;
    let taps = weight.squeeze(1)?.to_vec2::<f32>()?;
    let tokens = rows.len() - width + 1;
    let values: Vec<f32> = rows
        .windows(width)
        .flat_map(|window| {
            taps.iter().enumerate().map(move |(channel, coefficients)| {
                window
                    .iter()
                    .zip(coefficients)
                    .fold(0.0, |sum, (row, &tap)| row[channel].mul_add(tap, sum))
            })
        })
        .collect();
    gguf_silu(&Tensor::from_vec(values, (tokens, channels), &Device::Cpu)?)
}

pub(super) fn scan(
    state: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    beta: &Tensor,
    log_decay: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (tokens, heads, width) = value.dims3()?;
    let query = query.flatten_all()?.to_vec1::<f32>()?;
    let key = key.flatten_all()?.to_vec1::<f32>()?;
    let value = value.flatten_all()?.to_vec1::<f32>()?;
    let beta = beta.flatten_all()?.to_vec1::<f32>()?;
    let decay = log_decay.flatten_all()?.to_vec1::<f32>()?;
    let mut state = state.transpose(1, 2)?.flatten_all()?.to_vec1::<f32>()?;
    let mut output = vec![0.0; value.len()];
    let vector_width = width / 32 * 32;
    for (token, output) in output.chunks_exact_mut(heads * width).enumerate() {
        state
            .par_chunks_exact_mut(width * width)
            .zip(output.par_chunks_exact_mut(width))
            .enumerate()
            .for_each(|(head, (matrix, out))| {
                let index = token * heads + head;
                let range = index * width..(index + 1) * width;
                let q = &query[range.clone()];
                let k = &key[range.clone()];
                let v = &value[range];
                let decay = decay[index].exp();
                for ((row, output), &value) in matrix.chunks_exact_mut(width).zip(out).zip(v) {
                    // The reference keeps one contiguous key row per value channel.
                    for cell in row.iter_mut() {
                        *cell *= decay;
                    }
                    let delta = (value - dot(row, k)) * beta[index];
                    let (body, tail) = row.split_at_mut(vector_width);
                    let (key_body, key_tail) = k.split_at(vector_width);
                    for (cell, &key) in body.iter_mut().zip(key_body) {
                        *cell = key.mul_add(delta, *cell);
                    }
                    for (cell, &key) in tail.iter_mut().zip(key_tail) {
                        *cell += key * delta;
                    }
                    *output = dot(row, q);
                }
            });
    }
    let state = Tensor::from_vec(state, (heads, width, width), &Device::Cpu)?.transpose(1, 2)?;
    let output = Tensor::from_vec(output, (tokens, heads, width), &Device::Cpu)?;
    Ok((output, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn resident_scan_matches_cpu_and_preserves_input_state() -> Result<()> {
        use crate::models::qwen4::gguf_hybrid::Hybrid;
        let device = Device::new_cuda(0)?;
        let gpu = Hybrid::new(&device)?;
        for n in [1, 64] {
            let history = Tensor::from_vec(
                (0..(n + 3) * 256)
                    .map(|i| ((i * 173 % 163) as f32 - 81.) / 70.)
                    .collect(),
                (n + 3, 256),
                &Device::Cpu,
            )?;
            let taps = Tensor::from_vec(
                (0..1024)
                    .map(|i| ((i * 117 % 199) as f32 - 99.) / 53.)
                    .collect(),
                (256, 1, 4),
                &Device::Cpu,
            )?;
            let cpu = shortconv(&history, &taps)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cuda = gpu
                .shortconv(&history.to_device(&device)?, &taps.to_device(&device)?)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(cpu
                .iter()
                .map(|v| v.to_bits())
                .eq(cuda.iter().map(|v| v.to_bits())));
        }
        assert_eq!(gpu.snapshot().gdn_convolutions, 2);
        assert_eq!(gpu.snapshot().upload_bytes, 0);
        for width in [32, 64, 96, 128] {
            check_scan_width(&gpu, &device, width)?;
        }
        assert_eq!(gpu.snapshot().recurrent_scans, 16);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn check_scan_width(
        gpu: &crate::models::qwen4::gguf_hybrid::Hybrid,
        device: &Device,
        w: usize,
    ) -> Result<()> {
        let (n, h) = (5, 3);
        let data = |len: usize, seed: usize| {
            (0..len)
                .map(|i| ((i * seed % 251) as f32 - 125.) / 997.)
                .collect::<Vec<_>>()
        };
        let rows = |seed| Tensor::from_vec(data(n * h * w, seed), (n, h, w), &Device::Cpu);
        let (q, k, v) = (rows(19)?, rows(73)?, rows(39)?);
        let wide = Tensor::from_vec(data(n * (h * w + 17), 53), (n, h * w + 17), &Device::Cpu)?;
        let z = wide.narrow(1, 17, h * w)?;
        let norm = Tensor::from_vec(data(w, 41), w, &Device::Cpu)?;
        let a = v.reshape((n * h, w))?;
        let reference = a
            .broadcast_mul(&rms_inverse(&a, 1e-6f32 as f64)?)?
            .broadcast_mul(&norm)?
            .mul(&candle_nn::ops::sigmoid(&z.reshape((n * h, w))?)?)?;
        let native = resident_gate(&v, &z, &norm, 1e-6)?;
        assert_eq!(reference.dims(), native.dims());
        assert!(reference
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .eq(native
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)));
        let beta = Tensor::from_vec(data(n * h, 17), (n, h), &Device::Cpu)?;
        let decay = Tensor::from_vec(data(n * h, 31), (n, h), &Device::Cpu)?;
        let state = Tensor::from_vec(data(h * w * w, 13), (h, w, w), &Device::Cpu)?;
        let prev = state
            .transpose(1, 2)?
            .contiguous()?
            .to_device(device)?
            .transpose(1, 2)?;
        let bits = |x: &Tensor| -> Result<Vec<_>> {
            Ok(x.to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let (expected, final_state) = scan(&state, &q, &k, &v, &beta, &decay)?;
        let projected = wide.narrow(1, 3, 2 * w)?;
        let x = projected.reshape((n, 2, w))?;
        let eps = 1e-6f32;
        let inv = rms_inverse(&x, f64::from(eps / w as f32))?;
        let expected_heads = (x.broadcast_mul(&inv)? * f64::from((w as f32).sqrt().recip()))?
            .unsqueeze(1)?
            .broadcast_as((n, 2, 2, w))?
            .reshape((n, 4, w))?;
        let src = wide.to_device(device)?.narrow(1, 3, 2 * w)?;
        let heads = gpu.normalize_heads(&src, 2, 4, eps)?;
        assert_eq!(bits(&expected_heads)?, bits(&heads)?);
        assert!(gpu.normalize_heads(&src, 2, 3, eps).is_err());
        let (q, k, v) = (
            q.to_device(device)?,
            k.to_device(device)?,
            v.to_device(device)?,
        );
        let (output, next) = gpu.scan(&prev, &q, &k, &v, &beta, &decay)?;
        assert!(next.device().is_cuda());
        assert!(bits(&output)? == bits(&expected)?);
        assert!(bits(&next)? == bits(&final_state)?);
        let mut cache = prev.clone();
        for (start, len) in [(0, 3), (3, 1), (4, 1)] {
            let part = |x: &Tensor| x.narrow(0, start, len);
            let (output, next) = gpu.scan(
                &cache,
                &part(&q)?,
                &part(&k)?,
                &part(&v)?,
                &part(&beta)?,
                &part(&decay)?,
            )?;
            assert!(bits(&output)? == bits(&part(&expected)?)?);
            cache = next;
        }
        assert!(bits(&cache)? == bits(&final_state)?);
        assert!(bits(&prev)? == bits(&state)?);
        assert!(gpu.scan(&state, &q, &k, &v, &beta, &decay).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn resident_gdn_gate_projection_matches_ordered_reference() -> Result<()> {
        use crate::models::qwen4::{
            bf16_projection::Projection, gguf_hybrid::Hybrid, layer_math::resident_sigmoid,
        };
        use candle::cuda::{
            cudarc::driver::{LaunchConfig, PushKernelArg},
            kernels,
        };
        use candle::quantized::{GgmlDType, QTensor};
        let device = Device::new_cuda(0)?;
        let gpu = Hybrid::new(&device)?;
        let dev = device.as_cuda_device()?;
        let bits = |x: &Tensor| -> Result<Vec<u32>> {
            Ok(x.to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let data = |len: usize, seed: usize| {
            (0..len)
                .map(|i| ((i * seed % 509) as f32 - 254.0) / 997.0)
                .collect::<Vec<_>>()
        };
        for (heads, width) in [(8, 32), (4, 64), (8, 96), (2, 128), (32, 128)] {
            let tokens = 5;
            let features = heads * width;
            let eps = 1e-6f32;
            let scale = (width as f32).sqrt().recip();
            let reciprocal = 1.0 / width as f64;
            let norm = Tensor::from_vec(data(width, 41), width, &Device::Cpu)?;
            let wide = Tensor::from_vec(
                data(tokens * (features + 7), 73),
                (tokens, features + 7),
                &Device::Cpu,
            )?;
            let z = wide.narrow(1, 7, features)?;
            let gate = resident_sigmoid(&z)?;
            let shape = (tokens, heads, width);
            let raw = Tensor::from_vec(
                (0..tokens * features)
                    .map(|i| {
                        if i % 29 == 0 {
                            -0.0
                        } else {
                            ((i * 71 % 509) as f32 - 254.0) / 307.0
                                * 2.0f32.powi((i % 31) as i32 - 15)
                        }
                    })
                    .collect::<Vec<_>>(),
                shape,
                &Device::Cpu,
            )?;
            let reference = resident_gate(&(&raw * f64::from(scale))?, &z, &norm, eps)?;
            // Compare the actual gate kernel before quantization can hide a rounding error.
            let raw_values = raw.flatten_all()?.to_vec1::<f32>()?;
            let mut input = dev.clone_htod(&raw_values)?;
            let gate_gpu = dev.clone_htod(&gate.flatten_all()?.to_vec1::<f32>()?)?;
            let norm_gpu = dev.clone_htod(&norm.to_vec1::<f32>()?)?;
            let conv_bad = dev.alloc_zeros::<u32>(1)?;
            let mut status = dev.alloc_zeros::<u32>(1)?;
            let kernel = dev.get_or_load_func("qwen4_gdn_output_gate", &kernels::QWEN4)?;
            let (rows, w) = ((tokens * heads) as u32, width as u32);
            unsafe {
                kernel
                    .builder()
                    .arg(&mut input)
                    .arg(&gate_gpu)
                    .arg(&norm_gpu)
                    .arg(&conv_bad)
                    .arg(&rows)
                    .arg(&w)
                    .arg(&scale)
                    .arg(&eps)
                    .arg(&reciprocal)
                    .arg(&mut status)
                    .launch(LaunchConfig {
                        grid_dim: (rows.div_ceil(8), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(candle::Error::wrap)?;
            }
            assert_eq!(dev.clone_dtoh(&status)?, [0]);
            assert_eq!(
                dev.clone_dtoh(&input)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                bits(&reference)?,
                "width={width}, heads={heads}"
            );
            let weight = Tensor::from_vec(data(64 * features, 79), (64, features), &Device::Cpu)?;
            let mut projection = Projection::gguf(QTensor::quantize(&weight, GgmlDType::Q4K)?);
            projection.offload_dense(&gpu)?;
            let Projection::CudaDense(projection) = projection else {
                panic!("expected packed GDN output")
            };
            if (heads, width) == (8, 32) {
                // The total length is divisible by 96 but each 256-wide token
                // is not. Such a head would mix adjacent token rows.
                let bad_gate = Tensor::zeros((3, 256), DType::F32, &Device::Cpu)?;
                let bad_norm = Tensor::ones(96, DType::F32, &Device::Cpu)?;
                let bad_context = dev.alloc_zeros::<f32>(3 * 256)?;
                assert!(projection
                    .forward_gdn_context(bad_context, &bad_gate, &bad_norm, 96, eps, &conv_bad)
                    .is_err());
            }
            let rows_cpu =
                |seed| Tensor::from_vec(data(tokens * features, seed), shape, &Device::Cpu);
            let (q, k, v) = (rows_cpu(19)?, rows_cpu(31)?, rows_cpu(39)?);
            let beta = Tensor::from_vec(data(tokens * heads, 17), (tokens, heads), &Device::Cpu)?;
            let decay = Tensor::from_vec(data(tokens * heads, 37), (tokens, heads), &Device::Cpu)?;
            let original = Tensor::from_vec(
                data(heads * width * width, 13),
                (heads, width, width),
                &Device::Cpu,
            )?;
            let initial = original
                .transpose(1, 2)?
                .contiguous()?
                .to_device(&device)?
                .transpose(1, 2)?;
            let (full_cpu, next_cpu) = scan(&original, &q, &k, &v, &beta, &decay)?;
            let scaled = (&full_cpu * f64::from(scale))?;
            let expected = projection
                .forward(&resident_gate(&scaled, &z, &norm, eps)?.reshape((tokens, features))?)?;
            let (q, k, v) = (
                q.to_device(&device)?,
                k.to_device(&device)?,
                v.to_device(&device)?,
            );
            let taps = Tensor::from_vec(data(4 * 256, 51), (256, 1, 4), &Device::Cpu)?
                .to_device(&device)?;
            let history = Tensor::from_vec(
                data((tokens + 3) * 256, 43),
                (tokens + 3, 256),
                &Device::Cpu,
            )?
            .to_device(&device)?;
            let before = gpu.snapshot();
            let _ = gpu.shortconv(&history, &taps)?;
            let (host, host_next) = gpu.scan(&initial, &q, &k, &v, &beta, &decay)?;
            let trace = projection.forward(
                &resident_gate(&(&host * f64::from(scale))?, &z, &norm, eps)?
                    .reshape((tokens, features))?,
            )?;
            let trace_stats = gpu.snapshot();
            let (_, bad) = gpu.shortconv_device(&history, &taps)?;
            let (context, next) = gpu.scan_device(&initial, &q, &k, &v, &beta, &decay)?;
            let got = projection.forward_gdn_context(context, &gate, &norm, width, eps, &bad)?;
            let direct_stats = gpu.snapshot();
            assert_eq!(bits(&trace)?, bits(&expected)?);
            assert_eq!(bits(&got)?, bits(&expected)?);
            assert_eq!(bits(&host_next)?, bits(&next_cpu)?);
            assert_eq!(bits(&next)?, bits(&next_cpu)?);
            assert_eq!(
                trace_stats.download_bytes
                    - before.download_bytes
                    - (direct_stats.download_bytes - trace_stats.download_bytes),
                (tokens * features * 4) as u64
            );
            assert_eq!(
                direct_stats.upload_bytes
                    - trace_stats.upload_bytes
                    - (trace_stats.upload_bytes - before.upload_bytes),
                (width * 4) as u64
            );
            assert_eq!(
                direct_stats.gdn_resident_output_batches - trace_stats.gdn_resident_output_batches,
                1
            );
            assert_eq!(
                direct_stats.gdn_status_merged_batches - trace_stats.gdn_status_merged_batches,
                1
            );
            let mut split = initial.clone();
            for (start, n) in [(0, 3), (3, 1), (4, 1)] {
                let take = |x: &Tensor| x.narrow(0, start, n);
                let (context, next_state) = gpu.scan_device(
                    &split,
                    &take(&q)?,
                    &take(&k)?,
                    &take(&v)?,
                    &take(&beta)?,
                    &take(&decay)?,
                )?;
                let got = projection.forward_gdn_context(
                    context,
                    &take(&gate)?,
                    &norm,
                    width,
                    eps,
                    &conv_bad,
                )?;
                assert_eq!(bits(&got)?, bits(&take(&expected)?)?);
                split = next_state;
            }
            assert_eq!(bits(&split)?, bits(&next_cpu)?);
            assert_eq!(bits(&initial)?, bits(&original)?);
            // A bad convolution must fail even when the scan and gate are finite.
            let bad = dev.clone_htod(&[1u32])?;
            let context = dev.clone_htod(&raw_values)?;
            assert!(projection
                .forward_gdn_context(context, &gate, &norm, width, eps, &bad)
                .is_err());
            let mut invalid = raw_values.clone();
            invalid[17] = f32::NAN;
            assert!(projection
                .forward_gdn_context(
                    dev.clone_htod(&invalid)?,
                    &gate,
                    &norm,
                    width,
                    eps,
                    &conv_bad
                )
                .is_err());
            let got = projection.forward_gdn_context(
                dev.clone_htod(&raw_values)?,
                &gate,
                &norm,
                width,
                eps,
                &conv_bad,
            )?;
            let expected = projection.forward(&reference.reshape((tokens, features))?)?;
            assert_eq!(bits(&got)?, bits(&expected)?);
        }
        Ok(())
    }

    #[test]
    fn gguf_gdn_recurrence_matches_pinned_scan_and_split_state() -> Result<()> {
        // ggml_gated_delta_net_ext at 59b71652, with two heads and asymmetric state.
        let expected_output = [
            0x3cc0_ce00,
            0x3c8e_1600,
            0x3c36_bc00,
            0xbc18_b400,
            0x3c48_9000,
            0x3c74_7000,
            0x3d29_9400,
            0x3d34_8c00,
            0x3afd_459c,
            0x3b5c_2259,
            0x3b9c_d0f4,
            0xbb24_f20f,
            0xbc63_8388,
            0xbca7_9f7c,
            0x3795_3000,
            0xbcb7_b86c,
            0xba97_4338,
            0xba78_c2c8,
            0xba42_ff10,
            0x3abd_b040,
            0xbced_fb46,
            0xbd0f_b6fe,
            0xbd21_6782,
            0xbd93_cccf,
        ];
        let expected_state = [
            0x3cde_c11d,
            0xbd5d_d184,
            0xbe0a_c0e6,
            0x3d93_b0a3,
            0xbc8b_db7c,
            0xbaa2_71f0,
            0x3c6f_1a7a,
            0xbcbf_e50e,
            0xbd7b_3c0b,
            0x3d53_aa66,
            0x3e28_a436,
            0xbdf3_a32a,
            0x3cf0_f440,
            0xbc55_984a,
            0xbd63_4644,
            0x3d5d_4c42,
            0x3d64_e0c0,
            0x3e22_5023,
            0x3d43_57a0,
            0x3d7c_0b8d,
            0x3e11_46d0,
            0x3d29_915c,
            0x3e72_9577,
            0x3ec7_2c3b,
            0x3e69_d770,
            0x3e69_0de7,
            0x3e4b_4118,
            0x3e71_7876,
            0x3e59_e610,
            0x3ec9_9f8d,
            0x3e50_25a6,
            0x3e52_1009,
        ];
        let tokens = 3;
        let heads = 2;
        let width = 4;
        let input = |row: fn(i32) -> f32| {
            Tensor::from_iter((0..24).map(row), &Device::Cpu)?.reshape((tokens, heads, width))
        };
        // ggml scales q's dot product by 1/sqrt(width). Candle scales q before the scan.
        let query = input(|i| (i % 7 - 3) as f32 / 16.0)?;
        let key = input(|i| (i * 3 % 11 - 5) as f32 / 16.0)?;
        let value = input(|i| (i * 5 % 13 - 6) as f32 / 8.0)?;
        let beta = Tensor::from_iter((1..=6).map(|i| i as f32 / 8.0), &Device::Cpu)?
            .reshape((tokens, heads))?;
        let decay = Tensor::new(&[[-std::f32::consts::LN_2, 0.0]; 3], &Device::Cpu)?;
        // ggml's contiguous state stores one key row per value channel.
        let initial = Tensor::from_iter((0..32).map(|i| (i - 11) as f32 / 64.0), &Device::Cpu)?
            .reshape((heads, width, width))?
            .transpose(1, 2)?;
        let bit_row = |tensor: &Tensor| -> Result<Vec<u32>> {
            Ok(tensor
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };

        let (output, state) = scan(&initial, &query, &key, &value, &beta, &decay)?;
        assert_eq!(bit_row(&output)?, expected_output);
        assert_eq!(bit_row(&state.transpose(1, 2)?)?, expected_state);

        let split_scan = |state: &Tensor, start, len| {
            scan(
                state,
                &query.narrow(0, start, len)?,
                &key.narrow(0, start, len)?,
                &value.narrow(0, start, len)?,
                &beta.narrow(0, start, len)?,
                &decay.narrow(0, start, len)?,
            )
        };
        let (first, state) = split_scan(&initial, 0, 2)?;
        let (last, state) = split_scan(&state, 2, 1)?;
        assert_eq!(bit_row(&Tensor::cat(&[first, last], 0)?)?, expected_output);
        assert_eq!(bit_row(&state.transpose(1, 2)?)?, expected_state);
        Ok(())
    }

    fn assert_ggml_bits(tensor: &Tensor, expected: &str, label: &str) -> Result<()> {
        let mut digest = Sha256::new();
        for value in tensor.flatten_all()?.to_vec1::<f32>()? {
            digest.update(value.to_le_bytes());
        }
        assert_eq!(format!("{:x}", digest.finalize()), expected, "{label}");
        Ok(())
    }

    fn vector_scan_parity(
        width: usize,
        output: &str,
        state: &str,
        split_states: [&str; 2],
    ) -> Result<()> {
        const HEADS: usize = 2;
        const TOKENS: usize = 3;
        let cpu = &Device::Cpu;
        let input = |row: fn(usize, usize) -> f32| {
            Tensor::from_iter((0..TOKENS * HEADS * width).map(|i| row(i, width)), cpu)?
                .reshape((TOKENS, HEADS, width))
        };
        // Powers of two for the tail query and initial tail state isolate the
        // rank-one update from any difference in rounding the scalar dot.
        let q = input(|i, w| {
            if i % w == 32 {
                if (i / w).is_multiple_of(HEADS) {
                    0.5
                } else {
                    -0.25
                }
            } else {
                (((i * 17 + 11) % 83) as f32 - 41.) / 109.
            }
        })?;
        let k = input(|i, w| {
            if i % w != 32 {
                (((i * 37 + 13) % 97) as f32 - 48.) / 127.
            } else if i < w {
                175. / 256.
            } else if i < 2 * w {
                -125. / 256.
            } else {
                0.
            }
        })?;
        let v = input(|i, _| (((i * 47 + 3) % 113) as f32 - 56.) / 79.)?;
        let beta = Tensor::from_iter((0..TOKENS * HEADS).map(|i| (2 * i + 3) as f32 / 29.), cpu)?
            .reshape((TOKENS, HEADS))?;
        let decay = Tensor::from_iter(
            (0..TOKENS * HEADS).map(|i| {
                if i % 3 == 1 {
                    -std::f32::consts::LN_2
                } else {
                    0.
                }
            }),
            cpu,
        )?
        .reshape((TOKENS, HEADS))?;
        let initial = Tensor::from_iter(
            (0..HEADS * width * width).map(|i| {
                if i % width != 32 {
                    (((i * 53 + 7) % 127) as f32 - 63.) / 251.
                } else if (i / width).is_multiple_of(2) {
                    0.125
                } else {
                    -0.25
                }
            }),
            cpu,
        )?
        .reshape((HEADS, width, width))?
        .transpose(1, 2)?;
        let scale = f64::from((width as f32).sqrt().recip());
        let run = |initial: &Tensor, start, len| {
            scan(
                initial,
                &q.narrow(0, start, len)?,
                &k.narrow(0, start, len)?,
                &v.narrow(0, start, len)?,
                &beta.narrow(0, start, len)?,
                &decay.narrow(0, start, len)?,
            )
        };
        let (full_output, full_state) = run(&initial, 0, TOKENS)?;
        assert_ggml_bits(&full_state.transpose(1, 2)?, state, "full final state")?;
        // Apply the scale after dot reduction, as the GGUF caller does.
        assert_ggml_bits(&(full_output * scale)?, output, "full output")?;

        for (first, intermediate) in (1..TOKENS).zip(split_states) {
            let (prefix, cached) = run(&initial, 0, first)?;
            assert_ggml_bits(
                &cached.transpose(1, 2)?,
                intermediate,
                &format!("state after {first}"),
            )?;
            let (suffix, end) = run(&cached, first, TOKENS - first)?;
            assert_ggml_bits(&end.transpose(1, 2)?, state, "split final state")?;
            assert_ggml_bits(
                &(Tensor::cat(&[prefix, suffix], 0)? * scale)?,
                output,
                "split output",
            )?;
        }
        Ok(())
    }

    // SHA-256 of all little-endian F32 output and state bits from
    // ggml_gated_delta_net_ext at 59b716523f1ba73be12a9f0f51eb4c072b7fa523 (AVX2).
    #[test]
    fn gguf_gdn_width32_matches_pinned_vector_scan() -> Result<()> {
        vector_scan_parity(
            32,
            "b80d6238f1cc03513df64299b201450fee052c98f5a674d0113639558549ebe7",
            "c46510ed773b89352e7e9821dfced2618cd0e7b6969b8999a98f75ea43eadbc2",
            [
                "7cceb32a450f0f41f3f633fbaae7af3d979ee55d74521ea1e341e3fa570c8da9",
                "ff86628b317803a920cb2b6a110581186fc76bdd4a8b1af8dd6771cdb0ec1fa9",
            ],
        )
    }

    #[test]
    fn gguf_gdn_width33_matches_pinned_vector_and_tail_scan() -> Result<()> {
        vector_scan_parity(
            33,
            "d67617443765dadfd356d8873b16caa8c8671d329a2f0cbc451355d0ca54ed01",
            "f7c89c1151f50e260b0f882c6209aacad590fd4495eec760ce5b26441fc06697",
            [
                "8f6b22f3f41e6d584a71640dd81a327bb905c3bebc7379228876fe8c6021dd09",
                "06dab89bae2f220f27e6d9d40c9e10b2594f29eff670512bc4321669fee31b54",
            ],
        )
    }
}
