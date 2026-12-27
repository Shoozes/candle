use super::*;

#[test]
#[ignore = "requires a CUDA device"]
fn gpu_route_topk_matches_ggml_weights_ties_and_errors() -> Result<()> {
    use crate::models::qwen4::moe::Router;
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let dev = gpu.device.as_cuda_device()?;
    let width = 64;
    let mut logits = None;
    for (count, experts, k) in [(65, 256, 8), (3, 40, 37), (1, 8, 8)] {
        let mut values: Vec<_> = (0..experts * width)
            .map(|i| ((i * 37 % 337) as f32 - 168.) / 137.)
            .collect();
        // After rounding to a probability, IDs 0 and 1 tie even though
        // logit 1 is larger. Include an underflow and a tied cutoff.
        for (id, row) in values.chunks_exact_mut(width).enumerate() {
            row[0] = match id {
                0 => 0.,
                1 => 1e-12,
                2 => -150.,
                _ => -1.,
            }
        }
        let weights = Tensor::from_vec(values, (experts, width), &Device::Cpu)?;
        let router = Router::new(&weights, k, true)?;
        let dense = dense::Dense::router(&gpu, &weights)?;
        let mut x: Vec<_> = (0..width * count)
            .map(|i| ((i * 73 % 251) as f32 - 125.) / 131.)
            .collect();
        x[..width].fill(0.);
        if count > 1 {
            x[width..2 * width].fill(0.);
            x[width] = 1.;
        }
        let expected =
            router.forward_gguf(&Tensor::from_slice(&x, (count, width), &Device::Cpu)?)?;
        let mut ids = dev.alloc_zeros::<u32>(count * k)?;
        let mut weights = dev.alloc_zeros::<f32>(count * k)?;
        let mut run =
            |x: &[f32], n: usize, ids: &mut CudaSlice<u32>, weights: &mut CudaSlice<f32>| {
                dense.select(
                    &dev.clone_htod(x)?.as_view(),
                    (count, n, k),
                    &mut logits,
                    &mut ids.as_view_mut(),
                    &mut weights.as_view_mut(),
                )
            };
        run(&x, experts, &mut ids, &mut weights)?;
        let actual = dev.clone_dtoh(&ids)?;
        assert_eq!(actual, expected.expert_ids.flatten_all()?.to_vec1::<u32>()?);
        assert_eq!(
            dev.clone_dtoh(&weights)?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            bits(&expected.weights)?
        );
        if count > 1 {
            assert_eq!(&actual[k..k + 2], &[0, 1]);
        }
        assert!(run(&x, experts - 1, &mut ids, &mut weights).is_err());
        x[0] = f32::INFINITY;
        run(&x, experts, &mut ids, &mut weights)?;
        assert!(dev.clone_dtoh(&ids)?[..k].iter().all(|&id| id == 0));
        assert!(dev.clone_dtoh(&weights)?[..k].iter().all(|v| v.is_nan()));
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_ple_shares_bf16_input_across_keys_and_values() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let width = 2048;
    let matrix = |rows: usize, seed: usize| -> Result<Projection> {
        let w = (0..rows * width)
            .map(|i| ((i * seed % 181) as f32 - 90.) / 117.)
            .collect();
        let weights = Tensor::from_vec(w, (rows, width), &Device::Cpu)?;
        Ok(Projection::GgufBf16(weights.to_dtype(DType::BF16)?))
    };
    let key = matrix(8192, 47)?;
    let value = matrix(2048, 73)?;
    let place = |mut projection: Projection| -> Result<_> {
        projection.offload_dense(&gpu)?;
        let Projection::CudaDense(dense) = projection else {
            bail!("expected a dense PLE projection")
        };
        Ok(dense)
    };
    let k = place(key.clone())?;
    let v = place(value.clone())?;
    let before = gpu.snapshot();
    assert_eq!(before.resident_packed_bytes, 0);
    assert_eq!(before.resident_scalar_bytes, (8192 + 2048) * width * 2);
    assert_eq!(before.resident_dense_bytes, before.resident_scalar_bytes);
    let mut data: Vec<_> = (0..10 * (width + 1))
        .map(|i| ((i * 53 % 251) as f32 - 125.) / 131.)
        .collect();
    data[1..=width].fill(0.);
    data[width + 2..width + 10].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
    let input = Tensor::from_vec(data, (10, width + 1), &Device::Cpu)?.narrow(1, 1, width)?;
    // Strided and sliced inputs, then decode and a second prefill with
    // the same scratch buffers. The value view starts after the keys.
    let compact = input.contiguous()?;
    for x in [
        input.narrow(0, 0, 8)?,
        compact.narrow(0, 1, 7)?,
        compact.narrow(0, 9, 1)?,
        input.narrow(0, 0, 8)?,
    ] {
        let (keys, values) = k.ple_pair(&v, &x)?;
        let dense = x.force_contiguous()?;
        assert_eq!(bits(&keys)?, bits(&key.forward(&dense)?)?);
        assert_eq!(bits(&values)?, bits(&value.forward(&dense)?)?);
    }
    let after = gpu.snapshot();
    assert_eq!(after.ple_projection_batches, 4);
    assert_eq!(after.ple_embedding_upload_bytes, 24 * width as u64 * 4);
    assert_eq!(
        after.upload_bytes - before.upload_bytes,
        after.ple_embedding_upload_bytes
    );
    assert_eq!(after.download_bytes, 24 * (8192 + 2048) * 4);
    assert_eq!(after.dense_projections, 8);
    assert_eq!(after.shared_projections, 0);
    let bad = Tensor::full(f32::INFINITY, (1, width), &Device::Cpu)?;
    assert!(k.ple_pair(&v, &bad).is_err());
    assert!(v.ple_pair(&k, &compact).is_err());
    assert!(k.ple_pair(&v, &compact.narrow(1, 0, width - 1)?).is_err());
    assert_eq!(gpu.snapshot(), after);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_projections_match_cpu_at_mixed_precision() -> Result<()> {
    use candle::quantized::ggml_file::qtensor_from_ggml;
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let tiled_gpu = Hybrid::with_options(
        &gpu.device,
        ResidentOptions {
            gpu_routing: true,
            batched_iq: true,
            ..Default::default()
        },
    )?;
    let width = 2048;
    let weights = Tensor::from_vec(
        (0..width * 35)
            .map(|i| ((i * 47 % 181) as f32 - 90.) / 117.)
            .collect(),
        (35, width),
        &Device::Cpu,
    )?;
    let mut x: Vec<_> = (0..width * 3)
        .map(|i| ((i * 73 % 251) as f32 - 125.) / 131.)
        .collect();
    x[..width].fill(0.);
    x[width..width + 8].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
    let inputs = Tensor::from_vec(x, (3, width), &Device::Cpu)?;
    let compare = |cpu: &Tensor, cuda: &Tensor, name: &str| -> Result<()> {
        assert_eq!(cpu.dims(), cuda.dims());
        let expected = cpu.flatten_all()?.to_vec1::<f32>()?;
        for (i, (a, b)) in expected
            .into_iter()
            .zip(cuda.flatten_all()?.to_vec1::<f32>()?)
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "{name} row {i}: {a} vs {b}");
        }
        Ok(())
    };
    for dtype in [
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Iq4Xs,
        GgmlDType::BF16,
    ] {
        let mut p = match dtype {
            GgmlDType::BF16 => Projection::GgufBf16(weights.to_dtype(DType::BF16)?),
            GgmlDType::Iq4Xs => {
                let mut bytes = vec![0; 35 * 8 * 136];
                for (i, block) in bytes.chunks_exact_mut(136).enumerate() {
                    block[..2].copy_from_slice(
                        &half::f16::from_f32((i as f32 - 140.) / 117.).to_le_bytes(),
                    );
                    for (j, b) in block[2..].iter_mut().enumerate() {
                        *b = (i * 151 + j * 43) as u8;
                    }
                }
                Projection::gguf(qtensor_from_ggml(
                    dtype,
                    &bytes,
                    vec![35, width],
                    &Device::Cpu,
                )?)
            }
            _ => Projection::gguf(QTensor::quantize(&weights, dtype)?),
        };
        let cpu = p.forward(&inputs)?;
        if matches!(dtype, GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Iq4Xs) {
            let mut tiled = p.clone();
            tiled.offload_dense(&tiled_gpu)?;
            let eight = Tensor::cat(&[&inputs, &inputs, &inputs.narrow(0, 1, 2)?], 0)?;
            for input in [
                eight.clone(),
                eight.narrow(0, 1, 7)?,
                eight.narrow(0, 7, 1)?,
            ] {
                compare(
                    &p.forward(&input)?,
                    &tiled.forward(&input)?,
                    &format!("{dtype:?} prefill tile/tail"),
                )?;
            }
        }
        p.offload_dense(&gpu)?;
        compare(&cpu, &p.forward(&inputs)?, &format!("{dtype:?}"))?;
        assert!(p.forward(&inputs.narrow(1, 0, width - 1)?).is_err());
    }
    let router = dense::Dense::router(&gpu, &weights)?;
    let (expected, _) = crate::models::qwen4::gguf_router::scores(&inputs, &weights)?;
    compare(&expected, &router.forward(&inputs)?, "router")?;
    assert_eq!(gpu.snapshot().dense_projections, 6);
    let mut packed = Projection::gguf(QTensor::quantize(&weights, GgmlDType::Q4K)?);
    let mut controls = Projection::GgufBf16(weights.to_dtype(DType::BF16)?);
    let merged = packed.forward(&inputs)?;
    let expected = controls.forward(&inputs)?;
    packed.offload_dense(&gpu)?;
    controls.offload_dense(&gpu)?;
    let (Projection::CudaDense(p), Projection::CudaDense(b)) = (packed, controls) else {
        unreachable!()
    };
    let before = gpu.snapshot();
    assert!(p.gdn_input(&b, &inputs, 35, None).is_err());
    assert!(p.gdn_input(&p, &inputs, 16, None).is_err());
    assert_eq!(gpu.snapshot(), before);
    let (qkv, z, ba) = p.gdn_input(&b, &inputs, 16, None)?;
    assert!(qkv.device().same_device(&gpu.device));
    compare(&merged.narrow(1, 0, 16)?, &qkv, "resident QKV")?;
    compare(&merged.narrow(1, 16, 19)?, &z, "resident gate")?;
    compare(&expected, &ba, "resident beta/alpha")?;
    let after = gpu.snapshot();
    assert_eq!(
        after.upload_bytes - before.upload_bytes,
        4 * inputs.elem_count() as u64
    );
    assert_eq!(
        after.download_bytes - before.download_bytes,
        4 * (ba.elem_count() + z.elem_count()) as u64
    );
    assert_eq!(after.dense_projections - before.dense_projections, 2);

    // Test the exact active slice and shared upload, including shrinking
    // from a full prefill tile to a partial and one-row decode.
    let eight = Tensor::cat(&[&inputs, &inputs, &inputs.narrow(0, 1, 2)?], 0)?;
    let dev = gpu.device.as_cuda_device()?;
    for input in [
        eight.clone(),
        eight.narrow(0, 1, 7)?,
        eight.narrow(0, 7, 1)?,
    ] {
        let merged = p.forward(&input)?;
        let controls = b.forward(&input)?;
        let resident = dev.clone_htod(&input.flatten_all()?.to_vec1::<f32>()?)?;
        let bytes = input.elem_count() as u64 * 4;
        let before = gpu.snapshot();
        let (qkv, z, ba) = p.gdn_input(&b, &input, 16, Some(&resident))?;
        compare(&merged.narrow(1, 0, 16)?, &qkv, "mixed QKV")?;
        compare(&merged.narrow(1, 16, 19)?, &z, "mixed gate")?;
        compare(&controls, &ba, "mixed beta/alpha")?;
        let after = gpu.snapshot();
        assert_eq!(after.upload_bytes, before.upload_bytes);
        assert_eq!(
            after.gdn_mixed_reuse_batches - before.gdn_mixed_reuse_batches,
            1
        );
        assert_eq!(
            after.gdn_mixed_reuse_bytes - before.gdn_mixed_reuse_bytes,
            bytes
        );

        for existing in [Some(&resident), None] {
            let before = gpu.snapshot();
            let outputs = p.with_qsa_input(&input, existing, |x| {
                Ok([
                    b.forward_resident(&input, Some(x))?,
                    p.forward_resident(&input, Some(x))?,
                    p.forward_resident(&input, Some(x))?,
                    p.forward_resident(&input, Some(x))?,
                ])
            })?;
            compare(&controls, &outputs[0], "QSA index")?;
            for output in &outputs[1..] {
                compare(&merged, output, "QSA projection")?;
            }
            let after = gpu.snapshot();
            let staged = u64::from(existing.is_none());
            assert_eq!(after.upload_bytes - before.upload_bytes, staged * bytes);
            assert_eq!(
                after.qsa_input_staged_batches - before.qsa_input_staged_batches,
                staged
            );
            assert_eq!(
                after.qsa_input_staged_bytes - before.qsa_input_staged_bytes,
                staged * bytes
            );
            assert_eq!(
                after.qsa_input_reuse_projections - before.qsa_input_reuse_projections,
                4
            );
            assert_eq!(
                after.qsa_input_reuse_bytes - before.qsa_input_reuse_bytes,
                4 * bytes
            );
            let before = gpu.snapshot();
            let grouped = p.with_qsa_input(&input, existing, |x| {
                p.qsa_group([b.as_ref(), p.as_ref(), p.as_ref(), p.as_ref()], &input, x)
            })?;
            for (expected, actual) in outputs.iter().zip(&grouped) {
                compare(expected, actual, "grouped QSA")?;
            }
            let after = gpu.snapshot();
            assert_eq!(after.upload_bytes - before.upload_bytes, staged * bytes);
            assert_eq!(
                after.download_bytes - before.download_bytes,
                4 * merged.elem_count() as u64 * 4
            );
            assert_eq!(
                after.qsa_grouped_readbacks - before.qsa_grouped_readbacks,
                1
            );
            assert_eq!(
                after.qsa_input_reuse_projections - before.qsa_input_reuse_projections,
                4
            );
            assert_eq!(
                after.qsa_input_reuse_bytes - before.qsa_input_reuse_bytes,
                4 * bytes
            );
        }
        let invalid = dev.alloc_zeros::<f32>(1)?;
        assert!(p.gdn_input(&b, &input, 16, Some(&invalid)).is_err());
        assert!(p.forward_resident(&input, Some(&invalid)).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn hybrid_shared_gate_up_reuses_compact_upload() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let width = 512;
    let data = |len: usize, salt: usize| {
        (0..len)
            .map(|i| (((i * salt + 13) % 255) as f32 - 127.) / 32.)
            .collect::<Vec<_>>()
    };
    let weight = |salt| -> Result<Projection> {
        let w = Tensor::from_vec(data(64 * width, salt), (64, width), &Device::Cpu)?;
        Ok(Projection::gguf(QTensor::quantize(&w, GgmlDType::Q8_0)?))
    };
    let gate = weight(97)?;
    let up = weight(53)?;
    let (mut cuda_gate, mut cuda_up) = (gate.clone(), up.clone());
    gpu.upload(&mut cuda_gate, false)?;
    gpu.upload(&mut cuda_up, false)?;
    let (Projection::Cuda(cuda_gate, _, false), Projection::Cuda(cuda_up, _, false)) =
        (cuda_gate, cuda_up)
    else {
        panic!("expected the uploaded Q8_0 weights");
    };

    let down = Projection::gguf(QTensor::quantize(
        &Tensor::from_vec(data(width * 64, 39), (width, 64), &Device::Cpu)?,
        GgmlDType::Q8_0,
    )?);
    let mut cuda_down = down.clone();
    gpu.upload(&mut cuda_down, false)?;
    let Projection::Cuda(cuda_down, _, false) = cuda_down else {
        unreachable!()
    };
    let rows = Tensor::from_vec(data(5 * width, 37), (5, width), &Device::Cpu)?;
    let wide = Tensor::from_vec(data(3 * (width + 2), 67), (3, width + 2), &Device::Cpu)?;
    for input in [
        rows.narrow(0, 2, 1)?.force_contiguous()?,
        rows.clone(),
        rows.narrow(0, 1, 2)?,
        wide.narrow(1, 1, width)?,
        // A single decode row after the larger workspace has been reused.
        rows.narrow(0, 4, 1)?,
        Tensor::zeros((1, width), DType::F32, &Device::Cpu)?,
    ] {
        let compact = Hybrid::compact_cpu_input(&input)?;
        let (storage, layout) = compact.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(values)) = &*storage else {
            panic!("expected F32 storage");
        };
        assert_eq!(values.len(), input.elem_count());
        assert_eq!(layout.contiguous_offsets(), Some((0, values.len())));
        drop(storage);

        let before = gpu.snapshot();
        let (g, u) = gpu.project_shared_gate_up(&cuda_gate, &cuda_up, &input)?;
        assert_eq!(bits(&g)?, bits(&gate.forward(&compact)?)?);
        assert_eq!(bits(&u)?, bits(&up.forward(&compact)?)?);
        let after = gpu.snapshot();
        assert_eq!(
            after.shared_gate_up_uploads - before.shared_gate_up_uploads,
            1
        );
        assert_eq!(after.shared_projections - before.shared_projections, 2);
        assert_eq!(
            after.upload_bytes - before.upload_bytes,
            input.elem_count() as u64 * 4
        );
        assert_eq!(
            after.download_bytes - before.download_bytes,
            (g.elem_count() + u.elem_count()) as u64 * 4
        );
        let expected = down.forward(&(crate::models::qwen4::layer_math::gguf_silu(&g)? * u)?)?;
        let result = gpu.shared(&cuda_gate, &cuda_up, &cuda_down, &input)?;
        assert_eq!(bits(&expected)?, bits(&result)?);
        let end = gpu.snapshot();
        assert_eq!(end.shared_projections - after.shared_projections, 3);
        assert_eq!(
            end.upload_bytes - after.upload_bytes,
            input.elem_count() as u64 * 4
        );
        assert_eq!(
            end.download_bytes - after.download_bytes,
            result.elem_count() as u64 * 4
        );
    }

    let before = gpu.snapshot();
    assert!(gpu
        .project_shared_gate_up(&cuda_gate, &cuda_up, &wide)
        .is_err());
    assert_eq!(gpu.snapshot(), before);
    Ok(())
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

#[test]
#[ignore = "requires a CUDA device"]
fn hybrid_packed_projections_and_conv() -> Result<()> {
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let data = |n: usize| {
        (0..n)
            .map(|i| (((i * 97 + 13) % 255) as f32 - 127.) / 32.)
            .collect::<Vec<_>>()
    };
    for (dtype, width, head) in [
        (GgmlDType::Q8_0, 512, false),
        (GgmlDType::Q8_0, 2048, false),
        (GgmlDType::Q8_0, 2048, true),
        (GgmlDType::Q6K, 2048, true),
    ] {
        let w = Tensor::from_vec(data(64 * width), (64, width), &Device::Cpu)?;
        let cpu = Projection::gguf(QTensor::quantize(&w, dtype)?);
        let mut cuda = Projection::gguf(QTensor::quantize(&w, dtype)?);
        gpu.upload(&mut cuda, head)?;
        for n in 1..=6 {
            let mut x = data(n * width);
            x[..256].fill(0.);
            x[256..262].copy_from_slice(&[127., -127., 0.5, -1.5, 2.5, -3.5]);
            let input = Tensor::from_vec(x, (n, width), &Device::Cpu)?;
            assert_eq!(
                bits(&cpu.forward(&input)?)?,
                bits(&cuda.forward(&input)?)?,
                "{dtype:?} {n}x{width}"
            );
        }
    }
    let taps = Tensor::from_vec(data(21), (7, 1, 3), &Device::Cpu)?;
    for n in 1..=6 {
        let samples = Tensor::from_vec(data(7 * (n + 6)), (1, 7, n + 6), &Device::Cpu)?;
        let expected = super::super::ple::gguf_short_conv(&samples, &taps, 6, 3)?;
        assert_eq!(bits(&expected)?, bits(&gpu.conv(&samples, &taps, 6, 3)?)?);
    }
    let s = gpu.snapshot();
    // Compact BF16 sample payload, including the convolution history.
    for n in [64, 7, 1, 64] {
        let samples = Tensor::from_vec(data(7 * (n + 6)), (1, 7, n + 6), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        let expected =
            super::super::ple::gguf_short_conv(&samples.to_dtype(DType::F32)?, &taps, 6, 3)?;
        let before = gpu.snapshot();
        assert_eq!(bits(&expected)?, bits(&gpu.conv(&samples, &taps, 6, 3)?)?);
        let after = gpu.snapshot();
        assert_eq!(
            after.ple_bf16_convolutions - before.ple_bf16_convolutions,
            1
        );
        assert_eq!(
            after.upload_bytes - before.upload_bytes,
            (samples.elem_count() * 2 + taps.elem_count() * 4) as u64
        );
    }
    assert_eq!(
        (s.shared_projections, s.q8_heads, s.q6_heads, s.convolutions),
        (12, 6, 6, 6)
    );
    Ok(())
}
