use super::*;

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

    let rows = Tensor::from_vec(data(5 * width, 37), (5, width), &Device::Cpu)?;
    let wide = Tensor::from_vec(data(3 * (width + 2), 67), (3, width + 2), &Device::Cpu)?;
    for input in [
        rows.narrow(0, 2, 1)?.force_contiguous()?,
        rows.clone(),
        rows.narrow(0, 1, 2)?,
        wide.narrow(1, 1, width)?,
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
    assert_eq!(
        (s.shared_projections, s.q8_heads, s.q6_heads, s.convolutions),
        (12, 6, 6, 6)
    );
    Ok(())
}
