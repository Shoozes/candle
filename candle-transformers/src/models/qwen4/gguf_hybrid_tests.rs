use super::*;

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
