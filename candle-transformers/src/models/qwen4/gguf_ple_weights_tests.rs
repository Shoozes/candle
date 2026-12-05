use super::*;
use crate::models::qwen4::gguf_ple_rows::tests::{released_inputs, Fixture};
use candle::Device;
use std::path::Path;

fn fixture_with_weights(conv_value: f32) -> Result<Fixture> {
    let key = Tensor::full(0.125f32, (8, 32), &Device::Cpu)?;
    let value = Tensor::full(0.25f32, (4, 32), &Device::Cpu)?;
    let norm = Tensor::full(0.75f32, 8, &Device::Cpu)?;
    let conv = Tensor::full(conv_value, (8, 4), &Device::Cpu)?;
    let key = QTensor::quantize(&key, GgmlDType::Q8_0)?;
    let value = QTensor::quantize(&value, GgmlDType::Q8_0)?;
    let norm = QTensor::quantize(&norm, GgmlDType::F32)?;
    let conv = QTensor::quantize(&conv, GgmlDType::BF16)?;
    Fixture::with_weights(
        [0.25, 0.5, 0.75, 1.],
        &[
            ("blk.1.ple_key.weight", &key),
            ("blk.1.ple_value.weight", &value),
            ("blk.1.ple_norm_key.weight", &norm),
            ("blk.1.ple_norm_query.weight", &norm),
            ("blk.1.ple_norm_conv.weight", &norm),
            ("blk.1.ple_conv1d.weight", &conv),
        ],
    )
}

fn open_fixture(fixture: &Fixture, max_weight_bytes: usize) -> Result<GgufLayer> {
    let (paths, config, limits) = fixture.inputs();
    GgufLayer::open(
        paths,
        config,
        limits,
        Spec {
            layer: 1,
            convolution_kernel: 4,
            max_decoded_bytes: 2 * 32 * size_of::<f32>(),
        },
        LayerSpec {
            streams: 2,
            hidden: 4,
            epsilon: 1e-6,
            max_weight_bytes,
        },
    )
}

#[test]
fn admits_exact_weights_and_refuses_missing_nonfinite_and_over_budget() -> Result<()> {
    let fixture = fixture_with_weights(0.0625)?;
    let expected_weight_bytes = 12 * 34 + 3 * 8 * 4 + 8 * 4 * 2;
    let error = open_fixture(&fixture, expected_weight_bytes - 1)
        .err()
        .unwrap();
    assert!(error.to_string().contains("weights need"), "{error}");
    let error = open_fixture(&fixture_with_weights(f32::NAN)?, expected_weight_bytes)
        .err()
        .unwrap();
    assert!(error.to_string().contains("non-finite"), "{error}");
    let error = open_fixture(&Fixture::with_scales([1.; 4])?, expected_weight_bytes)
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("missing tensor blk.1.ple_key.weight"),
        "{error}"
    );
    let mut loaded = open_fixture(&fixture, expected_weight_bytes)?;
    assert_eq!(loaded.packed_projection_bytes(), 12 * 34);
    let mut state = loaded.start()?;
    let hidden = Tensor::ones((2, 8), DType::F32, &Device::Cpu)?;
    let output = state.forward(&[2, 3], &hidden)?.to_vec2::<f32>()?;
    state.reset()?;
    assert_eq!(state.forward(&[2, 3], &hidden)?.to_vec2::<f32>()?, output);
    Ok(())
}

fn f32_file(path: &Path, elements: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    assert_eq!(bytes.len(), elements * size_of::<f32>(), "{path:?}");
    Ok(bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
        .collect())
}

#[test]
#[ignore = "requires authenticated Q4_K_M split and outputs from the pinned llama.cpp CPU fixture"]
fn released_q4km_ple_weights_match_pinned_ggml() -> Result<()> {
    const TOKENS: [u32; 6] = [17, 289, 248_044, 23, 42, 248_319];
    const WIDTH: usize = 2048;
    const CHANNELS: usize = 4 * WIDTH;
    let root = std::env::var_os("QWEN4_GGUF_PLE_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_PLE_REFERENCE is missing"))?;
    let inputs = root.join("reference-input");
    let outputs = root.join("reference-output");
    let (paths, config, limits) = released_inputs()?;
    let mut loaded = GgufLayer::open(
        &paths,
        config,
        limits,
        Spec {
            layer: 1,
            convolution_kernel: 4,
            max_decoded_bytes: TOKENS.len() * WIDTH * size_of::<f32>(),
        },
        LayerSpec {
            streams: 4,
            hidden: WIDTH,
            epsilon: 1e-6,
            max_weight_bytes: 22_446_080,
        },
    )?;
    assert_eq!(loaded.packed_projection_bytes(), 22_282_240);
    for (weight, role) in loaded
        .layer
        .packed_projections()
        .into_iter()
        .zip(["key", "value"])
    {
        assert_eq!(weight.dtype(), GgmlDType::Q8_0);
        assert_eq!(
            weight.data()?.as_ref(),
            std::fs::read(inputs.join(format!("{role}.raw")))?
        );
    }
    let rows = loaded.rows.layout().new_state()?.hash_chunk(&TOKENS)?;
    let decoded = loaded.rows.read_rows(&rows)?;
    let expected = f32_file(&outputs.join("embeddings.f32"), TOKENS.len() * WIDTH)?;
    assert_eq!(
        decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let hidden = Tensor::from_vec(
        f32_file(&inputs.join("hidden.f32"), TOKENS.len() * CHANNELS)?,
        (TOKENS.len(), CHANNELS),
        &Device::Cpu,
    )?;
    let mut state = loaded.start()?;
    let mut baseline = Vec::new();
    for (case, chunks) in [
        ("one-shot", &[6][..]),
        ("5plus1", &[5, 1][..]),
        ("3plus2plus1", &[3, 2, 1][..]),
        ("reset-5plus1", &[5, 1][..]),
    ] {
        state.reset()?;
        let mut actual = Vec::new();
        let mut position = 0;
        for &count in chunks {
            let h = hidden.narrow(0, position, count)?;
            let result = state.forward(&TOKENS[position..position + count], &h)?;
            actual.extend(result.flatten_all()?.to_vec1::<f32>()?);
            position += count;
        }
        let expected = f32_file(
            &outputs.join(format!("{case}.f32")),
            TOKENS.len() * CHANNELS,
        )?;
        let mut maximum = 0f32;
        for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            let error = (a - b).abs();
            assert!(
                error <= 2e-5 + 1e-4 * b.abs(),
                "{case} element {index}: {a} vs {b}, error {error}"
            );
            maximum = maximum.max(error);
        }
        if case == "5plus1" {
            baseline = actual.iter().map(|v| v.to_bits()).collect();
        }
        if case == "reset-5plus1" {
            let bits: Vec<_> = actual.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, baseline);
        }
        println!("Qwen4 GGUF PLE {case}: max absolute error {maximum}");
    }
    Ok(())
}
