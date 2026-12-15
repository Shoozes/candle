use super::*;
use half::bf16;
use serde_json::Value;

#[path = "attention_probe_tests.rs"]
mod probe;

#[test]
fn sparse_softmax_preserves_ggml_blocks_across_masks() {
    for width in [32, 96, 2048, 8192, 32768, 65536, 65568, 131072] {
        for step in [2, 3, 7, 8, 21, 129, 4096] {
            let ids: Vec<_> = (0..width as u32)
                .filter(|&i| (i * 133 + (i >> 2)) % step == 0 || i + 1 == width as u32)
                .collect();
            let mut full = vec![f32::NEG_INFINITY; width];
            for (j, &i) in ids.iter().enumerate() {
                full[i as usize] = match j % 29 {
                    0 => -0.0,
                    1 => f32::MIN,
                    2 => -87.0,
                    3 => f32::from_bits(1),
                    _ => ((i * 227) % 1009) as f32 / 64.0 - 13.0,
                };
            }
            let mut sparse = full.clone();
            selected_softmax(&mut sparse, &ids);
            softmax(&mut full);
            for i in ids {
                assert_eq!(sparse[i as usize].to_bits(), full[i as usize].to_bits());
            }
        }
    }
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/attention-golden.json"
    ))
    .unwrap()
}

fn cases(dtype: DType) -> (Layer, Tensor) {
    let config = Config {
        query_heads: 16,
        kv_heads: 2,
        head_width: 256,
        indexer: qsa::Config {
            hidden: 5,
            query_heads: 4,
            head_width: 128,
            rotary_width: 64,
            group_size: 4,
            token_budget: 8,
            max_tokens: 15,
            rms_epsilon: 1e-6,
        },
    };
    let seeded = |shape: &[usize], seed: usize, scale: f32| {
        let data = (seed..seed + shape.iter().product::<usize>())
            .map(|i| {
                ((((i as u64 * 1664525 + 1013904223) >> 13) % 257) as f32 - 128.) * (scale / 1024.)
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(data, shape, &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    };
    let make = |shape: &[usize], parameter: usize| seeded(shape, 101 + parameter * 211, 1.);
    let weights = Weights {
        query_gate: make(&[8192, 5], 0),
        key: make(&[512, 5], 1),
        value: seeded(&[512, 5], 523, 8.),
        output: seeded(&[5, 4096], 734, 1. / 64.),
        query_norm: make(&[256], 4),
        key_norm: make(&[256], 5),
        indexer: qsa::Weights {
            query_key: make(&[640, 5], 6),
            query_norm: make(&[128], 7),
            key_norm: make(&[128], 8),
        },
    };
    (
        Layer::new(config, weights).unwrap(),
        seeded(&[15, 5], 1701, 8.),
    )
}

fn floats(values: &Value) -> Vec<f32> {
    serde_json::from_value(values.clone()).unwrap()
}

fn vec(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn compare(name: &str, mode: DType, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let ok = if mode == DType::BF16 {
            bf16::from_f32(a)
                .to_bits()
                .abs_diff(bf16::from_f32(b).to_bits())
                <= 1
        } else {
            (a - b).abs() <= 2e-6
        };
        assert!(ok, "{name}[{i}]: got {a}, expected {b}");
    }
}

fn rope(data: &Value, name: &str, dtype: DType) -> Tensor {
    Tensor::from_vec(floats(&data[name]), (15, 64), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn parity(dtype: DType, key: &str) {
    let data = fixture();
    let expected = &data[key];
    let cos = rope(expected, "cos", dtype);
    let sin = rope(expected, "sin", dtype);
    let (layer, inputs) = cases(dtype);
    let mut state = layer.start();
    let splits = |name| serde_json::from_value::<Vec<usize>>(data[name].clone()).unwrap();
    for (mode, chunks) in [
        ("full", vec![15]),
        ("cached", splits("cached_splits")),
        ("reset", splits("reset_splits")),
    ] {
        state.reset();
        let mut offset = 0;
        for (i, count) in chunks.into_iter().enumerate() {
            let row = &expected[mode][i];
            let slice = |tensor: &Tensor| tensor.narrow(0, offset, count).unwrap();
            let actual = state
                .forward_with(
                    &slice(&inputs),
                    &slice(&cos),
                    &slice(&sin),
                    |name, tensor| {
                        if name == "selected_ids" {
                            let ids: Vec<Vec<i32>> =
                                serde_json::from_value(row[name].clone()).unwrap();
                            assert_eq!(tensor.to_vec2::<i32>().unwrap(), ids, "{mode}.{i}");
                        } else if let Some(value) = row.get(name) {
                            let values = vec(tensor);
                            let mut sample: Vec<f32> =
                                values.iter().copied().step_by(257).collect();
                            sample.push(*values.last().unwrap());
                            compare(
                                &format!("{mode}.{i}.{name}"),
                                dtype,
                                &sample,
                                &floats(value),
                            );
                        }
                        Ok(())
                    },
                )
                .unwrap();
            compare(
                &format!("{mode}.{i}.output"),
                dtype,
                &vec(&actual),
                &floats(&row["output"]),
            );
            offset += count;
        }
    }
    assert!(
        expected["full"][0]["indiscriminate_delta"]
            .as_f64()
            .unwrap()
            > 0.001
    );
}

#[test]
fn qwen4_attention_gqa8_selected_prefill_decode_and_reset() {
    parity(DType::F32, "f32");
    parity(DType::BF16, "bf16");
}

#[test]
fn qwen4_attention_rejected_continuation_preserves_selected_and_main_state() {
    let dtype = DType::F32;
    let data = fixture();
    let cos = rope(&data["f32"], "cos", dtype);
    let sin = rope(&data["f32"], "sin", dtype);
    let (layer, inputs) = cases(dtype);
    let mut candidate = layer.start();
    let mut control = layer.start();
    let run = |state: &mut State<'_>, at, n| {
        let slice = |tensor: &Tensor| tensor.narrow(0, at, n).unwrap();
        state
            .forward(&slice(&inputs), &slice(&cos), &slice(&sin))
            .unwrap()
    };
    assert_eq!(
        vec(&run(&mut candidate, 0, 7)),
        vec(&run(&mut control, 0, 7))
    );
    let keys = vec(candidate.kv.as_ref().unwrap().tensors().0);
    assert!(candidate.forward(&inputs, &cos, &sin).is_err());
    assert_eq!(vec(candidate.kv.as_ref().unwrap().tensors().0), keys);
    assert_eq!(
        vec(&run(&mut candidate, 7, 8)),
        vec(&run(&mut control, 7, 8))
    );
    assert_eq!(
        vec(candidate.kv.unwrap().tensors().1),
        vec(control.kv.unwrap().tensors().1)
    );
}

#[test]
fn gguf_rope_rounds_products_before_combining() -> Result<()> {
    let input = Tensor::from_vec(vec![1.0000001f32, 1.0], (1, 1, 2), &Device::Cpu)?;
    let cos = Tensor::new(&[[0.9999999f32; 2]], &Device::Cpu)?;
    let sin = Tensor::new(&[[1.0f32; 2]], &Device::Cpu)?;
    let rotated = rotate_gguf(&input, &cos, &sin, 2)?;
    assert_eq!(rotated.flatten_all()?.to_vec1::<f32>()?, [0.0, 2.0]);
    Ok(())
}

#[test]
fn gguf_attention_reduces_partial_chunks_in_padded_lanes() -> Result<()> {
    let query = Tensor::zeros((1, 1, 1), DType::F32, &Device::Cpu)?;
    let key = Tensor::zeros((1, 5, 1), DType::F32, &Device::Cpu)?;
    let value = Tensor::from_vec(vec![1e10f32, 1.0, 0.0, 0.0, -1e10], (1, 5, 1), &Device::Cpu)?;
    let selected = [0, 1, 2, 3, 4];
    let context = attend_gguf(&query, &key, &value, &selected, 5)?;
    assert_eq!(context.to_vec1::<f32>()?, [0.2]);
    Ok(())
}

#[test]
fn gguf_sparse_attention_preserves_positions_across_lane_boundary() -> Result<()> {
    let query = Tensor::from_vec(vec![0f32, 1., 0., 1.], (2, 2, 1), &Device::Cpu)?;
    let key = Tensor::zeros((2, 8, 1), DType::F32, &Device::Cpu)?;
    let value = Tensor::from_vec(
        vec![
            1e10f32, 4., 0., -1e10, 0., 0., 0., 0., -1e10, -6., 0., 1e10, 0., 0., 0., 0.,
        ],
        (2, 8, 1),
        &Device::Cpu,
    )?;
    let positions = [0, 1, 31, 32, 33, 36, 37, 39];
    // Pinned ggml softmax and value matmul on a 64-slot mask.
    let expected = [0.5f32, 0.5, -0.75, -0.75];
    assert_eq!(
        attend_gguf(&query, &key, &value, &positions, 40)?.to_vec1::<f32>()?,
        expected
    );
    let compact = [0, 1, 2, 3, 4, 5, 6, 7];
    assert_ne!(
        attend_gguf(&query, &key, &value, &compact, 8)?.to_vec1::<f32>()?,
        expected
    );
    Ok(())
}

#[test]
fn gguf_sparse_attention_distinguishes_heads_and_kv_banks_at_32_positions() -> Result<()> {
    const WIDTH: usize = 4;
    const BANKS: usize = 2;
    const HEADS_PER_BANK: usize = 2;
    let cpu = &Device::Cpu;
    let query = Tensor::from_vec(
        vec![
            0.75f32, -0.5, 0.25, -1., -0.25, 0.875, 0.5, 0.125, 0.125, 0.5, -0.75, 0.25, -0.875,
            -0.25, 0.375, 0.625,
        ],
        (BANKS, HEADS_PER_BANK, WIDTH),
        cpu,
    )?;
    // Dense masked ggml AVX2 reference at 59b716523f1ba73be12a9f0f51eb4c072b7fa523.
    let expected: [[u32; 16]; 3] = [
        [
            0x4b6abf2b, 0xbf3cee05, 0x400c6e24, 0xbed741e4, 0x4bab0af3, 0xbf9a035d, 0x3fe2fa0c,
            0x3e8e2afe, 0xcbc00a49, 0x400ccb29, 0xbf809726, 0x3ef221d4, 0xcb9cd8f5, 0x4013a7da,
            0xbfa31349, 0x3f8279d5,
        ],
        [
            0x4b55d601, 0xbf0157c0, 0x3fe1e966, 0xbebe61b8, 0x4b8329c7, 0xbef89645, 0x3f3f6e58,
            0x3e77e2a7, 0xcb9ce953, 0x3fb452a4, 0xbf34de54, 0x3f807bb4, 0xcb7f8b25, 0x3fbe2545,
            0xbf6c07b8, 0x3fba5f05,
        ],
        [
            0xbf9bc006, 0xbce7e4e0, 0x3fb860a4, 0xbd850030, 0xbf9327f4, 0x3da57fa0, 0x3f027cf4,
            0x3f04af1d, 0x3fa466e7, 0x3f87ea82, 0xbe3933b2, 0x3f03408b, 0x3f387691, 0x3f9764b8,
            0xbee5e8d3, 0x3f7a6acc,
        ],
    ];
    let positions = [0u32, 1, 5, 13, 24, 30, 31, 32];
    for (visible, expected) in (31..=33).zip(expected) {
        let selected = &positions[..positions.partition_point(|&pos| (pos as usize) < visible)];
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for bank in 0..BANKS {
            for &pos in selected {
                let pos = pos as usize;
                let key_row = if pos == 32 { 0 } else { pos };
                for c in 0..WIDTH {
                    let k = (key_row * (c + 3) + bank * 7 + c * 11) % 23;
                    keys.push((2. * k as f32 - 21.) / 16.);
                    // Equal scores at positions 0 and 32 cancel in channel 0
                    // while the other channels distinguish heads and banks.
                    let value = match (bank, pos, c) {
                        (0, 0, 0) | (1, 32, 0) => 1.0e8,
                        (0, 32, 0) | (1, 0, 0) => -1.0e8,
                        _ => {
                            let v = (pos * (c + 5) + bank * 13 + c * 9) % 29;
                            (2. * v as f32 - 27.) / 8.
                        }
                    };
                    values.push(value);
                }
            }
        }
        let kv_shape = (BANKS, selected.len(), WIDTH);
        let key = Tensor::from_vec(keys, kv_shape, cpu)?;
        let value = Tensor::from_vec(values, kv_shape, cpu)?;
        let output = attend_gguf(&query, &key, &value, selected, visible)?;
        let actual = output
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "{visible} visible positions");
    }
    Ok(())
}

#[test]
fn sparse_value_tiles_match_padded_dot_with_gaps_and_signed_zero() -> Result<()> {
    let width = 19;
    for visible in [31, 32, 33, 97, 32764] {
        let padded = gguf_reduction_width(visible)?;
        let chosen: Vec<u32> = (0..visible as u32)
            .filter(|&pos| pos < 34 || pos % 101 == 0 || pos as usize + 2 >= visible)
            .collect();
        let mut probabilities = vec![0.0; padded];
        let mut values = Vec::with_capacity(chosen.len() * width);
        for &pos in &chosen {
            probabilities[pos as usize] = if pos % 3 == 0 { 0.125 } else { 0.25 };
            for channel in 0..width {
                values.push(match (channel + pos as usize) % 11 {
                    0 => 1.0e10,
                    1 => -1.0e10,
                    2 => f32::from_bits(0x8000_0001),
                    3 => -0.0,
                    4 => 0.0,
                    _ => (pos as f32 - channel as f32) / 16.0,
                });
            }
        }
        let mut actual = Vec::new();
        let mut scratch = vec![0.0; padded];
        sparse_gguf_values(
            &values,
            &chosen,
            &probabilities,
            width,
            &mut scratch,
            &mut actual,
        );
        let expected: Vec<_> = (0..width)
            .map(|channel| {
                let mut column = vec![0.0; padded];
                for (&position, row) in chosen.iter().zip(values.chunks_exact(width)) {
                    column[position as usize] = row[channel];
                }
                dot(&column, &probabilities).to_bits()
            })
            .collect();
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected,
            "{visible} visible positions"
        );
    }
    Ok(())
}
