use super::*;
use half::bf16;
use serde_json::Value;

#[path = "attention_probe_tests.rs"]
mod probe;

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
    let keys = vec(&candidate.kv.as_ref().unwrap().key);
    assert!(candidate.forward(&inputs, &cos, &sin).is_err());
    assert_eq!(vec(&candidate.kv.as_ref().unwrap().key), keys);
    assert_eq!(
        vec(&run(&mut candidate, 7, 8)),
        vec(&run(&mut control, 7, 8))
    );
    assert_eq!(
        vec(&candidate.kv.unwrap().value),
        vec(&control.kv.unwrap().value)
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
