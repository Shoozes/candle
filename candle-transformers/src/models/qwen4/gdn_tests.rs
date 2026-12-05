use super::*;
use half::bf16;
use serde_json::Value;

#[path = "gdn_probe_tests.rs"]
mod probe;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/gdn-golden.json"
    ))
    .unwrap()
}

fn number(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap() as f32)
        .collect()
}

fn tensor<S: Into<candle::Shape>>(value: &Value, shape: S, dtype: DType) -> Tensor {
    Tensor::from_vec(floats(value), shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn contents(value: &Tensor) -> Vec<f32> {
    value
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn compare(stage: &str, actual: &Tensor, expected: &Value) {
    let got = contents(actual);
    let wanted = floats(expected);
    assert_eq!(got.len(), wanted.len(), "{stage}");
    for (i, (&a, b)) in got.iter().zip(wanted).enumerate() {
        let matches = if actual.dtype() == DType::BF16 {
            bf16::from_f32(a)
                .to_bits()
                .abs_diff(bf16::from_f32(b).to_bits())
                <= 1
        } else {
            (a - b).abs() <= 2e-6
        };
        assert!(
            matches,
            "{stage}[{i}] {:?}: got {a}, expected {b}",
            actual.dtype()
        );
    }
}

fn config(data: &Value, output_gate: OutputGate) -> Config {
    let c = &data["config"];
    Config {
        hidden: number(&c["hidden"]),
        key_heads: number(&c["key_heads"]),
        value_heads: number(&c["value_heads"]),
        key_width: number(&c["key_width"]),
        value_width: number(&c["value_width"]),
        conv_kernel: number(&c["kernel"]),
        rms_epsilon: 1e-6,
        output_gate,
    }
}

fn weights(data: &Value, c: Config, dtype: DType) -> Weights {
    let w = &data["weights"];
    let v = c.value_heads * c.value_width;
    let qkv = 2 * c.key_heads * c.key_width + v;
    Weights {
        qkv: tensor(&w["in_proj_qkv.weight"], (qkv, c.hidden), dtype),
        z: tensor(&w["in_proj_z.weight"], (v, c.hidden), dtype),
        beta: tensor(&w["in_proj_b.weight"], (c.value_heads, c.hidden), dtype),
        alpha: tensor(&w["in_proj_a.weight"], (c.value_heads, c.hidden), dtype),
        conv: tensor(&w["conv1d.weight"], (qkv, 1, c.conv_kernel), dtype),
        a_log: tensor(&w["A_log"], c.value_heads, dtype),
        dt_bias: tensor(&w["dt_bias"], c.value_heads, dtype),
        norm: tensor(&w["norm.weight"], c.value_width, dtype),
        out: tensor(&w["out_proj.weight"], (c.hidden, v), dtype),
    }
}

fn compare_chunks(
    mode: &str,
    state: &mut State<'_>,
    inputs: &Tensor,
    chunks: &[usize],
    expected: &Value,
) {
    let mut offset = 0;
    for (i, &tokens) in chunks.iter().enumerate() {
        let expected = &expected[i];
        let input = inputs.narrow(0, offset, tokens).unwrap();
        let mut stages = 0;
        let output = state
            .forward_with(&input, |name, tensor| {
                compare(&format!("{mode}.{i}.{name}"), tensor, &expected[name]);
                stages += 1;
            })
            .unwrap();
        assert_eq!(stages, 9);
        compare(&format!("{mode}.{i}.output"), &output, &expected["output"]);
        compare(
            &format!("{mode}.{i}.conv_state"),
            &state.conv,
            &expected["conv_state"],
        );
        compare(
            &format!("{mode}.{i}.recurrent_state"),
            &state.recurrent,
            &expected["recurrent_state"],
        );
        assert_eq!(state.recurrent.dtype(), DType::F32);
        offset += tokens;
    }
}

#[test]
fn qwen4_gdn_matches_pinned_prefill_cached_and_reset_states() {
    let data = fixture();
    let c = config(&data, OutputGate::Sigmoid);
    let count = number(&data["config"]["tokens"]);
    let splits = |key: &str| {
        data["config"][key]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect::<Vec<_>>()
    };
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let layer = Layer::new(c, weights(&data, c, dtype)).unwrap();
        let input = tensor(&data["input"], (count, c.hidden), dtype);
        let expected = &data[name];
        let mut state = layer.start().unwrap();
        compare_chunks("prefill", &mut state, &input, &[count], &expected["full"]);
        state.reset().unwrap();
        compare_chunks(
            "cached",
            &mut state,
            &input,
            &splits("cached_splits"),
            &expected["cached"],
        );
        state.reset().unwrap();
        assert!(contents(&state.conv)
            .iter()
            .chain(&contents(&state.recurrent))
            .all(|&value| value == 0.0));
        compare_chunks(
            "reset",
            &mut state,
            &input,
            &splits("reset_splits"),
            &expected["reset"],
        );
    }
}

#[test]
fn qwen4_gdn_silu_gate_matches_independently_of_the_sigmoid_gate() {
    let data = fixture();
    let c = config(&data, OutputGate::Silu);
    let count = number(&data["config"]["tokens"]);
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let layer = Layer::new(c, weights(&data, c, dtype)).unwrap();
        let input = tensor(&data["input"], (count, c.hidden), dtype);
        let result = layer
            .start()
            .unwrap()
            .forward(&input.narrow(0, 0, 3).unwrap())
            .unwrap();
        compare("SiLU gate output", &result, &data[name]["silu_output"]);
        assert_ne!(
            contents(&result),
            floats(&data[name]["cached"][0]["output"])
        );
    }
}

#[test]
fn qwen4_gdn_keeps_compact_detached_state_and_rejects_bad_chunks() {
    let data = fixture();
    let c = config(&data, OutputGate::Sigmoid);
    let count = number(&data["config"]["tokens"]);
    let dtype = DType::BF16;
    let layer = Layer::new(c, weights(&data, c, dtype)).unwrap();
    let input = tensor(&data["input"], (count, c.hidden), dtype);
    let mut candidate = layer.start().unwrap();
    let mut control = layer.start().unwrap();
    let prefix = input.narrow(0, 0, 3).unwrap();
    let tracked = candle::Var::from_tensor(&prefix).unwrap();
    let out = candidate.forward(tracked.as_tensor()).unwrap();
    assert!(out.track_op());
    let _ = control.forward(&prefix).unwrap();
    {
        let (storage, layout) = candidate.conv.storage_and_layout();
        let candle::Storage::Cpu(candle::CpuStorage::BF16(words)) = &*storage else {
            panic!("expected CPU BF16 ShortConv state")
        };
        assert_eq!(
            (words.len(), layout.start_offset()),
            (c.conv_kernel * layer.conv_features, 0)
        );
    }
    {
        let (storage, layout) = candidate.recurrent.storage_and_layout();
        let candle::Storage::Cpu(candle::CpuStorage::F32(words)) = &*storage else {
            panic!("expected CPU FP32 recurrent state")
        };
        assert_eq!(
            (words.len(), layout.start_offset()),
            (c.value_heads * c.key_width * c.value_width, 0)
        );
    }
    assert!(!candidate.conv.track_op() && !candidate.recurrent.track_op());
    let wrong_width = Tensor::zeros((1, c.hidden + 1), dtype, &Device::Cpu).unwrap();
    assert!(candidate
        .forward(&wrong_width)
        .unwrap_err()
        .to_string()
        .contains("GDN input"));
    let empty = Tensor::zeros((0, c.hidden), dtype, &Device::Cpu).unwrap();
    assert!(candidate
        .forward(&empty)
        .unwrap_err()
        .to_string()
        .contains("empty sequence"));
    assert_eq!(contents(&candidate.conv), contents(&control.conv));
    assert_eq!(contents(&candidate.recurrent), contents(&control.recurrent));
    let next = input.narrow(0, 3, 1).unwrap();
    let actual = candidate.forward(&next).unwrap();
    let unchanged = control.forward(&next).unwrap();
    assert!(!actual.track_op());
    assert_eq!(contents(&actual), contents(&unchanged));
}

#[test]
fn qwen4_cached_decode_sum_uses_publisher_panel_order() -> Result<()> {
    let small = f32::EPSILON / 2.0;
    let mut data = vec![0.0f32; 32 * 64];
    data[..64].fill(1.0);
    data[16 * 64..17 * 64].fill(small);
    data[17 * 64..18 * 64].fill(-1.0);
    let input = Tensor::from_vec(data, (1, 32, 64), &Device::Cpu)?;
    assert_eq!(
        super::decode_sum(&input)?.to_vec2::<f32>()?,
        vec![vec![small; 64]]
    );
    Ok(())
}
