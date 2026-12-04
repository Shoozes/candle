use super::*;
use half::bf16;
use serde_json::Value;
use std::collections::BTreeSet;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/qsa-golden.json"
    ))
    .unwrap()
}

fn integers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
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

fn compare(stage: &str, actual: &Tensor, expected: &Value, score: bool) {
    let wanted = floats(expected);
    let got = contents(actual);
    assert_eq!(got.len(), wanted.len(), "{stage}");
    for (i, (&a, b)) in got.iter().zip(wanted).enumerate() {
        let close = if actual.dtype() == DType::BF16 {
            bf16::from_f32(a)
                .to_bits()
                .abs_diff(bf16::from_f32(b).to_bits())
                <= 1
        } else if score {
            (a - b).abs() <= 2e-5
        } else {
            (a - b).abs() <= 2e-6
        };
        assert!(close, "{stage}[{i}]: got {a}, expected {b}");
    }
}

fn config(c: &Value) -> Config {
    let number = |name: &str| c[name].as_u64().unwrap() as usize;
    Config {
        hidden: number("hidden"),
        query_heads: number("query_heads"),
        head_width: number("head_width"),
        rotary_width: number("rotary_width"),
        group_size: number("group_size"),
        token_budget: number("token_budget"),
        max_tokens: number("max_tokens"),
        rms_epsilon: c["rms_epsilon"].as_f64().unwrap(),
    }
}

fn weights(case: &Value, c: Config, dtype: DType) -> Weights {
    let w = &case["weights"];
    Weights {
        query_key: tensor(
            &w["index_qk_proj.weight"],
            ((c.query_heads + 1) * c.head_width, c.hidden),
            dtype,
        ),
        query_norm: tensor(&w["q_layernorm.weight"], c.head_width, dtype),
        key_norm: tensor(&w["k_layernorm.weight"], c.head_width, dtype),
    }
}

struct Input {
    hidden: Tensor,
    cos: Tensor,
    sin: Tensor,
}

impl Input {
    fn new(data: &Value, rope: &Value, c: Config, dtype: DType) -> Self {
        let count = c.max_tokens;
        Self {
            hidden: tensor(&data["input"], (count, c.hidden), dtype),
            cos: tensor(&rope["cos"], (count, c.rotary_width), dtype),
            sin: tensor(&rope["sin"], (count, c.rotary_width), dtype),
        }
    }

    fn chunk(&self, offset: usize, length: usize) -> Self {
        Self {
            hidden: self.hidden.narrow(0, offset, length).unwrap(),
            cos: self.cos.narrow(0, offset, length).unwrap(),
            sin: self.sin.narrow(0, offset, length).unwrap(),
        }
    }

    fn run(&self, state: &mut State<'_>) -> Vec<Vec<i32>> {
        state
            .forward(&self.hidden, &self.cos, &self.sin)
            .unwrap()
            .to_vec2()
            .unwrap()
    }
}

fn state_values(state: &State<'_>) -> (usize, Vec<f32>, Vec<f32>) {
    (
        state.tokens,
        state.pooled.as_ref().map(contents).unwrap_or_default(),
        state.tail.as_ref().map(contents).unwrap_or_default(),
    )
}

fn compare_chunks(
    label: &str,
    state: &mut State<'_>,
    input: &Input,
    splits: &[usize],
    expected: &Value,
) -> Vec<Vec<i32>> {
    let mut offset = 0;
    let mut ids = Vec::new();
    for (step, &len) in splits.iter().enumerate() {
        let expect = &expected[step];
        let scores = expect["scores"].as_array().unwrap();
        let mut score_idx = 0;
        let mut stages = BTreeSet::new();
        let chunk = input.chunk(offset, len);
        let actual = state
            .forward_with(&chunk.hidden, &chunk.cos, &chunk.sin, |name, tensor| {
                let label = format!("{label}.{step}.{name}");
                if name == "scores" {
                    compare(&label, tensor, &scores[score_idx], true);
                    score_idx += 1;
                } else if let Some(expected) = expect.get(name) {
                    compare(&label, tensor, expected, false);
                    assert!(stages.insert(name));
                }
            })
            .unwrap();
        assert_eq!(score_idx, scores.len(), "{label}.{step} visible scores");
        for name in [
            "query",
            "raw_keys",
            "mean_f32",
            "mean_cast",
            "key_norm",
            "new_pooled",
        ] {
            assert_eq!(stages.contains(name), expect.get(name).is_some());
        }
        let actual_ids = actual.to_vec2::<i32>().unwrap();
        let expected_ids: Vec<Vec<i32>> = serde_json::from_value(expect["ids"].clone()).unwrap();
        assert_eq!(actual_ids, expected_ids, "{label}.{step} selected IDs");
        for (state_tensor, key) in [(&state.pooled, "cache"), (&state.tail, "tail")] {
            if let Some(expected) = expect.get(key) {
                match state_tensor {
                    Some(tensor) => {
                        compare(&format!("{label}.{step}.{key}"), tensor, expected, false)
                    }
                    None => assert!(expected.as_array().unwrap().is_empty()),
                }
            }
        }
        let group_size = state.indexer.config.group_size;
        offset += len;
        assert_eq!(state.tokens, offset);
        let rows = |tensor: &Option<Tensor>| tensor.as_ref().map_or(0, |t| t.dim(0).unwrap());
        assert_eq!(rows(&state.tail), offset % group_size);
        assert_eq!(rows(&state.pooled), offset / group_size);
        ids.extend(actual_ids);
    }
    ids
}

fn parity(name: &str, precision: &str, dtype: DType) {
    let data = fixture();
    let case = &data["cases"][name];
    let mode = &case[precision];
    let c = config(&case["config"]);
    let indexer = Indexer::new(c, weights(case, c, dtype)).unwrap();
    let input = Input::new(&data, &mode["rope"], c, dtype);
    let mut state = indexer.start();
    let full = compare_chunks("full", &mut state, &input, &[c.max_tokens], &mode["full"]);
    let full_state = state_values(&state);
    assert_eq!(full[2], [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2]);
    assert_eq!(&full[14][8..], [12, 13, 14]);
    assert_eq!(full[14][..8].iter().collect::<BTreeSet<_>>().len(), 8);
    assert!(full[14][..8].iter().all(|id| (0..12).contains(id)));

    state.reset();
    assert_eq!(state_values(&state), (0, vec![], vec![]));
    let cached = compare_chunks(
        "cached",
        &mut state,
        &input,
        &integers(&data["cached_splits"]),
        &mode["cached"],
    );
    assert_eq!(cached, full);
    let cached_state = state_values(&state);
    assert_eq!(cached_state.0, full_state.0);
    for (cached, full) in [
        (&cached_state.1, &full_state.1),
        (&cached_state.2, &full_state.2),
    ] {
        assert_eq!(cached.len(), full.len());
        assert!(cached.iter().zip(full).all(|(a, b)| (a - b).abs() <= 2e-6));
    }
    state.reset();
    let reset = compare_chunks(
        "reset",
        &mut state,
        &input,
        &integers(&data["reset_splits"]),
        &mode["reset"],
    );
    assert_eq!(reset, full[..reset.len()]);
}

#[test]
fn qwen4_qsa_diagnostic_fp32_reference() {
    parity("diagnostic", "f32", DType::F32);
}

#[test]
fn qwen4_qsa_diagnostic_bf16_reference() {
    parity("diagnostic", "bf16", DType::BF16);
}

#[test]
fn qwen4_qsa_target_width_fp32_reference() {
    parity("target", "f32", DType::F32);
}

#[test]
fn qwen4_qsa_target_width_bf16_reference() {
    parity("target", "bf16", DType::BF16);
}

#[test]
fn qwen4_qsa_cutoff_tie_prefers_older_groups_and_retains_tail() {
    let data = fixture();
    let case = &data["cases"]["diagnostic"];
    let c = config(&case["config"]);
    let mut w = weights(case, c, DType::F32);
    w.query_key = w.query_key.zeros_like().unwrap();
    let indexer = Indexer::new(c, w).unwrap();
    let input = Input::new(&data, &case["f32"]["rope"], c, DType::F32);
    let ids = input.run(&mut indexer.start());
    assert_eq!(ids[14], [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14]);
    let scores = vec![1.; 513];
    assert_eq!(
        ranked_groups(&scores, 2048 / 4).unwrap(),
        (0..512).collect::<Vec<_>>()
    );
    assert!(ranked_groups(&[1., f32::NAN], 1).is_err());
}

#[test]
fn qwen4_qsa_refusals_preserve_live_state_and_continuation() {
    let data = fixture();
    let case = &data["cases"]["diagnostic"];
    let c = config(&case["config"]);
    let dtype = DType::BF16;
    let w = || weights(case, c, dtype);
    for bad in [
        Config {
            rotary_width: 3,
            ..c
        },
        Config { group_size: 0, ..c },
        Config {
            token_budget: usize::MAX,
            ..c
        },
    ] {
        assert!(Indexer::new(bad, w()).is_err());
    }
    let mut wrong = w();
    wrong.key_norm = wrong.key_norm.to_dtype(DType::F32).unwrap();
    assert!(Indexer::new(c, wrong).is_err());
    let indexer = Indexer::new(c, w()).unwrap();
    let input = Input::new(&data, &case["bf16"]["rope"], c, dtype);
    let mut candidate = indexer.start();
    let mut control = indexer.start();
    let prefill = input.chunk(0, 7);
    assert_eq!(prefill.run(&mut candidate), prefill.run(&mut control));
    let before = state_values(&candidate);
    assert!(candidate
        .forward(&input.hidden, &input.cos, &input.sin)
        .is_err());
    assert!(candidate
        .forward(&prefill.hidden, &prefill.cos, &prefill.hidden)
        .is_err());
    assert_eq!(state_values(&candidate), before);
    let next = input.chunk(7, 8);
    assert_eq!(next.run(&mut candidate), next.run(&mut control));
    assert_eq!(state_values(&candidate), state_values(&control));
}
