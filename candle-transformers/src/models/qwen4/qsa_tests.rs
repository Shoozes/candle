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

fn numeric_case(dtype: DType, projection: &[f32; 8], scale: f32) -> (Config, Weights) {
    let cpu = &Device::Cpu;
    let tensor = |data: &[f32]| Tensor::new(data, cpu).unwrap().to_dtype(dtype).unwrap();
    (
        Config {
            hidden: 2,
            query_heads: 1,
            head_width: 2,
            rotary_width: 2,
            group_size: 4,
            token_budget: 4,
            max_tokens: 8,
            rms_epsilon: 1e-6,
        },
        Weights {
            query_key: tensor(projection).reshape((4, 2)).unwrap(),
            query_norm: tensor(&[scale, scale]),
            key_norm: tensor(&[scale, scale]),
        },
    )
}

fn numeric_chunk(rows: &[[f32; 2]], dtype: DType) -> Input {
    let len = rows.len();
    let cpu = &Device::Cpu;
    Input {
        hidden: Tensor::from_iter(rows.iter().flatten().copied(), cpu)
            .unwrap()
            .reshape((len, 2))
            .unwrap()
            .to_dtype(dtype)
            .unwrap(),
        cos: Tensor::ones((len, 2), dtype, cpu).unwrap(),
        sin: Tensor::zeros((len, 2), dtype, cpu).unwrap(),
    }
}

fn reject_chunk_without_progress(
    indexer: &Indexer,
    prefix: Option<Input>,
    bad: &Input,
    valid: &Input,
    stage: &str,
) {
    let mut candidate = indexer.start();
    let mut control = indexer.start();
    if let Some(prefix) = prefix {
        assert_eq!(prefix.run(&mut candidate), prefix.run(&mut control));
    }
    let before = state_values(&candidate);
    let error = candidate
        .forward(&bad.hidden, &bad.cos, &bad.sin)
        .unwrap_err();
    assert!(error.to_string().contains(stage), "{error}");
    assert_eq!(state_values(&candidate), before);
    assert_eq!(valid.run(&mut candidate), valid.run(&mut control));
    assert_eq!(state_values(&candidate), state_values(&control));
}

#[test]
fn qwen4_qsa_rejects_nonfinite_tail_inputs_and_weights() {
    for dtype in [DType::F32, DType::BF16] {
        let projection = [1., 0., 1., 0., 0., 1., 0., -1.];
        let (config, mut weights) = numeric_case(dtype, &projection, 0.);
        weights.key_norm = Tensor::new(&[f32::INFINITY, 0.], &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        assert!(Indexer::new(config, weights)
            .unwrap_err()
            .to_string()
            .contains("key norm weight"));
        let (_, weights) = numeric_case(dtype, &projection, 0.);
        let indexer = Indexer::new(config, weights).unwrap();
        let valid = numeric_chunk(&[[0., 1.]], dtype);
        let bad = numeric_chunk(&[[f32::NAN, 1.]], dtype);
        reject_chunk_without_progress(&indexer, None, &bad, &valid, "hidden input");
        let mut bad_rope = numeric_chunk(&[[0., 1.]], dtype);
        bad_rope.sin = Tensor::new(&[[0., f32::INFINITY]], &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let prefix = numeric_chunk(&[[0., 1.]; 2], dtype);
        reject_chunk_without_progress(&indexer, Some(prefix), &bad_rope, &valid, "QSA sine");
    }
}

#[test]
fn qwen4_qsa_rejects_finite_projection_and_raw_dot_overflow() {
    for dtype in [DType::F32, DType::BF16] {
        let (config, weights) = numeric_case(dtype, &[2e38, 0., 0., 0., 0., 1., 0., 1.], 0.);
        let indexer = Indexer::new(config, weights).unwrap();
        let valid = numeric_chunk(&[[0., 1.]], dtype);
        let bad = numeric_chunk(&[[4., 1.]], dtype);
        reject_chunk_without_progress(&indexer, None, &bad, &valid, "query/key projection");

        // Every projected and normalized lane is finite. The products of
        // opposing keys overflow before the ReLU would hide the NaN.
        let (config, weights) = numeric_case(dtype, &[1., 0., 1., 0., 0., 1., 0., -1.], 1e20);
        let indexer = Indexer::new(config, weights).unwrap();
        let prefix = numeric_chunk(&[[0., 1.]; 4], dtype);
        let bad = numeric_chunk(&[[1., 0.]], dtype);
        reject_chunk_without_progress(
            &indexer,
            Some(prefix),
            &bad,
            &valid,
            "raw group dot product",
        );
    }
}

#[test]
fn long_group_selection_keeps_full_sort_order_and_refuses_nonfinite_losers() {
    for n in [0, 1, 513, 1024, 1025, 8192, 16384] {
        let mut scores: Vec<f32> = (0..n)
            .map(|i| match i % 11 {
                0 => -0.0,
                1 => 0.0,
                _ => (i * 277 % 7919 % 37) as f32,
            })
            .collect();
        let mut reference: Vec<_> = (0..n).collect();
        reference.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        for budget in [0, 1, 512, n, n + 1] {
            assert_eq!(
                ranked_groups(&scores, budget).unwrap(),
                reference[..n.min(budget)]
            );
        }
        if n != 0 {
            scores[n - 1] = f32::NEG_INFINITY;
            assert!(ranked_groups(&scores, 1).is_err());
        }
    }
}

#[test]
fn parallel_group_scores_match_serial_causal_rows_including_a_short_tail() -> Result<()> {
    for (past, n, head_width) in [
        (4091, 19, 32),
        (0, 71, 128),
        (255, 64, 128),
        (259, 64, 128),
        (8189, 64, 128),
    ] {
        compare_scoring(past, n, head_width)?;
    }
    Ok(())
}

fn compare_scoring(past: usize, n: usize, head_width: usize) -> Result<()> {
    let c = Config {
        hidden: 128,
        query_heads: 4,
        head_width,
        rotary_width: 16,
        group_size: 4,
        token_budget: 128,
        max_tokens: past + n,
        rms_epsilon: 1e-6,
    };
    let matrix = |rows: usize| {
        Tensor::from_vec(
            (0..rows * c.head_width)
                .map(|i| ((i * 31 % 331) as f32 - 165.) / 157.)
                .collect(),
            (rows, c.head_width),
            &Device::Cpu,
        )
    };
    let q = matrix(n * c.query_heads)?.reshape((n, c.query_heads, c.head_width))?;
    let pooled = matrix((past + n) / c.group_size)?.t()?;
    let rank = Scoring {
        past,
        query: &q,
        keys: Some(&pooled),
        config: c,
        #[cfg(feature = "cuda")]
        resident: false,
    };
    let width = c.token_budget + c.group_size - 1;
    let run = |rank: &Scoring<'_>, batch: usize| -> Result<_> {
        let mut scores = Vec::new();
        let mut ids = vec![-1; n * width];
        rank.fill(&mut ids, width, batch, |name, x| {
            assert_eq!(name, "scores");
            scores.push(
                contents(x)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            );
        })?;
        let skip = (c.group_size - 1).saturating_sub(past);
        assert_eq!(scores.len(), n - skip);
        for (i, row) in ids.chunks_exact(width).enumerate() {
            if i >= skip {
                assert_eq!(scores[i - skip].len(), (past + i + 1) / c.group_size);
            }
            assert!(row.iter().all(|&id| id < (past + i + 1) as i32));
        }
        Ok((ids, scores))
    };
    let count = scoring_rows(n);
    assert!(count > 1);
    let (ids, scores) = run(&rank, count)?;
    let (expected_ids, expected_scores) = run(&rank, 1)?;
    for (i, (actual, expected)) in scores.iter().zip(&expected_scores).enumerate() {
        assert_eq!(actual, expected, "past {past}, score row {i}");
    }
    for (i, (actual, expected)) in ids
        .chunks_exact(width)
        .zip(expected_ids.chunks_exact(width))
        .enumerate()
    {
        assert_eq!(actual, expected, "past {past}, selected row {i}");
    }
    #[cfg(feature = "cuda")]
    {
        let resident = Scoring {
            resident: true,
            ..rank
        };
        assert_eq!(run(&resident, count)?, (ids, scores));
    }
    Ok(())
}

#[test]
fn resident_scores_respect_strides_visibility_and_nonfinite_refusal() -> Result<()> {
    let data = [
        -1.,
        -0.,
        1.,
        f32::NAN,
        1.,
        0.,
        -1.,
        f32::INFINITY,
        1.,
        0.,
        1.,
        f32::NEG_INFINITY,
    ];
    let wide = Tensor::from_slice(&data, (3, 4), &Device::Cpu)?;
    let visible = wide.narrow(1, 0, 3)?;
    for width in [32, 96, 128] {
        let expected = (visible.relu()?.sum(0)? / (width as f64).sqrt())?;
        let values = resident_scores(&visible, width)?;
        assert!(values
            .iter()
            .zip(contents(&expected))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(ranked_groups(&values, 1)?, [0]);
    }
    assert!(resident_scores(&wide, 128).is_err());
    assert!(resident_scores(&wide.t()?, 128).is_err());
    let overflow = Tensor::full(f32::MAX, (2, 1), &Device::Cpu)?;
    assert!(ranked_groups(&resident_scores(&overflow, 128)?, 1).is_err());
    Ok(())
}
