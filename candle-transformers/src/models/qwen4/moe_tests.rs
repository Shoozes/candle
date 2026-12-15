use super::*;
use half::bf16;
use serde_json::Value;

#[path = "moe_probe_tests.rs"]
mod probe;

const TOKENS: usize = 5;
const HIDDEN: usize = 3;
const EXPERTS: usize = 5;
const TOP_K: usize = 3;
const INTERMEDIATE: usize = 2;
const SHARED: usize = 3;

#[test]
fn gguf_router_orders_equal_winners_and_cutoff_ties_by_id() -> Result<()> {
    // A higher ID wins the first row. The following row ties across
    // both the retained prefix and the cutoff.
    let weight = Tensor::new(
        &[[0f32, 1.], [1., 1.], [2., 1.], [3., 2.], [4., 1.]],
        &Device::Cpu,
    )?;
    let input = Tensor::new(&[[1f32, 0.], [0., 1.]], &Device::Cpu)?;
    for top in 1..=5 {
        let route = Router::new(&weight, top, true)?.forward_gguf(&input)?;
        let ids = route.expert_ids.to_vec2::<u32>()?;
        assert_eq!(ids[0], [4, 3, 2, 1, 0][..top]);
        assert_eq!(ids[1], [3, 0, 1, 2, 4][..top]);
        let probs = route.probabilities.to_vec2::<f32>()?;
        for id in [1, 2, 4] {
            assert_eq!(probs[1][id].to_bits(), probs[1][0].to_bits());
        }
    }
    Ok(())
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/moe-golden.json"
    ))
    .unwrap()
}

fn numbers(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u32)
        .collect()
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn tensor<S: Into<candle::Shape>>(value: &Value, shape: S, dtype: DType) -> Tensor {
    Tensor::from_vec(floats(value), shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn compare(name: &str, actual: &Tensor, expected: &Value) {
    let actual_f32 = actual
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let expected = floats(expected);
    assert_eq!(actual_f32.len(), expected.len(), "{name}");
    for (index, (&got, want)) in actual_f32.iter().zip(expected).enumerate() {
        let equal = if actual.dtype() == DType::BF16 {
            bf16::from_f32(got)
                .to_bits()
                .abs_diff(bf16::from_f32(want).to_bits())
                <= 1
        } else {
            (got - want).abs() <= 2e-6
        };
        assert!(
            equal,
            "{name}[{index}] {:?}: {got} != {want}",
            actual.dtype()
        );
    }
}

fn golden_block(data: &Value, dtype: DType, renormalize: bool) -> Block {
    let w = &data["weights"];
    Block::new(
        Weights {
            router: tensor(&w["gate.weight"], (EXPERTS, HIDDEN), dtype),
            expert_gate_up: tensor(
                &w["experts.gate_up_proj"],
                (EXPERTS, 2 * INTERMEDIATE, HIDDEN),
                dtype,
            ),
            expert_down: tensor(
                &w["experts.down_proj"],
                (EXPERTS, HIDDEN, INTERMEDIATE),
                dtype,
            ),
            shared_gate: tensor(
                &w["shared_expert.gate_proj.weight"],
                (SHARED, HIDDEN),
                dtype,
            ),
            shared_up: tensor(&w["shared_expert.up_proj.weight"], (SHARED, HIDDEN), dtype),
            shared_down: tensor(
                &w["shared_expert.down_proj.weight"],
                (HIDDEN, SHARED),
                dtype,
            ),
            shared_router: tensor(&w["shared_expert_gate.weight"], (1, HIDDEN), dtype),
        },
        TOP_K,
        renormalize,
    )
    .unwrap()
}

#[test]
fn qwen4_moe_router_matches_pinned_ids_cutoff_and_both_renormalization_modes() {
    let data = fixture();
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let x = tensor(&data["input"], (TOKENS, HIDDEN), dtype);
        let gate = tensor(&data["weights"]["gate.weight"], (EXPERTS, HIDDEN), dtype);
        let mut first_weights = None;
        for (setting, renormalize) in [("plain", false), ("renormalized", true)] {
            let result = Router::new(&gate, TOP_K, renormalize)
                .unwrap()
                .forward(&x)
                .unwrap();
            let expected = &data[name][setting];
            compare("router logits", &result.logits, &expected["logits"]);
            assert_eq!(result.probabilities.dtype(), DType::F32);
            compare(
                "FP32 router probabilities",
                &result.probabilities,
                &expected["probabilities"],
            );
            assert_eq!(result.weights.dtype(), dtype);
            compare(
                "top-k weights",
                &result.weights,
                &expected["routing_weights"],
            );
            let ids = result.expert_ids.to_vec2::<u32>().unwrap();
            let expected_ids = expected["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(numbers)
                .collect::<Vec<_>>();
            assert_eq!(ids, expected_ids);
            let logits = result
                .logits
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let tied = dtype == DType::BF16;
            assert_eq!(logits[0][0] == logits[0][1], tied);
            assert_eq!(expected["cutoff_tied"].as_bool(), Some(tied));
            let chosen = if tied { 0 } else { 1 };
            assert_eq!(ids[0], vec![2, 3, chosen]);
            let weights = result
                .weights
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            if let Some(plain) = first_weights.take() {
                assert_ne!(plain, weights);
                for row in weights {
                    assert!(
                        (row.iter().sum::<f32>() - 1.0).abs() < if tied { 0.005 } else { 2e-6 }
                    );
                }
            } else {
                first_weights = Some(weights);
            }
        }
    }
}

#[test]
fn qwen4_moe_branches_and_merged_output_match_with_expert_id_accumulation() {
    let data = fixture();
    let mut distinguished_order = false;
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let input = tensor(&data["input"], (TOKENS, HIDDEN), dtype);
        for (setting, renormalize) in [("plain", false), ("renormalized", true)] {
            let expected = &data[name][setting];
            let block = golden_block(&data, dtype, renormalize);
            let route = block.router.forward(&input).unwrap();
            let ids = route.expert_ids.to_vec2::<u32>().unwrap();
            let weights = route
                .weights
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec2::<f32>()
                .unwrap();
            let mut ascending = Vec::new();
            let mut partial = [[[0.0; HIDDEN]; EXPERTS]; TOKENS];
            let (routed, packed) = block
                .routed(&input, &route, |expert, tokens, fused, down| {
                    ascending.push(expert);
                    let e = &expected["per_expert"][expert];
                    assert_eq!(tokens, numbers(&e["tokens"]));
                    compare("fused gate/up", fused, &e["fused"]);
                    compare("expert down", down, &e["down"]);
                    if dtype == DType::BF16 {
                        let rows = down.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                        for (&token, values) in tokens.iter().zip(rows) {
                            let token = token as usize;
                            let slot = ids[token]
                                .iter()
                                .position(|&id| id as usize == expert)
                                .unwrap();
                            for (channel, v) in values.into_iter().enumerate() {
                                partial[token][expert][channel] =
                                    bf16::from_f32(v * weights[token][slot]).to_f32();
                            }
                        }
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(packed, 0);
            assert_eq!(ascending, (0..EXPERTS).collect::<Vec<_>>());
            compare("routed output", &routed, &expected["routed"]);

            if dtype == DType::BF16 {
                let routed_f32 = routed
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap();
                for (token, actual_row) in routed_f32.iter().enumerate() {
                    let reduce = |order: &[u32]| {
                        let mut sum = [0.; HIDDEN];
                        for &id in order {
                            for (total, contribution) in
                                sum.iter_mut().zip(partial[token][id as usize])
                            {
                                *total = bf16::from_f32(*total + contribution).to_f32();
                            }
                        }
                        sum
                    };
                    let mut expert_order = ids[token].clone();
                    expert_order.sort_unstable();
                    assert_eq!(actual_row.as_slice(), reduce(&expert_order));
                    distinguished_order |= reduce(&expert_order) != reduce(&ids[token]);
                }
            }

            let (shared, gate, _) = block.shared(&input).unwrap();
            compare("shared output", &shared, &expected["shared"]);
            compare("shared sigmoid gate", &gate, &expected["shared_gate"]);
            compare(
                "gated shared output",
                &shared.broadcast_mul(&gate).unwrap(),
                &expected["gated_shared"],
            );
            compare(
                "merged MoE output",
                &block.forward(&input).unwrap(),
                &expected["combined"],
            );
        }
    }
    assert!(
        distinguished_order,
        "the BF16 fixture must distinguish expert order from score order"
    );
}

#[test]
fn qwen4_moe_direct_down_matches_default_cpu_projection() -> Result<()> {
    let matrix = |rows: usize, columns: usize, seed: usize| {
        let values = (0..rows * columns)
            .map(|i| bf16::from_f32(((i * seed % 1021) as f32 - 510.) / 512.))
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (rows, columns), &Device::Cpu)
    };
    let bits = |value: &Tensor| -> Result<Vec<u16>> {
        Ok(value
            .flatten_all()?
            .to_vec1::<bf16>()?
            .into_iter()
            .map(bf16::to_bits)
            .collect())
    };
    for width in [64, 512] {
        // Use a nonzero weight storage offset and an incomplete output tile.
        let weight = matrix(258, width, 31)?.narrow(0, 1, 257)?;
        let strided = weight.t()?.contiguous()?.t()?;
        for rows in [1, 2, 5] {
            let input = matrix(rows, width, 67)?;
            let actual = bf16_projection::down(&input, &weight)?;
            assert_eq!(actual.is_some(), bf16_projection::down_eligible(&weight));
            if let Some(actual) = actual {
                assert_eq!(
                    bits(&actual)?,
                    bits(&linear(&input, &transpose_f32(&weight)?)?)?
                );
            }
            assert!(bf16_projection::down(&input, &strided)?.is_none());
            let tracked = candle::Var::from_tensor(&input)?;
            assert!(bf16_projection::down(tracked.as_tensor(), &weight)?.is_none());
        }
    }
    Ok(())
}

#[test]
fn qwen4_moe_rejects_invalid_top_k_input_dtype_and_nonfinite_routing() {
    let data = fixture();
    let gate = tensor(
        &data["weights"]["gate.weight"],
        (EXPERTS, HIDDEN),
        DType::F32,
    );
    for k in [0, EXPERTS + 1] {
        assert!(Router::new(&gate, k, false)
            .unwrap_err()
            .to_string()
            .contains("top-k"));
    }
    let router = Router::new(&gate, TOP_K, true).unwrap();
    let wrong = Tensor::zeros((1, HIDDEN), DType::BF16, &Device::Cpu).unwrap();
    assert!(router
        .forward(&wrong)
        .unwrap_err()
        .to_string()
        .contains("MoE input"));
    let nonfinite = Tensor::new(&[[f32::NAN, 0., 0.]], &Device::Cpu).unwrap();
    assert!(router
        .forward(&nonfinite)
        .unwrap_err()
        .to_string()
        .contains("non-finite router"));
}
