//! Parent-only search for prompts that naturally select the pinned expert on decode.

use super::{generate_greedy, gguf_ternary, Limits, Model};
use crate::models::qwen4::tokenizer::Tokenizer;
use candle::{DType, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Probe {
    assets: PathBuf,
    vocab: PathBuf,
    tokenizer_config: PathBuf,
    context: usize,
    #[serde(default)]
    content_only: bool,
    #[serde(default)]
    router_diagnostic: bool,
    prompts: Vec<Prompt>,
}

#[derive(Deserialize)]
struct Prompt {
    id: String,
    prompt: String,
    max_new_tokens: usize,
}

#[derive(Debug, PartialEq, Serialize)]
struct RouterMargin {
    rank: usize,
    probability: f32,
    eighth_probability: f32,
    margin_to_eighth: f32,
    selected: bool,
}

fn router_margin(scores: &[f32], winners: &[u32], target: u32) -> RouterMargin {
    assert_eq!(winners.len(), 8);
    assert!(scores.iter().all(|score| score.is_finite()));
    let probability = scores[target as usize];
    let eighth_probability = scores[winners[7] as usize];
    let rank = 1 + scores
        .iter()
        .enumerate()
        .filter(|&(expert, score)| {
            score
                .total_cmp(&probability)
                .then_with(|| (target as usize).cmp(&expert))
                .is_gt()
        })
        .count();
    let selected = winners.contains(&target);
    assert_eq!(selected, rank <= winners.len());
    RouterMargin {
        rank,
        probability,
        eighth_probability,
        margin_to_eighth: probability - eighth_probability,
        selected,
    }
}

#[test]
fn reports_prenormalized_margin_and_lower_id_ties() {
    let winners = [0, 1, 2, 3, 4, 5, 6, 7];
    let scores = [
        0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0,
    ];
    let eighth = router_margin(&scores, &winners, 7);
    assert_eq!(
        (eighth.rank, eighth.margin_to_eighth, eighth.selected),
        (8, 0.0, true)
    );
    let ninth = router_margin(&scores, &winners, 8);
    assert_eq!(
        (ninth.rank, ninth.margin_to_eighth, ninth.selected),
        (9, 0.0, false)
    );
    assert_eq!(
        router_margin(&scores, &winners, 9).margin_to_eighth,
        -0.0625
    );
    assert_eq!(router_margin(&scores, &winners, 0).margin_to_eighth, 0.0625);
}

#[test]
#[ignore = "requires the authenticated GSQ-RCO pair and a bounded Windows CPU Job"]
fn find_parent_decode_routes() -> Result<()> {
    run_probe(None)
}

#[test]
#[ignore = "requires the sealed cohort, sidecar, and bounded Windows CPU Job"]
fn trace_sealed_sidecar_decode_routes() -> Result<()> {
    let sidecar = std::env::var_os("CANDLE_QWEN4_TERNARY_EXPERT_TRACE")
        .ok_or_else(|| Error::msg("CANDLE_QWEN4_TERNARY_EXPERT_TRACE is required"))?;
    run_probe(Some(Path::new(&sidecar)))
}

fn run_probe(sidecar: Option<&Path>) -> Result<()> {
    let path = std::env::var_os("CANDLE_QWEN4_DECODE_PROBE")
        .ok_or_else(|| Error::msg("CANDLE_QWEN4_DECODE_PROBE is required"))?;
    let probe: Probe = serde_json::from_slice(&fs::read(path)?).map_err(Error::wrap)?;
    assert!(!probe.router_diagnostic || sidecar.is_none());
    let tokenizer = Tokenizer::load(&probe.vocab, &probe.tokenizer_config)?;
    assert!((1..=24).contains(&probe.prompts.len()));
    let limits = Limits {
        max_tokens: probe.context,
        max_chunk_tokens: 5,
        max_bytes: 5 * 1024 * 1024 * 1024,
    };
    let mut model = match sidecar {
        Some(path) => Model::open_gsq_rco_with_ternary_expert(&probe.assets, path, limits)?,
        None => Model::open_gsq_rco(&probe.assets, limits)?,
    };
    let mut session = model.start()?;
    let mut hits = 0;
    let mut misses = 0;
    for case in probe.prompts {
        let prompt_ids = tokenizer.encode_prompt(
            &json!({
                "messages": [{"role": "user", "content": case.prompt}],
                "enable_thinking": false,
            })
            .to_string(),
        )?;
        assert!(prompt_ids.len() + case.max_new_tokens <= probe.context);
        session.reset()?;
        let mut prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();
        let mut prefill_calls = 0;
        let mut decode_call_indices = Vec::new();
        let mut logit_sha256 = Vec::new();
        let mut decode_margins = Vec::new();
        let answer = generate_greedy(
            &prompt_ids,
            case.max_new_tokens,
            5,
            |tokens| {
                let start = session.position();
                let mut routes = None;
                let mut probabilities = None;
                let measure_row = probe.router_diagnostic && start >= prompt_ids.len();
                let output = session.forward_observed(
                    tokens,
                    |layer, stage, value| {
                        if layer == gguf_ternary::LAYER {
                            match stage {
                                "expert_ids" => routes = Some(value.to_vec2::<u32>()),
                                "router_probabilities" if measure_row => {
                                    probabilities = Some(value.to_vec2::<f32>());
                                }
                                _ => {}
                            }
                        }
                    },
                    |_, _| Ok(()),
                )?;
                let routes = routes.ok_or_else(|| Error::msg("missing target layer routes"))??;
                assert_eq!(routes.len(), tokens.len());
                let calls = session.ternary_expert_dispatches();
                if start < prompt_ids.len() {
                    prefill_calls += calls;
                } else {
                    assert_eq!(tokens.len(), 1);
                    assert!(calls <= 1);
                    if calls == 1 {
                        decode_call_indices.push(start);
                    }
                }
                if measure_row {
                    let scores = probabilities
                        .ok_or_else(|| Error::msg("missing target layer probabilities"))??;
                    assert_eq!(scores.len(), 1);
                    let margin = router_margin(&scores[0], &routes[0], gguf_ternary::EXPERT);
                    decode_margins.push((start, margin));
                }
                for (index, row) in routes.iter().enumerate() {
                    if row.contains(&gguf_ternary::EXPERT) {
                        let position = start + index;
                        if position < prompt_ids.len() {
                            prefill_indices.push(position);
                        } else {
                            decode_indices.push(position);
                        }
                    }
                }
                Ok((output, 0))
            },
            |logits| {
                let mut hash = Sha256::new();
                for value in logits.to_dtype(DType::F32)?.to_vec1::<f32>()? {
                    hash.update(value.to_le_bytes());
                }
                logit_sha256.push(format!("{:x}", hash.finalize()));
                Ok(())
            },
        )?;
        let content: Vec<_> = answer
            .tokens
            .iter()
            .map(|&token| {
                tokenizer
                    .decode(&[token])
                    .map(|text| text.bytes().any(|byte| byte.is_ascii_alphanumeric()))
            })
            .collect::<Result<_>>()?;
        let has_two_content_tokens = content.iter().filter(|&&is_content| is_content).count() >= 2;
        let content_hits: Vec<_> = decode_indices
            .iter()
            .copied()
            .filter(|position| {
                has_two_content_tokens
                    && content
                        .get(position - prompt_ids.len() + 1)
                        .copied()
                        .unwrap_or(false)
            })
            .collect();
        if decode_indices.is_empty() {
            misses += 1;
        } else if !probe.content_only || !content_hits.is_empty() {
            hits += 1;
        }
        let mut record = json!({
            "id": case.id, "prompt_ids": prompt_ids, "generated_ids": answer.tokens,
            "eos": answer.stop_token, "prefill_indices": prefill_indices,
            "decode_indices": decode_indices,
            "content_decode_indices": content_hits,
            "prefill_calls": prefill_calls, "decode_call_indices": decode_call_indices,
            "logits_sha256": logit_sha256,
        });
        if probe.router_diagnostic {
            let decisions: Vec<_> = answer
                .tokens
                .iter()
                .copied()
                .chain(answer.stop_token)
                .collect();
            let rows = decode_margins
                .into_iter()
                .map(|(position, margin)| {
                    let row = position - prompt_ids.len() + 1;
                    json!({
                        "input_position": position,
                        "decision_row": row,
                        "next_token": decisions[row],
                        "router": margin,
                    })
                })
                .collect::<Vec<_>>();
            record["decode_router_rows"] = json!(rows);
        }
        println!("decode_probe {record}");
        if !probe.router_diagnostic && sidecar.is_none() && hits >= 2 && misses >= 1 {
            break;
        }
    }
    println!("decode_probe_complete hits={hits} misses={misses}");
    Ok(())
}
