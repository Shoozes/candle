//! Bounded Qwen4 tests for parent routing and sealed sidecar dispatch.

use super::{generate_greedy, gguf_ternary, Limits, Model, Ptq1ExpertProfile};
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
    #[serde(default)]
    route_census: bool,
    parent_expert_id: Option<u32>,
    sidecar_expert_id: Option<u32>,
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

fn ordinary_content(
    generated: &[u32],
    decode: impl Fn(u32) -> Result<String>,
) -> Result<Vec<bool>> {
    generated
        .iter()
        .map(|&token| {
            if Tokenizer::is_special_id(token) {
                return Ok(false);
            }
            decode(token).map(|text| text.bytes().any(|byte| byte.is_ascii_alphanumeric()))
        })
        .collect()
}

fn content_decode_indices(
    content: &[bool],
    prompt_len: usize,
    routed_positions: &[usize],
) -> Vec<usize> {
    if content.iter().filter(|&&is_content| is_content).count() < 2 {
        return Vec::new();
    }
    routed_positions
        .iter()
        .copied()
        .filter(|&position| content.get(position - prompt_len + 1).copied() == Some(true))
        .collect()
}

fn parent_target(expert: Option<u32>, has_sidecar: bool) -> Result<u32> {
    if let Some(expert) = expert {
        if has_sidecar {
            candle::bail!("parent_expert_id requires a parent-only probe");
        }
        Ptq1ExpertProfile::try_from(expert)?;
    }
    Ok(expert.unwrap_or(gguf_ternary::EXPERT))
}

fn screen_coverage(
    decode_steps: usize,
    routed: &[usize],
    content: &[usize],
    content_only: bool,
) -> (bool, bool) {
    let hit = if content_only {
        !content.is_empty()
    } else {
        !routed.is_empty()
    };
    let miss = decode_steps > 0 && routed.is_empty();
    (hit, miss)
}

#[test]
fn parent_screen_selects_103_without_changing_the_default() -> Result<()> {
    let routes = [0, 1, 2, 3, 4, 5, 6, 103];
    let mut scores = [0.0; 256];
    for &expert in &routes {
        scores[expert as usize] = 1.0;
    }
    assert!(router_margin(&scores, &routes, parent_target(Some(103), false)?).selected);
    assert!(!router_margin(&scores, &routes, parent_target(None, false)?).selected);
    assert!(parent_target(Some(103), true).is_err());
    assert!(parent_target(Some(104), false).is_err());
    Ok(())
}

#[test]
fn screen_miss_requires_an_exercised_decode() {
    assert_eq!(screen_coverage(0, &[], &[], true), (false, false));
    assert_eq!(screen_coverage(1, &[], &[], true), (false, true));
    assert_eq!(screen_coverage(1, &[4], &[], true), (false, false));
    assert_eq!(screen_coverage(1, &[4], &[], false), (true, false));
    assert_eq!(screen_coverage(1, &[4], &[4], true), (true, false));
}

#[test]
fn excludes_protocol_and_reserved_ids_from_content_decisions() -> Result<()> {
    const WORD: u32 = 3242;
    const PERIOD: u32 = 13;
    const NONTERMINAL_PROTOCOL: u32 = 248045;
    const RESERVED: u32 = 248319;
    let decode = |id| {
        Ok(match id {
            WORD => " today",
            PERIOD => ".",
            NONTERMINAL_PROTOCOL => "<|im_start|>",
            RESERVED => "<|reserved_token_248319|>",
            _ => unreachable!(),
        }
        .to_owned())
    };
    assert!(content_decode_indices(
        &ordinary_content(&[WORD, NONTERMINAL_PROTOCOL], decode)?,
        4,
        &[4]
    )
    .is_empty());
    assert!(
        content_decode_indices(&ordinary_content(&[WORD, RESERVED], decode)?, 4, &[4]).is_empty()
    );
    let ordinary = ordinary_content(
        &[WORD, PERIOD, NONTERMINAL_PROTOCOL, RESERVED, WORD],
        decode,
    )?;
    assert_eq!(ordinary, [true, false, false, false, true]);
    assert_eq!(content_decode_indices(&ordinary, 4, &[4, 5, 6, 7]), [7]);
    Ok(())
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
    assert!(!probe.route_census || probe.router_diagnostic);
    assert!(probe.sidecar_expert_id.is_none() || sidecar.is_some());
    let parent_target = parent_target(probe.parent_expert_id, sidecar.is_some())?;
    let tokenizer = Tokenizer::load(&probe.vocab, &probe.tokenizer_config)?;
    assert!((1..=24).contains(&probe.prompts.len()));
    let limits = Limits {
        max_tokens: probe.context,
        max_chunk_tokens: 5,
        max_bytes: 5 * 1024 * 1024 * 1024,
    };
    let mut model = match sidecar {
        Some(path) => Model::open_gsq_rco_with_ternary_expert_profile(
            &probe.assets,
            path,
            limits,
            Ptq1ExpertProfile::try_from(probe.sidecar_expert_id.unwrap_or(gguf_ternary::EXPERT))?,
        )?,
        None => Model::open_gsq_rco(&probe.assets, limits)?,
    };
    let sidecar_identity = model.ternary_expert_identity();
    let target = sidecar_identity.map_or(parent_target, |(_, expert, _)| expert);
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
        let mut decode_steps = 0;
        let mut decode_call_indices = Vec::new();
        let mut logit_sha256 = Vec::new();
        let mut decode_diagnostics = Vec::new();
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
                    decode_steps += 1;
                    if calls == 1 {
                        decode_call_indices.push(start);
                    }
                }
                if measure_row {
                    let scores = probabilities
                        .ok_or_else(|| Error::msg("missing target layer probabilities"))??;
                    assert_eq!(scores.len(), 1);
                    let margin = router_margin(&scores[0], &routes[0], target);
                    let selections = probe.route_census.then(|| routes[0].clone());
                    decode_diagnostics.push((start, margin, selections));
                }
                for (index, row) in routes.iter().enumerate() {
                    if row.contains(&target) {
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
        let ordinary = ordinary_content(&answer.tokens, |token| tokenizer.decode(&[token]))?;
        let content_hits = content_decode_indices(&ordinary, prompt_ids.len(), &decode_indices);
        let (hit, miss) = screen_coverage(
            decode_steps,
            &decode_indices,
            &content_hits,
            probe.content_only,
        );
        hits += usize::from(hit);
        misses += usize::from(miss);
        let mut record = json!({
            "id": case.id, "prompt_ids": prompt_ids, "generated_ids": answer.tokens,
            "eos": answer.stop_token, "prefill_indices": prefill_indices,
            "decode_indices": decode_indices,
            "content_decode_indices": content_hits,
            "prefill_calls": prefill_calls, "decode_call_indices": decode_call_indices,
            "logits_sha256": logit_sha256,
        });
        if probe.parent_expert_id.is_some() {
            record["parent_expert_id"] = json!(target);
            record["decode_steps"] = json!(decode_steps);
        }
        if let (Some(_), Some((layer, expert, sha256))) =
            (probe.sidecar_expert_id, sidecar_identity)
        {
            record["ternary_expert"] = json!({"layer": layer, "expert": expert, "sha256": sha256});
        }
        if probe.router_diagnostic {
            let decisions: Vec<_> = answer
                .tokens
                .iter()
                .copied()
                .chain(answer.stop_token)
                .collect();
            let rows = decode_diagnostics
                .into_iter()
                .map(|(position, margin, selections)| {
                    let row = position - prompt_ids.len() + 1;
                    let mut decision = json!({
                        "input_position": position,
                        "decision_row": row,
                        "next_token": decisions[row],
                        "router": margin,
                    });
                    if let Some(selections) = selections {
                        decision["selected_experts"] = json!(selections);
                        decision["is_ordinary_content"] =
                            json!(ordinary.get(row).copied().unwrap_or(false));
                        decision["logits_sha256"] = json!(logit_sha256[row]);
                    }
                    decision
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
