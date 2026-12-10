//! Parent-only search for prompts that naturally select the pinned expert on decode.

use super::{generate_greedy, gguf_ternary, Limits, Model};
use crate::models::qwen4::tokenizer::Tokenizer;
use candle::{Error, Result};
use serde::Deserialize;
use serde_json::json;
use std::{fs, path::PathBuf};

#[derive(Deserialize)]
struct Probe {
    assets: PathBuf,
    vocab: PathBuf,
    tokenizer_config: PathBuf,
    context: usize,
    prompts: Vec<Prompt>,
}

#[derive(Deserialize)]
struct Prompt {
    id: String,
    prompt: String,
    max_new_tokens: usize,
}

#[test]
#[ignore = "requires the authenticated GSQ-RCO pair and a bounded Windows CPU Job"]
fn find_parent_decode_routes() -> Result<()> {
    let path = std::env::var_os("CANDLE_QWEN4_DECODE_PROBE")
        .ok_or_else(|| Error::msg("CANDLE_QWEN4_DECODE_PROBE is required"))?;
    let probe: Probe = serde_json::from_slice(&fs::read(path)?).map_err(Error::wrap)?;
    let tokenizer = Tokenizer::load(&probe.vocab, &probe.tokenizer_config)?;
    let mut model = Model::open_gsq_rco(
        &probe.assets,
        Limits {
            max_tokens: probe.context,
            max_chunk_tokens: 5,
            max_bytes: 5 * 1024 * 1024 * 1024,
        },
    )?;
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
        let answer = generate_greedy(
            &prompt_ids,
            case.max_new_tokens,
            5,
            |tokens| {
                let start = session.position();
                let mut routes = None;
                let output = session.forward_observed(
                    tokens,
                    |layer, stage, value| {
                        if layer == gguf_ternary::LAYER && stage == "expert_ids" {
                            routes = Some(value.to_vec2::<u32>());
                        }
                    },
                    |_, _| Ok(()),
                )?;
                let routes = routes.ok_or_else(|| Error::msg("missing target layer routes"))??;
                assert_eq!(routes.len(), tokens.len());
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
            |_| Ok(()),
        )?;
        if decode_indices.is_empty() {
            misses += 1;
        } else {
            hits += 1;
        }
        println!(
            "decode_probe {}",
            json!({
                "id": case.id, "prompt_ids": prompt_ids, "generated_ids": answer.tokens,
                "eos": answer.stop_token, "prefill_indices": prefill_indices,
                "decode_indices": decode_indices,
            })
        );
        if hits >= 2 && misses >= 1 {
            break;
        }
    }
    println!("decode_probe_complete hits={hits} misses={misses}");
    Ok(())
}
