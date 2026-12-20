use super::*;

#[test]
fn qwen4_native_prompt_rejects_media_batches_and_conflicting_thinking() {
    for prompt in [
        r#"{"messages":[{"role":"user","content":[{"type":"image","url":"example"}]}]}"#,
        r#"{"messages":[[{"role":"user","content":"hello"}]]}"#,
        r#"{"messages":[{"role":"user","content":"hello"}],"enable_thinking":false,"reasoning_effort":"high"}"#,
    ] {
        assert!(chat::render(prompt).is_err());
    }
}

#[test]
#[ignore = "requires the pinned local vocabulary and tokenizer config"]
fn qwen4_native_tokenizer_matches_all_publisher_prompts() {
    #[derive(serde::Deserialize)]
    struct Fixtures {
        cases: std::collections::BTreeMap<String, Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        prompt: chat::Object,
        input_ids: Vec<u32>,
    }

    let vocab = std::env::var_os("CANDLE_QWEN4_TOKENIZER_VOCAB").expect("tokenizer vocabulary");
    let input = std::env::var_os("CANDLE_QWEN4_TOKENIZER_INPUTS").expect("pinned input directory");
    let config = Path::new(&input).join("checkpoint/tokenizer_config.json");
    let tokenizer = Tokenizer::load(Path::new(&vocab), &config).unwrap();
    assert_eq!(tokenizer.specials["<|endoftext|>"], PLE_HASH_EOS);
    assert_eq!(
        GENERATION_STOPS,
        [tokenizer.specials["<|im_end|>"], PLE_HASH_EOS]
    );
    let golden: Fixtures = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/tokenizer-golden.json"
    ))
    .unwrap();
    assert_eq!(golden.cases.len(), 10);
    let text = "Café 🌎";
    let byte_ids: Vec<_> = text.bytes().map(|b| tokenizer.ranks[&[b][..]]).collect();
    assert_eq!(tokenizer.decode(&byte_ids).unwrap(), text);
    assert_eq!(
        tokenizer.decode(&[tokenizer.ranks[&[0xf0][..]]]).unwrap(),
        "\u{fffd}"
    );
    assert_eq!(
        tokenizer.decode(&GENERATION_STOPS).unwrap(),
        "<|im_end|><|endoftext|>"
    );
    let protocol = tokenizer.specials["<|im_start|>"];
    let reserved = tokenizer.specials["<|reserved_token_248319|>"];
    assert!(!GENERATION_STOPS.contains(&protocol));
    assert!(Tokenizer::is_special_id(protocol));
    assert!(Tokenizer::is_special_id(reserved));
    assert!(!Tokenizer::is_special_id(tokenizer.ranks[&b"."[..]]));
    assert!(!Tokenizer::is_special_id(tokenizer.ranks[&b" today"[..]]));
    assert!(!Tokenizer::is_special_id(VOCAB));
    assert!(tokenizer.decode(&[VOCAB]).is_err());
    for (name, case) in golden.cases {
        let got = tokenizer
            .encode_prompt(&case.prompt.json().unwrap())
            .unwrap();
        for (position, (&a, &b)) in got.iter().zip(&case.input_ids).enumerate() {
            assert_eq!(a, b, "{name} token {position}");
        }
        assert_eq!(got.len(), case.input_ids.len(), "{name} length");
        if name == "publisher_readme" {
            assert_eq!(got.len(), 36);
        }
    }
}

#[test]
#[ignore = "requires the pinned vocabulary and retained completion fixtures"]
fn qwen4_native_json_compact_completion_replays_retained_refusal() -> Result<()> {
    use crate::models::qwen4::{
        json_object::{
            JsonCompletion, JsonObjectConstraint, JsonReason, JsonStatus, MAX_JSON_TOKENS,
        },
        model::serial::{generate_steps_with_refusal, Generation, GenerationStep},
    };
    use candle::{Device, Tensor};

    let fixture = |name: &str| -> Result<Vec<u8>> {
        let path = std::env::var_os(name).expect("completion fixture path");
        std::fs::read(path).map_err(Error::wrap)
    };
    let vocab = std::env::var_os("CANDLE_QWEN4_TOKENIZER_VOCAB").expect("tokenizer vocabulary");
    let input = std::env::var_os("CANDLE_QWEN4_TOKENIZER_INPUTS").expect("pinned input directory");
    let tokenizer = Tokenizer::load(
        Path::new(&vocab),
        &Path::new(&input).join("checkpoint/tokenizer_config.json"),
    )?;
    let prior_bytes = fixture("CANDLE_QWEN4_JSON_REFUSAL")?;
    let prior: Value = serde_json::from_slice(&prior_bytes).map_err(Error::wrap)?;
    let prior_ids: Vec<u32> =
        serde_json::from_value(prior["generated_token_ids"].clone()).map_err(Error::wrap)?;
    assert_eq!(prior_ids.len(), MAX_JSON_TOKENS);
    assert!(prior["text"].is_null() && prior["stop_token"].is_null());
    assert_eq!(prior["format_completion"]["reason"], "token_limit");
    assert_eq!(prior["reset_verified"], true);
    assert_eq!(prior["request_context"]["position_before"], 0);
    assert_eq!(prior["request_context"]["prefix_reuse_enabled"], false);
    assert_eq!(prior["request_context"]["prefix_reused_tokens"], 0);
    let prior_text = tokenizer.decode(&prior_ids)?;
    assert!(serde_json::from_str::<Value>(&prior_text).is_err());

    // Replay the exact tokens with synthetic logits through native selection,
    // including a higher-scored EOS while the object is still incomplete.
    let replay = |ids: &[u32], limit: usize| -> Result<(Generation, JsonCompletion)> {
        let mut grammar = JsonObjectConstraint::default();
        let mut decision = 0;
        let (generation, refused) =
            generate_steps_with_refusal(&[1, 2, 3], limit, 2, true, |_, step| {
                if step == GenerationStep::Prefill {
                    return Ok((None, 0));
                }
                let token = ids[decision];
                decision += 1;
                let mut scores = vec![-10f32; tokenizer.vocabulary_len()];
                scores[token as usize] = 10.;
                if !GENERATION_STOPS.contains(&token) {
                    scores[GENERATION_STOPS[0] as usize] = 20.;
                }
                let logits = Tensor::from_vec(scores, tokenizer.vocabulary_len(), &Device::Cpu)?;
                let actual = grammar.choose_token(&logits, &tokenizer)?;
                assert_eq!(actual, Some(token), "decision {decision}");
                Ok((actual, 0))
            })?;
        assert_eq!(decision, ids.len());
        let completion = grammar.finish(&generation, refused, limit)?;
        Ok((generation, completion))
    };
    let (prior_generation, prior_completion) = replay(&prior_ids, MAX_JSON_TOKENS)?;
    assert_eq!(prior_generation.tokens, prior_ids);
    assert_eq!(prior_completion.status, JsonStatus::Refused);
    assert_eq!(prior_completion.reason, JsonReason::TokenLimit);
    assert!(!prior_completion.syntax_complete);
    assert_eq!(prior_completion.decision_count, MAX_JSON_TOKENS);
    assert!(prior_completion.stop_token.is_none());

    let compact_bytes = fixture("CANDLE_QWEN4_JSON_COMPACT")?;
    let compact = std::str::from_utf8(&compact_bytes).map_err(Error::wrap)?;
    assert!(serde_json::from_str::<Value>(compact)
        .map_err(Error::wrap)?
        .is_object());
    let mut compact_ids = Vec::new();
    tokenizer.ordinary(compact, &mut compact_ids)?;
    assert_eq!(tokenizer.decode(&compact_ids)?, compact);
    assert!(
        compact_ids.len() < MAX_JSON_TOKENS,
        "compact object leaves no EOS budget"
    );
    let (_, no_eos) = replay(&compact_ids, compact_ids.len())?;
    assert_eq!(no_eos.status, JsonStatus::Refused);
    assert_eq!(no_eos.reason, JsonReason::TokenLimit);
    assert!(no_eos.syntax_complete && no_eos.stop_token.is_none());

    compact_ids.push(GENERATION_STOPS[0]);
    let (generation, completion) = replay(&compact_ids, MAX_JSON_TOKENS)?;
    assert_eq!(tokenizer.decode(&generation.tokens)?, compact);
    assert_eq!(completion.status, JsonStatus::Complete);
    assert_eq!(completion.reason, JsonReason::Eos);
    assert!(completion.syntax_complete);
    assert_eq!(completion.stop_token, Some(GENERATION_STOPS[0]));
    assert_eq!(completion.decision_count, compact_ids.len());
    assert_eq!(
        replay(&prior_ids, MAX_JSON_TOKENS)?,
        (prior_generation, prior_completion)
    );
    assert_eq!(
        replay(&compact_ids, MAX_JSON_TOKENS)?,
        (generation, completion)
    );
    println!("compact_completion_replay {{\"refusal_decisions\":{},\"compact_decisions_including_eos\":{},\"headroom\":{},\"refusal_response_sha256\":\"{:x}\",\"decoded_refusal_sha256\":\"{:x}\",\"compact_sha256\":\"{:x}\"}}", MAX_JSON_TOKENS, compact_ids.len(), MAX_JSON_TOKENS - compact_ids.len(), Sha256::digest(&prior_bytes), Sha256::digest(prior_text.as_bytes()), Sha256::digest(&compact_bytes));
    Ok(())
}
