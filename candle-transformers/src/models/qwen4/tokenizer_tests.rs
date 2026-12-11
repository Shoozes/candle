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
