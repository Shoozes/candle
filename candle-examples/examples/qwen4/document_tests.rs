use super::*;

fn chars(text: &str) -> Result<Vec<u32>> {
    Ok(text.chars().map(u32::from).collect())
}

#[test]
fn full_input_preserves_indentation_duplicates_and_ordinals() -> Result<()> {
    let (tokens, info) = encode(
        "\u{feff}  fn aé()\r\n  x\r\n\r\nb\r\n\r\nb\r\n".as_bytes(),
        "which?",
        false,
        999,
        chars,
    )?;
    assert_eq!(
        tokens,
        chars(&format!(
            "{INSTRUCTIONS}[S1]   fn aé()\n  x\n\n[S2] b\n\n[S3] b\n\nQuestion: which?"
        ))?
    );
    assert_eq!(info.ids, [1, 2, 3]);
    assert_eq!(info.report("")["retrieved"], false);
    assert_eq!(info.full_tokens, tokens.len());
    assert!(encode(b"unabridged", "question", false, 7, chars).is_err());
    Ok(())
}

#[test]
fn both_code_sources_survive_and_unknown_citations_are_flagged() -> Result<()> {
    let input = b"gdn_prefill.rs BLOCK = 64\n\nbf16_projection.rs DECODE_BLOCK = 512";
    let (tokens, info) = encode(input, "BLOCK and DECODE_BLOCK?", false, 1024, chars)?;
    let text: String = tokens.into_iter().filter_map(char::from_u32).collect();
    assert!(text.contains("[S1] gdn_prefill.rs BLOCK = 64"));
    assert!(text.contains("[S2] bf16_projection.rs DECODE_BLOCK = 512"));
    let report = info.report("64 [S1] 512 [S2] [S3]");
    assert_eq!(report["cited_source_ids"], json!([1, 2, 3]));
    assert_eq!(report["citations_outside_prompt"], json!([3]));
    Ok(())
}

#[test]
fn malformed_or_unbounded_documents_fail_closed() {
    for data in [b" \n\n\t".as_slice(), b"\xFF", b"a\0b"] {
        assert!(encode(data, "?", false, 999, chars).is_err());
    }
    assert!(encode(b"a", "  ", false, 999, chars).is_err());
    assert!(encode(&vec![b'x'; MAX_BYTES as usize + 1], "?", false, 999, chars).is_err());
    assert!(encode(
        "x\n\n".repeat(MAX_SOURCES + 1).as_bytes(),
        "?",
        false,
        999,
        chars
    )
    .is_err());
}

#[test]
fn cited_integer_changes_only_the_question_and_charges_its_full_budget() -> Result<()> {
    let doc = b"alpha=14\n\nbeta=63";
    let question = "What is beta?";
    let manual = "What is beta? Return just the integer and its source ID, like 7 [S12]. If it is not stated, return only UNKNOWN.";
    let (plain, _) = encode(doc, question, false, 1024, chars)?;
    let (expected, evidence) = encode(doc, manual, false, 1024, chars)?;
    assert!(plain.len() < expected.len());
    let (actual, annotated) = encode(doc, question, true, expected.len(), chars)?;
    assert_eq!(actual, expected);
    assert_eq!(annotated.ids, evidence.ids);
    assert_eq!(annotated.full_tokens, actual.len());
    assert_eq!(annotated.report("63 [S2]"), evidence.report("63 [S2]"));
    assert_eq!(encode(doc, manual, true, 1024, chars)?.0, actual);
    assert!(encode(doc, question, true, expected.len() - 1, chars).is_err());
    assert!(encode(doc, "  ", true, 1024, chars).is_err());
    Ok(())
}
