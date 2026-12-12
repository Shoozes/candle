use super::*;
use serde_json::Value;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn hybrid_ple_golden() -> Result<()> {
    let gpu = crate::models::qwen4::gguf_hybrid::Hybrid::new(&candle::Device::new_cuda(0)?)?;
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    for case in fixture["cases"].as_array().unwrap() {
        let input = tokens(&case["input_ids"]);
        let mut cpu = layout.new_state()?;
        let mut cuda = layout.new_state()?;
        for width in [1, 3, 5] {
            cpu.reset();
            cuda.reset();
            let mut rows = vec![];
            for chunk in input.chunks(width) {
                assert!(cuda.preview_cuda(&[u32::MAX], &gpu).is_err());
                let (actual, next) = cuda.preview_cuda(chunk, &gpu)?;
                assert_eq!(actual, cpu.hash_chunk(chunk)?);
                rows.extend(actual);
                cuda = next;
                assert_eq!(cuda.history(), cpu.history());
            }
            assert_eq!(rows, flattened(&case["expected_ids"]));
        }
    }
    assert!(gpu.snapshot().hashes > 0);
    Ok(())
}

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/ngram-golden.json"
    ))
    .unwrap()
}

fn numbers(value: &Value) -> Vec<u64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect()
}

fn tokens(value: &Value) -> Vec<u32> {
    numbers(value)
        .into_iter()
        .map(|v| u32::try_from(v).unwrap())
        .collect()
}

fn flattened(value: &Value) -> Vec<u64> {
    value.as_array().unwrap().iter().flat_map(numbers).collect()
}

fn limits() -> Limits {
    Limits {
        max_ngram_size: 8,
        max_heads: 64,
        max_shards: 512,
        max_row_width: 1024,
        max_chunk_tokens: 32,
        max_output_ids: 2048,
    }
}

fn parts(value: &Value) -> (Config, Constants) {
    let config = Config {
        vocab_size: value["unigram_vocab_size"].as_u64().unwrap() as u32,
        eos_token_id: value["hash_eos_token_id"].as_u64().unwrap() as u32,
        ngram_size: value["ngram_size"].as_u64().unwrap() as usize,
        heads_per_ngram: value["heads_per_ngram"].as_u64().unwrap() as usize,
        row_width: value["row_width"].as_u64().unwrap() as usize,
        padded_rows: value["padded_vocab_size"].as_u64().unwrap(),
        shard_count: value["split_parts"].as_u64().unwrap() as usize,
    };
    let constants = Constants {
        multipliers: numbers(&value["layer_multipliers"]),
        head_vocab_sizes: numbers(&value["head_vocab_sizes"]),
        head_offsets: numbers(&value["head_offsets"]),
    };
    (config, constants)
}

fn layout(value: &Value) -> Layout {
    let (config, constants) = parts(value);
    Layout::new(config, constants, limits()).unwrap()
}

fn gguf_metadata(config: &Config, constants: Constants) -> HashMap<String, super::Value> {
    use super::Value as Gguf;
    let mut output = HashMap::from([
        (
            "general.architecture".into(),
            Gguf::String("qwen4exp".into()),
        ),
        (
            "qwen4exp.ple.ngram_size".into(),
            Gguf::U32(config.ngram_size as u32),
        ),
        (
            "qwen4exp.ple.heads_per_ngram".into(),
            Gguf::U32(config.heads_per_ngram as u32),
        ),
        (
            "qwen4exp.ple.eos_token_id".into(),
            Gguf::U32(config.eos_token_id),
        ),
        (
            "qwen4exp.embedding_length_per_layer_input".into(),
            Gguf::U32(config.row_width as u32),
        ),
    ]);
    for (key, values) in [
        ("qwen4exp.ple.layer_multipliers", constants.multipliers),
        ("qwen4exp.ple.head_vocab_sizes", constants.head_vocab_sizes),
        ("qwen4exp.ple.head_offsets", constants.head_offsets),
    ] {
        output.insert(
            key.into(),
            Gguf::Array(values.into_iter().map(Gguf::U64).collect()),
        );
    }
    output
}

#[test]
fn qwen4_gguf_ple_hash_matches_pinned_integer_oracle() -> Result<()> {
    use candle::quantized::gguf_file::{self, Content};
    use std::io::Cursor;

    let fixture = fixture();
    let (config, constants) = parts(&fixture["layout"]);
    assert!(constants.multipliers.iter().any(|&v| v > u32::MAX as u64));
    let owned = gguf_metadata(&config, constants);
    let metadata: Vec<_> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mut file = Cursor::new(Vec::new());
    gguf_file::write(&mut file, &metadata, &[])?;
    file.set_position(0);
    let header = Content::read(&mut file)?;
    let gguf = Layout::from_gguf_metadata(config, &header.metadata, limits())?;
    for case in fixture["cases"].as_array().unwrap() {
        assert_case(&gguf, case);
    }
    Ok(())
}

#[test]
fn qwen4_gguf_ple_rejects_absent_lossy_and_inconsistent_metadata() {
    use super::Value as Gguf;

    let fixture = fixture();
    let (config, constants) = parts(&fixture["layout"]);
    let multipliers = "qwen4exp.ple.layer_multipliers";
    let metadata = gguf_metadata(&config, constants);
    let reject = |mut fields: HashMap<String, Gguf>, key, value, reason| {
        match value {
            Some(value) => fields.insert(key, value),
            None => fields.remove(&key),
        };
        let err = Layout::from_gguf_metadata(config.clone(), &fields, limits()).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    };
    reject(metadata.clone(), multipliers.into(), None, "missing GGUF");
    reject(
        metadata.clone(),
        multipliers.into(),
        Some(Gguf::Array(vec![Gguf::F32(1.0)])),
        "only U64",
    );
    reject(
        metadata.clone(),
        multipliers.into(),
        Some(Gguf::Array(vec![Gguf::U64(1); limits().max_ngram_size + 1])),
        "exceeds caller bound",
    );
    reject(
        metadata.clone(),
        "qwen4exp.ple.eos_token_id".into(),
        Some(Gguf::U32(config.eos_token_id + 1)),
        "must equal admitted",
    );
    reject(
        metadata,
        "qwen4exp.ple.head_offsets".into(),
        Some(Gguf::Array(vec![Gguf::U64(1); 16])),
        "offsets must be contiguous",
    );
}

fn assert_case(layout: &Layout, case: &Value) {
    let mut state = layout.new_state().unwrap();
    assert_eq!(state.history(), tokens(&case["history_before"]));
    assert_eq!(
        state.hash_chunk(&tokens(&case["input_ids"])).unwrap(),
        flattened(&case["expected_ids"]),
        "{}",
        case["name"]
    );
    assert_eq!(state.history(), tokens(&case["history_after"]));
    for plan in case["chunk_plans"].as_array().unwrap() {
        let mut state = layout.new_state().unwrap();
        let mut combined = Vec::new();
        for chunk in plan["chunks"].as_array().unwrap() {
            assert_eq!(state.history(), tokens(&chunk["history_before"]));
            let ids = state.hash_chunk(&tokens(&chunk["input_ids"])).unwrap();
            assert_eq!(ids, flattened(&chunk["expected_ids"]));
            assert_eq!(state.history(), tokens(&chunk["history_after"]));
            combined.extend(ids);
        }
        assert_eq!(combined, flattened(&case["expected_ids"]));
    }
}

#[test]
fn qwen4_matches_independent_reference_across_eos_and_chunk_boundaries() {
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    for case in fixture["cases"].as_array().unwrap() {
        assert_case(&layout, case);
    }
    assert_eq!(layout.logical_rows(), 160_003_086);
    assert_eq!(layout.rows_per_shard(), 1_250_028);
}

#[test]
fn qwen4_second_ple_ordinal_uses_its_own_constants() {
    let fixture = fixture();
    let control = &fixture["second_ple_ordinal_control"];
    assert_case(&layout(&control["layout"]), &control["case"]);
    assert_ne!(
        control["case"]["expected_ids"],
        fixture["cases"][1]["expected_ids"]
    );
}

#[test]
fn qwen4_exact_constants_match_checkpoint_buffers_without_f32_cast() {
    let checkpoint: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json"
    ))
    .unwrap();
    let fixture = fixture();
    for (fixture_name, buffer_name) in [
        ("layer_multipliers", "layer_multipliers"),
        ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
        ("head_offsets", "ngram_heads_offsets"),
    ] {
        assert_eq!(
            fixture["layout"][fixture_name],
            checkpoint["constants"][buffer_name]["values"]
        );
    }
    let exact = numbers(&fixture["layout"]["layer_multipliers"]);
    assert!(exact.iter().any(|&v| (v as f32) as u64 != v));
}

#[test]
fn qwen4_reset_reproduces_fresh_sequence_and_preserves_raw_history() {
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    let reset = &fixture["explicit_reset_case"];
    let mut state = layout.new_state().unwrap();
    state
        .hash_chunk(&tokens(&reset["before_reset"]["input_ids"]))
        .unwrap();
    state.reset();
    assert_eq!(
        state
            .hash_chunk(&tokens(&reset["after_reset"]["input_ids"]))
            .unwrap(),
        flattened(&reset["after_reset"]["expected_ids"])
    );
    let mut continued = layout.new_state().unwrap();
    continued
        .hash_chunk(&tokens(&reset["before_reset"]["input_ids"]))
        .unwrap();
    assert_eq!(
        continued
            .hash_chunk(&tokens(&reset["without_reset_control"]["input_ids"]))
            .unwrap(),
        flattened(&reset["without_reset_control"]["expected_ids"])
    );
}

#[test]
fn qwen4_rejected_chunks_leave_history_and_next_valid_result_unchanged() {
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    let mut state = layout.new_state().unwrap();
    let mut control = layout.new_state().unwrap();
    state.hash_chunk(&[17, 289]).unwrap();
    control.hash_chunk(&[17, 289]).unwrap();
    let history = state.history().to_vec();
    for invalid in [vec![], vec![42, 248_320], vec![17; 33], vec![u32::MAX]] {
        assert!(state.hash_chunk(&invalid).is_err());
        assert_eq!(state.history(), history);
    }
    assert_eq!(
        state.hash_chunk(&[23]).unwrap(),
        control.hash_chunk(&[23]).unwrap()
    );
}

#[test]
fn qwen4_output_limit_is_enforced_before_cache_mutation() {
    let fixture = fixture();
    let (config, constants) = parts(&fixture["layout"]);
    let mut limits = limits();
    limits.max_output_ids = 16;
    let layout = Layout::new(config, constants, limits).unwrap();
    let mut state = layout.new_state().unwrap();
    assert!(state.hash_chunk(&[17, 289]).is_err());
    assert_eq!(state.history(), &[248_044, 248_044]);
    assert_eq!(
        state.hash_chunk(&[17]).unwrap(),
        flattened(&fixture["cases"][0]["expected_ids"])
    );
}

#[test]
fn qwen4_bf16_addressing_rejects_padding_and_checks_file_arithmetic() {
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    for case in fixture["split_row_address_cases"].as_array().unwrap() {
        let result = layout.bf16_row_address(case["global_row"].as_u64().unwrap());
        if !case["hash_reachable"].as_bool().unwrap() {
            assert!(result.is_err());
            continue;
        }
        let address = result.unwrap();
        assert_eq!(address.shard_index as u64, case["part"].as_u64().unwrap());
        assert_eq!(address.row_in_shard, case["row_in_part"].as_u64().unwrap());
        assert_eq!(address.byte_len, 256);
        assert_eq!(address.byte_offset_in_tensor, address.row_in_shard * 256);
    }
    assert!(layout.bf16_row_address(u64::MAX).is_err());
    let address = layout.bf16_row_address(1_250_028).unwrap();
    assert_eq!(address.file_range(1234, 1490).unwrap(), 1234..1490);
    assert!(address.file_range(1234, 1489).is_err());
    assert!(address.file_range(u64::MAX, u64::MAX).is_err());
    let second_row = layout.bf16_row_address(1).unwrap();
    assert!(second_row.file_range(u64::MAX, u64::MAX).is_err());
}

#[test]
fn qwen4_all_shard_boundaries_use_numeric_indices() {
    let fixture = fixture();
    let layout = layout(&fixture["layout"]);
    for shard in 1..128usize {
        let row = shard as u64 * layout.rows_per_shard();
        let before = layout.bf16_row_address(row - 1).unwrap();
        let after = layout.bf16_row_address(row).unwrap();
        assert_eq!(before.shard_index, shard - 1);
        assert_eq!(after.shard_index, shard);
        assert_eq!(after.byte_offset_in_tensor, 0);
        assert_eq!(before.byte_offset_in_tensor + 256, 320_007_168);
    }
}

#[test]
fn qwen4_rejects_invalid_dimensions_and_caller_bounds() {
    let fixture = fixture();
    let (config, constants) = parts(&fixture["layout"]);
    let mut bad = Vec::new();
    let mut c = config.clone();
    c.vocab_size = 0;
    bad.push(c);
    let mut c = config.clone();
    c.eos_token_id = c.vocab_size;
    bad.push(c);
    let mut c = config.clone();
    c.ngram_size = 1;
    bad.push(c);
    let mut c = config.clone();
    c.ngram_size = usize::MAX;
    bad.push(c);
    let mut c = config.clone();
    c.heads_per_ngram = 0;
    bad.push(c);
    let mut c = config.clone();
    c.heads_per_ngram = usize::MAX;
    bad.push(c);
    let mut c = config.clone();
    c.row_width = 0;
    bad.push(c);
    let mut c = config.clone();
    c.shard_count = 0;
    bad.push(c);
    let mut c = config.clone();
    c.shard_count = 513;
    bad.push(c);
    let mut c = config.clone();
    c.padded_rows -= 1;
    bad.push(c);
    let mut c = config.clone();
    c.padded_rows = 128;
    bad.push(c);
    for config in bad {
        assert!(Layout::new(config, constants.clone(), limits()).is_err());
    }
    let mut bounded = limits();
    bounded.max_chunk_tokens = 0;
    assert!(Layout::new(config.clone(), constants.clone(), bounded).is_err());
    bounded = limits();
    bounded.max_heads = 15;
    assert!(Layout::new(config.clone(), constants.clone(), bounded).is_err());
    bounded = limits();
    bounded.max_row_width = 127;
    assert!(Layout::new(config, constants, bounded).is_err());
}

#[test]
fn qwen4_rejects_broken_i64_constants_and_cumulative_offsets() {
    let fixture = fixture();
    let (config, constants) = parts(&fixture["layout"]);
    let mut bad = Vec::new();
    let mut c = constants.clone();
    c.multipliers.pop();
    bad.push(c);
    let mut c = constants.clone();
    c.head_offsets.pop();
    bad.push(c);
    let mut c = constants.clone();
    c.head_vocab_sizes.pop();
    bad.push(c);
    let mut c = constants.clone();
    c.multipliers[0] = 0;
    bad.push(c);
    let mut c = constants.clone();
    c.multipliers[0] = 2;
    bad.push(c);
    let mut c = constants.clone();
    c.multipliers[0] = i64::MAX as u64;
    bad.push(c);
    let mut c = constants.clone();
    c.head_offsets[1] += 1;
    bad.push(c);
    let mut c = constants.clone();
    c.head_vocab_sizes[0] = 0;
    bad.push(c);
    let mut c = constants.clone();
    c.head_vocab_sizes[0] = u64::MAX;
    bad.push(c);
    for constants in bad {
        assert!(Layout::new(config.clone(), constants, limits()).is_err());
    }
}

#[test]
fn qwen4_rejects_bf16_table_byte_overflow_without_allocating() {
    let config = Config {
        vocab_size: 2,
        eos_token_id: 1,
        ngram_size: 2,
        heads_per_ngram: 1,
        row_width: 2,
        padded_rows: i64::MAX as u64,
        shard_count: 1,
    };
    let constants = Constants {
        multipliers: vec![1, 1],
        head_vocab_sizes: vec![1],
        head_offsets: vec![0],
    };
    assert!(Layout::new(config, constants, limits()).is_err());
}
