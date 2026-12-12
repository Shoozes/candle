use super::super::{
    tests::{cache_contents, data, vec, FixtureFiles},
    Model as Resident, PLE_SHARD_PREFIX,
};
use super::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[test]
#[ignore = "requires the pinned publisher logits and all 33 BF16 shards under a Windows Job"]
fn released_bf16_publisher_profiles() -> Result<()> {
    let path = |key| {
        std::env::var_os(key)
            .map(std::path::PathBuf::from)
            .ok_or_else(|| Error::msg(format!("missing {key}")))
    };
    let inputs = path("CANDLE_QWEN4_TOKENIZER_INPUTS")?;
    let publisher = std::fs::read(path("QWEN4_BF16_LOGITS")?)?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&publisher)),
        "7085efbb065fe84d14ca39877e8440952bdb6fedb0eb499c63d69c7fd4dc0fb7"
    );
    let model = Model::released(
        include_bytes!("../../../../docs/qwen4/sources.lock.json"),
        &std::fs::read(inputs.join("checkpoint/config.json"))?,
        &std::fs::read(inputs.join("checkpoint-ple-constants.json"))?,
        Precision::Bf16,
    )?;
    let mut session = model.start(&path("CANDLE_QWEN4_SERIAL_SHARDS")?)?;
    let tokens = [248045, 8678, 198, 24342, 286, 4879];
    let top = [25, 271, 6065, 3296, 198, 198];
    let vocab = 248320;
    for (index, chunks, limit, witness) in [
        (0, &[5, 1][..], 0.625, -0.00086526113f32),
        (1, &[3, 2, 1][..], 0.45117188, -0.00085582287f32),
    ] {
        let mut first = None;
        for _ in 0..2 {
            session.reset();
            let mut digest = Sha256::new();
            let mut peak = 0.0f32;
            let mut start = 0;
            for &count in chunks {
                let logits = session.forward(&tokens[start..start + count])?;
                assert_eq!(logits.dims(), &[count, vocab]);
                if start == 0 {
                    let Some(Cache::Gdn((_, rec))) = &session.caches[0] else {
                        panic!("missing layer-0 GDN")
                    };
                    assert_eq!(
                        rec.get(2)?.get(121)?.get(60)?.to_scalar::<f32>()?.to_bits(),
                        witness.to_bits()
                    );
                }
                let ids = logits.argmax(1)?.to_vec1::<u32>()?;
                assert_eq!(ids, top[start..start + count]);
                let offset = (index * tokens.len() + start) * vocab * 4;
                for (value, bytes) in logits
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .zip(publisher[offset..].chunks_exact(4))
                {
                    let expected = f32::from_le_bytes(bytes.try_into().unwrap());
                    assert!(value.is_finite() && expected.is_finite());
                    peak = peak.max((value - expected).abs());
                    digest.update(value.to_le_bytes());
                }
                for (key, values) in serial_contents(&session) {
                    digest.update(key);
                    for x in values {
                        digest.update(x.to_le_bytes());
                    }
                }
                start += count;
            }
            assert!(peak <= limit, "{chunks:?} peak {peak}");
            let hash = digest.finalize();
            if let Some(expected) = first {
                assert_eq!(hash, expected);
            }
            first = Some(hash);
            println!(
                "schedule={chunks:?} peak={peak} witness={witness} top={top:?} sha256={hash:x}"
            );
        }
    }
    Ok(())
}

fn serial_contents(session: &Session<'_>) -> BTreeMap<String, Vec<f32>> {
    let mut out = BTreeMap::new();
    for (i, item) in session.caches.iter().enumerate() {
        match item {
            Some(Cache::Gdn((conv, matrix))) => {
                out.insert(format!("gdn_conv_{i}"), vec(conv));
                out.insert(format!("gdn_recurrent_{i}"), vec(matrix));
            }
            Some(Cache::Indexed(state)) => {
                let (kv, index) = state.tensors();
                if let Some((key, value)) = kv {
                    out.insert(format!("main_key_{i}"), vec(key));
                    out.insert(format!("main_value_{i}"), vec(value));
                }
                let (position, pooled, tail) = index.tensors();
                assert_eq!(position, session.position());
                out.insert(
                    format!("index_pool_{i}"),
                    pooled.map(vec).unwrap_or_default(),
                );
                out.insert(format!("index_tail_{i}"), tail.map(vec).unwrap_or_default());
            }
            None => {}
        }
    }
    if let Some(ple) = &session.ple {
        let (history, conv) = ple.tensors();
        out.insert(
            "ple_history".into(),
            history.iter().map(|&id| id as f32).collect(),
        );
        out.insert("ple_conv".into(), vec(conv));
    }
    out
}

#[test]
fn qwen4_serial_chunked_prefill_decode_reset_and_rollback() -> Result<()> {
    let fixture = data();
    let files = FixtureFiles::new(&fixture, DType::BF16);
    let config = serde_json::from_value(fixture["config"].clone()).unwrap();
    let model = Model::new(config, 1, Precision::Bf16, TRACE_CONTEXT)?;
    let resident = Resident::load(
        serde_json::from_value(fixture["config"].clone()).unwrap(),
        &files.checkpoint,
    )?;
    let mut eager = resident.start(
        &files.ple,
        ple_rows::Limits {
            max_header_bytes: 8192,
            max_batch_bytes: 4096,
        },
    )?;
    let mut weights = Shards::fixture(&files.checkpoint)?;
    assert!(weights
        .stage(1, DType::BF16)
        .tensor("embed_tokens.weight", None)
        .unwrap_err()
        .to_string()
        .contains("weight stage exceeds"));
    let mut serial = model.attach(weights, std::slice::from_ref(&files.ple), PLE_SHARD_PREFIX)?;
    let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    let tokens = &tokens[..6];
    for schedule in [&[5, 1][..], &[3, 2, 1][..]] {
        serial.reset();
        eager.reset()?;
        assert!(serial_contents(&serial).is_empty());
        let mut offset = 0;
        for &len in schedule {
            let x = &tokens[offset..offset + len];
            let mut resident_stages = BTreeMap::new();
            let (want, _) = eager.forward_observed(x, None, |layer, stage, value| {
                resident_stages.insert((layer, stage), vec(value));
                Ok(())
            })?;
            let (got, packed) = serial.forward_observed(x, |layer, stage, value| {
                assert_eq!(resident_stages.remove(&(layer, stage)), Some(vec(value)));
                Ok(())
            })?;
            assert!(resident_stages.is_empty());
            assert_eq!(packed, 0);
            assert_eq!(vec(&want), vec(&got));
            assert_eq!(cache_contents(&eager), serial_contents(&serial));
            offset += len;
        }
        assert_eq!(serial.position(), 6);
    }
    serial.reset();
    eager.reset()?;
    assert_eq!(
        vec(&eager.forward(&tokens[..5], None)?),
        vec(&serial.forward(&tokens[..5])?)
    );
    let before = serial_contents(&serial);
    assert!(serial
        .forward_observed(&tokens[5..], |_, stage, _| {
            if stage == "logits" {
                bail!("test: late stage rollback")
            }
            Ok(())
        })
        .unwrap_err()
        .to_string()
        .contains("late stage rollback"));
    assert_eq!(serial.position(), 5);
    assert_eq!(before, serial_contents(&serial));
    assert_eq!(
        vec(&eager.forward(&tokens[5..], None)?),
        vec(&serial.forward(&tokens[5..])?)
    );
    assert_eq!(cache_contents(&eager), serial_contents(&serial));
    assert!(serial.forward(&tokens[5..]).is_err());
    assert_eq!(serial.position(), 6);
    Ok(())
}

#[test]
fn qwen4_serial_released_shared_q8_dispatch_reset_and_rollback() -> Result<()> {
    let mut fixture = data();
    fixture["config"]["shared_expert_intermediate_size"] = 32.into();
    for layer in 0..4 {
        for (role, axis) in [("gate", 0), ("up", 0), ("down", 1)] {
            let name = format!("layers.{layer}.mlp.shared_expert.{role}_proj.weight");
            fixture["shapes"][name][axis] = 32.into();
        }
    }
    let files = FixtureFiles::new(&fixture, DType::BF16);
    let model = |mode| -> Result<Model> {
        let config = serde_json::from_value(fixture["config"].clone()).unwrap();
        let mut model = Model::new(config, 1, mode, TRACE_CONTEXT)?;
        // Use the same released arithmetic selector as authenticated full sessions
        // with the small checkpoint supplying weights and caches.
        model.pins = Some(
            serde_json::from_slice(include_bytes!("../../../../docs/qwen4/sources.lock.json"))
                .map_err(Error::wrap)?,
        );
        Ok(model)
    };
    let bf16 = model(Precision::Bf16)?;
    let q8 = model(Precision::Q8SharedDown)?;
    let mut dense = bf16.attach(
        Shards::fixture(&files.checkpoint)?,
        std::slice::from_ref(&files.ple),
        PLE_SHARD_PREFIX,
    )?;
    let mut packed = q8.attach(
        Shards::fixture(&files.checkpoint)?,
        std::slice::from_ref(&files.ple),
        PLE_SHARD_PREFIX,
    )?;
    let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    for schedule in [[5, 1].as_slice(), [3, 2, 1].as_slice()] {
        dense.reset();
        packed.reset();
        let mut offset = 0;
        let mut expected = Vec::new();
        for &len in schedule {
            let chunk = &tokens[offset..offset + len];
            let mut before_shared_down = BTreeMap::new();
            let (_, dense_count) = dense.forward_observed(chunk, |layer, name, tensor| {
                if offset == 0 && layer == 0 && name != "after_experts" {
                    before_shared_down.insert(name, vec(tensor));
                }
                Ok(())
            })?;
            let (logits, packed_count) =
                packed.forward_observed(chunk, |layer, name, tensor| {
                    if offset == 0 && layer == 0 && name != "after_experts" {
                        assert_eq!(before_shared_down.remove(name), Some(vec(tensor)), "{name}");
                    }
                    Ok(())
                })?;
            assert!(before_shared_down.is_empty());
            assert_eq!((dense_count, packed_count), (0, 4));
            expected.push((vec(&logits), serial_contents(&packed)));
            offset += len;
        }

        packed.reset();
        assert!(serial_contents(&packed).is_empty());
        let mut offset = 0;
        for (&len, want) in schedule.iter().zip(&expected) {
            let chunk = &tokens[offset..offset + len];
            if offset != 0 {
                let before = serial_contents(&packed);
                let refusal = packed
                    .forward_observed(chunk, |_, name, _| {
                        if name == "logits" {
                            bail!("test: reject output before cache commit")
                        }
                        Ok(())
                    })
                    .unwrap_err();
                assert!(refusal.to_string().contains("before cache commit"));
                assert_eq!(packed.position(), offset);
                assert_eq!(serial_contents(&packed), before);
            }
            let (logits, count) = packed.forward_observed(chunk, |_, _, _| Ok(()))?;
            assert_eq!(count, 4);
            assert_eq!(&(vec(&logits), serial_contents(&packed)), want);
            offset += len;
        }
    }
    // The real serial head must still refuse non-finite input after the
    // packed layers have run. Use a separate fixture to respect open handles.
    let bad_files = FixtureFiles::new(&fixture, DType::BF16);
    let mut bad_weights = candle::safetensors::load(&bad_files.checkpoint, &Device::Cpu)?;
    let head = &bad_weights["lm_head.weight"];
    let bad_head = Tensor::full(f32::NAN, head.shape(), &Device::Cpu)?.to_dtype(DType::BF16)?;
    bad_weights.insert("lm_head.weight".into(), bad_head);
    candle::safetensors::save(&bad_weights, &bad_files.checkpoint)?;
    let mut bad_session = q8.attach(
        Shards::fixture(&bad_files.checkpoint)?,
        std::slice::from_ref(&bad_files.ple),
        PLE_SHARD_PREFIX,
    )?;
    let error = bad_session.forward(&tokens[..3]).unwrap_err();
    assert!(
        error.to_string().contains("non-finite LM head weight"),
        "{error}"
    );
    assert_eq!(bad_session.position(), 0);
    assert!(serial_contents(&bad_session).is_empty());
    Ok(())
}

#[test]
fn qwen4_serial_released_geometry_rejects_incomplete_shard_directory() -> Result<()> {
    let pins = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    let config = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-config.json");
    let ple = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json");
    assert!(Model::released(b"{}", config, ple, Precision::Q8SharedDown)
        .err()
        .unwrap()
        .to_string()
        .contains("unexpected released source lock"));
    let model = Model::released(pins, config, ple, Precision::Q8SharedDown)?;
    let config = &model.config;
    assert_eq!(config.layer_types.len(), 40);
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.vocab_size, 248320);
    assert_eq!(config.max_position_embeddings, 6);
    assert_eq!(model.layout.shard_count(), 128);
    assert_eq!(model.layout.row_width(), 128);
    assert_eq!(model.layout.rows_per_shard(), 1_250_028);
    let fixture = FixtureFiles::new(&data(), DType::BF16);
    let absent = fixture.checkpoint.with_extension("absent");
    let error = model.start(&absent).err().unwrap();
    assert!(
        error.to_string().contains("33 pinned shards missing"),
        "{error}"
    );
    Ok(())
}

#[test]
fn qwen4_serial_read_handle_authenticates_before_tensor_offsets() -> Result<()> {
    let fixture = FixtureFiles::new(&data(), DType::BF16);
    let raw = std::fs::read(&fixture.checkpoint).map_err(Error::wrap)?;
    let hash = format!("{:x}", Sha256::digest(&raw));
    let mut file = ple_rows::CheckpointFile::open(&fixture.checkpoint)?;
    assert!(file
        .authenticate((raw.len() - 1) as u64, &hash)
        .unwrap_err()
        .to_string()
        .contains("wrong pinned shard size"));
    file.authenticate(raw.len() as u64, &hash)?;
    let (start, tensors) = file.header(128 * 1024)?;
    let first = tensors.values().find(|t| t.data_offsets[0] == 0).unwrap();
    let end = first.data_offsets[1] as usize;
    assert_eq!(
        file.read_at(start, end)?,
        &raw[start as usize..start as usize + end]
    );
    let mut file = ple_rows::CheckpointFile::open(&fixture.checkpoint)?;
    assert!(file
        .authenticate(raw.len() as u64, &"0".repeat(64))
        .unwrap_err()
        .to_string()
        .contains("wrong pinned shard SHA-256"));
    Ok(())
}

#[test]
fn greedy_steps_split_prefill_and_stop_without_an_extra_forward() -> Result<()> {
    use GenerationStep::*;
    for (len, chunks) in [
        (1, vec![(1, PromptEnd)]),
        (5, vec![(5, PromptEnd)]),
        (6, vec![(5, Prefill), (1, PromptEnd)]),
        (10, vec![(5, Prefill), (5, PromptEnd)]),
        (12, vec![(5, Prefill), (5, Prefill), (2, PromptEnd)]),
    ] {
        let mut seen = Vec::new();
        let result = generate_steps(&vec![2; len], 3, 5, |tokens, step| {
            seen.push((tokens.len(), step));
            let next = match step {
                Prefill => None,
                PromptEnd => Some(7),
                Decode => {
                    assert_eq!(tokens, &[7]);
                    Some(GENERATION_STOPS[0])
                }
            };
            Ok((next, 1))
        })?;
        assert_eq!(result.tokens, [7]);
        assert_eq!(result.stop_token, Some(GENERATION_STOPS[0]));
        assert_eq!(result.packed_shared_down_matmuls, seen.len() as u64);
        assert!(seen.pop() == Some((1, Decode)) && seen == chunks);
    }
    Ok(())
}

#[test]
fn qwen4_generation_checks_full_budget_and_replays_exactly() -> Result<()> {
    let fixture = data();
    let files = FixtureFiles::new(&fixture, DType::BF16);
    let config = serde_json::from_value(fixture["config"].clone()).unwrap();
    let model = Model::new(config, 1, Precision::Bf16, 8)?;
    let mut session = model.attach(
        Shards::fixture(&files.checkpoint)?,
        std::slice::from_ref(&files.ple),
        PLE_SHARD_PREFIX,
    )?;
    let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    let prompt = &tokens[..6];
    for (input, max_new) in [
        (prompt, 3),
        (&[][..], 2),
        (prompt, 0),
        (prompt, usize::MAX),
        (&[tokens[0], u32::MAX][..], 2),
    ] {
        assert!(session.generate(input, max_new).is_err());
        assert_eq!(session.position(), 0);
        assert!(serial_contents(&session).is_empty());
    }

    let mut first = Vec::new();
    let expected = session.generate_observed(prompt, 2, |row| {
        first.push(vec(row));
        Ok(())
    })?;
    assert_eq!(expected.tokens.len(), 2);
    assert_eq!(expected.stop_token, None);
    let finished = serial_contents(&session);
    assert_eq!(session.position(), 7);
    assert!(session.generate(prompt, 2).is_err());
    assert_eq!(serial_contents(&session), finished);

    session.reset();
    assert_eq!(session.position(), 0);
    assert!(serial_contents(&session).is_empty());
    let mut second = Vec::new();
    let actual = session.generate_observed(prompt, 2, |row| {
        second.push(vec(row));
        Ok(())
    })?;
    assert_eq!(first, second);
    assert_eq!(expected, actual);
    assert_eq!(finished, serial_contents(&session));
    Ok(())
}

#[test]
fn qwen4_generation_profile_preserves_trace_context() -> Result<()> {
    let pins = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    let config = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-config.json");
    let ple = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json");
    let trace = Model::released(pins, config, ple, Precision::Bf16)?;
    let generate = Model::released_for_generation(pins, config, ple)?;
    assert_eq!(trace.config.max_position_embeddings, TRACE_CONTEXT);
    assert_eq!(generate.config.max_position_embeddings, GENERATION_CONTEXT);
    let prompt = [0; GENERATION_CONTEXT - 1];
    assert!(generate.validate_generation(&prompt, 1).is_ok());
    assert!(generate.validate_generation(&prompt, 2).is_err());
    Ok(())
}

#[test]
fn qwen4_opt_in_bf16_context_admits_only_bounded_generation() -> Result<()> {
    let pins = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    let config = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-config.json");
    let ple = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json");
    const LIMIT: usize = MAX_BF16_GENERATION_CONTEXT;
    let model = Model::released_for_generation_with_context(pins, config, ple, LIMIT)?;
    assert_eq!(model.config.max_position_embeddings, LIMIT);
    assert!(model.validate_generation(&[0; 33], 2).is_ok());
    assert!(model.validate_generation(&[0; LIMIT - 1], 1).is_ok());
    assert!(model.validate_generation(&[0; LIMIT - 1], 2).is_err());
    assert!(model.validate_generation(&[0], usize::MAX).is_err());
    assert!(model.with_persisted_shared_down(&[], &[]).is_err());

    for refused in [GENERATION_CONTEXT - 1, LIMIT + 1] {
        let Err(error) = Model::released_for_generation_with_context(&[], &[], &[], refused) else {
            panic!("accepted out-of-profile BF16 context {refused}");
        };
        assert!(error.to_string().contains("BF16 context must be in"));
    }
    Ok(())
}
