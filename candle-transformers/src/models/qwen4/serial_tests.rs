use super::super::{
    tests::{cache_contents, data, vec, FixtureFiles},
    Model as Resident, PLE_SHARD_PREFIX,
};
use super::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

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
                    out.insert("main_key".into(), vec(key));
                    out.insert("main_value".into(), vec(value));
                }
                let (position, pooled, tail) = index.tensors();
                assert_eq!(position, session.position());
                out.insert("index_pool".into(), pooled.map(vec).unwrap_or_default());
                out.insert("index_tail".into(), tail.map(vec).unwrap_or_default());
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
    let model = Model::new(config, 1, Precision::Bf16)?;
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
fn qwen4_serial_shared_q8_dispatch_and_reset() -> Result<()> {
    let mut fixture = data();
    fixture["config"]["shared_expert_intermediate_size"] = 32.into();
    for layer in 0..4 {
        for (role, axis) in [("gate", 0), ("up", 0), ("down", 1)] {
            let name = format!("layers.{layer}.mlp.shared_expert.{role}_proj.weight");
            fixture["shapes"][name][axis] = 32.into();
        }
    }
    let files = FixtureFiles::new(&fixture, DType::BF16);
    let config = serde_json::from_value(fixture["config"].clone()).unwrap();
    let model = Model::new(config, 1, Precision::Q8SharedDown)?;
    let mut session = model.attach(
        Shards::fixture(&files.checkpoint)?,
        std::slice::from_ref(&files.ple),
        PLE_SHARD_PREFIX,
    )?;
    let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
    let mut first = Vec::new();
    for replay in 0..2 {
        session.reset();
        for x in [&tokens[..5], &tokens[5..6]] {
            let (logits, dispatch) = session.forward_observed(x, |_, _, _| Ok(()))?;
            assert_eq!(dispatch, 4);
            let result = (vec(&logits), serial_contents(&session));
            if replay == 0 {
                first.push(result);
            } else {
                assert_eq!(first.remove(0), result);
            }
        }
    }
    assert!(first.is_empty());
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
