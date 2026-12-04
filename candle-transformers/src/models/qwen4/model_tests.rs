use super::*;
use half::bf16;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

const F32_ABS: f32 = 2e-6;
const BF16_ABS: f32 = 2e-4;

fn data() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/model-golden.json"
    ))
    .unwrap()
}

fn parse<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

fn generated(shape: &[usize], seed: u32, scale: f32, dtype: DType) -> Tensor {
    let values = (0..shape.iter().product::<usize>())
        .map(|i| {
            let i = i as u64 + seed as u64;
            ((((i * 1664525 + 1013904223) >> 13) % 257) as f32 - 128.) * (scale / 1024.)
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn weights(data: &Value, dtype: DType) -> BTreeMap<String, Tensor> {
    parse::<BTreeMap<String, Vec<usize>>>(&data["shapes"])
        .into_iter()
        .map(|(name, shape)| {
            let hash = Sha256::digest(name.as_bytes());
            let seed = u32::from_le_bytes(hash[..4].try_into().unwrap());
            let scale = if name == "embed_tokens.weight" {
                4.
            } else {
                1.
            };
            (name, generated(&shape, seed, scale, dtype))
        })
        .collect()
}

struct FixtureFiles {
    directory: PathBuf,
    checkpoint: PathBuf,
    ple: PathBuf,
}

impl FixtureFiles {
    fn new(data: &Value, dtype: DType) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "candle-qwen4-tiny-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let fixture = Self {
            checkpoint: directory.join("weights.safetensors"),
            ple: directory.join("ple.safetensors"),
            directory,
        };
        safetensors::save(
            &weights(data, dtype).into_iter().collect(),
            &fixture.checkpoint,
        )
        .unwrap();
        let shard = format!("{PLE_SHARD_PREFIX}shard_0.weight");
        safetensors::save(
            &HashMap::from([(shard, generated(&[20, 2], 601, 4., DType::BF16))]),
            &fixture.ple,
        )
        .unwrap();
        fixture
    }
}

impl Drop for FixtureFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.ple);
        let _ = std::fs::remove_file(&self.checkpoint);
        let _ = std::fs::remove_dir(&self.directory);
    }
}

fn vec(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn sample(values: &[f32]) -> Vec<f32> {
    if let Some(&last) = values.last() {
        values.iter().step_by(257).copied().chain([last]).collect()
    } else {
        Vec::new()
    }
}

fn compare(label: &str, got: &[f32], expected: &Value, dtype: DType) {
    let expected = parse::<Vec<f32>>(expected);
    assert_eq!(got.len(), expected.len(), "{label}");
    for (i, (&a, b)) in got.iter().zip(expected).enumerate() {
        let close = match dtype {
            DType::BF16 => {
                (a - b).abs() <= BF16_ABS
                    || bf16::from_f32(a)
                        .to_bits()
                        .abs_diff(bf16::from_f32(b).to_bits())
                        <= 2
            }
            _ => (a - b).abs() <= F32_ABS,
        };
        assert!(close, "{label}[{i}]: {a} vs {b} ({dtype:?})");
    }
}

fn cache_contents(session: &Session<'_>) -> BTreeMap<String, Vec<f32>> {
    let mut values = BTreeMap::new();
    for (i, state) in session.caches.iter().enumerate() {
        match state {
            Cache::Gdn(state) => {
                let (conv, recurrent) = state.cache_tensors();
                values.insert(format!("gdn_conv_{i}"), vec(conv));
                values.insert(format!("gdn_recurrent_{i}"), vec(recurrent));
            }
            Cache::Indexed(state) => {
                let (kv, index) = state.cache_tensors();
                if let Some((key, value)) = kv {
                    values.insert("main_key".into(), vec(key));
                    values.insert("main_value".into(), vec(value));
                }
                let (position, pooled, tail) = index.cache_tensors();
                assert_eq!(position, session.position());
                for (name, item) in [("index_pool", pooled), ("index_tail", tail)] {
                    values.insert(name.into(), item.map(vec).unwrap_or_default());
                }
            }
        }
    }
    let (history, conv) = session.ple.cache_tensors();
    values.insert(
        "ple_history".into(),
        history.iter().map(|&id| id as f32).collect(),
    );
    values.insert("ple_conv".into(), vec(conv));
    values
}

fn limits(bytes: usize) -> ple_rows::Limits {
    ple_rows::Limits {
        max_header_bytes: 4096,
        max_batch_bytes: bytes,
    }
}

fn verify_sequences(dtype: DType, precision: &str) {
    let data = data();
    let config: Config = parse(&data["config"]);
    let tokens: Vec<u32> = parse(&data["tokens"]);
    let files = FixtureFiles::new(&data, dtype);
    let provided = std::env::var_os("CANDLE_QWEN4_TINY_CHECKPOINT").map(PathBuf::from);
    let checkpoint = provided
        .as_ref()
        .map(|path| path.join(format!("weights-{precision}.safetensors")));
    let shard = provided.as_ref().map(|path| path.join("ple.safetensors"));
    let path = checkpoint.as_deref().unwrap_or(&files.checkpoint);
    let shard = shard.as_deref().unwrap_or(&files.ple);
    let model = Model::load(config.clone(), path).unwrap();
    let mut session = model.start(shard, limits(128)).unwrap();
    for (mode, splits) in [
        ("full", vec![tokens.len()]),
        ("cached", parse(&data["cached_splits"])),
        ("decode", vec![1; tokens.len()]),
        ("reset", parse(&data["reset_splits"])),
    ] {
        session.reset().unwrap();
        let mut start = 0;
        for (index, count) in splits.into_iter().enumerate() {
            let row = &data[precision][mode][index];
            let label = format!("{precision}.{mode}.{index}");
            let mut seen = BTreeSet::new();
            let logits = session
                .forward_observed(
                    &tokens[start..start + count],
                    None,
                    |layer, name, tensor| {
                        let key = if layer == 4 || name == "selected_ids" {
                            name.to_owned()
                        } else {
                            format!("{layer}.{name}")
                        };
                        if name == "logits" {
                            return Ok(());
                        }
                        let target = row["stages"].get(&key).unwrap();
                        assert!(seen.insert(key.clone()));
                        if name == "selected_ids" {
                            assert_eq!(
                                tensor.to_vec2::<i32>().unwrap(),
                                parse::<Vec<Vec<i32>>>(target),
                                "{label}"
                            );
                        } else if name == "expert_ids" {
                            assert_eq!(
                                tensor.to_vec2::<u32>().unwrap(),
                                parse::<Vec<Vec<u32>>>(target),
                                "{label}.{key}"
                            );
                        } else {
                            compare(
                                &format!("{label}.{key}"),
                                &sample(&vec(tensor)),
                                target,
                                dtype,
                            );
                        }
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(seen.len(), row["stages"].as_object().unwrap().len());
            compare(
                &format!("{label}.logits"),
                &vec(&logits),
                &row["logits"],
                dtype,
            );
            assert_eq!(
                logits.argmax(1).unwrap().to_vec1::<u32>().unwrap(),
                parse::<Vec<u32>>(&row["top_ids"]),
                "{label}"
            );
            for (name, actual) in cache_contents(&session) {
                let target = row["caches"].get(&name).unwrap();
                let sampled = if name == "ple_history" {
                    actual
                } else {
                    sample(&actual)
                };
                compare(&format!("{label}.{name}"), &sampled, target, dtype);
            }
            start += count;
        }
    }
    let reloaded = Model::load(config, path).unwrap();
    let logits = reloaded
        .start(shard, limits(128))
        .unwrap()
        .forward(&tokens, None)
        .unwrap();
    let reference = model
        .start(shard, limits(128))
        .unwrap()
        .forward(&tokens, None)
        .unwrap();
    assert_eq!(vec(&logits), vec(&reference));
    println!(
        "{precision} greedy IDs {:?}",
        logits.argmax(1).unwrap().to_vec1::<u32>().unwrap()
    );
}

#[test]
fn qwen4_tiny_text_checkpoint_full_logits_fp32() {
    verify_sequences(DType::F32, "f32");
}

#[test]
fn qwen4_tiny_text_checkpoint_full_logits_bf16() {
    verify_sequences(DType::BF16, "bf16");
}

#[test]
fn qwen4_tiny_text_restores_every_cache_after_late_failure() {
    let data = data();
    let files = FixtureFiles::new(&data, DType::F32);
    let config: Config = parse(&data["config"]);
    let model = Model::load(config, &files.checkpoint).unwrap();
    let mut candidate = model.start(&files.ple, limits(32)).unwrap();
    let mut control = model.start(&files.ple, limits(32)).unwrap();
    let tokens: Vec<u32> = parse(&data["tokens"]);
    assert_eq!(
        vec(&candidate.forward(&tokens[..4], None).unwrap()),
        vec(&control.forward(&tokens[..4], None).unwrap())
    );
    let before = cache_contents(&candidate);
    let io_before = candidate.ple_read_stats();
    let mut first_layer_completed = false;
    let failed = candidate.forward_observed(&tokens[4..9], None, |index, name, _| {
        first_layer_completed |= index == 0 && name == "after_experts";
        Ok(())
    });
    assert!(first_layer_completed);
    assert!(failed.unwrap_err().to_string().contains("batch byte limit"));
    assert_eq!(cache_contents(&candidate), before);
    assert_eq!(candidate.position(), 4);
    assert_eq!(candidate.ple_read_stats(), io_before);

    let failed = candidate.forward_observed(&tokens[4..6], None, |_, name, _| {
        if name == "logits" {
            bail!("injected terminal LM-head failure")
        }
        Ok(())
    });
    assert!(failed
        .unwrap_err()
        .to_string()
        .contains("injected terminal LM-head failure"));
    assert_eq!(cache_contents(&candidate), before);
    assert_eq!(candidate.position(), 4);
    assert_eq!(
        candidate.ple_read_stats().row_reads,
        io_before.row_reads + 4
    );
    assert!(candidate.forward(&[64], None).is_err());
    assert!(candidate
        .forward(&tokens[4..6], Some(&[true, false]))
        .is_err());
    assert_eq!(cache_contents(&candidate), before);
    assert_eq!(
        vec(&candidate.forward(&tokens[4..6], None).unwrap()),
        vec(&control.forward(&tokens[4..6], None).unwrap())
    );
    assert_eq!(cache_contents(&candidate), cache_contents(&control));
}

#[test]
fn qwen4_tiny_text_admits_alias_and_rejects_invalid_weight_inventory() {
    let data = data();
    let files = FixtureFiles::new(&data, DType::F32);
    let config: Config = parse(&data["config"]);
    assert_eq!(config.layer_types[3], LayerKind::IndexedAttention);
    let mut bad = config.clone();
    bad.ple_layer_ids = [1];
    assert!(Model::load(bad, &files.checkpoint)
        .err()
        .unwrap()
        .to_string()
        .contains("unsupported layer"));
    let mut bad_shape = weights(&data, DType::F32);
    bad_shape.insert(
        "lm_head.weight".into(),
        Tensor::zeros(16, DType::F32, &Device::Cpu).unwrap(),
    );
    safetensors::save(&bad_shape.into_iter().collect(), &files.checkpoint).unwrap();
    assert!(Model::load(config.clone(), &files.checkpoint)
        .err()
        .unwrap()
        .to_string()
        .contains("LM head"));
    let mut extra = weights(&data, DType::F32);
    extra.insert(
        "unexpected.weight".into(),
        Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
    );
    safetensors::save(&extra.into_iter().collect(), &files.checkpoint).unwrap();
    assert!(Model::load(config, &files.checkpoint)
        .err()
        .unwrap()
        .to_string()
        .contains("unexpected tensor"));
}
