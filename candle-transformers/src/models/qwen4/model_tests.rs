use super::*;
use half::bf16;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

const F32_ABS: f32 = 2e-6;
const BF16_ABS: f32 = 2e-4;

pub(super) fn data() -> Value {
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

pub(super) struct FixtureFiles {
    directory: PathBuf,
    pub(super) checkpoint: PathBuf,
    pub(super) ple: PathBuf,
}

impl FixtureFiles {
    pub(super) fn new(data: &Value, dtype: DType) -> Self {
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

pub(super) fn vec(tensor: &Tensor) -> Vec<f32> {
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

pub(super) fn cache_contents(session: &Session<'_>) -> BTreeMap<String, Vec<f32>> {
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
                    values.insert(format!("main_key_{i}"), vec(key));
                    values.insert(format!("main_value_{i}"), vec(value));
                }
                let (position, pooled, tail) = index.cache_tensors();
                assert_eq!(position, session.position());
                for (name, item) in [("index_pool", pooled), ("index_tail", tail)] {
                    values.insert(format!("{name}_{i}"), item.map(vec).unwrap_or_default());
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
            let (logits, cpu_q8_matmuls) = session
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
            assert_eq!(cpu_q8_matmuls, 0);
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
fn qwen4_tiny_text_packed_shared_prefill_decode_and_reset() -> Result<()> {
    use candle::quantized::{gguf_file, GgmlDType, QTensor};
    use std::io::Cursor;

    let mut fixture = data();
    let mut config: Config = parse(&fixture["config"]);
    let dtype = GgmlDType::Q8_0;
    let width = dtype.block_size();
    config.shared_expert_intermediate_size = width;
    let mut shapes: BTreeMap<String, Vec<usize>> = parse(&fixture["shapes"]);
    for layer in 0..config.layer_types.len() {
        for (projection, axis) in [("gate", 0), ("up", 0), ("down", 1)] {
            let key = format!("layers.{layer}.mlp.shared_expert.{projection}_proj.weight");
            shapes.get_mut(&key).unwrap()[axis] = width;
        }
    }
    fixture["shapes"] = serde_json::to_value(shapes).unwrap();
    let files = FixtureFiles::new(&fixture, DType::BF16);
    let dense = Model::load(config.clone(), &files.checkpoint)?;
    let mut mixed_weights = safetensors::load(&files.checkpoint, &Device::Cpu)?;
    let layer = 0;
    let ple_layer = config.ple_layer_ids[0] - 1;
    let mlp = format!("layers.{layer}.mlp.");
    let down = mixed_weights
        .remove(&format!("{mlp}shared_expert.down_proj.weight"))
        .unwrap();
    let router = mixed_weights.remove(&format!("{mlp}gate.weight")).unwrap();
    let packed = QTensor::quantize(&down, dtype)?;
    let mut gguf = Cursor::new(Vec::new());
    let key = format!("model.language_model.{mlp}shared_expert.down_proj.weight");
    gguf_file::write(&mut gguf, &[], &[(&key, &packed)])?;

    let signed = |values: &[u64]| -> Vec<i64> {
        values.iter().map(|&v| i64::try_from(v).unwrap()).collect()
    };
    let multipliers = signed(&config.ple.multipliers);
    let offsets = signed(&config.ple.head_offsets);
    let sizes = signed(&config.ple.head_vocab_sizes);
    let mut retained = HashMap::from([(format!("model.language_model.{mlp}gate.weight"), router)]);
    for (name, values) in [
        ("layer_multipliers", &multipliers),
        ("ngram_heads_offsets", &offsets),
        ("ngram_heads_vocab_sizes", &sizes),
    ] {
        let name = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding.{name}");
        retained.insert(name, Tensor::new(values.as_slice(), &Device::Cpu)?);
    }
    let dense_bytes = std::fs::read(&files.checkpoint)?;
    safetensors::save(&retained, &files.checkpoint)?;
    let sidecar = std::fs::read(&files.checkpoint)?;
    let slice = q8::CpuSlice::load(
        &mut gguf,
        &sidecar,
        &q8::SliceSpec {
            layer,
            ple_layer,
            hidden: config.hidden_size,
            shared_width: width,
            experts: config.num_experts,
            multipliers: &multipliers,
            head_offsets: &offsets,
            head_vocab_sizes: &sizes,
        },
    )?;
    assert_eq!(slice.packed_down().data()?, packed.data()?);
    println!(
        "packed layer={layer} weight_bytes={} gguf_sha256={:x}",
        packed.storage_size_in_bytes(),
        Sha256::digest(gguf.get_ref())
    );

    std::fs::write(&files.checkpoint, dense_bytes)?;
    assert!(
        Model::load_with_q8_shared(config.clone(), &files.checkpoint, &slice)
            .err()
            .unwrap()
            .to_string()
            .contains("unexpected tensor")
    );
    safetensors::save(&mixed_weights, &files.checkpoint)?;
    assert!(Model::load(config.clone(), &files.checkpoint)
        .err()
        .unwrap()
        .to_string()
        .contains("missing tensor"));
    let mut wrong = config.clone();
    wrong.ple.multipliers[0] += 2;
    assert!(Model::load_with_q8_shared(wrong, &files.checkpoint, &slice)
        .err()
        .unwrap()
        .to_string()
        .contains("packed slice PLE multipliers"));
    let mixed = Model::load_with_q8_shared(config.clone(), &files.checkpoint, &slice)?;
    let tokens: Vec<u32> = parse(&fixture["tokens"]);
    let splits: Vec<usize> = parse(&fixture["cached_splits"]);
    assert_eq!(splits.last(), Some(&1));
    let mut baseline = dense.start(&files.ple, limits(128))?;
    let mut session = mixed.start(&files.ple, limits(128))?;
    let empty = cache_contents(&session);
    let (expected, dense_dispatch) = baseline.forward_observed(&tokens, None, |_, _, _| Ok(()))?;
    let (full, dispatch) = session.forward_observed(&tokens, None, |_, _, _| Ok(()))?;
    assert_eq!((dense_dispatch, dispatch), (0, 1));
    assert_eq!(session.position(), tokens.len());
    let full_cache = cache_contents(&session);
    let mut public = mixed.start(&files.ple, limits(128))?;
    assert_eq!(vec(&public.forward(&tokens, None)?), vec(&full));

    let measure = |name: &str, candidate: &Tensor, reference: &Tensor| -> Result<()> {
        assert_eq!(candidate.dims(), reference.dims());
        let (a, b) = (vec(candidate), vec(reference));
        let (mut max_abs, mut error, mut energy) = (0f64, 0f64, 0f64);
        for (&a, &b) in a.iter().zip(&b) {
            assert!(a.is_finite() && b.is_finite());
            let delta = f64::from(a) - f64::from(b);
            max_abs = max_abs.max(delta.abs());
            error += delta * delta;
            energy += f64::from(b).powi(2);
        }
        assert!(energy > 0.);
        let changed_greedy = candidate
            .argmax(1)?
            .to_vec1::<u32>()?
            .into_iter()
            .zip(reference.argmax(1)?.to_vec1::<u32>()?)
            .filter(|(x, y)| x != y)
            .count();
        println!("{name} compared={} max_abs={max_abs:.9e} relative_l2={:.9e} changed_greedy={changed_greedy}", a.len(), (error/energy).sqrt());
        Ok(())
    };
    measure("full", &full, &expected)?;
    assert_ne!(
        vec(&full),
        vec(&expected),
        "the authored packed weight must affect logits"
    );

    let replay = |session: &mut Session<'_>, expected_dispatch: u64| -> Result<_> {
        session.reset()?;
        assert_eq!(session.position(), 0);
        assert_eq!(cache_contents(session), empty);
        let mut start = 0;
        let mut steps = Vec::new();
        let mut logits = Vec::new();
        for count in &splits {
            let end = start + count;
            let (chunk, dispatch) =
                session.forward_observed(&tokens[start..end], None, |_, _, _| Ok(()))?;
            assert_eq!(dispatch, expected_dispatch);
            assert_eq!(session.position(), end);
            steps.push(cache_contents(session));
            logits.push(chunk);
            start = end;
        }
        assert_eq!(start, tokens.len());
        Ok((Tensor::cat(&logits, 0)?, steps))
    };
    let (dense_chunked, _) = replay(&mut baseline, 0)?;
    let (mixed_chunked, caches) = replay(&mut session, 1)?;
    let (after_reset, repeated_caches) = replay(&mut session, 1)?;
    assert_eq!(vec(&mixed_chunked), vec(&after_reset));
    assert_eq!(caches, repeated_caches);
    let len = tokens.len() - 1;
    measure(
        "chunked_prefill",
        &mixed_chunked.narrow(0, 0, len)?,
        &dense_chunked.narrow(0, 0, len)?,
    )?;
    measure(
        "cached_decode",
        &mixed_chunked.narrow(0, len, 1)?,
        &dense_chunked.narrow(0, len, 1)?,
    )?;
    assert_eq!(vec(&mixed_chunked), vec(&full));
    let last = caches.last().unwrap();
    assert_eq!(
        last.keys().collect::<Vec<_>>(),
        full_cache.keys().collect::<Vec<_>>()
    );
    let mut recurrent_max_abs = 0f32;
    for (name, values) in last {
        let expected = &full_cache[name];
        if name.starts_with("gdn_recurrent_") {
            assert_eq!(values.len(), expected.len());
            for (a, b) in values.iter().zip(expected) {
                let delta = (a - b).abs();
                assert!(delta <= F32_ABS, "{name}: recurrent chunk error {delta}");
                recurrent_max_abs = recurrent_max_abs.max(delta);
            }
        } else {
            assert_eq!(values, expected, "{name}");
        }
    }
    println!("native_cpu_q8_per_forward=1 full_chunked_logits_exact=true recurrent_max_abs={recurrent_max_abs:.9e} reset_replay_exact=true splits={splits:?}");
    Ok(())
}

#[test]
fn qwen4_tiny_text_rejects_nonfinite_lm_head_at_load() -> Result<()> {
    let fixture = data();
    let config: Config = parse(&fixture["config"]);
    for dtype in [DType::F32, DType::BF16] {
        let files = FixtureFiles::new(&fixture, dtype);
        let mut checkpoint = safetensors::load(&files.checkpoint, &Device::Cpu)?;
        let head = &checkpoint["lm_head.weight"];
        let shape = head.shape().clone();
        let finite = vec(head);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut damaged = finite.clone();
            damaged[0] = value;
            checkpoint.insert(
                "lm_head.weight".into(),
                Tensor::from_vec(damaged, &shape, &Device::Cpu)?.to_dtype(dtype)?,
            );
            safetensors::save(&checkpoint, &files.checkpoint)?;
            let error = Model::load(config.clone(), &files.checkpoint)
                .err()
                .unwrap();
            assert!(error.to_string().contains("non-finite lm_head.weight"));
        }
    }
    Ok(())
}

#[test]
fn qwen4_tiny_text_rolls_back_final_projection_overflow() -> Result<()> {
    let fixture = data();
    let config: Config = parse(&fixture["config"]);
    let files = FixtureFiles::new(&fixture, DType::F32);
    let tokens: Vec<u32> = parse(&fixture["tokens"]);
    let prefix = &tokens[..1];
    let model = Model::load(config.clone(), &files.checkpoint)?;
    let hidden = |session: &mut Session<'_>, ids: &[u32]| -> Result<Vec<Vec<f32>>> {
        let mut rows = Vec::new();
        session.forward_observed(ids, None, |_, name, tensor| {
            if name == "final_mix" {
                rows = tensor.to_vec2()?;
            }
            Ok(())
        })?;
        Ok(rows)
    };
    let mut capture = model.start(&files.ple, limits(128))?;
    let safe_rows = [
        hidden(&mut capture, prefix)?.remove(0),
        hidden(&mut capture, prefix)?.remove(0),
    ];
    let mut capture = model.start(&files.ple, limits(128))?;
    capture.forward(prefix, None)?;
    let overflow_rows = hidden(&mut capture, &tokens[1..])?;

    // Choose a finite head row whose dot product overflows on the failing
    // suffix while the prefix and the single-token retry remain finite.
    let (direction, threshold) = overflow_rows
        .iter()
        .find_map(|row| {
            let signs: Vec<f32> = row.iter().map(|value| value.signum()).collect();
            let score = |row: &[f32]| {
                row.iter()
                    .zip(&signs)
                    .map(|(&value, &sign)| f64::from(value) * f64::from(sign))
                    .sum::<f64>()
                    .abs()
            };
            let peak = score(row);
            let safe = safe_rows.iter().map(|row| score(row)).fold(1., f64::max);
            (peak > safe * 1.1).then_some((signs, (peak + safe) * 0.5))
        })
        .expect("fixture separates finite and overflowing continuations");
    let scale = (f64::from(f32::MAX) / threshold) as f32;
    let mut checkpoint = safetensors::load(&files.checkpoint, &Device::Cpu)?;
    let head = &checkpoint["lm_head.weight"];
    let mut values = vec(head);
    for (value, sign) in values.iter_mut().zip(direction) {
        *value = scale * sign;
    }
    assert!(values.iter().all(|value| value.is_finite()));
    checkpoint.insert(
        "lm_head.weight".into(),
        Tensor::from_vec(values, head.shape(), &Device::Cpu)?,
    );
    safetensors::save(&checkpoint, &files.checkpoint)?;
    let model = Model::load(config, &files.checkpoint)?;
    let mut candidate = model.start(&files.ple, limits(128))?;
    let mut control = model.start(&files.ple, limits(128))?;
    assert_eq!(
        vec(&candidate.forward(prefix, None)?),
        vec(&control.forward(prefix, None)?)
    );
    let before = cache_contents(&candidate);
    let error = candidate.forward(&tokens[1..], None).unwrap_err();
    assert!(
        error.to_string().contains("non-finite final logits"),
        "{error}"
    );
    assert_eq!(candidate.position(), prefix.len());
    assert_eq!(cache_contents(&candidate), before);
    assert_eq!(
        vec(&candidate.forward(prefix, None)?),
        vec(&control.forward(prefix, None)?)
    );
    assert_eq!(cache_contents(&candidate), cache_contents(&control));
    Ok(())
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
