use super::*;
use crate::models::qwen4::{gguf_ple_rows::tests::released_inputs, gguf_weight::read_attempts};
use candle::Error;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::Instant,
};

const IDS: [u32; 6] = [17, 289, 248_044, 23, 42, 248_319];
const EXPERT_BYTES: usize = 1_769_472;
const CPU_JOB_BYTES: usize = 5 * 1024 * 1024 * 1024;

fn prefix(expert_bytes: usize, decoded_rows: usize) -> Result<Prefix> {
    open_prefix(expert_bytes, decoded_rows, IDS.len())
}

fn open_prefix(expert_bytes: usize, decoded_rows: usize, max_tokens: usize) -> Result<Prefix> {
    open_prefix_with_pins(expert_bytes, decoded_rows, max_tokens, None, None)
}

fn open_prefix_with_pins(
    expert_bytes: usize,
    decoded_rows: usize,
    max_tokens: usize,
    pins: Option<&[PartPin]>,
    budget: Option<MemoryLimits>,
) -> Result<Prefix> {
    let (parts, hash, hash_limits) = released_inputs()?;
    let limits = Limits {
        attention_weight_bytes: 40 * 1024 * 1024,
        fixed_expert_weight_bytes: 16 * 1024 * 1024,
        selected_expert_bytes: expert_bytes,
        max_tokens,
    };
    let rows = gguf_ple_rows::Spec {
        layer: 1,
        convolution_kernel: 4,
        max_decoded_bytes: decoded_rows * 2048 * size_of::<f32>(),
    };
    let weights = gguf_ple_weights::LayerSpec {
        streams: 4,
        hidden: 2048,
        epsilon: 1e-6,
        max_weight_bytes: 22_446_080,
    };
    match (pins, budget) {
        (Some(pins), Some(budget)) => Prefix::open_authenticated_with_budget(
            pins,
            limits,
            budget,
            hash,
            hash_limits,
            rows,
            weights,
        ),
        (Some(pins), None) => {
            Prefix::open_authenticated(pins, limits, hash, hash_limits, rows, weights)
        }
        (None, None) => Prefix::open(&parts, limits, hash, hash_limits, rows, weights),
        (None, Some(_)) => unreachable!("the budgeted release test requires pinned parts"),
    }
}

fn compare(path: &Path, actual: &[f32], absolute: f32) -> Result<f32> {
    let raw = std::fs::read(path)?;
    assert_eq!(raw.len(), actual.len() * size_of::<f32>(), "{path:?}");
    let mut max = 0f32;
    for (index, (&a, b)) in actual.iter().zip(raw.chunks_exact(4)).enumerate() {
        let b = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let error = (a - b).abs();
        assert!(
            error <= absolute + 1e-4 * b.abs(),
            "{path:?} element {index}: {a} vs {b} (delta {error})"
        );
        max = max.max(error);
    }
    Ok(max)
}

fn bits(data: &[f32]) -> Vec<u32> {
    data.iter().map(|x| x.to_bits()).collect()
}

fn recurrent_prefix(expert_bytes: usize) -> Result<Prefix> {
    open_recurrent_prefix(expert_bytes, IDS.len())
}

fn open_recurrent_prefix(expert_bytes: usize, max_tokens: usize) -> Result<Prefix> {
    open_prefix(EXPERT_BYTES * 48, IDS.len(), max_tokens)?.through_recurrent(
        3,
        40 * 1024 * 1024,
        16 * 1024 * 1024,
        expert_bytes,
    )
}

fn reference_error(path: &Path, actual: &[f32], absolute: f32) -> Result<(f32, usize)> {
    let raw = std::fs::read(path)?;
    assert_eq!(raw.len(), std::mem::size_of_val(actual), "{path:?}");
    Ok(actual
        .iter()
        .zip(raw.chunks_exact(4))
        .fold((0.0f32, 0), |(worst, count), (&a, b)| {
            let b = f32::from_le_bytes(b.try_into().unwrap());
            let error = (a - b).abs();
            let exceeds = !error.is_finite() || error > absolute + 1e-4 * b.abs();
            (worst.max(error), count + usize::from(exceeds))
        }))
}

fn recurrent_reference() -> Result<PathBuf> {
    std::env::var_os("QWEN4_GGUF_RECURRENT_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_RECURRENT_REFERENCE is missing"))
}

fn prefix_through_qsa(
    last_layer: usize,
    max_tokens: usize,
    expert_bytes: impl Fn(usize) -> usize,
    pins: Option<&[PartPin]>,
) -> Result<Prefix> {
    let prefix = open_prefix_with_pins(EXPERT_BYTES * 48, IDS.len(), max_tokens, pins, None)?;
    extend_prefix_through_qsa(prefix, last_layer, max_tokens, expert_bytes)
}

fn extend_prefix_through_qsa(
    mut prefix: Prefix,
    last_layer: usize,
    max_tokens: usize,
    expert_bytes: impl Fn(usize) -> usize,
) -> Result<Prefix> {
    for layer in (3..=last_layer).step_by(4) {
        prefix = prefix
            .through_recurrent(layer, 40 * 1024 * 1024, 16 * 1024 * 1024, EXPERT_BYTES * 48)?
            .through_qsa(Limits {
                attention_weight_bytes: 36_115_456,
                fixed_expert_weight_bytes: 16 * 1024 * 1024,
                selected_expert_bytes: expert_bytes(layer),
                max_tokens,
            })?;
    }
    Ok(prefix)
}

fn prefix_cache<'a>(session: &'a State<'_>) -> Vec<(usize, &'static str, &'a Tensor)> {
    let (conv, recurrent) = session.attention.cache_tensors();
    let (_, ple_conv) = session.ple.cache_tensors();
    let mut tensors = vec![
        (0, "conv", conv),
        (0, "recurrent", recurrent),
        (1, "ple_conv", ple_conv),
    ];
    for (offset, (state, _)) in session.following.iter().enumerate() {
        let layer = offset + 1;
        match state {
            MixerState::Recurrent(state) => {
                let (conv, recurrent) = state.cache_tensors();
                tensors.extend([(layer, "conv", conv), (layer, "recurrent", recurrent)]);
            }
            MixerState::Qsa(state) => {
                let (kv, index) = state.attention.cache_tensors();
                if let Some((key, value)) = kv {
                    tensors.extend([(layer, "keys", key), (layer, "value", value)]);
                }
                let (_, pooled, tail) = index.cache_tensors();
                if let Some(pooled) = pooled {
                    tensors.push((layer, "index_first_pool_norm", pooled));
                }
                if let Some(tail) = tail {
                    tensors.push((layer, "index_key_raw", tail));
                }
            }
        }
    }
    tensors
}

#[derive(PartialEq)]
pub(in crate::models::qwen4) struct CacheSnapshot {
    experts: Option<Vec<gguf_moe::cache::Snapshot>>,
    position: usize,
    expert_read_bytes: usize,
    qsa_positions: BTreeMap<usize, usize>,
    ple_history: Vec<u32>,
    tensors: BTreeMap<(usize, &'static str), CacheTensor>,
}

#[derive(PartialEq)]
struct CacheTensor {
    dtype: candle::DType,
    shape: Vec<usize>,
    bits: Vec<u32>,
}

pub(in crate::models::qwen4) fn cache_bits(session: &State<'_>) -> Result<CacheSnapshot> {
    let qsa_positions = session
        .following
        .iter()
        .enumerate()
        .filter_map(|(offset, (state, _))| match state {
            MixerState::Qsa(state) => {
                let (_, index) = state.attention.cache_tensors();
                Some((offset + 1, index.cache_tensors().0))
            }
            MixerState::Recurrent(_) => None,
        })
        .collect();
    let tensors = prefix_cache(session)
        .into_iter()
        .map(|(layer, name, tensor)| {
            Ok((
                (layer, name),
                CacheTensor {
                    dtype: tensor.dtype(),
                    shape: tensor.dims().to_vec(),
                    bits: bits(&tensor.flatten_all()?.to_vec1::<f32>()?),
                },
            ))
        })
        .collect::<Result<_>>()?;
    Ok(CacheSnapshot {
        experts: session.cache.as_ref().map(|layers| {
            layers
                .iter()
                .map(gguf_moe::cache::LayerCache::snapshot)
                .collect()
        }),
        position: session.position(),
        expert_read_bytes: session.expert_read_bytes(),
        qsa_positions,
        ple_history: session.ple.cache_tensors().0.to_vec(),
        tensors,
    })
}

#[test]
fn failed_forward_preserves_ternary_accounting_until_reset() -> Result<()> {
    use crate::models::qwen4::gguf_ternary::Activity;

    let mut state = ForwardAccounting::default();
    state.commit(
        2,
        Ok((
            (),
            400,
            Activity {
                route_rows: 1,
                dispatches: 1,
            },
        )),
    )?;
    let late_refusal = Err::<((), usize, Activity), _>(Error::msg("head refused the output"));
    assert!(state.commit(3, late_refusal).is_err());
    assert_eq!((state.position, state.expert_read_bytes), (2, 400));
    assert_eq!((state.ternary.route_rows, state.ternary.dispatches), (1, 1));
    state = ForwardAccounting::default();
    assert_eq!((state.position, state.expert_read_bytes), (0, 0));
    assert_eq!((state.ternary.route_rows, state.ternary.dispatches), (0, 0));
    Ok(())
}

#[test]
fn aggregate_budget_rejects_before_decoding_weights() -> Result<()> {
    use crate::models::qwen4::gguf_ple_rows::tests::Fixture;
    use candle::quantized::{gguf_file::Value, GgmlDType, QTensor};

    let marker = QTensor::quantize(
        &Tensor::ones(2, candle::DType::F32, &candle::Device::Cpu)?,
        GgmlDType::F32,
    )?;
    let fixture = Fixture::with_weights(
        [1., 2., 3., 4.],
        &[
            ("blk.0.ssm_a", &marker),
            ("blk.1.marker", &marker),
            ("blk.2.marker", &marker),
        ],
    )?;
    let (paths, hash, hash_limits) = fixture.inputs();
    let split = || -> Result<_> {
        let (mut parts, table) = gguf_split::open(paths)?;
        let metadata = &mut parts[0].1.metadata;
        for (name, value) in [
            ("full_attention_interval", 2),
            ("block_count", 3),
            ("context_length", 8),
            ("embedding_length", 32),
            ("hyper_connection.count", 2),
            ("hyper_connection.low_rank", 4),
            ("expert_count", 4),
            ("expert_feed_forward_length", 8),
            ("expert_shared_feed_forward_length", 8),
            ("ssm.state_size", 4),
            ("ssm.time_step_rank", 2),
            ("ssm.group_count", 1),
            ("ssm.conv_kernel", 3),
            ("ssm.inner_size", 8),
            ("attention.key_length", 8),
            ("attention.head_count_kv", 1),
            ("attention.head_count", 2),
            ("attention.indexer.key_length", 4),
            ("attention.indexer.head_count", 1),
            ("attention.indexer.top_k", 4),
            ("rope.dimension_count", 4),
        ] {
            metadata.insert(format!("qwen4exp.{name}"), Value::U32(value));
        }
        metadata.insert(
            "qwen4exp.attention.compress_ratios".into(),
            Value::Array(vec![Value::I32(0), Value::I32(2), Value::I32(0)]),
        );
        metadata.insert(
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        );
        Ok((parts, table))
    };
    let rows = || gguf_ple_rows::Spec {
        layer: 1,
        convolution_kernel: 4,
        max_decoded_bytes: 256,
    };
    let weights = || gguf_ple_weights::LayerSpec {
        streams: 2,
        hidden: 32,
        epsilon: 1e-6,
        max_weight_bytes: 1024,
    };
    let limits = Limits {
        attention_weight_bytes: 1024,
        fixed_expert_weight_bytes: 1024,
        selected_expert_bytes: 512,
        max_tokens: 4,
    };
    let memory_limits = MemoryLimits {
        blocks: 2,
        max_chunk_tokens: 2,
        max_bytes: usize::MAX,
    };
    let (parts, _) = split()?;
    let (plan, interval) = memory::admit(
        &parts,
        limits,
        memory_limits,
        &hash,
        hash_limits,
        &rows(),
        &weights(),
    )?;
    assert_eq!(interval, 2);
    assert_eq!(plan.fixed_weight_bytes, 16);
    assert_eq!(plan.committed_cache_bytes, 2132);
    assert_eq!(plan.tentative_cache_bytes, plan.committed_cache_bytes);

    let try_load = |limits, max_bytes| {
        Prefix::from_budgeted_split(
            split()?,
            limits,
            MemoryLimits {
                max_bytes,
                ..memory_limits
            },
            hash.clone(),
            hash_limits,
            rows(),
            weights(),
        )
    };
    let message = |result: Result<Prefix>| {
        result
            .err()
            .expect("fixture cannot load weights")
            .to_string()
    };
    let exact = message(try_load(limits, plan.required_bytes));
    assert!(
        exact.contains("missing tensor blk.0.attn_qkv_gate.weight"),
        "{exact}"
    );
    let short = message(try_load(limits, plan.required_bytes - 1));
    assert!(
        short.contains("prefix requires") && short.contains(&plan.required_bytes.to_string()),
        "{short}"
    );
    let overflow = message(try_load(
        Limits {
            selected_expert_bytes: usize::MAX,
            ..limits
        },
        usize::MAX,
    ));
    assert!(overflow.contains("byte count overflow"), "{overflow}");
    Ok(())
}

#[test]
fn gguf_prefix_budget_counts_only_committed_q8_pages() -> Result<()> {
    use crate::models::qwen4::{attention::paged::KvStorage, gguf_ple_rows::tests::Fixture};
    use candle::quantized::{gguf_file::Value, GgmlDType, QTensor};

    let marker = QTensor::quantize(
        &Tensor::ones(2, candle::DType::F32, &candle::Device::Cpu)?,
        GgmlDType::F32,
    )?;
    let fixture = Fixture::with_weights(
        [1., 2., 3., 4.],
        &[("blk.0.ssm_a", &marker), ("blk.1.marker", &marker)],
    )?;
    let (paths, hash, hash_limits) = fixture.inputs();
    let plan = |max_tokens, head_width, storage, max_bytes| -> Result<MemoryPlan> {
        let (mut parts, _) = gguf_split::open(paths)?;
        let metadata = &mut parts[0].1.metadata;
        for (name, value) in [
            ("full_attention_interval", 2),
            ("block_count", 2),
            ("context_length", 65),
            ("embedding_length", 32),
            ("hyper_connection.count", 2),
            ("hyper_connection.low_rank", 4),
            ("expert_count", 4),
            ("expert_feed_forward_length", 8),
            ("expert_shared_feed_forward_length", 8),
            ("ssm.state_size", 4),
            ("ssm.time_step_rank", 2),
            ("ssm.group_count", 1),
            ("ssm.conv_kernel", 3),
            ("ssm.inner_size", 8),
            ("attention.key_length", head_width),
            ("attention.head_count_kv", 1),
            ("attention.head_count", 2),
            ("attention.indexer.key_length", 4),
            ("attention.indexer.head_count", 1),
            ("attention.indexer.top_k", 4),
            ("rope.dimension_count", 4),
        ] {
            metadata.insert(format!("qwen4exp.{name}"), Value::U32(value));
        }
        metadata.insert(
            "qwen4exp.attention.compress_ratios".into(),
            Value::Array(vec![Value::I32(0), Value::I32(2)]),
        );
        // The bounded fixture exercises planning, not the full pinned GSQ-RCO
        // header inventory. Use a staging cap equal to the selected bank so
        // only the storage choice can change the plan at a given context.
        parts.mark_gsq_rco_for_memory_test(512);
        parts.kv_storage = storage;
        assert_eq!(
            parts.kv_pages(max_tokens),
            (max_tokens > 64).then_some(storage)
        );

        let (plan, interval) = memory::admit(
            &parts,
            Limits {
                attention_weight_bytes: 1024,
                fixed_expert_weight_bytes: 1024,
                selected_expert_bytes: 512,
                max_tokens,
            },
            MemoryLimits {
                blocks: 2,
                max_chunk_tokens: 2,
                max_bytes,
            },
            &hash,
            hash_limits,
            &gguf_ple_rows::Spec {
                layer: 1,
                convolution_kernel: 4,
                max_decoded_bytes: 256,
            },
            &gguf_ple_weights::LayerSpec {
                streams: 2,
                hidden: 32,
                epsilon: 1e-6,
                max_weight_bytes: 1024,
            },
        )?;
        assert_eq!(interval, 2);
        Ok(plan)
    };

    let fixed_bytes = |p: &MemoryPlan| {
        (
            p.fixed_weight_bytes,
            p.tentative_cache_bytes,
            p.peak_workspace_bytes,
            p.max_chunk_tokens,
        )
    };
    let f32_64 = plan(64, 32, KvStorage::F32, usize::MAX)?;
    let q8_64 = plan(64, 32, KvStorage::Q8_0, usize::MAX)?;
    assert_eq!(fixed_bytes(&f32_64), (16, 18_740, 1_048_576, 2));
    assert_eq!(f32_64.committed_cache_bytes, 18_740);
    assert_eq!(f32_64.required_bytes, 1_086_072);
    assert_eq!(fixed_bytes(&f32_64), fixed_bytes(&q8_64));
    assert_eq!(f32_64.committed_cache_bytes, q8_64.committed_cache_bytes);
    assert_eq!(f32_64.required_bytes, q8_64.required_bytes);

    let f32_65 = plan(65, 32, KvStorage::F32, usize::MAX)?;
    let q8_65 = plan(65, 32, KvStorage::Q8_0, usize::MAX)?;
    assert_eq!(fixed_bytes(&f32_65), (16, 19_380, 1_048_576, 2));
    assert_eq!(f32_65.committed_cache_bytes, 19_380);
    assert_eq!(q8_65.committed_cache_bytes, 7_160);
    assert_eq!(f32_65.required_bytes, 1_087_352);
    assert_eq!(q8_65.required_bytes, 1_075_132);
    assert_eq!(fixed_bytes(&f32_65), fixed_bytes(&q8_65));
    // One indexed layer, one KV head: two banks, 65 rows, 128 F32
    // bytes versus one 34-byte Q8_0 block per row.
    assert_eq!(
        f32_65.committed_cache_bytes - q8_65.committed_cache_bytes,
        12_220
    );
    assert_eq!(f32_65.required_bytes - q8_65.required_bytes, 12_220);

    let exact = plan(65, 32, KvStorage::Q8_0, q8_65.required_bytes)?;
    assert_eq!(exact.required_bytes, q8_65.required_bytes);
    assert_eq!(exact.committed_cache_bytes, q8_65.committed_cache_bytes);
    assert_eq!(fixed_bytes(&exact), fixed_bytes(&q8_65));
    let short = plan(65, 32, KvStorage::Q8_0, q8_65.required_bytes - 1)
        .unwrap_err()
        .to_string();
    assert!(short.contains("prefix requires"), "{short}");
    let misaligned = plan(65, 31, KvStorage::Q8_0, usize::MAX)
        .unwrap_err()
        .to_string();
    assert!(
        misaligned.contains("whole 32-channel blocks per head"),
        "{misaligned}"
    );
    Ok(())
}

#[test]
fn gguf_prefix_token_admission_checks_chunk_sequence_and_overflow() -> Result<()> {
    let limits = TokenLimits {
        chunk: 3,
        sequence: 6,
    };
    assert_eq!(limits.end(3, 3)?, 6);
    assert!(limits
        .end(0, 0)
        .unwrap_err()
        .to_string()
        .contains("chunk needs"));
    assert!(limits
        .end(0, 4)
        .unwrap_err()
        .to_string()
        .contains("chunk needs"));
    assert!(limits
        .end(6, 1)
        .unwrap_err()
        .to_string()
        .contains("context exceeds"));
    assert!(limits
        .end(usize::MAX, 1)
        .unwrap_err()
        .to_string()
        .contains("context exceeds"));
    Ok(())
}

#[test]
#[ignore = "requires the authenticated GGUF split and executes both indexed blocks"]
fn released_gguf_prefix_admission_and_two_qsa_rollback() -> Result<()> {
    check_prefix_rollback(7, &[3, 7], None)
}

#[test]
#[ignore = "requires the authenticated Qwen4 GGUF split through layer 11"]
fn released_gguf_prefix_rolls_back_third_qsa() -> Result<()> {
    check_prefix_rollback(11, &[11], None)
}

#[test]
#[ignore = "requires the pinned released Qwen4 split"]
fn released_gguf_decoder_rolls_back_final_block() -> Result<()> {
    check_prefix_rollback(39, &[39], Some(&released_pins()?))
}

fn check_prefix_rollback(
    last_layer: usize,
    refusal_layers: &[usize],
    pins: Option<&[PartPin]>,
) -> Result<()> {
    let mut recurrent = prefix(EXPERT_BYTES * 48, IDS.len())?.with_chunk_limit(3)?;
    let mut session = recurrent.start()?;
    let clean_reads = read_attempts::snapshot();
    let before = cache_bits(&session)?;
    assert!(session
        .forward(&IDS[..4])
        .unwrap_err()
        .to_string()
        .contains("chunk needs"));
    assert_eq!(
        read_attempts::snapshot(),
        clean_reads,
        "chunk refusal attempted reads"
    );
    assert!(cache_bits(&session)? == before);
    session.forward(&IDS[..3])?;
    session.forward(&IDS[3..])?;
    let before = cache_bits(&session)?;
    let reads = read_attempts::snapshot();
    assert!(reads
        .iter()
        .zip(clean_reads)
        .all(|(&observed, before)| observed > before));
    assert!(session
        .forward(&[u32::MAX])
        .unwrap_err()
        .to_string()
        .contains("context exceeds"));
    assert_eq!(
        read_attempts::snapshot(),
        reads,
        "recurrent context refusal attempted reads"
    );
    assert!(cache_bits(&session)? == before);
    session.reset()?;
    assert_eq!(session.position(), 0);
    drop(recurrent);

    let started = Instant::now();
    let mut control = if let Some(pins) = pins {
        open_prefix_with_pins(
            EXPERT_BYTES * 48,
            IDS.len(),
            IDS.len(),
            Some(pins),
            Some(MemoryLimits {
                blocks: last_layer + 1,
                max_chunk_tokens: IDS.len(),
                max_bytes: CPU_JOB_BYTES,
            }),
        )?
    } else {
        prefix_through_qsa(last_layer, IDS.len(), |_| EXPERT_BYTES * 48, None)?
    };
    let load = started.elapsed();
    let mut session = control.start()?;
    let started = Instant::now();
    session.forward(&IDS[..5])?;
    let prefill = started.elapsed();
    let started = Instant::now();
    session.forward(&IDS[5..])?;
    let decode = started.elapsed();
    let before = cache_bits(&session)?;
    let reads = read_attempts::snapshot();
    let mut visited = false;
    let error = session
        .forward_observed(&[u32::MAX], |_, _, _| visited = true)
        .unwrap_err();
    assert!(error.to_string().contains("context exceeds"), "{error}");
    assert!(!visited);
    assert_eq!(
        read_attempts::snapshot(),
        reads,
        "connected context refusal attempted reads"
    );
    assert!(cache_bits(&session)? == before);
    let tensors = prefix_cache(&session);
    let bytes = |names: &[&str]| -> usize {
        tensors
            .iter()
            .filter(|(_, name, _)| names.contains(name))
            .map(|(_, _, tensor)| tensor.elem_count() * tensor.dtype().size_in_bytes())
            .sum()
    };
    let ple = bytes(&["ple_conv"]) + std::mem::size_of_val(session.ple.cache_tensors().0);
    println!(
        "gguf timers load_ms={} prefill5_ms={} decode1_ms={} cache_gdn={} cache_kv={} cache_index={} cache_ple={ple}",
        load.as_millis(), prefill.as_millis(), decode.as_millis(), bytes(&["conv", "recurrent"]),
        bytes(&["keys", "value"]), bytes(&["index_first_pool_norm", "index_key_raw"]),
    );
    let started = Instant::now();
    session.reset()?;
    println!("gguf timer reset_ms={}", started.elapsed().as_millis());
    let empty = cache_bits(&session)?;
    assert_eq!(empty.position, 0);
    assert_eq!(empty.expert_read_bytes, 0);
    let mut fifth = None;
    for token in IDS[..5].chunks_exact(1) {
        fifth = Some(session.forward(token)?);
    }
    let before = cache_bits(&session)?;
    let sixth = session.forward(&IDS[5..])?;
    let next = cache_bits(&session)?;
    drop(control);

    let output_bits = |tensor: &Tensor| -> Result<Vec<u32>> {
        Ok(bits(&tensor.flatten_all()?.to_vec1::<f32>()?))
    };
    for &failing_layer in refusal_layers {
        let budget = |layer| EXPERT_BYTES * if failing_layer == layer { 8 } else { 48 };
        let mut model = prefix_through_qsa(last_layer, IDS.len() + 1, budget, pins)?;
        let mut session = model.start()?;
        let mut actual = None;
        for token in IDS[..5].chunks_exact(1) {
            actual = Some(session.forward(token)?);
        }
        assert_eq!(
            output_bits(&actual.unwrap())?,
            output_bits(fifth.as_ref().unwrap())?
        );
        assert!(cache_bits(&session)? == before);
        for layer in (3..=last_layer).step_by(4) {
            assert_eq!(before.qsa_positions[&layer], 5);
            assert!(before
                .tensors
                .contains_key(&(layer, "index_first_pool_norm")));
            assert!(before.tensors.contains_key(&(layer, "index_key_raw")));
        }
        let reads = read_attempts::snapshot();
        let mut last_attention = None;
        let error = session
            .forward_observed(&[IDS[5], IDS[0]], |layer, stage, _| {
                if stage == "attention" {
                    last_attention = Some(layer);
                }
            })
            .unwrap_err();
        assert!(
            error.to_string().contains("selected experts need"),
            "{error}"
        );
        assert_eq!(last_attention, Some(failing_layer));
        assert!(read_attempts::snapshot()
            .iter()
            .zip(reads)
            .all(|(&actual, before)| actual > before));
        assert!(
            cache_bits(&session)? == before,
            "layer {failing_layer} changed live state"
        );
        assert_eq!(
            output_bits(&session.forward(&IDS[5..])?)?,
            output_bits(&sixth)?
        );
        assert!(
            cache_bits(&session)? == next,
            "layer {failing_layer} recovery changed cache"
        );
        session.reset()?;
        assert!(cache_bits(&session)? == empty);
        println!("layer {failing_layer} expert refusal after tentative QSA: all caches, position, counters and continuation exact");
    }
    Ok(())
}

#[test]
#[ignore = "requires the authenticated GGUF split and pinned ggml layer 4–7 witnesses"]
fn released_gguf_prefix_runs_through_second_qsa() -> Result<()> {
    let root = std::env::var_os("QWEN4_GGUF_SECOND_QSA_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_SECOND_QSA_REFERENCE is missing"))?;
    let capture = std::env::var_os("QWEN4_GGUF_SECOND_QSA_CAPTURE").map(PathBuf::from);
    check_prefix_parity(&[(7, root)], capture, None, None)
}

#[test]
#[ignore = "requires the authenticated GGUF split and pinned ggml layer 8–11 witnesses"]
fn released_gguf_prefix_runs_through_third_qsa() -> Result<()> {
    check_released_prefix_parity(None, None, None)
}

#[test]
#[ignore = "requires the pinned GGUF split and pinned ggml layer 8–11 witnesses"]
fn released_authenticated_gguf_prefix_matches_third_qsa() -> Result<()> {
    check_released_prefix_parity(Some(&released_pins()?), None, None)
}

#[test]
#[ignore = "requires the pinned GGUF split and pinned ggml layer 8–11 witnesses"]
fn released_budgeted_gguf_prefix_matches_third_qsa() -> Result<()> {
    check_released_prefix_parity(
        Some(&released_pins()?),
        Some(MemoryLimits {
            blocks: 12,
            max_chunk_tokens: IDS.len(),
            max_bytes: CPU_JOB_BYTES,
        }),
        None,
    )
}

#[test]
#[ignore = "requires the authenticated GGUF split and pinned ggml witnesses through block 39"]
fn released_budgeted_gguf_decoder_matches_ggml() -> Result<()> {
    let tail = std::env::var_os("QWEN4_GGUF_DECODER_REFERENCE")
        .ok_or_else(|| Error::msg("QWEN4_GGUF_DECODER_REFERENCE is missing"))?;
    check_released_prefix_parity(
        Some(&released_pins()?),
        Some(MemoryLimits {
            blocks: 40,
            max_chunk_tokens: IDS.len(),
            max_bytes: CPU_JOB_BYTES,
        }),
        Some(PathBuf::from(tail)),
    )
}

fn released_pins() -> Result<Vec<PartPin>> {
    #[derive(serde::Deserialize)]
    struct Pin {
        file: String,
        bytes: u64,
        sha256: [u8; 32],
    }
    let path = std::env::var_os("QWEN4_GGUF_PART_PINS")
        .ok_or_else(|| Error::msg("QWEN4_GGUF_PART_PINS is missing"))?;
    let expected: Vec<Pin> = serde_json::from_slice(&std::fs::read(path)?).map_err(Error::wrap)?;
    let (paths, _, _) = released_inputs()?;
    assert_eq!(expected.len(), paths.len());
    Ok(paths
        .into_iter()
        .zip(expected)
        .map(|(path, pin)| {
            assert_eq!(
                path.file_name().and_then(|name| name.to_str()),
                Some(pin.file.as_str())
            );
            PartPin {
                path,
                bytes: pin.bytes,
                sha256: pin.sha256,
            }
        })
        .collect())
}

fn check_released_prefix_parity(
    pins: Option<&[PartPin]>,
    budget: Option<MemoryLimits>,
    tail: Option<PathBuf>,
) -> Result<()> {
    let second = PathBuf::from(
        std::env::var_os("QWEN4_GGUF_SECOND_QSA_REFERENCE")
            .ok_or_else(|| Error::msg("QWEN4_GGUF_SECOND_QSA_REFERENCE is missing"))?,
    );
    let third = PathBuf::from(
        std::env::var_os("QWEN4_GGUF_THIRD_QSA_REFERENCE")
            .ok_or_else(|| Error::msg("QWEN4_GGUF_THIRD_QSA_REFERENCE is missing"))?,
    );
    let mut sections = vec![(7, second), (11, third)];
    if let Some(tail) = tail {
        sections.push((39, tail));
    }
    check_prefix_parity(&sections, None, pins, budget)
}

fn check_prefix_parity(
    sections: &[(usize, PathBuf)],
    capture: Option<PathBuf>,
    pins: Option<&[PartPin]>,
    budget: Option<MemoryLimits>,
) -> Result<()> {
    let last_layer = sections.last().unwrap().0;
    let reference_dir = |layer| {
        sections
            .iter()
            .find(|(end, _)| layer <= *end)
            .unwrap()
            .1
            .join("reference")
    };
    let fixture = |path: &Path, width: usize| -> Result<Tensor> {
        let data = std::fs::read(path)?;
        assert_eq!(data.len() % (width * size_of::<f32>()), 0, "{path:?}");
        let rows = data.len() / (width * size_of::<f32>());
        Tensor::from_raw_buffer(
            &data,
            candle::DType::F32,
            &[rows, width],
            &candle::Device::Cpu,
        )
    };
    let first_qsa = PathBuf::from(
        std::env::var_os("QWEN4_GGUF_QSA_REFERENCE")
            .ok_or_else(|| Error::msg("QWEN4_GGUF_QSA_REFERENCE is missing"))?,
    );
    let mut qsa_reference = BTreeMap::from([(3, first_qsa)]);
    let mut start = 7;
    for (end, path) in sections {
        let root = path.join("text-reference");
        for layer in (start..=*end).step_by(4) {
            let witness = if start == *end {
                root.clone()
            } else {
                root.join(format!("layer-{layer}"))
            };
            qsa_reference.insert(layer, witness);
        }
        start = end + 4;
    }
    let sequence = IDS.len() + usize::from(budget.is_some());
    let prefix = open_prefix_with_pins(EXPERT_BYTES * 48, IDS.len(), sequence, pins, budget)?;
    let mut model = if let Some(budget) = budget {
        let plan = prefix.memory_plan().expect("missing aggregate plan");
        assert_eq!(prefix.following.len() + 1, budget.blocks);
        assert_eq!(budget.blocks, last_layer + 1);
        assert!(plan.required_bytes <= budget.max_bytes);
        assert_eq!(
            plan.required_bytes,
            plan.fixed_weight_bytes
                + plan.committed_cache_bytes
                + plan.tentative_cache_bytes
                + plan.peak_workspace_bytes
        );
        println!("aggregate CPU plan {plan:?}");
        prefix
    } else {
        extend_prefix_through_qsa(prefix, last_layer, sequence, |_| EXPERT_BYTES * 48)?
    };
    let plan = model.memory_plan();
    let mut session = model.start()?;
    let mut outside = 0;
    let mut route_errors = 0;
    for (schedule, chunks) in [
        ("one-shot", &[6][..]),
        ("5plus1", &[5, 1][..]),
        ("3plus2plus1", &[3, 2, 1][..]),
    ] {
        let mut first = Vec::new();
        let mut first_outputs = Vec::new();
        for replay in [false, true] {
            session.reset()?;
            for &layer in qsa_reference.keys() {
                let MixerState::Qsa(state) = &session.following[layer - 1].0 else {
                    panic!("expected QSA at layer {layer}");
                };
                let (kv, index) = state.attention.cache_tensors();
                let (count, pool, tail) = index.cache_tensors();
                assert!(kv.is_none() && pool.is_none() && tail.is_none());
                assert_eq!(count, 0);
            }
            let mut rows = BTreeMap::<(usize, &str), Vec<f32>>::new();
            let mut routes = BTreeMap::<usize, Vec<u8>>::new();
            let mut position = 0;
            let mut cache_errors = vec![0f32; last_layer + 1];
            for (step, &count) in chunks.iter().enumerate() {
                let mut selected = BTreeMap::new();
                let mut observed_qsa = BTreeSet::new();
                let result = session.forward_observed(
                    &IDS[position..position + count],
                    |layer, stage, value| {
                        if qsa_reference.contains_key(&layer) && stage == "selected_ids" {
                            assert!(observed_qsa.insert(layer));
                            for (offset, ids) in
                                value.to_vec2::<i32>().unwrap().into_iter().enumerate()
                            {
                                let selected: Vec<_> =
                                    ids.into_iter().filter(|&id| id >= 0).collect();
                                assert_eq!(
                                    selected,
                                    (0..=(position + offset) as i32).collect::<Vec<_>>()
                                );
                            }
                        }
                        if stage == "expert_ids" {
                            let ids = value.flatten_all().unwrap().to_vec1::<u32>().unwrap();
                            selected.insert(layer, ids.iter().collect::<BTreeSet<_>>().len());
                            if layer >= 4 {
                                routes
                                    .entry(layer)
                                    .or_default()
                                    .extend(ids.into_iter().flat_map(u32::to_le_bytes));
                            }
                            return;
                        }
                        if layer < 4 {
                            return;
                        }
                        match stage {
                            "attention" | "ffn_input" | "routed" | "shared" | "weights"
                            | "residual" => {
                                rows.entry((layer, stage))
                                    .or_default()
                                    .extend(value.flatten_all().unwrap().to_vec1::<f32>().unwrap());
                            }
                            _ => (),
                        }
                    },
                )?;
                position += count;
                assert_eq!(session.position(), position);
                let total = selected.values().sum::<usize>() * EXPERT_BYTES;
                let peak = selected.values().copied().max().unwrap() * EXPERT_BYTES;
                assert_eq!(selected.len(), last_layer + 1);
                assert!(observed_qsa.iter().eq(qsa_reference.keys()));
                assert_eq!(session.expert_read_bytes(), total);
                let values = bits(&result.flatten_all()?.to_vec1::<f32>()?);
                if let Some(plan) = plan {
                    let tensor_bytes = prefix_cache(&session)
                        .iter()
                        .map(|(_, _, tensor)| tensor.elem_count() * tensor.dtype().size_in_bytes())
                        .sum::<usize>();
                    let hash_bytes = std::mem::size_of_val(session.ple.cache_tensors().0);
                    assert!(tensor_bytes + hash_bytes <= plan.committed_cache_bytes);
                }
                let snapshot = cache_bits(&session)?;
                if replay {
                    assert_eq!(
                        values, first_outputs[step],
                        "{schedule}/{position}: output reset"
                    );
                    assert!(
                        snapshot == first[step],
                        "{schedule}/{position}: cache reset"
                    );
                    continue;
                }
                first.push(snapshot);
                first_outputs.push(values);
                println!(
                    "gguf expert reads {schedule}/{position}: total={total} peak_block={peak}"
                );
                for (layer, stage, actual) in prefix_cache(&session) {
                    if layer < 3 {
                        continue;
                    }
                    let (error, count) = if let Some(root) = qsa_reference.get(&layer) {
                        let width = if stage.starts_with("index") { 128 } else { 512 };
                        let file = root.join(format!("{schedule}-{stage}.f32"));
                        let (offset, length) = match stage {
                            "index_first_pool_norm" => (0, position / 4),
                            "index_key_raw" => (position / 4 * 4, position % 4),
                            _ => (0, position),
                        };
                        let expected = fixture(&file, width)?.narrow(0, offset, length)?;
                        let actual = actual.reshape((length, ()))?.narrow(1, 0, width)?;
                        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
                        let actual = actual.flatten_all()?.to_vec1::<f32>()?;
                        actual.iter().zip(&expected).fold(
                            (0f32, 0usize),
                            |(max, count), (&a, &b)| {
                                let diff = (a - b).abs();
                                (
                                    max.max(diff),
                                    count
                                        + usize::from(
                                            !diff.is_finite() || diff > 2e-5 + 1e-4 * b.abs(),
                                        ),
                                )
                            },
                        )
                    } else {
                        let path = reference_dir(layer)
                            .join(format!("layer-{layer}-{schedule}-{position}-{stage}.f32"));
                        reference_error(&path, &actual.flatten_all()?.to_vec1::<f32>()?, 2e-5)?
                    };
                    outside += count;
                    cache_errors[layer] = cache_errors[layer].max(error);
                }
                for &layer in qsa_reference.keys() {
                    let MixerState::Qsa(state) = &session.following[layer - 1].0 else {
                        unreachable!()
                    };
                    let (kv, index) = state.attention.cache_tensors();
                    let (seen, pool, tail) = index.cache_tensors();
                    assert_eq!(seen, position);
                    assert_eq!(kv.unwrap().0.dim(0)?, position);
                    assert_eq!(pool.map_or(0, |t| t.dims()[0]), position / 4);
                    assert_eq!(tail.map_or(0, |t| t.dims()[0]), position % 4);
                }
            }
            assert_eq!(position, IDS.len());
            if replay {
                println!("layers 4–{last_layer} {schedule}: exact output and cache reset");
                continue;
            }
            for layer in 4..=last_layer {
                let reference = reference_dir(layer);
                let ids = std::fs::read(
                    reference.join(format!("layer-{layer}-{schedule}-expert_ids.i32")),
                )?;
                let errors = usize::from(ids != routes[&layer]);
                route_errors += errors;
                let mut measures = BTreeMap::new();
                for stage in [
                    "attention",
                    "ffn_input",
                    "routed",
                    "shared",
                    "weights",
                    "residual",
                ] {
                    let actual = &rows[&(layer, stage)];
                    if let Some(capture) = &capture {
                        use std::io::Write;
                        let bytes: Vec<_> = actual
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect();
                        std::fs::File::create_new(
                            capture.join(format!("layer-{layer}-{schedule}-{stage}.f32")),
                        )?
                        .write_all(&bytes)?;
                    }
                    let file = match qsa_reference.get(&layer) {
                        Some(root) if stage == "attention" => {
                            root.join(format!("{schedule}-attention.f32"))
                        }
                        _ => reference.join(format!("layer-{layer}-{schedule}-{stage}.f32")),
                    };
                    let tolerance = if stage == "weights" { 1e-6 } else { 2e-5 };
                    let error = reference_error(&file, actual, tolerance)?;
                    if stage == "residual" || stage == "weights" {
                        let expected = std::fs::read(&file)?;
                        assert!(
                            actual
                                .iter()
                                .flat_map(|value| value.to_le_bytes())
                                .eq(expected),
                            "{file:?}: byte mismatch (max abs {})",
                            error.0
                        );
                    }
                    outside += error.1;
                    measures.insert(stage, error);
                }
                let cache_error = cache_errors[layer];
                println!("layer {layer} {schedule}: route mismatches={errors}, cache max={cache_error}, {measures:?}");
            }
        }
    }
    assert_eq!(route_errors, 0, "ordered expert selection changed");
    assert_eq!(outside, 0, "layers 4–{last_layer} GGUF parity");
    if budget.is_some() {
        let error = model
            .with_chunk_limit(sequence)
            .err()
            .expect("cannot grow past the planned chunk");
        assert!(error.to_string().contains("chunk limit"));
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned GGUF split and the first QSA attention and MoE receipts"]
fn released_gguf_prefix_runs_first_qsa_block() -> Result<()> {
    let reference = std::env::var_os("QWEN4_GGUF_QSA_FFN_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_QSA_FFN_REFERENCE is missing"))?;
    let attention_reference = std::env::var_os("QWEN4_GGUF_QSA_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_QSA_REFERENCE is missing"))?;
    let mut model = recurrent_prefix(EXPERT_BYTES * 48)?.through_qsa(Limits {
        attention_weight_bytes: 36_115_456,
        fixed_expert_weight_bytes: 16 * 1024 * 1024,
        selected_expert_bytes: EXPERT_BYTES * 48,
        max_tokens: IDS.len(),
    })?;
    let mut session = model.start()?;
    let mut baseline = Vec::new();
    let mut outside = 0;
    for (name, chunks, replay) in [
        ("one-shot", &[6][..], false),
        ("5plus1", &[5, 1][..], false),
        ("3plus2plus1", &[3, 2, 1][..], false),
        ("5plus1", &[5, 1][..], true),
    ] {
        session.reset()?;
        let mut pos = 0;
        let mut outputs = Vec::new();
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        let mut stages = BTreeMap::<&str, Vec<f32>>::new();
        for &count in chunks {
            let output =
                session.forward_observed(&IDS[pos..pos + count], |layer, stage, value| {
                    if layer != 3 {
                        return;
                    }
                    let flat = value.flatten_all().unwrap();
                    match stage {
                        "expert_ids" => ids.extend(
                            flat.to_vec1::<u32>()
                                .unwrap()
                                .into_iter()
                                .flat_map(u32::to_le_bytes),
                        ),
                        "weights" => weights.extend(flat.to_vec1::<f32>().unwrap()),
                        "mixed" | "query_gate" | "query_norm" | "key_norm" | "query"
                        | "context" | "gated" | "projected" | "attention" | "ffn_input"
                        | "routed" | "shared" => {
                            stages
                                .entry(stage)
                                .or_default()
                                .extend(flat.to_vec1::<f32>().unwrap());
                        }
                        _ => (),
                    }
                })?;
            outputs.extend(output.flatten_all()?.to_vec1::<f32>()?);
            pos += count;
        }
        assert_eq!(pos, IDS.len());
        let prefix = format!("layer-3-{name}");
        assert_eq!(
            ids,
            std::fs::read(reference.join(format!("{prefix}-expert_ids.i32")))?
        );
        let mut errors = BTreeMap::new();
        for (stage, values) in stages {
            let path = match stage {
                "ffn_input" | "routed" | "shared" => {
                    reference.join(format!("{prefix}-{stage}.f32"))
                }
                _ => attention_reference.join(format!("{name}-{stage}.f32")),
            };
            let error = reference_error(&path, &values, 2e-5)?;
            outside += error.1;
            errors.insert(stage, error);
        }
        let (weights_error, weights_outside) = reference_error(
            &reference.join(format!("{prefix}-weights.f32")),
            &weights,
            1e-6,
        )?;
        let (error, residual_outside) = reference_error(
            &reference.join(format!("{prefix}-residual.f32")),
            &outputs,
            2e-5,
        )?;
        outside += weights_outside + residual_outside;
        if replay {
            assert!(bits(&outputs) == baseline, "QSA prefix changed after reset");
        } else if name == "5plus1" {
            baseline = bits(&outputs);
        }
        let charged = session.expert_read_bytes();
        let err = session.forward(&IDS[..1]).unwrap_err();
        assert!(err.to_string().contains("context exceeds"), "{err}");
        assert_eq!(session.expert_read_bytes(), charged);
        let (MixerState::Qsa(state), _) = &session.following[2] else {
            panic!("expected QSA after two recurrent blocks");
        };
        assert_eq!(state.attention.position(), IDS.len());
        println!("layer 3 {name} replay={replay}: residual {error} / {residual_outside} outside, routing weights {weights_error}, stages {errors:?}");
    }
    assert_eq!(outside, 0, "first QSA integrated parity");
    Ok(())
}

#[test]
#[ignore = "requires the pinned GGUF split and the independent layer-3 FFN witnesses"]
fn released_gguf_first_qsa_ffn_on_shared_attention() -> Result<()> {
    let witness = |name| -> Result<PathBuf> {
        std::env::var_os(name)
            .map(PathBuf::from)
            .ok_or_else(|| Error::msg(format!("{name} is missing")))
    };
    let attention = witness("QWEN4_GGUF_QSA_REFERENCE")?;
    let reference = witness("QWEN4_GGUF_QSA_FFN_REFERENCE")?;
    if let Some(capture) = std::env::var_os("QWEN4_GGUF_QSA_CAPTURE") {
        use std::io::Write;
        let mut prefix = recurrent_prefix(EXPERT_BYTES * 48)?.through_qsa(Limits {
            attention_weight_bytes: 36_115_456,
            fixed_expert_weight_bytes: 16 * 1024 * 1024,
            selected_expert_bytes: EXPERT_BYTES * 48,
            max_tokens: IDS.len(),
        })?;
        let mut actual = None;
        prefix
            .start()?
            .forward_observed(&IDS, |layer, stage, value| {
                if layer == 3 && stage == "attention" {
                    actual = Some(value.clone());
                }
            })?;
        let actual = actual.ok_or_else(|| Error::msg("missing connected attention witness"))?;
        let values = actual.flatten_all()?.to_vec1::<f32>()?;
        let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        std::fs::File::create_new(PathBuf::from(capture).join("attention.f32"))?
            .write_all(&bytes)?;
    }
    let (paths, _, _) = released_inputs()?;
    let (mut parts, _) = super::super::gguf_split::open(&paths)?;
    let ffn = gguf_moe::Layer::open(&mut parts, 3, 16 * 1024 * 1024, EXPERT_BYTES * 48)?;
    let input = std::fs::read(attention.join("one-shot-attention.f32"))?;
    assert_eq!(input.len(), IDS.len() * 8192 * size_of::<f32>());
    let input = Tensor::from_raw_buffer(
        &input,
        candle::DType::F32,
        &[IDS.len(), 8192],
        &candle::Device::Cpu,
    )?;
    let mut stages = BTreeMap::new();
    ffn.trace_mix(&input, |stage, value| {
        stages.insert(stage, value.clone());
    })?;
    let (residual, _, _) = ffn.forward(&mut parts, &input, |stage, value| {
        stages.insert(stage, value.clone());
    })?;
    stages.insert("residual", residual);
    let mut outside = 0;
    for (stage, actual) in stages {
        let path = reference.join(format!("layer-3-one-shot-{stage}.f32"));
        let flat = actual.flatten_all()?;
        if stage == "expert_ids" {
            let bytes: Vec<_> = flat
                .to_vec1::<u32>()?
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(bytes, std::fs::read(path.with_extension("i32"))?);
        } else {
            let tolerance = if stage == "weights" { 1e-6 } else { 2e-5 };
            let (max, count) = reference_error(&path, &flat.to_vec1::<f32>()?, tolerance)?;
            outside += count;
            println!("layer 3 shared attention {stage}: max {max}, {count} outside");
        }
    }
    assert_eq!(outside, 0, "layer-3 FFN on identical inputs");
    Ok(())
}

#[test]
#[ignore = "requires the pinned GGUF, layer-0 residual, and a test-owned output directory"]
fn capture_released_gguf_prefix_boundaries() -> Result<()> {
    let inputs = std::env::var_os("QWEN4_GGUF_MOE_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_MOE_REFERENCE is missing"))?;
    let capture = std::env::var_os("QWEN4_GGUF_BOUNDARY_CAPTURE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_BOUNDARY_CAPTURE is missing"))?;
    let write = |name: &str, tensor: &Tensor| -> Result<()> {
        use std::io::Write;
        let bytes: Vec<u8> = tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(capture.join(format!("{name}.f32")))?;
        file.write_all(&bytes)?;
        Ok(())
    };
    let frozen = std::fs::read(inputs.join("outputs/layer0.f32"))?;
    assert_eq!(frozen.len(), IDS.len() * 8192 * size_of::<f32>());
    let frozen = Tensor::from_vec(
        frozen
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>(),
        (IDS.len(), 8192),
        &candle::Device::Cpu,
    )?;

    let mut prefix = recurrent_prefix(EXPERT_BYTES * 48)?;
    let attention = prefix.attention.start()?.forward(&IDS)?;
    let mut first_mix = BTreeMap::new();
    prefix.experts.trace_mix(&attention, |stage, value| {
        first_mix.insert(stage, value.clone());
    })?;
    write("layer0-attention", &attention)?;
    for (stage, witness) in &first_mix {
        write(&format!("layer0-mix-{stage}"), witness)?;
    }
    let mut observations = BTreeMap::new();
    prefix.start()?.forward_observed(&IDS, |layer, stage, x| {
        if layer <= 1 && stage != "expert_ids" {
            observations.insert((layer, stage), x.clone());
        }
    })?;
    for (&(layer, stage), witness) in &observations {
        write(&format!("candle-{layer}-{stage}"), witness)?;
    }
    let route = prefix
        .experts
        .trace_router(&observations[&(0, "ffn_input")])?;
    write("layer0-router-logits", &route.logits)?;
    write("layer0-router-probabilities", &route.probabilities)?;
    for (name, incoming) in [("pinned", &frozen), ("live", &observations[&(0, "layer0")])] {
        let mut state = prefix.ple.start()?;
        let mut values = BTreeMap::new();
        let delta = state.forward_with(&IDS, incoming, |stage, x| {
            values.insert(stage, x.clone());
        })?;
        let output = (incoming + &delta)?;
        values.insert("delta", delta);
        values.insert("combined", output.clone());
        let MixerState::Recurrent(mut attention) = prefix.following[0].attention.start()? else {
            panic!("expected the first recurrent block");
        };
        values.insert("next-attention", attention.forward(&output)?);
        for (stage, witness) in &values {
            write(&format!("ple-{name}-{stage}"), witness)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires authenticated Qwen4-Exp GGUF and the pinned ggml recurrent receipts"]
fn released_gguf_recurrent_attention_matches_on_identical_inputs() -> Result<()> {
    let reference = recurrent_reference()?;
    let moe_reference = std::env::var_os("QWEN4_GGUF_MOE_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_MOE_REFERENCE is missing"))?;
    let model = recurrent_prefix(EXPERT_BYTES * 48)?;
    for (index, block) in model.following.iter().enumerate() {
        let layer = index + 1;
        let path = if layer == 1 {
            moe_reference.join("outputs/prefix-one-shot.f32")
        } else {
            reference.join("layer-1-one-shot-residual.f32")
        };
        let buffer = std::fs::read(path)?;
        assert_eq!(buffer.len(), IDS.len() * 8192 * size_of::<f32>());
        let incoming = buffer
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(incoming, (IDS.len(), 8192), &candle::Device::Cpu)?;
        let MixerState::Recurrent(mut attention) = block.attention.start()? else {
            panic!("expected recurrent attention");
        };
        let output = attention.forward(&input)?;
        let (conv, recurrent) = attention.cache_tensors();
        for (stage, tensor) in [
            ("attention", &output),
            ("6-conv", conv),
            ("6-recurrent", recurrent),
        ] {
            let path = reference.join(format!("layer-{layer}-one-shot-{stage}.f32"));
            let actual = tensor.flatten_all()?.to_vec1::<f32>()?;
            let (max, _) = reference_error(&path, &actual, 0.0)?;
            if stage == "6-recurrent" {
                assert!(max <= 2e-7, "{path:?}: {max}");
            } else {
                let expected = std::fs::read(&path)?;
                let actual: Vec<u8> = actual.into_iter().flat_map(f32::to_le_bytes).collect();
                assert!(actual == expected, "{path:?}: expected bit-for-bit parity");
            }
            println!("identical input layer {layer} {stage} max error {max}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires authenticated Qwen4-Exp GGUF and the pinned ggml recurrent receipts"]
fn released_gguf_recurrent_prefix_enters_first_qsa() -> Result<()> {
    let reference = recurrent_reference()?;
    let mut model = recurrent_prefix(EXPERT_BYTES * 48)?;
    let mut session = model.start()?;
    let mut baseline = Vec::new();
    let mut baseline_cache = Vec::new();
    let mut mismatches = 0;
    for (name, chunks, replay) in [
        ("one-shot", &[6][..], false),
        ("5plus1", &[5, 1][..], false),
        ("3plus2plus1", &[3, 2, 1][..], false),
        ("5plus1", &[5, 1][..], true),
    ] {
        session.reset()?;
        let mut rows = BTreeMap::<(usize, &str), Vec<f32>>::new();
        let mut ids = BTreeMap::<usize, Vec<u8>>::new();
        let mut outputs = Vec::new();
        let mut cache_error = 0f32;
        let mut cache_bits = Vec::new();
        let mut pos = 0;
        for &count in chunks {
            let mut selected = BTreeMap::<usize, BTreeSet<u32>>::new();
            let output = session.forward_observed(&IDS[pos..pos + count], |layer, stage, x| {
                let flat = x.flatten_all().unwrap();
                if stage == "expert_ids" {
                    let experts = flat.to_vec1::<u32>().unwrap();
                    selected.entry(layer).or_default().extend(&experts);
                    ids.entry(layer)
                        .or_default()
                        .extend(experts.into_iter().flat_map(u32::to_le_bytes));
                } else if layer > 0 {
                    rows.entry((layer, stage))
                        .or_default()
                        .extend(flat.to_vec1::<f32>().unwrap());
                }
            })?;
            pos += count;
            let experts = selected.values().map(BTreeSet::len).sum::<usize>();
            assert_eq!(session.expert_read_bytes(), experts * EXPERT_BYTES);
            outputs.extend(output.flatten_all()?.to_vec1::<f32>()?);
            for (index, (attention, _)) in session.following.iter().enumerate() {
                let MixerState::Recurrent(attention) = attention else {
                    panic!("expected recurrent attention");
                };
                let layer = index + 1;
                let (conv, recurrent) = attention.cache_tensors();
                for (state, tensor) in [("conv", conv), ("recurrent", recurrent)] {
                    let path = reference.join(format!("layer-{layer}-{name}-{pos}-{state}.f32"));
                    let data = tensor.flatten_all()?.to_vec1::<f32>()?;
                    let (error, outside) = reference_error(&path, &data, 2e-5)?;
                    println!("connected {layer} {name}/{pos} {state} max error {error}, outside {outside}");
                    mismatches += outside;
                    cache_error = cache_error.max(error);
                    if name == "5plus1" {
                        cache_bits.push(bits(&data));
                    }
                }
            }
        }
        let mut errors = BTreeMap::new();
        for ((layer, stage), data) in &rows {
            let path = reference.join(format!("layer-{layer}-{name}-{stage}.f32"));
            let tolerance = if *stage == "weights" { 1e-6 } else { 2e-5 };
            let error = reference_error(&path, data, tolerance)?;
            mismatches += error.1;
            errors.insert((*layer, *stage), error);
        }
        for layer in [1, 2] {
            let path = reference.join(format!("layer-{layer}-{name}-expert_ids.i32"));
            assert_eq!(ids[&layer], std::fs::read(&path)?, "{path:?}");
        }
        let path = reference.join(format!("layer-2-{name}-residual.f32"));
        let qsa_entry = reference_error(&path, &outputs, 2e-5)?;
        println!(
            "{name} replay={replay}: QSA entry {qsa_entry:?}, cache {cache_error}, {errors:?}"
        );
        if replay {
            assert!(bits(&outputs) == baseline, "reset changed output bits");
            assert!(
                cache_bits == baseline_cache,
                "reset changed later cache bits"
            );
        } else if name == "5plus1" {
            baseline = bits(&outputs);
            baseline_cache = cache_bits;
        }
    }

    session.reset()?;
    let expected = session.forward(&IDS[..1])?;
    let expected_next = session.forward(&IDS[1..2])?;
    let mut budgeted = recurrent_prefix(EXPERT_BYTES * 8)?;
    let mut bounded = budgeted.start()?;
    let actual = bounded.forward(&IDS[..1])?;
    assert!(
        bits(&actual.flatten_all()?.to_vec1::<f32>()?)
            == bits(&expected.flatten_all()?.to_vec1::<f32>()?)
    );
    let before = bounded.expert_read_bytes();
    let error = bounded.forward(&IDS[1..]).unwrap_err();
    assert!(
        error.to_string().contains("selected experts need"),
        "{error}"
    );
    assert_eq!(bounded.expert_read_bytes(), before);
    let actual = bounded.forward(&IDS[1..2])?;
    assert!(
        bits(&actual.flatten_all()?.to_vec1::<f32>()?)
            == bits(&expected_next.flatten_all()?.to_vec1::<f32>()?)
    );
    println!("exact 5+1 output/cache reset and exact singleton after later expert refusal");
    assert_eq!(
        mismatches, 0,
        "connected parity failed after independent cache and reset checks"
    );
    Ok(())
}

#[test]
#[ignore = "requires authenticated Qwen4-Exp GGUF and the pinned ggml MoE and PLE receipts"]
fn released_gguf_moe_and_ple_prefix_match_ggml() -> Result<()> {
    let root = std::env::var_os("QWEN4_GGUF_MOE_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_MOE_REFERENCE is missing"))?;
    let out = root.join("outputs");
    let expected_ids = std::fs::read(out.join("expert_ids.i32"))?;
    let mut model = prefix(EXPERT_BYTES * 48, IDS.len())?;
    let mut session = model.start()?;
    let mut baseline = Vec::new();
    for (name, chunks) in [
        ("one-shot", &[6][..]),
        ("5plus1", &[5, 1][..]),
        ("3plus2plus1", &[3, 2, 1][..]),
        ("reset-5plus1", &[5, 1][..]),
    ] {
        session.reset()?;
        let mut ids = Vec::new();
        let mut layers: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
        let mut result: Vec<f32> = Vec::new();
        let mut pos = 0;
        let mut packed_bytes = Vec::new();
        for &count in chunks {
            let mut chunk_ids = Vec::new();
            let batch = session.forward_with(&IDS[pos..pos + count], |stage, tensor| {
                let flat = tensor.flatten_all().unwrap();
                if stage == "expert_ids" {
                    chunk_ids = flat.to_vec1::<u32>().unwrap();
                } else {
                    layers
                        .entry(stage)
                        .or_default()
                        .extend(flat.to_vec1::<f32>().unwrap());
                }
            })?;
            pos += count;
            let unique: BTreeSet<_> = chunk_ids.iter().copied().collect();
            assert_eq!(session.expert_read_bytes(), unique.len() * EXPERT_BYTES);
            packed_bytes.push(session.expert_read_bytes());
            ids.extend(chunk_ids.into_iter().flat_map(u32::to_le_bytes));
            result.extend(batch.flatten_all()?.to_vec1::<f32>()?);
        }
        assert_eq!(ids, expected_ids, "{name}");
        let mut summary = BTreeMap::new();
        for (stage, actual) in &layers {
            let tolerance = if *stage == "weights" { 1e-6 } else { 2e-5 };
            let error = compare(&out.join(format!("{stage}.f32")), actual, tolerance)?;
            summary.insert(*stage, error);
        }
        let error = compare(&out.join(format!("prefix-{name}.f32")), &result, 2e-5)?;
        println!(
            "{name}: expert bytes {packed_bytes:?}, stages {summary:?}, connected PLE {error}"
        );
        if name == "5plus1" {
            baseline = bits(&result);
        }
        if name == "reset-5plus1" {
            assert!(
                bits(&result) == baseline,
                "reset replay changed output bits"
            );
        }
    }

    // Compare the same singleton schedule. Prefill and singleton dispatch can
    // reduce FP32 products in different orders.
    session.reset()?;
    let first = session
        .forward(&IDS[..1])?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let second = session
        .forward(&IDS[1..2])?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let first = bits(&first);
    let second = bits(&second);

    // Reject an update after attention on the expert budget, and after MoE on
    // the PLE row budget. The next token should use only the first token's cache.
    for (expert_bytes, rows, error_text) in [
        (EXPERT_BYTES * 8, 6, "selected experts need"),
        (EXPERT_BYTES * 48, 1, "decoded byte limit"),
    ] {
        let mut model = prefix(expert_bytes, rows)?;
        let mut bounded = model.start()?;
        let outcome = bounded
            .forward(&IDS[..1])?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(bits(&outcome) == first, "bounded singleton differs");
        let charged = bounded.expert_read_bytes();
        let error = bounded.forward(&IDS[1..]).unwrap_err();
        assert!(error.to_string().contains(error_text), "{error}");
        assert_eq!(bounded.expert_read_bytes(), charged);
        let outcome = bounded
            .forward(&IDS[1..2])?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(bits(&outcome) == second, "cache changed after {error_text}");
    }
    Ok(())
}
