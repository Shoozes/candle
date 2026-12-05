use super::*;
use crate::models::qwen4::gguf_ple_rows::tests::released_inputs;
use candle::Error;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

const IDS: [u32; 6] = [17, 289, 248_044, 23, 42, 248_319];
const EXPERT_BYTES: usize = 1_769_472;

fn prefix(expert_bytes: usize, decoded_rows: usize) -> Result<Prefix> {
    let (parts, hash, hash_limits) = released_inputs()?;
    Prefix::open(
        &parts,
        Limits {
            attention_weight_bytes: 40 * 1024 * 1024,
            fixed_expert_weight_bytes: 16 * 1024 * 1024,
            selected_expert_bytes: expert_bytes,
            max_tokens: IDS.len(),
        },
        hash,
        hash_limits,
        gguf_ple_rows::Spec {
            layer: 1,
            convolution_kernel: 4,
            max_decoded_bytes: decoded_rows * 2048 * size_of::<f32>(),
        },
        gguf_ple_weights::LayerSpec {
            streams: 4,
            hidden: 2048,
            epsilon: 1e-6,
            max_weight_bytes: 22_446_080,
        },
    )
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
    prefix(EXPERT_BYTES * 48, IDS.len())?.through_recurrent(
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

fn eight_block_prefix(last_expert_bytes: usize) -> Result<Prefix> {
    let qsa_limits = |selected_expert_bytes| Limits {
        attention_weight_bytes: 36_115_456,
        fixed_expert_weight_bytes: 16 * 1024 * 1024,
        selected_expert_bytes,
        max_tokens: IDS.len(),
    };
    recurrent_prefix(EXPERT_BYTES * 48)?
        .through_qsa(qsa_limits(EXPERT_BYTES * 48))?
        .through_recurrent(7, 40 * 1024 * 1024, 16 * 1024 * 1024, EXPERT_BYTES * 48)?
        .through_qsa(qsa_limits(last_expert_bytes))
}

fn prefix_cache<'a>(session: &'a State<'_>) -> Vec<(usize, &'static str, &'a Tensor)> {
    let mut tensors = Vec::new();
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

fn cache_bits(session: &State<'_>) -> Result<Vec<Vec<u32>>> {
    prefix_cache(session)
        .into_iter()
        .map(|(_, _, tensor)| Ok(bits(&tensor.flatten_all()?.to_vec1::<f32>()?)))
        .collect()
}

#[test]
#[ignore = "requires the authenticated GGUF split and pinned ggml layer 4–7 witnesses"]
fn released_gguf_prefix_runs_through_second_qsa() -> Result<()> {
    let root = std::env::var_os("QWEN4_GGUF_SECOND_QSA_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_SECOND_QSA_REFERENCE is missing"))?;
    let capture = std::env::var_os("QWEN4_GGUF_SECOND_QSA_CAPTURE").map(PathBuf::from);
    let reference = root.join("reference");
    let qsa = root.join("text-reference");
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
    let mut model = eight_block_prefix(EXPERT_BYTES * 48)?;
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
            for offset in [2, 6] {
                let MixerState::Qsa(state) = &session.following[offset].0 else {
                    panic!("expected QSA at layer {}", offset + 1);
                };
                let (kv, index) = state.attention.cache_tensors();
                let (count, pool, tail) = index.cache_tensors();
                assert!(kv.is_none() && pool.is_none() && tail.is_none());
                assert_eq!(count, 0);
            }
            let mut rows = BTreeMap::<(usize, &str), Vec<f32>>::new();
            let mut routes = BTreeMap::<usize, Vec<u8>>::new();
            let mut position = 0;
            let mut cache_errors = [0f32; 8];
            for (step, &count) in chunks.iter().enumerate() {
                let result = session.forward_observed(
                    &IDS[position..position + count],
                    |layer, stage, value| {
                        if matches!(layer, 3 | 7) && stage == "selected_ids" {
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
                        if layer < 4 {
                            return;
                        }
                        let flat = value.flatten_all().unwrap();
                        match stage {
                            "expert_ids" => routes.entry(layer).or_default().extend(
                                flat.to_vec1::<u32>()
                                    .unwrap()
                                    .into_iter()
                                    .flat_map(u32::to_le_bytes),
                            ),
                            "attention" | "ffn_input" | "routed" | "shared" | "weights"
                            | "residual" => {
                                rows.entry((layer, stage))
                                    .or_default()
                                    .extend(flat.to_vec1::<f32>().unwrap());
                            }
                            _ => (),
                        }
                    },
                )?;
                position += count;
                let values = bits(&result.flatten_all()?.to_vec1::<f32>()?);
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
                for (layer, stage, actual) in prefix_cache(&session) {
                    if layer < 4 {
                        continue;
                    }
                    let (error, count) = if layer < 7 {
                        let path = reference
                            .join(format!("layer-{layer}-{schedule}-{position}-{stage}.f32"));
                        reference_error(&path, &actual.flatten_all()?.to_vec1::<f32>()?, 2e-5)?
                    } else {
                        let width = if stage.starts_with("index") { 128 } else { 512 };
                        let file = qsa.join(format!("{schedule}-{stage}.f32"));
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
                    };
                    outside += count;
                    cache_errors[layer] = cache_errors[layer].max(error);
                }
                let MixerState::Qsa(state) = &session.following[6].0 else {
                    unreachable!()
                };
                let (kv, index) = state.attention.cache_tensors();
                let (seen, pool, tail) = index.cache_tensors();
                assert_eq!(seen, position);
                assert_eq!(kv.unwrap().0.dim(0)?, position);
                assert_eq!(pool.map_or(0, |t| t.dims()[0]), position / 4);
                assert_eq!(tail.map_or(0, |t| t.dims()[0]), position % 4);
            }
            assert_eq!(position, IDS.len());
            if replay {
                println!("layers 4–7 {schedule}: exact output and cache reset");
                continue;
            }
            for layer in 4..=7 {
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
                    let file = if layer == 7 && stage == "attention" {
                        qsa.join(format!("{schedule}-attention.f32"))
                    } else {
                        reference.join(format!("layer-{layer}-{schedule}-{stage}.f32"))
                    };
                    let tolerance = if stage == "weights" { 1e-6 } else { 2e-5 };
                    let error = reference_error(&file, actual, tolerance)?;
                    outside += error.1;
                    measures.insert(stage, error);
                }
                let cache_error = cache_errors[layer];
                println!("layer {layer} {schedule}: route mismatches={errors}, cache max={cache_error}, {measures:?}");
            }
        }
    }
    session.reset()?;
    let first = session.forward(&IDS[..1])?;
    let next = session.forward(&IDS[1..2])?;
    let mut limited = eight_block_prefix(EXPERT_BYTES * 8)?;
    let mut bounded = limited.start()?;
    assert!(
        bits(
            &bounded
                .forward(&IDS[..1])?
                .flatten_all()?
                .to_vec1::<f32>()?
        ) == bits(&first.flatten_all()?.to_vec1::<f32>()?)
    );
    let before = cache_bits(&bounded)?;
    let charged = bounded.expert_read_bytes();
    let error = bounded.forward(&IDS[1..]).unwrap_err();
    assert!(
        error.to_string().contains("selected experts need"),
        "{error}"
    );
    assert!(
        cache_bits(&bounded)? == before,
        "layer-7 refusal changed staged caches"
    );
    assert_eq!(bounded.expert_read_bytes(), charged);
    assert!(
        bits(
            &bounded
                .forward(&IDS[1..2])?
                .flatten_all()?
                .to_vec1::<f32>()?
        ) == bits(&next.flatten_all()?.to_vec1::<f32>()?)
    );
    assert!(
        cache_bits(&bounded)? == cache_bits(&session)?,
        "continuation cache after layer-7 refusal"
    );
    println!("layer-7 expert budget refusal preserved earlier caches and exact continuation");
    assert_eq!(route_errors, 0, "ordered expert selection changed");
    assert_eq!(outside, 0, "layers 4–7 GGUF parity");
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
    let (residual, _) = ffn.forward(&mut parts, &input, |stage, value| {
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
