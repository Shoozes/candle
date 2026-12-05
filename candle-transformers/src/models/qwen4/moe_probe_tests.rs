use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;
const FP32_ABS: f32 = 2e-6;
const FP32_REL: f32 = 1e-5;
const BF16_ABS: f32 = 2e-4;
const BF16_ULP: u16 = 2;

#[path = "q8_routed_probe_tests.rs"]
mod routed_q8;

fn verified_tensors(root: &Path, name: &str, hash: &Value, limit: u64) -> HashMap<String, Tensor> {
    candle::safetensors::load_buffer(
        &verified_bytes(root, name, hash.as_str().unwrap(), limit),
        &Device::Cpu,
    )
    .unwrap()
}

fn verified_bytes(root: &Path, name: &str, hash: &str, limit: u64) -> Vec<u8> {
    let mut raw = Vec::new();
    std::fs::File::open(root.join(name))
        .unwrap()
        .take(limit + 1)
        .read_to_end(&mut raw)
        .unwrap();
    assert!(raw.len() as u64 <= limit);
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), hash, "{name}");
    raw
}

fn bf16_bits(t: &Tensor) -> Result<Vec<u16>> {
    Ok(t.flatten_all()?
        .to_vec1::<bf16>()?
        .into_iter()
        .map(bf16::to_bits)
        .collect())
}

fn q8_error(case: &str, stage: &str, actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    assert_eq!(actual.dtype(), DType::BF16);
    assert_eq!(expected.dtype(), DType::BF16);
    let actual = actual.flatten_all()?.to_vec1::<bf16>()?;
    let expected = expected.flatten_all()?.to_vec1::<bf16>()?;
    let (mut max_abs, mut error, mut energy) = (0f64, 0f64, 0f64);
    for (&a, &b) in actual.iter().zip(&expected) {
        assert!(a.is_finite() && b.is_finite(), "{case}.{stage}: non-finite");
        let b = f64::from(b.to_f32());
        let delta = f64::from(a.to_f32()) - b;
        max_abs = max_abs.max(delta.abs());
        error += delta * delta;
        energy += b * b;
    }
    assert!(energy > 0.);
    println!(
        "mixed {case}.{stage} count={} max_abs={max_abs:.9e} rmse={:.9e} relative_l2={:.9e}",
        actual.len(),
        (error / actual.len() as f64).sqrt(),
        (error / energy).sqrt()
    );
    Ok(())
}

fn packed_shared(package: &Path, router: &Tensor, down: &Tensor) -> Result<CpuSlice> {
    let fixture = include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(fixture)),
        "e90a846495a185a749a239dd6653a9b89599a448375330afe019cb22886c3544"
    );
    let values: Value = serde_json::from_slice(fixture).unwrap();
    let [multipliers, offsets, sizes] = [
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    ]
    .map(|name| {
        serde_json::from_value::<Vec<i64>>(values["constants"][name]["values"].clone()).unwrap()
    });
    let (hidden, shared_width) = down.dims2()?;
    let spec = crate::models::qwen4::q8::SliceSpec {
        layer: 39,
        ple_layer: 1,
        hidden,
        shared_width,
        experts: router.dim(0)?,
        multipliers: &multipliers,
        head_offsets: &offsets,
        head_vocab_sizes: &sizes,
    };
    let gguf = verified_bytes(
        package,
        "shared-down.gguf",
        "0899843e40b8012052f86c233837ca9bc61fe2366721c7794122b32d4d07a23f",
        2 * MIB,
    );
    let kept = verified_bytes(
        package,
        "retained.safetensors",
        "fc245ca3a0e7b55eeec22e9c1505be7dce08a29161bb4aac72a9f9ac6622f913",
        2 * MIB,
    );
    let slice = CpuSlice::load(&mut Cursor::new(gguf), &kept, &spec)?;
    assert_eq!(bf16_bits(&slice.router)?, bf16_bits(router)?);
    assert_eq!(slice.packed_down().storage_size_in_bytes(), 1114112);
    Ok(slice)
}

fn bf16_ordered(value: f32) -> u16 {
    let bits = bf16::from_f32(value).to_bits();
    if bits & 0x8000 == 0 {
        0x8000 | bits
    } else {
        !bits
    }
}

fn probe_compare(label: &str, actual: &Tensor, expected: &Tensor) -> usize {
    assert_eq!(actual.dims(), expected.dims(), "{label}: shape");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}: dtype");
    let flatten = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let (actuals, expecteds) = (flatten(actual), flatten(expected));
    let mut max_abs = 0_f32;
    let mut max_ulp = 0;
    let mut failed = 0;
    let mut first = None;
    for (i, (a, b)) in actuals.iter().zip(expecteds).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}[{i}] is non-finite");
        let abs = (a - b).abs();
        max_abs = max_abs.max(abs);
        let within = if actual.dtype() == DType::BF16 {
            let ulp = bf16_ordered(*a).abs_diff(bf16_ordered(b));
            max_ulp = max_ulp.max(ulp);
            abs <= BF16_ABS || ulp <= BF16_ULP
        } else {
            assert_eq!(actual.dtype(), DType::F32);
            abs <= FP32_ABS + FP32_REL * b.abs()
        };
        if !within {
            failed += 1;
            first.get_or_insert((i, *a, b));
        }
    }
    println!("{label} values={} max_abs={max_abs:.8e} max_bf16_ulp={max_ulp} violations={failed} first={first:?}", actuals.len());
    failed
}

#[derive(Default)]
struct Conversion {
    time: Duration,
    bytes: usize,
    largest: usize,
    calls: usize,
}

impl Conversion {
    fn active(&mut self, source: &Tensor) -> Result<Tensor> {
        let start = Instant::now();
        let converted = transpose_f32(source)?;
        self.time += start.elapsed();
        let bytes = converted.elem_count() * DType::F32.size_in_bytes();
        self.bytes += bytes;
        self.largest = self.largest.max(bytes);
        self.calls += 1;
        Ok(converted)
    }
}

#[test]
#[ignore = "requires the authenticated released layer-39 MoE CPU packet"]
fn qwen4_moe_released_sparse_probe() -> Result<()> {
    released_sparse_probe(None)
}

#[test]
#[ignore = "requires the authenticated layer-39 MoE and Q8 shared-down packets"]
fn qwen4_moe_released_q8_shared_branch() -> Result<()> {
    let package = PathBuf::from(
        std::env::var_os("CANDLE_QWEN4_Q8_SHARED_PACKAGE").expect("missing Q8 shared package"),
    );
    released_sparse_probe(Some(&package))
}

fn released_sparse_probe(q8: Option<&Path>) -> Result<()> {
    let root = PathBuf::from(std::env::var_os("CANDLE_QWEN4_MOE_PROBE").unwrap());
    let mut meta = String::new();
    std::fs::File::open(root.join("probe.json"))
        .unwrap()
        .take(128 * 1024 + 1)
        .read_to_string(&mut meta)
        .unwrap();
    assert!(meta.len() <= 128 * 1024);
    if q8.is_some() {
        assert_eq!(
            format!("{:x}", Sha256::digest(meta.as_bytes())),
            "17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e"
        );
    }
    let spec: Value = serde_json::from_str(&meta).unwrap();
    let lock = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    let model: Value = serde_json::from_slice(lock).unwrap();
    assert_eq!(spec["revision"], model["model_revision"]);
    assert_eq!(
        spec["model_source_sha256"],
        model["artifacts"]["reference/modeling_qwen4_moe.py"]["sha256"]
    );
    assert_eq!(
        spec["source_lock_sha256"],
        format!("{:x}", Sha256::digest(lock))
    );
    assert_eq!(spec["layer"], 39);
    let selected = numbers(&spec["selected_experts"]);
    assert!(!selected.is_empty() && selected.len() <= 48);
    assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
    let top_k = spec["top_k"].as_u64().unwrap() as usize;
    let renormalize = spec["renormalize"].as_bool().unwrap();
    let mut weights = verified_tensors(
        &root,
        "weights.safetensors",
        &spec["weight_sha256"],
        300 * MIB,
    );
    let mut remove = |key: &str| weights.remove(key).unwrap();
    let full_gate = remove("gate.weight");
    let router = Router::new(&full_gate, top_k, renormalize)?;
    assert_eq!(
        router.experts,
        spec["original_experts"].as_u64().unwrap() as usize
    );
    assert!((selected[selected.len() - 1] as usize) < router.experts);
    let compact_ids = Tensor::new(selected.as_slice(), &Device::Cpu)?;
    let dense_weights = Weights {
        router: full_gate.index_select(&compact_ids, 0)?,
        expert_gate_up: remove("experts.gate_up_proj"),
        expert_down: remove("experts.down_proj"),
        shared_gate: remove("shared_expert.gate_proj.weight"),
        shared_up: remove("shared_expert.up_proj.weight"),
        shared_down: remove("shared_expert.down_proj.weight"),
        shared_router: remove("shared_expert_gate.weight"),
    };
    let mixed = q8
        .map(|package| -> Result<Block> {
            let shared_down = packed_shared(package, &full_gate, &dense_weights.shared_down)?;
            Block::new_q8(
                Weights {
                    router: dense_weights.router.clone(),
                    expert_gate_up: dense_weights.expert_gate_up.clone(),
                    expert_down: dense_weights.expert_down.clone(),
                    shared_gate: dense_weights.shared_gate.clone(),
                    shared_up: dense_weights.shared_up.clone(),
                    shared_down: &shared_down,
                    shared_router: dense_weights.shared_router.clone(),
                },
                top_k,
                renormalize,
            )
        })
        .transpose()?;
    let block = Block::new(dense_weights, top_k, renormalize)?;
    drop(full_gate);
    assert!(weights.is_empty());
    let trace = verified_tensors(&root, "trace.safetensors", &spec["trace_sha256"], 8 * MIB);
    assert_eq!(trace.len(), 21);
    let input = &trace["input"];
    assert_eq!(input.dims(), &[5, router.hidden]);
    let deterministic = (0..input.elem_count())
        .map(|index| bf16::from_f32(((index % 251) as f32 - 125.) / 128.))
        .collect::<Vec<_>>();
    assert_eq!(input.flatten_all()?.to_vec1::<bf16>()?, deterministic);

    let RoutedProjection::Dense(expert_down) = &block.expert_down else {
        unreachable!("the reference block uses dense BF16 weights")
    };
    let resident_bf16 = (block.expert_gate_up.elem_count() + expert_down.elem_count()) * 2;
    let matmul_storage = |projection: &Projection| {
        let Projection::Matmul(weight) = projection else {
            unreachable!("the reference probe uses FP32 projection storage")
        };
        weight.elem_count() * 4
    };
    let resident_f32 = [&router.weight_t, &block.router.weight_t]
        .iter()
        .map(|tensor| tensor.elem_count() * 4)
        .sum::<usize>()
        + matmul_storage(&block.shared_gate)
        + matmul_storage(&block.shared_up)
        + matmul_storage(&block.shared_router)
        + match &block.shared_down {
            SharedDown::Dense(down) => down.elem_count() * 4,
            SharedDown::Packed(_) | SharedDown::AccurateBf16(_) => {
                unreachable!("the reference probe uses FP32 shared projection storage")
            }
        };
    println!(
        "MoE resident_weights_bf16_bytes={resident_bf16} resident_weights_f32_bytes={resident_f32}"
    );

    let decode = input.narrow(0, 4, 1)?;
    let run_case = |name: &str,
                    x: &Tensor,
                    sample: Option<(&str, usize, &BTreeSet<u32>)>|
     -> Result<BTreeSet<u32>> {
        let mut failures = 0;
        let expected = |stage: &str| &trace[&format!("{name}.{stage}")];
        let actual = router.forward(x)?;
        assert_eq!(
            actual.expert_ids.to_vec2::<u32>()?,
            expected("ids").to_vec2::<u32>()?,
            "{name}: routing IDs"
        );
        let canonical = actual.expert_ids.to_vec2::<u32>()?;
        let published = expected("raw_ids").to_vec2::<u32>()?;
        for (stable, raw) in canonical.iter().zip(published) {
            assert_eq!(
                stable.iter().copied().collect::<BTreeSet<_>>(),
                raw.into_iter().collect(),
                "{name}: publisher IDs"
            );
        }
        let reindexed = canonical
            .iter()
            .flatten()
            .map(|expert| selected.binary_search(expert).unwrap() as u32)
            .collect::<Vec<_>>();
        for (stage, value) in [
            ("logits", &actual.logits),
            ("probabilities", &actual.probabilities),
            ("scores", &actual.weights),
        ] {
            failures += probe_compare(&format!("{name}.{stage}"), value, expected(stage));
        }
        let routing = Routing {
            expert_ids: Tensor::from_vec(reindexed, actual.expert_ids.shape(), &Device::Cpu)?,
            ..actual
        };
        let mut conversion = Conversion::default();
        let begin = Instant::now();
        let mut used = BTreeMap::new();
        let (routed, dense_dispatch) = block.routed_using(
            x,
            &routing,
            |weight| conversion.active(weight),
            |id, tokens, _, _| {
                assert!(used.insert(selected[id], tokens.len()).is_none());
                Ok(())
            },
        )?;
        assert_eq!(dense_dispatch, 0);
        let routed_elapsed = begin.elapsed();
        let (shared, gate, _) = block.shared(x)?;
        let gated = shared.broadcast_mul(&gate)?;
        let merged = routed.add(&gated)?;
        if let Some(mixed) = &mixed {
            let (routed_mixed, routed_dispatch) = mixed.routed(x, &routing, |_, _, _, _| Ok(()))?;
            assert_eq!(routed_dispatch, 0);
            assert_eq!(bf16_bits(&routed_mixed)?, bf16_bits(&routed)?);
            assert_eq!(bf16_bits(&routed_mixed)?, bf16_bits(expected("routed"))?);
            let actual = mixed.merge_shared(x, &routed_mixed, |down, sigmoid, contribution, native| {
                assert_eq!(native, NativeQ8Execution { cpu_matmuls: 1, ..Default::default() });
                assert_eq!(bf16_bits(sigmoid)?, bf16_bits(&gate)?);
                println!("mixed {name} exact_routed_ids=true exact_routed_output=true exact_shared_gate=true native_cpu_matmuls={}", native.cpu_matmuls);
                q8_error(name, "shared_gate", sigmoid, &gate)?;
                q8_error(name, "shared", down, &shared)?;
                q8_error(name, "gated_shared", contribution, &gated)
            })?;
            q8_error(name, "merged", &actual, &merged)?;
        }
        let ordered_gate = bf16_projection::eligible(&block.expert_gate_up, router.hidden);
        let down_weight = expert_down.get(0)?;
        let direct_down = bf16_projection::down_eligible(&down_weight);
        assert_eq!(
            conversion.calls,
            used.len() * (usize::from(!ordered_gate) + usize::from(!direct_down))
        );
        let down = if direct_down {
            0
        } else {
            down_weight.elem_count()
        };
        let gate_elements = if ordered_gate {
            0
        } else {
            block.expert_gate_up.get(0)?.elem_count()
        };
        assert_eq!(
            conversion.bytes,
            used.len() * (down + gate_elements) * DType::F32.size_in_bytes()
        );
        for (stage, value) in [
            ("routed", routed),
            ("shared", shared),
            ("shared_gate", gate),
            ("gated_shared", gated),
            ("merged", merged),
        ] {
            if matches!(stage, "routed" | "merged") {
                assert!(
                    bf16_bits(&value)? == bf16_bits(expected(stage))?,
                    "{name}.{stage}: BF16 bits differ"
                );
            }
            failures += probe_compare(&format!("{name}.{stage}"), &value, expected(stage));
        }
        println!("{name} active_experts={} conversion_calls={} conversion_bytes={} conversion_ns={} largest_converted_bytes={} routed_ns={}",
                 used.len(), conversion.calls, conversion.bytes, conversion.time.as_nanos(),
                 conversion.largest, routed_elapsed.as_nanos());
        assert_eq!(failures, 0, "{name}: released MoE tolerance violations");
        let active: BTreeSet<_> = used.into_keys().collect();
        if let Some((profile, index, preceding)) = sample {
            let added = active.difference(preceding).count();
            let retained = active.len() - added;
            match profile {
                "cold" => assert!(preceding.is_empty()),
                "warm" | "decode" => assert_eq!(&active, preceding),
                "changed" => assert!(added > 0 && retained > 0),
                _ => unreachable!(),
            }
            println!("moe_profile case={profile} sample={index} tokens={} active={} new={} retained={} conversion_calls={} conversion_bytes={} conversion_ns={} routed_ns={}",
                     x.dim(0)?, active.len(), added, retained, conversion.calls, conversion.bytes,
                     conversion.time.as_nanos(), routed_elapsed.as_nanos());
        }
        Ok(active)
    };

    match std::env::var("CANDLE_QWEN4_MOE_PROFILE").as_deref() {
        Err(std::env::VarError::NotPresent) => {
            let mut union = run_case("prefill", input, None)?;
            union.extend(run_case("decode", &decode, None)?);
            assert_eq!(union.into_iter().collect::<Vec<_>>(), selected);
        }
        Ok(profile @ ("cold" | "warm" | "changed" | "decode")) => {
            let (name, measured) = if profile == "decode" {
                ("decode", &decode)
            } else {
                ("prefill", input)
            };
            let samples = if profile == "cold" { 1 } else { 7 };
            for index in 0..samples {
                let preceding = match profile {
                    "cold" => BTreeSet::new(),
                    "changed" => run_case("decode", &decode, None)?,
                    _ => run_case(name, measured, None)?,
                };
                run_case(name, measured, Some((profile, index, &preceding)))?;
            }
        }
        _ => candle::bail!("CANDLE_QWEN4_MOE_PROFILE must be cold, warm, changed, or decode"),
    }
    Ok(())
}
