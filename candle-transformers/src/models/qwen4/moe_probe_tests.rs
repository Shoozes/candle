use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;
const FP32_ABS: f32 = 2e-6;
const FP32_REL: f32 = 1e-5;
const BF16_ABS: f32 = 2e-4;
const BF16_ULP: u16 = 2;

fn verified_tensors(root: &Path, name: &str, hash: &Value, limit: u64) -> HashMap<String, Tensor> {
    let mut raw = Vec::new();
    std::fs::File::open(root.join(name))
        .unwrap()
        .take(limit + 1)
        .read_to_end(&mut raw)
        .unwrap();
    assert!(raw.len() as u64 <= limit);
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        hash.as_str().unwrap(),
        "{name}"
    );
    candle::safetensors::load_buffer(&raw, &Device::Cpu).unwrap()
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
    let root = std::path::PathBuf::from(std::env::var_os("CANDLE_QWEN4_MOE_PROBE").unwrap());
    let mut meta = String::new();
    std::fs::File::open(root.join("probe.json"))
        .unwrap()
        .take(128 * 1024 + 1)
        .read_to_string(&mut meta)
        .unwrap();
    assert!(meta.len() <= 128 * 1024);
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
    let block = Block::new(
        Weights {
            router: full_gate.index_select(&compact_ids, 0)?,
            expert_gate_up: remove("experts.gate_up_proj"),
            expert_down: remove("experts.down_proj"),
            shared_gate: remove("shared_expert.gate_proj.weight"),
            shared_up: remove("shared_expert.up_proj.weight"),
            shared_down: remove("shared_expert.down_proj.weight"),
            shared_router: remove("shared_expert_gate.weight"),
        },
        top_k,
        renormalize,
    )?;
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

    let resident_bf16 = (block.expert_gate_up.elem_count() + block.expert_down.elem_count()) * 2;
    let resident_f32 = [
        &router.weight_t,
        &block.router.weight_t,
        &block.shared_gate_t,
        &block.shared_up_t,
        &block.shared_down_t,
        &block.shared_router_t,
    ]
    .iter()
    .map(|tensor| tensor.elem_count() * 4)
    .sum::<usize>();
    println!(
        "MoE resident_weights_bf16_bytes={resident_bf16} resident_weights_f32_bytes={resident_f32}"
    );

    let mut failures = 0;
    let mut union = BTreeSet::new();
    for (name, x) in [
        ("prefill", input.clone()),
        ("decode", input.narrow(0, 4, 1)?),
    ] {
        let expected = |stage: &str| &trace[&format!("{name}.{stage}")];
        let actual = router.forward(&x)?;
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
            .map(|expert| {
                union.insert(*expert);
                selected.binary_search(expert).unwrap() as u32
            })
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
        let routed = block.routed_using(
            &x,
            &routing,
            |weight| conversion.active(weight),
            |id, tokens, _, _| {
                assert!(used.insert(selected[id], tokens.len()).is_none());
                Ok(())
            },
        )?;
        let routed_elapsed = begin.elapsed();
        let (shared, gate) = block.shared(&x)?;
        let gated = shared.broadcast_mul(&gate)?;
        let merged = routed.add(&gated)?;
        let ordered_gate = bf16_projection::eligible(&block.expert_gate_up, router.hidden);
        assert_eq!(
            conversion.calls,
            used.len() * if ordered_gate { 1 } else { 2 }
        );
        let down = block.expert_down.get(0)?.elem_count();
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
            failures += probe_compare(&format!("{name}.{stage}"), &value, expected(stage));
        }
        println!("{name} active_experts={} conversion_calls={} conversion_bytes={} conversion_ns={} largest_converted_bytes={} routed_ns={}",
                 used.len(), conversion.calls, conversion.bytes, conversion.time.as_nanos(),
                 conversion.largest, routed_elapsed.as_nanos());
    }
    assert_eq!(union.into_iter().collect::<Vec<_>>(), selected);
    assert_eq!(failures, 0, "released MoE tolerance violations");
    Ok(())
}
