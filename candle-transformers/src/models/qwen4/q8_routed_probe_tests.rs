use super::*;
use crate::models::qwen4::q8::RoutedDown;
use candle::quantized::{gguf_file, GgmlDType, QTensor};
use std::fs::{File, OpenOptions};

fn tensor_name(layer: usize, expert: u32) -> String {
    format!("model.language_model.layers.{layer}.mlp.experts.down_proj.{expert}")
}

#[test]
fn qwen4_q8_routed_down_admission() -> Result<()> {
    let weight = Tensor::ones((4, 32), DType::F32, &Device::Cpu)?;
    let matrix = QTensor::quantize(&weight, GgmlDType::Q8_0)?;
    let mut packed = Cursor::new(Vec::new());
    gguf_file::write(
        &mut packed,
        &[],
        &[
            (tensor_name(3, 2).as_str(), &matrix),
            (tensor_name(3, 7).as_str(), &matrix),
        ],
    )?;
    for (layer, ids, hidden, intermediate) in [
        (3, [2, 2], 4, 32),
        (3, [7, 2], 4, 32),
        (3, [2, 8], 4, 32),
        (4, [2, 7], 4, 32),
        (3, [2, 7], 4, 31),
        (3, [2, 7], 5, 32),
        (3, [2, 7], usize::MAX, 32),
    ] {
        assert!(RoutedDown::load(&mut packed, layer, &ids, hidden, intermediate).is_err());
    }
    assert!(RoutedDown::load(&mut packed, 3, &[2], 4, 32).is_err());
    let down = RoutedDown::load(&mut packed, 3, &[2, 7], 4, 32)?;
    assert_eq!(down.packed_bytes(), 2 * 4 * 34);
    assert!(down.matmul(2).is_err());
    let ones = |shape| Tensor::ones(shape, DType::BF16, &Device::Cpu);
    let mut router = vec![0f32; 8 * 4];
    router[2 * 4] = 1.;
    let router = Tensor::from_vec(router, (8, 4), &Device::Cpu)?.to_dtype(DType::BF16)?;
    let block = Block::new_q8_routed(
        Weights {
            router,
            expert_gate_up: Tensor::ones((2, 64, 4), DType::BF16, &Device::Cpu)?,
            expert_down: down,
            shared_gate: ones((2, 4))?,
            shared_up: ones((2, 4))?,
            shared_down: ones((4, 2))?,
            shared_router: ones((1, 4))?,
        },
        1,
        true,
    )?;
    let input = ones((1, 4))?;
    let (output, dispatch) = block.forward_with(&input, |route| {
        assert_eq!(route.expert_ids.to_vec2::<u32>()?, vec![vec![2]]);
        Ok(())
    })?;
    assert_eq!(dispatch, 1);
    assert_eq!(bf16_bits(&output)?, bf16_bits(&block.forward(&input)?)?);
    assert!(block
        .forward(&input.neg()?)
        .unwrap_err()
        .to_string()
        .contains("selected expert 0 is absent"));
    Ok(())
}

#[derive(Default)]
struct ErrorStats {
    count: usize,
    maximum: f64,
    squared: f64,
    reference: f64,
}

impl ErrorStats {
    fn add(&mut self, actual: &Tensor, reference: &Tensor, strict: bool) -> Result<()> {
        assert_eq!(actual.dims(), reference.dims());
        let actual = actual
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let reference = reference
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (a, b) in actual.into_iter().zip(reference) {
            assert!(a.is_finite() && b.is_finite());
            let delta = (f64::from(a) - f64::from(b)).abs();
            if strict {
                assert!(
                    delta <= f64::from(FP32_ABS + FP32_REL * b.abs()),
                    "{a} versus {b}"
                );
            }
            self.count += 1;
            self.maximum = self.maximum.max(delta);
            self.squared += delta * delta;
            self.reference += f64::from(b).powi(2);
        }
        Ok(())
    }

    fn report(&self, phase: &str, stage: &str) {
        assert!(self.count > 0 && self.reference > 0.);
        println!("q8_error phase={phase} stage={stage} values={} max_abs={:.9e} rmse={:.9e} relative_l2={:.9e}",
                 self.count, self.maximum, (self.squared / self.count as f64).sqrt(),
                 (self.squared / self.reference).sqrt());
    }
}

#[test]
#[ignore = "requires the authenticated released layer-39 MoE packet and a local GGUF output"]
fn qwen4_q8_routed_down_released_layer39() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("CANDLE_QWEN4_MOE_PROBE").unwrap());
    let packed_path = PathBuf::from(std::env::var_os("CANDLE_QWEN4_Q8_ROUTED_GGUF").unwrap());
    let phase = std::env::var("CANDLE_QWEN4_Q8_ROUTED_CASE").unwrap();
    let meta: Value = serde_json::from_slice(&verified_bytes(
        &root,
        "probe.json",
        "17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e",
        128 * 1024,
    ))
    .unwrap();
    let source = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    assert_eq!(
        meta["source_lock_sha256"],
        format!("{:x}", Sha256::digest(source))
    );
    let source: Value = serde_json::from_slice(source).unwrap();
    assert_eq!(meta["revision"], source["model_revision"]);
    assert_eq!(meta["layer"], 39);
    let selected = numbers(&meta["selected_experts"]);
    assert_eq!(selected.len(), 36);
    let mut weights = verified_tensors(
        &root,
        "weights.safetensors",
        &meta["weight_sha256"],
        300 * MIB,
    );
    let trace = verified_tensors(&root, "trace.safetensors", &meta["trace_sha256"], 8 * MIB);
    let mut take = |name| weights.remove(name).unwrap();
    let gate = take("gate.weight");
    let top_k = meta["top_k"].as_u64().unwrap() as usize;
    let renormalize = meta["renormalize"].as_bool().unwrap();
    let public_router = Router::new(&gate, top_k, renormalize)?;
    assert_eq!(
        public_router.experts,
        meta["original_experts"].as_u64().unwrap() as usize
    );
    let ids = Tensor::new(selected.as_slice(), &Device::Cpu)?;
    let dense = Weights {
        router: gate.index_select(&ids, 0)?,
        expert_gate_up: take("experts.gate_up_proj"),
        expert_down: take("experts.down_proj"),
        shared_gate: take("shared_expert.gate_proj.weight"),
        shared_up: take("shared_expert.up_proj.weight"),
        shared_down: take("shared_expert.down_proj.weight"),
        shared_router: take("shared_expert_gate.weight"),
    };
    assert!(weights.is_empty());
    let (expert_count, hidden, intermediate) = dense.expert_down.dims3()?;
    assert_eq!(expert_count, selected.len());
    let dense_down_bytes = dense.expert_down.elem_count() * DType::BF16.size_in_bytes();
    let names: Vec<_> = selected.iter().map(|&id| tensor_name(39, id)).collect();
    let pack_start = Instant::now();
    let encoded = (0..expert_count)
        .map(|expert| QTensor::quantize(&dense.expert_down.get(expert)?, GgmlDType::Q8_0))
        .collect::<Result<Vec<_>>>()?;
    let packed_hashes: Vec<_> = encoded
        .iter()
        .map(|q| Ok(Sha256::digest(q.data()?.as_ref())))
        .collect::<Result<_>>()?;
    if phase == "prefill" {
        let tensors: Vec<_> = names.iter().map(String::as_str).zip(&encoded).collect();
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&packed_path)?;
        gguf_file::write(&mut file, &[], &tensors)?;
    }
    let pack_ns = pack_start.elapsed().as_nanos();
    drop(encoded);
    let start = Instant::now();
    let packed = RoutedDown::load(
        &mut File::open(&packed_path)?,
        39,
        &selected,
        hidden,
        intermediate,
    )?;
    let load_ns = start.elapsed().as_nanos();
    for (expert, hash) in packed_hashes.iter().enumerate() {
        assert_eq!(
            *hash,
            Sha256::digest(packed.weight(expert).data()?.as_ref())
        );
    }
    let packed_bytes = packed.packed_bytes();
    assert_eq!(
        packed_bytes,
        expert_count * hidden * (intermediate / 32) * 34
    );
    println!("q8_storage phase={phase} experts={expert_count} bf16_bytes={dense_down_bytes} packed_bytes={packed_bytes} pack_ns={pack_ns} load_ns={load_ns}");
    let mixed = Block::new_q8_routed(
        Weights {
            router: gate,
            expert_gate_up: dense.expert_gate_up.clone(),
            expert_down: packed,
            shared_gate: dense.shared_gate.clone(),
            shared_up: dense.shared_up.clone(),
            shared_down: dense.shared_down.clone(),
            shared_router: dense.shared_router.clone(),
        },
        top_k,
        renormalize,
    )?;
    let dense = Block::new(dense, top_k, renormalize)?;
    let input = match phase.as_str() {
        "prefill" => trace["input"].clone(),
        "decode" => trace["input"].narrow(0, 4, 1)?,
        _ => candle::bail!("CANDLE_QWEN4_Q8_ROUTED_CASE must be prefill or decode"),
    };
    // Route all released logits before mapping authenticated publisher IDs into compact rows.
    let route = public_router.forward(&input)?;
    assert_eq!(
        route.expert_ids.to_vec2::<u32>()?,
        trace[&format!("{phase}.ids")].to_vec2::<u32>()?
    );
    assert_eq!(
        probe_compare(
            "routing scores",
            &route.weights,
            &trace[&format!("{phase}.scores")]
        ),
        0
    );
    let ids = route.expert_ids.flatten_all()?.to_vec1::<u32>()?;
    let active = ids.iter().copied().collect::<BTreeSet<_>>().len();
    let compact = ids
        .iter()
        .map(|id| selected.binary_search(id).unwrap() as u32)
        .collect::<Vec<_>>();
    let routing = Routing {
        expert_ids: Tensor::from_vec(compact, route.expert_ids.shape(), &Device::Cpu)?,
        logits: route.logits.clone(),
        probabilities: route.probabilities.clone(),
        weights: route.weights.clone(),
    };
    for sample in 0..8 {
        // Time the real routed path without copying tensor data for the oracles.
        let start = Instant::now();
        let (_, dispatch) = mixed.routed(&input, &route, |_, _, _, _| Ok(()))?;
        let packed_ns = start.elapsed().as_nanos();
        let start = Instant::now();
        let (_, dense_dispatch) = dense.routed(&input, &routing, |_, _, _, _| Ok(()))?;
        let bf16_ns = start.elapsed().as_nanos();
        assert_eq!((dispatch, dense_dispatch), (active as u64, 0));
        println!("q8_timing phase={phase} sample={sample} tokens={} active={active} native={dispatch} packed_ns={packed_ns} bf16_ns={bf16_ns}", input.dim(0)?);
    }
    let (shared, gate, _) = dense.shared(&input)?;
    let (packed_shared, packed_gate, shared_native) = mixed.shared(&input)?;
    assert_eq!(bf16_bits(&shared)?, bf16_bits(&packed_shared)?);
    assert_eq!(bf16_bits(&gate)?, bf16_bits(&packed_gate)?);
    assert_eq!(shared_native.cpu_matmuls, 0);
    let RoutedProjection::Packed(packed) = &mixed.expert_down else {
        unreachable!()
    };
    let mut bf16_stages = BTreeMap::new();
    let (dense_routed, _) = dense.routed(&input, &routing, |expert, rows, gate_up, down| {
        assert!(bf16_stages
            .insert(expert, (rows.to_vec(), gate_up.clone(), down.clone()))
            .is_none());
        Ok(())
    })?;
    let mut dequant_error = ErrorStats::default();
    let mut bf16_error = ErrorStats::default();
    let (packed_routed, dispatch) =
        mixed.routed(&input, &route, |expert, rows, gate_up, down| {
            let (expected_rows, expected_gate, bf16_down) = &bf16_stages[&expert];
            assert_eq!(rows, expected_rows);
            assert_eq!(bf16_bits(gate_up)?, bf16_bits(expected_gate)?);
            let gate = silu(&gate_up.narrow(1, 0, intermediate)?)?;
            let input = gate
                .mul(&gate_up.narrow(1, intermediate, intermediate)?)?
                .to_dtype(DType::F32)?;
            let (raw, native) = with_native_q8_0(|| packed.matmul(expert)?.forward(&input));
            let raw = raw?;
            assert_eq!(native.cpu_matmuls, 1);
            assert_eq!(bf16_bits(&raw.to_dtype(DType::BF16)?)?, bf16_bits(down)?);
            let expected = input.matmul(&packed.weight(expert).dequantize(&Device::Cpu)?.t()?)?;
            dequant_error.add(&raw, &expected, true)?;
            bf16_error.add(down, bf16_down, false)
        })?;
    assert_eq!(dispatch, active as u64);
    assert_eq!(
        bf16_bits(&dense_routed)?,
        bf16_bits(&trace[&format!("{phase}.routed")])?
    );
    let gated = shared.broadcast_mul(&gate)?;
    let mut merged_error = ErrorStats::default();
    let dense_merged = dense_routed.add(&gated)?;
    assert_eq!(
        bf16_bits(&dense_merged)?,
        bf16_bits(&trace[&format!("{phase}.merged")])?
    );
    let packed_merged = packed_routed.add(&gated)?;
    let (public, native) = mixed.forward_with(&input, |full_route| {
        assert_eq!(
            full_route.expert_ids.to_vec2::<u32>()?,
            route.expert_ids.to_vec2::<u32>()?
        );
        assert_eq!(bf16_bits(&full_route.weights)?, bf16_bits(&route.weights)?);
        Ok(())
    })?;
    assert_eq!(native, dispatch);
    assert_eq!(bf16_bits(&public)?, bf16_bits(&packed_merged)?);
    merged_error.add(&packed_merged, &dense_merged, false)?;
    dequant_error.report(&phase, "packed_vs_dequantized_f32");
    bf16_error.report(&phase, "expert_down_vs_bf16");
    merged_error.report(&phase, "merged_vs_bf16");
    println!("q8_routing phase={phase} released_ids_exact=true gate_up_exact=true shared_exact=true native={dispatch}");
    Ok(())
}
