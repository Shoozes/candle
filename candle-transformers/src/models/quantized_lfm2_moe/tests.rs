use super::*;
use crate::models::{lfm2::LayerType, lfm2_moe};
use candle::{
    quantized::{gguf_file, GgmlDType, QTensor},
    DType, Device, IndexOp, Result, Tensor,
};
use candle_nn::VarBuilder;
use std::{collections::BTreeMap, io::Cursor};

const NATIVE: &[u8] =
    include_bytes!("../../../../tests/fixtures/lfm2_moe_tiny/quantized.safetensors");
const CONFIG: &str = include_str!("../../../../tests/fixtures/lfm2_moe_tiny/quantized.json");

pub(super) fn fixture(mode: u8) -> Result<Vec<u8>> {
    fixture_with_context(mode, None)
}

fn fixture_with_context(mode: u8, context: Option<usize>) -> Result<Vec<u8>> {
    let device = Device::Cpu;
    let mut cfg: lfm2_moe::Config = serde_json::from_str(CONFIG).map_err(candle::Error::wrap)?;
    let original_layers = cfg.num_hidden_layers;
    if mode == 6 {
        // Reuse the final sparse layer's weights for an all-Q4 layer after the mixed layer.
        cfg.layer_types.push(cfg.layer_types[original_layers - 1]);
        cfg.num_hidden_layers += 1;
    }
    let first_sparse = format!("blk.{}.", cfg.num_dense_layers);
    let vb = VarBuilder::from_slice_safetensors(NATIVE, DType::F32, &device)?;
    let mut tensors = BTreeMap::new();
    let mut put = |name: String, value: Tensor, auxiliary: bool, down: bool| -> Result<()> {
        let dtype = if mode == 3 {
            GgmlDType::F16
        } else if mode == 4 {
            GgmlDType::BF16
        } else if auxiliary || mode == 0 {
            GgmlDType::F32
        } else if mode == 2 {
            GgmlDType::Q8_0
        } else if ((mode == 5 || (mode == 6 && name.starts_with(&first_sparse)))
            && (name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_down_exps.weight")))
            || (mode == 7
                && (name.ends_with(".ffn_gate_exps.weight")
                    || name.ends_with(".ffn_up_exps.weight")))
        {
            GgmlDType::Q2K
        } else if down && !(mode == 6 && name.ends_with(".ffn_down_exps.weight")) {
            GgmlDType::Q6K
        } else {
            GgmlDType::Q4K
        };
        tensors.insert(name, QTensor::quantize(&value.contiguous()?, dtype)?);
        Ok(())
    };
    let h = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let m = cfg.moe_intermediate_size;
    put(
        "token_embd.weight".into(),
        vb.get((cfg.vocab_size, h), "model.embed_tokens.weight")?,
        false,
        true,
    )?;
    put(
        "token_embd_norm.weight".into(),
        vb.get(h, "model.embedding_norm.weight")?,
        true,
        false,
    )?;
    for i in 0..cfg.num_hidden_layers {
        let root = vb.pp("model.layers").pp(i.min(original_layers - 1));
        let p = format!("blk.{i}");
        put(
            format!("{p}.attn_norm.weight"),
            root.get(h, "operator_norm.weight")?,
            true,
            false,
        )?;
        put(
            format!("{p}.ffn_norm.weight"),
            root.get(h, "ffn_norm.weight")?,
            true,
            false,
        )?;
        if matches!(cfg.layer_types[i], LayerType::Conv) {
            put(
                format!("{p}.shortconv.in_proj.weight"),
                root.get((3 * h, h), "conv.in_proj.weight")?,
                false,
                false,
            )?;
            put(
                format!("{p}.shortconv.out_proj.weight"),
                root.get((h, h), "conv.out_proj.weight")?,
                false,
                false,
            )?;
            put(
                format!("{p}.shortconv.conv.weight"),
                root.get((h, 1, cfg.conv_l_cache), "conv.conv.weight")?
                    .squeeze(1)?,
                true,
                false,
            )?;
        } else {
            let hd = h / cfg.num_attention_heads;
            for (dst, src, n) in [
                ("attn_q", "q_proj", h),
                ("attn_k", "k_proj", hd * cfg.num_key_value_heads),
                ("attn_v", "v_proj", hd * cfg.num_key_value_heads),
                ("attn_output", "out_proj", h),
            ] {
                put(
                    format!("{p}.{dst}.weight"),
                    root.get((n, h), &format!("self_attn.{src}.weight"))?,
                    false,
                    false,
                )?;
            }
            for (dst, src) in [
                ("attn_q_norm", "q_layernorm"),
                ("attn_k_norm", "k_layernorm"),
            ] {
                put(
                    format!("{p}.{dst}.weight"),
                    root.get(hd, &format!("self_attn.{src}.weight"))?,
                    true,
                    false,
                )?;
            }
        }
        let root = root.pp("feed_forward");
        if i < cfg.num_dense_layers {
            for (dst, src, shape) in [
                ("ffn_gate", "w1", (ff, h)),
                ("ffn_up", "w3", (ff, h)),
                ("ffn_down", "w2", (h, ff)),
            ] {
                put(
                    format!("{p}.{dst}.weight"),
                    root.get(shape, &format!("{src}.weight"))?,
                    false,
                    dst == "ffn_down",
                )?;
            }
        } else {
            put(
                format!("{p}.ffn_gate_inp.weight"),
                root.get((cfg.num_experts, h), "gate.weight")?,
                true,
                false,
            )?;
            put(
                format!("{p}.exp_probs_b.bias"),
                root.get(cfg.num_experts, "expert_bias")?,
                true,
                false,
            )?;
            for (dst, src, shape) in [
                ("ffn_gate_exps", "w1", (m, h)),
                ("ffn_up_exps", "w3", (m, h)),
                ("ffn_down_exps", "w2", (h, m)),
            ] {
                let bank = (0..cfg.num_experts)
                    .map(|j| {
                        root.pp("experts")
                            .pp(j)
                            .get(shape, &format!("{src}.weight"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                put(
                    format!("{p}.{dst}.weight"),
                    Tensor::stack(&bank, 0)?,
                    false,
                    dst == "ffn_down_exps",
                )?;
            }
        }
    }
    let u = |v: usize| gguf_file::Value::U32(v as u32);
    let kv = cfg
        .layer_types
        .iter()
        .map(|kind| {
            u(if matches!(kind, LayerType::Conv) {
                0
            } else {
                cfg.num_key_value_heads
            })
        })
        .collect();
    let metadata = BTreeMap::from([
        (
            "general.architecture",
            gguf_file::Value::String("lfm2moe".into()),
        ),
        ("lfm2moe.embedding_length", u(h)),
        ("lfm2moe.block_count", u(cfg.num_hidden_layers)),
        ("lfm2moe.attention.head_count", u(cfg.num_attention_heads)),
        (
            "lfm2moe.attention.head_count_kv",
            gguf_file::Value::Array(kv),
        ),
        (
            "lfm2moe.context_length",
            u(context.unwrap_or(cfg.max_position_embeddings)),
        ),
        ("lfm2moe.vocab_size", u(cfg.vocab_size)),
        ("lfm2moe.feed_forward_length", u(ff)),
        ("lfm2moe.expert_feed_forward_length", u(m)),
        ("lfm2moe.expert_count", u(cfg.num_experts)),
        ("lfm2moe.expert_used_count", u(cfg.num_experts_per_tok)),
        ("lfm2moe.leading_dense_block_count", u(cfg.num_dense_layers)),
        ("lfm2moe.expert_gating_func", u(2)),
        ("lfm2moe.shortconv.l_cache", u(cfg.conv_l_cache)),
        (
            "lfm2moe.attention.layer_norm_rms_epsilon",
            gguf_file::Value::F32(cfg.norm_eps as f32),
        ),
        ("lfm2moe.rope.freq_base", gguf_file::Value::F32(10000.)),
        ("tokenizer.ggml.eos_token_id", u(2)),
    ]);
    let mut output = Cursor::new(Vec::new());
    gguf_file::write(
        &mut output,
        &metadata.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
        &tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect::<Vec<_>>(),
    )?;
    Ok(output.into_inner())
}

pub(super) fn load(bytes: &[u8], device: &Device) -> Result<ModelWeights> {
    let mut reader = Cursor::new(bytes);
    let ct = gguf_file::Content::read(&mut reader)?;
    ModelWeights::from_gguf(ct, &mut reader, device)
}

#[test]
fn cpu_prefill_trace_observes_the_normal_model_path() -> Result<()> {
    let bytes = fixture(5)?;
    let device = Device::Cpu;
    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &device)?;
    let mut model = load(&bytes, &device)?;
    let expected = model.forward(&ids, 0)?;
    let mut observed = Vec::new();
    let output = model.trace_cpu_prefill(&ids, |stage, layer, value| {
        assert_eq!(value.dims3()?.1, 4);
        observed.push((stage.to_owned(), layer));
        Ok(())
    })?;
    assert_close(&output, &expected, 0.)?;
    assert_eq!(observed.first(), Some(&("embeddings".to_owned(), None)));
    assert!(observed.contains(&("mixer_norm".to_owned(), Some(0))));
    assert!(observed.contains(&("ffn_norm".to_owned(), Some(1))));
    assert!(observed.contains(&("residual".to_owned(), Some(1))));
    Ok(())
}

#[test]
fn cpu_prefill_trace_errors_clear_the_prior_cache() -> Result<()> {
    let bytes = fixture(5)?;
    let device = Device::Cpu;
    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &device)?;
    let next = Tensor::new(&[[1u32]], &device)?;
    let wrong_batch = Tensor::new(&[[1u32], [1]], &device)?;
    let out_of_vocab = Tensor::new(&[[u32::MAX]], &device)?;
    let mut model = load(&bytes, &device)?;
    let expected = model.forward(&ids, 0)?;
    let continuation = model.forward(&next, 4)?;
    for (probe, failing_stage) in [
        (&wrong_batch, None),
        (&out_of_vocab, None),
        (&ids, Some("embeddings")),
        (&ids, Some("mixer_output")),
    ] {
        model.forward(&ids, 0)?;
        let error = model.trace_cpu_prefill(probe, |stage, _, _| {
            if Some(stage) == failing_stage {
                candle::bail!("authored observer failure at {stage}");
            }
            Ok(())
        });
        assert!(error.is_err(), "trace did not fail at {failing_stage:?}");
        assert!(model.forward(&next, 4).is_err(), "prior cache survived");
        assert_close(&model.forward(&ids, 0)?, &expected, 0.)?;
        assert_close(&model.forward(&next, 4)?, &continuation, 0.)?;
    }
    Ok(())
}

fn dequantized_reference(bytes: &[u8]) -> Result<lfm2_moe::Model> {
    let device = Device::Cpu;
    let mut reader = Cursor::new(bytes);
    let ct = gguf_file::Content::read(&mut reader)?;
    let mut weights = std::collections::HashMap::new();
    for name in ct.tensor_infos.keys() {
        let tensor = ct.tensor(&mut reader, name, &device)?.dequantize(&device)?;
        if name == "token_embd.weight" {
            weights.insert("model.embed_tokens.weight".into(), tensor);
            continue;
        }
        if name == "token_embd_norm.weight" {
            weights.insert("model.embedding_norm.weight".into(), tensor);
            continue;
        }
        let mut parts = name.splitn(3, '.');
        let _ = parts.next();
        let index = parts.next().expect("fixture block");
        let role = parts.next().expect("fixture role");
        let root = format!("model.layers.{index}");
        let suffix = match role {
            "attn_norm.weight" => "operator_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "shortconv.in_proj.weight" => "conv.in_proj.weight",
            "shortconv.out_proj.weight" => "conv.out_proj.weight",
            "shortconv.conv.weight" => "conv.conv.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.out_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_layernorm.weight",
            "attn_k_norm.weight" => "self_attn.k_layernorm.weight",
            "ffn_gate.weight" => "feed_forward.w1.weight",
            "ffn_up.weight" => "feed_forward.w3.weight",
            "ffn_down.weight" => "feed_forward.w2.weight",
            "ffn_gate_inp.weight" => "feed_forward.gate.weight",
            "exp_probs_b.bias" => "feed_forward.expert_bias",
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
                let w = match role {
                    "ffn_gate_exps.weight" => "w1",
                    "ffn_up_exps.weight" => "w3",
                    _ => "w2",
                };
                for expert in 0..tensor.dim(0)? {
                    weights.insert(
                        format!("{root}.feed_forward.experts.{expert}.{w}.weight"),
                        tensor.i(expert)?,
                    );
                }
                continue;
            }
            _ => panic!("unknown fixture role {role}"),
        };
        let tensor = if role == "shortconv.conv.weight" {
            tensor.unsqueeze(1)?
        } else {
            tensor
        };
        weights.insert(format!("{root}.{suffix}"), tensor);
    }
    let cfg: lfm2_moe::Config = serde_json::from_str(CONFIG).map_err(candle::Error::wrap)?;
    lfm2_moe::Model::new(&cfg, VarBuilder::from_tensors(weights, DType::F32, &device))
}

fn assert_close(actual: &Tensor, expected: &Tensor, tolerance: f32) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
    assert!(
        error.is_finite() && error <= tolerance,
        "maximum error {error}"
    );
    Ok(())
}

#[test]
fn gguf_f32_matches_official_prefill_decode_and_recovery() -> Result<()> {
    let device = Device::Cpu;
    let vb = VarBuilder::from_slice_safetensors(NATIVE, DType::F32, &device)?;
    let bytes = fixture(0)?;
    let mut model = load(&bytes, &device)?;
    let ids = vb.get((1, 4), "oracle.ids")?.to_dtype(DType::U32)?;
    let first = model.forward(&ids, 0)?;
    assert_close(
        &first,
        &vb.get((1, 4, 8), "oracle.logits")?.i((.., 3, ..))?,
        1e-5,
    )?;
    let decode = Tensor::new(&[[6u32]], &device)?;
    assert_close(
        &model.forward(&decode, 4)?,
        &vb.get((1, 1, 8), "oracle.decode_logits")?.squeeze(1)?,
        1e-5,
    )?;
    assert!(model.forward(&decode, 2).is_err());
    assert_close(&model.forward(&ids, 0)?, &first, 0.)?;
    let embeds = model.embed_tokens(&ids)?;
    model.clear_cache();
    assert_close(&model.forward_embeds(&embeds, 0)?, &first, 0.)?;
    assert!(model.forward_embeds(&(&embeds * f64::NAN)?, 0).is_err());
    assert!(model
        .forward(
            &Tensor::zeros(
                (1, model.metadata().context_length + 1),
                DType::U32,
                &device
            )?,
            0
        )
        .is_err());
    assert_close(&model.forward(&ids, 0)?, &first, 0.)?;
    Ok(())
}

#[test]
fn mixed_q4_q6_and_q8_preserve_cache_and_bounded_quantization_error() -> Result<()> {
    let device = Device::Cpu;
    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &device)?;
    for mode in [1, 2, 3, 4] {
        let bytes = fixture(mode)?;
        let reference = dequantized_reference(&bytes)?;
        let cfg: lfm2_moe::Config = serde_json::from_str(CONFIG).map_err(candle::Error::wrap)?;
        let mut cache = lfm2_moe::Cache::new(true, DType::F32, &cfg, &device)?;
        let reference = reference.forward(&ids, 0, &mut cache)?;
        let mut model = load(&bytes, &device)?;
        assert_eq!(
            model.quantized_expert_matrices(),
            if mode <= 2 { 6 } else { 0 }
        );
        let first = model.forward(&ids, 0)?;
        assert_close(&first, &reference, if mode <= 2 { 0.02 } else { 1e-5 })?;
        model.clear_cache();
        model.forward(&ids.narrow(1, 0, 2)?, 0)?;
        assert_close(&model.forward(&ids.narrow(1, 2, 2)?, 2)?, &first, 1e-5)?;
        model.clear_cache();
        assert_close(&model.forward(&ids, 0)?, &first, 0.)?;
        let memory = model.metadata().memory_estimate(64, 16)?;
        assert!(memory.peak_bytes > memory.resident_bytes && memory.cache_bytes > 0);
    }
    Ok(())
}

#[test]
fn mixed_q2_banks_load_packed_and_refuse_q2_outside_routed_roles() -> Result<()> {
    let bytes = fixture(5)?;
    let mut ct = gguf_file::Content::read(&mut Cursor::new(&bytes))?;
    let metadata = inspect_gguf_metadata(&ct)?;
    for name in ["blk.1.ffn_gate_exps.weight", "blk.1.ffn_down_exps.weight"] {
        let info = &ct.tensor_infos[name];
        assert_eq!(info.ggml_dtype, GgmlDType::Q2K);
        let role = metadata
            .roles
            .iter()
            .find(|role| role.name == name)
            .expect("fixture role");
        let expected =
            info.shape.elem_count() / GgmlDType::Q2K.block_size() * GgmlDType::Q2K.type_size();
        assert_eq!((role.bytes, role.resident_bytes), (expected, expected));
    }
    assert_eq!(
        ct.tensor_infos["blk.1.ffn_up_exps.weight"].ggml_dtype,
        GgmlDType::Q4K
    );
    let memory = metadata.memory_estimate(64, 16)?;
    let old = gguf_file::Content::read(&mut Cursor::new(fixture(1)?))?;
    let old = inspect_gguf_metadata(&old)?.memory_estimate(64, 16)?;
    assert!(memory.resident_bytes < old.resident_bytes);
    assert_eq!(
        memory.scratch_bytes - old.scratch_bytes,
        16 * metadata.embedding_length * (metadata.expert_used_count + 1) * 4
    );

    let device = Device::Cpu;
    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &device)?;
    let mut model = load(&bytes, &device)?;
    assert_eq!(model.quantized_expert_matrices(), 6);
    let expected_expert_bytes = metadata
        .roles
        .iter()
        .filter(|role| role.name.ends_with("_exps.weight"))
        .map(|role| role.resident_bytes)
        .sum::<usize>();
    assert_eq!(model.packed_expert_bytes(), expected_expert_bytes);
    let prefill = model.forward(&ids, 0)?;
    let mut cache = lfm2_moe::Cache::new(
        true,
        DType::F32,
        &serde_json::from_str(CONFIG).map_err(candle::Error::wrap)?,
        &device,
    )?;
    assert_close(
        &prefill,
        &dequantized_reference(&bytes)?.forward(&ids, 0, &mut cache)?,
        0.02,
    )?;
    let next = Tensor::new(&[[6u32]], &device)?;
    let decode = model.forward(&next, 4)?;
    model.clear_cache();
    assert_close(&model.forward(&ids, 0)?, &prefill, 0.)?;
    assert_close(&model.forward(&next, 4)?, &decode, 0.)?;

    for name in [
        "token_embd.weight",
        "blk.0.ffn_gate.weight",
        "blk.1.ffn_gate_inp.weight",
    ] {
        let info = ct.tensor_infos.get_mut(name).expect("fixture tensor");
        let original = info.ggml_dtype;
        info.ggml_dtype = GgmlDType::Q2K;
        let error = inspect_gguf_metadata(&ct).unwrap_err().to_string();
        assert!(
            error.contains(&format!("unsupported LFM2-MoE dtype Q2K for {name}")),
            "{error}"
        );
        ct.tensor_infos
            .get_mut(name)
            .expect("fixture tensor")
            .ggml_dtype = original;
    }
    Ok(())
}

#[test]
fn mixed_quantized_prefill_matches_decode_across_chunk_boundary() -> Result<()> {
    let device = &Device::Cpu;
    let ids = (0..130u32).map(|i| (i * 5 + i / 7) % 8).collect::<Vec<_>>();
    let ids = Tensor::from_vec(ids, (1, 130), device)?;
    let bytes = fixture_with_context(1, Some(130))?;
    let mut model = load(&bytes, device)?;
    let tokenwise = (0..130)
        .map(|position| model.forward(&ids.narrow(1, position, 1)?, position))
        .collect::<Result<Vec<_>>>()?;

    for length in [127, 128, 129] {
        let expected = &tokenwise[length - 1];
        let next = ids.narrow(1, length, 1)?;
        let expected_next = &tokenwise[length];
        let prefix = ids.narrow(1, 0, length)?;
        assert_close(&model.forward(&prefix, 0)?, expected, 1e-5)?;
        assert_close(&model.forward(&next, length)?, expected_next, 1e-5)?;

        let mut position = 0;
        let embeds = model.embed_tokens(&prefix)?;
        for chunk in [19, 1, 46, length - 66] {
            let logits = model.forward_embeds(&embeds.narrow(1, position, chunk)?, position)?;
            position += chunk;
            assert_close(&logits, &tokenwise[position - 1], 1e-5)?;
        }
        assert_eq!(position, length);
        assert_close(&model.forward(&next, length)?, expected_next, 1e-5)?;
    }
    Ok(())
}

#[test]
fn malformed_metadata_and_payloads_fail_before_loading() -> Result<()> {
    let bytes = fixture(1)?;
    for case in 0..9 {
        let mut reader = Cursor::new(bytes.as_slice());
        let mut ct = gguf_file::Content::read(&mut reader)?;
        match case {
            0 => {
                ct.metadata.insert(
                    "lfm2moe.expert_used_count".into(),
                    gguf_file::Value::U32(999),
                );
            }
            1 => {
                ct.tensor_infos.remove("blk.1.exp_probs_b.bias");
            }
            2 => {
                ct.tensor_infos
                    .get_mut("blk.1.ffn_down_exps.weight")
                    .expect("fixture tensor")
                    .shape = (2, 256, 255).into();
            }
            3 => {
                ct.metadata.insert(
                    "general.architecture".into(),
                    gguf_file::Value::String("lfm2".into()),
                );
            }
            4 => {
                ct.tensor_infos
                    .get_mut("blk.1.ffn_gate_exps.weight")
                    .expect("fixture tensor")
                    .offset = u64::MAX;
            }
            5 => {
                ct.metadata.insert(
                    "lfm2moe.attention.head_count_kv".into(),
                    gguf_file::Value::Array(vec![]),
                );
            }
            6 => {
                ct.tensor_infos
                    .get_mut("blk.1.ffn_gate_exps.weight")
                    .expect("fixture tensor")
                    .ggml_dtype = GgmlDType::Q4_0;
            }
            7 => {
                ct.tensor_infos
                    .get_mut("blk.1.ffn_gate_exps.weight")
                    .expect("fixture tensor")
                    .offset = 1;
            }
            _ => {
                let offset = ct.tensor_infos["blk.1.ffn_up_exps.weight"].offset;
                ct.tensor_infos
                    .get_mut("blk.1.ffn_gate_exps.weight")
                    .expect("fixture tensor")
                    .offset = offset;
            }
        }
        assert!(inspect_gguf_metadata(&ct).is_err(), "case {case}");
    }
    let mut reader = Cursor::new(bytes.as_slice());
    let ct = gguf_file::Content::read(&mut reader)?;
    let mut truncated = Cursor::new(bytes[..bytes.len() - 4096].to_vec());
    assert!(ModelWeights::from_gguf(ct, &mut truncated, &Device::Cpu).is_err());
    Ok(())
}

#[test]
fn dense_lower_precision_storage_accounts_for_f32_widening() -> Result<()> {
    let bytes = fixture(0)?;
    let mut reader = Cursor::new(bytes);
    let mut ct = gguf_file::Content::read(&mut reader)?;
    let original = inspect_gguf_metadata(&ct)?.memory_estimate(64, 16)?;
    ct.metadata.insert(
        "lfm2moe.expert_gating_func".into(),
        gguf_file::Value::I32(2),
    );
    assert!(inspect_gguf_metadata(&ct).is_ok());
    ct.metadata.insert(
        "lfm2moe.expert_gating_func".into(),
        gguf_file::Value::I32(-2),
    );
    assert!(inspect_gguf_metadata(&ct).is_err());
    ct.metadata.insert(
        "lfm2moe.expert_gating_func".into(),
        gguf_file::Value::I32(2),
    );
    for dtype in [GgmlDType::F16, GgmlDType::BF16] {
        ct.tensor_infos
            .get_mut("blk.1.ffn_gate_exps.weight")
            .expect("fixture tensor")
            .ggml_dtype = dtype;
        assert_eq!(
            inspect_gguf_metadata(&ct)?
                .memory_estimate(64, 16)?
                .resident_bytes,
            original.resident_bytes
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_quantized_fixture_matches_cpu_and_recovers() -> Result<()> {
    let cuda = Device::new_cuda(0)?;
    for mode in [1, 2, 3, 4] {
        let bytes = fixture(mode)?;
        let ids = Tensor::new(&[[1u32, 4, 3, 5]], &Device::Cpu)?;
        let decode = Tensor::new(&[[6u32]], &Device::Cpu)?;
        let mut cpu = load(&bytes, &Device::Cpu)?;
        let expected = cpu.forward(&ids, 0)?;
        let expected_decode = cpu.forward(&decode, 4)?;
        let mut gpu = load(&bytes, &cuda)?;
        assert_eq!(
            gpu.quantized_expert_matrices(),
            if mode <= 2 { 6 } else { 0 }
        );
        let ids = ids.to_device(&cuda)?;
        let decode = decode.to_device(&cuda)?;
        let prefill = gpu.forward(&ids, 0)?;
        assert_close(&prefill.to_device(&Device::Cpu)?, &expected, 0.02)?;
        let decoded = gpu.forward(&decode, 4)?;
        assert_close(&decoded.to_device(&Device::Cpu)?, &expected_decode, 0.02)?;
        assert!(gpu.forward(&Tensor::new(&[[999u32]], &cuda)?, 5).is_err());
        assert!(gpu.forward(&decode, 5).is_err());
        assert_close(&gpu.forward(&ids, 0)?, &prefill, 1e-5)?;
        assert_close(&gpu.forward(&decode, 4)?, &decoded, 1e-5)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_prefill_trace_preserves_logits_and_cache() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let mut model = load(&fixture(7)?, &device)?;
    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &device)?;
    let next = Tensor::new(&[[6u32]], &device)?;
    let expected = model.forward(&ids, 0)?;
    let continuation = model.forward(&next, 4)?;

    let mut observed = Vec::new();
    let traced = model.trace_prefill(&ids, |stage, layer, value| {
        assert!(value.device().same_device(&device));
        assert_eq!(value.dtype(), DType::F32);
        let values = value
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(values.iter().all(|value| value.is_finite()));
        observed.push((stage.to_owned(), layer));
        Ok(())
    })?;
    assert!(observed.contains(&("embeddings".to_owned(), None)));
    assert!(observed.contains(&("residual".to_owned(), Some(0))));
    assert_close(&traced, &expected, 0.)?;
    assert_close(&model.forward(&next, 4)?, &continuation, 0.)?;

    assert!(model
        .trace_prefill(&ids, |stage, _, _| {
            if stage == "residual" {
                candle::bail!("authored CUDA observer failure");
            }
            Ok(())
        })
        .is_err());
    assert!(model.forward(&next, 4).is_err());
    assert_close(&model.forward(&ids, 0)?, &expected, 0.)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_q2_mixed_fixture_keeps_packed_banks_and_resets() -> Result<()> {
    let host = Device::Cpu;
    let cuda = Device::new_cuda(0)?;
    let bytes = fixture(7)?;
    let mut cpu = load(&bytes, &host)?;
    let mut gpu = load(&bytes, &cuda)?;
    assert_eq!(gpu.quantized_expert_matrices(), 6);
    let packed_bytes: usize = gpu
        .metadata()
        .roles
        .iter()
        .filter(|role| role.name.ends_with("_exps.weight"))
        .map(|role| role.bytes)
        .sum();
    assert!(packed_bytes > 0);
    assert_eq!(gpu.packed_expert_bytes(), packed_bytes);
    assert_eq!(cpu.packed_expert_bytes(), packed_bytes);

    let ids = Tensor::new(&[[1u32, 4, 3, 5]], &host)?;
    let decode = Tensor::new(&[[6u32]], &host)?;
    let pos = ids.dim(1)?;
    let cpu_prefill = cpu.forward(&ids, 0)?;
    let cpu_decode = cpu.forward(&decode, pos)?;
    let ids = ids.to_device(&cuda)?;
    let decode = decode.to_device(&cuda)?;
    let gpu_prefill = gpu.forward(&ids, 0)?;
    let gpu_decode = gpu.forward(&decode, pos)?;
    assert!(gpu_prefill.device().is_cuda());
    assert!(gpu_decode.device().is_cuda());
    // Reuse the tiny GGUF CPU/CUDA tolerance for the complete model. The
    // projection and selected-slot tests require exact component results.
    for (phase, gpu, cpu) in [
        ("prefill", &gpu_prefill, &cpu_prefill),
        ("cached decode", &gpu_decode, &cpu_decode),
    ] {
        let actual = gpu.to_device(&host)?;
        let max_error = (&actual - cpu)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_error.is_finite() && max_error <= 0.02,
            "{phase} maximum error {max_error}"
        );
        assert_eq!(
            actual.argmax(candle::D::Minus1)?.to_vec1::<u32>()?,
            cpu.argmax(candle::D::Minus1)?.to_vec1::<u32>()?,
            "{phase} top ID"
        );
        eprintln!("{phase} maximum CPU/CUDA logit error {max_error}");
    }
    gpu.clear_cache();
    assert_close(&gpu.forward(&ids, 0)?, &gpu_prefill, 0.)?;
    assert_close(&gpu.forward(&decode, pos)?, &gpu_decode, 0.)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_q4k_dispatch_matches_cpu_group_and_tail_folds() -> Result<()> {
    use candle::quantized::{ggml_file::qtensor_from_ggml, QMatMul};

    let device = Device::new_cuda(0)?;
    let host = Device::Cpu;
    let (width, columns) = (512, 7);
    let weights = Tensor::from_vec(
        (0..width * columns)
            .map(|i| (((i * 29) % 127) as f32 - 63.0) / 64.0)
            .collect::<Vec<_>>(),
        (columns, width),
        &host,
    )?;
    let packed = QTensor::quantize(&weights, GgmlDType::Q4K)?;
    let gpu = qtensor_from_ggml(
        GgmlDType::Q4K,
        &packed.data()?,
        vec![columns, width],
        &device,
    )?;
    let cpu = QMatMul::from_qtensor(packed)?;
    let gpu = QMatMul::from_qtensor(gpu)?;

    for (batch, rows) in [(1, 1), (2, 5)] {
        let inputs = Tensor::from_vec(
            (0..batch * rows * width)
                .map(|i| {
                    if i % width < width / 2 {
                        0.0
                    } else {
                        (((i * 39) % 255) as f32 - 127.0) / 128.0
                    }
                })
                .collect::<Vec<_>>(),
            (batch, rows, width),
            &host,
        )?;
        let expected = super::cpu::project(&cpu, &inputs, super::cpu::Projection::DenseGemmGemv)?;
        let actual = project_q4_gemm_gemv(&gpu, &inputs.to_device(&device)?, |_, _| {
            candle::bail!("expected the packed Q4_K CUDA projection")
        })?;
        let bits = |t: Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        assert_eq!(actual.dims(), [batch, rows, columns]);
        assert_eq!(bits(actual)?, bits(expected)?);
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn cuda_dense_q6k_down_uses_plain_fold_for_one_row() -> Result<()> {
    use candle::quantized::{ggml_file::qtensor_from_ggml, QMatMul};

    let host = Device::Cpu;
    let device = Device::new_cuda(0)?;
    let (width, columns) = (1024, 7);
    let values = |count, multiplier, modulus| {
        (0..count)
            .map(|i| ((i * multiplier) % modulus) as f32 / (modulus as f32) - 0.5)
            .collect::<Vec<f32>>()
    };
    let weights = Tensor::from_vec(values(width * columns, 29, 127), (columns, width), &host)?;
    let packed = QTensor::quantize(&weights, GgmlDType::Q6K)?;
    let gpu = qtensor_from_ggml(
        GgmlDType::Q6K,
        &packed.data()?,
        vec![columns, width],
        &device,
    )?;
    let cpu = QMatMul::from_qtensor(packed)?;
    let gpu = QMatMul::from_qtensor(gpu)?;
    let bits = |t: Tensor| -> Result<Vec<u32>> {
        Ok(t.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    for (batch, rows) in [(1, 1), (1, 3), (2, 1)] {
        let input = Tensor::from_vec(
            values(batch * rows * width, 39, 251),
            (batch, rows, width),
            &host,
        )?;
        let expected = bits(super::cpu::project(
            &cpu,
            &input,
            super::cpu::Projection::DenseQ6KSingleRow,
        )?)?;
        let gpu_input = input.to_device(&device)?;
        let actual = gpu.forward_cuda_q6k_q8k_dense(&gpu_input)?;
        assert_eq!(actual.dims(), [batch, rows, columns]);
        assert_eq!(bits(actual)?, expected);
        let tiled = bits(gpu.forward_cuda_q6k_q8k(&gpu_input)?)?;
        if batch * rows == 1 {
            assert_ne!(tiled, expected);
        } else {
            assert_eq!(tiled, expected);
        }
    }
    Ok(())
}

#[test]
fn eos_uses_checked_integer_normalization() -> Result<()> {
    use gguf_file::Value;
    let bytes = fixture(0)?;
    let mut reader = Cursor::new(bytes);
    let mut ct = gguf_file::Content::read(&mut reader)?;
    let key = "tokenizer.ggml.eos_token_id";
    for value in [
        Value::U8(2),
        Value::U16(2),
        Value::U32(2),
        Value::U64(2),
        Value::I8(2),
        Value::I16(2),
        Value::I32(2),
        Value::I64(2),
    ] {
        ct.metadata.insert(key.into(), value);
        assert_eq!(inspect_gguf_metadata(&ct)?.eos_token_id(), Some(2));
    }
    for value in [
        Value::I32(-1),
        Value::U64(u64::MAX),
        Value::U32(8),
        Value::F32(2.),
        Value::Bool(true),
    ] {
        ct.metadata.insert(key.into(), value);
        assert!(inspect_gguf_metadata(&ct).is_err());
    }
    ct.metadata.remove(key);
    assert_eq!(inspect_gguf_metadata(&ct)?.eos_token_id(), None);
    Ok(())
}
