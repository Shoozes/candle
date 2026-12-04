use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;

const MIB: u64 = 1024 * 1024;

fn packet_tensors(
    root: &Path,
    name: &str,
    identity: &Value,
    limit: u64,
) -> HashMap<String, Tensor> {
    let mut bytes = Vec::new();
    std::fs::File::open(root.join(name))
        .unwrap()
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() as u64 <= limit);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        identity.as_str().unwrap()
    );
    candle::safetensors::load_buffer(&bytes, &Device::Cpu).unwrap()
}

fn ordered_bf16(value: f32) -> u16 {
    let bits = bf16::from_f32(value).to_bits();
    if bits & 0x8000 == 0 {
        0x8000 | bits
    } else {
        !bits
    }
}

#[derive(Default)]
struct Errors {
    values: usize,
    max_abs: f32,
    max_ulp: u16,
    failures: usize,
    first: Option<(String, usize, f32, f32)>,
}

impl Errors {
    fn compare(&mut self, label: &str, actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dims(), expected.dims(), "{label} shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{label} dtype");
        assert_eq!(actual.dtype(), DType::BF16, "{label} admitted BF16");
        for (i, (a, b)) in vec(actual).into_iter().zip(vec(expected)).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{label}[{i}] non-finite");
            self.values += 1;
            let abs = (a - b).abs();
            let ulp = ordered_bf16(a).abs_diff(ordered_bf16(b));
            self.max_abs = self.max_abs.max(abs);
            self.max_ulp = self.max_ulp.max(ulp);
            if abs > 2e-4 && ulp > 2 {
                self.failures += 1;
                self.first
                    .get_or_insert_with(|| (label.to_string(), i, a, b));
            }
        }
    }
}

fn visible_ids(tensor: &Tensor) -> Vec<Vec<i32>> {
    tensor
        .to_vec2::<i32>()
        .unwrap()
        .into_iter()
        .map(|row| {
            let mut ids = row.into_iter().filter(|&id| id != -1).collect::<Vec<_>>();
            ids.sort_unstable();
            assert!(!ids.is_empty() && !ids.windows(2).any(|pair| pair[0] == pair[1]));
            ids
        })
        .collect()
}

#[test]
#[ignore = "requires the authenticated released layer-39 attention packet"]
fn qwen4_attention_released_weight_probe() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("CANDLE_QWEN4_ATTENTION_PROBE").unwrap());
    let mut text = String::new();
    std::fs::File::open(root.join("probe.json"))
        .unwrap()
        .take(64 * 1024 + 1)
        .read_to_string(&mut text)
        .unwrap();
    assert!(text.len() <= 64 * 1024);
    let meta: Value = serde_json::from_str(&text).unwrap();
    let lock = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    let model: Value = serde_json::from_slice(lock).unwrap();
    assert_eq!(meta["revision"], model["model_revision"]);
    assert_eq!(
        meta["model_source_sha256"],
        model["artifacts"]["reference/modeling_qwen4_moe.py"]["sha256"]
    );
    assert_eq!(
        meta["source_lock_sha256"],
        format!("{:x}", Sha256::digest(lock))
    );
    assert_eq!(meta["layer"], 39);
    let mut weights = packet_tensors(
        &root,
        "weights.safetensors",
        &meta["weight_sha256"],
        65 * MIB,
    );
    let mut take = |name: &str| weights.remove(name).unwrap();
    let w = Weights {
        query_gate: take("q_proj.weight"),
        key: take("k_proj.weight"),
        value: take("v_proj.weight"),
        output: take("o_proj.weight"),
        query_norm: take("q_norm.weight"),
        key_norm: take("k_norm.weight"),
        indexer: qsa::Weights {
            query_key: take("indexer.index_qk_proj.weight"),
            query_norm: take("indexer.q_layernorm.weight"),
            key_norm: take("indexer.k_layernorm.weight"),
        },
    };
    assert!(weights.is_empty());
    let trace = packet_tensors(&root, "trace.safetensors", &meta["trace_sha256"], 12 * MIB);
    let input = &trace["input"];
    let cos = &trace["cos"];
    let sin = &trace["sin"];
    let n = |object: &Value, name: &str| object[name].as_u64().unwrap() as usize;
    let tokens = n(&meta, "tokens");
    let geom = &meta["geometry"];
    let hidden = n(geom, "hidden_size");
    assert_eq!(input.dims(), &[tokens, hidden]);
    assert_eq!(
        input.flatten_all()?.to_vec1::<bf16>()?,
        (0..input.elem_count())
            .map(|i| bf16::from_f32(((i % 251) as f32 - 125.) / 128.))
            .collect::<Vec<_>>()
    );
    let cached: Vec<usize> = serde_json::from_value(meta["cached_splits"].clone()).unwrap();

    let mut stats = BTreeMap::<&str, Errors>::new();
    for profile in ["released", "selecting"] {
        let detail = &meta["profiles"][profile];
        let budget = n(detail, "budget");
        let layer = Layer::new(
            Config {
                query_heads: n(geom, "num_attention_heads"),
                kv_heads: n(geom, "num_key_value_heads"),
                head_width: n(geom, "head_dim"),
                indexer: qsa::Config {
                    hidden,
                    query_heads: n(geom, "indexer_n_heads"),
                    head_width: n(geom, "indexer_head_dim"),
                    rotary_width: cos.dim(1)?,
                    group_size: n(geom, "indexer_compress_ratio"),
                    token_budget: budget,
                    max_tokens: tokens,
                    rms_epsilon: geom["rms_norm_eps"].as_f64().unwrap(),
                },
            },
            Weights {
                query_gate: w.query_gate.clone(),
                key: w.key.clone(),
                value: w.value.clone(),
                output: w.output.clone(),
                query_norm: w.query_norm.clone(),
                key_norm: w.key_norm.clone(),
                indexer: qsa::Weights {
                    query_key: w.indexer.query_key.clone(),
                    query_norm: w.indexer.query_norm.clone(),
                    key_norm: w.indexer.key_norm.clone(),
                },
            },
        )?;
        let mut state = layer.start();
        let mut first = None;
        for (mode, chunks) in [
            ("full", &[tokens][..]),
            ("cached", cached.as_slice()),
            ("reset", &[tokens][..]),
        ] {
            state.reset();
            let (kv, indexer) = state.cache_tensors();
            assert!(kv.is_none());
            let (offset, pooled, tail) = indexer.cache_tensors();
            assert_eq!(offset, 0);
            assert!(pooled.is_none() && tail.is_none());
            let mut start = 0;
            for (step, &count) in chunks.iter().enumerate() {
                let label = format!("{profile}.{mode}.{step}");
                let read = |key| &trace[&format!("{label}.{key}")];
                let mut compare = |key: &'static str, tensor: &Tensor| {
                    stats.entry(key).or_default().compare(
                        &format!("{label}.{key}"),
                        tensor,
                        read(key),
                    );
                };
                let slice = |t: &Tensor| t.narrow(0, start, count);
                let out = state.forward_with(
                    &slice(input)?,
                    &slice(cos)?,
                    &slice(sin)?,
                    |name, value| {
                        match name {
                            "selected_ids" => {
                                let observed = visible_ids(value);
                                assert_eq!(
                                    observed,
                                    visible_ids(read("ids")),
                                    "{label}: selection"
                                );
                                for (i, ids) in observed.iter().enumerate() {
                                    assert!(ids
                                        .iter()
                                        .all(|&id| id >= 0 && (id as usize) <= start + i));
                                }
                                if start + count == tokens {
                                    assert_eq!(
                                        observed.last().unwrap().len(),
                                        n(detail, "visible_last")
                                    );
                                }
                            }
                            "query_norm" | "key_norm" | "query" | "keys" | "values" | "context"
                            | "gated" => compare(name, value),
                            _ => {}
                        }
                        Ok(())
                    },
                )?;
                compare("output", &out);
                let (_, indexer) = state.cache_tensors();
                let (position, pool, tail) = indexer.cache_tensors();
                assert_eq!(position, start + count);
                for (key, value) in [("pooled", pool), ("tail", tail)] {
                    assert_eq!(
                        value.is_some(),
                        trace.contains_key(&format!("{label}.{key}"))
                    );
                    if let Some(value) = value {
                        compare(key, value);
                    }
                }
                if mode == "full" {
                    first = Some(vec(&out));
                } else if mode == "reset" {
                    assert_eq!(
                        vec(&out),
                        first.take().unwrap(),
                        "{profile}: full/reset replay"
                    );
                }
                start += count;
            }
            assert_eq!(start, tokens);
        }
        println!(
            "attention_profile={profile} budget={budget} visible={} {}",
            n(detail, "visible_last"),
            detail
        );
    }
    let mut failures = 0;
    for (stage, data) in stats {
        failures += data.failures;
        println!(
            "{stage} values={} max_abs={:.8e} max_ulp={} violations={} first={:?}",
            data.values, data.max_abs, data.max_ulp, data.failures, data.first
        );
    }
    assert_eq!(failures, 0, "released attention tolerance violations");
    Ok(())
}
