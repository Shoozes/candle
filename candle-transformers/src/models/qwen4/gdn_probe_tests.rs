use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;

const MIB: u64 = 1024 * 1024;
const FP32_ABS: f32 = 2e-6;
const FP32_REL: f32 = 1e-5;
const BF16_ABS: f32 = 2e-4;
const BF16_ULP: u16 = 2;

fn admitted_tensors(
    root: &Path,
    name: &str,
    expected: &Value,
    limit: u64,
) -> HashMap<String, Tensor> {
    let file = std::fs::File::open(root.join(name)).unwrap();
    let mut raw = Vec::new();
    file.take(limit + 1).read_to_end(&mut raw).unwrap();
    assert!(raw.len() as u64 <= limit, "{name}: file exceeds byte limit");
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        expected.as_str().unwrap(),
        "{name}"
    );
    candle::safetensors::load_buffer(&raw, &Device::Cpu).unwrap()
}

#[derive(Default)]
struct ErrorStats {
    values: usize,
    max_absolute: f32,
    max_bf16_ulp: u16,
    violations: usize,
    first_failure: Option<(String, usize, f32, f32)>,
}

impl ErrorStats {
    fn compare(&mut self, path: &str, actual: &Tensor, expected: &Tensor) {
        assert_eq!(actual.dims(), expected.dims(), "{path} shape");
        assert_eq!(actual.dtype(), expected.dtype(), "{path} dtype");
        let actual_values = contents(actual);
        let expected_values = contents(expected);
        for (i, (&a, &b)) in actual_values.iter().zip(&expected_values).enumerate() {
            self.values += 1;
            if !a.is_finite() || !b.is_finite() {
                self.violations += 1;
                self.first_failure
                    .get_or_insert_with(|| (path.to_owned(), i, a, b));
                continue;
            }
            let difference = (a - b).abs();
            self.max_absolute = self.max_absolute.max(difference);
            let accepted = if actual.dtype() == DType::BF16 {
                let ulps = ordered_bf16(a).abs_diff(ordered_bf16(b));
                self.max_bf16_ulp = self.max_bf16_ulp.max(ulps);
                difference <= BF16_ABS || ulps <= BF16_ULP
            } else {
                assert_eq!(actual.dtype(), DType::F32);
                difference <= FP32_ABS + FP32_REL * b.abs()
            };
            if !accepted {
                self.violations += 1;
                self.first_failure
                    .get_or_insert_with(|| (path.to_owned(), i, a, b));
            }
        }
    }
}

fn ordered_bf16(value: f32) -> u16 {
    let bits = bf16::from_f32(value).to_bits();
    if bits & 0x8000 == 0 {
        0x8000 | bits
    } else {
        !bits
    }
}

#[test]
#[ignore = "requires Qwen4 layer-0 prepared weights and pinned reference trace"]
fn qwen4_gdn_layer0_probe() {
    let root = std::path::PathBuf::from(std::env::var_os("CANDLE_QWEN4_GDN_PROBE").unwrap());
    let metadata_path = root.join("reference.json");
    let mut meta = String::new();
    std::fs::File::open(metadata_path)
        .unwrap()
        .take(64 * 1024 + 1)
        .read_to_string(&mut meta)
        .unwrap();
    assert!(meta.len() <= 64 * 1024);
    let meta: Value = serde_json::from_str(&meta).unwrap();
    let lock: Value =
        serde_json::from_str(include_str!("../../../../docs/qwen4/sources.lock.json")).unwrap();
    assert_eq!(meta["revision"], lock["model_revision"]);
    assert_eq!(
        meta["model_source_sha256"],
        lock["artifacts"]["reference/modeling_qwen4_moe.py"]["sha256"]
    );
    let profile = meta["profile"].as_str().unwrap();
    assert!(matches!(profile, "released-layer0" | "synthetic-control"));
    let c = &meta["probe_config"];
    assert_eq!(c["output_gate_type"], "sigmoid");
    let config = Config {
        hidden: number(&c["hidden_size"]),
        key_heads: number(&c["linear_num_key_heads"]),
        value_heads: number(&c["linear_num_value_heads"]),
        key_width: number(&c["linear_key_head_dim"]),
        value_width: number(&c["linear_value_head_dim"]),
        conv_kernel: number(&c["linear_conv_kernel_dim"]),
        rms_epsilon: c["rms_norm_eps"].as_f64().unwrap() as f32,
        output_gate: OutputGate::Sigmoid,
    };
    let mut weights = admitted_tensors(
        &root,
        "layer0.safetensors",
        &meta["weight_sha256"],
        66 * MIB,
    );
    let mut remove = |name: &str| {
        weights
            .remove(name)
            .unwrap_or_else(|| panic!("Missing {name}"))
    };
    let layer = Layer::new(
        config,
        Weights {
            qkv: remove("in_proj_qkv.weight"),
            z: remove("in_proj_z.weight"),
            beta: remove("in_proj_b.weight"),
            alpha: remove("in_proj_a.weight"),
            conv: remove("conv1d.weight"),
            a_log: remove("A_log"),
            dt_bias: remove("dt_bias"),
            norm: remove("norm.weight"),
            out: remove("out_proj.weight"),
        },
    )
    .unwrap();
    assert!(weights.is_empty());
    let traces = admitted_tensors(&root, "trace.safetensors", &meta["trace_sha256"], 32 * MIB);
    assert_eq!(traces.len(), 31);
    let input = traces.get("input").unwrap();
    assert_eq!(input.dims(), &[5, config.hidden]);
    let deterministic = (0..5 * config.hidden)
        .map(|i| ((i % 251) as f32 - 125.0) / 128.0)
        .collect::<Vec<_>>();
    assert_eq!(contents(input), deterministic);
    let mut state = layer.start().unwrap();
    let mut first = None;
    let mut errors = BTreeMap::<&str, ErrorStats>::new();
    for (mode, chunks) in [
        ("full", &[5][..]),
        ("cached", &[3, 1, 1][..]),
        ("reset", &[5][..]),
    ] {
        state.reset().unwrap();
        assert!(contents(&state.conv)
            .iter()
            .chain(&contents(&state.recurrent))
            .all(|&v| v == 0.));
        let mut offset = 0;
        for (step, &size) in chunks.iter().enumerate() {
            let mut observed = 0;
            let mut check = |name: &'static str, tensor: &Tensor| {
                let path = format!("{mode}.{step}.{name}");
                let expected = traces
                    .get(&path)
                    .unwrap_or_else(|| panic!("Missing trace {path}"));
                errors
                    .entry(name)
                    .or_default()
                    .compare(&path, tensor, expected);
            };
            let output = state
                .forward_with(&input.narrow(0, offset, size).unwrap(), |name, tensor| {
                    if matches!(name, "query_f32" | "key_f32" | "log_decay") {
                        check(name, tensor);
                        observed += 1;
                    }
                })
                .unwrap();
            assert_eq!(observed, 3);
            check("output", &output);
            check("conv_state", &state.conv);
            check("recurrent_state", &state.recurrent);
            if mode == "full" {
                first = Some(contents(&output));
            } else if mode == "reset" {
                assert_eq!(
                    contents(&output),
                    first.take().unwrap(),
                    "Candle reset output"
                );
            }
            offset += size;
        }
        assert_eq!(offset, 5);
    }
    println!(
        "Qwen4 GDN probe profile={profile} weight_sha256={} trace_sha256={}",
        meta["weight_sha256"], meta["trace_sha256"]
    );
    let mut failures = 0;
    for (name, result) in errors {
        failures += result.violations;
        println!(
            "{name} values={} max_absolute={:.7e} max_bf16_ulp={} violations={} first_failure={:?}",
            result.values,
            result.max_absolute,
            result.max_bf16_ulp,
            result.violations,
            result.first_failure
        );
    }
    assert_eq!(failures, 0, "Qwen4 GDN tolerance violations");
}
