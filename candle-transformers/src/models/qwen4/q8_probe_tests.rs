use super::*;
use crate::models::qwen4::layer_math::{linear, silu};
use candle::quantized::with_native_q8_0;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};

const MIB: u64 = 1024 * 1024;
const GATE: &str = "shared_expert.gate_proj.weight";
const UP: &str = "shared_expert.up_proj.weight";
const SOURCE_DOWN: &str = "shared_expert.down_proj.weight";
const SOURCE_ROUTER: &str = "gate.weight";

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn verified(path: &Path, limit: u64, expected: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    assert!(
        bytes.len() as u64 <= limit,
        "oversized packet member {path:?}"
    );
    assert_eq!(sha(&bytes), expected, "packet member {path:?}");
    Ok(bytes)
}

fn bf16_oracle(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims());
    let actual = actual
        .to_dtype(DType::BF16)?
        .flatten_all()?
        .to_vec1::<bf16>()?;
    let expected = expected.flatten_all()?.to_vec1::<bf16>()?;
    for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        let absolute = (a.to_f32() - b.to_f32()).abs();
        let ulp = a.to_bits().abs_diff(b.to_bits());
        assert!(
            a.is_finite() && b.is_finite() && (absolute <= 2e-4 || ulp <= 2),
            "released shared BF16 oracle differs at {i}: {a:?} vs {b:?}"
        );
    }
    Ok(())
}

fn compare(label: &str, actual: &Tensor, expected: &Tensor, require_parity: bool) -> Result<()> {
    assert_eq!(actual.dims(), expected.dims(), "{label}");
    let a = actual.flatten_all()?.to_vec1::<f32>()?;
    let b = expected.flatten_all()?.to_vec1::<f32>()?;
    let (mut largest, mut sum, mut reference) = (0f64, 0f64, 0f64);
    let mut failures = 0;
    for (&a, &b) in a.iter().zip(&b) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output");
        let difference = (f64::from(a) - f64::from(b)).abs();
        largest = largest.max(difference);
        sum += difference * difference;
        reference += f64::from(b).powi(2);
        if require_parity && difference > 2e-6 + 1e-5 * f64::from(b).abs() {
            failures += 1;
        }
    }
    assert!(reference > 0.);
    let grade = if require_parity {
        format!("violations={failures}")
    } else {
        "measurement=only".to_owned()
    };
    println!(
        "{label} count={} max_abs={largest:.9e} rmse={:.9e} relative_l2={:.9e} {grade}",
        a.len(),
        (sum / a.len() as f64).sqrt(),
        (sum / reference).sqrt()
    );
    assert_eq!(failures, 0, "{label}");
    Ok(())
}

#[test]
#[ignore = "requires the authenticated released layer-39 MoE CPU packet and a fresh replay directory"]
fn qwen4_q8_replays_released_layer39_shared_down() -> Result<()> {
    let packet =
        PathBuf::from(std::env::var_os("CANDLE_QWEN4_MOE_PROBE").expect("missing MoE packet path"));
    let output = PathBuf::from(
        std::env::var_os("CANDLE_QWEN4_Q8_REPLAY").expect("missing replay directory"),
    );
    let manifest = verified(
        &packet.join("probe.json"),
        128 * 1024,
        "17dbdaf38bc4926cdf6113e9e886e077066378aa26d8c2d02250493df0a2d83e",
    )?;
    let meta: Value = serde_json::from_slice(&manifest).unwrap();
    assert_eq!(meta["layer"], 39);
    let lock = include_bytes!("../../../../docs/qwen4/sources.lock.json");
    assert_eq!(meta["source_lock_sha256"], sha(lock));
    println!(
        "source revision={} metadata_sha256={} weights_sha256={} trace_sha256={}",
        meta["revision"],
        sha(&manifest),
        meta["weight_sha256"],
        meta["trace_sha256"]
    );
    let (router, down, gate, up) = {
        let bytes = verified(
            &packet.join("weights.safetensors"),
            300 * MIB,
            meta["weight_sha256"].as_str().unwrap(),
        )?;
        let source = safetensors::SliceSafetensors::new(&bytes)?;
        let load = |name: &str| -> Result<Tensor> {
            let entry = &meta["source_ranges"][name];
            assert_eq!(
                sha(source.get(name)?.data()),
                entry["sha256"].as_str().unwrap(),
                "{name}"
            );
            let t = source.load(name, &Device::Cpu)?;
            assert_eq!(t.dtype(), DType::BF16, "{name}");
            assert_eq!(
                t.dims(),
                serde_json::from_value::<Vec<usize>>(entry["shape"].clone()).unwrap()
            );
            println!(
                "source_range {name} sha256={} shape={:?}",
                entry["sha256"],
                t.dims()
            );
            Ok(t)
        };
        (
            load(SOURCE_ROUTER)?,
            load(SOURCE_DOWN)?,
            load(GATE)?,
            load(UP)?,
        )
    };
    let trace = verified(
        &packet.join("trace.safetensors"),
        8 * MIB,
        meta["trace_sha256"].as_str().unwrap(),
    )?;
    let trace = safetensors::SliceSafetensors::new(&trace)?;
    let tokens = trace.load("input", &Device::Cpu)?;
    let (hidden, width) = down.dims2()?;
    let constants_pin =
        include_bytes!("../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json");
    assert_eq!(
        sha(constants_pin),
        "e90a846495a185a749a239dd6653a9b89599a448375330afe019cb22886c3544"
    );
    let constants = constants();
    let spec = SliceSpec {
        layer: 39,
        ple_layer: 1,
        hidden,
        shared_width: width,
        experts: router.dim(0)?,
        multipliers: &constants[0],
        head_offsets: &constants[1],
        head_vocab_sizes: &constants[2],
    };

    fs::create_dir(&output)?;
    let mut retained = HashMap::from([(ROUTER.to_string(), router.clone())]);
    for (field, value) in FIELDS.into_iter().zip(&constants) {
        retained.insert(
            format!("{PLE}{field}"),
            Tensor::new(value.as_slice(), &Device::Cpu)?,
        );
    }
    let retained_path = output.join("retained.safetensors");
    safetensors::save(&retained, &retained_path)?;
    let weight = QTensor::quantize(&down, GgmlDType::Q8_0)?;
    let path = output.join("shared-down.gguf");
    {
        let mut handle = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        gguf_file::write(&mut handle, &[], &[(DOWN, &weight)])?;
    }
    let sidecar = fs::read(&retained_path)?;
    let slice = CpuSlice::load(&mut File::open(&path)?, &sidecar, &spec)?;
    let raw = slice.packed_down().data()?;
    assert_eq!(raw.as_ref(), weight.data()?.as_ref());
    assert_eq!(
        slice.packed_down().storage_size_in_bytes(),
        hidden * (width / 32) * 34
    );
    assert_eq!(
        slice.router.flatten_all()?.to_vec1::<bf16>()?,
        router.flatten_all()?.to_vec1::<bf16>()?
    );
    println!(
        "reopened packed_bytes={} packed_sha256={} retained_sha256={}",
        raw.len(),
        sha(&raw),
        sha(&sidecar)
    );

    // Reconstruct the dense reference from the recovered signed codes and little-endian scales.
    let dense: Vec<f32> = raw
        .chunks_exact(34)
        .flat_map(|block| {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            block[2..].iter().map(move |&q| f32::from(q as i8) * scale)
        })
        .collect();
    assert_eq!(
        dense,
        slice
            .packed_down()
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?
    );
    let dense = Tensor::from_vec(dense, (hidden, width), &Device::Cpu)?.t()?;
    let original = down.to_dtype(DType::F32)?.t()?;
    let gate = gate.to_dtype(DType::F32)?.t()?;
    let up = up.to_dtype(DType::F32)?.t()?;
    for (name, input) in [
        ("prefill", tokens.clone()),
        ("decode", tokens.narrow(0, 4, 1)?),
    ] {
        let x = silu(&linear(&input, &gate)?)?
            .mul(&linear(&input, &up)?)?
            .to_dtype(DType::F32)?;
        let bf16 = x.matmul(&original)?;
        bf16_oracle(&bf16, &trace.load(&format!("{name}.shared"), &Device::Cpu)?)?;
        let values = x.flatten_all()?.to_vec1::<f32>()?;
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (packed, dispatch) = with_native_q8_0(|| slice.project_down(&x));
        assert_eq!(dispatch.cpu_matmuls, 1);
        assert_eq!(
            dispatch,
            candle::quantized::NativeQ8Execution {
                cpu_matmuls: 1,
                ..Default::default()
            }
        );
        println!(
            "{name} activation_sha256={} native_cpu_matmuls={}",
            sha(&bytes),
            dispatch.cpu_matmuls
        );
        let packed = packed?;
        let dequantized = x.matmul(&dense)?;
        compare(
            &format!("{name}.packed_vs_dequantized"),
            &packed,
            &dequantized,
            true,
        )?;
        compare(&format!("{name}.packed_vs_bf16"), &packed, &bf16, false)?;
    }
    Ok(())
}
