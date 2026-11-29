use super::admission::{AdmissionLimits, Artifact};
use super::cpu::CpuModel;
use candle::{bail, Result};
use serde::Deserialize;
use std::path::Path;

const MODEL_BYTES: u64 = 17_743_780_512;
const MODEL_SHA256: &str = "770b1b9c876ef68c8feb267156598fe185a6fb413d132eb2c459715dd99dc63c";
const CONTEXT: usize = 128;
const STATE_BYTES: usize = 256 * 1024 * 1024;
const MAX_LOGPROB_ERROR: f64 = 0.05;

#[derive(Deserialize)]
struct Reference {
    model_sha256: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    prompt_tokens: Vec<u32>,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    selected: u32,
    top: Vec<(u32, f64)>,
}

fn required_env(name: &str) -> Result<String> {
    std::env::var(name).map_err(|error| candle::Error::Msg(format!("set {name}: {error}")))
}

fn load_inputs() -> Result<(Artifact, Reference)> {
    let model_path = required_env("QWEN38_27B_GGUF")?;
    let reference_path = required_env("QWEN38_27B_REFERENCE")?;
    if std::fs::metadata(&reference_path)?.len() > 64 * 1024 {
        bail!("Qwen3.8 parity reference exceeds 64 KiB")
    }
    let reference: Reference = serde_json::from_slice(&std::fs::read(reference_path)?)
        .map_err(|error| candle::Error::Msg(format!("Qwen3.8 reference JSON: {error}")))?;
    if reference.model_sha256 != MODEL_SHA256 || reference.cases.len() != 2 {
        bail!("Qwen3.8 parity reference identity or case count differs")
    }
    for case in &reference.cases {
        if case.prompt_tokens.len() < 4
            || case.steps.len() != 3
            || case.prompt_tokens.len() + case.steps.len() > CONTEXT
            || case.steps.iter().any(|step| {
                step.top.len() != 10
                    || step
                        .top
                        .first()
                        .is_none_or(|&(token, _)| token != step.selected)
            })
        {
            bail!("Qwen3.8 parity reference requires a bounded prompt and three top-ten steps")
        }
    }
    if std::fs::metadata(&model_path)?.len() != MODEL_BYTES {
        bail!("Qwen3.8 checkpoint length differs")
    }
    let artifact = Artifact::open(
        Path::new(&model_path),
        MODEL_SHA256,
        AdmissionLimits {
            max_file_bytes: MODEL_BYTES,
            max_header_bytes: 12 * 1024 * 1024,
            max_tensors: 1_000,
            max_metadata: 128,
            max_string_bytes: 1_000_000,
            max_array_elements: 1_000_000,
            max_layers: 64,
            max_tensor_bytes: 1_100_000_000,
            max_total_tensor_bytes: MODEL_BYTES,
        },
    )?;
    Ok((artifact, reference))
}

fn check_step(logits: &[f32], expected: &Step) -> Result<(usize, f64)> {
    if logits.iter().any(|value| !value.is_finite()) {
        bail!("Qwen3.8 produced a non-finite logit")
    }
    let (greedy, &maximum) = logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
        .ok_or_else(|| candle::Error::Msg("Qwen3.8 emitted no logits".into()))?;
    let denominator = logits
        .iter()
        .map(|&logit| (f64::from(logit) - f64::from(maximum)).exp())
        .sum::<f64>()
        .ln();
    let mut max_error = 0.0_f64;
    for &(token, reference_score) in &expected.top {
        let logit = logits.get(token as usize).ok_or_else(|| {
            candle::Error::Msg(format!(
                "Qwen3.8 reference token {token} outside vocabulary"
            ))
        })?;
        let actual_score = f64::from(*logit) - f64::from(maximum) - denominator;
        max_error = max_error.max((actual_score - reference_score).abs());
    }
    Ok((greedy, max_error))
}

fn run_cases<M>(
    model: &mut M,
    reference: &Reference,
    prefill: impl Fn(&mut M, &[u32]) -> Result<Vec<f32>>,
    decode: impl Fn(&mut M, u32) -> Result<Vec<f32>>,
    reset: impl Fn(&mut M),
) -> Result<()> {
    let mut matched = true;
    for (case_index, case) in reference.cases.iter().enumerate() {
        reset(model);
        let first = prefill(model, &case.prompt_tokens)?;
        let mut logits = first.clone();
        for (step_index, expected) in case.steps.iter().enumerate() {
            let (greedy, max_error) = check_step(&logits, expected)?;
            println!(
                "case={case_index} prompt_tokens={} step={step_index} expected={} greedy={greedy} max_abs_logprob_error={max_error:.9}",
                case.prompt_tokens.len(), expected.selected,
            );
            matched &= greedy == expected.selected as usize && max_error <= MAX_LOGPROB_ERROR;
            if step_index + 1 < case.steps.len() {
                logits = decode(model, expected.selected)?;
            }
        }
        reset(model);
        decode(model, 10)?;
        reset(model);
        let replay_matches = prefill(model, &case.prompt_tokens)? == first;
        println!("case={case_index} reset_exact={replay_matches}");
        matched &= replay_matches;
    }
    if !matched {
        bail!("Qwen3.8 parity or reset failed (logprob tolerance {MAX_LOGPROB_ERROR})")
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned 27B Q4_K_M GGUF, CPU llama.cpp reference, and bounded job"]
fn cpu_q4_k_m_text_parity() -> Result<()> {
    let (mut artifact, reference) = load_inputs()?;
    let mut model = CpuModel::load(&mut artifact, CONTEXT, STATE_BYTES)?;
    run_cases(
        &mut model,
        &reference,
        CpuModel::prefill,
        CpuModel::decode,
        CpuModel::reset,
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the pinned 27B Q4_K_M GGUF, passing CPU reference, CUDA, and bounded job"]
fn hybrid_cuda_q4_k_m_text_parity() -> Result<()> {
    use super::cpu::HybridGpuModel;

    let (mut artifact, reference) = load_inputs()?;
    let device = candle::Device::new_cuda(0)?;
    let mut model = HybridGpuModel::load(&mut artifact, CONTEXT, STATE_BYTES, &device)?;
    run_cases(
        &mut model,
        &reference,
        HybridGpuModel::prefill,
        HybridGpuModel::decode,
        HybridGpuModel::reset,
    )?;
    device.synchronize()
}
