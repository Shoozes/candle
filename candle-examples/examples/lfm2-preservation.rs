//! Deterministic CPU F32 traces for a local LFM2 preservation case.

use anyhow::{bail, ensure, Context, Result};
use candle::quantized::{gguf_file, with_native_q8_0, GgmlDType, QStorage, QTensor};
use candle::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{lfm2, quantized_lfm2};
use clap::Parser;
use quantized_lfm2::{Lfm2EmbeddingLoadMode, Lfm2EmbeddingStorage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    fs::File,
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
    time::Instant,
};

const W3_BYTES: usize = 573_440;
const W3_SHA256: &str = "04f1f3ec2b0d109b01b79624337c5f6c5631feb26bdd372798229988c2b425d2";

#[derive(Parser)]
struct Args {
    #[arg(long, required_unless_present = "study", conflicts_with = "study")]
    case: Option<PathBuf>,
    #[arg(long)]
    study: Option<PathBuf>,
    #[arg(long, requires = "gguf")]
    embedding_mode: Option<Lfm2EmbeddingLoadMode>,
    /// Require packed Q8_0 weights with F32 activations on every GGUF linear.
    #[arg(long, requires = "gguf")]
    native_q8: bool,
    #[arg(
        long,
        requires = "config",
        conflicts_with = "gguf",
        required_unless_present = "gguf"
    )]
    weights: Option<PathBuf>,
    #[arg(long, requires = "weights")]
    config: Option<PathBuf>,
    #[arg(long)]
    gguf: Option<PathBuf>,
    /// Replace the first up projection with the exact experimental 230M PTQ1_0 payload.
    #[arg(long, requires_all = ["config", "weights"], conflicts_with = "gguf")]
    ptq1_first_w3: Option<PathBuf>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Case {
    prompt_ids: Vec<u32>,
    eos_id: u32,
    context: usize,
    max_new_tokens: usize,
}

impl Case {
    fn validate(&self, vocab: usize, model_context: usize) -> Result<()> {
        ensure!(!self.prompt_ids.is_empty(), "prompt IDs are empty");
        ensure!(
            self.context <= model_context && self.context <= 512 && self.max_new_tokens <= 32,
            "trace exceeds the model context or the bounded trace limits"
        );
        ensure!(
            self.prompt_ids.len() <= self.context.saturating_sub(self.max_new_tokens)
                && self.max_new_tokens <= self.context,
            "prompt and output budget exceed the selected context"
        );
        ensure!(
            self.prompt_ids
                .iter()
                .chain([&self.eos_id])
                .all(|&id| (id as usize) < vocab),
            "prompt or EOS ID is outside the model vocabulary"
        );
        Ok(())
    }
}

#[derive(Debug, PartialEq, Serialize)]
struct Step {
    top_id: u32,
    logits: Vec<f32>,
}

fn top_id(logits: &[f32], vocab: usize) -> Result<u32> {
    ensure!(
        logits.len() == vocab && vocab > 0,
        "unexpected logit row width"
    );
    let mut top = 0;
    for (id, &value) in logits.iter().enumerate() {
        ensure!(value.is_finite(), "nonfinite logit at vocabulary ID {id}");
        if value > logits[top] {
            top = id;
        }
    }
    Ok(u32::try_from(top)?)
}

fn greedy(
    case: &Case,
    vocab: usize,
    mut forward: impl FnMut(&[u32], usize) -> Result<Vec<f32>>,
) -> Result<Vec<Step>> {
    let mut steps: Vec<Step> = Vec::with_capacity(case.max_new_tokens);
    let mut position = 0;
    for _ in 0..case.max_new_tokens {
        let input = steps.last().map_or(case.prompt_ids.as_slice(), |step| {
            std::slice::from_ref(&step.top_id)
        });
        let logits = forward(input, position)?;
        position += input.len();
        let top_id = top_id(&logits, vocab)?;
        steps.push(Step { top_id, logits });
        if top_id == case.eos_id {
            break;
        }
    }
    Ok(steps)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    context: usize,
    eos_id: u32,
    max_new_tokens: usize,
    cases: Vec<StudyInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StudyInput {
    id: String,
    prompt_ids: Vec<u32>,
    target_ids: Vec<u32>,
}

#[derive(Serialize)]
struct StudyResult {
    id: String,
    generated_ids: Vec<u32>,
    forced_top_ids: Vec<u32>,
    target_nll: Vec<f64>,
    prompt_tokens: usize,
    prefill_seconds: f64,
    decode_seconds: f64,
}

fn target_nll(logits: &[f32], top: u32, target: u32) -> f64 {
    let maximum = f64::from(logits[top as usize]);
    let sum: f64 = logits.iter().map(|&v| (f64::from(v) - maximum).exp()).sum();
    maximum - f64::from(logits[target as usize]) + sum.ln()
}

fn run_study(study: Study, engine: &mut Engine) -> Result<Vec<StudyResult>> {
    ensure!(
        !study.cases.is_empty() && study.cases.len() <= 32,
        "expected 1–32 study cases"
    );
    ensure!(
        study.max_new_tokens > 0,
        "study requires a positive output budget"
    );
    let vocab = engine.vocab();
    let mut results = Vec::with_capacity(study.cases.len());
    for input in study.cases {
        let case = Case {
            prompt_ids: input.prompt_ids,
            eos_id: study.eos_id,
            context: study.context,
            max_new_tokens: study.max_new_tokens,
        };
        engine.validate(&case)?;
        ensure!(
            !input.target_ids.is_empty()
                && input.target_ids.len() <= case.max_new_tokens
                && input.target_ids.iter().all(|&id| (id as usize) < vocab),
            "invalid target IDs for {}",
            input.id
        );
        engine.clear();
        let mut prefill_seconds = 0.;
        let mut decode_seconds = 0.;
        let steps = greedy(&case, vocab, |ids, pos| {
            let start = Instant::now();
            let logits = engine.forward(ids, pos)?;
            if pos == 0 {
                prefill_seconds = start.elapsed().as_secs_f64();
            } else {
                decode_seconds += start.elapsed().as_secs_f64();
            }
            Ok(logits)
        })?;

        engine.clear();
        let mut logits = engine.forward(&case.prompt_ids, 0)?;
        ensure!(
            steps[0].logits == logits,
            "prefill changed after reset for {}",
            input.id
        );
        let mut forced_top_ids = Vec::with_capacity(input.target_ids.len());
        let mut losses = Vec::with_capacity(input.target_ids.len());
        for (i, &target) in input.target_ids.iter().enumerate() {
            let top = top_id(&logits, vocab)?;
            forced_top_ids.push(top);
            losses.push(target_nll(&logits, top, target));
            if i + 1 < input.target_ids.len() {
                logits = engine.forward(&[target], case.prompt_ids.len() + i)?;
            }
        }
        results.push(StudyResult {
            id: input.id,
            generated_ids: steps.into_iter().map(|step| step.top_id).collect(),
            forced_top_ids,
            target_nll: losses,
            prompt_tokens: case.prompt_ids.len(),
            prefill_seconds,
            decode_seconds,
        });
    }
    Ok(results)
}

fn reset_replay(mut run: impl FnMut() -> Result<Vec<Step>>) -> Result<Vec<Step>> {
    let first = run()?;
    ensure!(first == run()?, "cached trace changed after reset");
    Ok(first)
}

enum Engine {
    Dense(Box<(lfm2::Model, lfm2::Cache)>, usize),
    Gguf(
        Box<quantized_lfm2::ModelWeights>,
        Option<u32>,
        Option<usize>,
    ),
}

impl Engine {
    fn vocab(&self) -> usize {
        match self {
            Self::Dense(_, vocab) => *vocab,
            Self::Gguf(model, ..) => model.vocab_size(),
        }
    }

    fn validate(&self, case: &Case) -> Result<()> {
        if let Self::Gguf(model, eos, _) = self {
            case.validate(model.vocab_size(), model.metadata().context_length)?;
            ensure!(
                eos.is_none_or(|eos| eos == case.eos_id),
                "case EOS differs from GGUF metadata"
            );
        } else {
            case.validate(self.vocab(), case.context)?;
        }
        Ok(())
    }

    fn clear(&mut self) {
        match self {
            Self::Dense(dense, _) => dense.1.clear(),
            Self::Gguf(model, ..) => model.clear_cache(),
        }
    }

    fn forward(&mut self, ids: &[u32], pos: usize) -> Result<Vec<f32>> {
        let input = Tensor::new(ids, &Device::Cpu)?.unsqueeze(0)?;
        let logits = match self {
            Self::Dense(dense, _) => dense.0.forward(&input, pos, &mut dense.1)?,
            Self::Gguf(model, _, Some(expected)) => {
                let (result, execution) = with_native_q8_0(|| model.forward(&input, pos));
                let logits = result?;
                ensure!(
                    execution.cpu_matmuls == *expected as u64,
                    "unexpected packed Q8 CPU matmul count"
                );
                logits
            }
            Self::Gguf(model, _, None) => model.forward(&input, pos)?,
        };
        Ok(logits.flatten_all()?.to_vec1()?)
    }

    fn embedding_storage(&self) -> Result<Option<Lfm2EmbeddingStorage>> {
        match self {
            Self::Dense(..) => Ok(None),
            Self::Gguf(model, ..) => Ok(Some(model.embedding_storage()?)),
        }
    }
}

fn verify_file(path: &Path, size: u64, expected: &str) -> Result<()> {
    let file = File::open(path)?;
    ensure!(
        file.metadata()?.len() == size,
        "wrong pinned file size for {}",
        path.display()
    );
    let mut digest = Sha256::new();
    let bytes = io::copy(&mut file.take(size + 1), &mut digest)?;
    ensure!(
        bytes == size && format!("{:x}", digest.finalize()) == expected,
        "wrong pinned SHA-256 for {}",
        path.display()
    );
    Ok(())
}

fn pinned_w3(path: &Path, device: &Device) -> Result<QTensor> {
    let mut data = Vec::with_capacity(W3_BYTES + 1);
    File::open(path)?
        .take((W3_BYTES + 1) as u64)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() == W3_BYTES && format!("{:x}", Sha256::digest(&data)) == W3_SHA256,
        "wrong byte count or SHA-256 for the pinned 230M w3 payload"
    );
    let storage = QStorage::from_data(Cow::Owned(data), device, GgmlDType::PTQ1_0)?;
    Ok(QTensor::new(storage, (2560, 1024))?)
}

fn load(args: Args, context: usize, eos: u32) -> Result<(&'static str, Engine)> {
    let device = &Device::Cpu;
    Ok(match (args.config, args.weights, args.gguf) {
        (Some(config), Some(weights), None) => {
            let packed_w3 = if let Some(path) = args.ptq1_first_w3 {
                let packed = pinned_w3(&path, device)?;
                verify_file(
                    &config,
                    1568,
                    "f7d0bcc454b7a30fa471b1e7b9e359e11fb25b56f5b4ffd59bb18248e3c2ea3d",
                )?;
                verify_file(
                    &weights,
                    459_401_112,
                    "f630da86651136c9aee893b04b7542007e90fdd718355358e57e7ecc31517cfd",
                )?;
                Some(packed)
            } else {
                None
            };
            let mut cfg: lfm2::Lfm2Config =
                serde_json::from_reader(BufReader::new(File::open(config)?))?;
            ensure!(
                context <= cfg.max_position_embeddings,
                "selected context exceeds the dense limit"
            );
            ensure!(
                cfg.eos_token_id.is_none_or(|id| id == eos),
                "case EOS differs from dense config"
            );
            cfg.max_position_embeddings = context;
            let cfg = cfg.try_into_config(false)?;
            let vb =
                unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, device)? };
            let (mode, model) = match packed_w3 {
                Some(packed) => (
                    "safetensors-ptq1-w3",
                    lfm2::Model::new_with_cpu_ptq1_first_w3(&cfg, vb, packed)?,
                ),
                None => ("safetensors", lfm2::Model::new(&cfg, vb)?),
            };
            let cache = lfm2::Cache::new(true, DType::F32, &cfg, device)?;
            (
                mode,
                Engine::Dense(Box::new((model, cache)), cfg.vocab_size),
            )
        }
        (None, None, Some(gguf)) => {
            let mut file = BufReader::new(File::open(gguf)?);
            let content = gguf_file::Content::read(&mut file).context("read LFM2 GGUF header")?;
            let eos = content
                .metadata
                .get("tokenizer.ggml.eos_token_id")
                .map(gguf_file::Value::to_u32)
                .transpose()?;
            let model = quantized_lfm2::ModelWeights::from_gguf_with_embedding_mode(
                content,
                &mut file,
                device,
                args.embedding_mode.unwrap_or_default(),
            )?;
            let linears = args
                .native_q8
                .then(|| model.require_native_q8_linears())
                .transpose()?;
            ("gguf", Engine::Gguf(Box::new(model), eos, linears))
        }
        _ => bail!("select local safetensors with config or a local GGUF"),
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (path, is_study) = match (&args.case, &args.study) {
        (Some(path), None) => (path, false),
        (None, Some(path)) => (path, true),
        _ => bail!("select a case or a study"),
    };
    let input = BufReader::new(File::open(path)?);
    let start = Instant::now();
    if is_study {
        let study: Study = serde_json::from_reader(input)?;
        ensure!(
            (1..=512).contains(&study.context),
            "study context must be 1–512"
        );
        let (mode, mut engine) = load(args, study.context, study.eos_id)?;
        let load_seconds = start.elapsed().as_secs_f64();
        let storage = engine.embedding_storage()?;
        let results = run_study(study, &mut engine)?;
        println!(
            "{}",
            serde_json::json!({
                "mode": mode, "load_seconds": load_seconds, "embedding_storage": storage, "cases": results
            })
        );
        return Ok(());
    }
    let case: Case = serde_json::from_reader(input)?;
    ensure!(
        (1..=512).contains(&case.context),
        "case context must be 1–512"
    );
    let (mode, mut engine) = load(args, case.context, case.eos_id)?;
    engine.validate(&case)?;
    let vocab = engine.vocab();
    let steps = reset_replay(|| {
        engine.clear();
        greedy(&case, vocab, |ids, pos| engine.forward(ids, pos))
    })?;
    #[derive(Serialize)]
    struct Trace {
        mode: &'static str,
        case: Case,
        reset_exact: bool,
        embedding_storage: Option<Lfm2EmbeddingStorage>,
        steps: Vec<Step>,
    }
    println!(
        "{}",
        serde_json::to_string(&Trace {
            mode,
            case,
            reset_exact: true,
            embedding_storage: engine.embedding_storage()?,
            steps
        })?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumes_prefill_then_single_tokens_and_stops_at_eos() -> Result<()> {
        let case = Case {
            prompt_ids: vec![1, 0],
            eos_id: 2,
            context: 5,
            max_new_tokens: 3,
        };
        case.validate(3, 5)?;
        let mut inputs = Vec::new();
        let steps = greedy(&case, 3, |ids, pos| {
            inputs.push((ids.to_vec(), pos));
            Ok(if pos == 0 {
                vec![1., 1., 0.]
            } else {
                vec![0., 0., 1.]
            })
        })?;
        assert_eq!(inputs, vec![(vec![1, 0], 0), (vec![0], 2)]);
        assert_eq!(
            steps.iter().map(|step| step.top_id).collect::<Vec<_>>(),
            vec![0, 2]
        );
        Ok(())
    }

    #[test]
    fn admits_zero_budget_and_refuses_invalid_context_or_ids() -> Result<()> {
        let mut case = Case {
            prompt_ids: vec![1, 0],
            eos_id: 2,
            context: 2,
            max_new_tokens: 0,
        };
        case.validate(3, 2)?;
        assert!(greedy(&case, 3, |_, _| bail!("zero budget forwarded input"))?.is_empty());
        case.max_new_tokens = 1;
        assert!(case.validate(3, 2).is_err());
        case.max_new_tokens = 0;
        case.eos_id = 3;
        assert!(case.validate(3, 2).is_err());
        Ok(())
    }

    #[test]
    fn rejects_changed_reset_replay() {
        let mut step = 0;
        let result = reset_replay(|| {
            step += 1;
            Ok(vec![Step {
                top_id: 0,
                logits: vec![step as f32],
            }])
        });
        assert!(result.is_err());
    }
}
