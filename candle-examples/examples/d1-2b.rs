//! Local text-only d1-2B calibrated, non-generative decisions.
use anyhow::{anyhow, bail, Context, Result};
use candle::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{
    lfm2_d1::option_probabilities_with_temperature,
    lfm3::{Config, DecisionLayout, Model},
};
use candle_vlm::lfm2_d1::{D1Limits, D1PolicyV1, DecisionRequest, Question, State};
use clap::Parser;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;

const REVISION: &str = "8d1a2371d74692795ed438fef5c425f2978c80f0";
const WEIGHTS_SHA256: &str = "b5e573687315e82ea80f4f7dd8d76b5cec3b6ee97e3509fd0493cfebb203719f";
const MAX_REQUEST_BYTES: usize = 256 * 1024;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 4096)]
    context: usize,
    #[arg(long)]
    cuda: Option<usize>,
    /// Opt in to BF16 weights and execution on CUDA. F32 remains the default.
    #[arg(long, requires = "cuda")]
    bf16: bool,
    #[arg(long)]
    verify_reset: bool,
}

#[derive(Deserialize)]
struct ArtifactConfig {
    model_type: String,
    d1_attention: String,
    d1_codes: usize,
    d1_set_size: usize,
    text_config: Config,
}

#[derive(Deserialize)]
struct Calibration {
    default: f64,
    temperatures: std::collections::HashMap<String, f64>,
}

fn verified_bytes(directory: &Path, name: &str, expected: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(directory.join(name)).with_context(|| format!("read d1 {name}"))?;
    if format!("{:x}", Sha256::digest(&bytes)) != expected {
        bail!("d1 {name} SHA-256 differs from {REVISION}")
    }
    Ok(bytes)
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, false)
        .map_err(|error| anyhow!("d1 tokenize: {error}"))?
        .get_ids()
        .to_vec())
}

/// Publisher plain-text escaping breaks special tokens with a zero-width space.
fn plain(tokenizer: &Tokenizer, text: &str) -> String {
    let mut special: Vec<_> = tokenizer
        .get_added_tokens_decoder()
        .into_values()
        .filter(|token| {
            token.special
                && token.content.chars().count() > 1
                && !token.content.contains('\u{200b}')
        })
        .map(|token| token.content)
        .collect();
    special.sort_by_key(|value| std::cmp::Reverse(value.len()));
    let mut out = text.to_owned();
    loop {
        let mut changed = false;
        for value in &special {
            if out.contains(value) {
                let at = value.chars().next().map(char::len_utf8).unwrap_or(0);
                let escaped = format!("{}\u{200b}{}", &value[..at], &value[at..]);
                out = out.replace(value, &escaped);
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

struct Prepared {
    ids: Vec<u32>,
    layout: DecisionLayout,
    groups: Vec<Vec<Vec<u32>>>,
}

fn prepare(tokenizer: &Tokenizer, request: &DecisionRequest, context: usize) -> Result<Prepared> {
    let limits = D1Limits {
        max_questions: 16,
        max_options: 26,
        max_prompt_bytes: MAX_REQUEST_BYTES,
        max_context_tokens: Some(context),
        max_images: 0,
    };
    if request.questions.0.is_empty() || request.questions.0.len() > limits.max_questions {
        bail!("d1 text set requires 1..=16 questions")
    }
    let state = match &request.state {
        State::Text(text) => format!("{}\n\n\nQUESTION:\n", plain(tokenizer, text)),
        State::Null => String::new(),
        _ => bail!("d1-2B text lane expects a text or null state"),
    };
    let header = if matches!(request.state, State::Null) {
        ""
    } else {
        "QUESTION:\n"
    };
    let prefix = format!("<|startoftext|><|im_start|>user\n{state}");
    let mut names = HashSet::new();
    let mut ids = Vec::new();
    let mut extents = Vec::new();
    let mut groups = Vec::new();
    let mut state_length = 0;
    for (name, question) in &request.questions.0 {
        if name.trim().is_empty() || !names.insert(name) {
            bail!("d1 question names must be unique and nonempty")
        }
        if let Question::Choice { criteria, .. } = question {
            if criteria.0.len() < 2 {
                bail!("d1 choices need at least two options")
            }
        }
        let question = D1PolicyV1.prepare(tokenizer, question, &limits)?;
        let suffix = format!(
            "{}<|im_end|>\n<|im_start|>assistant\n<think></think>",
            plain(tokenizer, question.question_text())
        );
        let own = if ids.is_empty() {
            let own = encode(tokenizer, &suffix)?;
            let first = encode(tokenizer, &format!("{prefix}{suffix}"))?;
            state_length = first
                .len()
                .checked_sub(own.len())
                .context("d1 initial suffix exceeds first sequence")?;
            ids = first;
            own.len()
        } else {
            let own = encode(tokenizer, &format!("{header}{suffix}"))?;
            let length = own.len();
            ids.extend(own);
            length
        };
        extents.push(own);
        groups.push(question.token_groups().to_vec());
    }
    let layout = DecisionLayout::new(state_length, &extents, context)?;
    Ok(Prepared {
        ids,
        layout,
        groups,
    })
}

fn temperature(question: &Question, calibration: &Calibration) -> f64 {
    let bucket = match question {
        Question::Noul { .. } => "noul".to_owned(),
        Question::Score { criteria, .. } => format!("score:{}", criteria.len()),
        Question::Choice { criteria, .. } => match criteria.0.len() {
            0..=3 => "choice:small".into(),
            4..=8 => "choice:mid".into(),
            _ => "choice:large".into(),
        },
    };
    calibration
        .temperatures
        .get(&bucket)
        .copied()
        .unwrap_or(calibration.default)
}

fn decide(
    model: &Model,
    tokenizer: &Tokenizer,
    calibration: &Calibration,
    request: &DecisionRequest,
    context: usize,
    verify_reset: bool,
) -> Result<Value> {
    let prepared = prepare(tokenizer, request, context)?;
    let device = model.backbone.device();
    let inputs = Tensor::from_slice(&prepared.ids, (1, prepared.ids.len()), device)?;
    let start = Instant::now();
    let logits = model.decision_logits(&inputs, &prepared.layout)?;
    device.synchronize()?;
    let forward_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut answers = serde_json::Map::new();
    for (index, ((name, question), groups)) in
        request.questions.0.iter().zip(&prepared.groups).enumerate()
    {
        let row = logits.get(index)?;
        let probabilities = option_probabilities_with_temperature(
            &row,
            groups,
            temperature(question, calibration),
        )?;
        let best = probabilities.iter().enumerate().fold(0, |best, (i, p)| {
            if *p > probabilities[best] {
                i
            } else {
                best
            }
        });
        let answer = match question {
            Question::Choice { criteria, .. } => json!(criteria.0[best].0),
            Question::Noul { .. } => json!(probabilities[0]),
            Question::Score { .. } => {
                let mut sum = 0.;
                let median = probabilities
                    .iter()
                    .position(|p| {
                        sum += *p;
                        sum >= 0.5
                    })
                    .unwrap_or(probabilities.len() - 1);
                json!(median)
            }
        };
        let values = row.to_vec1::<f32>()?;
        let selected: Vec<Vec<_>> = groups
            .iter()
            .map(|group| group.iter().map(|id| values[*id as usize]).collect())
            .collect();
        answers.insert(name.clone(), json!({"answer": answer,"probabilities": probabilities,"alias_ids": groups,"alias_logits": selected}));
    }
    let reset = if verify_reset {
        let replay = model.decision_logits(&inputs, &prepared.layout)?;
        let equal = (logits - replay)?.abs()?.max_all()?.to_scalar::<f32>()? == 0.;
        if !equal {
            bail!("d1 stateless decision replay diverged")
        }
        Some(true)
    } else {
        None
    };
    Ok(
        json!({"status":"complete","answers":answers,"input_tokens":prepared.ids.len(),"output_tokens":0,"language_forwards":if verify_reset {2} else {1},"forward_ms":forward_ms,"input_ids":prepared.ids,"answer_slots":prepared.layout.slots(),"reset_verified":reset}),
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    if !(1..=8192).contains(&args.context) {
        bail!("d1 text context must be in 1..=8192")
    }
    let started = Instant::now();
    let config: ArtifactConfig = serde_json::from_slice(&verified_bytes(
        &args.model_dir,
        "config.json",
        "ffdc4c996152d23dbe8a2659a8c6aabe2992aa3fa3a41601dd0fca8771d6f332",
    )?)?;
    if config.model_type != "lfm3_vl"
        || config.d1_attention != "set"
        || config.d1_codes != 2
        || config.d1_set_size != 16
    {
        bail!("unsupported d1 checkpoint contract")
    }
    let tokenizer = Tokenizer::from_bytes(verified_bytes(
        &args.model_dir,
        "tokenizer.json",
        "a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7",
    )?)
    .map_err(|error| anyhow!("d1 tokenizer: {error}"))?;
    let calibration: Calibration = serde_json::from_slice(&verified_bytes(
        &args.model_dir,
        "calibration.json",
        "e534464458f485d800fe6cc896ac241590bbc8cd54f5af08f7b3064b0d884d69",
    )?)?;
    let device = args.cuda.map_or(Ok(Device::Cpu), Device::new_cuda)?;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1);
    }
    let file = options.open(args.model_dir.join("model.safetensors"))?;
    if file.metadata()?.len() != 3_836_417_920 {
        bail!("d1 checkpoint byte length mismatch")
    }
    // A read-only mapping of the retained, immutable input file. On Windows the
    // retained handle denies write/delete sharing while it is authenticated and loaded.
    let mapping = unsafe { memmap2::MmapOptions::new().map(&file)? };
    if format!("{:x}", Sha256::digest(&mapping[..])) != WEIGHTS_SHA256 {
        bail!("d1 checkpoint SHA-256 mismatch")
    }
    let dtype = if args.bf16 { DType::BF16 } else { DType::F32 };
    let vb =
        VarBuilder::from_slice_safetensors(&mapping, dtype, &device)?.pp("model.language_model");
    let model = if args.bf16 {
        Model::new_decision(&config.text_config, vb, None)?
    } else {
        Model::new(&config.text_config, vb, None)?
    };
    device.synchronize()?;
    drop(mapping);
    drop(file);
    let load_ms = started.elapsed().as_secs_f64() * 1000.;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut output = io::stdout().lock();
    let mut index = 0u64;
    loop {
        let mut line = Vec::new();
        let count = std::io::Read::take(&mut input, (MAX_REQUEST_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)?;
        if count == 0 {
            break;
        }
        if count > MAX_REQUEST_BYTES {
            bail!("d1 JSONL request exceeds byte limit")
        }
        let request = DecisionRequest::from_json(&line, MAX_REQUEST_BYTES)?;
        let mut response = decide(
            &model,
            &tokenizer,
            &calibration,
            &request,
            args.context,
            args.verify_reset,
        )?;
        response["request_index"] = json!(index);
        response["revision"] = json!(REVISION);
        response["load_ms"] = json!(if index == 0 { load_ms } else { 0. });
        response["device"] = json!(if device.is_cpu() { "cpu" } else { "cuda" });
        response["precision"] = json!(if args.bf16 { "bf16" } else { "f32" });
        serde_json::to_writer(&mut output, &response)?;
        writeln!(output)?;
        output.flush()?;
        index = index.checked_add(1).context("d1 request index overflow")?;
    }
    Ok(())
}
