//! Local-only native/GGUF LFM2-MoE inference. No automatic asset downloads.
use anyhow::{bail, Context, Result};
use candle::quantized::{gguf_file, tokenizer::TokenizerFromGguf};
use candle::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{lfm2_moe, quantized_lfm2_moe};
use clap::{ArgGroup, Parser};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{BufWriter, Write},
    path::{Component, Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(group(ArgGroup::new("model").required(true).args(["gguf", "native_dir"])))]
struct Args {
    #[arg(long)]
    gguf: Option<PathBuf>,
    #[arg(long)]
    native_dir: Option<PathBuf>,
    #[arg(long)]
    inspect: bool,
    #[arg(long)]
    tokenize_only: bool,
    #[arg(long, conflicts_with = "prompt_file")]
    prompt: Option<String>,
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    #[arg(long)]
    cuda: Option<usize>,
    #[arg(long, default_value = "f32")]
    dtype: String,
    #[arg(long, default_value_t = 12288)]
    context: usize,
    #[arg(long, default_value_t = 64)]
    max_new_tokens: usize,
    #[arg(long)]
    teacher_forced_ids: Option<PathBuf>,
    #[arg(long)]
    logit_probe_ids: Option<PathBuf>,
    #[arg(long)]
    reset_replay: bool,
    /// Write selected F32 layer tensors from a single GGUF prefill.
    #[arg(long)]
    prefill_trace: Option<PathBuf>,
    /// Limit the trace to the first N layers (1–3). Required on CUDA.
    #[arg(long, requires = "prefill_trace", value_parser = clap::value_parser!(u32).range(1..=3))]
    prefill_trace_layers: Option<u32>,
}

enum Backend {
    Native(lfm2_moe::Model, lfm2_moe::Cache),
    Gguf(quantized_lfm2_moe::ModelWeights),
}
enum Source {
    Gguf(gguf_file::Content, File),
    Native(lfm2_moe::Config, Vec<PathBuf>),
}
impl Backend {
    fn forward(&mut self, ids: &Tensor, position: usize) -> candle::Result<Tensor> {
        match self {
            Self::Native(model, cache) => model.forward(ids, position, cache),
            Self::Gguf(model) => model.forward(ids, position),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Native(_, cache) => cache.clear(),
            Self::Gguf(model) => model.clear_cache(),
        }
    }
}

struct PassOutput {
    tokens: Vec<u32>,
    top1: Vec<u32>,
    logits: Vec<Vec<f32>>,
    prefill_seconds: f64,
    decode_seconds: f64,
}

fn run_pass(
    model: &mut Backend,
    input: &[u32],
    count: usize,
    forced: Option<&[u32]>,
    probe_ids: &[u32],
    device: &Device,
    eos: Option<u32>,
) -> Result<PassOutput> {
    let prefill_start = Instant::now();
    let mut logits = None;
    for position in (0..input.len()).step_by(128) {
        let length = (input.len() - position).min(128);
        let chunk = input
            .get(position..position + length)
            .context("invalid prefill chunk")?;
        logits = Some(model.forward(&Tensor::new(chunk, device)?.unsqueeze(0)?, position)?);
    }
    let prefill_seconds = prefill_start.elapsed().as_secs_f64();
    let mut logits = logits.context("empty prefill")?;
    let decode_start = Instant::now();
    let mut generated = Vec::new();
    let mut top1 = Vec::new();
    let mut probe_logits = Vec::new();
    for step in 0..count {
        let next = logits
            .argmax(1)?
            .to_vec1::<u32>()?
            .into_iter()
            .next()
            .context("empty logits")?;
        top1.push(next);
        if !probe_ids.is_empty() {
            probe_logits.push(
                logits
                    .squeeze(0)?
                    .index_select(&Tensor::new(probe_ids, device)?, 0)?
                    .to_vec1::<f32>()?,
            );
        }
        let token = match forced {
            Some(ids) => *ids.get(step).context("missing forced token")?,
            None => next,
        };
        generated.push(token);
        if forced.is_none() && Some(token) == eos {
            break;
        }
        if step + 1 < count {
            logits = model.forward(&Tensor::new(&[[token]], device)?, input.len() + step)?;
        }
    }
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    Ok(PassOutput {
        tokens: generated,
        top1,
        logits: probe_logits,
        prefill_seconds,
        decode_seconds,
    })
}

fn native_files(root: &Path) -> Result<Vec<PathBuf>> {
    let canonical = root.canonicalize()?;
    let index = root.join("model.safetensors.index.json");
    let names = if index.is_file() {
        let value: serde_json::Value = serde_json::from_reader(File::open(index)?)?;
        value
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("missing native weight_map")?
            .values()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("invalid shard filename")
            })
            .collect::<Result<BTreeSet<_>>>()?
    } else {
        BTreeSet::from(["model.safetensors".to_owned()])
    };
    if names.is_empty() {
        bail!("empty native shard index")
    }
    names
        .into_iter()
        .map(|name| {
            let relative = Path::new(&name);
            if relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
            {
                bail!("native shard path escapes model directory")
            }
            let path = root.join(relative).canonicalize()?;
            if !path.starts_with(&canonical) {
                bail!("native shard redirects outside model directory")
            }
            Ok(path)
        })
        .collect()
}

const TRACE_MAX_BYTES: usize = 128 * 1024 * 1024;

fn trace_payload_bytes(written: usize, elements: usize) -> candle::Result<usize> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| written.checked_add(bytes))
        .filter(|&bytes| bytes <= TRACE_MAX_BYTES);
    bytes.ok_or_else(|| candle::Error::Msg("LFM2-MoE prefill trace exceeds 128 MiB".into()))
}

fn trace_prefill(
    model: &mut quantized_lfm2_moe::ModelWeights,
    output: &Path,
    input: &[u32],
    probe_ids: &[u32],
    device: &Device,
    layers: Option<u32>,
) -> Result<()> {
    std::fs::create_dir(output)?;
    let ids = Tensor::new(input, device)?.unsqueeze(0)?;
    let mut files = Vec::new();
    let mut written = 0usize;
    let logits = model.trace_prefill(&ids, |stage, layer, value| {
        if let (Some(limit), Some(index)) = (layers, layer) {
            if index >= limit as usize {
                return Ok(());
            }
        }
        written = trace_payload_bytes(written, value.elem_count())?;
        let name = match layer {
            Some(layer) => format!("{stage}-{layer}"),
            None => stage.to_owned(),
        };
        let file = format!("{name}.f32le");
        let output = File::create_new(output.join(&file)).map_err(candle::Error::wrap)?;
        let mut output = BufWriter::new(output);
        for item in value
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?
        {
            output
                .write_all(&item.to_le_bytes())
                .map_err(candle::Error::wrap)?;
        }
        output.flush().map_err(candle::Error::wrap)?;
        files.push(serde_json::json!({"name":name,"file":file,"shape":value.dims()}));
        Ok(())
    })?;
    let selected = logits
        .squeeze(0)?
        .index_select(&Tensor::new(probe_ids, device)?, 0)?
        .to_vec1::<f32>()?;
    let result = serde_json::json!({
        "architecture":"lfm2moe","device":if device.is_cuda() { "cuda" } else { "cpu" },
        "input_token_ids":input,
        "top1":logits.argmax(1)?.to_vec1::<u32>()?.first().context("missing prefill logits")?,
        "probe_token_ids":probe_ids,"probe_logits":selected,"tensors":files
    });
    serde_json::to_writer_pretty(File::create_new(output.join("manifest.json"))?, &result)?;
    println!(
        "{}",
        serde_json::json!({"prefill_tokens":input.len(),"trace_tensors":files.len(),"trace_bytes":written})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.reset_replay && (args.context != 512 || args.gguf.is_none()) {
        bail!("--reset-replay requires --gguf and --context 512")
    }
    if args.prefill_trace.is_some()
        && (args.gguf.is_none()
            || args.inspect
            || args.tokenize_only
            || args.reset_replay
            || args.teacher_forced_ids.is_some()
            || args.logit_probe_ids.is_none())
    {
        bail!("--prefill-trace requires a GGUF prefill and --logit-probe-ids");
    }
    if args.prefill_trace.is_some() && args.cuda.is_some() && args.prefill_trace_layers.is_none() {
        bail!("--prefill-trace with --cuda requires --prefill-trace-layers (1–3)");
    }
    if args.context == 0 || args.max_new_tokens == 0 || args.max_new_tokens > 2048 {
        bail!("require positive context and 1..=2048 output tokens")
    }
    let dtype = match args.dtype.as_str() {
        "f32" => DType::F32,
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => bail!("dtype must be f32, f16 or bf16"),
    };
    let prompt = if let Some(path) = &args.prompt_file {
        std::fs::read_to_string(path)?
    } else {
        args.prompt.clone().unwrap_or_default()
    };
    let source;
    let mut chat_template_sha256 = None;
    let tokenizer;
    let eos;
    let limit;
    let vocab;
    if let Some(path) = &args.gguf {
        let mut file = File::open(path)?;
        let content = gguf_file::Content::read(&mut file)?;
        chat_template_sha256 = content
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|value| match value {
                gguf_file::Value::String(value) => {
                    Some(format!("{:x}", Sha256::digest(value.as_bytes())))
                }
                _ => None,
            });
        let metadata = quantized_lfm2_moe::inspect_gguf_metadata(&content)?;
        vocab = metadata.vocab_size;
        limit = args.context.min(metadata.context_length);
        if args.inspect {
            let memory = metadata.memory_estimate(limit, limit.min(128))?;
            println!(
                "{}",
                serde_json::json!({"architecture":metadata.architecture,"vocab_size":metadata.vocab_size,
                "context_capacity":metadata.context_length,"selected_context":limit,"tensor_bytes":metadata.tensor_bytes,
                "experts":metadata.expert_count,"topk":metadata.expert_used_count,"estimated_peak_bytes":memory.peak_bytes,
                "weight_payload_loaded":false})
            );
            return Ok(());
        }
        tokenizer = Tokenizer::from_gguf(&content)?;
        eos = metadata.eos_token_id();
        source = Source::Gguf(content, file);
    } else {
        let root = args
            .native_dir
            .as_deref()
            .context("missing native model directory")?;
        let mut cfg: lfm2_moe::Config =
            serde_json::from_reader(File::open(root.join("config.json"))?)?;
        cfg.validate()?;
        vocab = cfg.vocab_size;
        limit = args.context.min(cfg.max_position_embeddings);
        if args.inspect {
            println!(
                "{}",
                serde_json::json!({"architecture":"lfm2_moe","vocab_size":cfg.vocab_size,
                "context_capacity":cfg.max_position_embeddings,"experts":cfg.num_experts,"topk":cfg.num_experts_per_tok,
                "weight_payload_loaded":false})
            );
            return Ok(());
        }
        cfg.max_position_embeddings = limit;
        tokenizer =
            Tokenizer::from_file(root.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        eos = cfg.eos_token_id;
        source = Source::Native(cfg, native_files(root)?);
    }
    if prompt.is_empty() {
        bail!("provide a prompt or a UTF-8 prompt file, already chat-templated when required")
    }
    let input = tokenizer
        .encode(prompt.as_str(), false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();
    if args.tokenize_only {
        let mut result =
            serde_json::json!({"rendered":prompt,"token_ids":input,"weight_payload_loaded":false});
        if args.reset_replay {
            if let Some(digest) = chat_template_sha256 {
                result["chat_template_sha256"] = digest.into();
            }
        }
        println!("{}", result);
        return Ok(());
    }
    let forced: Option<Vec<u32>> = args
        .teacher_forced_ids
        .as_ref()
        .map(|p| serde_json::from_reader(File::open(p)?).map_err(anyhow::Error::from))
        .transpose()?;
    let count = forced.as_ref().map_or(args.max_new_tokens, Vec::len);
    let probe_ids: Vec<u32> = args
        .logit_probe_ids
        .as_ref()
        .map(|p| serde_json::from_reader(File::open(p)?).map_err(anyhow::Error::from))
        .transpose()?
        .unwrap_or_default();
    if probe_ids.len() > 64
        || input
            .iter()
            .chain(forced.iter().flatten())
            .chain(probe_ids.iter())
            .any(|&id| id as usize >= vocab)
    {
        bail!("token or probe ID outside vocabulary, or more than 64 probes")
    }
    if count == 0
        || count > 2048
        || input.is_empty()
        || input.len().checked_add(count).is_none_or(|n| n > limit)
    {
        bail!("prompt plus output reservation exceeds selected context or output bound")
    }
    let device = match args.cuda {
        Some(index) => Device::new_cuda(index)?,
        None => Device::Cpu,
    };
    let load_start = Instant::now();
    let mut model = match source {
        Source::Gguf(content, mut file) => {
            if dtype != DType::F32 {
                bail!("GGUF LFM2-MoE uses F32 activations")
            }
            Backend::Gguf(quantized_lfm2_moe::ModelWeights::from_gguf(
                content, &mut file, &device,
            )?)
        }
        Source::Native(cfg, files) => {
            // Immutable local caller-owned files; the VarBuilder retains its mappings.
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, &device)? };
            Backend::Native(
                lfm2_moe::Model::new(&cfg, vb)?,
                lfm2_moe::Cache::new(true, dtype, &cfg, &device)?,
            )
        }
    };
    let load_seconds = load_start.elapsed().as_secs_f64();
    if let Some(output) = &args.prefill_trace {
        if let Backend::Gguf(model) = &mut model {
            return trace_prefill(
                model,
                output,
                &input,
                &probe_ids,
                &device,
                args.prefill_trace_layers,
            );
        }
        bail!("--prefill-trace requires a GGUF model");
    }
    let first = run_pass(
        &mut model,
        &input,
        count,
        forced.as_deref(),
        &probe_ids,
        &device,
        eos,
    )?;
    let replay = if args.reset_replay {
        model.clear();
        Some(run_pass(
            &mut model,
            &input,
            count,
            forced.as_deref(),
            &probe_ids,
            &device,
            eos,
        )?)
    } else {
        None
    };
    let text = tokenizer
        .decode(&first.tokens, false)
        .map_err(anyhow::Error::msg)?;
    let mut result = serde_json::json!({"input_tokens":input.len(),"input_token_ids":if forced.is_some() { Some(&input) } else { None },"output_tokens":first.tokens.len(),
        "teacher_forced":forced.is_some(),"probe_top1":first.top1,"probe_token_ids":probe_ids,"probe_logits":first.logits,"tokens":first.tokens,"text":text});
    if let Some(replay) = replay {
        result["backend"] = "gguf".into();
        result["device"] = if device.is_cuda() { "cuda" } else { "cpu" }.into();
        result["context"] = limit.into();
        result["reset_replay"] = serde_json::json!({
            "probe_top1": replay.top1,
            "probe_logits": replay.logits,
            "tokens": replay.tokens,
        });
        result["timing"] = serde_json::json!({
            "load_seconds": load_seconds,
            "prefill_seconds": first.prefill_seconds,
            "decode_seconds": first.decode_seconds,
            "replay_prefill_seconds": replay.prefill_seconds,
            "replay_decode_seconds": replay.decode_seconds,
        });
        if let Backend::Gguf(model) = &model {
            result["quantized_expert_matrices"] = model.quantized_expert_matrices().into();
            result["packed_expert_bytes"] = model.packed_expert_bytes().into();
        }
    }
    println!("{}", result);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_payload_cap_rejects_extra_tensor_and_overflow() {
        assert_eq!(
            trace_payload_bytes(TRACE_MAX_BYTES - 4, 1).unwrap(),
            TRACE_MAX_BYTES
        );
        assert!(trace_payload_bytes(TRACE_MAX_BYTES, 1).is_err());
        assert!(trace_payload_bytes(0, usize::MAX).is_err());
        assert!(trace_payload_bytes(usize::MAX, 1).is_err());
    }

    #[test]
    fn trace_layer_limit_requires_output_and_accepts_only_one_to_three() {
        for layers in ["0", "4"] {
            assert!(Args::try_parse_from([
                "lfm2-moe",
                "--gguf",
                "fixture.gguf",
                "--prefill-trace",
                "trace",
                "--prefill-trace-layers",
                layers,
            ])
            .is_err());
        }
        assert!(Args::try_parse_from([
            "lfm2-moe",
            "--gguf",
            "fixture.gguf",
            "--prefill-trace-layers",
            "2",
        ])
        .is_err());
        let args = Args::try_parse_from([
            "lfm2-moe",
            "--gguf",
            "fixture.gguf",
            "--prefill-trace",
            "trace",
            "--prefill-trace-layers",
            "2",
        ])
        .unwrap();
        assert_eq!(args.prefill_trace_layers, Some(2));
    }
}
