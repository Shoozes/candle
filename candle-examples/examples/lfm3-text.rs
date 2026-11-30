//! Offline teacher-forced F32 LFM3 text probe.
use anyhow::{bail, Context, Result};
use candle::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;
use candle_transformers::models::lfm3::{Cache, Config, Model, PackedBundle, RealW3Checkpoint};
use clap::Parser;
use serde::Serialize;
use std::{collections::HashMap, fs, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    /// Local standalone LFM3 configuration.
    #[arg(long, conflicts_with = "packed_manifest")]
    config: Option<PathBuf>,
    /// Local safetensors shard. Repeat for a sharded checkpoint.
    #[arg(long, conflicts_with = "packed_manifest")]
    weights: Vec<PathBuf>,
    /// Validated CPU-only fixture bundle directory or its manifest.json.
    #[arg(long, conflicts_with_all = ["config", "weights", "cuda"])]
    packed_manifest: Option<PathBuf>,
    /// Admit the pinned real CPU checkpoint with one PTQ1_0 w3 sidecar.
    #[arg(long, conflicts_with_all = ["packed_manifest", "cuda"], requires = "packed_w3")]
    real_admission: Option<PathBuf>,
    #[arg(long, requires = "real_admission")]
    packed_w3: Option<PathBuf>,
    /// Verify the real checkpoint and exit before allocating model tensors.
    #[arg(long, requires = "real_admission", conflicts_with = "check_cache")]
    verify_real_inputs: bool,
    /// Exercise cache-limit rejection, reset, and deterministic replay (packed mode only).
    #[arg(long)]
    check_cache: bool,
    /// Frozen input token IDs in their original order.
    #[arg(long, value_delimiter = ',', required = true)]
    tokens: Vec<u32>,
    /// Vocabulary columns to report at every input position.
    #[arg(long, value_delimiter = ',', required = true)]
    probes: Vec<u32>,
    #[arg(long)]
    context: usize,
    #[arg(long)]
    chunk: usize,
    /// CUDA ordinal. Omit for CPU.
    #[arg(long)]
    cuda: Option<usize>,
}

#[derive(Serialize)]
struct Report {
    device: String,
    dtype: &'static str,
    context: usize,
    chunk: usize,
    tokens: Vec<u32>,
    probes: Vec<u32>,
    top_ids: Vec<u32>,
    probe_logits: Vec<Vec<f32>>,
    load_ms: u128,
    forward_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_tensor_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_weight_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense_tensor_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dense_weight_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_embedding_head: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_check_passed: Option<bool>,
}

fn open_real(args: &Args) -> Result<RealW3Checkpoint> {
    let admission = args
        .real_admission
        .as_ref()
        .context("missing --real-admission")?;
    let config = args
        .config
        .as_ref()
        .context("real mode requires --config")?;
    let packed = args
        .packed_w3
        .as_ref()
        .context("real mode requires --packed-w3")?;
    let [weights] = args.weights.as_slice() else {
        bail!("real mode requires exactly one --weights shard")
    };
    let checkpoint = RealW3Checkpoint::open(admission, config, weights, packed)?;
    validate_inputs(args, checkpoint.config())?;
    Ok(checkpoint)
}

fn run(args: Args) -> Result<Report> {
    let packed_mode = args.packed_manifest.is_some() || args.real_admission.is_some();
    if args.check_cache && !packed_mode {
        bail!("--check-cache requires --packed-manifest or --real-admission");
    }
    if args.packed_manifest.is_some()
        && (args.config.is_some() || !args.weights.is_empty() || args.cuda.is_some())
    {
        bail!("--packed-manifest is mutually exclusive with dense inputs and CUDA");
    }
    let started = Instant::now();
    let (config, model, packed_metadata) = if args.real_admission.is_some() {
        let (config, model, metadata) = open_real(&args)?.into_model()?;
        (config, model, Some(metadata))
    } else if let Some(path) = &args.packed_manifest {
        let bundle = PackedBundle::load(path)
            .with_context(|| format!("load packed LFM3 bundle {}", path.display()))?;
        let (config, model, metadata) = bundle.into_model()?;
        validate_inputs(&args, &config)?;
        (config, model, Some(metadata))
    } else {
        let config_path = args
            .config
            .as_ref()
            .context("dense mode requires --config")?;
        if args.weights.is_empty() {
            bail!("dense mode requires at least one --weights shard");
        }
        let config: Config = serde_json::from_slice(&fs::read(config_path)?)
            .with_context(|| format!("read LFM3 config {}", config_path.display()))?;
        config.validate()?;
        validate_inputs(&args, &config)?;
        let device = match args.cuda {
            Some(ordinal) => Device::new_cuda(ordinal)?,
            None => Device::Cpu,
        };
        let mut tensors = HashMap::new();
        for path in &args.weights {
            let shard = candle::safetensors::load(path, &device)
                .with_context(|| format!("load local shard {}", path.display()))?;
            for (name, tensor) in shard {
                if tensors.contains_key(&name) {
                    bail!("duplicate tensor {name}");
                }
                tensors.insert(name, tensor);
            }
        }
        let builder = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let head = (!config.tie_word_embeddings).then(|| builder.pp("lm_head"));
        let model = Model::new(&config, builder.pp("model"), head)?;
        (config, model, None)
    };
    let device = model.backbone.device();
    let device_label = args
        .cuda
        .map_or_else(|| "cpu".to_owned(), |ordinal| format!("cuda:{ordinal}"));
    device.synchronize()?;
    let load_ms = started.elapsed().as_millis();

    let started = Instant::now();
    let mut cache = Cache::new(&config, args.context)?;
    let columns = Tensor::from_slice(&args.probes, args.probes.len(), device)?;
    let mut top_ids = Vec::with_capacity(args.tokens.len());
    let mut probe_logits = Vec::with_capacity(args.tokens.len());
    for chunk in args.tokens.chunks(args.chunk) {
        let input = Tensor::from_slice(chunk, (1, chunk.len()), device)?;
        let logits = model.forward(&input, &mut cache)?.squeeze(0)?;
        let values = logits.index_select(&columns, 1)?.to_vec2::<f32>()?;
        if values.iter().flatten().any(|value| !value.is_finite()) {
            bail!(
                "non-finite probe logit at chunk ending at position {}",
                cache.position()
            );
        }
        probe_logits.extend(values);
        top_ids.extend(logits.argmax(D::Minus1)?.to_vec1::<u32>()?);
    }
    let cache_check_passed = if args.check_cache {
        check_cache_contract(&model, &config, &args, &columns, &probe_logits)?;
        Some(true)
    } else {
        None
    };
    device.synchronize()?;
    Ok(Report {
        device: device_label,
        dtype: "f32",
        context: args.context,
        chunk: args.chunk,
        tokens: args.tokens,
        probes: args.probes,
        top_ids,
        probe_logits,
        load_ms,
        forward_ms: started.elapsed().as_millis(),
        packed_tensor_count: packed_metadata.as_ref().map(|m| m.packed_tensor_count),
        packed_weight_bytes: packed_metadata.as_ref().map(|m| m.packed_weight_bytes),
        dense_tensor_count: packed_metadata.as_ref().and_then(|m| m.dense_tensor_count),
        dense_weight_bytes: packed_metadata.as_ref().and_then(|m| m.dense_weight_bytes),
        shared_embedding_head: packed_metadata.as_ref().map(|m| m.shared_embedding_head),
        cache_check_passed,
    })
}

fn validate_inputs(args: &Args, config: &Config) -> Result<()> {
    if !(1..=4096.min(config.max_position_embeddings)).contains(&args.context)
        || !(1..=128.min(args.context)).contains(&args.chunk)
        || !(1..=args.context).contains(&args.tokens.len())
        || !(1..=64).contains(&args.probes.len())
        || args
            .tokens
            .iter()
            .chain(&args.probes)
            .any(|&id| id as usize >= config.vocab_size)
    {
        bail!("invalid token IDs, probe IDs, context, or chunk limit");
    }
    Ok(())
}

fn check_cache_contract(
    model: &Model,
    config: &Config,
    args: &Args,
    probes: &Tensor,
    expected: &[Vec<f32>],
) -> Result<()> {
    let device = model.backbone.device();
    let fill = (0..args.context)
        .map(|index| args.tokens[index % args.tokens.len()])
        .collect::<Vec<_>>();
    let mut cache = Cache::new(config, args.context)?;
    for chunk_tokens in fill.chunks(args.chunk) {
        model.forward(
            &Tensor::from_slice(chunk_tokens, (1, chunk_tokens.len()), device)?,
            &mut cache,
        )?;
    }
    if cache.position() != args.context {
        bail!("packed cache check did not fill the declared context");
    }
    let extra = Tensor::from_slice(&[args.tokens[0]], (1, 1), device)?;
    let lengths = cache.attention_lengths()?;
    if model.forward(&extra, &mut cache).is_ok()
        || cache.position() != args.context
        || cache.attention_lengths()? != lengths
    {
        bail!("packed cache limit rejection changed the full cache");
    }
    cache.clear();
    if cache.position() != 0 || cache.attention_lengths()?.iter().any(|&length| length != 0) {
        bail!("packed cache clear did not release retained positions");
    }
    let mut position = 0;
    for chunk in args.tokens.chunks(args.chunk) {
        let replay = model
            .forward(
                &Tensor::from_slice(chunk, (1, chunk.len()), device)?,
                &mut cache,
            )?
            .squeeze(0)?
            .index_select(probes, 1)?
            .to_vec2::<f32>()?;
        for row in replay {
            if row != expected[position] {
                bail!("packed cache reset/replay differs at position {position}");
            }
            position += 1;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.verify_real_inputs {
        open_real(&args)?;
        println!("{{\"real_checkpoint_verified\":true,\"model_tensors_allocated\":false}}");
    } else {
        println!("{}", serde_json::to_string(&run(args)?)?);
    }
    Ok(())
}
