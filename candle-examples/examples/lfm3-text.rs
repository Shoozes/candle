//! Offline teacher-forced F32 LFM3 text probe.
use anyhow::{bail, Context, Result};
use candle::{DType, Device, DeviceLocation, Tensor, D};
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
    /// Admit the pinned real checkpoint with one PTQ1_0 w3 sidecar.
    #[arg(long, conflicts_with = "packed_manifest", requires = "packed_w3")]
    real_admission: Option<PathBuf>,
    #[arg(long, requires = "real_admission")]
    packed_w3: Option<PathBuf>,
    /// Independent Windows CPU bundle with the pinned BF16 and PTQ1_0 weights.
    #[arg(long, conflicts_with_all = ["packed_manifest", "real_admission", "config", "weights", "cuda"])]
    real_bundle: Option<PathBuf>,
    /// Verify the real checkpoint and exit before allocating model tensors.
    #[arg(long, requires = "real_admission", conflicts_with_all = ["check_cache", "cuda"])]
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
    packed_device: Option<String>,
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
    let packed_mode = args.packed_manifest.is_some()
        || args.real_admission.is_some()
        || args.real_bundle.is_some();
    if args.check_cache && !packed_mode {
        bail!("--check-cache requires --packed-manifest, --real-admission, or --real-bundle");
    }
    if args.packed_manifest.is_some()
        && (args.config.is_some() || !args.weights.is_empty() || args.cuda.is_some())
    {
        bail!("--packed-manifest is mutually exclusive with dense inputs and CUDA");
    }
    let started = Instant::now();
    let (config, model, packed_metadata) = if args.real_admission.is_some() {
        if args.cuda.is_some() && !cfg!(feature = "cuda") {
            bail!("real packed LFM3 --cuda requires a build with the cuda feature");
        }
        let checkpoint = open_real(&args)?;
        let (config, model, metadata) = match args.cuda {
            Some(ordinal) => checkpoint.into_model_on_device(&Device::new_cuda(ordinal)?)?,
            None => checkpoint.into_model()?,
        };
        (config, model, Some(metadata))
    } else if let Some(path) = &args.real_bundle {
        let checkpoint = RealW3Checkpoint::open_bundle(path)
            .with_context(|| format!("load real LFM3 bundle {}", path.display()))?;
        validate_inputs(&args, checkpoint.config())?;
        let (config, model, metadata) = checkpoint.into_model()?;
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
    let device_label = match device.location() {
        DeviceLocation::Cpu => "cpu".to_owned(),
        DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        DeviceLocation::Metal { .. } => bail!("LFM3 text probe requires CPU or CUDA"),
    };
    let packed_device =
        (args.real_admission.is_some() && device.is_cuda()).then(|| device_label.clone());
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
        check_cache_contract(&model, &config, &args, &columns, &top_ids, &probe_logits)?;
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
        packed_device,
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
    expected_top_ids: &[u32],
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
            .squeeze(0)?;
        position = check_replay_chunk(&replay, probes, expected_top_ids, expected, position)?;
    }
    if position != expected_top_ids.len() || position != expected.len() {
        bail!("packed cache reset/replay row count differs at position {position}");
    }
    Ok(())
}

fn check_replay_chunk(
    logits: &Tensor,
    probes: &Tensor,
    expected_top_ids: &[u32],
    expected: &[Vec<f32>],
    position: usize,
) -> Result<usize> {
    let top_ids = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
    let end = position
        .checked_add(top_ids.len())
        .context("packed cache replay position overflow")?;
    if expected_top_ids.get(position..end) != Some(top_ids.as_slice()) {
        bail!("packed cache reset/replay top IDs differ at positions {position}..{end}");
    }
    let selected = logits.index_select(probes, 1)?.to_vec2::<f32>()?;
    if expected.get(position..end) != Some(selected.as_slice()) {
        bail!("packed cache reset/replay selected logits differ at positions {position}..{end}");
    }
    Ok(end)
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

#[cfg(test)]
mod tests {
    use super::*;

    const REAL_CUDA_ARGS: &[&str] = &[
        "lfm3-text",
        "--real-admission",
        "admission.json",
        "--packed-w3",
        "w3.ptq1",
        "--config",
        "config.json",
        "--weights",
        "weights.safetensors",
        "--tokens",
        "1",
        "--probes",
        "1",
        "--context",
        "5",
        "--chunk",
        "4",
        "--cuda",
        "0",
    ];

    #[test]
    fn only_real_packed_execution_accepts_cuda() -> Result<()> {
        let real = Args::try_parse_from(REAL_CUDA_ARGS.iter().copied())?;
        assert_eq!(real.cuda, Some(0));
        assert!(real.real_admission.is_some());
        let verify = REAL_CUDA_ARGS
            .iter()
            .copied()
            .chain(["--verify-real-inputs"]);
        assert!(Args::try_parse_from(verify).is_err());
        let fixture = [
            "lfm3-text",
            "--packed-manifest",
            "fixture.json",
            "--tokens",
            "1",
            "--probes",
            "1",
            "--context",
            "5",
            "--chunk",
            "4",
            "--cuda",
            "0",
        ];
        assert!(Args::try_parse_from(fixture).is_err());
        Ok(())
    }

    #[test]
    fn real_bundle_accepts_cache_checks_and_refuses_external_inputs() -> Result<()> {
        let args = [
            "lfm3-text",
            "--real-bundle",
            "bundle",
            "--tokens",
            "1",
            "--probes",
            "1",
            "--context",
            "5",
            "--chunk",
            "4",
            "--check-cache",
        ];
        assert!(Args::try_parse_from(args)?.check_cache);
        for conflict in [
            ["--cuda", "0"],
            ["--weights", "model.safetensors"],
            ["--packed-manifest", "fixture"],
        ] {
            assert!(Args::try_parse_from(args.into_iter().chain(conflict)).is_err());
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn real_packed_cuda_in_cpu_build_fails_before_admission() -> Result<()> {
        let args = Args::try_parse_from(REAL_CUDA_ARGS.iter().copied())?;
        let error = run(args).err().expect("CPU-only build must reject CUDA");
        assert!(error.to_string().contains("build with the cuda feature"));
        Ok(())
    }

    #[test]
    fn replay_refuses_a_changed_unselected_winner() -> Result<()> {
        let device = &Device::Cpu;
        let probes = Tensor::new(&[0u32, 1], device)?;
        let original = Tensor::new(&[[1f32, 2., 9., 8.]], device)?;
        let changed = Tensor::new(&[[1f32, 2., 9., 10.]], device)?;
        let ids = original.argmax(D::Minus1)?.to_vec1::<u32>()?;
        let selected = original.index_select(&probes, 1)?.to_vec2::<f32>()?;
        assert_eq!(
            check_replay_chunk(&original, &probes, &ids, &selected, 0)?,
            1
        );
        assert_eq!(
            changed.index_select(&probes, 1)?.to_vec2::<f32>()?,
            selected
        );
        let error = check_replay_chunk(&changed, &probes, &ids, &selected, 0).unwrap_err();
        assert!(error.to_string().contains("top IDs differ"));
        Ok(())
    }
}
