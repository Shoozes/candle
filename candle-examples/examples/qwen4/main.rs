use anyhow::Context;
use candle_transformers::models::qwen4::{
    gguf_text,
    json_object::{JsonCompletion, JsonReason, JsonStatus},
    model::serial::{self, Generation, GENERATION_CONTEXT, MAX_BF16_GENERATION_CONTEXT},
    tokenizer::Tokenizer,
};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

mod document;
mod requests;

const MAX_LONG_CONTEXT: usize = gguf_text::MAX_RESIDENT_CONTEXT;

const SOURCE_LOCK: &[u8] = include_bytes!("../../../docs/qwen4/sources.lock.json");
const GGUF_CHUNK_TOKENS: usize = 5;
const GGUF_MAX_BYTES: usize = 5 * 1024 * 1024 * 1024;

#[derive(Parser)]
#[command(about = "Run bounded greedy Qwen4-35B-A3B text generation")]
struct Args {
    /// CPU by default. CUDA offloads shared experts, PLE and the head.
    /// Auto also places whole GSQ-RCO expert layers when they fit.
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda", "auto"])]
    device: String,
    /// Cap the estimated device allocation in MiB for --device auto.
    /// The planner also keeps 2 GiB of measured free VRAM in reserve.
    #[arg(long, requires = "gguf_dir", value_parser = clap::value_parser!(u32).range(1..))]
    gguf_vram_mib: Option<u32>,
    /// Pinned directory containing all 33 Safetensors shards.
    #[arg(
        long,
        required_unless_present = "gguf_dir",
        conflicts_with = "gguf_dir"
    )]
    shards: Option<PathBuf>,
    /// Pinned GGUF directory. Uses the released Q4_K_M split by default.
    #[arg(long)]
    gguf_dir: Option<PathBuf>,
    /// Use the pinned GSQ-RCO text and BF16 PLE files under --gguf-dir.
    #[arg(long, requires = "gguf_dir", conflicts_with = "shards")]
    gguf_gsq_rco: bool,
    /// Require all packed GSQ-RCO experts to fit on CUDA with the selected KV precision.
    #[arg(long, requires = "gguf_gsq_rco", conflicts_with_all = ["gguf_expert_cache", "gguf_ptq1_expert"])]
    gguf_resident_experts: bool,
    /// Experimental GPU residual mixing for resident GSQ-RCO up to 6144 positions.
    #[arg(long, requires = "gguf_resident_experts")]
    gguf_fused_residual: bool,
    /// Keep resident expert selection and mixture weights on CUDA.
    #[arg(long, requires = "gguf_resident_experts")]
    gguf_gpu_routing: bool,
    /// Share packed weights among prefill rows selecting the same expert.
    #[arg(long, requires = "gguf_gpu_routing")]
    gguf_batched_iq: bool,
    /// Replay one-row resident experts as a CUDA graph (F32 KV, up to 6144 positions).
    #[arg(long, requires = "gguf_batched_iq", conflicts_with_all = ["gguf_kv_f16", "gguf_kv_q8", "gguf_reuse_prefix"])]
    gguf_expert_graph: bool,
    /// Resident GSQ-RCO prefill rows per step. KV pages retain their 64-row layout.
    #[arg(long, requires_all = ["gguf_resident_experts", "gguf_long"], conflicts_with = "gguf_reuse_prefix")]
    gguf_prefill_chunk: Option<usize>,
    /// Enable a CPU expert cache (1 GiB for Q4_K_M or 512 MiB for GSQ-RCO).
    #[arg(
        long,
        requires = "gguf_dir",
        conflicts_with_all = ["shards", "gguf_ptq1_expert", "gguf_ptq1_expert_id"]
    )]
    gguf_expert_cache: bool,
    /// An authenticated layer-39 PTQ1_0 sidecar for GSQ-RCO.
    #[arg(long, requires = "gguf_gsq_rco", conflicts_with = "shards")]
    gguf_ptq1_expert: Option<PathBuf>,
    /// Select the pinned expert 90 or 103 sidecar profile. Defaults to expert 90.
    #[arg(long, requires = "gguf_ptq1_expert", value_parser = parse_ptq1_expert)]
    gguf_ptq1_expert_id: Option<gguf_text::Ptq1ExpertProfile>,
    /// GGUF prompt plus generation positions. The default is 32.
    #[arg(
        long,
        requires = "gguf_dir",
        conflicts_with = "shards",
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    gguf_context: Option<u32>,
    /// GSQ-RCO with an 8 GiB payload limit. Prefill defaults to 64 rows.
    #[arg(long, requires_all = ["gguf_gsq_rco", "gguf_context"], conflicts_with = "gguf_ptq1_expert")]
    gguf_long: bool,
    /// Compute overflow experts on CUDA through one staging slot in --device auto.
    #[arg(long, requires = "gguf_long")]
    gguf_stream_experts: bool,
    /// Opt into F16 attention KV through 65,536 positions. Changes logits. F32 is the default.
    #[arg(long, requires = "gguf_long")]
    gguf_kv_f16: bool,
    /// Store GSQ-RCO keys and values as Q8_0 through 262,144 positions. Changes logits.
    #[arg(long, requires = "gguf_long", conflicts_with = "gguf_kv_f16")]
    gguf_kv_q8: bool,
    /// UTF-8 sources separated by blank lines. Use --prompt for the question.
    #[arg(long, requires = "gguf_long")]
    document_file: Option<PathBuf>,
    /// Ask for one integer with its source ID or UNKNOWN. Requires a
    /// document on every request. The generated answer is never rewritten.
    #[arg(long, requires = "gguf_long")]
    document_integer: bool,
    /// BF16 prompt plus generation positions (32 through 48). The default is 32.
    #[arg(
        long,
        requires = "shards",
        conflicts_with_all = ["gguf_dir", "q8_shared_down_dir"],
        value_parser = clap::value_parser!(u32).range(GENERATION_CONTEXT as i64..=MAX_BF16_GENERATION_CONTEXT as i64)
    )]
    bf16_context: Option<u32>,
    /// Pinned tokenizer config and, for Safetensors, checkpoint config and PLE constants.
    #[arg(long)]
    inputs: PathBuf,
    /// Pinned tiktoken.model file.
    #[arg(long)]
    vocab: PathBuf,
    /// One user message, encoded with thinking disabled.
    #[arg(long, required_unless_present = "requests_jsonl")]
    prompt: Option<String>,
    /// Load once for JSON lines (prompt, optional document and response_format). Use - for stdin.
    #[arg(long, requires = "gguf_long", conflicts_with_all = ["prompt", "document_file", "record_logits"])]
    requests_jsonl: Option<PathBuf>,
    /// Keep one exact token prefix across trusted requests in this stream.
    /// Requires room for at least two 64-token prompt chunks plus generation.
    #[arg(
        long,
        requires = "requests_jsonl",
        conflicts_with = "gguf_expert_cache"
    )]
    gguf_reuse_prefix: bool,
    /// Up to 32 tokens, or 256 with --gguf-long and resident or automatic placement.
    /// Prompt tokens plus this budget must fit in the selected context.
    /// Defaults to 32 for --document-integer to leave room for the citation.
    #[arg(
        long,
        default_value_t = 4,
        default_value_if("document_integer", "true", Some("32")),
        value_parser = clap::value_parser!(u32).range(1..=256)
    )]
    max_new_tokens: u32,
    /// Replay in the same session and compare the answer and each decision's logits.
    #[arg(long)]
    verify_reset: bool,
    /// Report the actual cache position and prefix reuse for each JSONL request.
    #[arg(long, requires_all = ["requests_jsonl", "verify_reset"])]
    trace_request_context: bool,
    /// Write provisional admission and greedy decision events to stderr.
    /// Only the final reset-verified JSONL record on stdout is a result.
    #[arg(
        long,
        requires = "trace_request_context",
        conflicts_with = "gguf_reuse_prefix"
    )]
    trace_request_events: bool,
    /// Directory with the pinned layer-39 shared-down.gguf and retained.safetensors.
    #[arg(long, conflicts_with = "gguf_dir")]
    q8_shared_down_dir: Option<PathBuf>,
    /// Directory with the pinned layer-38 package. Requires the layer-39 package.
    #[arg(long, requires = "q8_shared_down_dir", conflicts_with = "gguf_dir")]
    q8_shared_down_layer38_dir: Option<PathBuf>,
    /// Publish the complete little-endian F32 decision rows to a new parity file.
    #[arg(long)]
    record_logits: Option<PathBuf>,
}

enum Session<'a> {
    Safetensors(Box<serial::Session<'a>>),
    Gguf(Box<gguf_text::Session<'a>>),
}

fn parse_ptq1_expert(value: &str) -> Result<gguf_text::Ptq1ExpertProfile, String> {
    let expert: u32 = value
        .parse()
        .map_err(|_| "Expected expert 90 or 103".to_owned())?;
    gguf_text::Ptq1ExpertProfile::try_from(expert).map_err(|err| err.to_string())
}

impl Session<'_> {
    fn output_projection_stats(&self) -> Option<gguf_text::OutputProjectionStats> {
        match self {
            Self::Gguf(session) => Some(session.output_projection_stats()),
            Self::Safetensors(_) => None,
        }
    }

    fn expert_cache_stats(&self) -> Option<gguf_text::ExpertCacheStats> {
        match self {
            Self::Gguf(session) => session.expert_cache_stats(),
            Self::Safetensors(_) => None,
        }
    }

    fn generate_observed(
        &mut self,
        input: &[u32],
        limit: usize,
        format: Option<requests::ResponseFormat>,
        tokenizer: &Tokenizer,
        observe: impl FnMut(&candle::Tensor) -> candle::Result<()>,
        mut events: Option<requests::Events<std::io::Stderr>>,
    ) -> candle::Result<(
        Generation,
        Option<gguf_text::GenerationStats>,
        Option<JsonCompletion>,
    )> {
        if format == Some(requests::ResponseFormat::JsonObject) {
            return match self {
                Self::Gguf(session) => session
                    .generate_json_object_observed_with_stats(input, limit, tokenizer, observe)
                    .map(|(generation, stats, completion)| {
                        (generation, Some(stats), Some(completion))
                    }),
                Self::Safetensors(_) => candle::bail!("qwen4 JSON object requires a GGUF session"),
            };
        }
        match self {
            Self::Safetensors(session) => session
                .generate_observed(input, limit, observe)
                .map(|generation| (generation, None, None)),
            Self::Gguf(session) => session
                .generate_observed_with_tokens(input, limit, observe, |token| {
                    if let Some(events) = &mut events {
                        events.selected(token)?;
                    }
                    Ok(())
                })
                .map(|(generation, stats)| (generation, Some(stats), None)),
        }
    }

    fn reset(&mut self) -> candle::Result<()> {
        match self {
            Self::Safetensors(session) => {
                session.reset();
                Ok(())
            }
            Self::Gguf(session) => session.reset(),
        }
    }

    fn position(&self) -> usize {
        match self {
            Self::Safetensors(session) => session.position(),
            Self::Gguf(session) => session.position(),
        }
    }
}

struct LogitStage {
    directory: PathBuf,
    destination: PathBuf,
}

impl LogitStage {
    fn prepare(path: &Path) -> anyhow::Result<(BufWriter<File>, Self)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = path.file_name().context("expected a logits filename")?;
        let parent = path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .canonicalize()
            .with_context(|| format!("opening logits output directory for {}", path.display()))?;
        let destination = parent.join(name);
        match fs::symlink_metadata(&destination) {
            Ok(_) => anyhow::bail!("logits output already exists: {}", path.display()),
            Err(error) if error.kind() == ErrorKind::NotFound => (),
            Err(error) => return Err(error).context("checking logits output destination"),
        }
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let directory = parent.join(format!(
            ".candle-qwen4-logits-{}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory)?;
        let stage = Self {
            directory,
            destination,
        };
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(stage.payload())?;
        // Close the file before removing its staging directory on error.
        Ok((BufWriter::new(file), stage))
    }

    fn payload(&self) -> PathBuf {
        self.directory.join("rows.f32")
    }

    fn publish(self, mut writer: BufWriter<File>) -> anyhow::Result<()> {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::hard_link(self.payload(), &self.destination).with_context(|| {
            format!(
                "publishing logits without replacement: {}",
                self.destination.display()
            )
        })?;
        self.cleanup()
    }

    fn cleanup(&self) -> anyhow::Result<()> {
        for result in [
            fs::remove_file(self.payload()),
            fs::remove_dir(&self.directory),
        ] {
            if let Err(error) = result {
                if error.kind() != ErrorKind::NotFound {
                    return Err(error).context("cleaning logits staging directory");
                }
            }
        }
        Ok(())
    }
}

impl Drop for LogitStage {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

fn read_pin(path: &Path, limit: u64) -> anyhow::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds {limit} bytes",
        path.display()
    );
    Ok(bytes)
}

struct GenerationRun {
    answer: Generation,
    digests: Vec<String>,
    timings: Vec<u128>,
    gguf_stats: Option<gguf_text::GenerationStats>,
    format_completion: Option<JsonCompletion>,
}

fn read_shared_down_package(directory: &Path) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    Ok((
        read_pin(&directory.join("shared-down.gguf"), 2 * 1024 * 1024)?,
        read_pin(&directory.join("retained.safetensors"), 2 * 1024 * 1024)?,
    ))
}

fn with_fresh_request<T>(
    position: usize,
    index: u64,
    run: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    anyhow::ensure!(
        position == 0,
        "request {index} refused: context position is {position}"
    );
    run()
}

fn run_generation(
    session: &mut Session<'_>,
    input: &[u32],
    limit: usize,
    format: Option<requests::ResponseFormat>,
    tokenizer: &Tokenizer,
    mut record: Option<&mut BufWriter<File>>,
    events: Option<requests::Events<std::io::Stderr>>,
) -> anyhow::Result<GenerationRun> {
    let mut digests = Vec::new();
    let mut timings = Vec::new();
    let mut start = Instant::now();
    let (answer, gguf_stats, format_completion) = session.generate_observed(
        input,
        limit,
        format,
        tokenizer,
        |logits| {
            timings.push(start.elapsed().as_millis());
            let mut digest = Sha256::new();
            for value in logits.to_dtype(candle::DType::F32)?.to_vec1::<f32>()? {
                let bytes = value.to_le_bytes();
                digest.update(bytes);
                if let Some(writer) = &mut record {
                    writer.write_all(&bytes)?;
                }
            }
            digests.push(format!("{:x}", digest.finalize()));
            start = Instant::now();
            Ok(())
        },
        events,
    )?;
    Ok(GenerationRun {
        answer,
        digests,
        timings,
        gguf_stats,
        format_completion,
    })
}

fn check_cache_device(args: &Args) -> anyhow::Result<()> {
    anyhow::ensure!(
        !args.gguf_expert_cache || args.device == "cpu",
        "--gguf-expert-cache requires a base GGUF on CPU"
    );
    Ok(())
}

fn kv_storage(args: &Args) -> gguf_text::KvStorage {
    if args.gguf_kv_q8 {
        gguf_text::KvStorage::Q8_0
    } else if args.gguf_kv_f16 {
        gguf_text::KvStorage::F16
    } else {
        gguf_text::KvStorage::F32
    }
}

fn open_base_gguf(
    args: &Args,
    directory: &Path,
    limits: gguf_text::Limits,
) -> candle::Result<gguf_text::Model> {
    match (args.gguf_gsq_rco, args.gguf_expert_cache) {
        (true, cache) => {
            gguf_text::Model::open_gsq_rco_with_kv(directory, limits, kv_storage(args), cache)
        }
        (false, true) => gguf_text::Model::open_released_cached(directory, limits),
        (false, false) => gguf_text::Model::open_released(directory, limits),
    }
}

// A result returned after placement starts must propagate to the caller.
// Only an automatic request may select CPU for an unavailable device.
fn place_gguf(
    args: &Args,
    model: gguf_text::Model,
) -> anyhow::Result<(gguf_text::Model, &'static str, Option<serde_json::Value>)> {
    if args.device == "cpu" {
        return Ok((model, "cpu", None));
    }
    #[cfg(feature = "cuda")]
    {
        let device = match candle::Device::new_cuda(0) {
            Ok(device) => device,
            Err(err) if args.device == "auto" => {
                return Ok((
                    model,
                    "cpu",
                    Some(json!({"reason":format!("CUDA device unavailable: {err}")})),
                ));
            }
            Err(err) => return Err(err.into()),
        };
        if args.device == "auto" {
            let cap = args
                .gguf_vram_mib
                .map(|n| usize::try_from(u64::from(n) << 20))
                .transpose()?;
            let (model, plan) = if args.gguf_stream_experts {
                model.into_streaming_cuda(&device, cap)?
            } else {
                model.into_adaptive_cuda(&device, cap)?
            };
            let device = if plan.uses_cuda() { "cuda" } else { "cpu" };
            return Ok((model, device, Some(json!(plan))));
        }
        let model = if args.gguf_resident_experts {
            let options = gguf_text::ResidentOptions {
                fused_residual: args.gguf_fused_residual,
                gpu_routing: args.gguf_gpu_routing,
                batched_iq: args.gguf_batched_iq,
            };
            if args.gguf_expert_graph {
                model.into_resident_cuda_with_expert_graph(&device, options)?
            } else {
                model.into_resident_cuda_with(&device, options)?
            }
        } else {
            model.into_hybrid_cuda(&device)?
        };
        Ok((model, "cuda", None))
    }
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::ensure!(
            args.device == "auto",
            "rebuild the qwen4 example with --features cuda"
        );
        Ok((model, "cpu", Some(json!({"reason":"built without CUDA"}))))
    }
}

fn gguf_limits(args: &Args, context: usize) -> anyhow::Result<gguf_text::Limits> {
    anyhow::ensure!(
        !args.gguf_expert_graph || (args.device == "cuda" && context <= 6144),
        "expert graph requires explicit CUDA and at most 6144 positions"
    );
    anyhow::ensure!(
        !args.gguf_fused_residual || (args.gguf_resident_experts && context <= 6144),
        "--gguf-fused-residual requires resident experts and at most 6144 positions"
    );
    let max_context = if args.gguf_kv_q8 {
        gguf_text::MAX_Q8_CONTEXT
    } else {
        MAX_LONG_CONTEXT
    };
    let auto = args.device == "auto";
    anyhow::ensure!(
        !auto
            || (args.gguf_dir.is_some()
                && args.gguf_ptq1_expert.is_none()
                && !args.gguf_expert_cache),
        "--device auto requires a base GGUF without an expert cache or sidecar"
    );
    anyhow::ensure!(
        !args.gguf_stream_experts || auto,
        "--gguf-stream-experts requires --device auto"
    );
    anyhow::ensure!(
        args.gguf_vram_mib.is_none() || auto,
        "--gguf-vram-mib requires --device auto"
    );
    anyhow::ensure!(
        args.max_new_tokens <= 32 || ((args.gguf_resident_experts || auto) && args.gguf_long),
        "--max-new-tokens above 32 requires --gguf-long and resident or automatic placement"
    );
    anyhow::ensure!(
        !args.gguf_resident_experts
            || (args.device == "cuda"
                && args.gguf_gsq_rco
                && context <= max_context
                && (args.gguf_long || context <= 6144)),
        "--gguf-resident-experts requires --device cuda, --gguf-gsq-rco and --gguf-long above 6144 positions (max {max_context})"
    );
    let (chunk, bytes) = if args.gguf_long {
        const LONG_CHUNK: usize = 64;
        anyhow::ensure!(
            !args.gguf_kv_q8 || context > LONG_CHUNK,
            "--gguf-kv-q8 requires a context longer than {LONG_CHUNK} positions"
        );
        anyhow::ensure!(
            !args.gguf_kv_f16 || context <= gguf_text::MAX_F16_CONTEXT,
            "--gguf-kv-f16 is limited to {} positions because 128K citation accuracy regressed. Omit this flag to use F32.",
            gguf_text::MAX_F16_CONTEXT
        );
        anyhow::ensure!(
            !args.gguf_kv_f16 || context > LONG_CHUNK,
            "--gguf-kv-f16 requires a context longer than {LONG_CHUNK} positions"
        );
        anyhow::ensure!(
            !args.gguf_reuse_prefix
                || context.saturating_sub(args.max_new_tokens as usize) >= 2 * LONG_CHUNK,
            "--gguf-reuse-prefix needs room for at least {} prompt tokens plus --max-new-tokens",
            2 * LONG_CHUNK
        );
        anyhow::ensure!(
            (args.device == "cpu" || auto || args.gguf_resident_experts)
                && args.gguf_gsq_rco
                && args.gguf_ptq1_expert.is_none(),
            "--gguf-long requires base GSQ-RCO with CPU, auto, or CUDA with --gguf-resident-experts"
        );
        anyhow::ensure!(
            (1..=max_context).contains(&context),
            "--gguf-long requires --gguf-context between 1 and {max_context}"
        );
        let chunk = args.gguf_prefill_chunk.unwrap_or(LONG_CHUNK);
        anyhow::ensure!(
            chunk.is_power_of_two() && (LONG_CHUNK..=gguf_text::MAX_CUDA_PREFILL).contains(&chunk)
                && (args.gguf_prefill_chunk.is_none() || chunk <= context),
            "--gguf-prefill-chunk must be a power of two from {LONG_CHUNK} to {} and fit the context",
            gguf_text::MAX_CUDA_PREFILL
        );
        (chunk, 8usize << 30)
    } else {
        (GGUF_CHUNK_TOKENS, GGUF_MAX_BYTES)
    };
    Ok(gguf_text::Limits {
        max_tokens: context,
        max_chunk_tokens: chunk.min(context),
        max_bytes: bytes,
    })
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let limit = args.max_new_tokens as usize;
    let context_limit = args
        .gguf_context
        .or(args.bf16_context)
        .map_or(GENERATION_CONTEXT, |n| n as usize);
    let gguf_limits = gguf_limits(&args, context_limit)?;
    check_cache_device(&args)?;
    if args.device == "cuda" {
        anyhow::ensure!(
            args.gguf_dir.is_some() && args.gguf_ptq1_expert.is_none(),
            "Qwen4 hybrid CUDA requires a base GGUF without a PTQ1 sidecar"
        );
        anyhow::ensure!(
            cfg!(feature = "cuda"),
            "rebuild the qwen4 example with --features cuda"
        );
    }
    let mut stream = args
        .requests_jsonl
        .as_deref()
        .map(requests::open)
        .transpose()?;
    // As for later requests, start measuring only after a complete request
    // arrives. An interactive user may leave stdin idle for minutes.
    let first_request = stream
        .as_deref_mut()
        .map(|reader| {
            requests::read(reader, args.trace_request_events)?
                .context("expected at least one JSONL request")
        })
        .transpose()?;
    let start = Instant::now();
    let tokenizer = Tokenizer::load(
        &args.vocab,
        &args.inputs.join("checkpoint/tokenizer_config.json"),
    )?;
    let encode = |message: &str| -> anyhow::Result<_> {
        Ok(tokenizer.encode_prompt(
            &json!({
                "messages": [{"role": "user", "content": message}],
                "enable_thinking": false,
            })
            .to_string(),
        )?)
    };
    let prepare = |prompt: &str, document: Option<&[u8]>| -> anyhow::Result<_> {
        if let Some(bytes) = document {
            let (ids, evidence) = document::encode(
                bytes,
                prompt,
                args.document_integer,
                context_limit
                    .checked_sub(limit)
                    .context("generation exceeds the context limit")?,
                encode,
            )?;
            Ok((ids, Some(evidence)))
        } else {
            anyhow::ensure!(
                !args.document_integer,
                "--document-integer requires --document-file or a document on every JSONL request"
            );
            Ok((encode(prompt)?, None))
        }
    };
    let prepare_line = |request: requests::Request| {
        if request.response_format.is_some() {
            anyhow::ensure!(!args.gguf_reuse_prefix && !args.document_integer && limit <= 256, "JSON object response requires at most 256 decisions, prefix reuse and cited-integer mode disabled");
        }
        let (ids, evidence) = prepare(
            &request.prompt,
            request.document.as_deref().map(str::as_bytes),
        )?;
        Ok::<_, anyhow::Error>((ids, evidence, request.response_format, request.wire_sha256))
    };
    let (mut input, mut evidence, mut response_format, mut wire) =
        if let Some(request) = first_request {
            prepare_line(request)?
        } else {
            let file = args
                .document_file
                .as_deref()
                .map(|path| {
                    read_pin(path, document::MAX_BYTES)
                        .with_context(|| format!("reading {}", path.display()))
                })
                .transpose()?;
            let (ids, evidence) = prepare(
                args.prompt.as_deref().context("missing prompt")?,
                file.as_deref(),
            )?;
            (ids, evidence, None, None)
        };
    let serial_model = if args.shards.is_some() {
        let mut model = serial::Model::released_for_generation_with_context(
            SOURCE_LOCK,
            &read_pin(&args.inputs.join("checkpoint/config.json"), 1024 * 1024)?,
            &read_pin(
                &args.inputs.join("checkpoint-ple-constants.json"),
                1024 * 1024,
            )?,
            context_limit,
        )?;
        model.validate_generation(&input, limit)?;
        if let Some(directory) = &args.q8_shared_down_dir {
            let (packed, retained) = read_shared_down_package(directory)?;
            model = model.with_persisted_shared_down(&packed, &retained)?;
        }
        if let Some(directory) = &args.q8_shared_down_layer38_dir {
            let (packed, retained) = read_shared_down_package(directory)?;
            model = model.with_persisted_shared_down_layer(38, &packed, &retained)?;
        }
        Some(model)
    } else {
        gguf_limits.validate_generation(input.len(), limit)?;
        None
    };
    let mut record = args
        .record_logits
        .as_deref()
        .map(LogitStage::prepare)
        .transpose()?;
    let mut metadata_ms = start.elapsed().as_millis();
    let packed_layer_bytes: BTreeMap<_, _> = serial_model
        .iter()
        .flat_map(serial::Model::persisted_shared_down_weights)
        .collect();
    let start = Instant::now();
    let mut gguf_model;
    let (mut execution, mut placement) = ("cpu", None);
    let mut gguf_plan = None;
    let mut gguf_startup_bytes = None;
    let mut gguf_ternary_identity = None;
    let mut session = if let (Some(model), Some(shards)) = (serial_model.as_ref(), &args.shards) {
        Session::Safetensors(Box::new(model.start(shards)?))
    } else {
        let directory = args.gguf_dir.as_deref().context("missing GGUF directory")?;
        gguf_model = if let Some(sidecar) = &args.gguf_ptq1_expert {
            gguf_text::Model::open_gsq_rco_with_ternary_expert_profile(
                directory,
                sidecar,
                gguf_limits,
                args.gguf_ptq1_expert_id
                    .unwrap_or(gguf_text::Ptq1ExpertProfile::Expert90),
            )?
        } else {
            open_base_gguf(&args, directory, gguf_limits)?
        };
        if args.gguf_reuse_prefix {
            gguf_model = gguf_model.with_prompt_reuse()?;
        }
        (gguf_model, execution, placement) = place_gguf(&args, gguf_model)?;
        gguf_plan = Some(gguf_model.memory_plan());
        gguf_startup_bytes = gguf_model.startup_read_bytes();
        gguf_ternary_identity = gguf_model.ternary_expert_identity();
        Session::Gguf(Box::new(gguf_model.start()?))
    };
    let mut authentication_ms = start.elapsed().as_millis();
    let mut index = 0u64;
    loop {
        #[cfg(feature = "cuda")]
        let (cuda_before, graph_before) = match &session {
            Session::Gguf(inner) => (inner.cuda_stats(), inner.expert_graph_stats()),
            _ => (None, None),
        };
        let position_before = session.position();
        let first = if args.trace_request_context {
            with_fresh_request(position_before, index, || {
                let events = if let Some(digest) = wire.take() {
                    let Session::Gguf(inner) = &session else {
                        anyhow::bail!("request events require GGUF");
                    };
                    Some(requests::Events::acknowledge(
                        std::io::stderr(),
                        index,
                        digest,
                        &input,
                        position_before,
                        inner.prompt_cache_stats().is_some(),
                    )?)
                } else {
                    None
                };
                run_generation(
                    &mut session,
                    &input,
                    limit,
                    response_format,
                    &tokenizer,
                    record.as_mut().map(|(writer, _)| writer),
                    events,
                )
            })?
        } else {
            run_generation(
                &mut session,
                &input,
                limit,
                response_format,
                &tokenizer,
                record.as_mut().map(|(writer, _)| writer),
                None,
            )?
        };
        #[cfg(feature = "cuda")]
        let (cuda_first, graph_first) = match &session {
            Session::Gguf(inner) => (inner.cuda_stats(), inner.expert_graph_stats()),
            _ => (None, None),
        };
        let prefix = match &session {
            Session::Gguf(inner) => inner.prompt_cache_stats(),
            Session::Safetensors(_) => None,
        };
        let reused = prefix.map_or(0, |p| p.reused_tokens);
        let cache = session.expert_cache_stats();
        let projections = session.output_projection_stats();
        let replay = if args.verify_reset {
            let reset_started = Instant::now();
            session.reset()?;
            let reset_ms = reset_started.elapsed().as_millis();
            anyhow::ensure!(
                session
                    .output_projection_stats()
                    .is_none_or(|s| s == Default::default()),
                "reset retained output projection counts"
            );
            anyhow::ensure!(
                session
                    .expert_cache_stats()
                    .is_none_or(|s| s == Default::default()),
                "reset retained expert cache state"
            );
            let repeat = run_generation(
                &mut session,
                &input,
                limit,
                response_format,
                &tokenizer,
                None,
                None,
            )?;
            // A replay starts cold. Only prefill expert reads may grow on
            // CPU or partially offloaded cache hits.
            let mut expected = first.gguf_stats;
            if reused > 0 {
                let actual = repeat.gguf_stats.context("missing replay statistics")?;
                let before = &mut expected
                    .as_mut()
                    .context("missing prefix statistics")?
                    .expert_reads;
                anyhow::ensure!(
                    actual.expert_reads.prefill_bytes >= before.prefill_bytes,
                    "prefix hit read more experts than a cold replay"
                );
                before.prefill_bytes = actual.expert_reads.prefill_bytes;
                anyhow::ensure!(
                    matches!(&session, Session::Gguf(inner) if inner.prompt_cache_stats().is_some_and(|s|s.reused_tokens==0)),
                    "cold replay reused prompt tokens"
                );
            }
            anyhow::ensure!(
                first.answer == repeat.answer
                    && first.format_completion == repeat.format_completion
                    && first.digests == repeat.digests
                    && expected == repeat.gguf_stats
                    && session.output_projection_stats() == projections
                    && session.expert_cache_stats() == cache,
                "reset replay changed"
            );
            Some((reset_ms, repeat))
        } else {
            None
        };
        let answer = &first.answer;
        let text = if first
            .format_completion
            .as_ref()
            .is_some_and(|c| c.status == JsonStatus::Refused)
        {
            None
        } else {
            Some(tokenizer.decode(&answer.tokens)?)
        };
        if let Some((writer, stage)) = record.take() {
            stage.publish(writer)?;
        }
        let mut report = json!({
                "device": execution,
                "text": text,
                "prompt_token_ids": input,
                "generated_token_ids": answer.tokens,
                "stop_reason": if answer.stop_token.is_some() { "eos" } else if first.format_completion.as_ref().is_some_and(|c| c.reason == JsonReason::NoValidToken) { "json_refused" } else { "max_new_tokens" },
                "stop_token": answer.stop_token,
                "context_limit": context_limit,
                "max_new_tokens": limit,
                "forwarded_positions": session.position(),
                "reset_verified": args.verify_reset,
                "gguf_q4_k_m": args.gguf_dir.is_some() && !args.gguf_gsq_rco,
                "persisted_q8_shared_down": !packed_layer_bytes.is_empty(),
                "packed_shared_down_matmuls": answer.packed_shared_down_matmuls,
                "logits_sha256": first.digests,
                "metadata_ms": metadata_ms,
                "shard_authentication_ms": authentication_ms,
                "prefill_ms": first.timings.first(),
                "decode_step_ms": &first.timings[1..],
        });
        if let Some(completion) = &first.format_completion {
            report["format_completion"] = json!(completion);
        }
        #[cfg(feature = "cuda")]
        if let (Some(stats), Session::Gguf(inner)) = (cuda_first, &session) {
            if let Some(first) = graph_first {
                report["expert_graph"] = json!({"before":graph_before, "first":first,"total":inner.expert_graph_stats()});
            }
            report["cuda"] = json!({"first":stats, "total":inner.cuda_stats()});
            if stream.is_some() {
                report["cuda"]["before"] = json!(cuda_before);
            }
        }
        if let Some(plan) = &placement {
            report["device_request"] = json!("auto");
            report["placement"] = plan.clone();
        }
        if let Some(stats) = prefix {
            report["prompt_cache"] = json!(stats);
        }
        if !packed_layer_bytes.is_empty() {
            report["persisted_q8_layer_bytes"] = json!(packed_layer_bytes);
        }
        if let (Some(plan), Some(stats)) = (gguf_plan, first.gguf_stats) {
            let reads = stats.expert_reads;
            report["gguf_profile"] = json!({
                "output_projection": projections,
                "memory_plan": {
                    "required_bytes": plan.required_bytes,
                    "fixed_weight_bytes": plan.fixed_weight_bytes,
                    "committed_cache_bytes": plan.committed_cache_bytes,
                    "tentative_cache_bytes": plan.tentative_cache_bytes,
                    "peak_workspace_bytes": plan.peak_workspace_bytes,
                    "max_chunk_tokens": plan.max_chunk_tokens,
                },
                "packed_expert_reads": {
                    "prefill_bytes": reads.prefill_bytes,
                    "decode_bytes": reads.decode_bytes,
                },
                "warm_replay": replay.as_ref().map(|(reset_ms, repeat)| json!({
                    "reset_ms": reset_ms,
                    "prefill_ms": repeat.timings.first(),
                    "decode_step_ms": &repeat.timings[1..],
                })),
            });
        }
        if let Some(cache) = cache {
            report["gguf_profile"]["expert_cache"] = json!(cache);
        }
        if let Some(bytes) = gguf_startup_bytes {
            report["gguf_gsq_rco"] = json!(true);
            report["gguf_profile"]["startup_read_bytes"] = json!(bytes);
        }
        if let Some((layer, expert, sha256)) = gguf_ternary_identity {
            let stats = first
                .gguf_stats
                .context("missing PTQ1_0 expert dispatch statistics")?;
            report["gguf_ptq1_expert"] = json!({
                "identity": {"layer": layer, "expert": expert, "sha256": sha256},
                "prefill_route_rows": stats.ternary_prefill_route_rows,
                "decode_route_rows": stats.ternary_decode_route_rows,
                "prefill_dispatches": stats.ternary_prefill_dispatches,
                "decode_dispatches": stats.ternary_decode_dispatches,
            });
        }
        if args.gguf_long {
            let prefill_ms = first
                .timings
                .first()
                .copied()
                .context("missing prefill measurement")?;
            let decode_ms = first.timings[1..].iter().sum::<u128>();
            let rate = |n: usize, ms: u128| (ms > 0).then(|| n as f64 * 1000. / ms as f64);
            report["long_context"] = json!({
                "kv_storage": kv_storage(&args),
                "payload_limit_bytes": gguf_limits.max_bytes,
                "prompt_tokens": input.len(),
                "time_to_first_token_ms": metadata_ms + authentication_ms + prefill_ms,
                "prefill_tokens_per_second": rate(input.len()-reused,prefill_ms),
                "decode_tokens_per_second": rate(first.timings.len() - 1,decode_ms),
            });
        }
        if let (Some(evidence), Some(text)) = (evidence, text.as_deref()) {
            report["document"] = evidence.report(text);
            if args.document_integer {
                report["document"]["requested_format"] = json!("cited_integer");
            }
        }
        let Some(reader) = stream.as_deref_mut() else {
            println!("{report}");
            break;
        };
        report["request_index"] = json!(index);
        if args.trace_request_context {
            report["request_context"] = json!({
                "request_index": index,
                "position_before": position_before,
                "prefix_reuse_enabled": prefix.is_some(),
                "prefix_reuse_active": reused > 0,
                "prefix_reused_tokens": reused,
            });
        }
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{report}")?;
        stdout.flush()?;
        drop(stdout);
        index += 1;
        let Some(next) = requests::read(reader, args.trace_request_events)
            .with_context(|| format!("reading request {index}"))?
        else {
            break;
        };
        let start = Instant::now();
        (input, evidence, response_format, wire) =
            prepare_line(next).with_context(|| format!("encoding request {index}"))?;
        gguf_limits.validate_generation(input.len(), limit)?;
        if let Session::Gguf(inner) = &mut session {
            inner.reset_for_next_prompt()?;
        } else {
            anyhow::bail!("JSONL requires a GGUF session")
        }
        anyhow::ensure!(
            session.position() == 0
                && session
                    .output_projection_stats()
                    .is_some_and(|s| s == Default::default()),
            "session reset failed before request {index}"
        );
        authentication_ms = 0;
        metadata_ms = start.elapsed().as_millis();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_context_refuses_nonzero_before_running() -> anyhow::Result<()> {
        let mut position = 0;
        let mut processed = Vec::new();
        with_fresh_request(position, 0, || {
            processed.push(0);
            Ok(())
        })?;
        // Simulate a failed reset by retaining the prior sequence position.
        position = 7;
        let error = with_fresh_request(position, 1, || {
            processed.push(1);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "request 1 refused: context position is 7"
        );
        assert_eq!(processed, [0]);
        Ok(())
    }

    #[test]
    fn resident_requests_are_exclusive_and_local() {
        let base = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--gguf-dir",
            "weights",
            "--gguf-gsq-rco",
            "--gguf-context",
            "6144",
            "--gguf-long",
            "--device",
            "cuda",
            "--gguf-resident-experts",
            "--requests-jsonl",
            "-",
        ];
        assert!(Args::try_parse_from(base).is_ok());
        assert!(!Args::try_parse_from(base).unwrap().trace_request_events);
        let events =
            |flags: &[&str]| Args::try_parse_from(base.into_iter().chain(flags.iter().copied()));
        assert!(events(&["--trace-request-events"]).is_err());
        assert!(events(&["--trace-request-events", "--trace-request-context"]).is_err());
        assert!(events(&[
            "--trace-request-events",
            "--trace-request-context",
            "--verify-reset",
            "--gguf-reuse-prefix"
        ])
        .is_err());
        assert!(
            events(&[
                "--trace-request-events",
                "--trace-request-context",
                "--verify-reset"
            ])
            .unwrap()
            .trace_request_events
        );
        for flag in ["--prompt", "--document-file", "--record-logits"] {
            assert!(Args::try_parse_from(base.into_iter().chain([flag, "x"])).is_err());
        }
        let options = |skip| base.into_iter().filter(move |v| *v != skip);
        assert!(Args::try_parse_from(options("--gguf-long")).is_err());
        let no_resident = options("--gguf-resident-experts");
        let manual = Args::try_parse_from(no_resident.clone()).unwrap();
        assert!(gguf_limits(&manual, 6144).is_err());
        for dev in ["cpu", "auto"] {
            let params = no_resident
                .clone()
                .map(|v| if v == "cuda" { dev } else { v });
            let reuse = Args::try_parse_from(params.chain(["--gguf-reuse-prefix"])).unwrap();
            assert!(reuse.gguf_reuse_prefix && gguf_limits(&reuse, 6144).is_ok());
            let minimum = 128 + reuse.max_new_tokens as usize;
            assert!(gguf_limits(&reuse, minimum - 1).is_err());
            assert!(gguf_limits(&reuse, minimum).is_ok());
        }
    }

    fn parse_gguf(flags: &[&str]) -> Result<Args, clap::Error> {
        Args::try_parse_from(
            [
                "qwen4",
                "--inputs",
                "inputs",
                "--vocab",
                "vocab",
                "--prompt",
                "Hi",
                "--gguf-dir",
                "weights",
            ]
            .into_iter()
            .chain(flags.iter().copied()),
        )
    }

    #[test]
    fn single_integer_requests_are_opt_in_and_require_long_mode() -> anyhow::Result<()> {
        let flags = [
            "--document-file",
            "notes.txt",
            "--gguf-gsq-rco",
            "--gguf-long",
            "--gguf-context",
            "512",
        ];
        let ordinary = parse_gguf(&flags)?;
        assert!(!ordinary.document_integer);
        assert_eq!(ordinary.max_new_tokens, 4);
        assert!(parse_gguf(&["--document-integer"]).is_err());
        let mut cited = flags.to_vec();
        cited.push("--document-integer");
        let args = parse_gguf(&cited)?;
        assert!(args.document_integer);
        assert_eq!(args.max_new_tokens, 32);
        cited.extend(["--max-new-tokens", "4"]);
        assert_eq!(parse_gguf(&cited)?.max_new_tokens, 4);
        Ok(())
    }

    #[test]
    fn automatic_placement_requires_a_base_profile_and_owns_the_vram_limit() {
        let cap = ["--gguf-vram-mib", "10000"];
        assert!(parse_gguf(&["--gguf-vram-mib", "0"]).is_err());
        assert!(parse_gguf(&["--gguf-reuse-prefix"]).is_err());
        assert!(gguf_limits(&parse_gguf(&cap).unwrap(), 512).is_err());
        let auto = ["--device", "auto"];
        let args = parse_gguf(&[auto, cap].concat()).unwrap();
        assert_eq!(args.gguf_vram_mib, Some(10000));
        assert!(gguf_limits(&args, 512).is_ok());
        let parse = |extra: &[&str]| {
            parse_gguf(&[auto.as_slice(), &["--gguf-gsq-rco"], extra].concat()).unwrap()
        };
        for flags in [
            &["--gguf-ptq1-expert", "path"][..],
            &["--gguf-expert-cache"],
            &["--gguf-resident-experts"],
        ] {
            assert!(gguf_limits(&parse(flags), 512).is_err());
        }
    }

    #[test]
    fn longer_answers_require_an_admitted_long_profile_and_room_for_the_prompt() {
        let parse = |budget, profile: &[&str]| {
            let options = [
                "--gguf-gsq-rco",
                "--gguf-context",
                "512",
                "--max-new-tokens",
                budget,
            ];
            parse_gguf(&[profile, &options].concat())
        };
        let mode = ["--device", "cuda", "--gguf-resident-experts", "--gguf-long"];
        assert!(parse("0", &mode).is_err());
        assert!(parse("257", &mode).is_err());
        let limits = gguf_limits(&parse("256", &mode).unwrap(), 512).unwrap();
        assert!(limits.validate_generation(256, 256).is_ok());
        assert!(limits.validate_generation(257, 256).is_err());
        for profile in [&[][..], &["--gguf-long"], &mode[..2], &mode[..3]] {
            assert!(gguf_limits(&parse("32", profile).unwrap(), 512).is_ok());
            assert!(gguf_limits(&parse("33", profile).unwrap(), 512).is_err());
        }
    }

    #[test]
    fn expert_streaming_requires_adaptive_gsq() {
        let flag = "--gguf-stream-experts";
        assert!(parse_gguf(&[flag]).is_err());
        let mut flags = vec![
            "--gguf-gsq-rco",
            "--gguf-context",
            "131072",
            "--gguf-long",
            flag,
        ];
        let cpu = parse_gguf(&flags).unwrap();
        assert!(gguf_limits(&cpu, 131072).is_err());
        flags.extend(["--device", "auto"]);
        let gpu = parse_gguf(&flags).unwrap();
        assert!(gguf_limits(&gpu, 131072).is_ok());
        assert_eq!(json!(kv_storage(&gpu)), "f32");
    }

    #[test]
    fn f16_kv_is_explicit_paged_gsq_only() {
        let opt = "--gguf-kv-f16";
        assert!(parse_gguf(&[opt]).is_err());
        let profile = ["--gguf-gsq-rco", "--gguf-context", "131072", "--gguf-long"];
        let ordinary = parse_gguf(&profile).unwrap();
        assert_eq!(json!(kv_storage(&ordinary)), "f32");
        for device in ["cpu", "auto", "cuda"] {
            let mut flags = profile.to_vec();
            flags.extend([opt, "--device", device]);
            if device == "cuda" {
                flags.push("--gguf-resident-experts");
            }
            let compact = parse_gguf(&flags).unwrap();
            assert_eq!(json!(kv_storage(&compact)), "f16");
            assert!(gguf_limits(&compact, 64).is_err());
            assert!(gguf_limits(&compact, 65).is_ok());
            assert!(gguf_limits(&compact, 131_073).is_err());
            assert_eq!(gguf_limits(&compact, 65_536).unwrap().max_bytes, 8 << 30);
            assert!(gguf_limits(&compact, 65_537).is_err());
            assert!(gguf_limits(&compact, 131_072).is_err());
            flags.extend(["--gguf-ptq1-expert", "held"]);
            assert!(parse_gguf(&flags).is_err());
        }
    }

    #[test]
    fn q8_kv_alone_allows_gsq_256k() {
        let opt = "--gguf-kv-q8";
        assert!(parse_gguf(&[opt]).is_err());
        let profile = ["--gguf-gsq-rco", "--gguf-context", "262144", "--gguf-long"];
        assert!(gguf_limits(&parse_gguf(&profile).unwrap(), 262_144).is_err());
        for mode in ["cpu", "auto", "cuda"] {
            let mut flags = profile.to_vec();
            flags.extend([opt, "--device", mode]);
            if mode == "cuda" {
                flags.push("--gguf-resident-experts");
            }
            let args = parse_gguf(&flags).unwrap();
            assert_eq!(json!(kv_storage(&args)), "q8_0");
            assert!(gguf_limits(&args, 64).is_err());
            assert!(gguf_limits(&args, 65).is_ok());
            assert!(gguf_limits(&args, 131_073).is_ok());
            assert_eq!(gguf_limits(&args, 262_144).unwrap().max_bytes, 8 << 30);
            assert!(gguf_limits(&args, 262_145).is_err());
            flags.push("--gguf-kv-f16");
            assert!(parse_gguf(&flags).is_err());
        }
    }

    #[test]
    fn long_context_requires_base_gsq_or_resident_cuda() {
        let parse = parse_gguf;
        let normal = parse(&["--gguf-context", "512"]).unwrap();
        let small = gguf_limits(&normal, 512).unwrap();
        assert_eq!((small.max_chunk_tokens, small.max_bytes), (5, 5 << 30));
        assert!(parse(&["--gguf-long", "--gguf-context", "512"]).is_err());
        assert!(parse(&["--gguf-long", "--gguf-gsq-rco"]).is_err());
        assert!(parse(&["--document-file", "missing"]).is_err());
        let mode = ["--gguf-long", "--gguf-context", "65536", "--gguf-gsq-rco"];
        let resident = [
            "--gguf-long",
            "--gguf-context",
            "6144",
            "--gguf-gsq-rco",
            "--gguf-resident-experts",
        ];
        assert!(gguf_limits(&parse(&resident).unwrap(), 6144).is_err());
        let gpu = parse(&[resident.as_slice(), &["--device", "cuda"]].concat()).unwrap();
        assert!(!gpu.gguf_fused_residual);
        assert!(!gpu.gguf_gpu_routing);
        assert!(!gpu.gguf_batched_iq);
        assert!(!gpu.gguf_expert_graph);
        assert!(parse(&["--gguf-expert-graph"]).is_err());
        let graph = [
            resident.as_slice(),
            &[
                "--device",
                "cuda",
                "--gguf-gpu-routing",
                "--gguf-batched-iq",
                "--gguf-expert-graph",
            ],
        ]
        .concat();
        let opt = parse(&graph).unwrap();
        assert!(opt.gguf_expert_graph && gguf_limits(&opt, 6144).is_ok());
        assert!(gguf_limits(&opt, 6145).is_err());
        for other in ["--gguf-kv-f16", "--gguf-kv-q8", "--gguf-reuse-prefix"] {
            assert!(parse(&[graph.as_slice(), &[other]].concat()).is_err());
        }
        assert!(parse(&["--gguf-batched-iq"]).is_err());
        assert!(parse(&["--gguf-gpu-routing"]).is_err());
        let routed = parse(
            &[
                resident.as_slice(),
                &["--device", "cuda", "--gguf-gpu-routing"],
            ]
            .concat(),
        )
        .unwrap();
        assert!(routed.gguf_gpu_routing && gguf_limits(&routed, 6144).is_ok());
        assert!(parse(&["--gguf-fused-residual"]).is_err());
        let fused = parse(
            &[
                resident.as_slice(),
                &["--device", "cuda", "--gguf-fused-residual"],
            ]
            .concat(),
        )
        .unwrap();
        assert!(gguf_limits(&fused, 6144).is_ok());
        assert!(gguf_limits(&fused, 6145).is_err());
        assert_eq!(gguf_limits(&gpu, 6144).unwrap().max_chunk_tokens, 64);
        for chunk in [0, 63, 64, 96, 128, 256, 512, 1024, 2048, usize::MAX] {
            let number = chunk.to_string();
            let flags = [
                resident.as_slice(),
                &["--device", "cuda", "--gguf-prefill-chunk", &number],
            ]
            .concat();
            let explicit = parse(&flags).unwrap();
            if [64, 128, 256, 512, 1024].contains(&chunk) {
                assert_eq!(
                    gguf_limits(&explicit, 6144).unwrap().max_chunk_tokens,
                    chunk
                );
                assert!(gguf_limits(&explicit, chunk - 1).is_err());
            } else {
                assert!(gguf_limits(&explicit, 6144).is_err());
            }
            assert!(parse(&[flags.as_slice(), &["--gguf-reuse-prefix"]].concat()).is_err());
        }
        assert!(parse(&["--gguf-prefill-chunk", "128"]).is_err());
        assert!(gguf_limits(&gpu, 65_536).is_ok());
        assert!(gguf_limits(&gpu, 131_072).is_ok());
        assert!(gguf_limits(&gpu, 131_073).is_err());
        assert!(parse(&[resident.as_slice(), &["--gguf-expert-cache"]].concat()).is_err());
        assert!(parse(&[resident.as_slice(), &["--gguf-ptq1-expert", "x"]].concat()).is_err());
        assert!(parse(&["--gguf-resident-experts"]).is_err());
        let mut long = parse(&mode).unwrap();
        let cap = gguf_limits(&long, 65536).unwrap();
        assert_eq!((cap.max_chunk_tokens, cap.max_bytes), (64, 8 << 30));
        assert_eq!(gguf_limits(&long, 42).unwrap().max_chunk_tokens, 42);
        assert!(gguf_limits(&long, 65_537).is_ok());
        long.device = "auto".into();
        let wide = gguf_limits(&long, 131_072).unwrap();
        assert_eq!((wide.max_chunk_tokens, wide.max_bytes), (64, 8 << 30));
        assert!(wide.validate_generation(131_040, 32).is_ok());
        assert!(wide.validate_generation(131_041, 32).is_err());
        assert!(gguf_limits(&long, 131_073).is_err());
        long.device = "cuda".into();
        assert!(gguf_limits(&long, 512).is_err());
        assert!(parse(&[mode.as_slice(), &["--gguf-ptq1-expert", "sidecar"]].concat()).is_err());
        assert!(parse(&[mode.as_slice(), &["--retrieve"]].concat()).is_err());
        assert!(
            parse(&[mode.as_slice(), &["--document-file", "doc", "--retrieve"]].concat()).is_err()
        );
    }

    #[test]
    fn expert_cache_requires_base_cpu_gguf() {
        let args = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--prompt",
            "Hi",
            "--gguf-expert-cache",
        ];
        let q4 = Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"])).unwrap();
        assert!(q4.gguf_expert_cache && !q4.gguf_gsq_rco && check_cache_device(&q4).is_ok());
        let gsq = Args::try_parse_from(args.into_iter().chain([
            "--gguf-dir",
            "weights",
            "--gguf-gsq-rco",
        ]))
        .unwrap();
        assert!(gsq.gguf_expert_cache && gsq.gguf_gsq_rco && check_cache_device(&gsq).is_ok());
        let Err(error) = open_base_gguf(
            &gsq,
            Path::new("cache-admission-must-not-open"),
            gguf_text::Limits {
                max_tokens: 32,
                max_chunk_tokens: 5,
                max_bytes: 1 << 30,
            },
        ) else {
            panic!("accepted a GSQ-RCO cache without its memory reserve")
        };
        assert!(error
            .to_string()
            .contains("GSQ-RCO committed and staged experts"));
        let cuda = Args::try_parse_from(args.into_iter().chain([
            "--gguf-dir",
            "weights",
            "--gguf-gsq-rco",
            "--device",
            "cuda",
        ]))
        .unwrap();
        assert!(check_cache_device(&cuda).is_err());
        assert!(Args::try_parse_from(args.into_iter().chain(["--shards", "weights"])).is_err());
        for extra in [
            &["--gguf-gsq-rco", "--gguf-ptq1-expert", "sidecar"][..],
            &[
                "--gguf-gsq-rco",
                "--gguf-ptq1-expert",
                "sidecar",
                "--gguf-ptq1-expert-id",
                "90",
            ],
        ] {
            assert!(Args::try_parse_from(
                args.into_iter()
                    .chain(["--gguf-dir", "weights"])
                    .chain(extra.iter().copied())
            )
            .is_err());
        }
    }

    #[test]
    fn mixed_gguf_profile_requires_the_gguf_directory() {
        let args = [
            "qwen4", "--inputs", "inputs", "--vocab", "vocab", "--prompt", "Say OK.",
        ];
        let parse = |flags| Args::try_parse_from(args.into_iter().chain(flags));
        let Err(error) = parse(["--shards", "weights", "--gguf-gsq-rco"]) else {
            panic!("accepted GSQ-RCO with Safetensors");
        };
        assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
        assert!(
            parse(["--gguf-dir", "weights", "--gguf-gsq-rco"])
                .unwrap()
                .gguf_gsq_rco
        );
        assert!(
            !Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"]))
                .unwrap()
                .gguf_gsq_rco
        );
    }

    #[test]
    fn ternary_expert_requires_the_explicit_gsq_rco_profile() {
        let args = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--prompt",
            "Say OK.",
            "--gguf-ptq1-expert",
            "expert.ptq1",
        ];
        assert!(Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"])).is_err());
        assert!(Args::try_parse_from(args.into_iter().chain(["--shards", "weights"])).is_err());
        assert!(Args::try_parse_from(args.into_iter().chain([
            "--gguf-dir",
            "weights",
            "--gguf-gsq-rco",
        ]))
        .is_ok());
    }

    #[test]
    fn ternary_expert_selector_requires_a_sidecar_and_an_admitted_id() {
        let args = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--prompt",
            "Say OK.",
            "--gguf-dir",
            "weights",
            "--gguf-gsq-rco",
        ];
        assert!(
            Args::try_parse_from(args.into_iter().chain(["--gguf-ptq1-expert-id", "103"])).is_err()
        );
        let with_sidecar = args
            .into_iter()
            .chain(["--gguf-ptq1-expert", "expert.ptq1"]);
        assert!(Args::try_parse_from(with_sidecar.clone())
            .unwrap()
            .gguf_ptq1_expert_id
            .is_none());
        assert!(
            Args::try_parse_from(with_sidecar.clone().chain(["--gguf-ptq1-expert-id", "104"]))
                .is_err()
        );
        let selected =
            Args::try_parse_from(with_sidecar.chain(["--gguf-ptq1-expert-id", "103"])).unwrap();
        assert_eq!(
            selected.gguf_ptq1_expert_id,
            Some(gguf_text::Ptq1ExpertProfile::Expert103)
        );
    }

    #[test]
    fn second_packed_layer_requires_the_original_package() {
        let args = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--prompt",
            "Say OK.",
            "--q8-shared-down-layer38-dir",
            "layer38",
        ];
        let serial = args.into_iter().chain(["--shards", "weights"]);
        let Err(err) = Args::try_parse_from(serial.clone()) else {
            panic!("accepted layer 38 without the canonical layer-39 package");
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        assert!(Args::try_parse_from(serial.chain(["--q8-shared-down-dir", "layer39"])).is_ok());
        let Err(err) = Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"]))
        else {
            panic!("accepted a Safetensors sidecar with GGUF");
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn context_override_requires_the_gguf_source() {
        let args = [
            "qwen4",
            "--inputs",
            "inputs",
            "--vocab",
            "vocab",
            "--prompt",
            "Say OK.",
            "--gguf-context",
            "256",
        ];
        let Err(err) = Args::try_parse_from(args.into_iter().chain(["--shards", "weights"])) else {
            panic!("accepted a GGUF context override with Safetensors");
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
        let parsed =
            Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"])).unwrap();
        assert_eq!(parsed.gguf_context, Some(256));
    }

    #[test]
    fn bf16_context_override_is_bounded_and_requires_dense_safetensors() {
        let args = [
            "qwen4", "--inputs", "inputs", "--vocab", "vocab", "--prompt", "Say OK.",
        ];
        let shards = args.into_iter().chain(["--shards", "weights"]);
        let parsed = Args::try_parse_from(shards.clone().chain(["--bf16-context", "48"])).unwrap();
        assert_eq!(parsed.bf16_context, Some(48));
        for refused in ["31", "49"] {
            assert!(
                Args::try_parse_from(shards.clone().chain(["--bf16-context", refused])).is_err()
            );
        }
        assert!(Args::try_parse_from(shards.chain([
            "--bf16-context",
            "48",
            "--q8-shared-down-dir",
            "layer39"
        ]))
        .is_err());
        assert!(Args::try_parse_from(args.into_iter().chain([
            "--bf16-context",
            "48",
            "--gguf-dir",
            "weights"
        ]))
        .is_err());
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> anyhow::Result<Self> {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "candle-qwen4-test-{}-{now}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir)?;
            Ok(Self(dir))
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_file(self.0.join("logits.f32"));
            let _ = fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn complete_logit_record_publishes_exact_bytes() -> anyhow::Result<()> {
        let dir = TestDir::new()?;
        let path = dir.0.join("logits.f32");
        let (mut writer, stage) = LogitStage::prepare(&path)?;
        let stage_dir = stage.directory.clone();
        let row = [1.25f32.to_le_bytes(), (-0.5f32).to_le_bytes()].concat();
        writer.write_all(&row)?;
        assert!(!path.exists());
        stage.publish(writer)?;
        assert_eq!(fs::read(&path)?, row);
        assert!(!stage_dir.exists());
        Ok(())
    }

    #[test]
    fn abandoned_logit_record_leaves_no_artifacts() -> anyhow::Result<()> {
        let dir = TestDir::new()?;
        let path = dir.0.join("logits.f32");
        let mut record = LogitStage::prepare(&path)?;
        record.0.write_all(&1f32.to_le_bytes())?;
        record.0.flush()?;
        drop(record);
        assert!(fs::read_dir(&dir.0)?.next().is_none());
        Ok(())
    }

    #[test]
    fn logit_record_preserves_existing_and_racing_outputs() -> anyhow::Result<()> {
        let dir = TestDir::new()?;
        let path = dir.0.join("logits.f32");
        let (mut writer, stage) = LogitStage::prepare(&path)?;
        let stage_dir = stage.directory.clone();
        fs::write(&path, b"another writer")?;
        writer.write_all(&1f32.to_le_bytes())?;
        assert!(stage.publish(writer).is_err());
        assert!(LogitStage::prepare(&path).is_err());
        assert_eq!(fs::read(&path)?, b"another writer");
        assert!(!stage_dir.exists());
        Ok(())
    }
}
