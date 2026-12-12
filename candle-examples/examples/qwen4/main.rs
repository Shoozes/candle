use anyhow::Context;
use candle_transformers::models::qwen4::{
    gguf_text,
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

const SOURCE_LOCK: &[u8] = include_bytes!("../../../docs/qwen4/sources.lock.json");
const GGUF_CHUNK_TOKENS: usize = 5;
const GGUF_MAX_BYTES: usize = 5 * 1024 * 1024 * 1024;

#[derive(Parser)]
#[command(about = "Run bounded greedy Qwen4-35B-A3B text generation")]
struct Args {
    /// Hybrid CUDA offloads shared experts, PLE hash/convolution and the output head.
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "cuda"])]
    device: String,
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
    /// Trial a session-local 1 GiB routed expert cache on Q4_K_M CPU.
    #[arg(
        long,
        requires = "gguf_dir",
        conflicts_with_all = ["shards", "gguf_gsq_rco", "gguf_ptq1_expert", "gguf_ptq1_expert_id"]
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
    #[arg(long)]
    prompt: String,
    /// Prompt tokens plus this budget must fit in the selected context.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=32))]
    max_new_tokens: u32,
    /// Replay in the same session and compare the answer and each decision's logits.
    #[arg(long)]
    verify_reset: bool,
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
        observe: impl FnMut(&candle::Tensor) -> candle::Result<()>,
    ) -> candle::Result<(Generation, Option<gguf_text::GenerationStats>)> {
        match self {
            Self::Safetensors(session) => session
                .generate_observed(input, limit, observe)
                .map(|generation| (generation, None)),
            Self::Gguf(session) => session
                .generate_observed_with_stats(input, limit, observe)
                .map(|(generation, stats)| (generation, Some(stats))),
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
}

fn read_shared_down_package(directory: &Path) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    Ok((
        read_pin(&directory.join("shared-down.gguf"), 2 * 1024 * 1024)?,
        read_pin(&directory.join("retained.safetensors"), 2 * 1024 * 1024)?,
    ))
}

fn run_generation(
    session: &mut Session<'_>,
    input: &[u32],
    limit: usize,
    mut record: Option<&mut BufWriter<File>>,
) -> anyhow::Result<GenerationRun> {
    let mut digests = Vec::new();
    let mut timings = Vec::new();
    let mut start = Instant::now();
    let (answer, gguf_stats) = session.generate_observed(input, limit, |logits| {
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
    })?;
    Ok(GenerationRun {
        answer,
        digests,
        timings,
        gguf_stats,
    })
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        !args.gguf_expert_cache || args.device == "cpu",
        "--gguf-expert-cache requires Q4_K_M on CPU"
    );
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
    let start = Instant::now();
    let tokenizer = Tokenizer::load(
        &args.vocab,
        &args.inputs.join("checkpoint/tokenizer_config.json"),
    )?;
    let input = tokenizer.encode_prompt(
        &json!({
            "messages": [{"role": "user", "content": args.prompt}],
            "enable_thinking": false,
        })
        .to_string(),
    )?;
    let limit = args.max_new_tokens as usize;
    let context_limit = args
        .gguf_context
        .or(args.bf16_context)
        .map_or(GENERATION_CONTEXT, |n| n as usize);
    let gguf_limits = gguf_text::Limits {
        max_tokens: context_limit,
        max_chunk_tokens: GGUF_CHUNK_TOKENS.min(context_limit),
        max_bytes: GGUF_MAX_BYTES,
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
    let metadata_ms = start.elapsed().as_millis();
    let packed_layer_bytes: BTreeMap<_, _> = serial_model
        .iter()
        .flat_map(serial::Model::persisted_shared_down_weights)
        .collect();
    let start = Instant::now();
    let mut gguf_model;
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
        } else if args.gguf_gsq_rco {
            gguf_text::Model::open_gsq_rco(directory, gguf_limits)?
        } else if args.gguf_expert_cache {
            gguf_text::Model::open_released_cached(directory, gguf_limits)?
        } else {
            gguf_text::Model::open_released(directory, gguf_limits)?
        };
        #[cfg(feature = "cuda")]
        if args.device == "cuda" {
            gguf_model = gguf_model.into_hybrid_cuda(&candle::Device::new_cuda(0)?)?;
        }
        gguf_plan = Some(gguf_model.memory_plan());
        gguf_startup_bytes = gguf_model.startup_read_bytes();
        gguf_ternary_identity = gguf_model.ternary_expert_identity();
        Session::Gguf(Box::new(gguf_model.start()?))
    };
    let authentication_ms = start.elapsed().as_millis();
    let first = run_generation(
        &mut session,
        &input,
        limit,
        record.as_mut().map(|(writer, _)| writer),
    )?;
    #[cfg(feature = "cuda")]
    let cuda_first = match &session {
        Session::Gguf(inner) => inner.cuda_stats(),
        _ => None,
    };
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
        let repeat = run_generation(&mut session, &input, limit, None)?;
        anyhow::ensure!(
            first.answer == repeat.answer
                && first.digests == repeat.digests
                && first.gguf_stats == repeat.gguf_stats
                && session.output_projection_stats() == projections
                && session.expert_cache_stats() == cache,
            "reset replay changed"
        );
        Some((reset_ms, repeat))
    } else {
        None
    };
    let answer = &first.answer;
    let text = tokenizer.decode(&answer.tokens)?;
    if let Some((writer, stage)) = record {
        stage.publish(writer)?;
    }
    let mut report = json!({
            "device": args.device,
            "text": text,
            "prompt_token_ids": input,
            "generated_token_ids": answer.tokens,
            "stop_reason": if answer.stop_token.is_some() { "eos" } else { "max_new_tokens" },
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
    #[cfg(feature = "cuda")]
    if let (Some(stats), Session::Gguf(inner)) = (cuda_first, &session) {
        report["cuda"] = json!({"first":stats, "total":inner.cuda_stats()});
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
    println!("{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_cache_requires_q4() {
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
        assert!(Args::try_parse_from(args.into_iter().chain(["--gguf-dir", "weights"])).is_ok());
        assert!(Args::try_parse_from(args.into_iter().chain(["--shards", "weights"])).is_err());
        for extra in [
            &["--gguf-gsq-rco"][..],
            &["--gguf-ptq1-expert", "sidecar"],
            &["--gguf-ptq1-expert-id", "90"],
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
