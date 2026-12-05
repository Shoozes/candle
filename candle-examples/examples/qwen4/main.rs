use anyhow::Context;
use candle_transformers::models::qwen4::{
    model::serial::{Generation, Model, Session, GENERATION_CONTEXT},
    tokenizer::Tokenizer,
};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const SOURCE_LOCK: &[u8] = include_bytes!("../../../docs/qwen4/sources.lock.json");

#[derive(Parser)]
#[command(about = "Run bounded greedy Qwen4-35B-A3B text generation on CPU")]
struct Args {
    /// Pinned directory containing all 33 Safetensors shards.
    #[arg(long)]
    shards: PathBuf,
    /// Pinned intake directory containing checkpoint files and PLE constants.
    #[arg(long)]
    inputs: PathBuf,
    /// Pinned tiktoken.model file.
    #[arg(long)]
    vocab: PathBuf,
    /// One user message, encoded with thinking disabled.
    #[arg(long)]
    prompt: String,
    /// Prompt tokens plus this budget must fit in 32 positions.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=32))]
    max_new_tokens: u32,
    /// Replay in the same session and compare the answer and each decision's logits.
    #[arg(long)]
    verify_reset: bool,
    /// Directory with the pinned layer-39 shared-down.gguf and retained.safetensors.
    #[arg(long)]
    q8_shared_down_dir: Option<PathBuf>,
    /// Publish the complete little-endian F32 decision rows to a new parity file.
    #[arg(long)]
    record_logits: Option<PathBuf>,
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

fn run_generation(
    session: &mut Session<'_>,
    input: &[u32],
    limit: usize,
    mut record: Option<&mut BufWriter<File>>,
) -> anyhow::Result<(Generation, Vec<String>, Vec<u128>)> {
    let mut digests = Vec::new();
    let mut timings = Vec::new();
    let mut start = Instant::now();
    let output = session.generate_observed(input, limit, |logits| {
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
    Ok((output, digests, timings))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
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
    let mut model = Model::released_for_generation(
        SOURCE_LOCK,
        &read_pin(&args.inputs.join("checkpoint/config.json"), 1024 * 1024)?,
        &read_pin(
            &args.inputs.join("checkpoint-ple-constants.json"),
            1024 * 1024,
        )?,
    )?;
    let limit = args.max_new_tokens as usize;
    model.validate_generation(&input, limit)?;
    if let Some(directory) = &args.q8_shared_down_dir {
        model = model.with_persisted_shared_down(
            &read_pin(&directory.join("shared-down.gguf"), 2 * 1024 * 1024)?,
            &read_pin(&directory.join("retained.safetensors"), 2 * 1024 * 1024)?,
        )?;
    }
    let mut record = args
        .record_logits
        .as_deref()
        .map(LogitStage::prepare)
        .transpose()?;
    let metadata_ms = start.elapsed().as_millis();
    let start = Instant::now();
    let mut session = model.start(&args.shards)?;
    let authentication_ms = start.elapsed().as_millis();
    let (answer, logits, timings) = run_generation(
        &mut session,
        &input,
        limit,
        record.as_mut().map(|(writer, _)| writer),
    )?;
    if args.verify_reset {
        session.reset();
        let (repeat, repeat_logits, _) = run_generation(&mut session, &input, limit, None)?;
        anyhow::ensure!(
            answer == repeat && logits == repeat_logits,
            "reset replay changed"
        );
    }
    let text = tokenizer.decode(&answer.tokens)?;
    if let Some((writer, stage)) = record {
        stage.publish(writer)?;
    }
    println!(
        "{}",
        json!({
            "text": text,
            "prompt_token_ids": input,
            "generated_token_ids": answer.tokens,
            "stop_reason": if answer.stop_token.is_some() { "eos" } else { "max_new_tokens" },
            "stop_token": answer.stop_token,
            "context_limit": GENERATION_CONTEXT,
            "max_new_tokens": limit,
            "forwarded_positions": session.position(),
            "reset_verified": args.verify_reset,
            "persisted_q8_shared_down": args.q8_shared_down_dir.is_some(),
            "packed_shared_down_matmuls": answer.packed_shared_down_matmuls,
            "logits_sha256": logits,
            "metadata_ms": metadata_ms,
            "shard_authentication_ms": authentication_ms,
            "prefill_ms": timings.first(),
            "decode_step_ms": &timings[1..],
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
