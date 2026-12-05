use candle_transformers::models::qwen4::{
    model::serial::{Generation, Model, Session, GENERATION_CONTEXT},
    tokenizer::Tokenizer,
};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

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
    /// Write the decision rows in little-endian F32 to a new file for parity comparison.
    #[arg(long)]
    record_logits: Option<PathBuf>,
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
    let metadata_ms = start.elapsed().as_millis();
    let start = Instant::now();
    let mut session = model.start(&args.shards)?;
    let authentication_ms = start.elapsed().as_millis();
    let mut record = args
        .record_logits
        .as_ref()
        .map(|p| OpenOptions::new().write(true).create_new(true).open(p))
        .transpose()?
        .map(BufWriter::new);
    let (answer, logits, timings) = run_generation(&mut session, &input, limit, record.as_mut())?;
    if let Some(mut record) = record {
        record.flush()?;
    }
    if args.verify_reset {
        session.reset();
        let (repeat, repeat_logits, _) = run_generation(&mut session, &input, limit, None)?;
        anyhow::ensure!(
            answer == repeat && logits == repeat_logits,
            "reset replay changed"
        );
    }
    let text = tokenizer.decode(&answer.tokens)?;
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
