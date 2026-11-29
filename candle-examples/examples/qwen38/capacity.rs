use super::*;
use serde_json::json;
use std::time::Instant;

const OUTPUT: u32 = 32;
const COUNT: &str = "Ignore the preceding filler. Output the integers from one to one hundred in order as decimal digits and commas. Keep counting without explanation:";

fn env_path(key: &str) -> Result<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .with_context(|| format!("set {key}"))
}

fn reset(model: &mut Decoder) {
    match model {
        Decoder::Cpu(model) => model.reset(),
        #[cfg(feature = "cuda")]
        Decoder::Cuda(model) => model.reset(),
    }
}

fn position(model: &Decoder) -> usize {
    match model {
        Decoder::Cpu(model) => model.position(),
        #[cfg(feature = "cuda")]
        Decoder::Cuda(model) => model.position(),
    }
}

fn cancel_text(
    model: &mut Decoder,
    tokens: &[u32],
    stop: &mut dyn FnMut() -> bool,
) -> candle::Result<Vec<f32>> {
    match model {
        Decoder::Cpu(model) => model.prefill_with_cancel(tokens, stop),
        #[cfg(feature = "cuda")]
        Decoder::Cuda(model) => model.prefill_with_cancel(tokens, stop),
    }
}

fn cancel_image(
    model: &mut Decoder,
    prefix: &[u32],
    embeddings: &ImageEmbeddings,
    suffix: &[u32],
    stop: &mut dyn FnMut() -> bool,
) -> candle::Result<Vec<f32>> {
    match model {
        Decoder::Cpu(model) => model.prefill_image_with_cancel(prefix, embeddings, suffix, stop),
        #[cfg(feature = "cuda")]
        Decoder::Cuda(model) => model.prefill_image_with_cancel(prefix, embeddings, suffix, stop),
    }
}

fn fitted_prompt(assets: &prompt::PromptAssets, image: bool, target: usize) -> Result<Vec<u32>> {
    let base = assets.encode(COUNT, image)?.len();
    let repeats = target
        .checked_sub(base)
        .context("prompt cannot fit capacity fixture")?;
    for delta in -4isize..=4 {
        let Some(n) = repeats.checked_add_signed(delta) else {
            continue;
        };
        let text = format!("Filler:{}\n\n{COUNT}", " alpha".repeat(n));
        let input = assets.encode(&text, image)?;
        if input.len() == target {
            return Ok(input);
        }
    }
    bail!("fixture could not form exactly {target} input tokens")
}

fn same_logits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(l, r)| l.to_bits() == r.to_bits())
}

fn token_sha(tokens: &[u32]) -> String {
    let mut digest = Sha256::new();
    for token in tokens {
        digest.update(token.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

#[test]
#[ignore = "loads the pinned 27B GGUF and BF16 projector in a bounded qualification Job"]
fn practical_capacity() -> Result<()> {
    let mode = std::env::var("QWEN38_CAPACITY_DEVICE")?;
    let device = match mode.as_str() {
        "cpu" => DeviceChoice::Cpu.open()?,
        "cuda" => DeviceChoice::Cuda.open()?,
        _ => bail!("QWEN38_CAPACITY_DEVICE must be cpu or cuda"),
    };
    let limits = Profile::Practical.limits();
    let load_start = Instant::now();
    let assets = prompt::PromptAssets::load(&env_path("QWEN38_TOKENIZER_DIR")?)?;
    let mut artifact = admit_model(&env_path("QWEN38_27B_GGUF")?)?;
    let projector = load_projector(
        &env_path("QWEN38_27B_MMPROJ")?,
        artifact.config.hidden_size,
        limits,
    )?;
    let mut model = Decoder::load(&mut artifact, &device, limits)?;
    device.synchronize()?;
    println!("capacity_load={}ms", load_start.elapsed().as_millis());

    let short_ids = assets.encode("What is two plus two? Answer with one digit.", false)?;
    let reference = model.prefill(&short_ids, None, &[])?;
    ensure!(greedy(&reference)? == 19, "short parity control changed");
    reset(&mut model);

    let text = fitted_prompt(&assets, false, limits.context - OUTPUT as usize)?;
    let mut polls = 0;
    let cancellation = cancel_text(&mut model, &text, &mut || {
        polls += 1;
        polls == 8
    })
    .unwrap_err();
    ensure!(
        cancellation.to_string().contains("cancelled") && position(&model) == 0 && polls == 8,
        "text cancellation did not clear the session after partial prefill"
    );
    println!(
        "capacity_cancel=text polls={polls} position={}",
        position(&model)
    );

    let images = env_path("QWEN38_CAPACITY_IMAGES")?;
    for (name, file, width, height, new_tokens) in [
        ("text_limit", None, 0, 0, OUTPUT),
        ("square_limit", Some("square.png"), 512, 512, OUTPUT),
        ("portrait", Some("portrait.png"), 256, 384, 4),
        ("landscape", Some("landscape.jpg"), 384, 256, 4),
    ] {
        let image_start = Instant::now();
        let image = file
            .map(|file| picture::load(&images.join(file), limits.image_rows))
            .transpose()?;
        let (projected, info) = if let Some(rgb) = image {
            ensure!(
                rgb.dimensions() == (width, height),
                "{name} has unexpected resized dimensions"
            );
            let (embedding, info) = project(&projector, &rgb)?;
            (Some(embedding), Some(info))
        } else {
            (None, None)
        };
        let image_ms = image_start.elapsed().as_millis();
        let rows = info.as_ref().map(|info| info.projected_rows);
        let input = match name {
            "text_limit" => text.clone(),
            "square_limit" => fitted_prompt(
                &assets,
                true,
                limits.context - OUTPUT as usize - rows.context("missing image")? + 1,
            )?,
            _ => assets.encode(
                "Which color is in the top-left corner? Answer with one word.",
                true,
            )?,
        };
        let (prefix, suffix) = prompt::split_image(&input, info.is_some())?;
        check_context(input.len(), rows, new_tokens as usize, limits)?;
        let prefill_positions = prefix.len() + suffix.len() + rows.unwrap_or(0);
        if new_tokens == OUTPUT {
            ensure!(prefill_positions + new_tokens as usize == limits.context);
            let excess =
                check_context(input.len(), rows, new_tokens as usize + 1, limits).unwrap_err();
            ensure!(excess.to_string().contains("512-token profile"));
        }
        if name == "square_limit" {
            let mut polls = 0;
            let cancel_after = prefix.len() + 4;
            let cancellation = cancel_image(
                &mut model,
                prefix,
                projected.as_ref().context("missing embedding")?,
                suffix,
                &mut || {
                    polls += 1;
                    polls == cancel_after
                },
            )
            .unwrap_err();
            ensure!(
                cancellation.to_string().contains("cancelled")
                    && position(&model) == 0
                    && polls == cancel_after,
                "image cancellation did not clear the session after partial image prefill"
            );
            println!(
                "capacity_cancel=image polls={polls} position={}",
                position(&model)
            );
        }
        let prefill_start = Instant::now();
        let logits = model.prefill(prefix, projected.as_ref(), suffix)?;
        device.synchronize()?;
        let prefill_ms = prefill_start.elapsed().as_millis();
        ensure!(position(&model) == prefill_positions);
        let decode_start = Instant::now();
        let (generated, stop) = generate(&mut model, logits, &assets, new_tokens)?;
        device.synchronize()?;
        let decode_ms = decode_start.elapsed().as_millis();
        ensure!(!generated.is_empty(), "{name} produced no output");
        let mut overflow_refused = false;
        if new_tokens == OUTPUT {
            ensure!(
                generated.len() == OUTPUT as usize && stop == "max_new_tokens",
                "{name} stopped before the output boundary"
            );
            let last = *generated.last().context("missing last token")?;
            model.decode(last)?;
            ensure!(position(&model) == limits.context);
            let overflow = model.decode(last).unwrap_err();
            ensure!(
                overflow.to_string().contains("position") && position(&model) == limits.context,
                "decode past the boundary did not preserve the session"
            );
            overflow_refused = true;
        }
        let answer = assets
            .tokenizer
            .decode(&generated, true)
            .map_err(anyhow::Error::msg)?;
        println!(
            "capacity_case={}",
            json!({"name":name,"input_sha256":token_sha(&input),"image":info,
            "prefill_positions":prefill_positions,"final_position":position(&model),"generated_ids":generated,
            "answer":answer,"stop":stop,"overflow_refused":overflow_refused,"image_ms":image_ms,
            "prefill_ms":prefill_ms,"decode_ms":decode_ms})
        );
        reset(&mut model);
        ensure!(position(&model) == 0);
    }
    let replay = model.prefill(&short_ids, None, &[])?;
    ensure!(
        same_logits(&reference, &replay),
        "short logits changed after cancellation and repeated sessions"
    );
    device.synchronize()?;
    println!("capacity_replay=bit_exact");
    Ok(())
}
