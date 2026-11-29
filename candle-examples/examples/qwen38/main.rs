use anyhow::{bail, ensure, Context, Result};
use candle::Device;
#[cfg(feature = "cuda")]
use candle_transformers::models::qwen35::cpu::HybridGpuModel;
use candle_transformers::models::qwen35::{
    admission::{AdmissionLimits, Artifact},
    cpu::CpuModel,
    vision::{ImageEmbeddings, ImageProjector},
};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

mod picture;
mod prompt;

const MODEL_BYTES: u64 = 17_743_780_512;
const MODEL_SHA: &str = "770b1b9c876ef68c8feb267156598fe185a6fb413d132eb2c459715dd99dc63c";
const PROJECTOR_SHA: &str = "bc4a8f1068b94f98229608641de79983fc31993888bdb8a98b2cfaec0f79f3b0";
const CONTEXT: usize = 128;
const STATE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DeviceChoice {
    Cpu,
    Cuda,
}

impl DeviceChoice {
    fn open(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            #[cfg(feature = "cuda")]
            Self::Cuda => {
                Device::new_cuda(0).context("opening CUDA device 0 for hybrid Qwen inference")
            }
            #[cfg(not(feature = "cuda"))]
            Self::Cuda => bail!("--device cuda requires rebuilding qwen38 with --features cuda"),
        }
    }
}

#[derive(Parser)]
#[command(about = "Run the pinned Qwen3.8-27B Q4_K_M with one prompt and an optional image")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Directory containing the pinned tokenizer.json and chat_template.jinja.
    #[arg(long)]
    tokenizer_dir: PathBuf,
    #[arg(long)]
    prompt: String,
    /// CPU or hybrid CUDA. The image projector runs on the CPU in either mode.
    #[arg(long, value_enum, default_value = "cpu")]
    device: DeviceChoice,
    #[arg(long, requires = "mmproj")]
    image: Option<PathBuf>,
    #[arg(long, requires = "image")]
    mmproj: Option<PathBuf>,
    #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=64))]
    max_new_tokens: u32,
    /// Print token IDs, image preprocessing details, and decoded output as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Serialize)]
struct ImageInfo {
    width: u32,
    height: u32,
    projected_rows: usize,
    rgb_sha256: String,
}

#[derive(Serialize)]
struct Output {
    input_token_ids: Vec<u32>,
    image: Option<ImageInfo>,
    generated_token_ids: Vec<u32>,
    stop_reason: &'static str,
    text: String,
}

enum Decoder {
    Cpu(CpuModel),
    #[cfg(feature = "cuda")]
    Cuda(HybridGpuModel),
}

impl Decoder {
    fn load(artifact: &mut Artifact, device: &Device) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(CpuModel::load(artifact, CONTEXT, STATE_BYTES)?)),
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => Ok(Self::Cuda(HybridGpuModel::load(
                artifact,
                CONTEXT,
                STATE_BYTES,
                device,
            )?)),
            _ => bail!("Qwen requires CPU or hybrid CUDA"),
        }
    }

    fn prefill(
        &mut self,
        prefix: &[u32],
        image: Option<&ImageEmbeddings>,
        suffix: &[u32],
    ) -> candle::Result<Vec<f32>> {
        match (self, image) {
            (Self::Cpu(model), None) => model.prefill(prefix),
            (Self::Cpu(model), Some(image)) => model.prefill_image(prefix, image, suffix),
            #[cfg(feature = "cuda")]
            (Self::Cuda(model), None) => model.prefill(prefix),
            #[cfg(feature = "cuda")]
            (Self::Cuda(model), Some(image)) => model.prefill_image(prefix, image, suffix),
        }
    }

    fn decode(&mut self, token: u32) -> candle::Result<Vec<f32>> {
        match self {
            Self::Cpu(model) => model.decode(token),
            #[cfg(feature = "cuda")]
            Self::Cuda(model) => model.decode(token),
        }
    }
}

fn check_context(input_len: usize, image_rows: Option<usize>, generation: usize) -> Result<()> {
    let used = image_rows.map_or(Some(input_len), |rows| {
        input_len.checked_sub(1)?.checked_add(rows)
    });
    ensure!(used.and_then(|n| n.checked_add(generation)).is_some_and(|n| n <= CONTEXT),
        "prompt, image rows and requested output exceed the {CONTEXT}-token profile; shorten the prompt or reduce --max-new-tokens");
    Ok(())
}

fn greedy(logits: &[f32]) -> Result<u32> {
    let (&initial, rest) = logits.split_first().context("Qwen produced no logits")?;
    ensure!(initial.is_finite(), "Qwen produced a non-finite logit");
    let mut best = (0, initial);
    for (i, &logit) in rest.iter().enumerate() {
        ensure!(logit.is_finite(), "Qwen produced a non-finite logit");
        if logit > best.1 {
            best = (i + 1, logit);
        }
    }
    Ok(u32::try_from(best.0)?)
}

fn run(args: &Args) -> Result<Output> {
    let device = args.device.open()?;
    let assets = prompt::PromptAssets::load(&args.tokenizer_dir)?;
    let input = assets.encode(&args.prompt, args.image.is_some())?;
    let (prefix, suffix) = prompt::split_image(&input, args.image.is_some())?;
    let image = args.image.as_deref().map(picture::load).transpose()?;
    let image_rows = image.as_ref().map(picture::projected_rows);
    check_context(input.len(), image_rows, args.max_new_tokens as usize)?;

    let mut artifact = Artifact::open(
        &args.model,
        MODEL_SHA,
        AdmissionLimits {
            max_file_bytes: MODEL_BYTES,
            max_header_bytes: 12 * 1024 * 1024,
            max_tensors: 1_000,
            max_metadata: 128,
            max_string_bytes: 1_000_000,
            max_array_elements: 1_000_000,
            max_layers: 64,
            max_tensor_bytes: 1_100_000_000,
            max_total_tensor_bytes: MODEL_BYTES,
        },
    )
    .context("admitting the pinned Qwen text GGUF")?;
    let mut info = None;
    let embeddings = match (image, &args.mmproj, image_rows) {
        (Some(image), Some(path), Some(rows)) => {
            let projector = ImageProjector::load(
                path,
                PROJECTOR_SHA,
                artifact.config.hidden_size,
                (picture::MAX_IMAGE_ROWS * 4) as usize,
                &Device::Cpu,
            )
            .context("loading the pinned Qwen image projector")?;
            let (width, height) = image.dimensions();
            let embeddings =
                projector.encode_rgb8(width as usize, height as usize, image.as_raw())?;
            let (grid_height, grid_width) = embeddings.grid();
            ensure!(
                grid_width.checked_mul(grid_height) == Some(rows),
                "unexpected Qwen projected image grid"
            );
            info = Some(ImageInfo {
                width,
                height,
                projected_rows: rows,
                rgb_sha256: format!("{:x}", Sha256::digest(image.as_raw())),
            });
            Some(embeddings)
        }
        (None, None, None) => None,
        _ => bail!("--image and --mmproj must be supplied together"),
    };
    let mut model = Decoder::load(&mut artifact, &device)?;
    let mut logits = model.prefill(prefix, embeddings.as_ref(), suffix)?;
    let mut generated = Vec::new();
    let mut stop = "max_new_tokens";
    for i in 0..args.max_new_tokens {
        let token = greedy(&logits)?;
        if assets.stop_tokens.contains(&token) {
            stop = "eos";
            break;
        }
        ensure!(
            assets.tokenizer.id_to_token(token).is_some(),
            "Qwen selected token {token} outside the pinned tokenizer"
        );
        generated.push(token);
        if i + 1 < args.max_new_tokens {
            logits = model.decode(token)?;
        }
    }
    let text = assets
        .tokenizer
        .decode(&generated, true)
        .map_err(anyhow::Error::msg)?;
    device.synchronize()?;
    Ok(Output {
        input_token_ids: input,
        image: info,
        generated_token_ids: generated,
        stop_reason: stop,
        text,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let output = run(&args)?;
    if args.json {
        println!("{}", serde_json::to_string(&output)?);
    } else {
        println!("{}", output.text);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_includes_image_expansion_and_output() -> Result<()> {
        check_context(61, Some(64), 4)?;
        assert!(check_context(62, Some(64), 4).is_err());
        check_context(120, None, 8)?;
        assert!(check_context(121, None, 8).is_err());
        Ok(())
    }

    #[test]
    fn cli_requires_image_and_projector_as_a_pair() {
        let base = [
            "qwen38",
            "--model",
            "model.gguf",
            "--tokenizer-dir",
            "tokens",
            "--prompt",
            "hello",
        ];
        assert_eq!(
            Args::try_parse_from(base).unwrap().device,
            DeviceChoice::Cpu
        );
        assert_eq!(
            Args::try_parse_from(base.into_iter().chain(["--device", "cuda"]))
                .unwrap()
                .device,
            DeviceChoice::Cuda
        );
        assert!(Args::try_parse_from(base.into_iter().chain(["--image", "image.png"])).is_err());
        assert!(
            Args::try_parse_from(base.into_iter().chain(["--mmproj", "projector.gguf"])).is_err()
        );
        assert!(Args::try_parse_from(base.into_iter().chain([
            "--image",
            "image.png",
            "--mmproj",
            "projector.gguf"
        ]))
        .is_ok());
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cpu_build_refuses_explicit_cuda_selection() {
        let error = DeviceChoice::Cuda.open().unwrap_err();
        assert!(error.to_string().contains("--features cuda"));
    }
}
