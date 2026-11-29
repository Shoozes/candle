use super::admission::{AdmissionLimits, Artifact};
use super::cpu::CpuModel;
use super::vision::{ImageEmbeddings, ImageProjector};
use candle::{bail, Device, Result};
use std::path::{Path, PathBuf};

const MODEL_SHA: &str = "770b1b9c876ef68c8feb267156598fe185a6fb413d132eb2c459715dd99dc63c";
const PROJECTOR_SHA: &str = "bc4a8f1068b94f98229608641de79983fc31993888bdb8a98b2cfaec0f79f3b0";
const SIDE: usize = 256;
const CONTEXT: usize = 128;

fn path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| candle::Error::Msg(format!("set {name}")))
}

fn fixture<T>(dir: &Path, file: &str, count: usize, parse: fn([u8; 4]) -> T) -> Result<Vec<T>> {
    let path = dir.join(file);
    if std::fs::metadata(&path)?.len() != count as u64 * 4 {
        bail!("unexpected vision fixture size: {file}")
    }
    let data = std::fs::read(path)?;
    Ok(data.as_chunks::<4>().0.iter().copied().map(parse).collect())
}

fn open() -> Result<Artifact> {
    Artifact::open(
        &path("QWEN38_27B_GGUF")?,
        MODEL_SHA,
        AdmissionLimits {
            max_file_bytes: 17_743_780_512,
            max_header_bytes: 12 * 1024 * 1024,
            max_tensors: 1000,
            max_metadata: 128,
            max_string_bytes: 1_000_000,
            max_array_elements: 1_000_000,
            max_layers: 64,
            max_tensor_bytes: 1_100_000_000,
            max_total_tensor_bytes: 17_743_780_512,
        },
    )
}

fn compare_logits(actual: &[f32], expected: &[f32]) -> Result<(u32, f64, bool)> {
    if actual.len() != expected.len() || actual.iter().chain(expected).any(|v| !v.is_finite()) {
        bail!("non-finite or mismatched image-conditioned vocabulary logits")
    }
    let mut ids: Vec<_> = (0..expected.len()).collect();
    ids.sort_unstable_by(|&a, &b| expected[b].total_cmp(&expected[a]).then(a.cmp(&b)));
    let greedy = actual
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .ok_or_else(|| candle::Error::Msg("empty vocabulary logits".into()))?
        .0;
    let log_sum_exp = |values: &[f32], maximum: f32| {
        let max = f64::from(maximum);
        values
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln()
            + max
    };
    let actual_norm = log_sum_exp(actual, actual[greedy]);
    let expected_norm = log_sum_exp(expected, expected[ids[0]]);
    let error = ids
        .iter()
        .take(10)
        .map(|&i| {
            ((f64::from(actual[i]) - actual_norm) - (f64::from(expected[i]) - expected_norm)).abs()
        })
        .fold(0.0, f64::max);
    Ok((ids[0] as u32, error, greedy == ids[0]))
}

fn compare<M>(
    model: &mut M,
    device: &Device,
    width: usize,
    vocab: usize,
    prefill: impl Fn(&mut M, &[u32], &ImageEmbeddings, &[u32]) -> Result<Vec<f32>>,
    decode: impl Fn(&mut M, u32) -> Result<Vec<f32>>,
    reset: impl Fn(&mut M),
) -> Result<()> {
    let root = path("QWEN38_VISION_REFERENCE")?;
    let projector = ImageProjector::load(
        &path("QWEN38_27B_MMPROJ")?,
        PROJECTOR_SHA,
        width,
        256,
        device,
    )?;
    let mut matched = true;
    let mut previous_greedy = None;
    for i in 0..2 {
        let dir = root.join(i.to_string());
        let rgb = std::fs::read(dir.join("image.rgb"))?;
        let image = projector.encode_rgb8(SIDE, SIDE, &rgb)?;
        if image.grid() != (8, 8) {
            bail!("unexpected projected image grid {:?}", image.grid())
        }
        let expected = fixture(&dir, "embeddings.f32", 64 * width, f32::from_le_bytes)?;
        let actual = image.values().flatten_all()?.to_vec1::<f32>()?;
        if expected.len() != actual.len() || actual.iter().chain(&expected).any(|v| !v.is_finite())
        {
            bail!("invalid projected embedding payload")
        }
        let rms = (actual
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / actual.len() as f64)
            .sqrt();
        let max = actual
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!("image={i} projector_rms={rms:.9} projector_max={max:.9}");
        matched &= rms <= 0.04 && max <= 0.5;
        let prefix = fixture(&dir, "prefix.u32", 1, u32::from_le_bytes)?;
        let suffix = fixture(&dir, "suffix.u32", 11, u32::from_le_bytes)?;
        reset(model);
        let first = prefill(model, &prefix, &image, &suffix)?;
        let expected = fixture(&dir, "prefill.f32", vocab, f32::from_le_bytes)?;
        let (greedy, error, token_equal) = compare_logits(&first, &expected)?;
        println!("image={i} prefill_expected={greedy} greedy_match={token_equal} logprob_error={error:.9}");
        matched &= token_equal && error <= 0.05 && previous_greedy != Some(greedy);
        previous_greedy = Some(greedy);
        let expected = fixture(&dir, "decode.f32", vocab, f32::from_le_bytes)?;
        let (_, error, token_equal) = compare_logits(&decode(model, greedy)?, &expected)?;
        println!("image={i} decode_greedy_match={token_equal} logprob_error={error:.9}");
        matched &= token_equal && error <= 0.05;
        reset(model);
        let identical = prefill(model, &prefix, &image, &suffix)? == first;
        println!("image={i} reset_exact={identical}");
        matched &= identical;
    }
    if !matched {
        bail!("image projector, conditioned logits or reset parity failed")
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned text GGUF, BF16 projector, and captured CPU image oracle"]
fn cpu_qwen38_image_parity() -> Result<()> {
    let mut artifact = open()?;
    let (width, vocab) = (artifact.config.hidden_size, artifact.config.vocab_size);
    let mut model = CpuModel::load(&mut artifact, CONTEXT, 256 * 1024 * 1024)?;
    compare(
        &mut model,
        &Device::Cpu,
        width,
        vocab,
        CpuModel::prefill_image,
        CpuModel::decode,
        CpuModel::reset,
    )
}

#[test]
#[ignore = "isolates Qwen image-position and text-side arithmetic using oracle embeddings"]
fn cpu_qwen38_image_reference_embedding_parity() -> Result<()> {
    let mut artifact = open()?;
    let (width, vocab) = (artifact.config.hidden_size, artifact.config.vocab_size);
    let mut model = CpuModel::load(&mut artifact, CONTEXT, 256 * 1024 * 1024)?;
    let dir = path("QWEN38_VISION_REFERENCE")?.join("0");
    let values = fixture(&dir, "embeddings.f32", 64 * width, f32::from_le_bytes)?;
    let image = ImageEmbeddings {
        values: candle::Tensor::from_vec(values, (64, width), &Device::Cpu)?,
        height: 8,
        width: 8,
    };
    let prefix = fixture(&dir, "prefix.u32", 1, u32::from_le_bytes)?;
    let suffix = fixture(&dir, "suffix.u32", 11, u32::from_le_bytes)?;
    let actual = model.prefill_image(&prefix, &image, &suffix)?;
    let expected = fixture(&dir, "prefill.f32", vocab, f32::from_le_bytes)?;
    let (greedy, prefill_error, prefill_match) = compare_logits(&actual, &expected)?;
    let actual = model.decode(greedy)?;
    let expected = fixture(&dir, "decode.f32", vocab, f32::from_le_bytes)?;
    let (_, decode_error, decode_match) = compare_logits(&actual, &expected)?;
    println!("oracle_embeddings prefill_error={prefill_error:.9} decode_error={decode_error:.9}");
    if !prefill_match || !decode_match || prefill_error > 0.05 || decode_error > 0.05 {
        bail!("image-conditioned decoder differs on oracle embeddings")
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires passing CPU image parity, pinned assets, and a bounded CUDA run"]
fn cuda_qwen38_image_parity() -> Result<()> {
    use super::cpu::HybridGpuModel;
    let device = Device::new_cuda(0)?;
    let mut artifact = open()?;
    let (width, vocab) = (artifact.config.hidden_size, artifact.config.vocab_size);
    let mut model = HybridGpuModel::load(&mut artifact, CONTEXT, 256 * 1024 * 1024, &device)?;
    compare(
        &mut model,
        &Device::Cpu,
        width,
        vocab,
        HybridGpuModel::prefill_image,
        HybridGpuModel::decode,
        HybridGpuModel::reset,
    )?;
    device.synchronize()
}
