use super::*;
use crate::models::qwen4::gguf_ple_rows::tests::released_inputs;
use std::path::Path;

fn reference(path: &Path, count: usize) -> Result<Vec<f32>> {
    let raw = std::fs::read(path)?;
    assert_eq!(raw.len(), count * size_of::<f32>(), "{path:?}");
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn compare(path: &Path, actual: &[f32], absolute: f32) -> Result<f32> {
    let expected = reference(path, actual.len())?;
    let mut worst = 0f32;
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        let error = (a - b).abs();
        assert!(
            error <= absolute + b.abs() * 1e-4,
            "{path:?} element {i}: {a} vs {b} (Δ {error})"
        );
        worst = worst.max(error);
    }
    Ok(worst)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires authenticated Qwen4-Exp shards and the pinned ggml layer-0 GDN outputs"]
fn released_gguf_embedding_and_gdn_match_pinned_ggml() -> Result<()> {
    const TOKENS: [u32; 6] = [17, 289, 248_044, 23, 42, 248_319];
    let path = std::env::var_os("QWEN4_GGUF_GDN_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_GDN_REFERENCE is missing"))?;
    let (parts, _, _) = released_inputs()?;
    let mut layer = LayerZero::open(&parts, 40 * 1024 * 1024, TOKENS.len())?;
    assert_eq!(layer.packed_projection_bytes(), 35_651_584);
    assert!(layer.embed(&[]).is_err());
    assert!(layer.embed(&[0; 7]).is_err());
    assert!(layer.embed(&[0, 248_320]).is_err());
    let embedded = layer.embed(&TOKENS)?;
    let expected = reference(&path.join("token-embedding.f32"), 6 * 2048)?;
    assert_eq!(bits(&embedded.flatten_all()?.to_vec1()?), bits(&expected));
    let mut baseline = Vec::new();
    let mut baseline_caches = Vec::new();
    let mut state = layer.attention.mixer.start()?;
    for (label, chunks, reset) in [
        ("one-shot", &[6][..], false),
        ("5plus1", &[5, 1][..], false),
        ("3plus2plus1", &[3, 2, 1][..], false),
        ("5plus1", &[5, 1][..], true),
    ] {
        state.reset()?;
        let (conv, recurrent) = state.cache_tensors();
        for cache in [conv, recurrent] {
            assert!(cache
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|f| f.to_bits() == 0));
        }
        let mut mixed = Vec::new();
        let mut caches = Vec::new();
        let (mut conv_error, mut recurrent_error) = (0f32, 0f32);
        let mut pos = 0;
        for &count in chunks {
            let input = embedded.narrow(0, pos, count)?;
            mixed.extend(state.forward(&input)?.flatten_all()?.to_vec1::<f32>()?);
            pos += count;
            let (conv, recurrent) = state.cache_tensors();
            let conv = conv.flatten_all()?.to_vec1::<f32>()?;
            let recurrent = recurrent.flatten_all()?.to_vec1::<f32>()?;
            conv_error = conv_error.max(compare(
                &path.join(format!("{label}-{pos}-conv.f32")),
                &conv,
                2e-6,
            )?);
            recurrent_error = recurrent_error.max(compare(
                &path.join(format!("{label}-{pos}-recurrent.f32")),
                &recurrent,
                2e-6,
            )?);
            caches.push((bits(&conv), bits(&recurrent)));
        }
        let mixed_error = compare(&path.join(format!("{label}-mixer.f32")), &mixed, 2e-5)?;
        if reset {
            assert_eq!(bits(&mixed), baseline);
            assert!(caches == baseline_caches, "reset replay changed cache bits");
        } else if label == "5plus1" {
            baseline = bits(&mixed);
            baseline_caches = caches;
        }
        println!("Qwen4 GGUF GDN {label}, reset={reset}: mixer {mixed_error}, conv {conv_error}, recurrent {recurrent_error}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned GGUF split and the ggml attention residual witnesses"]
fn released_gguf_tokens_replay_layer_zero_attention_residual() -> Result<()> {
    const TOKENS: [u32; 6] = [17, 289, 248_044, 23, 42, 248_319];
    let root = std::env::var_os("QWEN4_GGUF_GDN_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_GDN_REFERENCE is missing"))?;
    let path = root.with_file_name("outputs-connected");
    let (parts, _, _) = released_inputs()?;
    let mut layer = LayerZero::open(&parts, 40 * 1024 * 1024, TOKENS.len())?;
    let mut state = layer.start()?;
    let mut baseline = Vec::new();
    let mut baseline_caches = Vec::new();
    for (label, chunks, reset) in [
        ("one-shot", &[6][..], false),
        ("5plus1", &[5, 1][..], false),
        ("3plus2plus1", &[3, 2, 1][..], false),
        ("5plus1", &[5, 1][..], true),
    ] {
        state.reset()?;
        let mut residual = Vec::new();
        let mut caches = Vec::new();
        let (mut conv_error, mut recurrent_error) = (0f32, 0f32);
        let mut pos = 0;
        for &count in chunks {
            let next: Vec<f32> = state
                .forward(&TOKENS[pos..pos + count])?
                .flatten_all()?
                .to_vec1()?;
            residual.extend(next);
            pos += count;
            if pos < TOKENS.len() {
                assert!(state.forward(&[248_320]).is_err());
            }
            let (conv, recurrent) = state.attention.cache_tensors();
            let conv = conv.flatten_all()?.to_vec1::<f32>()?;
            let recurrent = recurrent.flatten_all()?.to_vec1::<f32>()?;
            conv_error = conv_error.max(compare(
                &path.join(format!("{label}-{pos}-conv.f32")),
                &conv,
                2e-6,
            )?);
            recurrent_error = recurrent_error.max(compare(
                &path.join(format!("{label}-{pos}-recurrent.f32")),
                &recurrent,
                2e-6,
            )?);
            caches.push((bits(&conv), bits(&recurrent)));
        }
        let error = compare(
            &path.join(format!("{label}-attention.f32")),
            &residual,
            2e-5,
        )?;
        if reset {
            assert_eq!(bits(&residual), baseline);
            assert!(
                caches == baseline_caches,
                "reset replay changed connected cache bits"
            );
        } else if label == "5plus1" {
            baseline = bits(&residual);
            baseline_caches = caches;
        }
        println!("Qwen4 GGUF connected attention {label}, reset={reset}: residual {error}, conv {conv_error}, recurrent {recurrent_error}");
    }
    Ok(())
}
