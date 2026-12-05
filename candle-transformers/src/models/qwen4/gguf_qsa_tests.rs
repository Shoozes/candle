use super::*;
use crate::models::qwen4::{gguf_ple_rows::tests::released_inputs, gguf_split};
use std::path::{Path, PathBuf};

fn reference(variable: &str) -> Result<PathBuf> {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg(format!("{variable} is missing")))
}

fn read(path: &Path, rows: usize, width: usize) -> Result<Tensor> {
    let raw = std::fs::read(path)?;
    assert_eq!(raw.len(), rows * width * size_of::<f32>(), "{path:?}");
    Tensor::from_raw_buffer(&raw, DType::F32, &[rows, width], &Device::Cpu)
}

fn compare(label: &str, actual: &Tensor, expected: &Tensor) -> Result<f32> {
    let actual = actual.flatten_all()?.to_vec1::<f32>()?;
    let expected = expected.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut max = 0f32;
    for (index, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        let error = (a - b).abs();
        assert!(
            error <= 2e-5 + 1e-4 * b.abs(),
            "{label} at {index}: {a} vs {b}"
        );
        max = max.max(error);
    }
    Ok(max)
}

#[test]
#[ignore = "requires the authenticated GGUF split and the pinned layer-7 attention witness"]
fn released_gguf_second_qsa_matches_pinned_attention_on_shared_input() -> Result<()> {
    let root = reference("QWEN4_GGUF_SECOND_QSA_REFERENCE")?;
    let source = read(
        &root.join("reference/layer-6-one-shot-residual.f32"),
        6,
        8192,
    )?;
    let (paths, _, _) = released_inputs()?;
    let (mut parts, _) = gguf_split::open(&paths)?;
    let layer = Layer::open(&mut parts, 7, 36_115_456, 6)?;
    let mut exact = 0;
    let output = layer.start().forward_with(&source, |stage, actual| {
        let width = match stage {
            "query" | "context" => 4096,
            "keys" => 512,
            "projected" => 2048,
            _ => return Ok(()),
        };
        let path = root.join(format!("text-reference/one-shot-{stage}.f32"));
        let a = actual.flatten_all()?.to_vec1::<f32>()?;
        let b = read(&path, 6, width)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(a.len(), b.len(), "{stage}");
        assert!(
            a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()),
            "layer 7 {stage} differs from pinned ggml"
        );
        exact += 1;
        Ok(())
    })?;
    assert_eq!(exact, 4);
    compare(
        "layer-7 attention residual",
        &output,
        &read(&root.join("text-reference/one-shot-attention.f32"), 6, 8192)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the pinned GGUF split and the layer-3 ggml CPU receipt"]
fn released_gguf_first_qsa_matches_pinned_attention_and_caches() -> Result<()> {
    let root = reference("QWEN4_GGUF_QSA_REFERENCE")?;
    let prior = reference("QWEN4_GGUF_RECURRENT_REFERENCE")?;
    let (paths, _, _) = released_inputs()?;
    let (mut parts, _) = gguf_split::open(&paths)?;
    let budget = 36_115_456;
    let err = Layer::open(&mut parts, 3, budget - 1, 6).err().unwrap();
    assert!(err.to_string().contains("weights need 36115456"), "{err}");
    let layer = Layer::open(&mut parts, 3, budget, 6)?;
    let mut state = layer.start();
    for (schedule, splits) in [
        ("one-shot", &[6][..]),
        ("5plus1", &[5, 1][..]),
        ("3plus2plus1", &[3, 2, 1][..]),
    ] {
        state.reset();
        let (kv, index) = state.attention.cache_tensors();
        assert!(kv.is_none());
        let (count, pooled, tail) = index.cache_tensors();
        assert!(count == 0 && pooled.is_none() && tail.is_none());
        let fixture = |name: &str, rows, width| {
            read(&root.join(format!("{schedule}-{name}.f32")), rows, width)
        };
        let wide = read(
            &prior.join(format!("layer-2-{schedule}-residual.f32")),
            6,
            8192,
        )?;
        let mixed = fixture("mixed", 6, 2048)?;
        let qk = Tensor::cat(
            &[
                fixture("index_query", 6, 512)?,
                fixture("index_key_raw", 6, 128)?,
            ],
            1,
        )?;
        let iq_norm = fixture("index_query_norm", 6, 512)?;
        let iq_rope = fixture("index_query_rope", 6, 512)?;
        let mut direct_index = layer.attention.indexer().start();
        let (cos, sin) = layer.rotary(0, 6)?;
        direct_index.forward_with(&mixed, &cos, &sin, |name, actual| match name {
            "query_key" => {
                compare("index query and raw key", actual, &qk).unwrap();
            }
            "query_norm" => {
                compare("index query norm", actual, &iq_norm).unwrap();
            }
            "query" => {
                compare("rotated index query", actual, &iq_rope).unwrap();
            }
            _ => (),
        })?;
        let mut start = 0;
        let mut max = 0f32;
        for &tokens in splits {
            let end = start + tokens;
            let output = state.forward_with(&wide.narrow(0, start, tokens)?, |name, actual| {
                let (file, width, offset, count) = match name {
                    "selected_ids" => {
                        for (index, row) in actual.to_vec2::<i32>()?.iter().enumerate() {
                            let ids: Vec<_> = row.iter().copied().filter(|&id| id >= 0).collect();
                            assert_eq!(ids, (0..=(start + index) as i32).collect::<Vec<_>>());
                        }
                        return Ok(());
                    }
                    "mixed" | "projected" => (name, 2048, start, tokens),
                    "query_gate" => (name, 8192, start, tokens),
                    "query_norm" | "query" | "context" | "gated" => (name, 4096, start, tokens),
                    "gate" => ("query_gate_only", 4096, start, tokens),
                    "key_norm" => (name, 512, start, tokens),
                    "key_raw" => ("key", 512, start, tokens),
                    "keys" => (name, 512, 0, end),
                    "values" => ("value", 512, 0, end),
                    _ => return Ok(()),
                };
                let expected = fixture(file, 6, width)?.narrow(0, offset, count)?;
                max = max.max(compare(
                    &format!("{schedule}/{end}/{name}"),
                    actual,
                    &expected,
                )?);
                Ok(())
            })?;
            let expected = fixture("attention", 6, 8192)?.narrow(0, start, tokens)?;
            max = max.max(compare("attention residual", &output, &expected)?);
            let (kv, index) = state.attention.cache_tensors();
            let (count, pooled, tail) = index.cache_tensors();
            assert_eq!(count, end);
            assert_eq!(kv.unwrap().0.dim(0)?, end);
            assert_eq!(pooled.map_or(0, |t| t.dims()[0]), end / 4);
            assert_eq!(tail.map_or(0, |t| t.dims()[0]), end % 4);
            if let Some(pool) = pooled {
                compare(
                    "position-zero pool",
                    pool,
                    &fixture("index_first_pool_norm", 1, 128)?,
                )?;
            }
            if let Some(tail) = tail {
                let raw = fixture("index_key_raw", 6, 128)?.narrow(0, end / 4 * 4, end % 4)?;
                compare("index raw tail", &tail.narrow(1, 0, 128)?, &raw)?;
            }
            start = end;
        }
        assert_eq!(start, 6);
        let err = state
            .forward_with(&wide.narrow(0, 0, 1)?, |_, _| Ok(()))
            .unwrap_err();
        assert!(err.to_string().contains("context exceeds"), "{err}");
        assert_eq!(state.attention.position(), 6);
        println!("first QSA {schedule}: largest attention-stage abs error {max}; causal IDs and caches matched");
    }
    Ok(())
}
