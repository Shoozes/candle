use super::{gguf_file, GgmlDType, ModelWeights, QuantizedMatMul, TokenEmbedding};
use candle::quantized::ggml_file::qtensor_from_ggml;
use candle::quantized::QTensor;
use candle::{DType, Device, Result, Tensor};
use gguf_file::{Content, Value};
use half::f16;
use std::io::{Cursor, Write};
use std::sync::Arc;

const CPU: Device = Device::Cpu;
const HEAD_DIM: usize = 128;
const HIDDEN: usize = HEAD_DIM * 2;
const VOCAB: usize = 5;
const EPS: f32 = 1e-5;
const THETA: f32 = 10_000.;

#[derive(Clone, Copy)]
enum Head {
    Tied,
    Explicit,
    WrongShape,
}

struct Fixture {
    bytes: Vec<u8>,
    embeddings: Vec<Vec<f32>>,
    head: Vec<Vec<f32>>,
    head_dtype: GgmlDType,
}

fn vocab_table(dtype: GgmlDType, rows: usize, salt: usize) -> Result<(QTensor, Vec<Vec<f32>>)> {
    let bits = match dtype {
        GgmlDType::Q1_0 => 1,
        GgmlDType::Q2_0 => 2,
        _ => {
            let dense: Vec<_> = (0..rows * HIDDEN)
                .map(|i| (((i * 11 + i / 7 + salt) % 31) as f32 - 15.) / 32.)
                .collect();
            let weights =
                QTensor::quantize(&Tensor::from_vec(dense, (rows, HIDDEN), &CPU)?, dtype)?;
            let dense = weights.dequantize(&CPU)?.to_vec2::<f32>()?;
            return Ok((weights, dense));
        }
    };
    let levels = if bits == 1 { 2 } else { 3 };
    let width = dtype.block_size();
    let mut bytes = Vec::new();
    let mut dense = Vec::new();
    for row in 0..rows {
        let mut weights = Vec::new();
        for block in 0..HIDDEN / width {
            let scale = [0.125, 0.25, 0.5][(row + block + salt) % 3];
            bytes.extend(f16::from_f32(scale).to_le_bytes());
            let values_per_byte = 8 / bits;
            for byte in 0..width / values_per_byte {
                let mut packed = 0u8;
                for lane in 0..values_per_byte {
                    let col = block * width + byte * values_per_byte + lane;
                    let code = (col * 11 + col / 7 + col / (row + 3) + row + salt) % levels;
                    packed |= (code as u8) << (lane * bits);
                    let weight = if bits == 1 {
                        2. * code as f32 - 1.
                    } else {
                        code as f32 - 1.
                    };
                    weights.push(weight * scale);
                }
                bytes.push(packed);
            }
        }
        dense.push(weights);
    }
    Ok((
        qtensor_from_ggml(dtype, &bytes, vec![rows, HIDDEN], &CPU)?,
        dense,
    ))
}

fn sparse_matrix(out: usize, shift: usize, gain: f32) -> Result<QTensor> {
    let mut data = vec![0f32; out * HIDDEN];
    for row in 0..out {
        data[row * HIDDEN + (row + shift) % HIDDEN] = gain;
    }
    QTensor::quantize(
        &Tensor::from_vec(data, (out, HIDDEN), &CPU)?,
        GgmlDType::F32,
    )
}

fn fixture(dtype: GgmlDType, head: Head, transformed: bool) -> Result<Fixture> {
    let (embeddings, embedding_rows) = vocab_table(dtype, VOCAB, 0)?;
    let norm = |width| QTensor::quantize(&Tensor::ones(width, DType::F32, &CPU)?, GgmlDType::F32);
    let mut tensors = vec![
        ("token_embd.weight", embeddings),
        ("blk.0.attn_norm.weight", norm(HIDDEN)?),
        ("blk.0.attn_q_norm.weight", norm(HEAD_DIM)?),
        ("blk.0.attn_k_norm.weight", norm(HEAD_DIM)?),
        ("blk.0.attn_q.weight", sparse_matrix(HIDDEN, 5, 0.5)?),
        ("blk.0.attn_k.weight", sparse_matrix(HEAD_DIM, 11, 0.75)?),
        ("blk.0.attn_v.weight", sparse_matrix(HEAD_DIM, 37, 0.75)?),
        ("blk.0.attn_output.weight", sparse_matrix(HIDDEN, 23, 0.5)?),
        ("blk.0.ffn_norm.weight", norm(HIDDEN)?),
        ("blk.0.ffn_gate.weight", sparse_matrix(HIDDEN, 13, 0.5)?),
        ("blk.0.ffn_up.weight", sparse_matrix(HIDDEN, 17, 0.75)?),
        ("blk.0.ffn_down.weight", sparse_matrix(HIDDEN, 19, 0.25)?),
        ("output_norm.weight", norm(HIDDEN)?),
    ];
    let (head_dtype, head_rows) = match head {
        Head::Tied => (dtype, embedding_rows.clone()),
        Head::Explicit | Head::WrongShape => {
            let (head_dtype, rows) = match head {
                Head::Explicit if matches!(dtype, GgmlDType::Q1_0 | GgmlDType::Q2_0) => {
                    (dtype, VOCAB)
                }
                Head::WrongShape => (GgmlDType::F32, VOCAB + 1),
                _ => (GgmlDType::F32, VOCAB),
            };
            let (weight, rows) = vocab_table(head_dtype, rows, 1)?;
            tensors.push(("output.weight", weight));
            (head_dtype, rows)
        }
    };
    let mut metadata = vec![
        ("general.architecture", Value::String("qwen3".into())),
        ("general.dtype", Value::U32(0)),
        ("qwen3.attention.head_count", Value::U32(2)),
        ("qwen3.attention.head_count_kv", Value::U32(1)),
        ("qwen3.attention.key_length", Value::U32(HEAD_DIM as u32)),
        ("qwen3.embedding_length", Value::U32(HIDDEN as u32)),
        ("qwen3.block_count", Value::U32(1)),
        ("qwen3.context_length", Value::U32(16)),
        ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(EPS)),
        ("qwen3.rope.freq_base", Value::F32(THETA)),
    ];
    if transformed {
        metadata.push(("prism.hadamard.version", Value::U32(2)));
    }
    let entries: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| (*name, tensor))
        .collect();
    let metadata: Vec<_> = metadata
        .iter()
        .map(|(name, value)| (*name, value))
        .collect();
    let mut writer = Cursor::new(Vec::new());
    gguf_file::write(&mut writer, &metadata, &entries)?;
    Ok(Fixture {
        bytes: writer.into_inner(),
        embeddings: embedding_rows,
        head: head_rows,
        head_dtype,
    })
}

// Independent scalar oracle for the tiny sparse-weight graph. The operation
// order follows Prism llama.cpp 41c86f7, src/models/qwen3.cpp. The reference
// recomputes a whole prefix and does not use Candle's operators or cache.
fn rms(x: &[f32]) -> Vec<f32> {
    let den = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS).sqrt();
    x.iter().map(|&v| v / den).collect()
}

fn project(x: &[f32], out: usize, shift: usize, gain: f32) -> Vec<f32> {
    (0..out).map(|i| x[(i + shift) % x.len()] * gain).collect()
}

fn rope(x: &[f32], position: usize) -> Vec<f32> {
    let mut rotated = x.to_vec();
    let half = x.len() / 2;
    for i in 0..half {
        let angle = position as f32 / THETA.powf(i as f32 / half as f32);
        let (sin, cos) = angle.sin_cos();
        rotated[i] = x[i] * cos - x[i + half] * sin;
        rotated[i + half] = x[i] * sin + x[i + half] * cos;
    }
    rotated
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn reference_hidden(tokens: &[u32], fixture: &Fixture) -> Vec<f32> {
    let embeddings: Vec<_> = tokens
        .iter()
        .map(|&id| &fixture.embeddings[id as usize])
        .collect();
    let normalized: Vec<_> = embeddings.iter().map(|x| rms(x)).collect();
    let keys: Vec<_> = normalized
        .iter()
        .enumerate()
        .map(|(pos, x)| rope(&rms(&project(x, HEAD_DIM, 11, 0.75)), pos))
        .collect();
    let values: Vec<_> = normalized
        .iter()
        .map(|x| project(x, HEAD_DIM, 37, 0.75))
        .collect();
    let last = tokens.len() - 1;
    let query = project(&normalized[last], HIDDEN, 5, 0.5);
    let mut context = Vec::with_capacity(HIDDEN);
    for head in query.chunks_exact(HEAD_DIM) {
        let q = rope(&rms(head), last);
        let scores: Vec<_> = keys
            .iter()
            .map(|k| dot(&q, k) / (HEAD_DIM as f32).sqrt())
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<_> = scores.iter().map(|&s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        context.extend((0..HEAD_DIM).map(|col| {
            exps.iter()
                .zip(&values)
                .map(|(&p, v)| p * v[col])
                .sum::<f32>()
                / sum
        }));
    }
    let residual: Vec<_> = embeddings[last]
        .iter()
        .zip(project(&context, HIDDEN, 23, 0.5))
        .map(|(&x, y)| x + y)
        .collect();
    let ffn_in = rms(&residual);
    let gated: Vec<_> = project(&ffn_in, HIDDEN, 13, 0.5)
        .into_iter()
        .zip(project(&ffn_in, HIDDEN, 17, 0.75))
        .map(|(gate, up)| (gate / (1. + (-gate).exp())) * up)
        .collect();
    let hidden: Vec<_> = residual
        .into_iter()
        .zip(project(&gated, HIDDEN, 19, 0.25))
        .map(|(a, b)| a + b)
        .collect();
    rms(&hidden)
}

fn reference_logits(tokens: &[u32], fixture: &Fixture) -> Vec<f32> {
    let mut hidden = reference_hidden(tokens, fixture);
    if fixture.head_dtype != GgmlDType::F32 {
        // The pinned scalar Q8_0 activation quantizer has independent scales
        // per 32 values, rounds against the unrounded scale, and stores FP16.
        for block in hidden.chunks_exact_mut(32) {
            let scale = block.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
            let inverse = if scale == 0. { 0. } else { scale.recip() };
            let unpacked_scale = f16::from_f32(scale).to_f32();
            for x in block {
                *x = (*x * inverse).round() * unpacked_scale;
            }
        }
    }
    fixture
        .head
        .iter()
        .map(|weights| dot(weights, &hidden))
        .collect()
}

fn read_model(bytes: &[u8]) -> Result<ModelWeights> {
    let mut input = Cursor::new(bytes);
    let directory = Content::read(&mut input)?;
    ModelWeights::from_gguf(directory, &mut input, &CPU)
}

fn forward(model: &mut ModelWeights, ids: &[u32], offset: usize) -> Result<Vec<f32>> {
    model
        .forward(&Tensor::new(ids, &CPU)?.unsqueeze(0)?, offset)?
        .squeeze(0)?
        .to_vec1()
}

fn assert_logits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 0.002,
            "logit {index}: actual {a}, reference {e}"
        );
    }
}

#[test]
fn bonsai_packed_heads_match_reference_in_prefill_decode_and_reset() -> Result<()> {
    for dtype in [GgmlDType::Q1_0, GgmlDType::Q2_0] {
        for head in [Head::Tied, Head::Explicit] {
            let fixture = fixture(dtype, head, false)?;
            if dtype == GgmlDType::Q1_0 && matches!(head, Head::Tied) {
                if let Some(path) = std::env::var_os("CANDLE_QWEN3_TEST_GGUF") {
                    std::fs::OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(path)?
                        .write_all(&fixture.bytes)?;
                }
            }
            let mut model = read_model(&fixture.bytes)?;
            let TokenEmbedding::Packed(embedding) = &model.embed_tokens else {
                panic!("Bonsai embedding table must remain packed");
            };
            let QuantizedMatMul::QTensor(output) = &model.lm_head else {
                panic!("Bonsai head must remain packed");
            };
            assert_eq!(embedding.dtype(), dtype);
            assert_eq!(output.dtype(), dtype);
            assert_eq!(
                embedding.storage_size_in_bytes(),
                VOCAB * HIDDEN / dtype.block_size() * dtype.type_size()
            );
            assert_eq!(Arc::ptr_eq(embedding, output), matches!(head, Head::Tied));

            let tokens = [2, 0, 3, 1, 4];
            let prefill = forward(&mut model, &tokens[..3], 0)?;
            assert_logits(&prefill, &reference_logits(&tokens[..3], &fixture));
            for pos in 3..tokens.len() {
                let logits = forward(&mut model, &tokens[pos..pos + 1], pos)?;
                assert_logits(&logits, &reference_logits(&tokens[..=pos], &fixture));
            }
            // Verify the chosen decode token actually distinguishes cached
            // history from replaying the current token alone.
            let with_history = reference_logits(&tokens[..4], &fixture);
            let without_history = reference_logits(&tokens[3..4], &fixture);
            assert!(
                with_history
                    .iter()
                    .zip(&without_history)
                    .any(|(x, y)| (x - y).abs() > 1.),
                "{dtype:?}: decode fixture needs a history-dependent logit"
            );

            model.clear_kv_cache();
            let different_prefix = [3, 1, 0];
            assert_logits(
                &forward(&mut model, &different_prefix[..2], 0)?,
                &reference_logits(&different_prefix[..2], &fixture),
            );
            assert_logits(
                &forward(&mut model, &different_prefix[2..], 2)?,
                &reference_logits(&different_prefix, &fixture),
            );
            model.clear_kv_cache();
            assert_eq!(forward(&mut model, &tokens[..3], 0)?, prefill);
        }
    }
    Ok(())
}

#[test]
fn a_present_invalid_output_never_falls_back_to_tying() -> Result<()> {
    let wrong = fixture(GgmlDType::Q2_0, Head::WrongShape, false)?;
    let error = read_model(&wrong.bytes).unwrap_err().to_string();
    assert!(
        error.contains("output.weight shape") && error.contains("expected [5, 256]"),
        "{error}"
    );

    let mut input = Cursor::new(fixture(GgmlDType::Q1_0, Head::Explicit, false)?.bytes);
    let directory = Content::read(&mut input)?;
    let output = &directory.tensor_infos["output.weight"];
    let offset = (directory.tensor_data_offset + output.offset) as usize;
    input.get_mut().truncate(offset + 1);
    let error = ModelWeights::from_gguf(directory, &mut input, &CPU)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("output.weight") && error.contains("remaining in file"),
        "{error}"
    );
    Ok(())
}

#[test]
fn ordinary_q4k_and_q8_keep_dense_lookup_and_reference_logits() -> Result<()> {
    for dtype in [GgmlDType::Q4K, GgmlDType::Q8_0] {
        let fixture = fixture(dtype, Head::Explicit, false)?;
        let mut model = read_model(&fixture.bytes)?;
        assert!(matches!(model.embed_tokens, TokenEmbedding::Dense(_)));
        let tokens = [0, 2, 1, 4];
        assert_logits(
            &forward(&mut model, &tokens[..3], 0)?,
            &reference_logits(&tokens[..3], &fixture),
        );
        assert_logits(
            &forward(&mut model, &tokens[3..], 3)?,
            &reference_logits(&tokens, &fixture),
        );
    }
    Ok(())
}

#[test]
fn refuses_folded_checkpoint_metadata_at_admission() -> Result<()> {
    let fixture = fixture(GgmlDType::Q2_0, Head::Tied, true)?;
    let error = read_model(&fixture.bytes).unwrap_err().to_string();
    assert!(
        error.contains("Prism Hadamard transforms are unsupported"),
        "{error}"
    );
    Ok(())
}

#[test]
fn packed_lookup_preserves_integer_indices_without_wrapping() -> Result<()> {
    let fixture = fixture(GgmlDType::Q1_0, Head::Tied, false)?;
    let model = read_model(&fixture.bytes)?;
    let ids = [3, 0, 4];
    let lookup = |input: &Tensor| model.embed_tokens.forward(input)?.to_vec2::<f32>();
    let expected = lookup(&Tensor::new(&ids.map(|id| id as u32), &CPU)?)?;
    assert_eq!(
        lookup(&Tensor::new(&ids.map(|id| id as u8), &CPU)?)?,
        expected
    );
    assert_eq!(lookup(&Tensor::new(&ids.map(i64::from), &CPU)?)?, expected);
    for id in [-1, i64::from(u32::MAX) + 1, VOCAB as i64] {
        assert!(lookup(&Tensor::new(&[id], &CPU)?).is_err());
    }
    assert!(lookup(&Tensor::new(&[1.5f32], &CPU)?).is_err());
    Ok(())
}
