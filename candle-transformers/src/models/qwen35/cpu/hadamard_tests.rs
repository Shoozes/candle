use super::*;
use crate::models::qwen35::admission::AdmissionLimits;
use candle::quantized::gguf_file::{self, Content, Value};
use candle::DType;
use half::f16;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const HIDDEN: usize = 128;
const FFN: usize = 256;
const STATE: usize = 32;
const GROUPS: usize = 2;
const REPEATS: usize = 2;
const VOCAB: usize = 9;
const BLOCK: usize = 8;

fn sign(col: usize, width: usize) -> f32 {
    if (col * 7 + col / 5 + width / HIDDEN) % 5 < 2 {
        -1.0
    } else {
        1.0
    }
}

// Direct Sylvester entries from the pinned Prism transform, independent of
// Candle's butterfly and in-place permutation implementation.
fn sylvester(row: &[f32]) -> Vec<f32> {
    let mut transformed = Vec::with_capacity(row.len());
    for block in row.chunks_exact(BLOCK) {
        for i in 0..BLOCK {
            let sum = block
                .iter()
                .enumerate()
                .map(|(j, value)| {
                    if (i & j).count_ones().is_multiple_of(2) {
                        *value
                    } else {
                        -*value
                    }
                })
                .sum::<f32>();
            transformed.push(sum / (BLOCK as f32).sqrt());
        }
    }
    transformed
}

fn unfolded_row(latent: &[f32], grouped: bool) -> Vec<f32> {
    let mut row = sylvester(latent);
    for (i, value) in row.iter_mut().enumerate() {
        *value *= sign(i, latent.len());
    }
    if grouped {
        let mut tiled = Vec::with_capacity(row.len());
        for repeat in 0..REPEATS {
            for group in 0..GROUPS {
                let pos = (group * REPEATS + repeat) * STATE;
                tiled.extend_from_slice(&row[pos..pos + STATE]);
            }
        }
        tiled
    } else {
        row
    }
}

fn f32_weight(values: Vec<f32>, shape: Vec<usize>) -> Result<QTensor> {
    QTensor::quantize(
        &Tensor::from_vec(values, shape, &Device::Cpu)?,
        GgmlDType::F32,
    )
}

type Metadata = Vec<(&'static str, Value)>;
type Weights = Vec<(String, QTensor)>;

fn write_model(metadata: &Metadata, tensors: &Weights) -> Result<Vec<u8>> {
    let metadata: Vec<_> = metadata.iter().map(|(name, v)| (*name, v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(name, t)| (name.as_str(), t)).collect();
    let mut output = Cursor::new(Vec::new());
    gguf_file::write(&mut output, &metadata, &tensors)?;
    Ok(output.into_inner())
}

struct Fixture {
    folded: Vec<u8>,
    plain: Vec<u8>,
    latent_head: Vec<f32>,
}

fn fixture(tied: bool, edit_metadata: impl FnOnce(&mut Metadata)) -> Result<Fixture> {
    let mut metadata = vec![
        ("general.architecture", Value::String("qwen35".into())),
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("qwen35".into())),
        (
            "tokenizer.ggml.tokens",
            Value::Array((0..VOCAB).map(|i| Value::String(format!("t{i}"))).collect()),
        ),
        ("qwen35.embedding_length", Value::U32(HIDDEN as u32)),
        ("qwen35.feed_forward_length", Value::U32(FFN as u32)),
        ("qwen35.context_length", Value::U32(12)),
        ("qwen35.block_count", Value::U32(2)),
        ("qwen35.full_attention_interval", Value::U32(2)),
        ("qwen35.attention.head_count", Value::U32(4)),
        ("qwen35.attention.head_count_kv", Value::U32(2)),
        ("qwen35.attention.key_length", Value::U32(STATE as u32)),
        ("qwen35.attention.value_length", Value::U32(STATE as u32)),
        ("qwen35.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("qwen35.rope.dimension_count", Value::U32(8)),
        (
            "qwen35.rope.dimension_sections",
            Value::Array(vec![
                Value::I32(2),
                Value::I32(1),
                Value::I32(1),
                Value::I32(0),
            ]),
        ),
        ("qwen35.rope.freq_base", Value::F32(10_000.)),
        ("qwen35.ssm.conv_kernel", Value::U32(2)),
        ("qwen35.ssm.state_size", Value::U32(STATE as u32)),
        ("qwen35.ssm.group_count", Value::U32(GROUPS as u32)),
        (
            "qwen35.ssm.time_step_rank",
            Value::U32((GROUPS * REPEATS) as u32),
        ),
        ("qwen35.ssm.inner_size", Value::U32(HIDDEN as u32)),
    ];
    let mut folded = Vec::new();
    let mut plain = Vec::new();
    let mut latent_head = Vec::new();
    let mut names = Vec::new();
    let mut dims = vec![
        (hadamard::EMBEDDING.into(), VOCAB, HIDDEN),
        (
            "blk.0.attn_qkv.weight".into(),
            HIDDEN + 2 * STATE * GROUPS,
            HIDDEN,
        ),
        ("blk.0.attn_gate.weight".into(), HIDDEN, HIDDEN),
        ("blk.0.ssm_out.weight".into(), HIDDEN, HIDDEN),
        ("blk.1.attn_q.weight".into(), HIDDEN * 2, HIDDEN),
        ("blk.1.attn_k.weight".into(), STATE * 2, HIDDEN),
        ("blk.1.attn_v.weight".into(), STATE * 2, HIDDEN),
        ("blk.1.attn_output.weight".into(), HIDDEN, HIDDEN),
    ];
    if !tied {
        dims.push((hadamard::OUTPUT.into(), VOCAB, HIDDEN));
    }
    for layer in 0..2 {
        for (suffix, rows, width) in [
            ("ffn_gate.weight", FFN, HIDDEN),
            ("ffn_up.weight", FFN, HIDDEN),
            ("ffn_down.weight", HIDDEN, FFN),
        ] {
            dims.push((format!("blk.{layer}.{suffix}"), rows, width));
        }
    }
    for (index, (name, rows, width)) in dims.into_iter().enumerate() {
        let data: Vec<_> = (0..rows * width)
            .map(|i| (((i * 41 + i / 17 + index * 13) % 77) as f32 - 38.0) * 0.0015)
            .collect();
        let shape = vec![rows, width];
        let weight = if name == hadamard::EMBEDDING && tied {
            let tensor = Tensor::from_vec(data, shape.clone(), &Device::Cpu)?;
            let packed = QTensor::quantize(&tensor, GgmlDType::PTQ1_0)?;
            latent_head = packed.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?;
            packed
        } else {
            f32_weight(data, shape.clone())?
        };
        let basis = weight
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let restored = basis
            .chunks_exact(width)
            .flat_map(|row| unfolded_row(row, !tied && name.ends_with(".ssm_out.weight")))
            .collect();
        if name != hadamard::EMBEDDING {
            names.push(Value::String(name.clone()));
        }
        plain.push((name.clone(), f32_weight(restored, shape)?));
        folded.push((name, weight));
    }
    let mut dense = vec![
        ("output_norm.weight".into(), vec![HIDDEN], vec![1.; HIDDEN]),
        (
            "blk.0.ssm_conv1d.weight".into(),
            vec![HIDDEN + 2 * STATE * GROUPS, 2],
            [0.26, 0.71].repeat(HIDDEN + 2 * STATE * GROUPS),
        ),
        (
            "blk.0.ssm_a".into(),
            vec![HIDDEN / STATE],
            vec![-0.2, -0.4, -0.6, -0.8],
        ),
        (
            "blk.0.ssm_dt.bias".into(),
            vec![HIDDEN / STATE],
            vec![0.1, -0.1, 0.2, 0.4],
        ),
        ("blk.0.ssm_norm.weight".into(), vec![STATE], vec![1.; STATE]),
        (
            "blk.1.attn_q_norm.weight".into(),
            vec![STATE],
            vec![1.; STATE],
        ),
        (
            "blk.1.attn_k_norm.weight".into(),
            vec![STATE],
            vec![1.; STATE],
        ),
    ];
    for layer in 0..2 {
        for name in ["attn_norm", "post_attention_norm"] {
            dense.push((
                format!("blk.{layer}.{name}.weight"),
                vec![HIDDEN],
                vec![1.; HIDDEN],
            ));
        }
    }
    for name in ["alpha", "beta"] {
        let rows = HIDDEN / STATE;
        let data = (0..rows * HIDDEN)
            .map(|i| (i % 37) as f32 * 0.002 - 0.03)
            .collect();
        dense.push((format!("blk.0.ssm_{name}.weight"), vec![rows, HIDDEN], data));
    }
    for (name, shape, values) in dense {
        folded.push((name.clone(), f32_weight(values.clone(), shape.clone())?));
        plain.push((name, f32_weight(values, shape)?));
    }
    let plain = write_model(&metadata, &plain)?;
    let sign_values = [HIDDEN, FFN]
        .into_iter()
        .flat_map(|width| (0..width).map(move |i| Value::I32(sign(i, width) as i32)))
        .collect();
    metadata.extend([
        (
            "prism.hadamard.version",
            Value::U32(if tied { 2 } else { 1 }),
        ),
        ("prism.hadamard.tied_output", Value::Bool(tied)),
        ("prism.hadamard.block_size", Value::U32(BLOCK as u32)),
        (
            "prism.hadamard.transform",
            Value::String("normalized-sylvester-walsh-hadamard".into()),
        ),
        (
            "prism.hadamard.axis",
            Value::String("input-last-dimension".into()),
        ),
        ("prism.hadamard.sign_mode", Value::String("explicit".into())),
        (
            "prism.hadamard.sign_widths",
            Value::Array(vec![Value::I32(HIDDEN as i32), Value::I32(FFN as i32)]),
        ),
        ("prism.hadamard.sign_values", Value::Array(sign_values)),
        ("prism.hadamard.weight_names", Value::Array(names)),
        (
            "prism.hadamard.inverse_weight_names",
            Value::Array(vec![Value::String(hadamard::EMBEDDING.into())]),
        ),
        ("prism.hadamard.gdn_v_grouped", Value::Bool(!tied)),
    ]);
    edit_metadata(&mut metadata);
    Ok(Fixture {
        folded: write_model(&metadata, &folded)?,
        plain,
        latent_head,
    })
}

fn with_artifact<T>(bytes: &[u8], operation: impl FnOnce(&mut Artifact) -> Result<T>) -> Result<T> {
    struct Temporary(PathBuf);
    impl Drop for Temporary {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "candle-hadamard-{}-{}.gguf",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let fixture = Temporary(path);
    file.write_all(bytes)?;
    drop(file);
    let sha = format!("{:x}", Sha256::digest(bytes));
    let mut artifact = Artifact::open(
        &fixture.0,
        &sha,
        AdmissionLimits {
            max_file_bytes: 4_000_000,
            max_header_bytes: 32_768,
            max_tensors: 48,
            max_metadata: 64,
            max_string_bytes: 256,
            max_array_elements: 1_024,
            max_layers: 2,
            max_tensor_bytes: 512_000,
            max_total_tensor_bytes: 3_000_000,
        },
    )?;
    operation(&mut artifact)
}

fn close(actual: &[f32], expected: &[f32], eps: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= eps,
            "element {index}: found {a}, expected {e}"
        );
    }
}

fn tied_reference(hidden: &[f32], latent_rows: &[f32]) -> Vec<f32> {
    let den = (hidden.iter().map(|x| x * x).sum::<f32>() / HIDDEN as f32 + 1e-5).sqrt();
    let signed: Vec<_> = hidden
        .iter()
        .enumerate()
        .map(|(i, x)| x / den * sign(i, HIDDEN))
        .collect();
    let mut activations = sylvester(&signed);
    for block in activations.chunks_exact_mut(32) {
        let max = block.iter().map(|x| x.abs()).fold(0., f32::max);
        let inverse = if max == 0. { 0. } else { 127. / max };
        let stored = f16::from_f32(max / 127.).to_f32();
        for value in block {
            *value = (*value * inverse).round_ties_even() * stored;
        }
    }
    latent_rows
        .chunks_exact(HIDDEN)
        .map(|row| row.iter().zip(&activations).map(|(w, x)| w * x).sum())
        .collect()
}

#[test]
fn explicit_grouped_and_latent_tied_models_match_independent_unfolding() -> Result<()> {
    for tied in [false, true] {
        let fixture = fixture(tied, |_| {})?;
        let (mut folded, mut grouped_cpu) = with_artifact(&fixture.folded, |artifact| {
            Ok((
                CpuModel::load(artifact, 8, 1_000_000)?,
                CpuModel::load(artifact, 8, 1_000_000)?,
            ))
        })?;
        grouped_cpu.projection_mode = HybridProjectionMode::Grouped;
        let mut plain = with_artifact(&fixture.plain, |artifact| {
            CpuModel::load(artifact, 8, 1_000_000)
        })?;
        if tied {
            let QMatMul::QTensor(head) = &folded.output.weight else {
                panic!("latent tied head must remain packed")
            };
            assert!(Arc::ptr_eq(head, &folded.embedding));
        }
        let mut recurrent_signal = false;
        for token in [1, 3, 2, 7] {
            let mut plain_trace = Vec::new();
            let mut folded_trace = Vec::new();
            let mut plain_hidden = Vec::new();
            let expected = plain.decode_observed(
                token,
                Some(&mut |layer, name, row| {
                    if layer == 1 && name == "l_out" {
                        plain_hidden = row.to_vec();
                    }
                    if name == "linear_attn_out" {
                        recurrent_signal |= row.iter().any(|x| x.abs() > 1e-3);
                    }
                    plain_trace.push((layer, name.to_owned(), row.to_vec()));
                }),
            )?;
            let actual = folded.decode_observed(
                token,
                Some(&mut |layer, name, row| {
                    folded_trace.push((layer, name.to_owned(), row.to_vec()));
                }),
            )?;
            assert_eq!(folded_trace.len(), plain_trace.len());
            for ((al, an, a), (el, en, e)) in folded_trace.iter().zip(&plain_trace) {
                assert_eq!((al, an), (el, en));
                close(a, e, 0.0002);
            }
            let expected = if tied {
                tied_reference(&plain_hidden, &fixture.latent_head)
            } else {
                expected
            };
            close(&actual, &expected, 0.001);
            assert_eq!(grouped_cpu.decode(token)?, actual);
        }
        assert!(recurrent_signal);
        let image = ImageEmbeddings {
            values: Tensor::zeros((1, HIDDEN), DType::F32, &Device::Cpu)?,
            height: 1,
            width: 1,
        };
        let position = folded.position();
        let error = folded.prefill_image(&[7], &image, &[1]).unwrap_err();
        assert!(error
            .to_string()
            .contains("Hadamard admission is text only"));
        assert_eq!(folded.position(), position);
        folded.reset();
        grouped_cpu.reset();
        assert_eq!(
            folded.prefill(&[7, 2, 1])?,
            grouped_cpu.prefill(&[7, 2, 1])?
        );
    }
    Ok(())
}

#[test]
fn malformed_transform_metadata_fails_at_artifact_admission() -> Result<()> {
    let cases = [
        ("prism.hadamard.version", Value::U32(1), "version 1"),
        ("prism.hadamard.block_size", Value::U32(3), "power of two"),
        (
            "prism.hadamard.block_size",
            Value::U32(256),
            "misaligned Hadamard sign",
        ),
        (
            "prism.hadamard.axis",
            Value::String("output".into()),
            "transform or axis",
        ),
        (
            "prism.hadamard.sign_widths",
            Value::Array(vec![Value::I32(128), Value::I32(128)]),
            "duplicate or misaligned",
        ),
        (
            "prism.hadamard.sign_values",
            Value::Array(vec![Value::I32(0); HIDDEN + FFN]),
            "must be I32",
        ),
        (
            "prism.hadamard.sign_values",
            Value::Array(vec![Value::I32(1)]),
            "length mismatch",
        ),
        (
            "prism.hadamard.inverse_weight_names",
            Value::Array(vec![]),
            "latent tied embeddings",
        ),
        (
            "prism.hadamard.weight_names",
            Value::Array(vec![Value::String("blk.0.ssm_alpha.weight".into())]),
            "not an eligible projection",
        ),
        (
            "prism.hadamard.weight_names",
            Value::Array(vec![Value::String("blk.0.ssm_out.weight".into()); 2]),
            "duplicate Hadamard weight",
        ),
    ];
    for (key, value, expected) in cases {
        let model = fixture(true, |metadata| {
            metadata
                .iter_mut()
                .find(|(name, _)| *name == key)
                .unwrap()
                .1 = value;
        })?;
        let error = with_artifact(&model.folded, |_| Ok(()))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{key}: {error}");
    }
    let model = fixture(false, |metadata| {
        metadata
            .iter_mut()
            .find(|(name, _)| *name == "prism.hadamard.version")
            .unwrap()
            .1 = Value::U32(2);
        metadata
            .iter_mut()
            .find(|(name, _)| *name == "prism.hadamard.tied_output")
            .unwrap()
            .1 = Value::Bool(true);
    })?;
    let error = with_artifact(&model.folded, |_| Ok(()))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requires output.weight to be absent"),
        "{error}"
    );
    Ok(())
}

#[test]
fn projection_and_lookup_orders_differ_on_mixed_signs() -> Result<()> {
    let fixture = fixture(true, |_| {})?;
    let content = Content::read(&mut Cursor::new(&fixture.folded))?;
    with_artifact(&fixture.folded, |artifact| {
        let plan = artifact.hadamard.as_ref().unwrap();
        assert!(plan.tied_output);
        let transform = plan.embedding.as_ref().unwrap();
        let input = (0..HIDDEN)
            .map(|i| (i % 13) as f32 - 5.0)
            .collect::<Vec<_>>();
        let forward = transform.forward(&input)?;
        let expected = sylvester(
            &input
                .iter()
                .enumerate()
                .map(|(i, v)| v * sign(i, HIDDEN))
                .collect::<Vec<_>>(),
        );
        close(&forward, &expected, 0.00001);
        let mut inverse = input;
        let expected_lookup = unfolded_row(&inverse, false);
        transform.inverse_lookup(&mut inverse)?;
        close(&inverse, &expected_lookup, 0.00001);
        assert!(forward
            .iter()
            .zip(&inverse)
            .any(|(f, i)| (f - i).abs() > 1.0));
        let forward_names = content.metadata["prism.hadamard.weight_names"].to_vec()?;
        for name in forward_names {
            assert!(plan.forward(name.to_string()?).is_some());
        }
        Ok(())
    })
}

const BONSAI_2_SHA256: &str = "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa";
const BONSAI_2_BYTES: u64 = 429_183_456;
const BONSAI_2_VOCAB: usize = 248_320;
const BONSAI_2_PROMPT: [u32; 4] = [791, 4058, 315, 9826];
const BONSAI_2_DECODE: [u32; 2] = [374, 220];
const MAX_LOGPROB_ERROR: f64 = 0.05;

fn prove_packed_residency<'a>(
    model: &'a CpuModel,
    artifact: &mut Artifact,
    check_bytes: bool,
) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::{Read, Seek, SeekFrom};

    let QMatMul::QTensor(output) = &model.output.weight else {
        bail!("Bonsai output head was expanded")
    };
    assert!(Arc::ptr_eq(&model.embedding, output));
    assert!(model.embedding_inverse.is_some() && model.output.transform.is_some());

    let mut resident = BTreeMap::<String, &'a Arc<QTensor>>::new();
    resident.insert("token_embd.weight".into(), &model.embedding);
    let mut add = |name: String, projection: &'a Projection| -> Result<()> {
        let QMatMul::QTensor(weight) = &projection.weight else {
            bail!("{name} was expanded")
        };
        assert!(projection.transform.is_some(), "{name}");
        assert!(resident.insert(name, weight).is_none());
        Ok(())
    };
    for (index, layer) in model.layers.iter().enumerate() {
        let prefix = format!("blk.{index}");
        for (suffix, projection) in [
            ("ffn_gate.weight", &layer.gate),
            ("ffn_up.weight", &layer.up),
            ("ffn_down.weight", &layer.down),
        ] {
            add(format!("{prefix}.{suffix}"), projection)?;
        }
        match &layer.mixer {
            Mixer::Recurrent(r) => {
                for (suffix, projection) in [
                    ("attn_qkv.weight", &r.qkv),
                    ("attn_gate.weight", &r.z),
                    ("ssm_out.weight", &r.out),
                ] {
                    add(format!("{prefix}.{suffix}"), projection)?;
                }
            }
            Mixer::Attention(a) => {
                for (suffix, projection) in [
                    ("attn_q.weight", &a.q),
                    ("attn_k.weight", &a.k),
                    ("attn_v.weight", &a.v),
                    ("attn_output.weight", &a.out),
                ] {
                    add(format!("{prefix}.{suffix}"), projection)?;
                }
            }
        }
    }
    assert_eq!(resident.len(), 151);
    assert!(artifact
        .tensors
        .iter()
        .filter(|(_, info)| info.dtype == GgmlDType::PTQ1_0)
        .map(|(name, _)| name)
        .eq(resident.keys()));

    let mut unique = BTreeSet::new();
    let mut packed_bytes = 0;
    let mut dense_equivalent_bytes = 0;
    let mut buffer = vec![0u8; 1024 * 1024];
    for (name, tensor) in resident {
        let info = &artifact.tensors[&name];
        let (offset, payload_bytes) = (info.byte_start, info.byte_len);
        assert!(unique.insert(Arc::as_ptr(tensor)), "{name}");
        assert_eq!(tensor.dtype(), GgmlDType::PTQ1_0, "{name}");
        assert!(tensor.device().is_cpu(), "{name}");
        assert_eq!(tensor.shape().dims(), info.shape, "{name}");
        assert_eq!(
            tensor.storage_size_in_bytes() as u64,
            payload_bytes,
            "{name}"
        );
        packed_bytes += payload_bytes;
        dense_equivalent_bytes += tensor.shape().elem_count() as u64 * 4;
        if check_bytes {
            let std::borrow::Cow::Borrowed(data) = tensor.data()? else {
                bail!("{name} did not expose resident CPU storage")
            };
            let file = artifact.file();
            file.seek(SeekFrom::Start(offset))?;
            for chunk in data.chunks(buffer.len()) {
                file.read_exact(&mut buffer[..chunk.len()])?;
                assert!(chunk == &buffer[..chunk.len()], "{name} differs from GGUF");
            }
        }
    }
    println!(
        "residency phase={} tensors={} packed_bytes={packed_bytes} f32_equivalent_bytes={dense_equivalent_bytes} shared_head=true payloads_compared={check_bytes}",
        if check_bytes { "after_replay" } else { "after_load" },
        unique.len(),
    );
    Ok(())
}

fn bonsai_trace(model: &mut CpuModel) -> Result<[Vec<f32>; 3]> {
    assert_eq!(model.position(), 0);
    let first = model.prefill(&BONSAI_2_PROMPT)?;
    assert_eq!(model.position(), BONSAI_2_PROMPT.len());
    let second = model.decode(BONSAI_2_DECODE[0])?;
    let third = model.decode(BONSAI_2_DECODE[1])?;
    assert_eq!(
        model.position(),
        BONSAI_2_PROMPT.len() + BONSAI_2_DECODE.len()
    );
    Ok([first, second, third])
}

fn compare_bonsai_logits(actual: &[f32], expected: &[f32], step: usize) -> bool {
    assert_eq!(actual.len(), BONSAI_2_VOCAB);
    assert!(actual.iter().chain(expected).all(|v| v.is_finite()));
    let mut rank: Vec<_> = (0..expected.len()).collect();
    rank.select_nth_unstable_by(10, |&a, &b| {
        expected[b].total_cmp(&expected[a]).then(a.cmp(&b))
    });
    rank[..10].sort_unstable_by(|&a, &b| expected[b].total_cmp(&expected[a]).then(a.cmp(&b)));
    let actual_top = actual
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .unwrap();
    let normalizer = |logits: &[f32], top: usize| {
        let max = f64::from(logits[top]);
        max + logits
            .iter()
            .map(|&l| (f64::from(l) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let normalization_gap = normalizer(actual, actual_top) - normalizer(expected, rank[0]);
    let error = |i| (f64::from(actual[i]) - f64::from(expected[i]) - normalization_gap).abs();
    let max_top_error = rank[..10].iter().map(|&i| error(i)).fold(0.0_f64, f64::max);
    let all_rms =
        ((0..expected.len()).map(|i| error(i).powi(2)).sum::<f64>() / expected.len() as f64).sqrt();
    println!("parity step={step} prism_top={} candle_top={actual_top} top10_logprob_max={max_top_error:.9} vocabulary_logprob_rms={all_rms:.9}", rank[0]);
    actual_top == rank[0] && max_top_error <= MAX_LOGPROB_ERROR
}

#[test]
#[ignore = "requires the pinned Bonsai 2 2B PTQ1_0 GGUF, Prism CPU logits, and a bounded Job"]
fn pinned_bonsai2_cpu_parity_and_packed_residency() -> Result<()> {
    let required =
        |name| std::env::var(name).map_err(|err| candle::Error::Msg(format!("set {name}: {err}")));
    let path = PathBuf::from(required("BONSAI_2_GGUF")?);
    let reference = PathBuf::from(required("BONSAI_2_REFERENCE_LOGITS")?);
    assert_eq!(std::fs::metadata(&path)?.len(), BONSAI_2_BYTES);
    assert_eq!(
        std::fs::metadata(&reference)?.len(),
        (3 * BONSAI_2_VOCAB * std::mem::size_of::<f32>()) as u64
    );
    let logits_bytes = std::fs::read(reference)?;
    let mut artifact = Artifact::open(
        &path,
        BONSAI_2_SHA256,
        AdmissionLimits {
            max_file_bytes: BONSAI_2_BYTES,
            max_header_bytes: 12 * 1024 * 1024,
            max_tensors: 320,
            max_metadata: 128,
            max_string_bytes: 1024 * 1024,
            max_array_elements: 1024 * 1024,
            max_layers: 24,
            max_tensor_bytes: 112 * 1024 * 1024,
            max_total_tensor_bytes: BONSAI_2_BYTES,
        },
    )?;
    assert_eq!(artifact.tensors.len(), 320);
    let mut model = CpuModel::load(&mut artifact, 32, 64 * 1024 * 1024)?;
    prove_packed_residency(&model, &mut artifact, false)?;
    let first = bonsai_trace(&mut model)?;
    if let Some(path) = std::env::var_os("BONSAI_2_CAPTURE_LOGITS") {
        let file = std::fs::File::options()
            .write(true)
            .create_new(true)
            .open(path)?;
        let mut writer = std::io::BufWriter::new(file);
        for &logit in first.iter().flatten() {
            writer.write_all(&logit.to_le_bytes())?;
        }
        writer.flush()?;
    }
    let mut matched = true;
    for (step, reference) in logits_bytes.chunks_exact(4 * BONSAI_2_VOCAB).enumerate() {
        let logits: Vec<_> = reference
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        matched &= compare_bonsai_logits(&first[step], &logits, step);
    }
    model.reset();
    let replay = bonsai_trace(&mut model)?;
    assert!(first
        .iter()
        .flatten()
        .zip(replay.iter().flatten())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    println!("candle_reset_exact=true steps=3");
    prove_packed_residency(&model, &mut artifact, true)?;
    assert!(matched, "Bonsai CPU parity requires matching top-1 and max top-10 logprob error <= {MAX_LOGPROB_ERROR}");
    Ok(())
}
