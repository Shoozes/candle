use super::*;
use crate::models::qwen4::layer_math::GatedResidual;
use crate::models::qwen4::ple_rows;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const STREAMS: usize = 2;
const HIDDEN: usize = 3;
const CHANNELS: usize = STREAMS * HIDDEN;
const EPS: f64 = 1e-6;
const PREFIX: &str = "tiny.ple.ngram_embedding.";

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/ple-layer-golden.json"
    ))
    .unwrap()
}

fn floats(values: &Value) -> Vec<f32> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

fn numbers(values: &Value) -> Vec<usize> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

fn tensor<D: Into<candle::Shape>>(values: &Value, shape: D, dtype: DType) -> Tensor {
    Tensor::from_vec(floats(values), shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

fn compare(name: &str, actual: &Tensor, expected: &Value, exact: bool) {
    let actual_f32 = actual
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let expected = floats(expected);
    assert_eq!(actual_f32.len(), expected.len(), "{name}");
    for (i, (&got, want)) in actual_f32.iter().zip(expected).enumerate() {
        let pass = if exact {
            got == want
        } else if actual.dtype() == DType::BF16 {
            let a = bf16::from_f32(got).to_bits();
            let b = bf16::from_f32(want).to_bits();
            a.abs_diff(b) <= 1
        } else {
            (got - want).abs() <= 2e-6
        };
        assert!(pass, "{name}[{i}] {:?}: {got} != {want}", actual.dtype());
    }
}

fn layout() -> ngram::Layout {
    ngram::Layout::new(
        ngram::Config {
            vocab_size: 8,
            eos_token_id: 1,
            ngram_size: 2,
            heads_per_ngram: 2,
            row_width: 2,
            padded_rows: 12,
            shard_count: 2,
        },
        ngram::Constants {
            multipliers: vec![3, 5],
            head_vocab_sizes: vec![5, 5],
            head_offsets: vec![0, 5],
        },
        ngram::Limits {
            max_ngram_size: 2,
            max_heads: 2,
            max_shards: 2,
            max_row_width: 2,
            max_chunk_tokens: 8,
            max_output_ids: 16,
        },
    )
    .unwrap()
}

struct Table {
    directory: PathBuf,
    paths: [PathBuf; 2],
}

impl Table {
    fn new(data: &Value) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "candle-qwen4-ple-{}-{nonce}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let paths = [directory.join("part-a"), directory.join("part-z")];
        let table = Self { directory, paths };
        let vals = floats(&data["table"]);
        // File order is reversed with respect to logical shard index.
        for (file, shard) in [1, 0].into_iter().enumerate() {
            let payload = vals[shard * 12..(shard + 1) * 12]
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            let header = serde_json::to_vec(&json!({
                (format!("{PREFIX}shard_{shard}.weight")): {
                    "dtype": "BF16", "shape": [6, 2], "data_offsets": [0, payload.len()]
                }
            }))
            .unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&header);
            bytes.extend_from_slice(&payload);
            fs::write(&table.paths[file], bytes).unwrap();
        }
        table
    }

    fn reader<'a>(&self, layout: &'a ngram::Layout, max_tokens: usize) -> RowReader<'a> {
        RowReader::open(
            layout,
            PREFIX,
            &self.paths,
            ple_rows::Limits {
                max_header_bytes: 4096,
                max_batch_bytes: max_tokens * 8,
            },
        )
        .unwrap()
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        let files = self.paths.iter().map(fs::remove_file).collect::<Vec<_>>();
        let directory = fs::remove_dir(&self.directory);
        if !std::thread::panicking() {
            for file in files {
                file.unwrap();
            }
            directory.unwrap();
        }
    }
}

fn layer(data: &Value, dtype: DType) -> Layer {
    let weights = &data["weights"];
    Layer::new(
        STREAMS,
        HIDDEN,
        EPS,
        Weights {
            key: tensor(&weights["key_proj.weight"], (CHANNELS, 4), dtype),
            value: tensor(&weights["value_proj.weight"], (HIDDEN, 4), dtype),
            key_norm: tensor(&weights["norm_key.weight"], CHANNELS, dtype),
            query_norm: tensor(&weights["norm_query.weight"], CHANNELS, dtype),
            conv_norm: tensor(&weights["norm_conv.weight"], CHANNELS, dtype),
            conv: tensor(&weights["conv1d.weight"], (CHANNELS, 1, 3), dtype),
        },
    )
    .unwrap()
}

#[test]
fn qwen4_grouped_norm_and_gated_residual_match_the_pinned_reference() {
    let data = fixture();
    let count = numbers(&data["tokens"]).len();
    let weights = &data["mix_weights"];
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let expected = &data[name];
        let hidden = tensor(&data["hidden"], (count, CHANNELS), dtype);
        let block = tensor(&data["block"], (count, HIDDEN), dtype);
        let scale = tensor(&weights["hc_norm.weight"], CHANNELS, dtype);
        let norm = GroupedRmsNorm::new(STREAMS, HIDDEN, &scale, EPS).unwrap();
        let normalized = norm.forward(&hidden).unwrap();
        compare(
            "grouped RMSNorm",
            &normalized,
            &expected["norm"],
            dtype == DType::BF16,
        );

        let gate = tensor(&expected["direct_gate"], (count, CHANNELS), dtype);
        let direct = candle_nn::ops::rms_norm_slow(&hidden, &scale, EPS as f32).unwrap();
        let direct = direct
            .to_dtype(DType::F32)
            .unwrap()
            .mul(&gate.to_dtype(DType::F32).unwrap().silu().unwrap())
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        compare(
            "GDN direct-weight control",
            &direct,
            &expected["direct_norm"],
            false,
        );
        if dtype == DType::BF16 {
            let weights = (&scale + 1.0).unwrap().reshape((STREAMS, HIDDEN)).unwrap();
            let early_cast = candle_nn::ops::rms_norm_slow(
                &hidden.reshape((count, STREAMS, HIDDEN)).unwrap(),
                &weights,
                EPS as f32,
            )
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<bf16>()
            .unwrap();
            let correct = normalized.flatten_all().unwrap().to_vec1::<bf16>().unwrap();
            assert_ne!(
                early_cast, correct,
                "fixture must catch premature BF16 cast"
            );
        }

        let down = tensor(
            &weights["input_mix_weight_down.weight"],
            (2, CHANNELS),
            dtype,
        );
        let up = tensor(&weights["input_mix_weight_up.weight"], (CHANNELS, 2), dtype);
        let inject = tensor(
            &weights["block_inject_weight.weight"],
            (STREAMS, CHANNELS),
            dtype,
        );
        let op = GatedResidual::new(norm.clone(), &down, &up, Some(&inject)).unwrap();
        let mixed = op.mix(&hidden).unwrap();
        compare("residual mix", &mixed.mixed, &expected["mixed"], false);
        compare(
            "injection",
            mixed.injection_weights().unwrap(),
            &expected["injection"],
            false,
        );
        compare(
            "residual combine",
            &mixed.combine(&block).unwrap(),
            &expected["combined"],
            false,
        );
        let mix_only = GatedResidual::new(norm, &down, &up, None)
            .unwrap()
            .mix(&hidden)
            .unwrap();
        compare("mix-only", &mix_only.mixed, &expected["mixed"], false);
        assert!(mix_only.combine(&block).is_err());
    }
}

fn compare_sequence(
    state: &mut State<'_, '_>,
    tokens: &[u32],
    hidden: &Tensor,
    chunks: &[usize],
    expected: &Value,
) {
    let mut start = 0;
    for (index, &count) in chunks.iter().enumerate() {
        let part = hidden.narrow(0, start, count).unwrap();
        let expected = &expected[index];
        let mut observed = 0;
        let out = state
            .forward_with(&tokens[start..start + count], &part, |name, value| {
                compare(name, value, &expected[name], name == "embeddings");
                observed += 1;
            })
            .unwrap();
        assert_eq!(observed, 8);
        compare("PLE output", &out, &expected["output"], false);
        assert!(floats(&expected["conv"]).iter().any(|&value| value != 0.0));
        start += count;
    }
}

#[test]
fn qwen4_ple_matches_named_tensors_for_prefill_cached_steps_and_reset() {
    let data = fixture();
    let table = Table::new(&data);
    let layout = layout();
    let tokens = numbers(&data["tokens"])
        .into_iter()
        .map(|n| n as u32)
        .collect::<Vec<_>>();
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16)] {
        let layer = layer(&data, dtype);
        let hidden = tensor(&data["hidden"], (tokens.len(), CHANNELS), dtype);
        let expected = &data[name];
        let mut state = layer.start(table.reader(&layout, tokens.len())).unwrap();
        compare_sequence(
            &mut state,
            &tokens,
            &hidden,
            &[tokens.len()],
            &expected["full"],
        );
        state.reset().unwrap();
        compare_sequence(
            &mut state,
            &tokens,
            &hidden,
            &numbers(&data["cached_splits"]),
            &expected["cached"],
        );
        state.reset().unwrap();
        assert_eq!(state.hash.history(), &[1]);
        assert_eq!(
            state
                .conv
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![0.; 4 * CHANNELS]
        );
        compare_sequence(
            &mut state,
            &tokens,
            &hidden,
            &numbers(&data["reset_splits"]),
            &expected["reset"],
        );
    }
}

#[test]
fn qwen4_ple_row_reader_error_does_not_advance_hash_or_convolution() {
    let data = fixture();
    let table = Table::new(&data);
    let layout = layout();
    let layer = layer(&data, DType::BF16);
    let tokens = numbers(&data["tokens"])
        .into_iter()
        .map(|n| n as u32)
        .collect::<Vec<_>>();
    let hidden = tensor(&data["hidden"], (tokens.len(), CHANNELS), DType::BF16);
    let mut candidate = layer.start(table.reader(&layout, 3)).unwrap();
    let mut control = layer.start(table.reader(&layout, 3)).unwrap();
    let prefill = hidden.narrow(0, 0, 3).unwrap();
    let _ = candidate.forward(&tokens[..3], &prefill).unwrap();
    let _ = control.forward(&tokens[..3], &prefill).unwrap();

    let blocked = hidden.narrow(0, 3, 4).unwrap();
    let err = candidate.forward(&tokens[3..], &blocked).unwrap_err();
    assert!(err.to_string().contains("batch byte limit"), "{err}");
    assert_eq!(candidate.hash.history(), control.hash.history());
    assert_eq!(candidate.reader.stats(), control.reader.stats());
    let words = |x: &Tensor| x.flatten_all().unwrap().to_vec1::<bf16>().unwrap();
    assert_eq!(words(&candidate.conv), words(&control.conv));
    for i in 3..tokens.len() {
        let next = hidden.narrow(0, i, 1).unwrap();
        let a = candidate.forward(&tokens[i..i + 1], &next).unwrap();
        let b = control.forward(&tokens[i..i + 1], &next).unwrap();
        assert_eq!(words(&a), words(&b));
    }
}

#[test]
fn qwen4_packed_ple_matches_dense_forward_and_preserves_cache_on_failure() -> Result<()> {
    use crate::models::qwen4::gguf_ple_rows::tests::Fixture;

    let scales = [1025. / 8192., 1025. / 4096., 1025. / 2048., 1.];
    let fixture = Fixture::with_scales(scales)?;
    let dense = scales.map(|scale| {
        let mut row = [-127.0 * scale; 32];
        row[16..].fill(113.0 * scale);
        row
    });
    let layout = fixture.open(1, 256)?.layout().clone();
    let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
        Ok(tensor
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    let dense_rows = |rows: &mut [[f32; 32]; 4], _: &ngram::Layout, ids: &[u64], shape| {
        let values: Vec<_> = ids.iter().flat_map(|&id| rows[id as usize]).collect();
        Tensor::from_vec(values, shape, &Device::Cpu)
    };

    for dtype in [DType::F32, DType::BF16] {
        let weight = |channels: usize, multiplier: usize| -> Result<Tensor> {
            let data: Vec<_> = (0..channels * 32)
                .map(|i| (((i * multiplier) % 23) as f32 - 11.) / 4096.)
                .collect();
            Tensor::from_vec(data, (channels, 32), &Device::Cpu)?.to_dtype(dtype)
        };
        let norm = Tensor::ones(CHANNELS, dtype, &Device::Cpu)?;
        let conv = Tensor::from_vec(
            vec![0.0625f32; CHANNELS * 4],
            (CHANNELS, 1, 4),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        let layer = Layer::new(
            STREAMS,
            HIDDEN,
            EPS,
            Weights {
                key: weight(CHANNELS, 7)?,
                value: weight(HIDDEN, 5)?,
                key_norm: norm.clone(),
                query_norm: norm.clone(),
                conv_norm: norm,
                conv,
            },
        )?;
        let hidden = Tensor::from_vec(
            (0..5 * CHANNELS)
                .map(|i| (i as f32 - 10.) / 32.)
                .collect::<Vec<_>>(),
            (5, CHANNELS),
            &Device::Cpu,
        )?
        .to_dtype(dtype)?;
        let mut reader = fixture.open(1, 2 * 32 * 4)?;
        let mut packed = layer.start_gguf(&mut reader)?;
        let mut control = layer.start_state(&layout, dense)?;
        let prefix = hidden.narrow(0, 0, 2)?;
        let prefill = bits(&packed.forward(&[2, 3], &prefix)?)?;
        assert_eq!(
            prefill,
            bits(&control.forward_rows(&[2, 3], &prefix, dense_rows, |_, _| {})?)?
        );
        if dtype == DType::F32 {
            let rounded = dense.map(|row| row.map(|value| bf16::from_f32(value).to_f32()));
            let mut rounded_control = layer.start_state(&layout, rounded)?;
            let rounded = rounded_control.forward_rows(&[2, 3], &prefix, dense_rows, |_, _| {})?;
            assert_ne!(
                prefill,
                bits(&rounded)?,
                "fixture must detect an early BF16 conversion"
            );
        }

        let cache = bits(&packed.inner.conv)?;
        let history = packed.inner.hash.history().to_vec();
        let blocked = hidden.narrow(0, 2, 3)?;
        let error = packed.forward(&[4, 5, 6], &blocked).unwrap_err();
        assert!(error.to_string().contains("decoded byte limit"), "{error}");
        assert_eq!(bits(&packed.inner.conv)?, cache);
        assert_eq!(packed.inner.hash.history(), history);
        let decode = hidden.narrow(0, 2, 1)?;
        let next = bits(&packed.forward(&[4], &decode)?)?;
        assert_eq!(
            next,
            bits(&control.forward_rows(&[4], &decode, dense_rows, |_, _| {})?)?
        );
        assert_eq!(bits(&packed.inner.conv)?, bits(&control.conv)?);
        assert_eq!(packed.inner.hash.history(), control.hash.history());

        packed.reset()?;
        assert_eq!(bits(&packed.forward(&[2, 3], &prefix)?)?, prefill);
        assert_eq!(bits(&packed.forward(&[4], &decode)?)?, next);
        assert_eq!(bits(&packed.inner.conv)?, bits(&control.conv)?);
        assert_eq!(packed.inner.hash.history(), control.hash.history());
    }
    Ok(())
}

#[test]
fn gguf_ple_preserves_the_third_dilated_tap_before_rounding() -> Result<()> {
    // Only two taps have support through position 5. At position 6, the
    // middle contribution must survive addition between the large values.
    let mut samples = vec![0.0f32; 16];
    samples[9] = 134_217_728.0;
    samples[12] = 1.0;
    samples[15] = -134_217_728.0;
    let input = Tensor::from_vec(samples, (1, 1, 16), &Device::Cpu)?;
    let weights = Tensor::from_vec(vec![1.0f32; 4], (1, 1, 4), &Device::Cpu)?;
    let output = gguf_short_conv(&input, &weights, 9, 3)?.flatten_all()?;
    assert_eq!(
        output.get(6)?.to_scalar::<f32>()?.to_bits(),
        1.0f32.to_bits()
    );
    Ok(())
}

#[test]
fn qwen4_ple_cache_owns_only_the_detached_convolution_tail() {
    let data = fixture();
    let table = Table::new(&data);
    let layout = layout();
    let layer = layer(&data, DType::BF16);
    let tokens = numbers(&data["tokens"])
        .into_iter()
        .map(|n| n as u32)
        .collect::<Vec<_>>();
    let hidden = tensor(&data["hidden"], (tokens.len(), CHANNELS), DType::BF16);
    let variable = candle::Var::from_tensor(&hidden).unwrap();
    let mut state = layer.start(table.reader(&layout, tokens.len())).unwrap();

    let prefill = state.forward(&tokens, variable.as_tensor()).unwrap();
    assert!(
        prefill.track_op(),
        "the returned chunk still tracks its input"
    );
    {
        let (storage, layout) = state.conv.storage_and_layout();
        let candle::Storage::Cpu(candle::CpuStorage::BF16(words)) = &*storage else {
            panic!("expected a BF16 CPU convolution cache");
        };
        assert_eq!(
            (words.len(), layout.start_offset(), state.conv.track_op()),
            (4 * CHANNELS, 0, false),
            "the cache must own only the four history rows and no autograd graph",
        );
    }

    let next = state
        .forward(&tokens[..1], &hidden.narrow(0, 0, 1).unwrap())
        .unwrap();
    assert!(
        !next.track_op(),
        "cached decode must not depend on the prefill variable"
    );
}
