use candle_core::quantized::ggml_file::qtensor_from_ggml;
use candle_core::quantized::gguf_file::{self, Content, Value};
use candle_core::quantized::{
    with_cpu_quantized_matmul_mode, CpuQuantizedMatmulMode, GgmlDType, QMatMul, QTensor,
};
use candle_core::{DType, Device, Module, Result, Tensor};
use half::{bf16, f16};
use std::io::Cursor;

const CPU: Device = Device::Cpu;
const WIDTH: usize = 256;
const ROWS: usize = 7;

const FORMATS: [(GgmlDType, u32, usize, usize); 4] = [
    (GgmlDType::Q1_0, 41, 128, 18),
    (GgmlDType::Q2_0, 42, 64, 18),
    (GgmlDType::PQ2_0, 142, 128, 34),
    (GgmlDType::PTQ1_0, 143, 128, 28),
];

// PTQ1_0 fixtures use three cyclic trit assignments, so each array position
// takes all three values, including the transitions at 80, 120 and 128.
const PTQ_CODES: [[u8; 26]; 3] = [
    [
        21, 104, 163, 18, 116, 210, 160, 62, 54, 194, 112, 150, 37, 114, 211, 238, 111, 0, 101,
        147, 163, 51, 74, 195, 174, 73,
    ],
    [
        120, 219, 176, 133, 241, 82, 192, 104, 144, 37, 202, 183, 152, 242, 80, 24, 201, 128, 225,
        189, 176, 150, 107, 35, 45, 105,
    ],
    [
        244, 62, 45, 232, 27, 92, 32, 219, 186, 152, 70, 51, 194, 28, 93, 123, 72, 255, 58, 48, 45,
        183, 203, 153, 162, 203,
    ],
];

fn fixture_trit(idx: usize, pattern: usize) -> f32 {
    ((idx * idx + idx / 5 + idx / 7 + pattern) % 3) as f32 - 1.0
}

// Pinned scalar dequantization tables from Prism's ggml-quants.c. Build the
// expected values alongside the packed bytes without decoding those bytes.
fn fixture(dtype: GgmlDType) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut dense = Vec::new();
    for block in 0..(ROWS * WIDTH / dtype.block_size()) {
        let scale = [0.5, 1.0, 0.25, 2.0][block % 4];
        let scale_bytes = f16::from_f32(scale).to_le_bytes();
        match dtype {
            GgmlDType::Q1_0 => {
                bytes.extend(scale_bytes);
                for byte in 0..16 {
                    let pos = (block + byte) % 8;
                    bytes.push(1 << pos);
                    dense.extend((0..8).map(|idx| if idx == pos { scale } else { -scale }));
                }
            }
            GgmlDType::Q2_0 | GgmlDType::PQ2_0 => {
                bytes.extend(scale_bytes);
                for byte in 0..dtype.block_size() / 4 {
                    const CODES: [u8; 4] = [0xe4, 0x39, 0x4e, 0x93];
                    let rotated = [-1.0, 0.0, 1.0, 2.0];
                    let pos = (block + byte) % 4;
                    bytes.push(CODES[pos]);
                    dense.extend((0..4).map(|idx| rotated[(idx + pos) % 4] * scale));
                }
            }
            GgmlDType::PTQ1_0 => {
                let pattern = block % PTQ_CODES.len();
                bytes.extend(PTQ_CODES[pattern]);
                bytes.extend(scale_bytes);
                dense.extend((0..128).map(|idx| fixture_trit(idx, pattern) * scale));
            }
            _ => unreachable!(),
        }
    }
    (bytes, dense)
}

#[test]
fn gguf_loads_exact_packed_bytes_and_only_looks_up_requested_rows() -> Result<()> {
    for (dtype, type_id, block_size, block_bytes) in FORMATS {
        assert_eq!(dtype.type_size(), block_bytes);
        assert_eq!(dtype.block_size(), block_size);
        let (bytes, dense) = fixture(dtype);
        let mut file = directory(&[("weight", &[WIDTH as u64, ROWS as u64], type_id, 0)]);
        file.extend(&bytes);
        let mut reader = Cursor::new(file);
        let contents = Content::read(&mut reader)?;
        let weights = contents.tensor(&mut reader, "weight", &CPU)?;
        assert_eq!(weights.dtype(), dtype);
        assert_eq!(weights.shape().dims(), &[ROWS, WIDTH]);
        assert_eq!(weights.storage_size_in_bytes(), bytes.len());
        assert_eq!(weights.data()?.as_ref(), bytes.as_slice());
        assert_eq!(
            weights.dequantize(&CPU)?.flatten_all()?.to_vec1::<f32>()?,
            dense
        );

        let ids = Tensor::new(&[[6u32, 0], [2, 6]], &CPU)?;
        let selected = weights.embedding(&ids)?;
        assert_eq!(selected.dims(), &[2, 2, WIDTH]);
        let expected: Vec<_> = [6, 0, 2, 6]
            .into_iter()
            .flat_map(|i| dense[i * WIDTH..(i + 1) * WIDTH].iter().copied())
            .collect();
        assert_eq!(selected.flatten_all()?.to_vec1::<f32>()?, expected);
        assert!(weights
            .embedding(&Tensor::new(&[ROWS as u32], &CPU)?)
            .is_err());

        let mut written = Cursor::new(Vec::new());
        gguf_file::write(&mut written, &[], &[("weight", &weights)])?;
        written.set_position(0);
        let result = Content::read(&mut written)?.tensor(&mut written, "weight", &CPU)?;
        assert_eq!(result.dtype(), dtype);
        assert_eq!(result.data()?.as_ref(), bytes.as_slice());
    }
    Ok(())
}

// Scalar ggml Q8_0 reference uses one independently rounded fp16 scale
// per 32 elements, with integer codes rounded using the unrounded scale.
fn reference_activation(input: &[f32]) -> Vec<f32> {
    input
        .chunks_exact(32)
        .flat_map(|values| {
            let max = values.iter().map(|&v| v.abs()).fold(0.0, f32::max);
            let scale = max / 127.0;
            let inv = if max == 0.0 { 0.0 } else { 1.0 / scale };
            let stored_scale = f16::from_f32(scale).to_f32();
            values.iter().map(move |v| (v * inv).round() * stored_scale)
        })
        .collect()
}

fn reference_matmul(input: &[f32], weights: &[f32]) -> Vec<f32> {
    input
        .chunks_exact(WIDTH)
        .flat_map(|row| {
            let activation = reference_activation(row);
            weights
                .chunks_exact(WIDTH)
                .map(move |weight| weight.iter().zip(&activation).map(|(w, x)| w * x).sum())
        })
        .collect()
}

#[test]
fn packed_cpu_matmul_uses_independent_q8_activation_blocks() -> Result<()> {
    for (dtype, ..) in FORMATS {
        let (bytes, dense) = fixture(dtype);
        let weights = qtensor_from_ggml(dtype, &bytes, vec![ROWS, WIDTH], &CPU)?;
        let projection = QMatMul::from_qtensor(weights)?;
        assert!(matches!(projection, QMatMul::QTensor(_)));
        for count in [1, 9, 17] {
            let input: Vec<f32> = (0..count * WIDTH)
                .map(|idx| {
                    let block_scale = [1.0, 0.0, 4.0, 0.25, 0.5][idx / 32 % 5];
                    ((idx * 11 % 43) as f32 - 20.25) * block_scale / 16.0
                })
                .collect();
            let expected = reference_matmul(&input, &dense);
            let xs = Tensor::from_vec(input.clone(), (count, WIDTH), &CPU)?;
            for mode in [
                CpuQuantizedMatmulMode::Auto,
                CpuQuantizedMatmulMode::GenericTiled,
                CpuQuantizedMatmulMode::GenericRowwise,
            ] {
                let actual = with_cpu_quantized_matmul_mode(mode, || projection.forward(&xs))?;
                let actual = actual.flatten_all()?.to_vec1::<f32>()?;
                assert_close(&actual, &expected, 0.0002);
            }
            for precision in [DType::F16, DType::BF16] {
                let xs = xs.to_dtype(precision)?;
                let input = xs.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let expected: Vec<_> = reference_matmul(&input, &dense)
                    .into_iter()
                    .map(|value| match precision {
                        DType::F16 => f16::from_f32(value).to_f32(),
                        _ => bf16::from_f32(value).to_f32(),
                    })
                    .collect();
                let actual = projection.forward(&xs)?.to_dtype(DType::F32)?;
                assert_close(&actual.flatten_all()?.to_vec1::<f32>()?, &expected, 0.0002);
            }
        }
    }
    Ok(())
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "entry {idx}: {actual} vs {expected}"
        );
    }
}

fn directory(entries: &[(&str, &[u64], u32, u64)]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    for &(name, dims, dtype, offset) in entries {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((dims.len() as u32).to_le_bytes());
        for &dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(dtype.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes
}

fn reject(entries: &[(&str, &[u64], u32, u64)], payload_bytes: usize, expected: &str) {
    let mut bytes = directory(entries);
    bytes.resize(bytes.len() + payload_bytes, 0);
    let error = Content::read(&mut Cursor::new(bytes)).unwrap_err();
    assert!(error.to_string().contains(expected), "{error}");
}

#[test]
fn refuses_legacy_ambiguous_and_malformed_gguf_spans() {
    let weight = ("weight", &[2048, 1][..], 42, 0);
    // 16 * 34 legacy bytes pad to 544, while 32 * 18 current bytes need 576.
    reject(&[weight, ("next", &[1], 0, 544)], 576, "legacy Prism Q2_0");
    reject(&[weight], 544, "legacy Prism Q2_0");
    reject(&[("one_row", &[128, 1], 42, 0)], 64, "ambiguous Q2_0");
    reject(&[weight], 543, "invalid Q2_0 span");
    reject(&[weight, ("next", &[1], 0, 32)], 576, "invalid Q2_0 span");
    reject(&[("misaligned", &[128], 41, 1)], 64, "misaligned");
    reject(
        &[("duplicate", &[128], 41, 0), ("also_here", &[1], 0, 0)],
        64,
        "offset",
    );
    reject(&[("bad_width", &[32, 2], 42, 0)], 32, "last dim");
    reject(
        &[("dense", &[16], 0, 0), ("overlap", &[64], 42, 32)],
        64,
        "overlaps the previous tensor",
    );
    reject(
        &[
            ("dense", &[64], 0, 0),
            ("intervening", &[1], 0, 32),
            ("packed", &[128], 143, 64),
        ],
        256,
        "overlaps a previous tensor",
    );
    reject(
        &[("overflow", &[128, 1 << 21, 1 << 21, 1 << 21], 41, 0)],
        32,
        "element count overflow",
    );
    reject(
        &[("past_eof", &[64], 42, 1 << 48)],
        32,
        "exceeds file bounds",
    );
    reject(&[("empty", &[64, 0], 42, 0)], 32, "nonzero dimensions");
    reject(
        &[("truncated_pq2", &[128], 142, 0)],
        33,
        "invalid PQ2_0 span",
    );
    reject(
        &[("truncated_ptq1", &[128], 143, 0)],
        27,
        "invalid PTQ1_0 span",
    );
    reject(&[("ptq1_bad_width", &[64, 2], 143, 0)], 32, "last dim");
    reject(&[("other_prism_type", &[128], 144, 0)], 64, "unknown dtype");
    reject(&[("prism_kv_type", &[128], 145, 0)], 64, "unknown dtype");
}

#[test]
fn raw_blocks_accept_unaligned_addresses_and_reject_bad_sizes() -> Result<()> {
    let mut bytes = vec![0xff];
    bytes.extend(0x3c00u16.to_le_bytes());
    bytes.extend([0xe4; 16]);
    let weights = qtensor_from_ggml(GgmlDType::Q2_0, &bytes[1..], vec![1, 64], &CPU)?;
    assert_eq!(
        &weights.dequantize(&CPU)?.to_vec2::<f32>()?[0][..4],
        &[-1., 0., 1., 2.]
    );
    for data in [&bytes[..], &bytes[2..]] {
        assert!(qtensor_from_ggml(GgmlDType::Q2_0, data, vec![1, 64], &CPU).is_err());
    }
    assert!(qtensor_from_ggml(GgmlDType::Q2_0, &bytes[1..], vec![2, 32], &CPU).is_err());
    Ok(())
}

#[test]
fn deterministic_reference_encoders_and_ambiguous_gguf_writer() -> Result<()> {
    let binary = Tensor::from_vec([-0.5, 0.5].repeat(64), (1, 128), &CPU)?;
    let weights = QTensor::quantize(&binary, GgmlDType::Q1_0)?;
    assert_eq!(&weights.data()?.as_ref()[..2], &0x3800u16.to_le_bytes());
    assert_eq!(&weights.data()?.as_ref()[2..], &[0xaa; 16]);

    let ternary = Tensor::from_vec([-1.0, -0.25, 0.5, 1.0].repeat(32), (1, 128), &CPU)?;
    let weights = QTensor::quantize(&ternary, GgmlDType::Q2_0)?;
    let data = weights.data()?;
    for block in data.chunks_exact(18) {
        assert_eq!(&block[..2], &0x3c00u16.to_le_bytes());
        assert_eq!(&block[2..], &[0xa4; 16]);
    }
    let mut file = Cursor::new(Vec::new());
    assert!(gguf_file::write(&mut file, &[], &[("ambiguous", &weights)]).is_err());
    assert!(file.into_inner().is_empty());
    assert!(QTensor::quantize_imatrix(&ternary, &[1.; 128], GgmlDType::Q2_0).is_err());
    Ok(())
}

#[test]
fn prism_float_encoders_match_reference_bytes() -> Result<()> {
    let mut pq2_input = [-1.0, -0.25, 0.5, 1.0].repeat(32);
    pq2_input.extend([-2.0, -0.5, 1.0, 2.0].repeat(32));
    let pq2_input = Tensor::from_vec(pq2_input, (1, 256), &CPU)?;
    let weights = QTensor::quantize(&pq2_input, GgmlDType::PQ2_0)?;
    let bytes = weights.data()?;
    for (block, scale) in bytes.chunks_exact(34).zip([0x3c00u16, 0x4000]) {
        assert_eq!(&block[..2], &scale.to_le_bytes());
        assert_eq!(&block[2..], &[0xa4; 32]);
    }

    let (packed, dense) = fixture(GgmlDType::PTQ1_0);
    let ptq_input = Tensor::from_vec(dense, (ROWS, WIDTH), &CPU)?;
    let weights = QTensor::quantize(&ptq_input, GgmlDType::PTQ1_0)?;
    assert_eq!(weights.data()?.as_ref(), packed.as_slice());

    for (dtype, input) in [
        (GgmlDType::PQ2_0, pq2_input),
        (GgmlDType::PTQ1_0, ptq_input),
    ] {
        assert!(QTensor::quantize_imatrix(&input, &[1.; WIDTH], dtype).is_err());
    }
    Ok(())
}

#[test]
fn prism_two_block_dots_match_pinned_scalar_results() -> Result<()> {
    let mut activations = Vec::with_capacity(WIDTH);
    let scales = [0.25, 0.5, 1.0, 2.0, 1.0, 0.5, 0.25, 2.0];
    for (block, scale) in scales.into_iter().enumerate() {
        // The maximum establishes an exact Q8 scale for each group of 32.
        activations.push(127.0 * scale);
        for idx in 1..32 {
            let code = ((idx * 11 + block * 13) % 31) as i32 - 15;
            activations.push(code as f32 * scale);
        }
    }
    let xs = Tensor::from_vec(activations, (1, WIDTH), &CPU)?;
    for (dtype, oracle) in [(GgmlDType::PQ2_0, -344.125), (GgmlDType::PTQ1_0, -268.875)] {
        let (packed, _) = fixture(dtype);
        let row_bytes = WIDTH / dtype.block_size() * dtype.type_size();
        let weights = qtensor_from_ggml(dtype, &packed[..row_bytes], vec![1, WIDTH], &CPU)?;
        let actual = QMatMul::from_qtensor(weights)?.forward(&xs)?;
        assert_eq!(actual.to_vec2::<f32>()?, vec![vec![oracle]]);
    }
    Ok(())
}

#[test]
fn gguf_writer_uses_declared_alignment_for_layout_and_q2_disambiguation() -> Result<()> {
    // At alignment 16 the current Q2_0 extent is 192 and legacy is 176.
    // With alignment 32, both extents are 192 and the writer must refuse.
    let q2 = QTensor::quantize(&Tensor::ones((1, 640), DType::F32, &CPU)?, GgmlDType::Q2_0)?;
    let dense = QTensor::quantize(&Tensor::new(&[[2.0f32, -3.0, 4.0]], &CPU)?, GgmlDType::F32)?;
    let tensors = [("sentinel", &dense), ("current_q2", &q2)];
    let mut writer = Cursor::new(Vec::new());
    assert!(gguf_file::write(&mut writer, &[], &tensors).is_err());
    assert!(writer.get_ref().is_empty());
    gguf_file::write(
        &mut writer,
        &[("general.alignment", &Value::U32(16))],
        &tensors,
    )?;
    writer.set_position(0);
    let content = Content::read(&mut writer)?;
    assert_eq!(content.tensor_data_offset % 16, 0);
    assert_eq!(content.tensor_infos["current_q2"].offset, 16);
    assert_eq!(
        content.tensor(&mut writer, "sentinel", &CPU)?.data()?,
        dense.data()?
    );
    assert_eq!(
        content.tensor(&mut writer, "current_q2", &CPU)?.data()?,
        q2.data()?
    );
    Ok(())
}

#[test]
fn gguf_writer_rejects_invalid_alignment_before_emitting_bytes() {
    let invalid = Value::U32(48);
    let standard = Value::U32(32);
    for metadata in [
        vec![("general.alignment", &invalid)],
        vec![
            ("general.alignment", &standard),
            ("general.alignment", &standard),
        ],
    ] {
        let mut writer = Cursor::new(Vec::new());
        let error = gguf_file::write(&mut writer, &metadata, &[]).unwrap_err();
        assert!(error.to_string().contains("general.alignment"));
        assert!(writer.into_inner().is_empty());
    }
}

#[test]
fn empty_low_bit_shapes_are_refused_by_both_float_quantizers() -> Result<()> {
    for (dtype, _, width, _) in FORMATS {
        for shape in [(0, width), (1, 0)] {
            let tensor = Tensor::zeros(shape, DType::F32, &CPU)?;
            for result in [
                QTensor::quantize(&tensor, dtype),
                QTensor::quantize_onto(&tensor, dtype, &CPU),
            ] {
                assert!(result
                    .unwrap_err()
                    .to_string()
                    .contains("requires nonzero dimensions"));
            }
        }
    }
    Ok(())
}
