use super::*;
use candle::quantized::ggml_file::qtensor_from_ggml;
use serde_json::{json, Map, Value};
use std::io::Cursor;

#[path = "q8_probe_tests.rs"]
mod probe;

const DOWN: &str = "model.language_model.layers.39.mlp.shared_expert.down_proj.weight";
const ROUTER: &str = "model.language_model.layers.39.mlp.gate.weight";
const PLE: &str = "model.language_model.layers.1.ple.ple_embedding.";
const FIELDS: [&str; 3] = [
    "layer_multipliers",
    "ngram_heads_offsets",
    "ngram_heads_vocab_sizes",
];
const ROUTER_VALUES: [f32; 6] = [1., -0.5, 0.25, 0., -2., 3.];

fn constants() -> [Vec<i64>; 3] {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/qwen4/checkpoint-ple-constants.json"
    ))
    .unwrap();
    FIELDS.map(|name| serde_json::from_value(fixture["constants"][name]["values"].clone()).unwrap())
}

fn spec(constants: &[Vec<i64>; 3]) -> SliceSpec<'_> {
    SliceSpec {
        layer: 39,
        ple_layer: 1,
        hidden: 2,
        shared_width: 64,
        experts: 3,
        multipliers: &constants[0],
        head_offsets: &constants[1],
        head_vocab_sizes: &constants[2],
    }
}

fn retained(constants: &[Vec<i64>; 3], router_shape: [usize; 2], finite: bool) -> Vec<u8> {
    let mut headers = Map::new();
    let mut payload = Vec::new();
    let mut tensor = |name: String, dtype: &str, shape: Value, bytes: Vec<u8>| {
        let start = payload.len();
        payload.extend(bytes);
        headers.insert(
            name,
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    };
    let mut router = ROUTER_VALUES;
    if !finite {
        router[0] = f32::NAN;
    }
    tensor(
        ROUTER.to_string(),
        "BF16",
        json!(router_shape),
        router
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect(),
    );
    for (suffix, values) in FIELDS.into_iter().zip(constants) {
        tensor(
            format!("{PLE}{suffix}"),
            "I64",
            json!([values.len()]),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        );
    }
    let header = serde_json::to_vec(&headers).unwrap();
    [
        (header.len() as u64).to_le_bytes().as_slice(),
        &header,
        &payload,
    ]
    .concat()
}

fn blocks() -> Vec<u8> {
    let mut out = Vec::new();
    for (index, scale) in [0.5, 0.25, 0.125, 2.0].into_iter().enumerate() {
        out.extend(half::f16::from_f32(scale).to_le_bytes());
        let (channel, block) = (index / 2, index % 2);
        out.extend((0..32).map(|i| (((i * 5 + channel * 3 + block * 7) % 31) as i8 - 15) as u8));
    }
    out
}

fn write(weights: &QTensor, name: &str) -> Result<Cursor<Vec<u8>>> {
    let mut out = Cursor::new(Vec::new());
    gguf_file::write(&mut out, &[], &[(name, weights)])?;
    Ok(out)
}

fn packed(bytes: &[u8]) -> Result<Cursor<Vec<u8>>> {
    let weights = qtensor_from_ggml(GgmlDType::Q8_0, bytes, vec![2, 64], &Device::Cpu)?;
    write(&weights, DOWN)
}

fn block_weights<D>(
    router: &Tensor,
    shared_down: D,
    width: usize,
) -> Result<crate::models::qwen4::moe::Weights<D>> {
    let device = &Device::Cpu;
    let dtype = DType::BF16;
    Ok(crate::models::qwen4::moe::Weights {
        router: router.clone(),
        expert_gate_up: Tensor::ones((3, 2, 2), dtype, device)?,
        expert_down: Tensor::ones((3, 2, 1), dtype, device)?,
        shared_gate: Tensor::ones((width, 2), dtype, device)?,
        shared_up: Tensor::ones((width, 2), dtype, device)?,
        shared_down,
        shared_router: Tensor::ones((1, 2), dtype, device)?,
    })
}

#[test]
fn qwen4_q8_shared_down_runs_through_block_forward() -> Result<()> {
    use crate::models::qwen4::moe::Block;
    let constants = constants();
    let slice = CpuSlice::load(
        &mut packed(&blocks())?,
        &retained(&constants, [3, 2], true),
        &spec(&constants),
    )?;
    let down = slice
        .packed_down()
        .dequantize(&Device::Cpu)?
        .to_dtype(DType::BF16)?;
    let baseline = Block::new(block_weights(&slice.router, down, 64)?, 2, true)?;
    let mixed = Block::new_q8(block_weights(&slice.router, &slice, 64)?, 2, true)?;
    let input =
        Tensor::new(&[[0.5f32, -0.25], [0.5, 0.25]], &Device::Cpu)?.to_dtype(DType::BF16)?;
    assert_eq!(
        mixed.forward(&input)?.to_vec2::<bf16>()?,
        baseline.forward(&input)?.to_vec2::<bf16>()?
    );
    assert!(Block::new_q8(block_weights(&slice.router, &slice, 32)?, 2, true).is_err());
    Ok(())
}

#[test]
fn qwen4_q8_reopens_packed_weights_and_matches_dequantized_projection() -> Result<()> {
    let constants = constants();
    let bytes = blocks();
    let mut file = packed(&bytes)?;
    let slice = CpuSlice::load(
        &mut file,
        &retained(&constants, [3, 2], true),
        &spec(&constants),
    )?;
    assert_eq!(slice.packed_down().dtype(), GgmlDType::Q8_0);
    assert_eq!(slice.packed_down().storage_size_in_bytes(), 136);
    assert_eq!(&*slice.packed_down().data()?, bytes);
    assert_eq!(slice.router.dtype(), DType::BF16);
    assert_eq!(
        slice
            .router
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?,
        ROUTER_VALUES
    );
    for (tensor, expected) in [
        &slice.multipliers,
        &slice.head_offsets,
        &slice.head_vocab_sizes,
    ]
    .into_iter()
    .zip(&constants)
    {
        assert_eq!(tensor.dtype(), DType::I64);
        assert_eq!(&tensor.to_vec1::<i64>()?, expected);
    }

    let mut input = Vec::new();
    for (index, scale) in [1., 0.5, 0.5, 2.].into_iter().enumerate() {
        let (token, block) = (index / 2, index % 2);
        input.push(if token == 0 {
            127. * scale
        } else {
            -127. * scale
        });
        input.extend(
            (1..32).map(|i| (((i * 11 + token * 3 + block * 5) % 67) as f32 - 33.) * scale),
        );
    }
    let input = Tensor::from_vec(input, (2, 64), &Device::Cpu)?;
    let dense = slice.packed_down().dequantize(&Device::Cpu)?;
    let dense = input.matmul(&dense.t()?)?.to_vec2::<f32>()?;
    // Independent integer products and exact power-of-two block scales.
    assert_eq!(dense, [[2013.375, 383.], [3324.75, 6512.875]]);
    assert_eq!(slice.project_down(&input)?.to_vec2::<f32>()?, dense);
    assert_eq!(
        slice
            .project_down(&input.narrow(0, 1, 1)?)?
            .to_vec2::<f32>()?,
        dense[1..]
    );
    assert!(slice.project_down(&input.to_dtype(DType::BF16)?).is_err());
    Ok(())
}

#[test]
fn qwen4_q8_rejects_wrong_role_codec_scale_and_truncation() -> Result<()> {
    let constants = constants();
    let spec = spec(&constants);
    let sidecar = retained(&constants, [3, 2], true);
    let bytes = blocks();
    let dense = Tensor::zeros((2, 64), DType::F32, &Device::Cpu)?;
    let dense = QTensor::quantize(&dense, GgmlDType::F32)?;
    let mut invalid_scale = bytes.clone();
    invalid_scale[..2].copy_from_slice(&half::f16::NAN.to_le_bytes());
    let mut truncated = packed(&bytes)?;
    let length = truncated.get_ref().len();
    truncated.get_mut().truncate(length - 32);
    for (mut file, diagnostic) in [
        (write(&dense, "other.weight")?, "missing tensor"),
        (write(&dense, DOWN)?, "requires Q8_0"),
        (packed(&invalid_scale)?, "invalid block scale"),
        (truncated, "remaining"),
    ] {
        let error = CpuSlice::load(&mut file, &sidecar, &spec)
            .err()
            .expect("accepted invalid GGUF");
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    Ok(())
}

#[test]
fn qwen4_q8_rejects_changed_i64_and_invalid_retained_router() -> Result<()> {
    let constants = constants();
    let spec = spec(&constants);
    let mut changed = constants.clone();
    changed[0][0] += 1;
    let mut file = packed(&blocks())?;
    for (sidecar, diagnostic) in [
        (retained(&changed, [3, 2], true), "pinned I64 values"),
        (retained(&constants, [2, 3], true), ROUTER),
        (retained(&constants, [3, 2], false), "non-finite value"),
    ] {
        let error = CpuSlice::load(&mut file, &sidecar, &spec)
            .err()
            .expect("accepted invalid sidecar");
        assert!(error.to_string().contains(diagnostic), "{error}");
    }
    Ok(())
}
