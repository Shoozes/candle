use super::*;
use crate::quantized::iq_cpu::pack_activations;
use crate::quantized::k_quants::BlockQ8K;
use crate::quantized::GgmlType;
use crate::Result;
use crate::{
    quantized::{ggml_file::qtensor_from_ggml, gguf_file::Content, QMatMul, QStorage, QTensor},
    Device, Module, Tensor,
};
use std::{borrow::Cow, io::Cursor};

const FIXTURE: &[u8; 5044] = include_bytes!("../../../tests/fixtures/qwen4/iq3_xxs_core.bin");
const WEIGHT_ROW: &[u8] = FIXTURE.split_at(196).0;
const DECODED_BLOCK: &[u8] = FIXTURE.split_at(196).1.split_at(1024).0;
const INPUT_ROW: &[u8] = FIXTURE.split_at(1220).1.split_at(2048).0;
const PACKED_INPUT: &[u8] = FIXTURE.split_at(3268).1.split_at(1752).0;
const OUTPUT: &[u8] = FIXTURE.split_at(5020).1;

fn gguf(tensors: &[(&str, &[u64], u32, u64)], payload: &[u8]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    for (name, shape, dtype, offset) in tensors {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((shape.len() as u32).to_le_bytes());
        for dim in shape.iter().rev() {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(dtype.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(payload);
    bytes
}

fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

#[test]
fn gguf_iq3_xxs_import_and_packed_cpu_matmul_match_ggml() -> Result<()> {
    let (first, second) = WEIGHT_ROW.split_at(BLOCK_BYTES);
    let weights = [first, second, second, first].concat();
    let mut file = Cursor::new(gguf(&[("projection", &[2, 512], 18, 0)], &weights));
    let directory = Content::read(&mut file)?;
    let tensor = directory.tensor(&mut file, "projection", &Device::Cpu)?;
    assert_eq!(tensor.dtype(), GgmlDType::Iq3Xxs);
    assert_eq!(
        (tensor.dtype().block_size(), tensor.dtype().type_size()),
        (256, 98)
    );
    assert_eq!(tensor.storage_size_in_bytes(), weights.len());
    assert_eq!(tensor.data()?.as_ref(), weights);
    let block = tensor
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let block_bits = block[..QK_K].iter().map(|v| v.to_bits());
    assert!(block_bits.eq(floats(DECODED_BLOCK).map(f32::to_bits)));

    let mut inputs: Vec<_> = floats(INPUT_ROW).collect();
    inputs.resize(3 * 512, 0.0);
    inputs[512..521].copy_from_slice(&[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, -3.5]);
    inputs[768..777].copy_from_slice(&[-127.0, -0.5, -1.5, -2.5, 0.5, 1.5, 2.5, -3.5, 3.5]);
    for (row, expected) in inputs.chunks_exact(512).zip(PACKED_INPUT.chunks_exact(584)) {
        let mut packed = [BlockQ8K::zeros(), BlockQ8K::zeros()];
        pack_activations(row, &mut packed)?;
        let mut actual = Vec::new();
        for block in &packed {
            actual.extend(block.d.to_le_bytes());
            actual.extend(block.qs.iter().map(|&v| v as u8));
            actual.extend(block.bsums.iter().flat_map(|&v| v.to_le_bytes()));
        }
        assert_eq!(actual, expected);
    }
    let model = QMatMul::from_qtensor(tensor)?;
    assert!(matches!(model, QMatMul::QTensor(_)));
    let input = Tensor::from_vec(inputs, (3, 512), &Device::Cpu)?;
    let output = model.forward(&input)?.to_vec2::<f32>()?;
    assert_eq!(output.len(), 3);
    assert!(output.iter().all(|row| row.len() == 2));
    assert!(output
        .into_iter()
        .flatten()
        .map(f32::to_bits)
        .eq(floats(OUTPUT).map(f32::to_bits)));
    let decode = model
        .forward(&input.narrow(0, 0, 1)?)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!(decode
        .into_iter()
        .map(f32::to_bits)
        .eq(floats(&OUTPUT[..8]).map(f32::to_bits)));
    Ok(())
}

#[test]
fn gguf_iq_keeps_the_read_buffer() -> Result<()> {
    use crate::quantized::gguf_file::TensorInfo;
    use std::io::{Read, Seek, SeekFrom};

    struct Tracked(Cursor<Vec<u8>>, usize);

    impl Seek for Tracked {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(pos)
        }
    }

    impl Read for Tracked {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.1 = buf.as_ptr().addr();
            self.0.read(buf)
        }
    }

    for dtype in [
        GgmlDType::Iq1M,
        GgmlDType::Iq2Xxs,
        GgmlDType::Iq2Xs,
        GgmlDType::Iq2S,
        GgmlDType::Iq3Xxs,
        GgmlDType::Iq3S,
        GgmlDType::Iq4Xs,
    ] {
        let info = TensorInfo {
            ggml_dtype: dtype,
            shape: (1, 1, dtype.block_size()).into(),
            offset: 0,
        };
        let mut reader = Tracked(Cursor::new(vec![0; dtype.type_size()]), 0);
        let tensor = info.read(&mut reader, 0, &Device::Cpu)?;
        let view = tensor.data()?;
        assert!(matches!(view, Cow::Borrowed(_)));
        assert_eq!(view.as_ptr().addr(), reader.1, "{dtype:?} read allocation");
        assert_eq!(view.as_ref(), reader.0.get_ref());
    }
    Ok(())
}

#[test]
fn iq3_xxs_rejects_invalid_storage_and_dimensions() -> Result<()> {
    let dtype = GgmlDType::Iq3Xxs;
    let block = &WEIGHT_ROW[..BLOCK_BYTES];
    for len in 0..BLOCK_BYTES {
        assert!(qtensor_from_ggml(dtype, &block[..len], vec![1, 256], &Device::Cpu).is_err());
    }
    for shape in [
        vec![],
        vec![1, 255],
        vec![0, 256],
        vec![2, 256],
        vec![usize::MAX, 256],
    ] {
        assert!(qtensor_from_ggml(dtype, block, shape, &Device::Cpu).is_err());
    }
    for bits in [0x7c00u16, 0x7e00, 0xfc00] {
        let mut invalid = block.to_vec();
        invalid[..2].copy_from_slice(&bits.to_le_bytes());
        let mut file = Cursor::new(gguf(&[("projection", &[1, 256], 18, 0)], &invalid));
        let directory = Content::read(&mut file)?;
        assert!(directory
            .tensor(&mut file, "projection", &Device::Cpu)
            .expect_err("non-finite GGUF scale")
            .to_string()
            .contains("scale must be finite"));
        let error = QStorage::from_data(Cow::Borrowed(&invalid), &Device::Cpu, dtype)
            .err()
            .expect("non-finite scale");
        assert!(error.to_string().contains("scale must be finite"));
    }
    let mut overlap = Cursor::new(gguf(
        &[("projection", &[1, 256], 18, 0), ("neighbor", &[1], 0, 96)],
        &[0; 128],
    ));
    assert!(Content::read(&mut overlap)
        .expect_err("overlap")
        .to_string()
        .contains("overlaps"));
    let mut truncated = Cursor::new(gguf(&[("projection", &[1, 256], 18, 0)], &block[..97]));
    assert!(Content::read(&mut truncated)
        .expect_err("truncation")
        .to_string()
        .contains("truncated"));
    let packed = qtensor_from_ggml(dtype, block, vec![1, 256], &Device::Cpu)?;
    let matmul = QMatMul::from_qtensor(packed)?;
    assert!(matmul
        .forward(&Tensor::zeros((1, 255), crate::DType::F32, &Device::Cpu)?)
        .is_err());
    let mut nonfinite = vec![0.0; 256];
    nonfinite[0] = f32::INFINITY;
    assert!(matmul
        .forward(&Tensor::from_vec(nonfinite, (1, 256), &Device::Cpu)?)
        .is_err());
    Ok(())
}

#[test]
fn iq3_xxs_refuses_all_four_encoders_before_storage_allocation() -> Result<()> {
    let device = &Device::Cpu;
    let dtype = GgmlDType::Iq3Xxs;
    let input = Tensor::zeros((1, 1), crate::DType::F32, device)?;
    for result in [
        QTensor::quantize(&input, dtype),
        QTensor::quantize_onto(&input, dtype, device),
        QTensor::quantize_imatrix(&input, &[], dtype),
        QTensor::quantize_imatrix_onto(&input, &[], dtype, device),
    ] {
        assert!(result
            .expect_err("IQ3_XXS encoder")
            .to_string()
            .contains("IQ3_XXS encoding is unsupported"));
    }
    Ok(())
}
