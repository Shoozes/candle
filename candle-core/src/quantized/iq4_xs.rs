//! IQ4_XS CPU block layout and codebook from the pinned ggml reference.
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use super::iq_cpu::{Codec, Group, IqStorage, GROUP};
use super::GgmlDType;

pub(super) const BLOCK_BYTES: usize = 136;
pub(super) struct Iq4Codec;
pub(super) type Iq4Xs = IqStorage<Iq4Codec, BLOCK_BYTES>;

const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

impl Codec<BLOCK_BYTES> for Iq4Codec {
    const DTYPE: GgmlDType = GgmlDType::Iq4Xs;
    const NAME: &'static str = "IQ4_XS";
    const DOT_FACTOR: f32 = 1.0;

    fn group(block: &[u8; BLOCK_BYTES], index: usize) -> Group {
        const HALF: usize = GROUP / 2;
        let high = u16::from_le_bytes([block[2], block[3]]);
        let lo_bits = (block[4 + index / 2] >> (4 * (index % 2))) & 15;
        let hi_bits = ((high >> (2 * index)) & 3) as u8;
        let scale = i32::from((hi_bits << 4) | lo_bits) - 32;
        let start = 8 + index * HALF;
        let mut values = [0; GROUP];
        let (low, high) = values.split_at_mut(HALF);
        for ((low, high), &quant) in low.iter_mut().zip(high).zip(&block[start..start + HALF]) {
            *low = i32::from(CODEBOOK[usize::from(quant & 15)]);
            *high = i32::from(CODEBOOK[usize::from(quant >> 4)]);
        }
        Group::plain(values, [scale; 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::{ggml_file::qtensor_from_ggml, QMatMul, QTensor};
    use crate::{Device, Module, Result, Tensor};

    #[test]
    fn iq4_xs_import_decodes_and_runs_packed_cpu() -> Result<()> {
        let fixture = include_bytes!("../../../tests/fixtures/qwen4/iq4_xs_core.bin");
        let reference = include_bytes!("../../../tests/fixtures/qwen4/iq3_xxs_core.bin");
        let dtype = GgmlDType::Iq4Xs;
        let cpu = &Device::Cpu;
        let word = |xs: &[u8]| u32::from_le_bytes([xs[0], xs[1], xs[2], xs[3]]);
        let packed = qtensor_from_ggml(dtype, &fixture[..272], vec![1, 512], cpu)?;
        assert_eq!(packed.storage_size_in_bytes(), 272);
        let actual = packed.dequantize(cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(actual[..256]
            .iter()
            .map(|v| v.to_bits())
            .eq(fixture[272..1296].chunks_exact(4).map(word)));
        let mut x: Vec<_> = reference[1220..3268]
            .chunks_exact(4)
            .map(|x| f32::from_bits(word(x)))
            .collect();
        x.resize(1536, 0.0);
        x[512..521].copy_from_slice(&[127., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, -3.5]);
        x[768..777].copy_from_slice(&[-127., -0.5, -1.5, -2.5, 0.5, 1.5, 2.5, -3.5, 3.5]);
        let input = Tensor::from_vec(x, (3, 512), cpu)?;
        let model = QMatMul::from_qtensor(packed)?;
        assert!(matches!(model, QMatMul::QTensor(_)));
        let out = model.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(out
            .into_iter()
            .map(f32::to_bits)
            .eq(fixture[1296..].chunks_exact(4).map(word)));
        for len in 0..BLOCK_BYTES {
            assert!(qtensor_from_ggml(dtype, &fixture[..len], vec![1, 256], cpu).is_err());
        }
        let mut corrupt = fixture[..BLOCK_BYTES].to_vec();
        corrupt[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(qtensor_from_ggml(dtype, &corrupt, vec![1, 256], cpu).is_err());
        let err = QTensor::quantize(&input, dtype).expect_err("unsupported encoder");
        assert!(err.to_string().contains("IQ4_XS encoding is unsupported"));
        Ok(())
    }
}
