//! Imported CPU IQ storage and ggml-ordered Q8_K matmul.

use super::k_quants::{with_ggml_q8_0_activation, BlockQ8K, QK_K};
use super::{cpu_matmul_output, GgmlDType, GgmlType, QuantizedType};
use crate::{CpuStorage, Result};
use half::f16;
use std::marker::PhantomData;

pub(super) const GROUP: usize = 32;

#[cfg(feature = "cuda")]
impl GgmlDType {
    /// Byte-exact ggml lookup table for a packed IQ kernel. This does not
    /// enable general-purpose CUDA storage or quantization for IQ tensors.
    pub fn iq_grid_bytes(self) -> Result<Vec<u8>> {
        match self {
            Self::Iq1M => Ok(include_bytes!("iq_codebooks/iq1_m.bin").to_vec()),
            Self::Iq2Xxs => Ok(include_bytes!("iq_codebooks/iq2_xxs.bin").to_vec()),
            Self::Iq2Xs => Ok(include_bytes!("iq_codebooks/iq2_xs.bin").to_vec()),
            Self::Iq2S => Ok(include_bytes!("iq_codebooks/iq2_s.bin").to_vec()),
            Self::Iq3Xxs => Ok(super::iq3_xxs::GRID
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect()),
            Self::Iq3S => Ok(include_bytes!("iq_codebooks/iq3_s.bin").to_vec()),
            _ => crate::bail!("no IQ product grid for {self:?}"),
        }
    }
}

pub(super) struct Group {
    pub values: [i32; GROUP],
    pub scales: [i32; 2],
    pub delta_signs: [i32; 4],
}

impl Group {
    pub(super) fn plain(values: [i32; GROUP], scales: [i32; 2]) -> Self {
        Self {
            values,
            scales,
            delta_signs: [0; 4],
        }
    }
}

pub(super) type PackedDot<const BYTES: usize> = fn(&[[u8; BYTES]], &[BlockQ8K]) -> f32;

pub(super) trait Codec<const BYTES: usize>: Send + Sync {
    const DTYPE: GgmlDType;
    const NAME: &'static str;
    const DOT_FACTOR: f32;
    const DELTA: f32 = 0.0;

    fn scale(block: &[u8; BYTES]) -> f32 {
        f16::from_le_bytes([block[0], block[1]]).to_f32()
    }

    fn packed_dot() -> Option<PackedDot<BYTES>> {
        None
    }

    fn group(block: &[u8; BYTES], index: usize) -> Group;
    fn decode_scale(base: f32, group: i32) -> f32 {
        base * group as f32
    }
    fn dot_scale(group: i32) -> i32 {
        group
    }
}

pub(super) struct IqStorage<C, const BYTES: usize> {
    bytes: Vec<u8>,
    codec: PhantomData<C>,
}

impl<C: Codec<BYTES>, const BYTES: usize> IqStorage<C, BYTES> {
    pub(super) fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            codec: PhantomData,
        }
    }

    pub(super) fn validate(bytes: &[u8]) -> Result<()> {
        checked_blocks::<C, BYTES>(bytes).map(|_| ())
    }
}

fn checked_blocks<C: Codec<BYTES>, const BYTES: usize>(bytes: &[u8]) -> Result<&[[u8; BYTES]]> {
    let name = C::NAME;
    let (blocks, tail) = bytes.as_chunks::<BYTES>();
    if !tail.is_empty() || blocks.is_empty() {
        crate::bail!(
            "{name} requires complete {BYTES}-byte blocks, got {} bytes",
            bytes.len()
        )
    }
    if blocks.iter().any(|block| !C::scale(block).is_finite()) {
        crate::bail!("{name} block scale must be finite")
    }
    Ok(blocks)
}

fn decode<C: Codec<BYTES>, const BYTES: usize>(blocks: &[[u8; BYTES]], output: &mut [f32]) {
    for (block, dest) in blocks.iter().zip(output.chunks_exact_mut(QK_K)) {
        let d = C::scale(block);
        for (index, dest) in dest.chunks_exact_mut(GROUP).enumerate() {
            let Group {
                values,
                scales,
                delta_signs,
            } = C::group(block, index);
            let scales = scales.map(|scale| C::decode_scale(d, scale));
            for (lane, (out, value)) in dest.iter_mut().zip(values).enumerate() {
                let value = if C::DELTA != 0.0 {
                    value as f32 + delta_signs[lane / 8] as f32 * C::DELTA
                } else {
                    value as f32
                };
                *out = scales[lane / 16] * value;
            }
        }
    }
}

pub(super) fn pack_activations(src: &[f32], packed: &mut [BlockQ8K]) -> Result<()> {
    if src.iter().any(|value| !value.is_finite()) {
        crate::bail!("IQ CPU activations must be finite")
    }
    with_ggml_q8_0_activation(|| BlockQ8K::from_float(src, packed));
    Ok(())
}

fn dot<C: Codec<BYTES>, const BYTES: usize>(
    weights: &[[u8; BYTES]],
    activations: &[BlockQ8K],
) -> f32 {
    let mut accum = [0.0; 8];
    let mut delta_accum = [0.0; 8];
    for (block, activation) in weights.iter().zip(activations) {
        let mut sums = [0; 8];
        let mut delta_sums = [0; 8];
        for (index, quants) in activation.qs.chunks_exact(GROUP).enumerate() {
            let Group {
                values,
                scales,
                delta_signs,
            } = C::group(block, index);
            for (lane, (weights, activations)) in values
                .chunks_exact(4)
                .zip(quants.chunks_exact(4))
                .enumerate()
            {
                let part: i32 = weights
                    .iter()
                    .zip(activations)
                    .map(|(&w, &x)| w * i32::from(x))
                    .sum();
                let scale = C::dot_scale(scales[lane / 4]);
                sums[lane] += part * scale;
                if C::DELTA != 0.0 {
                    delta_sums[lane] += activations.iter().map(|&x| i32::from(x)).sum::<i32>()
                        * scale
                        * delta_signs[lane / 2];
                }
            }
        }
        let d = C::scale(block) * activation.d;
        for (dest, sum) in accum.iter_mut().zip(sums) {
            *dest = d.mul_add(sum as f32, *dest);
        }
        if C::DELTA != 0.0 {
            for (dest, sum) in delta_accum.iter_mut().zip(delta_sums) {
                *dest = d.mul_add(sum as f32, *dest);
            }
        }
    }
    let grid = fold(accum) * C::DOT_FACTOR;
    if C::DELTA != 0.0 {
        // IQ1_M keeps the ternary-grid and signed-delta accumulators separate.
        grid + C::DELTA * fold(delta_accum)
    } else {
        grid
    }
}

pub(super) fn fold(accum: [f32; 8]) -> f32 {
    // Fold the eight AVX2 lanes after all blocks. Rounding per block changes the row result.
    let [a, b, c, d, e, f, g, h] = accum;
    ((e + a) + (g + c)) + ((f + b) + (h + d))
}

#[cfg(test)]
#[test]
fn routed_iq_2048_activations_match_pinned_q8_k() -> Result<()> {
    let bytes = include_bytes!("../../../tests/fixtures/qwen4/iq_routed_core.bin");
    let inputs = bytes[10352..18544]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    let mut packed = std::array::from_fn::<_, 8, _>(|_| BlockQ8K::zeros());
    pack_activations(&inputs, &mut packed)?;
    let mut actual = Vec::new();
    for block in packed {
        actual.extend(block.d.to_le_bytes());
        actual.extend(block.qs.map(|quant| quant as u8));
        actual.extend(block.bsums.into_iter().flat_map(i16::to_le_bytes));
    }
    assert_eq!(actual, bytes[18544..]);
    Ok(())
}

impl<C: Codec<BYTES>, const BYTES: usize> QuantizedType for IqStorage<C, BYTES> {
    fn dtype(&self) -> GgmlDType {
        C::DTYPE
    }

    fn matmul_t(
        &self,
        (m, k, n): (usize, usize, usize),
        lhs: &[f32],
        dst: &mut [f32],
    ) -> Result<()> {
        let weights = checked_blocks::<C, BYTES>(&self.bytes)?;
        let row_blocks = k / QK_K;
        if k == 0
            || n == 0
            || !k.is_multiple_of(QK_K)
            || k.checked_mul(m) != Some(lhs.len())
            || n.checked_mul(m) != Some(dst.len())
            || row_blocks.checked_mul(n) != Some(weights.len())
        {
            crate::bail!("invalid {} matmul dimensions or storage", C::NAME)
        }
        let packed_dot = C::packed_dot().unwrap_or(dot::<C, BYTES>);
        let mut packed = cpu_matmul_output(row_blocks, BlockQ8K::zeros())?;
        for (row, output) in lhs.chunks_exact(k).zip(dst.chunks_exact_mut(n)) {
            pack_activations(row, &mut packed)?;
            for (value, column) in output.iter_mut().zip(weights.chunks_exact(row_blocks)) {
                *value = packed_dot(column, &packed);
            }
        }
        Ok(())
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        let lhs: Vec<_> = lhs.iter().map(|value| value.to_f32()).collect();
        let mut output = cpu_matmul_output(dst.len(), 0.0)?;
        self.matmul_t(mkn, &lhs, &mut output)?;
        for (value, result) in dst.iter_mut().zip(output) {
            *value = f16::from_f32(result);
        }
        Ok(())
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        let weights = checked_blocks::<C, BYTES>(&self.bytes)?;
        let row_blocks = hidden / QK_K;
        if hidden == 0
            || !hidden.is_multiple_of(QK_K)
            || rows.checked_mul(row_blocks) != Some(weights.len())
            || ids.iter().any(|&id| id as usize >= rows)
        {
            crate::bail!("invalid {} embedding dimensions or row ID", C::NAME)
        }
        let count = ids
            .len()
            .checked_mul(hidden)
            .ok_or_else(|| crate::Error::Msg(format!("{} embedding size overflow", C::NAME)))?;
        let mut output = cpu_matmul_output(count, 0.0)?;
        for (&id, row) in ids.iter().zip(output.chunks_exact_mut(hidden)) {
            let start = id as usize * row_blocks;
            decode::<C, BYTES>(&weights[start..start + row_blocks], row);
        }
        Ok(CpuStorage::F32(output))
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let weights = checked_blocks::<C, BYTES>(&self.bytes)?;
        if weights.len().checked_mul(QK_K) != Some(elem_count) {
            crate::bail!("{} decode size does not match packed storage", C::NAME)
        }
        let mut output = cpu_matmul_output(elem_count, 0.0)?;
        decode::<C, BYTES>(weights, &mut output);
        Ok(CpuStorage::F32(output))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.bytes.len()
    }

    fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    fn block_size(&self) -> usize {
        QK_K
    }

    fn from_float(&mut self, _xs: &[f32]) -> Result<()> {
        C::DTYPE.require_encoder()
    }

    fn from_float_imatrix(&mut self, _xs: &[f32], _weights: &[f32], _n: usize) -> Result<()> {
        C::DTYPE.require_encoder()
    }

    fn size(&self) -> usize {
        self.bytes.len()
    }
}
