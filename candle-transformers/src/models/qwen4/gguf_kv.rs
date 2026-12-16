//! Immutable GGUF KV pages. A failed forward drops
//! the new directory and tail without writing into any committed allocation.
use super::overflow;
use candle::{bail, Error, Result, Tensor};
use half::{f16, slice::HalfFloatSliceExt};
use std::sync::Arc;

/// Storage of committed GGUF attention keys and values. Attention,
/// rotary, pooling, recurrent state and the output head keep their arithmetic.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KvStorage {
    #[default]
    F32,
    F16,
    /// Candle Q8_0 blocks, rounded once at append. Changes logits.
    Q8_0,
}

impl KvStorage {
    pub(in crate::models::qwen4) fn row_bytes(self, width: usize) -> Result<usize> {
        match self {
            Self::F32 => width.checked_mul(size_of::<f32>()).ok_or_else(overflow),
            Self::F16 => width.checked_mul(size_of::<f16>()).ok_or_else(overflow),
            Self::Q8_0 => u8::stored_width(width),
        }
    }
}

pub(super) trait PageValue: candle::WithDType {
    // Logical channels per head and stored elements per head differ for Q8_0.
    fn stored_width(width: usize) -> Result<usize> {
        Ok(width)
    }
    fn append(dst: &mut Vec<Self>, data: &[f32]) -> Result<()>;
    fn gather(dst: &mut Vec<f32>, data: &[Self]);
    #[cfg(all(test, feature = "cuda"))]
    fn readback(slice: &candle::cuda::cudarc::driver::CudaSlice<Self>) -> Vec<Self>;
}

impl PageValue for f32 {
    fn append(dst: &mut Vec<Self>, data: &[f32]) -> Result<()> {
        dst.extend_from_slice(data);
        Ok(())
    }

    fn gather(dst: &mut Vec<f32>, data: &[Self]) {
        dst.extend_from_slice(data);
    }

    #[cfg(all(test, feature = "cuda"))]
    fn readback(slice: &candle::cuda::cudarc::driver::CudaSlice<Self>) -> Vec<Self> {
        slice.stream().clone_dtoh(slice).unwrap()
    }
}

impl PageValue for f16 {
    fn append(dst: &mut Vec<Self>, data: &[f32]) -> Result<()> {
        let start = dst.len();
        dst.resize(
            start.checked_add(data.len()).ok_or_else(overflow)?,
            f16::ZERO,
        );
        let added = &mut dst[start..];
        added.convert_from_f32_slice(data);
        if added.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 GGUF: KV value is outside finite F16 range")
        }
        Ok(())
    }

    fn gather(dst: &mut Vec<f32>, data: &[Self]) {
        // The caller reserves the entire selected bank before gathering.
        let start = dst.len();
        dst.resize(start + data.len(), 0.);
        data.convert_to_f32_slice(&mut dst[start..]);
    }

    #[cfg(all(test, feature = "cuda"))]
    fn readback(slice: &candle::cuda::cudarc::driver::CudaSlice<Self>) -> Vec<Self> {
        slice.stream().clone_dtoh(slice).unwrap()
    }
}

impl PageValue for u8 {
    fn stored_width(width: usize) -> Result<usize> {
        use candle::quantized::GgmlDType::Q8_0;
        if width == 0 || !width.is_multiple_of(Q8_0.block_size()) {
            bail!("qwen4 GGUF: Q8_0 KV needs whole 32-channel blocks per head")
        }
        (width / Q8_0.block_size())
            .checked_mul(Q8_0.type_size())
            .ok_or_else(overflow)
    }

    fn append(dst: &mut Vec<Self>, data: &[f32]) -> Result<()> {
        use candle::quantized::{GgmlDType, QTensor};
        let expected = Self::stored_width(data.len())?;
        if data.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 GGUF: nonfinite Q8_0 KV input")
        }
        let input = Tensor::from_slice(data, data.len(), &candle::Device::Cpu)?;
        let packed = QTensor::quantize(&input, GgmlDType::Q8_0)?;
        let raw = packed.data()?;
        if raw.len() != expected
            || raw
                .chunks_exact(34)
                .any(|block| !f16::from_ne_bytes([block[0], block[1]]).is_finite())
        {
            bail!("qwen4 GGUF: invalid Q8_0 KV block or scale overflow")
        }
        dst.extend_from_slice(&raw);
        Ok(())
    }

    fn gather(dst: &mut Vec<f32>, data: &[Self]) {
        // One complete, validated head at a time. The output bank is F32.
        for block in data.chunks_exact(34) {
            let scale = f16::from_ne_bytes([block[0], block[1]]).to_f32();
            dst.extend(block[2..].iter().map(|&v| scale * f32::from(v as i8)));
        }
    }

    #[cfg(all(test, feature = "cuda"))]
    fn readback(slice: &candle::cuda::cudarc::driver::CudaSlice<Self>) -> Vec<Self> {
        slice.stream().clone_dtoh(slice).unwrap()
    }
}

#[cfg(feature = "cuda")]
#[path = "gguf_attention_cuda.rs"]
mod cuda;

pub(in crate::models::qwen4) const ROWS: usize = 64;

pub(in crate::models::qwen4) fn enabled(gsq_rco: bool, context: usize) -> bool {
    gsq_rco && context > ROWS
}

struct Page<T> {
    key: Vec<T>,
    value: Vec<T>,
    #[cfg(feature = "cuda")]
    // A sealed CUDA page keeps only the device copy. An open tail
    // also keeps its CPU rows for the next transactional append.
    cuda: Option<candle::cuda::cudarc::driver::CudaSlice<T>>,
}

#[derive(Clone)]
pub(super) struct Pages<T> {
    pages: Arc<Vec<Arc<Page<T>>>>,
    pub(super) len: usize,
    heads: usize,
    width: usize,
    stored_width: usize,
    #[cfg(test)]
    snapshot: Arc<std::sync::OnceLock<(Tensor, Tensor)>>,
}

fn buffer<T>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(Error::wrap)?;
    Ok(v)
}

/// Reused for successive queries in one forward, never committed to a session.
#[derive(Default)]
pub(super) struct Selection {
    pub(super) keys: Vec<f32>,
    pub(super) values: Vec<f32>,
}

impl<T: PageValue> Pages<T> {
    pub(super) fn append(old: Option<&Self>, key: &Tensor, value: &Tensor) -> Result<Self> {
        let (n, heads, width) = key.dims3()?;
        if n == 0
            || heads == 0
            || width == 0
            || key.dims() != value.dims()
            || old.is_some_and(|p| (p.heads, p.width) != (heads, width))
        {
            bail!("qwen4 GGUF: inconsistent KV page geometry")
        }
        let stride = heads.checked_mul(width).ok_or_else(overflow)?;
        let stored_width = T::stored_width(width)?;
        let stored_stride = heads.checked_mul(stored_width).ok_or_else(overflow)?;
        let past = old.map_or(0, |p| p.len);
        let len = past.checked_add(n).ok_or_else(overflow)?;
        len.checked_mul(stored_stride)
            .and_then(|n| n.checked_mul(2 * size_of::<T>()))
            .ok_or_else(overflow)?;
        let mut pages = buffer(len.div_ceil(ROWS))?;
        let full = past / ROWS;
        if let Some(old) = old {
            pages.extend_from_slice(&old.pages[..full]);
        }
        let keys = key.flatten_all()?.to_vec1::<f32>()?;
        let values = value.flatten_all()?.to_vec1::<f32>()?;
        let mut pos = 0;
        while pos < n {
            let carry = (past + pos) % ROWS;
            let take = (ROWS - carry).min(n - pos);
            let count = (carry + take)
                .checked_mul(stored_stride)
                .ok_or_else(overflow)?;
            let mut page = Page {
                key: buffer(count)?,
                value: buffer(count)?,
                #[cfg(feature = "cuda")]
                cuda: Default::default(),
            };
            if carry != 0 {
                let tail = old.and_then(|o| o.pages.last()).ok_or_else(overflow)?;
                if tail.key.len() != carry * stored_stride
                    || tail.value.len() != carry * stored_stride
                {
                    bail!("qwen4 GGUF: missing open KV tail")
                }
                page.key.extend_from_slice(&tail.key);
                page.value.extend_from_slice(&tail.value);
            }
            let range = pos * stride..(pos + take) * stride;
            T::append(&mut page.key, &keys[range.clone()])?;
            T::append(&mut page.value, &values[range])?;
            pages.push(Arc::new(page));
            pos += take;
        }
        Ok(Self {
            pages: Arc::new(pages),
            len,
            heads,
            width,
            stored_width,
            #[cfg(test)]
            snapshot: Default::default(),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.len * self.stored_width * self.heads * 2 * size_of::<T>()
    }

    /// Gather straight into head-major order. No whole-history concatenation
    /// or intermediate token-major gather is needed.
    pub(super) fn gather(&self, selected: &[u32], dst: &mut Selection) -> Result<()> {
        let stride = self.heads * self.width;
        let stored_stride = self.heads * self.stored_width;
        let count = selected.len().checked_mul(stride).ok_or_else(overflow)?;
        let Selection { keys, values } = dst;
        for out in [&mut *keys, &mut *values] {
            out.clear();
            out.try_reserve_exact(count).map_err(Error::wrap)?;
        }
        for head in 0..self.heads {
            for &id in selected {
                let row = id as usize;
                if row >= self.len {
                    bail!("qwen4 GGUF: KV selection {row} outside {} rows", self.len)
                }
                let page = &self.pages[row / ROWS];
                let start = (row % ROWS) * stored_stride + head * self.stored_width;
                let end = start + self.stored_width;
                if end > page.key.len() || end > page.value.len() {
                    bail!("qwen4 GGUF: CPU gather requires host KV rows")
                }
                T::gather(keys, &page.key[start..end]);
                T::gather(values, &page.value[start..end]);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn tensors(&self) -> (&Tensor, &Tensor) {
        // Short trace tests request a contiguous view. Long replays hash
        // logical rows in page order without retaining a second history.
        let (k, v) = self.snapshot.get_or_init(|| {
            let shape = (self.len, self.heads, self.width);
            let mut key = Vec::new();
            let mut value = Vec::new();
            for p in self.pages.iter() {
                #[cfg(feature = "cuda")]
                if let Some(data) = &p.cuda {
                    let rows = T::readback(data);
                    let (k, v) = rows.split_at(rows.len() / 2);
                    T::gather(&mut key, k);
                    T::gather(&mut value, v);
                    continue;
                }
                T::gather(&mut key, &p.key);
                T::gather(&mut value, &p.value);
            }
            (
                Tensor::from_vec(key, shape, &candle::Device::Cpu).unwrap(),
                Tensor::from_vec(value, shape, &candle::Device::Cpu).unwrap(),
            )
        });
        (k, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;
    fn rows(start: usize, n: usize, sign: f32) -> Result<Tensor> {
        let data = (start * 6..(start + n) * 6)
            .map(|x| x as f32 * sign)
            .collect();
        Tensor::from_vec(data, (n, 2, 3), &Device::Cpu)
    }

    #[test]
    fn sealed_pages_are_shared_and_partial_appends_are_transactional() -> Result<()> {
        let mut pages: Option<Pages<f32>> = None;
        let mut seen = 0;
        for n in [63, 1, 1, 62, 64, 2, 129] {
            let next = Pages::append(pages.as_ref(), &rows(seen, n, 1.)?, &rows(seen, n, -1.)?)?;
            if let Some(old) = &pages {
                for i in 0..seen / ROWS {
                    assert!(Arc::ptr_eq(&old.pages[i], &next.pages[i]));
                }
                if seen % ROWS != 0 {
                    assert!(!Arc::ptr_eq(
                        &old.pages[seen / ROWS],
                        &next.pages[seen / ROWS]
                    ));
                }
                assert_eq!(old.len, seen);
                assert_eq!(
                    old.tensors().0.flatten_all()?.to_vec1::<f32>()?,
                    rows(0, seen, 1.)?.flatten_all()?.to_vec1::<f32>()?
                );
            }
            seen += n;
            assert_eq!(next.len, seen);
            assert_eq!(next.bytes(), seen * 6 * 2 * 4);
            assert_eq!(next.pages.len(), seen.div_ceil(ROWS));
            pages = Some(next);
        }
        let old = pages.unwrap();
        assert!(Pages::append(Some(&old), &rows(0, 2, 1.)?, &rows(0, 1, 1.)?).is_err());
        assert_eq!(old.len, seen);
        let mut gathered = Selection::default();
        assert!(old.gather(&[seen as u32], &mut gathered).is_err());
        Ok(())
    }

    #[test]
    fn gathered_banks_match_dense_rows_at_page_edges_and_reuse_scratch() -> Result<()> {
        let kv = Pages::<f32>::append(None, &rows(0, 2053, 1.)?, &rows(0, 2053, -1.)?)?;
        let mut dst = Selection::default();
        for selected in [
            &[0u32, 1, 63, 64, 65, 127, 128, 2047, 2048, 2052][..],
            &[64, 2048],
            &[0],
        ] {
            kv.gather(selected, &mut dst)?;
            let index = Tensor::new(selected, &Device::Cpu)?;
            for (tensor, values) in [(kv.tensors().0, &dst.keys), (kv.tensors().1, &dst.values)] {
                let expected = tensor
                    .index_select(&index, 0)?
                    .transpose(0, 1)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert!(expected
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(values.iter().map(|v| v.to_bits())));
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(target_endian = "little")]
    fn q8_page_bytes_and_decode_match_ggml_b13304() -> Result<()> {
        use sha2::{Digest, Sha256};
        // ggml-base b13304 quantize_row_q8_0_ref and dequantize_row_q8_0.
        // Hash the stored bytes and all 128 widened floats independently.
        let mut data = vec![127., -127., 0.5, -0.5, 1.5, -1.5, 63.5, -63.5];
        data.resize(64, 0.);
        data.extend((0..32).map(|i| (((i * 31 + 9) % 71) - 35) as f32 / 29.));
        data.extend((0..32).map(|i| (((i * 41 + 7) % 127) - 63) as f32 / 115.));
        let mut packed = Vec::new();
        u8::append(&mut packed, &data)?;
        assert_eq!(packed.len(), 136);
        assert_eq!(
            format!("{:x}", Sha256::digest(&packed)),
            "74517023e3f16ce8595fe672a81eda2c6653d6e7375a4f8f3b4b4c02bf851060"
        );
        let mut decoded = Vec::new();
        u8::gather(&mut decoded, &packed);
        assert_eq!(decoded.len(), data.len());
        let bytes: Vec<u8> = decoded.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "908cafd778ff8093c9d98ed04632a332fde8d21fa9e63891f5f609e5235e1b18"
        );
        Ok(())
    }

    #[test]
    fn q8_pages_pack_each_head_once_and_roll_back_on_invalid_input() -> Result<()> {
        // Inputs span two blocks with distinct scales and signed half-step ties.
        let row: Vec<f32> = (0..128)
            .map(|i| {
                let value = match i % 32 {
                    0 => 127.,
                    1 => -127.,
                    2 => 0.5,
                    3 => -0.5,
                    _ => (i % 32) as f32 - 17.,
                };
                value * (1 << (i / 32)) as f32
            })
            .collect();
        let zeros = vec![0f32; 128];
        let rows = |a: &[f32], n| Tensor::from_vec(a.repeat(n), (n, 2, 64), &Device::Cpu);
        let first = Pages::<u8>::append(None, &rows(&row, 65)?, &rows(&zeros, 65)?)?;
        let packed = &first.pages[1].key;
        assert_eq!(packed.len(), 136);
        for (index, block) in packed.chunks_exact(34).enumerate() {
            assert_eq!(
                f16::from_ne_bytes([block[0], block[1]]).to_f32(),
                (1 << index) as f32
            );
            assert_eq!(&block[2..6], &[127, 129, 1, 255]);
        }
        assert_eq!(first.pages[1].value, [0; 136]);
        let next = Pages::append(Some(&first), &rows(&zeros, 65)?, &rows(&row, 65)?)?;
        assert_eq!(next.bytes(), 130 * 2 * 4 * 34);
        assert!(Arc::ptr_eq(&first.pages[0], &next.pages[0]));
        assert!(!Arc::ptr_eq(&first.pages[1], &next.pages[1]));
        assert_eq!(&next.pages[1].key[..136], packed);
        let mut bank = Selection::default();
        next.gather(&[64, 65, 127, 129], &mut bank)?;
        for (h, channels) in row.chunks_exact(64).enumerate() {
            for (i, v) in channels.iter().enumerate() {
                let scale = (1 << (h * 2 + i / 32)) as f32;
                let expected = (v / scale).round() * scale;
                assert_eq!(bank.keys[h * 256 + i], expected);
                assert_eq!(bank.values[h * 256 + i], 0.);
                for t in 1..4 {
                    assert_eq!(bank.keys[h * 256 + t * 64 + i], 0.);
                    assert_eq!(bank.values[h * 256 + t * 64 + i], expected);
                }
            }
        }
        for bad in [f32::NAN, f32::INFINITY, -f32::INFINITY, 1e8] {
            let mut invalid = row.clone();
            invalid[60] = bad;
            assert!(Pages::append(Some(&first), &rows(&row, 1)?, &rows(&invalid, 1)?).is_err());
            assert!(Pages::append(Some(&first), &rows(&invalid, 1)?, &rows(&row, 1)?).is_err());
        }
        assert_eq!(first.len, 65);
        assert_eq!(&next.pages[1].key[..136], &first.pages[1].key);
        let wrong = Tensor::zeros((1, 2, 16), candle::DType::F32, &Device::Cpu)?;
        assert!(Pages::<u8>::append(None, &wrong, &wrong).is_err());
        Ok(())
    }

    #[test]
    fn f16_pages_round_once_preserve_history_and_refuse_overflow() -> Result<()> {
        let first = Pages::<f16>::append(None, &rows(0, 65, 0.103)?, &rows(0, 65, -0.309)?)?;
        let tail = Pages::append(Some(&first), &rows(65, 65, 0.103)?, &rows(65, 65, -0.309)?)?;
        assert!(Arc::ptr_eq(&first.pages[0], &tail.pages[0]));
        assert!(!Arc::ptr_eq(&first.pages[1], &tail.pages[1]));
        assert_eq!(first.bytes(), 65 * 2 * 6 * 2);
        assert_eq!(tail.bytes(), 2 * first.bytes());
        let picks = [0, 1, 63, 64, 65, 127, 129];
        let mut dst = Selection::default();
        tail.gather(&picks, &mut dst)?;
        for (scale, got) in [(0.103, &dst.keys), (-0.309, &dst.values)] {
            let raw = rows(0, 130, scale)?
                .index_select(&Tensor::new(&picks, &Device::Cpu)?, 0)?
                .transpose(0, 1)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(raw.len(), got.len());
            assert_ne!(&raw, got);
            assert!(got
                .iter()
                .zip(raw)
                .all(|(a, b)| a.to_bits() == f16::from_f32(b).to_f32().to_bits()));
        }
        let before = first.tensors().0.flatten_all()?.to_vec1::<f32>()?;
        for bad in [f32::NAN, f32::INFINITY, 70000., -70000.] {
            let invalid = rows(1, 1, bad)?;
            let valid = rows(1, 1, 1.)?;
            assert!(Pages::append(Some(&first), &valid, &invalid).is_err());
            assert!(Pages::append(Some(&first), &invalid, &valid).is_err());
        }
        assert_eq!(before, first.tensors().0.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }
}
