//! Immutable F32 pages for the CPU GGUF KV history. A failed forward drops
//! the new directory and tail without writing into any committed allocation.
use super::overflow;
use candle::{bail, Error, Result, Tensor};
use std::sync::Arc;

pub(in crate::models::qwen4) const ROWS: usize = 64;

pub(in crate::models::qwen4) fn enabled(gsq_rco: bool, context: usize) -> bool {
    gsq_rco && context > ROWS
}

struct Page {
    key: Vec<f32>,
    value: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct Pages {
    pages: Arc<Vec<Arc<Page>>>,
    pub(super) len: usize,
    heads: usize,
    width: usize,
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

impl Pages {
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
        let past = old.map_or(0, |p| p.len);
        let len = past.checked_add(n).ok_or_else(overflow)?;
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
            let count = (carry + take).checked_mul(stride).ok_or_else(overflow)?;
            let mut page = Page {
                key: buffer(count)?,
                value: buffer(count)?,
            };
            if carry != 0 {
                let tail = old.and_then(|o| o.pages.last()).ok_or_else(overflow)?;
                page.key.extend_from_slice(&tail.key);
                page.value.extend_from_slice(&tail.value);
            }
            let range = pos * stride..(pos + take) * stride;
            page.key.extend_from_slice(&keys[range.clone()]);
            page.value.extend_from_slice(&values[range]);
            pages.push(Arc::new(page));
            pos += take;
        }
        Ok(Self {
            pages: Arc::new(pages),
            len,
            heads,
            width,
            #[cfg(test)]
            snapshot: Default::default(),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.len * self.width * self.heads * 2 * size_of::<f32>()
    }

    /// Gather straight into head-major order. No whole-history concatenation
    /// or intermediate token-major gather is needed.
    pub(super) fn gather(&self, selected: &[u32], dst: &mut Selection) -> Result<()> {
        let stride = self.heads * self.width;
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
                let start = (row % ROWS) * stride + head * self.width;
                let end = start + self.width;
                keys.extend_from_slice(&page.key[start..end]);
                values.extend_from_slice(&page.value[start..end]);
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
            let key = self
                .pages
                .iter()
                .flat_map(|p| p.key.iter().copied())
                .collect();
            let value = self
                .pages
                .iter()
                .flat_map(|p| p.value.iter().copied())
                .collect();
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
        let mut pages = None;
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
        let kv = Pages::append(None, &rows(0, 2053, 1.)?, &rows(0, 2053, -1.)?)?;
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
}
