//! Exact selected attention over immutable, device-resident GGUF pages.
//! A tentative append owns its new tail, so refusing a forward cannot
//! overwrite a committed or concurrently cloned state.

use super::{overflow, PageValue, Pages, ROWS};
use crate::models::qwen4::layer_math::resident_sigmoid;
use crate::models::qwen4::{
    attention::gguf_reduction_width,
    gguf_hybrid::{dense::Dense, Hybrid, RESIDENT_CONTEXT},
};
use candle::cuda::{
    cudarc::driver::{CudaSlice, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg},
    kernels,
};
use candle::{bail, Device, Error, Result, Tensor};
use std::sync::Arc;

// The largest format can address 13 bits of position / 32.
const _: () = assert!(RESIDENT_CONTEXT <= 1 << 18);

// Store only occupied eight-position softmax groups, in source order.
// A second index splits those groups by their original lane within the
// 32-way value dot. Both passes can skip holes without reordering FMAs.
fn selections(ids: &Tensor, past: usize, len: usize) -> Result<(Vec<u32>, usize, u32)> {
    let (tokens, width) = ids.dims2()?;
    if tokens == 0 || width == 0 || past.checked_add(tokens) != Some(len) || len > RESIDENT_CONTEXT
    {
        bail!("qwen4 CUDA: invalid selection dimensions")
    }
    let slots = gguf_reduction_width(len)? / 8;
    let mut masks = vec![0u8; tokens.checked_mul(slots).ok_or_else(overflow)?];
    let mut counts = vec![[0usize; 4]; tokens];
    let mut largest = 0;
    let input = ids.contiguous()?;
    let (storage, layout) = input.storage_and_layout();
    let (candle::Storage::Cpu(candle::CpuStorage::I32(data)), Some((start, end))) =
        (&*storage, layout.contiguous_offsets())
    else {
        bail!("qwen4 CUDA: expected CPU I32 selections")
    };
    let rows = data.get(start..end).ok_or_else(overflow)?;
    for (t, ((row, mask), buckets)) in rows
        .chunks_exact(width)
        .zip(masks.chunks_exact_mut(slots))
        .zip(&mut counts)
        .enumerate()
    {
        for &id in row {
            if id == -1 {
                continue;
            }
            if id < 0 || id as usize > past + t {
                bail!("qwen4 CUDA: invalid causal selection")
            }
            let group = id as usize / 8;
            let word = &mut mask[group];
            let bit = 1u8 << (id % 8);
            if *word & bit != 0 {
                bail!("qwen4 CUDA: duplicate selection")
            }
            if *word == 0 {
                buckets[group % 4] += 1;
            }
            *word |= bit;
        }
        let occupied: usize = buckets.iter().sum();
        if occupied == 0 {
            bail!("qwen4 CUDA: empty selection")
        }
        largest = largest.max(occupied);
    }
    // Pad to whole warps for the softmax shuffles. Five offsets delimit
    // the four buckets following the key table in each query's record.
    let pitch = gguf_reduction_width(largest * 8)?;
    // Keep the low byte for the lane mask. Dense 64K uses 11 bits
    // for position/32. Above 64K and 128K, reserve an additional bit
    // each. The 256K format permits 2048 occupied groups. The pinned
    // indexer picks 512 aligned four-token pools plus one incomplete tail.
    let shift = match len {
        ..=65_536 => 21u32,
        ..=131_072 => 20,
        _ => 19,
    };
    if pitch / 8 > 1 << (shift - 8) {
        bail!("qwen4 CUDA: too many occupied attention groups for this context")
    }
    let stride = pitch / 4 + 5;
    let mut packed = vec![0u32; tokens.checked_mul(stride).ok_or_else(overflow)?];
    for ((mask, buckets), row) in masks
        .chunks_exact(slots)
        .zip(counts)
        .zip(packed.chunks_exact_mut(stride))
    {
        let (keys, values) = row.split_at_mut(pitch / 8);
        let mut next = 5;
        let mut cursors = buckets.map(|n| {
            let start = next;
            next += n;
            start
        });
        for (dst, &start) in values.iter_mut().zip(&cursors) {
            *dst = start as u32;
        }
        values[4] = next as u32;
        let occupied = mask.iter().enumerate().filter(|(_, m)| **m != 0);
        for (i, (g, &bits)) in occupied.enumerate() {
            keys[i] = ((g as u32 * 8) << 8) | u32::from(bits);
            let slot = &mut cursors[g % 4];
            values[*slot] = ((g as u32 / 4) << shift) | ((i as u32) << 8) | u32::from(bits);
            *slot += 1;
        }
    }
    Ok((packed, pitch, shift))
}

impl<T: PageValue + DeviceRepr> Pages<T> {
    pub(in crate::models::qwen4::attention) fn attend_cuda(
        &mut self,
        gpu: &Hybrid,
        query: &Tensor,
        ids: &Tensor,
        past: usize,
        gate: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.attend_device(gpu, query, ids, past, |output, tokens| {
            // The host sigmoid is independent of the selected values.
            let gate = gate.map(resident_sigmoid).transpose()?;
            let values = gpu.device.as_cuda_device()?.clone_dtoh(&output)?;
            if values.iter().any(|v| !v.is_finite()) {
                bail!("qwen4 CUDA: nonfinite attention output")
            }
            gpu.update(|s| {
                s.qsa_gate_overlap_batches += u64::from(gate.is_some());
                s.download_bytes += values.len() as u64 * 4;
            });
            let width = values.len() / tokens;
            Ok((
                Tensor::from_vec(values, (tokens, width), &Device::Cpu)?,
                gate,
            ))
        })
    }

    pub(in crate::models::qwen4::attention) fn attend_projected(
        &mut self,
        gpu: &Hybrid,
        query: &Tensor,
        ids: &Tensor,
        past: usize,
        gate: &Tensor,
        projection: &Dense,
    ) -> Result<Tensor> {
        if !std::ptr::eq(gpu, projection.gpu.as_ref()) || !projection.is_packed() {
            bail!("qwen4 CUDA: attention and packed output projection must share a stream")
        }
        self.attend_device(gpu, query, ids, past, |context, _| {
            let gate = resident_sigmoid(gate)?;
            let projected = projection.forward_qsa_context(context, &gate)?;
            gpu.update(|s| s.qsa_gate_overlap_batches += 1);
            Ok(projected)
        })
    }

    fn attend_device<R>(
        &mut self,
        gpu: &Hybrid,
        query: &Tensor,
        ids: &Tensor,
        past: usize,
        finish: impl FnOnce(CudaSlice<f32>, usize) -> Result<R>,
    ) -> Result<R> {
        // Select both kernels from the page element type, never from a
        // caller's flag. The template loads the stored value into F32.
        let (key_kernel, value_kernel) = match T::DTYPE {
            candle::DType::F32 => ("qwen4_qsa_scores", "qwen4_qsa_values"),
            candle::DType::F16 => ("qwen4_qsa_scores_f16", "qwen4_qsa_values_f16"),
            candle::DType::U8 if cfg!(target_endian = "little") => {
                ("qwen4_qsa_scores_q8_0", "qwen4_qsa_values_q8_0")
            }
            _ => bail!("qwen4 CUDA: unsupported KV page type"),
        };
        let (tokens, heads, width) = query.dims3()?;
        let rows = heads.checked_mul(tokens).ok_or_else(overflow)?;
        if tokens == 0
            || heads == 0
            || !heads.is_multiple_of(self.heads)
            || past.checked_add(tokens) != Some(self.len)
            || self.width != width
            || !width.is_multiple_of(32)
            || width == 0
            || self.len > RESIDENT_CONTEXT
            || rows > u16::MAX as usize
            || query.elem_count() > u32::MAX as usize
            || self.pages.len() != self.len.div_ceil(ROWS)
            || ids.dims2()?.0 != tokens
        {
            bail!("qwen4 CUDA: invalid paged attention layout")
        }
        let (groups, pitch, shift) = selections(ids, past, self.len)?;
        // The dense 64K limit bounds the ordered softmax scratch to
        // 32 KiB even for a longer sparse context. Score offsets are u32.
        let count = rows.checked_mul(pitch).ok_or_else(overflow)?;
        u32::try_from(count)?;
        let q = query.flatten_all()?.to_vec1::<f32>()?;
        if q.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite attention query")
        }
        let dev = gpu.device.as_cuda_device()?;
        let stream = dev.cuda_stream();
        let mut guards = Vec::with_capacity(self.pages.len());
        let mut pointers = Vec::with_capacity(2 * self.pages.len());
        let mut uploaded = 0;
        // append() creates a new directory. A prior checkpoint shares
        // only already uploaded pages and stays valid after any refusal.
        let pages = Arc::get_mut(&mut self.pages)
            .ok_or_else(|| Error::msg("qwen4 CUDA: expected a fresh page directory"))?;
        for (i, page) in pages.iter_mut().enumerate() {
            let n = ROWS.min(self.len - i * ROWS);
            let len = n
                .checked_mul(self.heads)
                .and_then(|v| v.checked_mul(self.stored_width))
                .ok_or_else(overflow)?;
            if page.cuda.is_none() {
                let page = Arc::get_mut(page)
                    .ok_or_else(|| Error::msg("qwen4 CUDA: cannot upload a shared host page"))?;
                if page.key.len() != len || page.value.len() != len {
                    bail!("qwen4 CUDA: inconsistent KV page length")
                }
                let host = [page.key.as_slice(), page.value.as_slice()].concat();
                if host.iter().any(|v| !v.to_f64().is_finite()) {
                    bail!("qwen4 CUDA: nonfinite KV page")
                }
                page.cuda = Some(dev.clone_htod(&host)?);
                if n == ROWS {
                    page.key = Vec::new();
                    page.value = Vec::new();
                }
                uploaded += len * 2 * size_of::<T>();
            }
            let device = page
                .cuda
                .as_ref()
                .ok_or_else(|| Error::msg("qwen4 CUDA: missing KV page"))?;
            if !Arc::ptr_eq(device.stream(), &stream) || device.len() != 2 * len {
                bail!("qwen4 CUDA: KV page belongs to a different stream or shape")
            }
            let (address, guard) = device.device_ptr(&stream);
            guards.push(guard);
            let first = address;
            pointers.extend_from_slice(&[
                first,
                first
                    .checked_add((size_of::<T>() * len) as u64)
                    .ok_or_else(overflow)?,
            ]);
        }
        let table = dev.clone_htod(&pointers)?;
        let groups_gpu = dev.clone_htod(&groups)?;
        let input = dev.clone_htod(&q)?;
        // The selected span varies at every layer and chunk. Reuse one
        // geometric allocation instead of churning differently sized buffers
        // between long-lived KV pages on the CUDA stream.
        let mut workspace = gpu
            .attention_scores
            .lock()
            .map_err(|_| Error::msg("qwen4 CUDA: unavailable attention workspace"))?;
        if workspace.as_ref().is_none_or(|w| w.len() < count) {
            let size = count.checked_next_power_of_two().ok_or_else(overflow)?;
            *workspace = Some(dev.alloc_zeros::<f32>(size)?);
        }
        let scores = workspace.as_mut().ok_or_else(overflow)?;
        let mut output = dev.alloc_zeros::<f32>(q.len())?;
        let dot = dev.get_or_load_func(key_kernel, &kernels::QWEN4)?;
        let softmax = dev.get_or_load_func("qwen4_qsa_softmax", &kernels::QWEN4)?;
        let reduce = dev.get_or_load_func(value_kernel, &kernels::QWEN4)?;
        let (rows, pitch, width, heads, kv, block, past) = (
            u32::try_from(rows)?,
            u32::try_from(pitch)?,
            u32::try_from(width)?,
            u32::try_from(heads)?,
            u32::try_from(self.heads)?,
            u32::try_from(ROWS)?,
            u32::try_from(past)?,
        );
        let scale = (width as f32).sqrt().recip();
        // A set bit always addresses an admitted row in a live page. All
        // kernels run on the same stream as the guarded pointer directory.
        unsafe {
            dot.builder()
                .arg(&input)
                .arg(&table)
                .arg(&groups_gpu)
                .arg(&mut *scores)
                .arg(&pitch)
                .arg(&heads)
                .arg(&kv)
                .arg(&width)
                .arg(&block)
                .arg(&scale)
                .launch(LaunchConfig {
                    grid_dim: (pitch / 8, rows, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
            softmax
                .builder()
                .arg(&mut *scores)
                .arg(&pitch)
                .launch(LaunchConfig {
                    grid_dim: (rows, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 4 * (pitch / 8).max(8),
                })
                .map_err(Error::wrap)?;
            reduce
                .builder()
                .arg(&*scores)
                .arg(&table)
                .arg(&groups_gpu)
                .arg(&mut output)
                .arg(&pitch)
                .arg(&heads)
                .arg(&kv)
                .arg(&width)
                .arg(&block)
                .arg(&past)
                .arg(&shift)
                .launch(LaunchConfig {
                    grid_dim: (width / 16, rows, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        // The consumer completes on the same stream while the page pointer
        // guards and score workspace are still live.
        let result = finish(output, tokens)?;
        drop(workspace);
        gpu.update(|s| {
            s.qsa_batches += 1;
            s.kv_upload_bytes += uploaded as u64;
            s.upload_bytes +=
                (uploaded + q.len() * 4 + pointers.len() * 8 + groups.len() * 4) as u64;
        });
        Ok(result)
    }
}

#[test]
fn resident_attention_sigmoid_matches_host() -> Result<()> {
    for rows in [1, 7, 64, 1024] {
        let width = 256;
        let gate = Tensor::from_vec(
            (0..rows * (width + 1))
                .map(|i| ((i * 151 % 1201) as f32 - 600.0) / 7.0)
                .collect::<Vec<_>>(),
            (rows, width + 1),
            &Device::Cpu,
        )?
        .narrow(1, 1, width)?;
        let expected = super::super::sigmoid(&gate)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let actual = resident_sigmoid(&gate)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(actual
            .iter()
            .map(|v| v.to_bits())
            .eq(expected.iter().map(|v| v.to_bits())));
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_qsa_projected_context_matches_traced_and_refuses_invalid() -> Result<()> {
    use crate::models::qwen4::bf16_projection::Projection;
    use candle::quantized::{GgmlDType, QTensor};
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let weight = Tensor::from_vec(
        (0..64 * 256)
            .map(|i| ((i * 117 % 509) as f32 - 254.0) / 401.0)
            .collect(),
        (64, 256),
        &Device::Cpu,
    )?;
    let mut projection = Projection::gguf(QTensor::quantize(&weight, GgmlDType::Q4K)?);
    projection.offload_dense(&gpu)?;
    let Projection::CudaDense(projection) = projection else {
        bail!("expected packed QSA projection")
    };
    check_projected_context::<f32>(&gpu, &projection)?;
    check_projected_context::<half::f16>(&gpu, &projection)?;
    check_projected_context::<u8>(&gpu, &projection)?;
    let dev = gpu.device.as_cuda_device()?;
    let gate = Tensor::zeros((1, 256), candle::DType::F32, &Device::Cpu)?;
    for invalid in [f32::NAN, f32::INFINITY, -f32::INFINITY] {
        let mut input = vec![0.0f32; 256];
        input[17] = invalid;
        assert!(projection
            .forward_qsa_context(dev.clone_htod(&input)?, &gate)
            .is_err());
        let valid = dev.clone_htod(&vec![1.0f32; 256])?;
        let want = projection.forward(&gate)?;
        let got = projection.forward_qsa_context(valid, &gate)?;
        assert_eq!(want.to_vec2::<f32>()?, got.to_vec2::<f32>()?);
    }
    Ok(())
}

#[cfg(test)]
fn check_projected_context<T: PageValue + DeviceRepr>(
    gpu: &Hybrid,
    projection: &Dense,
) -> Result<()> {
    let data = |n: usize, h: usize, seed: usize| {
        Tensor::from_vec(
            (0..n * h * 64)
                .map(|i| ((i * seed % 509) as f32 - 254.0) / 307.0)
                .collect(),
            (n, h, 64),
            &Device::Cpu,
        )
    };
    let bits = |x: &Tensor| -> Result<Vec<u32>> {
        Ok(x.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    };
    let mut traced = None;
    let mut resident = None;
    let mut past = 0;
    // Full and split prefill, crossing a page, then cached decode.
    for tokens in [64, 3, 1, 7, 1] {
        let key = data(tokens, 2, 67 + past)?;
        let value = data(tokens, 2, 123 + past)?;
        let query = data(tokens, 4, 131 + past)?;
        let gate = data(tokens, 4, 81 + past)?.reshape((tokens, 256))?;
        let ids = (0..tokens)
            .flat_map(|t| {
                (0..past + tokens).map(move |id| if id <= past + t { id as i32 } else { -1 })
            })
            .collect::<Vec<_>>();
        let ids = Tensor::from_vec(ids, (tokens, past + tokens), &Device::Cpu)?;
        let mut a = Pages::<T>::append(traced.as_ref(), &key, &value)?;
        let mut b = Pages::<T>::append(resident.as_ref(), &key, &value)?;
        let before = gpu.snapshot();
        let (context, gates) = a.attend_cuda(gpu, &query, &ids, past, Some(&gate))?;
        let expected = projection.forward(&context.mul(&gates.ok_or_else(overflow)?)?)?;
        let after_trace = gpu.snapshot();
        let output = b.attend_projected(gpu, &query, &ids, past, &gate, projection)?;
        let after_direct = gpu.snapshot();
        assert_eq!(bits(&expected)?, bits(&output)?);
        let avoided = (tokens * 256 * 4) as u64;
        assert_eq!(
            after_direct.qsa_resident_output_batches - after_trace.qsa_resident_output_batches,
            1
        );
        assert_eq!(
            after_direct.qsa_context_readback_avoided_bytes
                - after_trace.qsa_context_readback_avoided_bytes,
            avoided
        );
        assert_eq!(
            after_trace.download_bytes
                - before.download_bytes
                - (after_direct.download_bytes - after_trace.download_bytes),
            avoided - 4
        );
        assert_eq!(
            after_trace.upload_bytes - before.upload_bytes,
            after_direct.upload_bytes - after_trace.upload_bytes
        );
        traced = Some(a);
        resident = Some(b);
        past += tokens;
    }
    let original = resident.as_ref().ok_or_else(overflow)?;
    let query = data(1, 4, 71)?;
    let key = data(1, 2, 75)?;
    let value = data(1, 2, 79)?;
    let ids = Tensor::new(&[[0i32, past as i32]], &Device::Cpu)?;
    let invalid_gate = Tensor::from_vec(vec![f32::NAN; 256], (1, 256), &Device::Cpu)?;
    let mut refused = Pages::append(Some(original), &key, &value)?;
    assert!(refused
        .attend_projected(gpu, &query, &ids, past, &invalid_gate, projection)
        .is_err());
    assert_eq!(original.len, past);
    let gate = Tensor::zeros((1, 256), candle::DType::F32, &Device::Cpu)?;
    let mut recovered = Pages::append(Some(original), &key, &value)?;
    let mut expected = Pages::append(traced.as_ref(), &key, &value)?;
    let (context, gates) = expected.attend_cuda(gpu, &query, &ids, past, Some(&gate))?;
    assert_eq!(
        bits(&projection.forward(&context.mul(&gates.ok_or_else(overflow)?)?)?)?,
        bits(&recovered.attend_projected(gpu, &query, &ids, past, &gate, projection)?)?
    );
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_attention_matches_sparse_and_dense_page_edges() -> Result<()> {
    check_page_edges::<f32>()?;
    check_page_edges::<half::f16>()?;
    check_page_edges::<u8>()
}

#[cfg(test)]
fn check_page_edges<T: PageValue + DeviceRepr>() -> Result<()> {
    use super::super::attend_gguf_rows;
    let gpu = Hybrid::new(&Device::new_cuda(0)?)?;
    let (heads, width) = (2, 64);
    let data = |n: usize, h: usize, seed: usize| {
        Tensor::from_vec(
            (0..n * h * width)
                .map(|i| ((i * seed % 509) as f32 - 254.) / 113.)
                .collect(),
            (n, h, width),
            &Device::Cpu,
        )
    };
    let query = data(3, heads * 2, 177)?;
    let mut uploaded = 0;
    let offsets = [
        0usize, 62, 2047, 4094, 6143, 32766, 65533, 65534, 65536, 131069, 131070, 262141,
    ];
    for past in offsets {
        let n = past + 3;
        let mut pages = Pages::<T>::append(None, &data(n, heads, 79)?, &data(n, heads, 33)?)?;
        let mut ids = Vec::new();
        let mut expected = Vec::new();
        for t in 0..3 {
            let selected: Vec<_> = (0..=past + t)
                .filter(|&i| {
                    let dense = t == 0 && n <= 65_536;
                    dense
                        || i == past + t
                        || (65_532..=65_540).contains(&i)
                        || (131_068..=131_075).contains(&i)
                        || i.is_multiple_of(if n <= 131_072 {
                            [33, 131, 37][t]
                        } else {
                            [133, 151, 137][t]
                        })
                })
                .map(|i| i as u32)
                .collect();
            let mut gather = super::Selection::default();
            pages.gather(&selected, &mut gather)?;
            expected.push(attend_gguf_rows(
                &query.get(t)?.reshape((heads, 2, width))?,
                &gather.keys,
                &gather.values,
                &selected,
                past + t + 1,
            )?);
            ids.extend(selected.into_iter().rev().map(|i| i as i32));
            ids.resize((t + 1) * n, -1);
        }
        let ids = Tensor::from_vec(ids, (3, n), &Device::Cpu)?;
        let cpu = Tensor::stack(&expected, 0)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        uploaded += pages.bytes() as u64;
        for _ in 0..2 {
            let gate = query.reshape((3, heads * 2 * width))?;
            let (got, overlapped) = pages.attend_cuda(&gpu, &query, &ids, past, Some(&gate))?;
            let expected_gate = super::super::sigmoid(&gate)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual_gate = overlapped
                .ok_or_else(|| Error::msg("missing attention gate"))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(actual_gate
                .iter()
                .map(|v| v.to_bits())
                .eq(expected_gate.iter().map(|v| v.to_bits())));
            let got = got.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                got.iter()
                    .map(|v| v.to_bits())
                    .eq(cpu.iter().map(|v| v.to_bits())),
                "past={past}"
            );
            assert_eq!(gpu.snapshot().kv_upload_bytes, uploaded);
        }
        let host: usize = pages
            .pages
            .iter()
            .map(|p| (p.key.capacity() + p.value.capacity()) * size_of::<T>())
            .sum();
        assert_eq!(
            host,
            n % ROWS * 2 * heads * T::stored_width(width)? * size_of::<T>()
        );
        if n == 65 {
            let mut gather = super::Selection::default();
            assert!(pages.gather(&[0], &mut gather).is_err());
            let before = pages.clone();
            let mut appended =
                Pages::append(Some(&pages), &data(1, heads, 71)?, &data(1, heads, 31)?)?;
            let ids = Tensor::new(&[[64i32, 65]], &Device::Cpu)?;
            let _ = appended.attend_cuda(&gpu, &query.narrow(0, 0, 1)?, &ids, n, None)?;
            assert!(Arc::ptr_eq(&before.pages[0], &appended.pages[0]));
            assert!(!Arc::ptr_eq(&before.pages[1], &appended.pages[1]));
            let original = before.tensors();
            let changed = appended.tensors();
            for (expected, candidate) in [(original.0, changed.0), (original.1, changed.1)] {
                assert_eq!(
                    expected.flatten_all()?.to_vec1::<f32>()?,
                    candidate.narrow(0, 0, n)?.flatten_all()?.to_vec1::<f32>()?
                );
            }
            uploaded += (2 * heads * T::stored_width(width)? * 2 * size_of::<T>()) as u64;
            assert_eq!(gpu.snapshot().kv_upload_bytes, uploaded);
        }
        for invalid in [[0i32, 0], [-1, -1], [-2, 0], [0, past as i32 + 1]] {
            let ids = Tensor::from_vec(invalid.repeat(3), (3, 2), &Device::Cpu)?;
            assert!(pages.attend_cuda(&gpu, &query, &ids, past, None).is_err());
        }
    }
    assert_eq!(gpu.snapshot().qsa_batches, 2 * offsets.len() as u64 + 1);
    assert_eq!(
        gpu.snapshot().qsa_gate_overlap_batches,
        2 * offsets.len() as u64
    );
    // All heads share one scratch bank. None of it belongs to a session.
    assert_eq!(
        gpu.attention_scores.lock().unwrap().as_ref().unwrap().len(),
        (3usize * 4 * 65_536).next_power_of_two()
    );
    Ok(())
}

#[test]
fn selected_groups_keep_original_lanes_and_empty_row_padding() -> Result<()> {
    let ids = Tensor::from_slice(&[127i32, 0, 31, 4, 128, -1, -1, -1], (2, 4), &Device::Cpu)?;
    let (packed, pitch, shift) = selections(&ids, 127, 129)?;
    assert_eq!(shift, 21);
    assert_eq!(pitch, 32);
    // Three nonempty groups in the first row. The final partial page
    // is the only group in the second row. Padded groups have no key.
    let (a, b) = packed.split_at(13);
    assert_eq!(&a[..4], &[0x11, (24 << 8) | 128, (120 << 8) | 128, 0]);
    assert_eq!(&a[4..9], &[5, 6, 6, 6, 8]);
    assert_eq!(
        &a[9..],
        &[0x11, (1 << 8) | 128, (3 << 21) | (2 << 8) | 128, 0]
    );
    assert_eq!(&b[..4], &[(128 << 8) | 1, 0, 0, 0]);
    assert_eq!(&b[4..9], &[5, 6, 6, 6, 6]);
    assert_eq!(&b[9..], &[(4 << 21) | 1, 0, 0, 0]);
    let full = Tensor::arange(0i32, 65536, &Device::Cpu)?.unsqueeze(0)?;
    let (maximal, pitch, shift) = selections(&full, 65535, 65536)?;
    assert_eq!(shift, 21);
    assert_eq!(pitch, 65536);
    assert_eq!(maximal.last(), Some(&u32::MAX));
    assert!(selections(&full, 65536, 65537).is_err());
    for bad in [[32, 32], [128, -1], [-1, -1], [-2, 0]] {
        let ids = Tensor::from_slice(&bad, (1, 2), &Device::Cpu)?;
        assert!(selections(&ids, 127, 128).is_err());
    }
    Ok(())
}

#[test]
fn sparse_groups_preserve_the_last_128k_position_and_refuse_overflow() -> Result<()> {
    // Saturate all three fields in the value record. A 4097th group must
    // fail before it can overwrite a position bit.
    let mut ids: Vec<_> = (0..32_760i32).chain(131_064..131_072).collect();
    let pack = |rows: &[i32], len| {
        let input = Tensor::from_slice(rows, (1, rows.len()), &Device::Cpu)?;
        selections(&input, len - 1, len)
    };
    let (data, pitch, shift) = pack(&ids, 131_072)?;
    assert_eq!((pitch, shift), (32_768, 20));
    assert_eq!(data[4095], (131_064 << 8) | 255);
    assert_eq!(data.last(), Some(&u32::MAX));
    assert!(pack(&ids, 131_071).is_err());
    assert!(pack(&ids, 131_073).is_err());
    ids.push(32_760);
    assert!(pack(&ids, 131_072).is_err());
    Ok(())
}

#[test]
fn sparse_groups_preserve_the_last_256k_position_and_refuse_overflow() -> Result<()> {
    let pack = |rows: &[i32], len| {
        let input = Tensor::from_slice(rows, (1, rows.len()), &Device::Cpu)?;
        selections(&input, len - 1, len)
    };
    let mut ids: Vec<_> = (0..16_376i32).chain(262_136..262_144).collect();
    let (data, pitch, shift) = pack(&ids, 262_144)?;
    assert_eq!((pitch, shift), (16_384, 19));
    assert_eq!(data[2047], (262_136 << 8) | 255);
    assert_eq!(data.last(), Some(&u32::MAX));
    assert!(pack(&ids, 262_143).is_err());
    assert!(pack(&ids, 262_145).is_err());
    ids.push(16_376);
    assert!(pack(&ids, 262_144).is_err());
    Ok(())
}
