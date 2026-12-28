//! Packed IQ matrices, either resident or gathered from the authenticated
//! split. One CUDA stream orders each transient upload before its projection.

use super::{
    ensure, kernels, scratch, stage, stage_input, Arc, CudaView, CudaViewMut, GgmlDType, Hybrid,
    LaunchConfig, PushKernelArg,
};
use crate::models::qwen4::{gguf_split::Parts, gguf_weight::Location};
use candle::cuda::cudarc::driver::CudaSlice;
use candle::quantized::QTensor;
use candle::{bail, CudaDevice, Device, Error, Result, Tensor};
use std::collections::HashMap;

#[path = "gguf_expert_graph.rs"]
mod graph;

#[cfg(test)]
#[path = "gguf_routed_cuda_tests.rs"]
mod tests;

pub(crate) type Grids = HashMap<GgmlDType, Arc<CudaSlice<u8>>>;

pub(crate) struct SharedBranch<'a> {
    pub(crate) gpu: &'a Arc<Hybrid>,
    pub(crate) weights: [&'a candle::quantized::QMatMul; 3],
    pub(crate) scales: &'a Tensor,
    pub(crate) mixed: Option<&'a CudaSlice<f32>>,
}

#[derive(Debug, Default)]
pub(super) struct Workspace {
    input: Option<CudaSlice<f32>>,
    buffers: Buffers,
}

#[derive(Debug, Default)]
struct Buffers {
    stream: Option<CudaSlice<u8>>,
    logits: Option<CudaSlice<f32>>,
    tiles: Option<CudaSlice<u32>>,
    ids: Option<CudaSlice<u32>>,
    weights: Option<CudaSlice<f32>>,
    encoded: Option<CudaSlice<u8>>,
    gate: Option<CudaSlice<f32>>,
    up: Option<CudaSlice<f32>>,
    down: Option<CudaSlice<f32>>,
    status: Option<CudaSlice<u32>>,
    output: Option<CudaSlice<f32>>,
}

struct Matrix {
    packed: Option<CudaSlice<u8>>,
    dtype: GgmlDType,
    grid: Arc<CudaSlice<u8>>,
    kernel: &'static str,
    tiled_kernel: String,
    experts: usize,
    rows: u32,
    blocks: u32,
}

// Reuse one schedule for gate, up and down. A padded slot is never
// dereferenced and each active route has a unique destination.
struct Schedule<'a> {
    ids: CudaView<'a, u32>,
    tiles: Option<CudaView<'a, u32>>,
}

impl<'a> Schedule<'a> {
    fn new(
        dev: &CudaDevice,
        ids: CudaView<'a, u32>,
        experts: usize,
        slot: Option<&'a mut Option<CudaSlice<u32>>>,
    ) -> Result<Self> {
        let Some(slot) = slot else {
            return Ok(Self { ids, tiles: None });
        };
        if !(1..=256).contains(&experts) || !(1..=u16::MAX as usize).contains(&ids.len()) {
            bail!("qwen4 CUDA: invalid batched IQ schedule")
        }
        // At most three unused columns per nonempty expert. Word zero
        // holds the actual number of tiles so no host readback is needed.
        let capacity = (ids.len() + 3 * experts.min(ids.len())) / 4;
        let size = 1 + 4 * capacity;
        let buf = ensure(slot, dev, size)?;
        let build = dev.get_or_load_func("qwen4_iq_tiles", &kernels::QWEN4)?;
        let count = ids.len() as u32;
        // Every ID was validated or produced by qwen4_route_topk.
        unsafe {
            build
                .builder()
                .arg(&ids)
                .arg(&mut buf.slice_mut(..size))
                .arg(&count)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(Self {
            ids,
            tiles: Some(buf.slice(..size)),
        })
    }
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::msg("qwen4 CUDA: IQ dimension overflow"))
}

// Each layer borrows the same slot. A later projection can overwrite it
// only after the preceding kernel on the same stream has consumed its data.
pub(crate) fn reserve_stream(gpu: &Hybrid, size: usize) -> Result<()> {
    let mut work = gpu
        .routed
        .lock()
        .map_err(|_| Error::msg("qwen4 CUDA: unavailable expert workspace"))?;
    if work.buffers.stream.is_some() || size == 0 {
        bail!("qwen4 CUDA: invalid expert staging request")
    }
    work.buffers.stream = Some(gpu.device.as_cuda_device()?.alloc_zeros::<u8>(size)?);
    Ok(())
}

pub(crate) struct Split<'a> {
    pub(crate) parts: &'a mut Parts,
    pub(crate) banks: [&'a Location; 3],
    pub(crate) limit: usize,
}

struct Transfer<'a> {
    source: Split<'a>,
    selected: Vec<u32>,
    host: Vec<u8>,
    slot: &'a mut CudaSlice<u8>,
    sent: usize,
}

impl Transfer<'_> {
    fn stage(
        &mut self,
        dev: &CudaDevice,
        index: usize,
        matrix: &Matrix,
    ) -> Result<CudaView<'_, u8>> {
        let loc = self.source.banks[index];
        let row = loc.expert_bytes()?;
        let count = product(self.selected.len(), row)?;
        let total = self
            .sent
            .checked_add(count)
            .ok_or_else(|| Error::msg("qwen4 CUDA: staging overflow"))?;
        if matrix.packed.is_some()
            || matrix.dtype != loc.dtype()
            || loc.expert_shape()? != (matrix.experts, matrix.rows as usize, matrix.width())
            || count > self.slot.len()
            || count == 0
            || total > self.source.limit
            || row
                != product(
                    matrix.rows as usize,
                    product(matrix.blocks as usize, matrix.dtype.type_size())?,
                )?
        {
            bail!("qwen4 CUDA: inconsistent selected expert bank or staging limit")
        }
        self.host.clear();
        self.host.try_reserve_exact(count).map_err(Error::wrap)?;
        for &id in &self.selected {
            let qt = loc.read_routed(self.source.parts, id)?;
            let packed = qt.data()?;
            if packed.len() != row {
                bail!("qwen4 CUDA: wrong packed expert length")
            }
            self.host.extend_from_slice(packed.as_ref());
        }
        dev.memcpy_htod(&self.host, &mut self.slot.slice_mut(..count))?;
        self.sent = total;
        Ok(self.slot.slice(..count))
    }
}

// The packed bank is sorted by original expert ID, but the device still
// folds contributions in the original order, including repeated selections.
fn remap(ids: &[Vec<u32>]) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut unique = ids.concat();
    unique.sort_unstable();
    unique.dedup();
    let mapped = ids
        .iter()
        .flatten()
        .map(|id| {
            let pos = unique
                .binary_search(id)
                .map_err(|_| Error::msg("qwen4 CUDA: missing staged expert"))?;
            Ok(u32::try_from(pos)?)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((unique, mapped))
}

#[test]
fn streamed_expert_ids_keep_selection_order_and_duplicates() -> Result<()> {
    let (loaded, indices) = remap(&[vec![22, 6, 1], vec![1, 22, 3]])?;
    assert_eq!(loaded, [1, 3, 6, 22]);
    assert_eq!(indices, [3, 2, 0, 0, 3, 1]);
    Ok(())
}

impl Matrix {
    fn upload(gpu: &Hybrid, grids: &mut Grids, source: QTensor) -> Result<Self> {
        Self::prepare(
            gpu,
            grids,
            source.dtype(),
            source.shape().dims3()?,
            Some(source),
        )
    }

    fn prepare(
        gpu: &Hybrid,
        grids: &mut Grids,
        dtype: GgmlDType,
        shape: (usize, usize, usize),
        source: Option<QTensor>,
    ) -> Result<Self> {
        let (kernel, bytes, table) = match dtype {
            GgmlDType::Iq1M => ("qwen4_iq1_m", 56, 16384),
            GgmlDType::Iq2Xxs => ("qwen4_iq2_xxs", 66, 2048),
            GgmlDType::Iq2Xs => ("qwen4_iq2_xs", 74, 4096),
            GgmlDType::Iq2S => ("qwen4_iq2_s", 82, 8192),
            GgmlDType::Iq3Xxs => ("qwen4_iq3_xxs", 98, 1024),
            GgmlDType::Iq3S => ("qwen4_iq3_s", 110, 2048),
            _ => bail!("qwen4 CUDA: unsupported routed type {dtype:?}"),
        };
        let (experts, rows, width) = shape;
        if experts == 0
            || rows == 0
            || width == 0
            || !width.is_multiple_of(256)
            || dtype.block_size() != 256
            || dtype.type_size() != bytes
        {
            bail!("qwen4 CUDA: invalid routed IQ dimensions")
        }
        let size = product(product(experts, rows)?, product(width / 256, bytes)?)?;
        let rows = u32::try_from(rows)?;
        let blocks = u32::try_from(width / 256)?;
        let data = source.as_ref().map(QTensor::data).transpose()?;
        if data.as_ref().is_some_and(|bytes| size != bytes.len()) {
            bail!("qwen4 CUDA: inconsistent packed payload")
        }
        let resident = if data.is_some() { size } else { 0 };
        let grid_bytes = if grids.contains_key(&dtype) { 0 } else { table };
        gpu.check_upload(
            resident
                .checked_add(grid_bytes)
                .ok_or_else(|| Error::msg("qwen4 CUDA: weight size overflow"))?,
        )?;
        let dev = gpu.device.as_cuda_device()?;
        let grid = match grids.entry(dtype) {
            std::collections::hash_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let host = dtype.iq_grid_bytes()?;
                if host.len() != table {
                    bail!("qwen4 CUDA: invalid {dtype:?} grid size")
                }
                let device = Arc::new(dev.clone_htod(&host)?);
                gpu.update(|s| {
                    s.resident_grid_bytes += table;
                    s.upload_bytes += table as u64;
                });
                e.insert(device).clone()
            }
        };
        let packed = data
            .map(|bytes| dev.clone_htod(bytes.as_ref()))
            .transpose()?;
        gpu.update(|s| {
            s.resident_packed_bytes += resident;
            s.resident_routed_bytes += resident;
            s.upload_bytes += resident as u64;
        });
        Ok(Self {
            packed,
            dtype,
            grid,
            kernel,
            tiled_kernel: format!("{kernel}_tile"),
            experts,
            rows,
            blocks,
        })
    }

    fn width(&self) -> usize {
        self.blocks as usize * 256
    }

    fn project<'a>(
        &self,
        dev: &CudaDevice,
        schedule: &Schedule<'_>,
        activations: &CudaView<'_, u8>,
        reuse: u32,
        slot: &'a mut Option<CudaSlice<f32>>,
        staged: Option<CudaView<'_, u8>>,
    ) -> Result<CudaViewMut<'a, f32>> {
        let ids = &schedule.ids;
        let count = product(ids.len(), self.rows as usize)?;
        let groups = product(ids.len(), self.blocks as usize)?;
        if ids.is_empty()
            || ids.len() > u16::MAX as usize
            || reuse == 0
            || !ids.len().is_multiple_of(reuse as usize)
            || count > u32::MAX as usize
            || groups > u32::MAX as usize
            || product(groups / reuse as usize, GgmlDType::Q8K.type_size())? != activations.len()
        {
            bail!("qwen4 CUDA: invalid IQ projection layout")
        }
        let packed = match (&self.packed, staged) {
            (Some(weights), None) => weights.as_view(),
            (None, Some(weights)) => weights,
            _ => bail!("qwen4 CUDA: inconsistent expert storage"),
        };
        let mut out = scratch(slot, dev, count)?;
        let (name, grid, threads) = match &schedule.tiles {
            Some(tiles) => (self.tiled_kernel.as_str(), (tiles.len() - 1) / 4, 128),
            None => (self.kernel, ids.len(), 256),
        };
        let dot = dev.get_or_load_func(name, &kernels::QWEN4)?;
        // Host IDs are checked against all three matrices. Device selection
        // emits only in-range IDs, including on its nonfinite error path.
        // Each group of eight threads folds one row for up to four tokens.
        let mut builder = dot.builder();
        builder
            .arg(&packed)
            .arg(self.grid.as_ref())
            .arg(ids)
            .arg(activations)
            .arg(&mut out)
            .arg(&self.blocks)
            .arg(&self.rows)
            .arg(&reuse);
        if let Some(plan) = &schedule.tiles {
            builder.arg(plan);
        }
        unsafe {
            builder
                .launch(LaunchConfig {
                    grid_dim: (self.rows.div_ceil(threads / 8), grid as u32, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(out)
    }
}

pub(super) fn encode<'a>(
    dev: &CudaDevice,
    input: &CudaView<'_, f32>,
    slot: &'a mut Option<CudaSlice<u8>>,
) -> Result<CudaView<'a, u8>> {
    if input.is_empty() || !input.len().is_multiple_of(256) || GgmlDType::Q8K.type_size() != 292 {
        bail!("qwen4 CUDA: invalid routed Q8_K activation layout")
    }
    let blocks = u32::try_from(input.len() / 256)?;
    let size = product(blocks as usize, 292)?;
    let data = ensure(slot, dev, size)?;
    let mut out = data.slice_mut(..size);
    let kernel = dev.get_or_load_func("qwen4_warp_encode", &kernels::QWEN4)?;
    // Eight independent warps, one 292-byte Q8_K block per warp.
    unsafe {
        kernel
            .builder()
            .arg(input)
            .arg(&mut out)
            .arg(&blocks)
            .launch(LaunchConfig {
                grid_dim: (blocks.div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(Error::wrap)?;
    }
    Ok(data.slice(..size))
}

#[derive(Clone, Copy)]
enum Routes<'a> {
    Host(&'a [Vec<u32>], &'a [Vec<f32>]),
    Device(&'a super::dense::Dense, usize),
}

#[cfg(test)]
type ObserveRoute<'a> = &'a mut dyn FnMut(&'static str, &Tensor);

pub(crate) struct Experts {
    // Release the executable before the immutable matrices it references.
    graph: Option<Box<std::sync::Mutex<graph::Row>>>,
    gpu: Arc<Hybrid>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Experts {
    pub(crate) fn load(
        gpu: &Arc<Hybrid>,
        grids: &mut Grids,
        parts: &mut Parts,
        gate: &Location,
        up: &Location,
        down: &Location,
        keep: bool,
    ) -> Result<Self> {
        if !keep {
            let mut prepare = |loc: &Location| {
                Matrix::prepare(gpu, grids, loc.dtype(), loc.expert_shape()?, None)
            };
            return Self::new(gpu.clone(), prepare(gate)?, prepare(up)?, prepare(down)?);
        }
        // Read and validate one packed matrix at a time from the bound handles.
        // The QTensor is dropped immediately after its upload.
        let mut upload = |loc: &Location| Matrix::upload(gpu, grids, loc.read(parts)?);
        Self::new(gpu.clone(), upload(gate)?, upload(up)?, upload(down)?)
    }

    fn new(gpu: Arc<Hybrid>, gate: Matrix, up: Matrix, down: Matrix) -> Result<Self> {
        if gate.packed.is_some() != up.packed.is_some()
            || gate.packed.is_some() != down.packed.is_some()
            || gate.experts != up.experts
            || gate.experts != down.experts
            || gate.rows != up.rows
            || gate.blocks != up.blocks
            || down.width() != gate.rows as usize
            || gate.width() != down.rows as usize
        {
            bail!("qwen4 CUDA: incompatible routed gate, up and down matrices")
        }
        Ok(Self {
            graph: gpu.graph_stats.as_ref().map(|_| Box::default()),
            gpu,
            gate,
            up,
            down,
        })
    }

    pub(crate) fn streamed(&self) -> bool {
        self.gate.packed.is_none()
    }

    #[cfg(test)]
    fn forward(&self, xs: &Tensor, ids: &[Vec<u32>], weights: &[Vec<f32>]) -> Result<Tensor> {
        Ok(self.run(xs, ids, weights, None)?.0)
    }

    pub(crate) fn run(
        &self,
        xs: &Tensor,
        ids: &[Vec<u32>],
        weights: &[Vec<f32>],
        source: Option<Split<'_>>,
    ) -> Result<(Tensor, usize)> {
        self.execute(
            xs,
            Routes::Host(ids, weights),
            source,
            None,
            #[cfg(test)]
            None,
        )
    }

    pub(crate) fn uses_gpu_routing(&self) -> bool {
        self.gpu.options.gpu_routing
    }

    pub(crate) fn uses_joined_experts(&self) -> bool {
        self.gpu.options.batched_iq && !self.streamed()
    }

    pub(crate) fn route_on_device(
        &self,
        xs: &Tensor,
        router: &super::dense::Dense,
        k: usize,
        #[cfg(test)] observe: ObserveRoute<'_>,
    ) -> Result<(Tensor, usize)> {
        if !self.uses_gpu_routing() || !Arc::ptr_eq(&self.gpu, &router.gpu) {
            bail!("qwen4 CUDA: expert routing must share the resident device")
        }
        self.execute(
            xs,
            Routes::Device(router, k),
            None,
            None,
            #[cfg(test)]
            Some(observe),
        )
    }

    pub(crate) fn route_joined(
        &self,
        xs: &Tensor,
        router: &super::dense::Dense,
        k: usize,
        shared: SharedBranch<'_>,
        #[cfg(test)] observe: ObserveRoute<'_>,
    ) -> Result<(Tensor, usize)> {
        if !self.uses_joined_experts()
            || !Arc::ptr_eq(&self.gpu, &router.gpu)
            || !Arc::ptr_eq(&self.gpu, shared.gpu)
        {
            bail!("qwen4 CUDA: joined experts must share the resident device")
        }
        self.execute(
            xs,
            Routes::Device(router, k),
            None,
            Some(shared),
            #[cfg(test)]
            Some(observe),
        )
    }

    fn execute(
        &self,
        xs: &Tensor,
        routes: Routes<'_>,
        source: Option<Split<'_>>,
        shared: Option<SharedBranch<'_>>,
        #[cfg(test)] observe: Option<ObserveRoute<'_>>,
    ) -> Result<(Tensor, usize)> {
        let (tokens, width) = xs.dims2()?;
        let k = match routes {
            Routes::Device(_, k) => k,
            Routes::Host(ids, weights) => {
                let k = ids.first().map_or(0, Vec::len);
                if tokens != ids.len()
                    || tokens != weights.len()
                    || ids.iter().any(|row| {
                        row.len() != k || row.iter().any(|&id| id as usize >= self.gate.experts)
                    })
                    || weights
                        .iter()
                        .any(|row| row.len() != k || row.iter().any(|v| !v.is_finite()))
                {
                    bail!("qwen4 CUDA: invalid routed input, weights or expert IDs")
                }
                k
            }
        };
        let count = product(tokens, k)?;
        if self.streamed() != source.is_some()
            || tokens == 0
            || width != self.gate.width()
            || !xs.device().is_cpu()
            || k == 0
            || k > self.gate.experts
            || count > u16::MAX as usize
        {
            bail!("qwen4 CUDA: invalid routed input or expert count")
        }
        let dev = self.gpu.device.as_cuda_device()?;
        let resident = shared.as_ref().and_then(|s| s.mixed);
        let (values, sent) = if let (Some(row), 1, Routes::Device(router, _), Some(branch)) =
            (&self.graph, tokens, routes, &shared)
        {
            if resident.is_some() || source.is_some() {
                bail!("qwen4 CUDA: graph requires resident weights and a staged input")
            }
            let mut row = row
                .lock()
                .map_err(|_| Error::msg("qwen4 CUDA: poisoned expert graph"))?;
            (
                row.run(
                    self,
                    router,
                    k,
                    xs,
                    branch,
                    #[cfg(test)]
                    observe,
                )?,
                0,
            )
        } else {
            let mut workspace = self
                .gpu
                .routed
                .lock()
                .map_err(|_| Error::msg("qwen4 CUDA: unavailable expert workspace"))?;
            let Workspace { input, buffers } = &mut *workspace;
            let x = if let Some(mixed) = resident {
                if mixed.len() < xs.elem_count() || !Arc::ptr_eq(mixed.stream(), &dev.cuda_stream())
                {
                    bail!("qwen4 CUDA: incompatible resident mixed input");
                }
                mixed.slice(..xs.elem_count())
            } else {
                stage_input(input, dev, xs)?
            };
            let sent = self.enqueue(dev, &x, routes, source, tokens, k, buffers)?;
            let values = self.readback(
                xs,
                &x,
                buffers,
                shared.as_ref(),
                None,
                k,
                #[cfg(test)]
                observe,
            )?;
            (values, sent)
        };
        if values.iter().any(|v| !v.is_finite()) {
            bail!("qwen4 CUDA: nonfinite routed expert result")
        }
        self.gpu.update(|s| {
            s.streamed_batches += u64::from(sent != 0);
            s.streamed_weight_bytes += sent as u64;
            s.upload_bytes += sent as u64;
            s.routed_batches += 1;
            s.routed_selections += count as u64;
            if self.gpu.options.batched_iq && tokens >= 8 {
                s.batched_iq_projections += 3;
            }
            if matches!(routes, Routes::Device(..)) {
                s.dense_projections += 1;
                s.gpu_routing_batches += 1;
            } else {
                s.upload_bytes += 2 * count as u64 * 4;
            }
            let bytes = xs.elem_count() as u64 * 4;
            if resident.is_some() {
                s.mixed_reuse_batches += 1;
                s.mixed_reuse_bytes += bytes;
            } else {
                s.upload_bytes += bytes;
            }
            s.download_bytes += values.len() as u64 * 4;
        });
        Ok((
            Tensor::from_vec(values, (tokens, width), &Device::Cpu)?,
            sent,
        ))
    }

    // Only the resident device route is captured. It has no host transfers.
    #[allow(clippy::too_many_arguments)]
    fn enqueue(
        &self,
        dev: &CudaDevice,
        x: &CudaView<'_, f32>,
        routes: Routes<'_>,
        source: Option<Split<'_>>,
        tokens: usize,
        k: usize,
        buffers: &mut Buffers,
    ) -> Result<usize> {
        let count = product(tokens, k)?;
        let Buffers {
            stream,
            logits,
            tiles,
            ids: indices,
            weights: mixture,
            encoded,
            gate,
            up,
            down,
            status,
            output,
        } = buffers;
        let (mut transfer, ids, weights) = match routes {
            Routes::Device(router, _) => {
                let ids = ensure(indices, dev, count)?;
                let weights = ensure(mixture, dev, count)?;
                router.select(
                    x,
                    (tokens, self.gate.experts, k),
                    logits,
                    &mut ids.slice_mut(..count),
                    &mut weights.slice_mut(..count),
                )?;
                (None, ids.slice(..count), weights.slice(..count))
            }
            Routes::Host(ids, weights) => {
                let (transfer, indices_host) = if let Some(source) = source {
                    let (selected, mapped) = remap(ids)?;
                    let slot = stream
                        .as_mut()
                        .ok_or_else(|| Error::msg("qwen4 CUDA: missing expert staging area"))?;
                    (
                        Some(Transfer {
                            source,
                            selected,
                            slot,
                            host: Vec::new(),
                            sent: 0,
                        }),
                        mapped,
                    )
                } else {
                    (None, ids.concat())
                };
                let ids = stage(indices, dev, &indices_host)?;
                let weights = stage(mixture, dev, &weights.concat())?;
                (transfer, ids, weights)
            }
        };
        let schedule = Schedule::new(
            dev,
            ids,
            self.gate.experts,
            (self.gpu.options.batched_iq && tokens >= 8).then_some(tiles),
        )?;
        let k = u32::try_from(k)?;
        let packed = encode(dev, x, encoded)?;
        let mut gate = self.gate.project(
            dev,
            &schedule,
            &packed,
            k,
            gate,
            transfer
                .as_mut()
                .map(|io| io.stage(dev, 0, &self.gate))
                .transpose()?,
        )?;
        let up = self.up.project(
            dev,
            &schedule,
            &packed,
            k,
            up,
            transfer
                .as_mut()
                .map(|io| io.stage(dev, 1, &self.up))
                .transpose()?,
        )?;
        let count = u32::try_from(gate.len())?;
        let mut bad = scratch(status, dev, 1)?;
        dev.cuda_stream()
            .memset_zeros(&mut bad)
            .map_err(Error::wrap)?;
        let swiglu = dev.get_or_load_func("qwen4_iq_swiglu", &kernels::QWEN4)?;
        // Identical projection geometry, one status word per batch.
        unsafe {
            swiglu
                .builder()
                .arg(&mut gate)
                .arg(&up.as_view())
                .arg(&count)
                .arg(&mut bad)
                .launch(LaunchConfig::for_num_elems(count))
                .map_err(Error::wrap)?;
        }
        let activated = encode(dev, &gate.as_view(), encoded)?;
        let down = self.down.project(
            dev,
            &schedule,
            &activated,
            1,
            down,
            transfer
                .as_mut()
                .map(|io| io.stage(dev, 2, &self.down))
                .transpose()?,
        )?;
        let mut out = scratch(output, dev, x.len())?;
        let combine = dev.get_or_load_func("qwen4_iq_combine", &kernels::QWEN4)?;
        // Fold in router order. No atomics or parallel floating-point reduction.
        unsafe {
            combine
                .builder()
                .arg(&down.as_view())
                .arg(&weights)
                .arg(&mut out)
                .arg(&self.down.rows)
                .arg(&k)
                .arg(&bad.as_view())
                .launch(LaunchConfig {
                    grid_dim: (self.down.rows.div_ceil(256), tokens as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(Error::wrap)?;
        }
        Ok(transfer.as_ref().map_or(0, |t| t.sent))
    }

    #[allow(clippy::too_many_arguments)]
    fn readback(
        &self,
        xs: &Tensor,
        x: &CudaView<'_, f32>,
        buffers: &Buffers,
        shared: Option<&SharedBranch<'_>>,
        projected: Option<&mut super::q8::Buffers>,
        _k: usize,
        #[cfg(test)] mut observe: Option<ObserveRoute<'_>>,
    ) -> Result<Vec<f32>> {
        let dev = self.gpu.device.as_cuda_device()?;
        let missing = || Error::msg("qwen4 CUDA: missing expert result");
        let out = buffers
            .output
            .as_ref()
            .ok_or_else(missing)?
            .slice(..x.len());
        // Observe only after capture has ended and all device work was submitted.
        #[cfg(test)]
        if let Some(observe) = observe.as_deref_mut() {
            let tokens = xs.dim(0)?;
            let k = _k;
            let ids = buffers
                .ids
                .as_ref()
                .ok_or_else(missing)?
                .slice(..tokens * k);
            let weights = buffers
                .weights
                .as_ref()
                .ok_or_else(missing)?
                .slice(..tokens * k);
            let shape = (tokens, k);
            observe(
                "expert_ids",
                &Tensor::from_vec(dev.clone_dtoh(&ids)?, shape, &Device::Cpu)?,
            );
            observe(
                "weights",
                &Tensor::from_vec(dev.clone_dtoh(&weights)?, shape, &Device::Cpu)?,
            );
        }
        match (shared, projected) {
            (Some(shared), Some(projected)) => self.gpu.finish_joined(
                xs,
                &out,
                shared.scales,
                projected,
                #[cfg(test)]
                observe,
            ),
            (Some(shared), None) => self.gpu.joined_shared(
                shared.weights,
                xs,
                super::q8::Join {
                    input: x,
                    routed: &out,
                    scales: shared.scales,
                },
                #[cfg(test)]
                observe,
            ),
            (None, None) => dev.clone_dtoh(&out),
            (None, Some(_)) => bail!("qwen4 CUDA: missing shared branch"),
        }
    }
}
