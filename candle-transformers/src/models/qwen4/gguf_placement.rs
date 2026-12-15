//! Preflight for the pinned packed CUDA execution paths. No allocation
//! retry or model change is allowed once a placement has been selected.
use super::{memory, MemoryPlan};
use candle::Result;

// Keep room for other desktop users of the board. The scratch allowance
// includes allocator high-water retention, JIT work and the largest live
// activation batch. It is separate from the KV pages and packed weights.
const RESERVE: usize = 2 << 30;
const SCRATCH: usize = 3 << 30;

/// A preflight estimate for the requested context. CUDA free memory is
/// sampled after creating the device. This is not a VRAM reservation.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct CudaPlan {
    pub free_bytes: usize,
    pub reserve_bytes: usize,
    pub budget_bytes: usize,
    pub fixed_bytes: usize,
    pub cache_bytes: usize,
    pub scratch_bytes: usize,
    /// Whole layers whose expert weights are permanently resident.
    pub routed_layers: usize,
    pub streamed_layers: usize,
    /// One reusable device slot, separate from resident matrices.
    pub stream_bytes: usize,
    pub total_routed_layers: usize,
    pub routed_bytes: usize,
    pub estimated_bytes: usize,
}

impl CudaPlan {
    fn select(free: usize, cap: Option<usize>, plan: MemoryPlan, layers: &[usize]) -> Result<Self> {
        Self::allocate(free, cap, plan, layers, 0, 0)
    }
    fn allocate(
        free: usize,
        cap: Option<usize>,
        plan: MemoryPlan,
        layers: &[usize],
        grids: usize,
        slot: usize,
    ) -> Result<Self> {
        let budget = free.saturating_sub(RESERVE).min(cap.unwrap_or(usize::MAX));
        let cache = memory::sum(&[plan.committed_cache_bytes, plan.tentative_cache_bytes])?;
        let fixed = plan.fixed_weight_bytes;
        let scratch = SCRATCH.max(plan.peak_workspace_bytes);
        let base = memory::sum(&[cache, fixed, scratch, slot])?;
        let mut routed = grids;
        let mut count = 0;
        // Whole layers keep a single execution backend for every route
        // at that layer, including previously unseen experts.
        for &cost in layers {
            let next = memory::sum(&[routed, cost])?;
            if memory::sum(&[base, next])? > budget
                || memory::sum(&[fixed, next])? > super::super::gguf_hybrid::WEIGHT_LIMIT
            {
                break;
            }
            routed = next;
            count += 1;
        }
        let estimated = if memory::sum(&[base, grids])? <= budget
            && memory::sum(&[fixed, grids])? <= super::super::gguf_hybrid::WEIGHT_LIMIT
        {
            memory::sum(&[base, routed])?
        } else {
            0
        };
        Ok(Self {
            free_bytes: free,
            reserve_bytes: RESERVE,
            budget_bytes: budget,
            fixed_bytes: fixed,
            cache_bytes: cache,
            scratch_bytes: scratch,
            routed_layers: count,
            streamed_layers: if slot > 0 && estimated > 0 {
                layers.len() - count
            } else {
                0
            },
            stream_bytes: if estimated > 0 { slot } else { 0 },
            total_routed_layers: layers.len(),
            routed_bytes: if estimated > 0 { routed } else { 0 },
            estimated_bytes: estimated,
        })
    }

    pub fn uses_cuda(&self) -> bool {
        self.estimated_bytes != 0
    }
}

impl super::Model {
    /// Select CPU, shared offload, or as many whole GSQ-RCO routed layers
    /// as fit while keeping the requested context and KV precision.
    /// The optional limit caps the estimated usable device bytes.
    pub fn into_adaptive_cuda(
        self,
        device: &candle::Device,
        limit: Option<usize>,
    ) -> Result<(Self, CudaPlan)> {
        self.adaptive(device, limit, false)
    }

    /// For GSQ-RCO, compute nonresident routed projections on CUDA using
    /// a shared transfer slot when the full bank cannot be placed.
    pub fn into_streaming_cuda(
        self,
        device: &candle::Device,
        limit: Option<usize>,
    ) -> Result<(Self, CudaPlan)> {
        self.adaptive(device, limit, true)
    }

    fn adaptive(
        mut self,
        device: &candle::Device,
        limit: Option<usize>,
        stream: bool,
    ) -> Result<(Self, CudaPlan)> {
        let mut plan = self.cuda_plan(device, limit)?;
        if stream {
            self.check_resident_limits()?;
            if plan.uses_cuda() && plan.routed_layers < plan.total_routed_layers {
                let (banks, grids, slot) = self.prefix.stream_costs()?;
                plan =
                    CudaPlan::allocate(plan.free_bytes, limit, self.memory, &banks, grids, slot)?;
            }
        }
        if !plan.uses_cuda() {
            return Ok((self, plan));
        }
        let layers = (plan.total_routed_layers != 0).then_some(plan.routed_layers);
        Ok((self.place_cuda(device, layers, plan.stream_bytes)?, plan))
    }

    pub(super) fn cuda_plan(
        &mut self,
        device: &candle::Device,
        limit: Option<usize>,
    ) -> Result<CudaPlan> {
        use candle::{bail, Error};
        if self.ternary_identity.is_some()
            || self.expert_cache.is_some()
            || !matches!(self.head.output, super::Projection::Gguf(_))
        {
            bail!("qwen4 CUDA: adaptive placement requires an unplaced base GGUF without an expert cache")
        }
        let stream = device.as_cuda_device()?.cuda_stream();
        let (free, _) = stream.context().mem_get_info().map_err(Error::wrap)?;
        let cost = if self.prefix.retained_parts().is_gsq_rco() {
            self.check_resident_limits()?;
            self.prefix.routed_costs()?
        } else {
            Vec::new()
        };
        CudaPlan::select(free, limit, self.memory, &cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(bytes: usize) -> MemoryPlan {
        MemoryPlan {
            fixed_weight_bytes: 100,
            committed_cache_bytes: bytes,
            tentative_cache_bytes: 12,
            peak_workspace_bytes: 11,
            required_bytes: 0,
            max_chunk_tokens: 64,
        }
    }
    #[test]
    fn streamed_plan_charges_the_slot_and_all_grids_once() -> Result<()> {
        let base = RESERVE + SCRATCH + 100 + 20 + 12;
        let stream =
            |extra, cap| CudaPlan::allocate(base + extra, cap, memory(20), &[40, 31, 52], 5, 20);
        let reject = stream(24, None)?;
        assert!(!reject.uses_cuda());
        assert_eq!(
            (
                reject.streamed_layers,
                reject.stream_bytes,
                reject.routed_bytes
            ),
            (0, 0, 0)
        );
        let all = stream(25, None)?;
        assert_eq!(
            (
                all.routed_layers,
                all.streamed_layers,
                all.stream_bytes,
                all.routed_bytes
            ),
            (0, 3, 20, 5)
        );
        let two = stream(96, None)?;
        assert_eq!(two.estimated_bytes, two.budget_bytes);
        assert_eq!(
            (two.routed_layers, two.streamed_layers, two.routed_bytes),
            (2, 1, 76)
        );
        assert_eq!(stream(96, Some(two.budget_bytes - 1))?.routed_layers, 1);
        assert!(CudaPlan::allocate(base, None, memory(20), &[40], 5, usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn free_memory_reserve_context_and_limit_bound_whole_layers() -> Result<()> {
        let base = RESERVE + SCRATCH + 100 + 20 + 12;
        let place = |free, cap, c| CudaPlan::select(free, cap, memory(c), &[40, 31, 52]);
        for free in [0, RESERVE - 1, base - 1] {
            assert!(!place(free, None, 20)?.uses_cuda());
        }
        let zero = place(base, None, 20)?;
        assert!(zero.uses_cuda());
        assert_eq!(zero.routed_layers, 0);
        assert_eq!(place(base + 70, None, 20)?.routed_layers, 1);
        let two = place(base + 71, None, 20)?;
        assert_eq!((two.routed_layers, two.routed_bytes), (2, 71));
        assert_eq!(two.estimated_bytes, two.budget_bytes);
        assert_eq!(place(base + 71, None, 21)?.routed_layers, 1);
        assert_eq!(place(base + 123, None, 20)?.routed_layers, 3);
        assert_eq!(
            place(base + 123, Some(base - RESERVE + 71), 20)?.routed_layers,
            2
        );
        assert!(!place(base + 123, Some(1), 20)?.uses_cuda());
        assert!(place(base, None, usize::MAX).is_err());
        assert!(CudaPlan::select(usize::MAX, None, memory(0), &[usize::MAX]).is_err());
        Ok(())
    }
}
