//! Session-local cache of validated packed Q4_K experts. One visit per
//! distinct expert per chunk. The caller commits the staged cache with the KV state.

use super::Expert;
use candle::{bail, Error, Result};
use std::cmp::Reverse;
use std::collections::BTreeMap;

pub(crate) const BUDGET: usize = 1 << 30;
// Reserve space for the ranking table and map, then charge each entry for
// three packed tensor descriptors, reference counts and allocator bookkeeping.
const LAYER_OVERHEAD: usize = 32 << 10;
const ENTRY_OVERHEAD: usize = 16 << 10;

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    blocks: usize,
    experts: usize,
    slots: usize,
    bytes: usize,
}

impl Plan {
    pub(crate) fn new(blocks: usize, experts: usize, bytes: usize) -> Result<Self> {
        let invalid = || Error::msg("qwen4 expert cache: geometry exceeds the 1 GiB budget");
        let table = experts.checked_mul(size_of::<Rank>()).ok_or_else(invalid)?;
        let share = BUDGET
            .checked_div(blocks)
            .and_then(|n| n.checked_sub(LAYER_OVERHEAD))
            .and_then(|n| n.checked_sub(table))
            .ok_or_else(invalid)?;
        let slots = experts.min(share / bytes.checked_add(ENTRY_OVERHEAD).ok_or_else(invalid)?);
        if slots == 0 || bytes == 0 {
            return Err(invalid());
        }
        Ok(Self {
            blocks,
            experts,
            slots,
            bytes,
        })
    }

    pub(crate) fn start(self) -> Vec<LayerCache> {
        (0..self.blocks)
            .map(|_| LayerCache {
                plan: self,
                ranks: vec![Rank::default(); self.experts],
                entries: BTreeMap::new(),
                tick: 0,
                stats: ExpertCacheStats::default(),
            })
            .collect()
    }
}

/// Cumulative counts for successful forwards since session start or reset.
/// Each request covers a unique layer/expert pair in a single chunk.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_bytes: usize,
    pub hit_bytes: u64,
}

impl ExpertCacheStats {
    pub(crate) fn total(layers: &[LayerCache]) -> Self {
        let mut total = Self::default();
        for layer in layers {
            total.hits += layer.stats.hits;
            total.misses += layer.stats.misses;
            total.evictions += layer.stats.evictions;
            total.resident_bytes += layer.stats.resident_bytes;
            total.hit_bytes += layer.stats.hit_bytes;
        }
        total
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Rank {
    visits: u64,
    last: u64,
}

#[cfg(test)]
#[derive(PartialEq)]
pub(crate) struct Snapshot {
    ranks: Vec<Rank>,
    ids: Vec<u32>,
    tick: u64,
    stats: ExpertCacheStats,
}

#[derive(Clone)]
pub(crate) struct LayerCache {
    plan: Plan,
    ranks: Vec<Rank>,
    entries: BTreeMap<u32, Expert>,
    tick: u64,
    stats: ExpertCacheStats,
}

impl LayerCache {
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            ranks: self.ranks.clone(),
            ids: self.entries.keys().copied().collect(),
            tick: self.tick,
            stats: self.stats,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.entries.clear();
        self.ranks.fill(Rank::default());
        self.tick = 0;
        self.stats = ExpertCacheStats::default();
    }

    pub(super) fn get(&self, id: u32) -> Option<&Expert> {
        self.entries.get(&id)
    }

    pub(super) fn update(&mut self, selected: &BTreeMap<u32, Expert>, bytes: usize) -> Result<()> {
        if bytes != self.plan.bytes {
            bail!("qwen4 expert cache: unexpected packed size")
        }
        // The authenticated context bounds all counters. Count a chunk's hits
        // before any admission, even when that chunk exceeds the layer share.
        self.tick += 1;
        for &id in selected.keys() {
            let rank = self
                .ranks
                .get_mut(id as usize)
                .ok_or_else(|| Error::msg("qwen4 expert cache: ID outside the bank"))?;
            rank.visits += 1;
            rank.last = self.tick;
            if self.entries.contains_key(&id) {
                self.stats.hits += 1;
                self.stats.hit_bytes += bytes as u64;
            } else {
                self.stats.misses += 1;
            }
        }
        let mut candidates: Vec<_> = self
            .entries
            .keys()
            .chain(selected.keys())
            .copied()
            .collect();
        candidates.sort_unstable_by_key(|&id| {
            let rank = self.ranks[id as usize];
            (Reverse(rank.visits), Reverse(rank.last), id)
        });
        candidates.dedup();
        candidates.truncate(self.plan.slots);
        let mut next = BTreeMap::new();
        for id in candidates {
            // Cloning the packed projection shares its immutable Arc<QTensor>.
            let expert = selected
                .get(&id)
                .or_else(|| self.entries.get(&id))
                .ok_or_else(|| Error::msg("qwen4 expert cache: missing candidate"))?;
            next.insert(id, expert.clone());
        }
        self.stats.evictions += self
            .entries
            .keys()
            .filter(|key| !next.contains_key(key))
            .count() as u64;
        self.stats.resident_bytes = next.len() * bytes;
        self.entries = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{GgmlDType, Projection, QTensor};
    use super::*;
    use candle::{DType, Device, Tensor};

    #[test]
    fn budget_covers_weights_and_bookkeeping() -> Result<()> {
        let bytes = 3 * 2048 * 512 / 256 * 144;
        let plan = Plan::new(40, 256, bytes)?;
        assert_eq!(plan.slots, 15);
        let per_layer =
            plan.slots * (bytes + ENTRY_OVERHEAD) + LAYER_OVERHEAD + 256 * size_of::<Rank>();
        assert!(per_layer * plan.blocks <= BUDGET);
        assert!((per_layer + bytes) * plan.blocks > BUDGET);
        for (layers, experts, size) in [
            (0, 2, 1),
            (1, 0, 1),
            (1, usize::MAX, 1),
            (40, 256, BUDGET),
            (1, 1, usize::MAX),
        ] {
            assert!(Plan::new(layers, experts, size).is_err());
        }
        Ok(())
    }

    #[test]
    fn frequency_then_recency_then_id_and_transactional_reset() -> Result<()> {
        let tensor = Tensor::ones((1, 256), DType::F32, &Device::Cpu)?;
        let packed = Projection::gguf(QTensor::quantize(&tensor, GgmlDType::Q4K)?);
        let expert = Expert {
            gate: packed.clone(),
            up: packed.clone(),
            down: packed,
            activate: super::super::gguf_silu,
        };
        let select = |ids: &[u32]| ids.iter().map(|&id| (id, expert.clone())).collect();
        let mut plan = Plan::new(2, 8, 432)?;
        plan.slots = 2;
        let mut cache = plan.start();
        let empty = cache[0].snapshot();
        cache[0].update(&select(&[1, 2, 3]), 432)?;
        assert_eq!(cache[0].snapshot().ids, [1, 2]);
        assert!(cache[1].get(1).is_none());
        cache[0].update(&select(&[2]), 432)?;
        let prior = cache[0].snapshot();
        let mut next = cache.clone();
        next[0].update(&select(&[4, 5]), 432)?;
        assert_eq!(next[0].snapshot().ids, [2, 4]);
        assert_eq!(next[0].stats.evictions, 1);
        assert_eq!(next[0].stats.hits, 1);
        assert_eq!(next[0].stats.misses, 5);
        assert_eq!(next[0].stats.resident_bytes, 864);
        assert!(cache[0].snapshot() == prior);
        assert!(next[0].update(&select(&[8]), 432).is_err());
        assert!(next[0].update(&select(&[1]), 433).is_err());
        cache[0].reset();
        assert!(cache[0].snapshot() == empty);
        Ok(())
    }
}
