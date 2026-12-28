//! Authenticated Qwen4-Exp GGUF text generation on CPU or hybrid CUDA.

#[cfg(feature = "cuda")]
pub use super::gguf_hybrid::{CudaStats, ExpertGraphStats, ResidentOptions};

#[cfg(all(test, windows))]
use super::model::serial::generate_greedy;
#[path = "gguf_generation.rs"]
mod generation;
pub use generation::{OutputProjectionStats, PromptCacheStats};

#[cfg(feature = "cuda")]
#[path = "gguf_placement.rs"]
mod placement;
#[cfg(feature = "cuda")]
pub use placement::CudaPlan;

pub use super::attention::paged::KvStorage;
use super::gguf_moe::cache;
pub use super::gguf_moe::cache::ExpertCacheStats;
pub use super::gguf_ternary::Ptq1ExpertProfile;
use super::{
    bf16_projection::Projection,
    gguf_gsq_rco, gguf_ple_rows, gguf_ple_weights,
    gguf_prefix::{self, memory, MemoryLimits, MemoryPlan, PartPin, Prefix},
    gguf_split, gguf_ternary,
    gguf_weight::Location,
    layer_math::{GatedResidual, Geometry, GroupedRmsNorm},
    model::{require_finite, serial::Generation},
    ngram,
};
use candle::quantized::{gguf_file::Value, GgmlDType};
use candle::{bail, DType, Error, Result, Tensor};
use std::path::Path;

/// Maximum GSQ-RCO context for exact, paged CUDA attention, including generation.
pub const MAX_RESIDENT_CONTEXT: usize = 131_072;
/// Only the explicitly selected Q8_0 storage profile admits longer inputs.
pub const MAX_Q8_CONTEXT: usize = 262_144;
/// Upper bound on rows in one resident CUDA prefill. KV pages stay at 64.
pub const MAX_CUDA_PREFILL: usize = 1024;
/// Beyond 64K an F16 cache changed the cited source after exact reset.
pub const MAX_F16_CONTEXT: usize = 65_536;

/// Layer, expert ID and packed payload SHA-256 for the admitted PTQ1_0 sidecar.
pub const PTQ1_EXPERT_IDENTITY: (usize, u32, &str) = (
    gguf_ternary::LAYER,
    gguf_ternary::EXPERT,
    gguf_ternary::SHA256,
);

// ggml-org/Qwen4-35B-A3B-GGUF at 06c1bf24df22f0045948928730f4ac8169a81f30.
const RELEASED_PARTS: [(&str, u64, &str); 3] = [
    (
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        10_948_032,
        "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
    ),
    (
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        27_989_660_224,
        "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
    ),
    (
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        4_897_230_240,
        "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
    ),
];

#[derive(Clone, Copy)]
pub struct Limits {
    pub max_tokens: usize,
    pub max_chunk_tokens: usize,
    pub max_bytes: usize,
}

impl Limits {
    pub fn validate_generation(&self, prompt_tokens: usize, max_new_tokens: usize) -> Result<()> {
        if prompt_tokens == 0 || max_new_tokens == 0 {
            bail!("qwen4 GGUF generation: prompt and generation budget must be nonempty")
        }
        if !prompt_tokens
            .checked_add(max_new_tokens)
            .is_some_and(|n| n <= self.max_tokens)
        {
            bail!("qwen4 GGUF generation: prompt ({prompt_tokens}) plus requested tokens ({max_new_tokens}) exceed the {}-token context", self.max_tokens)
        }
        Ok(())
    }
}

fn checkpoint_memory(mut plan: MemoryPlan, limits: Limits) -> Result<MemoryPlan> {
    // All sealed pages are shared. The checkpoint retains at most
    // one additional set of GDN, PLE and pooled indexer states,
    // a page directory and a copy of the exact prefix token IDs.
    let tokens = memory::product(&[limits.max_tokens, size_of::<u32>()])?;
    let extra = memory::sum(&[plan.tentative_cache_bytes, tokens])?;
    let required = memory::sum(&[plan.required_bytes, extra])?;
    if required > limits.max_bytes {
        bail!("qwen4 prompt cache: requires {required} bytes including the checkpoint")
    }
    plan.committed_cache_bytes = memory::sum(&[plan.committed_cache_bytes, extra])?;
    plan.required_bytes = required;
    Ok(plan)
}

pub struct Model {
    reuse_prompt: bool,
    expert_cache: Option<Vec<cache::Plan>>,
    prefix: Prefix,
    head: Head,
    limits: Limits,
    memory: MemoryPlan,
    startup_read_bytes: Option<u64>,
    ternary_identity: Option<(usize, u32, &'static str)>,
}

impl Model {
    /// Move shared experts, the vocabulary projection and PLE hash/convolution
    /// to CUDA. Routed experts and session caches remain on the CPU.
    #[cfg(feature = "cuda")]
    pub fn into_hybrid_cuda(self, device: &candle::Device) -> Result<Self> {
        self.place_cuda(device, None, 0)
    }

    /// Keep the authenticated GSQ-RCO routed experts packed on CUDA in
    /// addition to the hybrid projections. Recurrent state stays on CUDA and
    /// sealed KV pages retain only their device copy on the model's stream.
    #[cfg(feature = "cuda")]
    pub fn into_resident_cuda(self, device: &candle::Device) -> Result<Self> {
        self.into_resident_cuda_with(device, ResidentOptions::default())
    }

    fn placement_capacity(&mut self) -> usize {
        match self.prefix.retained_parts().kv_storage {
            KvStorage::Q8_0 => MAX_Q8_CONTEXT,
            KvStorage::F16 => MAX_F16_CONTEXT,
            KvStorage::F32 => MAX_RESIDENT_CONTEXT,
        }
    }

    #[cfg(feature = "cuda")]
    fn check_resident_limits(&mut self) -> Result<()> {
        let capacity = self.placement_capacity();
        // The startup byte limit includes directory alignment padding. Identify
        // the model by the verified slot binding on the retained file handles.
        if !self.prefix.retained_parts().is_gsq_rco()
            || self.ternary_identity.is_some()
            || self.limits.max_chunk_tokens > MAX_CUDA_PREFILL
            || self.limits.max_tokens > capacity
        {
            bail!("qwen4 CUDA: resident experts require base GSQ-RCO, up to {capacity} positions and chunks of at most {MAX_CUDA_PREFILL}")
        }
        Ok(())
    }

    /// Experimental full-residency GSQ-RCO with the residual pre-gate on CUDA.
    #[cfg(feature = "cuda")]
    pub fn into_fused_resident_cuda(self, device: &candle::Device) -> Result<Self> {
        self.into_resident_cuda_with(
            device,
            ResidentOptions {
                fused_residual: true,
                ..Default::default()
            },
        )
    }

    /// Select experimental operations without changing adaptive or CPU placement.
    #[cfg(feature = "cuda")]
    pub fn into_resident_cuda_with(
        self,
        device: &candle::Device,
        options: ResidentOptions,
    ) -> Result<Self> {
        self.place_resident(device, options, false)
    }

    /// Opt into single-threaded CUDA graph replay for one-row joined experts.
    /// Wider batches use ordinary launches. A failed graph is never retried.
    #[cfg(feature = "cuda")]
    pub fn into_resident_cuda_with_expert_graph(
        self,
        device: &candle::Device,
        options: ResidentOptions,
    ) -> Result<Self> {
        self.place_resident(device, options, true)
    }

    #[cfg(feature = "cuda")]
    fn place_resident(
        mut self,
        device: &candle::Device,
        options: ResidentOptions,
        graph: bool,
    ) -> Result<Self> {
        self.check_resident_limits()?;
        if graph
            && (self.limits.max_tokens > 6144
                || self.prefix.retained_parts().kv_storage != KvStorage::F32)
        {
            bail!("qwen4 CUDA: expert graph requires F32 KV and at most 6144 positions")
        }
        if options.fused_residual && self.limits.max_tokens > 6144 {
            bail!("qwen4 CUDA: fused residual requires at most 6144 positions")
        }
        let layers = self.prefix.routed_costs()?.len();
        if self.limits.max_tokens > 6144
            || self.limits.max_chunk_tokens > super::attention::paged::ROWS
        {
            let plan = self.cuda_plan(device, None)?;
            if !plan.uses_cuda() || plan.routed_layers != layers {
                bail!("qwen4 CUDA: full residency exceeds available VRAM at this context. Use adaptive placement or reduce the context")
            }
        }
        self.place_with_options(device, Some(layers), 0, options, graph)
    }

    #[cfg(feature = "cuda")]
    fn place_cuda(
        self,
        device: &candle::Device,
        resident: Option<usize>,
        slot: usize,
    ) -> Result<Self> {
        self.place_with_options(device, resident, slot, ResidentOptions::default(), false)
    }

    #[cfg(feature = "cuda")]
    fn place_with_options(
        mut self,
        device: &candle::Device,
        resident: Option<usize>,
        slot: usize,
        options: ResidentOptions,
        graph: bool,
    ) -> Result<Self> {
        if self.expert_cache.is_some() {
            bail!("qwen4 expert cache: only supported on CPU")
        }
        if self.ternary_identity.is_some() || self.limits.max_chunk_tokens > u16::MAX as usize {
            bail!("qwen4 CUDA: requires a base GGUF profile and chunks of at most 65535 tokens")
        }
        let mut gpu = super::gguf_hybrid::Hybrid::with_options(device, options)?;
        if graph {
            super::gguf_hybrid::Hybrid::enable_expert_graph(&mut gpu)?;
        }
        self.prefix.offload(&gpu)?;
        gpu.upload(&mut self.head.output, true)?;
        if let Some(layers) = resident {
            self.prefix.offload_routed(&gpu, layers, slot)?;
        }
        Ok(self)
    }

    /// Load the pinned Q4_K_M text split with the decoder and final head under one budget.
    pub fn open_released(directory: &Path, limits: Limits) -> Result<Self> {
        Self::open_q4(directory, limits, false)
    }

    /// Open the authenticated Q4_K_M CPU split with a 1 GiB session-local
    /// routed expert cache. Reset drops every resident expert and its rank.
    pub fn open_released_cached(directory: &Path, limits: Limits) -> Result<Self> {
        Self::open_q4(directory, limits, true)
    }

    fn open_q4(directory: &Path, limits: Limits, cache: bool) -> Result<Self> {
        Self::check_limits(limits)?;
        let pins = released_pins(directory)?;
        let (parts, table) = gguf_split::open_authenticated(&pins)?;
        Self::open_split(parts, table, limits, None, None, cache)
    }

    /// Authenticate the pinned GSQ-RCO and BF16 PLE pair and load its 40 CPU text blocks.
    /// The MTP spans are verified during admission and are excluded from text execution.
    pub fn open_gsq_rco(directory: &Path, limits: Limits) -> Result<Self> {
        Self::open_gsq_rco_with_kv(directory, limits, KvStorage::F32, false)
    }

    /// Open the authenticated GSQ-RCO CPU pair with a 512 MiB session-local
    /// packed routed-expert cache. Reset drops every resident expert and rank.
    pub fn open_gsq_rco_cached(directory: &Path, limits: Limits) -> Result<Self> {
        Self::open_gsq_rco_with_kv(directory, limits, KvStorage::F32, true)
    }

    /// Select storage before allocating any attention state or placing CUDA layers.
    /// F16 and Q8_0 change logits and can change answers. The optional expert cache is CPU-only.
    pub fn open_gsq_rco_with_kv(
        directory: &Path,
        limits: Limits,
        storage: KvStorage,
        cache_experts: bool,
    ) -> Result<Self> {
        if storage == KvStorage::Q8_0
            && !(super::attention::paged::ROWS + 1..=MAX_Q8_CONTEXT).contains(&limits.max_tokens)
        {
            bail!("qwen4 Q8_0 KV requires GSQ-RCO with 65 to {MAX_Q8_CONTEXT} positions")
        }
        if storage == KvStorage::F16
            && !(super::attention::paged::ROWS + 1..=MAX_F16_CONTEXT).contains(&limits.max_tokens)
        {
            bail!("qwen4 F16 KV requires GSQ-RCO with 65 to {MAX_F16_CONTEXT} positions. Use F32 for larger contexts.")
        }
        if cache_experts && limits.max_bytes <= 2 * cache::GSQ_RCO_BUDGET {
            bail!(
                "qwen4 expert cache: insufficient memory for GSQ-RCO committed and staged experts"
            )
        }
        Self::open_gsq_rco_profile(directory, limits, None, cache_experts, storage)
    }

    /// Load the exact GSQ-RCO parent with the authenticated layer-39 expert-90
    /// PTQ1_0 down replacement. The sidecar is kept in packed CPU storage.
    pub fn open_gsq_rco_with_ternary_expert(
        directory: &Path,
        sidecar: &Path,
        limits: Limits,
    ) -> Result<Self> {
        Self::open_gsq_rco_with_ternary_expert_profile(
            directory,
            sidecar,
            limits,
            Ptq1ExpertProfile::Expert90,
        )
    }

    /// Load the pinned GSQ-RCO parent with the explicitly selected packed CPU sidecar.
    pub fn open_gsq_rco_with_ternary_expert_profile(
        directory: &Path,
        sidecar: &Path,
        limits: Limits,
        profile: Ptq1ExpertProfile,
    ) -> Result<Self> {
        let budget = limits
            .max_bytes
            .checked_sub(gguf_ternary::BYTES)
            .ok_or_else(|| {
                Error::msg("Qwen4 PTQ1_0 expert: memory budget cannot cover the resident sidecar")
            })?;
        let replacement = gguf_ternary::Replacement::read(sidecar, profile)?;
        let mut model = Self::open_gsq_rco_profile(
            directory,
            Limits {
                max_bytes: budget,
                ..limits
            },
            Some(replacement),
            false,
            KvStorage::F32,
        )?;
        model.memory.fixed_weight_bytes += gguf_ternary::BYTES;
        model.memory.required_bytes += gguf_ternary::BYTES;
        model.limits = limits;
        Ok(model)
    }

    fn open_gsq_rco_profile(
        directory: &Path,
        limits: Limits,
        replacement: Option<gguf_ternary::Replacement>,
        cached: bool,
        storage: KvStorage,
    ) -> Result<Self> {
        Self::check_limits(limits)?;
        let pins = gguf_gsq_rco::pins(directory)?;
        let (mut parts, table, startup) = gguf_split::open_bf16_authenticated(
            &pins,
            gguf_gsq_rco::FILE_BYTES,
            gguf_gsq_rco::STARTUP_BYTES,
        )?;
        let bindings = parts.bind_gsq_rco()?;
        parts.kv_storage = storage;
        let admitted = replacement
            .map(|replacement| {
                let identity = replacement.identity();
                replacement
                    .bind_parent(&mut parts)
                    .map(|weight| (identity, weight))
            })
            .transpose()?;
        let startup = startup
            + if admitted.is_some() {
                gguf_ternary::BYTES as u64 + gguf_ternary::PARENT_SLICE_BYTES
            } else {
                0
            };
        let mut model = Self::open_split(
            parts,
            Some(table),
            limits,
            Some(bindings),
            Some(startup),
            cached,
        )?;
        if let Some((identity, weight)) = admitted {
            model
                .prefix
                .install_ternary_down(identity.0, identity.1, weight)?;
            model.ternary_identity = Some(identity);
        }
        Ok(model)
    }

    fn check_limits(limits: Limits) -> Result<()> {
        if limits.max_chunk_tokens == 0 || limits.max_chunk_tokens > limits.max_tokens {
            bail!("qwen4 GGUF text: chunk limit must be positive and fit the sequence limit")
        }
        Ok(())
    }

    fn open_split(
        parts: gguf_split::Parts,
        table: Option<gguf_split::Table>,
        limits: Limits,
        bindings: Option<gguf_gsq_rco::Bindings>,
        startup_read_bytes: Option<u64>,
        cached: bool,
    ) -> Result<Self> {
        let spec = table
            .as_ref()
            .ok_or_else(|| Error::msg("qwen4 GGUF text: missing PLE table"))?;
        let mut plan = SplitPlan::locate(&parts, spec, limits, bindings.as_ref())?;
        let (expert_cache, cache_budget) = if cached {
            let (layers, budget) = plan.reserve_cache(limits.max_bytes, bindings.as_ref())?;
            (Some(layers), budget)
        } else {
            (None, 0)
        };
        let mut prefix = Prefix::from_budgeted_split(
            (parts, table),
            plan.decoder,
            plan.memory,
            plan.hash,
            plan.hash_limits,
            plan.rows,
            plan.ple,
        )?;
        let mut memory = plan.head.total_memory(
            prefix
                .memory_plan()
                .ok_or_else(|| Error::msg("qwen4 GGUF text: missing decoder admission"))?,
        )?;
        if cached {
            memory.committed_cache_bytes =
                memory::sum(&[memory.committed_cache_bytes, cache_budget])?;
            memory.tentative_cache_bytes =
                memory::sum(&[memory.tentative_cache_bytes, cache_budget])?;
            memory.required_bytes =
                memory::sum(&[memory.required_bytes, cache_budget, cache_budget])?;
        }
        let head = plan.head.load(prefix.retained_parts())?;
        Ok(Self {
            reuse_prompt: false,
            expert_cache,
            prefix,
            head,
            limits,
            memory,
            startup_read_bytes,
            ternary_identity: None,
        })
    }

    /// Reserve a single exact checkpoint for a trusted stream of related
    /// prompts. Only authenticated GSQ-RCO with complete KV pages qualifies.
    /// Enable this before selecting the CUDA placement.
    pub fn with_prompt_reuse(mut self) -> Result<Self> {
        if !self.prefix.retained_parts().is_gsq_rco()
            || self.ternary_identity.is_some()
            || self.expert_cache.is_some()
            || !matches!(self.head.output, Projection::Gguf(_))
            || self.limits.max_chunk_tokens != super::attention::paged::ROWS
            || self.limits.max_tokens <= 2 * super::attention::paged::ROWS
            || self.limits.max_tokens > self.placement_capacity()
        {
            bail!("qwen4 prompt cache: select base GSQ-RCO with 64-token chunks and room for 128 prompt tokens plus generation before placement, without a sidecar or expert cache")
        }
        if !self.reuse_prompt {
            self.memory = checkpoint_memory(self.memory, self.limits)?;
            self.reuse_prompt = true;
        }
        Ok(self)
    }

    pub fn memory_plan(&self) -> MemoryPlan {
        self.memory
    }

    /// Bytes read for full-file authentication and parsing the pinned GSQ-RCO directories.
    pub fn startup_read_bytes(&self) -> Option<u64> {
        self.startup_read_bytes
    }

    /// Layer, expert ID and payload digest of the sidecar actually admitted.
    pub fn ternary_expert_identity(&self) -> Option<(usize, u32, &'static str)> {
        self.ternary_identity
    }

    pub fn start(&mut self) -> Result<Session<'_>> {
        #[cfg(feature = "cuda")]
        if let Projection::Cuda(_, gpu, _) = &self.head.output {
            gpu.start_graph_session()?;
        }
        Ok(Session {
            prompt_stats: self.reuse_prompt.then(PromptCacheStats::default),
            checkpoint: None,
            decoder: self.prefix.start_with_cache(self.expert_cache.as_deref())?,
            head: &self.head,
            projections: OutputProjectionStats::default(),
            limits: self.limits,
        })
    }
}

struct SplitPlan {
    expert_count: usize,
    bytes_per_expert: usize,
    head: HeadPlan,
    decoder: gguf_prefix::Limits,
    memory: MemoryLimits,
    hash: ngram::Config,
    hash_limits: ngram::Limits,
    rows: gguf_ple_rows::Spec,
    ple: gguf_ple_weights::LayerSpec,
}

impl SplitPlan {
    fn reserve_cache(
        &mut self,
        ceiling: usize,
        bindings: Option<&gguf_gsq_rco::Bindings>,
    ) -> Result<(Vec<cache::Plan>, usize)> {
        let (layers, budget) = match bindings {
            Some(bindings) => (
                cache::Plan::for_layers(
                    self.expert_count,
                    bindings.layer_expert_bytes.into_iter(),
                    cache::GSQ_RCO_BUDGET,
                )?,
                cache::GSQ_RCO_BUDGET,
            ),
            None => (
                cache::Plan::for_layers(
                    self.expert_count,
                    std::iter::repeat_n(self.bytes_per_expert, self.memory.blocks),
                    cache::Q4_BUDGET,
                )?,
                cache::Q4_BUDGET,
            ),
        };
        // Loading the packed head finishes before any session starts. Reserve
        // the larger of that startup scratch and the worst-case forward where
        // every resident expert is replaced and both generations coexist.
        let head = &mut self.head;
        let copies = memory::product(&[2, budget])?;
        let workspace = head
            .workspace_bytes
            .max(memory::sum(&[head.forward_workspace, copies])?);
        self.memory.max_bytes = ceiling
            .checked_sub(memory::sum(&[head.fixed_bytes, workspace])?)
            .ok_or_else(|| {
                Error::msg("qwen4 expert cache: insufficient memory for head and staged experts")
            })?;
        head.workspace_bytes = workspace - copies;
        Ok((layers, budget))
    }

    fn locate(
        parts: &gguf_split::Parts,
        table: &gguf_split::Table,
        limits: Limits,
        bindings: Option<&gguf_gsq_rco::Bindings>,
    ) -> Result<Self> {
        let metadata = &parts[0].1;
        let dim = |name| memory::dimension(metadata, name);
        let mut head = HeadPlan::locate(parts, limits.max_chunk_tokens)?;
        let ngram_size = dim("ple.ngram_size")?;
        let heads_per_ngram = dim("ple.heads_per_ngram")?;
        let row_width = dim("embedding_length_per_layer_input")?;
        let ngram_heads = memory::product(&[ngram_size - 1, heads_per_ngram])?;
        let entries = memory::product(&[ngram_heads, limits.max_chunk_tokens])?;
        let hash = ngram::Config {
            vocab_size: u32::try_from(head.vocab).map_err(Error::wrap)?,
            eos_token_id: super::tokenizer::PLE_HASH_EOS,
            ngram_size,
            heads_per_ngram,
            row_width,
            padded_rows: u64::try_from(table.rows).map_err(Error::wrap)?,
            shard_count: 1,
        };
        let hash_limits = ngram::Limits {
            max_ngram_size: ngram_size,
            max_heads: ngram_heads,
            max_shards: 1,
            max_row_width: row_width,
            max_chunk_tokens: limits.max_chunk_tokens,
            max_output_ids: entries,
        };
        let selected = memory::product(&[limits.max_chunk_tokens, dim("expert_used_count")?])?
            .min(dim("expert_count")?);
        let (blocks, bytes_per_expert) = match bindings {
            Some(bindings) => (bindings.blocks, bindings.largest_expert_bytes),
            None => {
                let q4 = GgmlDType::Q4K;
                let elements =
                    memory::product(&[head.geometry.hidden, dim("expert_feed_forward_length")?])?;
                if !elements.is_multiple_of(q4.block_size()) {
                    bail!("qwen4 GGUF text: expert projection is not Q4_K block aligned")
                }
                (
                    dim("block_count")?,
                    memory::product(&[3, elements / q4.block_size(), q4.type_size()])?,
                )
            }
        };
        let selected_expert_bytes = memory::product(&[selected, bytes_per_expert])?;
        if bindings.is_some() {
            // The packed output read finishes before a session can select
            // any expert bank. Its raw buffer can share that reservation.
            // Keep the full head forward scratch on top of the entire prefix.
            head.workspace_bytes = head
                .forward_workspace
                .max(head.workspace_bytes.saturating_sub(selected_expert_bytes));
        }
        let head_charge = memory::sum(&[head.fixed_bytes, head.workspace_bytes])?;
        let prefix_budget = limits.max_bytes.checked_sub(head_charge).ok_or_else(|| {
            Error::msg(format!("qwen4 GGUF text: the final head requires {head_charge} bytes within the {}-byte budget", limits.max_bytes))
        })?;
        let convolution_kernel = u32::try_from(dim("ple.conv_kernel")?).map_err(Error::wrap)?;
        Ok(Self {
            expert_count: dim("expert_count")?,
            bytes_per_expert,
            decoder: gguf_prefix::Limits {
                attention_weight_bytes: prefix_budget,
                fixed_expert_weight_bytes: prefix_budget,
                selected_expert_bytes,
                max_tokens: limits.max_tokens,
            },
            memory: MemoryLimits {
                blocks,
                max_chunk_tokens: limits.max_chunk_tokens,
                max_bytes: prefix_budget,
            },
            hash,
            hash_limits,
            rows: gguf_ple_rows::Spec {
                layer: 1,
                convolution_kernel,
                max_decoded_bytes: memory::product(&[entries, row_width, size_of::<f32>()])?,
            },
            ple: gguf_ple_weights::LayerSpec {
                streams: head.geometry.streams,
                hidden: head.geometry.hidden,
                epsilon: head.epsilon,
                max_weight_bytes: prefix_budget,
            },
            head,
        })
    }
}

pub struct Session<'a> {
    prompt_stats: Option<PromptCacheStats>,
    checkpoint: Option<(Vec<u32>, gguf_prefix::Checkpoint<'a>)>,
    decoder: gguf_prefix::State<'a>,
    head: &'a Head,
    projections: OutputProjectionStats,
    limits: Limits,
}

/// Routed expert payload requested by the decoder. The OS may serve these
/// reads from its file cache.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExpertReads {
    pub prefill_bytes: u64,
    pub decode_bytes: u64,
}

/// Completed routed expert work during the prefill and decode stages.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GenerationStats {
    pub expert_reads: ExpertReads,
    pub ternary_prefill_route_rows: usize,
    pub ternary_decode_route_rows: usize,
    pub ternary_prefill_dispatches: usize,
    pub ternary_decode_dispatches: usize,
}

impl Session<'_> {
    /// Successful routed-expert requests since the last reset, if enabled.
    pub fn expert_cache_stats(&self) -> Option<ExpertCacheStats> {
        self.decoder.expert_cache_stats()
    }

    /// Cumulative model dispatch counters, including warm replays.
    #[cfg(feature = "cuda")]
    pub fn cuda_stats(&self) -> Option<CudaStats> {
        match &self.head.output {
            Projection::Cuda(_, gpu, _) => Some(gpu.snapshot()),
            _ => None,
        }
    }

    /// Present only for explicit expert graph placement.
    #[cfg(feature = "cuda")]
    pub fn expert_graph_stats(&self) -> Option<ExpertGraphStats> {
        match &self.head.output {
            Projection::Cuda(_, gpu, _) => gpu
                .graph_stats
                .as_ref()
                .map(|s| *s.lock().unwrap_or_else(|e| e.into_inner())),
            _ => None,
        }
    }

    pub fn position(&self) -> usize {
        self.decoder.position()
    }

    /// Packed PTQ1_0 routed-down projections completed by the last successful chunk.
    pub fn ternary_expert_dispatches(&self) -> usize {
        self.decoder.ternary_activity().dispatches
    }

    /// Rows that selected the configured PTQ1_0 expert in the last successful chunk.
    pub fn ternary_expert_route_rows(&self) -> usize {
        self.decoder.ternary_activity().route_rows
    }

    /// Drop the active sequence and any retained prefix.
    pub fn reset(&mut self) -> Result<()> {
        self.reset_for_next_prompt()?;
        self.checkpoint = None;
        Ok(())
    }

    /// Clear the live sequence while keeping the opt-in checkpoint. The
    /// caller must still pass the entire next prompt, including the prefix.
    pub fn reset_for_next_prompt(&mut self) -> Result<()> {
        self.decoder.reset()?;
        self.projections = OutputProjectionStats::default();
        if let Some(stats) = &mut self.prompt_stats {
            *stats = PromptCacheStats::default();
        }
        Ok(())
    }

    /// Token counts for the last successful generation, if reuse is enabled.
    pub fn prompt_cache_stats(&self) -> Option<PromptCacheStats> {
        self.prompt_stats
    }

    /// Return full vocabulary rows, committing the caches after the head succeeds.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        // Direct, all-row forwards always start from the live state and
        // cannot pin a second unrelated KV history.
        self.checkpoint = None;
        self.forward_with_mix(tokens, |_| Ok(()))
    }

    fn forward_with_mix(
        &mut self,
        tokens: &[u32],
        observe: impl FnOnce(&Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.with_output(
            tokens,
            false,
            |_, _, _| {},
            |output, mixed, stats| {
                let logits = stats.project(output, mixed)?;
                observe(mixed)?;
                Ok(logits)
            },
        )
    }

    #[cfg(test)]
    fn forward_observed(
        &mut self,
        tokens: &[u32],
        observe_layer: impl FnMut(usize, &'static str, &Tensor),
        observe_head: impl FnOnce(&Tensor, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.with_output(tokens, true, observe_layer, |output, mixed, stats| {
            let logits = stats.project(output, mixed)?;
            observe_head(mixed, &logits)?;
            Ok(logits)
        })
    }

    fn with_output<T>(
        &mut self,
        tokens: &[u32],
        trace_attention: bool,
        observe_layer: impl FnMut(usize, &'static str, &Tensor),
        finish: impl FnOnce(&Projection, &Tensor, &mut OutputProjectionStats) -> Result<T>,
    ) -> Result<T> {
        let head = self.head;
        let mut stats = self.projections;
        let result =
            self.decoder
                .forward_through(tokens, trace_attention, observe_layer, |residual| {
                    let mixed = head.mixer.mix(&residual)?.mixed;
                    finish(&head.output, &mixed, &mut stats)
                })?;
        self.projections = stats;
        Ok(result)
    }
}

struct HeadPlan {
    tensors: [Location; 4],
    geometry: Geometry,
    epsilon: f64,
    vocab: usize,
    fixed_bytes: usize,
    workspace_bytes: usize,
    forward_workspace: usize,
}

struct Head {
    mixer: GatedResidual,
    output: Projection,
    vocab: usize,
}

impl HeadPlan {
    fn total_memory(&self, mut memory: MemoryPlan) -> Result<MemoryPlan> {
        memory.fixed_weight_bytes = memory::sum(&[memory.fixed_weight_bytes, self.fixed_bytes])?;
        memory.peak_workspace_bytes =
            memory::sum(&[memory.peak_workspace_bytes, self.workspace_bytes])?;
        memory.required_bytes = memory::sum(&[
            memory.required_bytes,
            self.fixed_bytes,
            self.workspace_bytes,
        ])?;
        Ok(memory)
    }

    fn locate(parts: &gguf_split::Parts, chunk: usize) -> Result<Self> {
        let directory = &parts[0].1;
        let dim = |name| memory::dimension(directory, name);
        let geometry = Geometry::new(
            dim("hyper_connection.count")?,
            dim("embedding_length")?,
            DType::F32,
        )?;
        let rank = dim("hyper_connection.low_rank")?;
        let vocab = match directory.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array(tokens)) if !tokens.is_empty() => tokens.len(),
            _ => bail!("qwen4 GGUF text: missing vocabulary"),
        };
        let epsilon = match directory
            .metadata
            .get("qwen4exp.attention.layer_norm_rms_epsilon")
        {
            Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => f64::from(*value),
            _ => bail!("qwen4 GGUF text: invalid RMS epsilon"),
        };
        let wide = geometry.channels;
        let locate = |name: &str, dtype, shape: &[usize]| {
            Location::find_for(parts, name.into(), dtype, shape)
        };
        let norm = locate("output_hc_norm.weight", GgmlDType::F32, &[wide])?;
        let down = locate("output_hc_down.weight", GgmlDType::BF16, &[rank, wide])?;
        let up = locate("output_hc_up.weight", GgmlDType::BF16, &[wide, rank])?;
        let output = locate("output.weight", GgmlDType::Q8_0, &[vocab, geometry.hidden])?;
        let fixed_bytes = memory::sum(&[norm.bytes(), down.bytes(), up.bytes(), output.bytes()])?;
        // One raw packed read during loading. At runtime account for mixer
        // intermediates, full output rows and finite-check/capture scratch.
        let mix = memory::product(&[chunk, 16, memory::sum(&[wide, rank])?, size_of::<f32>()])?;
        let decision = memory::product(&[chunk, 2, vocab, size_of::<f32>()])?;
        let forward_workspace = memory::sum(&[mix, decision])?;
        let workspace_bytes = fixed_bytes.max(forward_workspace);
        Ok(Self {
            tensors: [norm, down, up, output],
            geometry,
            epsilon,
            vocab,
            fixed_bytes,
            workspace_bytes,
            forward_workspace,
        })
    }

    fn load(self, parts: &mut gguf_split::Parts) -> Result<Head> {
        let [norm, down, up, output] = self.tensors;
        let mixer = GatedResidual::from_gguf_mix_only(
            GroupedRmsNorm::from_gguf_scale(self.geometry, norm.read_f32(parts)?, self.epsilon)?,
            Projection::GgufBf16(down.read_bf16(parts)?),
            Projection::GgufBf16(up.read_bf16(parts)?),
        );
        Ok(Head {
            mixer,
            output: output.read_projection(parts)?,
            vocab: self.vocab,
        })
    }
}

fn released_pins(directory: &Path) -> Result<Vec<PartPin>> {
    RELEASED_PARTS
        .into_iter()
        .map(|(file, bytes, digest)| {
            let mut sha256 = [0u8; 32];
            for (index, byte) in sha256.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16)
                    .map_err(Error::wrap)?;
            }
            Ok(PartPin {
                path: directory.join(file),
                bytes,
                sha256,
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "gguf_gsq_rco_tests.rs"]
mod gsq_rco_tests;

#[cfg(all(test, windows))]
#[path = "gguf_gsq_rco_parity.rs"]
mod gsq_rco_parity;

#[cfg(all(test, windows))]
#[path = "gguf_decode_route_probe.rs"]
mod decode_route_probe;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4::{gguf_prefix::tests::cache_bits, gguf_weight::read_attempts};
    use std::path::PathBuf;

    fn fixture_path(name: &str) -> Result<PathBuf> {
        std::env::var_os(name)
            .map(PathBuf::from)
            .ok_or_else(|| Error::msg(format!("set {name} to the pinned local input")))
    }

    fn read_rows(path: &Path, width: usize, rows: usize) -> Result<Vec<f32>> {
        let bytes = std::fs::read(path)?;
        assert_eq!(bytes.len(), rows * width * size_of::<f32>(), "{path:?}");
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    fn compare(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}");
        let mut differing = 0;
        let mut max_error = 0f32;
        let mut first = None;
        for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "{label} at {index}");
            if a.to_bits() != b.to_bits() {
                differing += 1;
                max_error = max_error.max((a - b).abs());
                first.get_or_insert((index, a, b));
            }
        }
        assert_eq!(differing, 0, "{label}: first={first:?} max_abs={max_error}");
    }

    #[test]
    #[ignore = "requires the pinned Q4_K_M split and ggml output-head rows"]
    fn released_gguf_text_matches_full_ggml_logits_and_rolls_back() -> Result<()> {
        const IDS: [u32; 6] = [17, 289, 248044, 23, 42, 248319];
        const SELECTED: [u32; 6] = [15, 14, 1076, 23, 220, 23];
        let root = fixture_path("QWEN4_GGUF_TEXT_REFERENCE")?;
        let asset = fixture_path("QWEN4_Q4KM_SPLIT")?;
        let limits = Limits {
            max_tokens: 7,
            max_chunk_tokens: 6,
            max_bytes: 5 * 1024 * 1024 * 1024,
        };
        let mut model = Model::open_released(&asset, limits)?;
        let plan = model.memory_plan();
        assert_eq!(plan.max_chunk_tokens, limits.max_chunk_tokens);
        assert!(plan.required_bytes <= limits.max_bytes);
        assert_eq!(
            plan.required_bytes,
            plan.fixed_weight_bytes
                + plan.committed_cache_bytes
                + plan.tentative_cache_bytes
                + plan.peak_workspace_bytes
        );
        eprintln!("GGUF text memory: {plan:?}");
        let mut session = model.start()?;
        for (schedule, chunks) in [
            ("one-shot", &[6][..]),
            ("5plus1", &[5, 1][..]),
            ("3plus2plus1", &[3, 2, 1][..]),
        ] {
            let mixed = read_rows(&root.join(format!("{schedule}-mixed.f32")), 2048, IDS.len())?;
            let logits = read_rows(
                &root.join(format!("{schedule}-logits.f32")),
                248320,
                IDS.len(),
            )?;
            session.reset()?;
            assert_eq!(session.position(), 0);
            let mut start = 0;
            for &chunk in chunks {
                let end = start + chunk;
                if schedule == "5plus1" && start == 5 {
                    let error = session
                        .forward_with_mix(&IDS[start..end], |_| {
                            Err(Error::msg("head witness refused"))
                        })
                        .unwrap_err();
                    assert!(error.to_string().contains("head witness refused"));
                    assert_eq!(session.position(), start);
                }
                let actual = session.forward_with_mix(&IDS[start..end], |mix| {
                    compare(
                        &mix.flatten_all()?.to_vec1::<f32>()?,
                        &mixed[start * 2048..end * 2048],
                        &format!("{schedule} {start}..{end} mix"),
                    );
                    Ok(())
                })?;
                assert_eq!(actual.dims(), &[chunk, 248320]);
                compare(
                    &actual.flatten_all()?.to_vec1::<f32>()?,
                    &logits[start * 248320..end * 248320],
                    &format!("{schedule} {start}..{end} logits"),
                );
                assert_eq!(actual.argmax(1)?.to_vec1::<u32>()?, SELECTED[start..end]);
                assert_eq!(session.position(), end);
                start = end;
            }
            let error = session.forward(&[17, 289]).unwrap_err();
            assert!(error.to_string().contains("context"));
            assert_eq!(session.position(), IDS.len());
            eprintln!("{schedule}: 6 exact mixed and vocabulary rows, ids={SELECTED:?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the authenticated Q4_K_M split and pinned ggml 6/30-token outputs"]
    fn released_gguf_text_matches_pinned_rows_and_routing_after_reset() -> Result<()> {
        const VOCAB: usize = 248_320;
        const LAYERS: usize = 40;
        const EXPERTS: usize = 8;
        let root = fixture_path("QWEN4_GGUF_PARITY_REFERENCE")?;
        let asset = fixture_path("QWEN4_Q4KM_SPLIT")?;
        let limits = Limits {
            max_tokens: 32,
            max_chunk_tokens: 5,
            max_bytes: 5 * 1024 * 1024 * 1024,
        };
        let mut model = Model::open_released(&asset, limits)?;
        assert!(model.memory_plan().required_bytes <= limits.max_bytes);
        let mut session = model.start()?;
        let empty = cache_bits(&session.decoder)?;
        let reads = read_attempts::snapshot();
        let err = session.forward(&[u32::MAX; 6]).unwrap_err();
        assert!(err.to_string().contains("chunk needs"), "{err}");
        assert_eq!(read_attempts::snapshot(), reads);
        assert!(cache_bits(&session.decoder)? == empty);
        for (name, count) in [("control", 6), ("decision", 30)] {
            let dir = root.join(format!("reference-{name}"));
            let ids = std::fs::read_to_string(dir.join(format!("{name}.ids")))?
                .split_whitespace()
                .map(|value| value.parse::<u32>().map_err(Error::wrap))
                .collect::<Result<Vec<_>>>()?;
            assert_eq!(ids.len(), count);
            let logits = read_rows(&dir.join(format!("{name}.f32")), VOCAB, count)?;
            let expert_ids = std::fs::read(dir.join("expert-ids.u32"))?;
            assert_eq!(expert_ids.len(), LAYERS * count * EXPERTS * 4);
            let weights = read_rows(&dir.join("expert-weights.f32"), EXPERTS, LAYERS * count)?;
            let mut first = None;
            for reset in [false, true] {
                session.reset()?;
                assert!(
                    cache_bits(&session.decoder)? == empty,
                    "{name}: reset state"
                );
                for (index, chunk) in ids.chunks(limits.max_chunk_tokens).enumerate() {
                    let start = index * limits.max_chunk_tokens;
                    let end = start + chunk.len();
                    let label = format!("{name} reset={reset} positions {start}..{end}");
                    if name == "control" && !reset && start == 5 {
                        let before = cache_bits(&session.decoder)?;
                        let reads = read_attempts::snapshot();
                        let mut last_decoder_layer = None;
                        let err = session
                            .forward_observed(
                                chunk,
                                |layer, stage, _| {
                                    if stage == "residual" {
                                        last_decoder_layer = Some(layer);
                                    }
                                },
                                |_, candidate| {
                                    compare(
                                        &candidate.flatten_all()?.to_vec1::<f32>()?,
                                        &logits[start * VOCAB..end * VOCAB],
                                        "terminal logits before refusal",
                                    );
                                    Err(Error::msg("terminal witness refused"))
                                },
                            )
                            .unwrap_err();
                        assert!(
                            err.to_string().contains("terminal witness refused"),
                            "{err}"
                        );
                        assert_eq!(last_decoder_layer, Some(LAYERS - 1));
                        assert!(read_attempts::snapshot()
                            .into_iter()
                            .zip(reads)
                            .all(|(after, before)| after > before));
                        assert!(cache_bits(&session.decoder)? == before);
                        eprintln!("terminal refusal preserved full session state");
                    }
                    let (mut routed, mut weighted) = ([false; LAYERS], [false; LAYERS]);
                    let actual = session.forward_observed(
                        chunk,
                        |layer, stage, value| {
                            if !matches!(stage, "expert_ids" | "weights") {
                                return;
                            }
                            assert_eq!(value.dims(), &[chunk.len(), EXPERTS]);
                            let first = (layer * count + start) * EXPERTS;
                            let last = (layer * count + end) * EXPERTS;
                            let flat = value.flatten_all().unwrap();
                            if stage == "expert_ids" {
                                assert!(!std::mem::replace(&mut routed[layer], true));
                                let ids = flat.to_vec1::<u32>().unwrap();
                                assert!(
                                    ids.into_iter()
                                        .flat_map(u32::to_le_bytes)
                                        .eq(expert_ids[first * 4..last * 4].iter().copied()),
                                    "{label}: layer {layer} ordered expert IDs"
                                );
                            } else {
                                assert!(!std::mem::replace(&mut weighted[layer], true));
                                compare(
                                    &flat.to_vec1::<f32>().unwrap(),
                                    &weights[first..last],
                                    &format!("{label}: layer {layer} expert weights"),
                                );
                            }
                        },
                        |_, _| Ok(()),
                    )?;
                    assert!(routed.into_iter().all(|seen| seen));
                    assert!(weighted.into_iter().all(|seen| seen));
                    compare(
                        &actual.flatten_all()?.to_vec1::<f32>()?,
                        &logits[start * VOCAB..end * VOCAB],
                        &label,
                    );
                    assert_eq!(session.position(), end);
                }
                let snapshot = cache_bits(&session.decoder)?;
                if name == "decision" {
                    let reads = read_attempts::snapshot();
                    let err = session.forward(&[u32::MAX; 3]).unwrap_err();
                    assert!(err.to_string().contains("context exceeds"), "{err}");
                    assert_eq!(read_attempts::snapshot(), reads);
                    assert!(cache_bits(&session.decoder)? == snapshot);
                }
                if let Some(before_reset) = &first {
                    assert!(snapshot == *before_reset, "{name}: final state after reset");
                } else {
                    first = Some(snapshot);
                }
                eprintln!(
                    "{name} reset={reset}: {count} exact logit rows and {count} x {LAYERS} routes"
                );
            }
        }
        Ok(())
    }
}
