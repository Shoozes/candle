//! Bounded dispatch of the released Qwen4-Exp GGUF experts.

use super::{
    bf16_projection::Projection,
    gguf_router,
    gguf_split::Parts,
    gguf_ternary,
    gguf_weight::{require_weight_budget, Location},
    layer_math::{gguf_silu, sigmoid, GatedResidual, Geometry, GroupedRmsNorm},
    moe::Router,
};
use candle::quantized::{gguf_file::Value, GgmlDType, QTensor};
use candle::{bail, DType, Error, Result, Tensor};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[path = "gguf_expert_cache.rs"]
pub(super) mod cache;

#[cfg(test)]
#[path = "gguf_ternary_row_tests.rs"]
mod ternary_row_tests;

#[cfg(test)]
pub(super) mod profile {
    use super::super::gguf_weight::read_attempts;
    use sha2::{Digest, Sha256};
    use std::cell::RefCell;
    use std::time::{Duration, Instant};

    #[derive(serde::Serialize)]
    pub struct Sample {
        pub layer: usize,
        pub selected: Vec<u32>,
        pub bytes: usize,
        pub io_ns: u128,
        pub load_ns: u128,
        pub compute_ns: u128,
    }

    #[derive(Default)]
    struct Trace {
        routes: Sha256,
        samples: Vec<Sample>,
    }

    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    pub fn capture<T>(
        run: impl FnOnce() -> candle::Result<T>,
    ) -> candle::Result<(T, Vec<Sample>, String)> {
        assert!(TRACE.replace(Some(Trace::default())).is_none());
        let result = run();
        read_attempts::finish();
        let trace = TRACE.take().expect("active expert profile");
        Ok((
            result?,
            trace.samples,
            format!("{:x}", trace.routes.finalize()),
        ))
    }

    pub fn begin(ids: &[Vec<u32>], weights: &[Vec<f32>]) -> Option<Instant> {
        TRACE.with_borrow_mut(|trace| {
            let trace = trace.as_mut()?;
            for id in ids.iter().flatten() {
                trace.routes.update(id.to_le_bytes());
            }
            for weight in weights.iter().flatten() {
                trace.routes.update(weight.to_le_bytes());
            }
            read_attempts::start();
            Some(Instant::now())
        })
    }

    pub fn record(
        layer: usize,
        selected: Vec<u32>,
        misses: usize,
        bytes: usize,
        load: Duration,
        compute: Duration,
    ) {
        let payload = read_attempts::finish().expect("active expert reads");
        assert_eq!(payload.bytes, bytes);
        assert_eq!(payload.matrices, misses * 3);
        assert!(payload.io <= load);
        TRACE.with_borrow_mut(|trace| {
            trace.as_mut().unwrap().samples.push(Sample {
                layer,
                selected,
                bytes,
                io_ns: payload.io.as_nanos(),
                load_ns: load.as_nanos(),
                compute_ns: compute.as_nanos(),
            });
        });
    }
}

pub(super) struct Layer {
    #[cfg(test)]
    index: usize,
    mix: GatedResidual,
    router: Router,
    gate: Location,
    up: Location,
    down: Location,
    #[cfg(feature = "cuda")]
    resident: Option<super::gguf_hybrid::routed::Experts>,
    ternary_down: Option<(u32, Arc<QTensor>)>,
    shared: Expert,
    shared_router: Vec<f32>,
    max_expert_bytes: usize,
    bytes_per_expert: usize,
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned GGUF and recorded per-expert ggml rows"]
fn released_gguf_routed_expert_boundaries() -> Result<()> {
    use super::{gguf_ple_rows::tests::released_inputs, gguf_split};
    use candle::Device;
    use std::{io::Write, path::PathBuf};

    let source = std::env::var_os("QWEN4_GGUF_ROUTED_REFERENCE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_ROUTED_REFERENCE is missing"))?;
    let captured = std::env::var_os("QWEN4_GGUF_ROUTED_CAPTURE")
        .map(PathBuf::from)
        .ok_or_else(|| Error::msg("QWEN4_GGUF_ROUTED_CAPTURE is missing"))?;
    let (paths, _, _) = released_inputs()?;
    let (mut parts, _) = gguf_split::open(&paths)?;
    let layer = Layer::open(&mut parts, 0, 16 * 1024 * 1024, 48 * 1_769_472)?;
    let read = |stage: &str, rows: usize, width: usize| -> Result<Tensor> {
        let bytes = std::fs::read(source.join(format!("{stage}.f32")))?;
        assert_eq!(bytes.len(), rows * width * size_of::<f32>(), "{stage}");
        Tensor::from_raw_buffer(&bytes, DType::F32, &[rows, width], &Device::Cpu)
    };
    let input = read("ffn_input", 6, 2048)?;
    let route = layer.router.forward_gguf(&input)?;
    let ids = route.expert_ids.to_vec2::<u32>()?;
    let weights = route.weights.to_vec2::<f32>()?;
    let id_bytes: Vec<_> = ids
        .iter()
        .flatten()
        .copied()
        .flat_map(u32::to_le_bytes)
        .collect();
    let weight_bytes: Vec<_> = weights
        .iter()
        .flatten()
        .copied()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(id_bytes, std::fs::read(source.join("expert_ids.i32"))?);
    assert_eq!(weight_bytes, std::fs::read(source.join("weights.f32"))?);
    let (experts, _) = layer.load_experts(&mut parts, &ids, None)?;
    let gates = read("gate", 48, 512)?;
    let ups = read("up", 48, 512)?;
    let activations = read("activation", 48, 512)?;
    let downs = read("down", 48, 2048)?;
    let mut witnesses = BTreeMap::<&str, Vec<f32>>::new();
    let mut record = |stage, data: &Tensor| -> Result<()> {
        witnesses
            .entry(stage)
            .or_default()
            .extend(data.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    };
    for (token, (ids, weights)) in ids.iter().zip(&weights).enumerate() {
        let row = input.narrow(0, token, 1)?;
        let mut weighted = Vec::new();
        for (slot, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
            let expert = &experts[&id];
            let index = token * ids.len() + slot;
            let projected =
                expert.forward_observed(&row, |name, data| record(name, data).unwrap())?;
            let term = (projected * f64::from(weight))?;
            record("weighted", &term)?;
            weighted.push(term);
            let from_pinned =
                ((expert.activate)(&gates.narrow(0, index, 1)?)? * ups.narrow(0, index, 1)?)?;
            record("matched-activation", &from_pinned)?;
            record(
                "matched-down",
                &expert.down.forward(&activations.narrow(0, index, 1)?)?,
            )?;
            record(
                "matched-weighted",
                &(downs.narrow(0, index, 1)? * f64::from(weight))?,
            )?;
        }
        let mut terms = weighted.into_iter();
        let first = terms
            .next()
            .ok_or_else(|| Error::msg("missing routed contribution"))?;
        record("routed", &terms.try_fold(first, |sum, next| sum + next)?)?;
    }
    for (stage, values) in witnesses {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(captured.join(format!("{stage}.f32")))?;
        let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        file.write_all(&bytes)?;
    }
    Ok(())
}

#[derive(Clone)]
struct Expert {
    gate: Projection,
    up: Projection,
    down: Projection,
    activate: fn(&Tensor) -> Result<Tensor>,
}

impl Expert {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_observed(input, |_, _| {})
    }

    fn forward_observed(
        &self,
        input: &Tensor,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<Tensor> {
        let (gate, up) = self.project_gate_up(input)?;
        observe("gate", &gate);
        observe("up", &up);
        let gated = ((self.activate)(&gate)? * up)?;
        observe("activation", &gated);
        let down = self.down.forward(&gated)?;
        observe("down", &down);
        Ok(down)
    }

    fn project_gate_up(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if let (Projection::Cuda(gate, gpu, false), Projection::Cuda(up, up_gpu, false)) =
            (&self.gate, &self.up)
        {
            if !Arc::ptr_eq(gpu, up_gpu) {
                candle::bail!("qwen4 CUDA: shared gate/up uses different backends");
            }
            return gpu.project_shared_gate_up(gate, up, input);
        }

        Ok((self.gate.forward(input)?, self.up.forward(input)?))
    }
}

impl Layer {
    #[cfg(feature = "cuda")]
    pub(super) fn matrix_bytes(&self) -> [usize; 3] {
        [self.gate.bytes(), self.up.bytes(), self.down.bytes()]
    }

    #[cfg(feature = "cuda")]
    pub(super) fn routed_cost(
        &self,
        grids: &mut std::collections::HashSet<GgmlDType>,
    ) -> Result<usize> {
        let mut bytes = 0;
        for location in [&self.gate, &self.up, &self.down] {
            let grid = if grids.insert(location.dtype()) {
                location.dtype().iq_grid_bytes()?.len()
            } else {
                0
            };
            bytes = super::gguf_prefix::memory::sum(&[bytes, location.bytes(), grid])?;
        }
        Ok(bytes)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload_routed(
        &mut self,
        gpu: &Arc<super::gguf_hybrid::Hybrid>,
        grids: &mut super::gguf_hybrid::routed::Grids,
        parts: &mut Parts,
        resident: bool,
        stream: bool,
    ) -> Result<()> {
        if self.ternary_down.is_some() || self.resident.is_some() {
            bail!("qwen4 CUDA: routed placement requires an unmodified CPU expert set")
        }
        self.mix.offload(gpu)?;
        self.router.offload(gpu)?;
        if !resident && !stream {
            return Ok(());
        }
        self.resident = Some(super::gguf_hybrid::routed::Experts::load(
            gpu, grids, parts, &self.gate, &self.up, &self.down, resident,
        )?);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload_shared(&mut self, gpu: &Arc<super::gguf_hybrid::Hybrid>) -> Result<()> {
        gpu.upload(&mut self.shared.gate, false)?;
        gpu.upload(&mut self.shared.up, false)?;
        gpu.upload(&mut self.shared.down, false)
    }

    #[cfg(test)]
    pub(super) fn trace_mix(
        &self,
        input: &Tensor,
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<()> {
        self.mix.mix_observed(input, observe)?;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn trace_router(&self, input: &Tensor) -> Result<super::moe::Routing> {
        self.router.forward_gguf(input)
    }

    pub(super) fn open(
        parts: &mut Parts,
        layer: usize,
        max_fixed_bytes: usize,
        max_expert_bytes: usize,
    ) -> Result<Self> {
        let metadata = &parts[0].1.metadata;
        let dimension = |role| {
            let key = format!("qwen4exp.{role}");
            match metadata.get(&key) {
                Some(Value::U32(n)) if *n > 0 => usize::try_from(*n).map_err(Error::wrap),
                _ => Err(Error::msg(format!(
                    "qwen4 GGUF MoE: expected positive U32 {key}"
                ))),
            }
        };
        let hidden = dimension("embedding_length")?;
        let streams = dimension("hyper_connection.count")?;
        let geo = Geometry::new(streams, hidden, DType::F32)?;
        let rank = dimension("hyper_connection.low_rank")?;
        let merged = rank
            .checked_add(streams)
            .ok_or_else(|| Error::msg("qwen4 GGUF MoE: mix width overflow"))?;
        let experts = dimension("expert_count")?;
        let top_k = dimension("expert_used_count")?;
        let width = dimension("expert_feed_forward_length")?;
        let shared = dimension("expert_shared_feed_forward_length")?;
        if top_k > experts || u32::try_from(experts).is_err() {
            bail!("qwen4 GGUF MoE: invalid expert count or top-k")
        }
        let epsilon = match metadata.get("qwen4exp.attention.layer_norm_rms_epsilon") {
            Some(Value::F32(value)) if value.is_finite() && *value > 0.0 => f64::from(*value),
            _ => bail!("qwen4 GGUF MoE: expected positive F32 RMS epsilon"),
        };
        let locate = |role, dtype, shape: &[usize]| {
            Location::find_for(parts, format!("blk.{layer}.{role}.weight"), dtype, shape)
        };
        let norm = locate("hc_ffn_norm", GgmlDType::F32, &[geo.channels])?;
        let mix_down = locate(
            "hc_ffn_down_inject",
            GgmlDType::BF16,
            &[merged, geo.channels],
        )?;
        let mix_up = locate("hc_ffn_up", GgmlDType::BF16, &[geo.channels, rank])?;
        let router = locate("ffn_gate_inp", GgmlDType::F32, &[experts, hidden])?;
        let gate = locate("ffn_gate_exps", GgmlDType::Q4K, &[experts, width, hidden])?;
        let up = locate("ffn_up_exps", GgmlDType::Q4K, &[experts, width, hidden])?;
        let down = locate("ffn_down_exps", GgmlDType::Q4K, &[experts, hidden, width])?;
        let shared_gate = locate("ffn_gate_shexp", GgmlDType::Q8_0, &[shared, hidden])?;
        let shared_up = locate("ffn_up_shexp", GgmlDType::Q8_0, &[shared, hidden])?;
        let shared_down = locate("ffn_down_shexp", GgmlDType::Q8_0, &[hidden, shared])?;
        let shared_router = locate("ffn_gate_inp_shexp", GgmlDType::F32, &[hidden])?;
        require_weight_budget(
            &[
                &norm,
                &mix_down,
                &mix_up,
                &router,
                &shared_gate,
                &shared_up,
                &shared_down,
                &shared_router,
            ],
            max_fixed_bytes,
        )?;
        let down_bytes = down.expert_bytes()?;
        let bytes_per_expert = gate
            .expert_bytes()?
            .checked_add(up.expert_bytes()?)
            .and_then(|n| n.checked_add(down_bytes))
            .ok_or_else(|| Error::msg("qwen4 GGUF MoE: expert byte count overflow"))?;
        let minimum = top_k
            .checked_mul(bytes_per_expert)
            .ok_or_else(|| Error::msg("qwen4 GGUF MoE: expert byte count overflow"))?;
        if minimum > max_expert_bytes {
            bail!("qwen4 GGUF MoE: expert budget cannot cover one token ({minimum} bytes)")
        }
        Ok(Self {
            #[cfg(test)]
            index: layer,
            mix: GatedResidual::from_gguf(
                GroupedRmsNorm::from_gguf_scale(geo, norm.read_f32(parts)?, epsilon)?,
                mix_down.read_projection(parts)?,
                mix_up.read_projection(parts)?,
                rank,
            ),
            router: Router::new(&router.read_f32(parts)?, top_k, true)?,
            gate,
            up,
            down,
            #[cfg(feature = "cuda")]
            resident: None,
            ternary_down: None,
            shared: Expert {
                gate: Projection::gguf(shared_gate.read_q8(parts)?),
                up: Projection::gguf(shared_up.read_q8(parts)?),
                down: Projection::gguf(shared_down.read_q8(parts)?),
                activate: gguf_silu,
            },
            shared_router: shared_router.read_f32(parts)?.to_vec1()?,
            max_expert_bytes,
            bytes_per_expert,
        })
    }

    pub(super) fn install_ternary_down(&mut self, expert: u32, weight: Arc<QTensor>) {
        self.ternary_down = Some((expert, weight));
    }

    /// Return the wide residual, packed bytes read, and ternary activity.
    #[cfg(test)]
    pub(super) fn forward(
        &self,
        parts: &mut Parts,
        attention: &Tensor,
        observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<(Tensor, usize, gguf_ternary::Activity)> {
        self.forward_cached(parts, attention, None, observe)
    }

    pub(super) fn forward_cached(
        &self,
        parts: &mut Parts,
        attention: &Tensor,
        cache: Option<&mut cache::LayerCache>,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<(Tensor, usize, gguf_ternary::Activity)> {
        #[cfg(feature = "cuda")]
        let joined = self.resident.as_ref().filter(|e| e.uses_joined_experts());
        #[cfg(feature = "cuda")]
        let mut mix = if joined.is_some() {
            self.mix.mix_for_resident_consumer(attention)?
        } else {
            self.mix.mix(attention)?
        };
        #[cfg(not(feature = "cuda"))]
        let mix = self.mix.mix(attention)?;
        let input = &mix.mixed;
        observe("ffn_input", input);
        let mut ternary = gguf_ternary::Activity::default();
        #[cfg(feature = "cuda")]
        if let Some(experts) = joined {
            if cache.is_some() || self.ternary_down.is_some() {
                bail!("qwen4 CUDA: joined experts require unmodified resident weights")
            }
            let (router, k) = self.router.resident_router()?;
            let (gpu, weights) = self.resident_shared()?;
            let scales = self.shared_scale(input)?;
            let (combined, bytes) = experts.route_joined(
                input,
                router,
                k,
                super::gguf_hybrid::routed::SharedBranch {
                    gpu,
                    weights,
                    scales: &scales,
                    mixed: mix.resident_input(),
                },
                #[cfg(test)]
                &mut observe,
            )?;
            if let Some(input) = mix.take_resident_input() {
                gpu.recycle_mixed(input)?;
            }
            return Ok((mix.combine(&combined)?, bytes, ternary));
        }
        let route = || -> Result<(Tensor, usize)> {
            #[cfg(feature = "cuda")]
            if let Some(experts) = self.resident.as_ref().filter(|e| e.uses_gpu_routing()) {
                if cache.is_some() || self.ternary_down.is_some() {
                    bail!("qwen4 CUDA: device routing requires unmodified resident experts")
                }
                let (router, k) = self.router.resident_router()?;
                return experts.route_on_device(
                    input,
                    router,
                    k,
                    #[cfg(test)]
                    &mut observe,
                );
            }
            let route = self.router.forward_gguf(input)?;
            observe("expert_ids", &route.expert_ids);
            #[cfg(test)]
            if self.index == gguf_ternary::LAYER {
                observe("router_probabilities", &route.probabilities);
            }
            observe("weights", &route.weights);
            let ids = route.expert_ids.to_vec2::<u32>()?;
            if let Some((expert, _)) = &self.ternary_down {
                ternary.route_rows = ids.iter().filter(|row| row.contains(expert)).count();
            }
            let weights = route.weights.to_vec2::<f32>()?;
            self.route(parts, input, &ids, &weights, cache, &mut ternary)
        };
        let (routed, bytes) = route()?;
        observe("routed", &routed);
        let scales = self.shared_scale(input)?;
        #[cfg(feature = "cuda")]
        let shared = if self.resident.is_some() {
            let (gpu, [gate, up, down]) = self.resident_shared()?;
            gpu.shared(gate, up, down, input)?
        } else {
            self.shared.forward(input)?
        };
        #[cfg(not(feature = "cuda"))]
        let shared = self.shared.forward(input)?;
        let shared = shared.broadcast_mul(&scales)?;
        observe("shared", &shared);
        Ok((mix.combine(&(routed + shared)?)?, bytes, ternary))
    }

    fn shared_scale(&self, input: &Tensor) -> Result<Tensor> {
        let (rows, width) = input.dims2()?;
        let router = input.flatten_all()?.to_vec1::<f32>()?;
        let scores: Vec<_> = router
            .chunks_exact(width)
            .map(|row| gguf_router::dot(row, &self.shared_router))
            .collect();
        sigmoid(&Tensor::from_vec(scores, (rows, 1), input.device())?)
    }

    #[cfg(feature = "cuda")]
    fn resident_shared(
        &self,
    ) -> Result<(
        &Arc<super::gguf_hybrid::Hybrid>,
        [&candle::quantized::QMatMul; 3],
    )> {
        let (
            Projection::Cuda(gate, gpu, false),
            Projection::Cuda(up, u, false),
            Projection::Cuda(down, d, false),
        ) = (&self.shared.gate, &self.shared.up, &self.shared.down)
        else {
            bail!("qwen4 CUDA: missing resident shared projections")
        };
        if !Arc::ptr_eq(gpu, u) || !Arc::ptr_eq(gpu, d) {
            bail!("qwen4 CUDA: shared projections span devices")
        }
        Ok((gpu, [gate, up, down]))
    }

    fn route(
        &self,
        parts: &mut Parts,
        input: &Tensor,
        ids: &[Vec<u32>],
        weights: &[Vec<f32>],
        cache: Option<&mut cache::LayerCache>,
        ternary: &mut gguf_ternary::Activity,
    ) -> Result<(Tensor, usize)> {
        #[cfg(test)]
        let started = profile::begin(ids, weights);
        #[cfg(feature = "cuda")]
        if let Some(resident) = &self.resident {
            if cache.is_some() {
                bail!("qwen4 CUDA: CPU expert cache conflicts with resident experts")
            }
            let source = resident
                .streamed()
                .then_some(super::gguf_hybrid::routed::Split {
                    parts,
                    banks: [&self.gate, &self.up, &self.down],
                    limit: self.max_expert_bytes,
                });
            let (routed, bytes) = resident.run(input, ids, weights, source)?;
            #[cfg(test)]
            if let Some(start) = started {
                let selected: BTreeSet<_> = ids.iter().flatten().copied().collect();
                profile::record(
                    self.index,
                    selected.into_iter().collect(),
                    bytes / self.bytes_per_expert,
                    bytes,
                    std::time::Duration::ZERO,
                    start.elapsed(),
                );
            }
            return Ok((routed, bytes));
        }
        #[cfg(test)]
        let cached = cache.is_some();
        let (packed, bytes) = self.load_experts(parts, ids, cache)?;
        #[cfg(test)]
        let timing = started.map(|t| (t.elapsed(), std::time::Instant::now()));
        let mut rows = Vec::new();
        rows.try_reserve_exact(ids.len()).map_err(Error::wrap)?;
        for (token, (ids, weights)) in ids.iter().zip(weights).enumerate() {
            let row = input.narrow(0, token, 1)?;
            let contribution = |(&id, &weight): (&u32, &f32)| -> Result<(Tensor, usize)> {
                let expert = packed
                    .get(&id)
                    .ok_or_else(|| Error::msg("qwen4 GGUF MoE: routed expert was not loaded"))?;
                let output = (expert.forward(&row)? * f64::from(weight))?;
                Ok((
                    output,
                    usize::from(matches!(&expert.down, Projection::TernaryDown(_))),
                ))
            };
            // The IQ dot runs serially. Compute independent experts concurrently,
            // then fold in route order to keep the CPU floating-point contract.
            let results: Vec<_> =
                if self.gate.dtype().is_imported_iq() && self.ternary_down.is_none() {
                    ids.par_iter()
                        .zip(weights.par_iter())
                        .map(contribution)
                        .collect()
                } else {
                    ids.iter().zip(weights).map(contribution).collect()
                };
            let mut contributions = results.into_iter().map(|item| {
                let (output, dispatches) = item?;
                ternary.dispatches += dispatches;
                Ok::<_, Error>(output)
            });
            let first = contributions
                .next()
                .ok_or_else(|| Error::msg("qwen4 GGUF MoE: no routed expert"))??;
            rows.push(contributions.try_fold(first, |sum, next| sum + next?)?);
        }
        let routed = Tensor::cat(&rows, 0)?;
        #[cfg(test)]
        if let Some((load, start)) = timing {
            let compute = start.elapsed();
            profile::record(
                self.index,
                packed.keys().copied().collect(),
                if cached {
                    bytes / self.bytes_per_expert
                } else {
                    packed.len()
                },
                bytes,
                load,
                compute,
            );
        }
        Ok((routed, bytes))
    }

    fn load_experts(
        &self,
        parts: &mut Parts,
        ids: &[Vec<u32>],
        cache: Option<&mut cache::LayerCache>,
    ) -> Result<(BTreeMap<u32, Expert>, usize)> {
        let selected: BTreeSet<_> = ids.iter().flatten().copied().collect();
        let mut bytes = selected
            .len()
            .checked_mul(self.bytes_per_expert)
            .ok_or_else(|| Error::msg("qwen4 GGUF MoE: selected expert byte count overflow"))?;
        if self
            .ternary_down
            .as_ref()
            .is_some_and(|(expert, _)| selected.contains(expert))
        {
            bytes = bytes
                .checked_sub(self.down.expert_bytes()?)
                .ok_or_else(|| {
                    Error::msg("qwen4 GGUF MoE: invalid ternary replacement byte credit")
                })?;
        }
        if bytes > self.max_expert_bytes {
            bail!(
                "qwen4 GGUF MoE: selected experts need {bytes} bytes, limit is {}",
                self.max_expert_bytes
            )
        }
        let mut packed = BTreeMap::new();
        for id in selected {
            if let Some(expert) = cache.as_ref().and_then(|c| c.get(id)) {
                bytes = bytes
                    .checked_sub(self.bytes_per_expert)
                    .ok_or_else(|| Error::msg("qwen4 expert cache: invalid byte credit"))?;
                packed.insert(id, expert.clone());
                continue;
            }
            let down = match &self.ternary_down {
                Some((expert, weight)) if id == *expert => Projection::TernaryDown(weight.clone()),
                _ => Projection::gguf(self.down.read_routed_down(parts, id)?),
            };
            packed.insert(
                id,
                Expert {
                    gate: Projection::gguf(self.gate.read_routed(parts, id)?),
                    up: Projection::gguf(self.up.read_routed(parts, id)?),
                    down,
                    activate: gguf_silu,
                },
            );
        }
        if let Some(cache) = cache {
            cache.update(&packed, self.bytes_per_expert)?;
        }
        Ok((packed, bytes))
    }
}
