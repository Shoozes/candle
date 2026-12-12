//! Bounded CPU dispatch of the released Qwen4-Exp GGUF experts.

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

#[cfg(test)]
#[path = "gguf_ternary_row_tests.rs"]
mod ternary_row_tests;

pub(super) struct Layer {
    #[cfg(test)]
    trace_probabilities: bool,
    mix: GatedResidual,
    router: Router,
    gate: Location,
    up: Location,
    down: Location,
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
    let (experts, _) = layer.load_experts(&mut parts, &ids)?;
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
        let gate = self.gate.forward(input)?;
        let up = self.up.forward(input)?;
        observe("gate", &gate);
        observe("up", &up);
        let gated = ((self.activate)(&gate)? * up)?;
        observe("activation", &gated);
        let down = self.down.forward(&gated)?;
        observe("down", &down);
        Ok(down)
    }
}

impl Layer {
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
            trace_probabilities: layer == gguf_ternary::LAYER,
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
    pub(super) fn forward(
        &self,
        parts: &mut Parts,
        attention: &Tensor,
        mut observe: impl FnMut(&'static str, &Tensor),
    ) -> Result<(Tensor, usize, gguf_ternary::Activity)> {
        let mix = self.mix.mix(attention)?;
        let input = &mix.mixed;
        observe("ffn_input", input);
        let route = self.router.forward_gguf(input)?;
        observe("expert_ids", &route.expert_ids);
        #[cfg(test)]
        if self.trace_probabilities {
            observe("router_probabilities", &route.probabilities);
        }
        observe("weights", &route.weights);
        let ids = route.expert_ids.to_vec2::<u32>()?;
        let mut ternary = gguf_ternary::Activity::default();
        if let Some((expert, _)) = &self.ternary_down {
            ternary.route_rows = ids.iter().filter(|row| row.contains(expert)).count();
        }
        let weights = route.weights.to_vec2::<f32>()?;
        let (packed, bytes) = self.load_experts(parts, &ids)?;
        let mut rows = Vec::new();
        rows.try_reserve_exact(ids.len()).map_err(Error::wrap)?;
        for (token, (ids, weights)) in ids.iter().zip(&weights).enumerate() {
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
        observe("routed", &routed);
        let (rows, width) = input.dims2()?;
        let router = input.flatten_all()?.to_vec1::<f32>()?;
        let scores: Vec<_> = router
            .chunks_exact(width)
            .map(|row| gguf_router::dot(row, &self.shared_router))
            .collect();
        let scores = Tensor::from_vec(scores, (rows, 1), input.device())?;
        let shared = self
            .shared
            .forward(input)?
            .broadcast_mul(&sigmoid(&scores)?)?;
        observe("shared", &shared);
        Ok((mix.combine(&(routed + shared)?)?, bytes, ternary))
    }

    fn load_experts(
        &self,
        parts: &mut Parts,
        ids: &[Vec<u32>],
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
        Ok((packed, bytes))
    }
}
