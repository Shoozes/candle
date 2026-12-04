//! Standalone CPU routed and shared experts for Qwen4.

use super::bf16_projection;
use super::layer_math::{check_cpu_tensor, linear, sigmoid, silu};
use super::q8::CpuSlice;
use candle::quantized::{with_native_q8_0, NativeQ8Execution, QMatMul};
use candle::{bail, DType, Device, Error, Module, Result, Tensor};

#[derive(Debug)]
pub struct Router {
    weight_t: Tensor,
    hidden: usize,
    experts: usize,
    top_k: usize,
    renormalize: bool,
    dtype: DType,
}

#[derive(Debug)]
pub struct Routing {
    pub logits: Tensor,
    pub probabilities: Tensor,
    /// Per-token expert IDs with higher scores first and lower IDs first on ties.
    pub expert_ids: Tensor,
    pub weights: Tensor,
}

impl Router {
    pub fn new(weight: &Tensor, top_k: usize, renormalize: bool) -> Result<Self> {
        let (experts, hidden) = weight.dims2()?;
        let dtype = weight.dtype();
        if !matches!(dtype, DType::F32 | DType::BF16) {
            bail!("qwen4 MoE: router requires FP32 or BF16 weights")
        }
        if hidden == 0 || top_k == 0 || top_k > experts || u32::try_from(experts).is_err() {
            bail!("qwen4 MoE: invalid router width, expert count or top-k")
        }
        check_cpu_tensor(weight, &[experts, hidden], dtype, "MoE router weight")?;
        Ok(Self {
            weight_t: transpose_f32(weight)?,
            hidden,
            experts,
            top_k,
            renormalize,
            dtype,
        })
    }

    /// Route CPU `[tokens, hidden]` input using FP32 probabilities.
    pub fn forward(&self, input: &Tensor) -> Result<Routing> {
        let tokens = input.dim(0)?;
        check_cpu_tensor(input, &[tokens, self.hidden], self.dtype, "MoE input")?;
        if tokens == 0 || u32::try_from(tokens).is_err() {
            bail!("qwen4 MoE: invalid token count for CPU routing")
        }
        let selected = tokens
            .checked_mul(self.top_k)
            .ok_or_else(|| Error::Msg("qwen4 MoE: selection size overflow".into()))?;
        let logits = linear(input, &self.weight_t)?;
        let probabilities = candle_nn::ops::softmax_last_dim(&logits.to_dtype(DType::F32)?)?;
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        ids.try_reserve_exact(selected).map_err(Error::wrap)?;
        weights.try_reserve_exact(selected).map_err(Error::wrap)?;
        let mut ranked: Vec<_> = (0..self.experts).collect();
        for (token, scores) in probabilities.to_vec2::<f32>()?.iter().enumerate() {
            if scores.iter().any(|score| !score.is_finite()) {
                bail!("qwen4 MoE: non-finite router probability at token {token}")
            }
            ranked.sort_unstable_by(|&left, &right| {
                scores[right]
                    .total_cmp(&scores[left])
                    .then_with(|| left.cmp(&right))
            });
            let winners = &ranked[..self.top_k];
            let sum = if self.renormalize {
                winners.iter().map(|&expert| scores[expert]).sum::<f32>()
            } else {
                1.0
            };
            for &expert in winners {
                ids.push(expert as u32);
                weights.push(scores[expert] / sum);
            }
        }
        let shape = (tokens, self.top_k);
        Ok(Routing {
            logits,
            probabilities,
            expert_ids: Tensor::from_vec(ids, shape, &Device::Cpu)?,
            weights: Tensor::from_vec(weights, shape, &Device::Cpu)?.to_dtype(self.dtype)?,
        })
    }
}

pub struct Weights<D = Tensor> {
    pub router: Tensor,
    /// Checkpoint-native `[experts, 2 * intermediate, hidden]`, gate before up.
    pub expert_gate_up: Tensor,
    pub expert_down: Tensor,
    pub shared_gate: Tensor,
    pub shared_up: Tensor,
    pub shared_down: D,
    pub shared_router: Tensor,
}

#[derive(Debug)]
enum SharedDown {
    Dense(Tensor),
    Packed(QMatMul),
}

#[derive(Debug)]
pub struct Block {
    router: Router,
    expert_gate_up: Tensor,
    expert_down: Tensor,
    intermediate: usize,
    shared_gate_t: Tensor,
    shared_up_t: Tensor,
    shared_down: SharedDown,
    shared_router_t: Tensor,
}

impl Block {
    pub fn new(weights: Weights, top_k: usize, renormalize: bool) -> Result<Self> {
        Self::build(weights, top_k, renormalize, |weight, dims, dtype| {
            check_cpu_tensor(&weight, &dims, dtype, "shared down")?;
            Ok(SharedDown::Dense(transpose_f32(&weight)?))
        })
    }

    /// Use an admitted packed shared down projection with the BF16 expert weights.
    pub fn new_q8(weights: Weights<&CpuSlice>, top_k: usize, renormalize: bool) -> Result<Self> {
        Self::build(weights, top_k, renormalize, |slice, dims, dtype| {
            if dtype != DType::BF16 || slice.packed_down().shape().dims() != dims {
                bail!(
                    "qwen4 MoE: packed shared down requires BF16 expert weights and shape {dims:?}"
                )
            }
            Ok(SharedDown::Packed(slice.packed_matmul()))
        })
    }

    fn build<D>(
        weights: Weights<D>,
        top_k: usize,
        renormalize: bool,
        shared_down: impl FnOnce(D, [usize; 2], DType) -> Result<SharedDown>,
    ) -> Result<Self> {
        let router = Router::new(&weights.router, top_k, renormalize)?;
        let (_, _, intermediate) = weights.expert_down.dims3()?;
        let (shared, _) = weights.shared_gate.dims2()?;
        let fused = intermediate
            .checked_mul(2)
            .ok_or_else(|| Error::Msg("qwen4 MoE: fused width overflow".into()))?;
        if intermediate == 0 || shared == 0 {
            bail!("qwen4 MoE: routed and shared intermediate widths must be positive")
        }
        let (experts, hidden, dtype) = (router.experts, router.hidden, router.dtype);
        for (tensor, dims, name) in [
            (
                &weights.expert_gate_up,
                &[experts, fused, hidden][..],
                "fused gate/up",
            ),
            (
                &weights.expert_down,
                &[experts, hidden, intermediate],
                "expert down",
            ),
            (&weights.shared_gate, &[shared, hidden], "shared gate"),
            (&weights.shared_up, &[shared, hidden], "shared up"),
            (&weights.shared_router, &[1, hidden], "shared router"),
        ] {
            check_cpu_tensor(tensor, dims, dtype, name)?;
        }
        Ok(Self {
            router,
            expert_gate_up: weights.expert_gate_up,
            expert_down: weights.expert_down,
            intermediate,
            shared_gate_t: transpose_f32(&weights.shared_gate)?,
            shared_up_t: transpose_f32(&weights.shared_up)?,
            shared_down: shared_down(weights.shared_down, [hidden, shared], dtype)?,
            shared_router_t: transpose_f32(&weights.shared_router)?,
        })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_with(input, |_| Ok(()))
            .map(|(output, _)| output)
    }

    pub(super) fn forward_with(
        &self,
        input: &Tensor,
        observe: impl FnOnce(&Routing) -> Result<()>,
    ) -> Result<(Tensor, u64)> {
        let routing = self.router.forward(input)?;
        observe(&routing)?;
        let routed = self.routed(input, &routing, |_, _, _, _| Ok(()))?;
        let mut cpu_matmuls = 0;
        let output = self.merge_shared(input, &routed, |_, _, _, execution| {
            cpu_matmuls = execution.cpu_matmuls;
            Ok(())
        })?;
        Ok((output, cpu_matmuls))
    }

    fn merge_shared(
        &self,
        input: &Tensor,
        routed: &Tensor,
        observe: impl FnOnce(&Tensor, &Tensor, &Tensor, NativeQ8Execution) -> Result<()>,
    ) -> Result<Tensor> {
        let (shared, gate, execution) = self.shared(input)?;
        let gated = shared.broadcast_mul(&gate)?;
        observe(&shared, &gate, &gated, execution)?;
        routed.add(&gated)
    }

    fn routed(
        &self,
        input: &Tensor,
        routing: &Routing,
        observe: impl FnMut(usize, &[u32], &Tensor, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        self.routed_using(input, routing, transpose_f32, observe)
    }

    fn routed_using(
        &self,
        input: &Tensor,
        routing: &Routing,
        mut convert: impl FnMut(&Tensor) -> Result<Tensor>,
        mut observe: impl FnMut(usize, &[u32], &Tensor, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let mut assignments = vec![(Vec::new(), Vec::new()); self.router.experts];
        let ids = routing.expert_ids.to_vec2::<u32>()?;
        let weights = routing.weights.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (token, (ids, weights)) in ids.iter().zip(&weights).enumerate() {
            for (&expert, &weight) in ids.iter().zip(weights) {
                let (tokens, scores) = &mut assignments[expert as usize];
                tokens.push(token as u32);
                scores.push(weight);
            }
        }
        let mut output = input.zeros_like()?;
        // Accumulate in expert ID order. Each index_add rounds in model dtype.
        for (expert, (tokens, weights)) in assignments.into_iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let ids = Tensor::new(tokens.as_slice(), &Device::Cpu)?;
            let inputs = input.index_select(&ids, 0)?;
            // Keep inactive expert weights in checkpoint dtype.
            let gate_weight = self.expert_gate_up.get(expert)?;
            let gate_up = if bf16_projection::eligible(&gate_weight, self.router.hidden)
                && !inputs.track_op()
            {
                bf16_projection::project(&inputs, &gate_weight.contiguous()?)?
            } else {
                linear(&inputs, &convert(&gate_weight)?)?
            };
            let gate = gate_up.narrow(1, 0, self.intermediate)?;
            let up = gate_up.narrow(1, self.intermediate, self.intermediate)?;
            let activated = silu(&gate)?.mul(&up)?;
            let down_weight = self.expert_down.get(expert)?;
            let down = match bf16_projection::down(&activated, &down_weight)? {
                Some(output) => output,
                None => linear(&activated, &convert(&down_weight)?)?,
            };
            observe(expert, &tokens, &gate_up, &down)?;
            let weights = Tensor::from_vec(weights, (tokens.len(), 1), &Device::Cpu)?
                .to_dtype(self.router.dtype)?;
            output = output.index_add(&ids, &down.broadcast_mul(&weights)?, 0)?;
        }
        Ok(output)
    }

    fn shared(&self, input: &Tensor) -> Result<(Tensor, Tensor, NativeQ8Execution)> {
        let gate = silu(&linear(input, &self.shared_gate_t)?)?;
        let up = linear(input, &self.shared_up_t)?;
        let activated = gate.mul(&up)?;
        let (shared, execution) = match &self.shared_down {
            SharedDown::Dense(weight) => {
                (linear(&activated, weight)?, NativeQ8Execution::default())
            }
            SharedDown::Packed(weight) => {
                if activated.track_op() {
                    bail!("qwen4 MoE: packed shared down requires inference inputs")
                }
                let inputs = activated.to_dtype(DType::F32)?;
                let (output, execution) = with_native_q8_0(|| weight.forward(&inputs));
                let output = output?;
                if execution.cpu_matmuls != 1 {
                    bail!("qwen4 MoE: packed shared down requires one native CPU matmul")
                }
                (output.to_dtype(activated.dtype())?, execution)
            }
        };
        let gate = sigmoid(&linear(input, &self.shared_router_t)?)?;
        Ok((shared, gate, execution))
    }
}

fn transpose_f32(weight: &Tensor) -> Result<Tensor> {
    weight.to_dtype(DType::F32)?.t()
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
