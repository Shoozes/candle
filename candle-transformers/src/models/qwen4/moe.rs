//! Standalone CPU routed and shared experts for Qwen4.

use super::bf16_projection::{self, Projection};
use super::gguf_router;
use super::layer_math::{check_cpu_tensor, linear, sigmoid, silu};
use super::q8::{CpuSlice, RoutedDown};
use candle::quantized::{with_native_q8_0, GgmlDType, NativeQ8Execution, QMatMul, QTensor};
use candle::{bail, DType, Device, Error, Module, Result, Tensor};

#[derive(Debug)]
pub struct Router {
    weight_t: Tensor,
    #[cfg(feature = "cuda")]
    cuda: Option<super::gguf_hybrid::dense::Dense>,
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
            #[cfg(feature = "cuda")]
            cuda: None,
            hidden,
            experts,
            top_k,
            renormalize,
            dtype,
        })
    }

    /// Route CPU `[tokens, hidden]` input using FP32 probabilities.
    pub fn forward(&self, input: &Tensor) -> Result<Routing> {
        self.forward_with(input, false)
    }

    pub(super) fn forward_gguf(&self, input: &Tensor) -> Result<Routing> {
        self.forward_with(input, true)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn resident_router(&self) -> Result<(&super::gguf_hybrid::dense::Dense, usize)> {
        match &self.cuda {
            Some(dense) if self.renormalize && self.dtype == DType::F32 => Ok((dense, self.top_k)),
            _ => bail!("qwen4 CUDA: device routing requires a resident normalized F32 router"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: &std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.cuda = Some(super::gguf_hybrid::dense::Dense::router(
            gpu,
            &self.weight_t.t()?,
        )?);
        Ok(())
    }

    fn scores(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            let logits = cuda.forward(input)?.flatten_all()?.to_vec1::<f32>()?;
            return gguf_router::probabilities(logits, input.dim(0)?, self.experts);
        }
        gguf_router::scores(input, &self.weight_t.t()?)
    }

    fn forward_with(&self, input: &Tensor, gguf: bool) -> Result<Routing> {
        let tokens = input.dim(0)?;
        check_cpu_tensor(input, &[tokens, self.hidden], self.dtype, "MoE input")?;
        if tokens == 0 || u32::try_from(tokens).is_err() {
            bail!("qwen4 MoE: invalid token count for CPU routing")
        }
        let selected = tokens
            .checked_mul(self.top_k)
            .ok_or_else(|| Error::Msg("qwen4 MoE: selection size overflow".into()))?;
        let (logits, probabilities) = if gguf {
            self.scores(input)?
        } else {
            let logits = linear(input, &self.weight_t)?;
            let probabilities = candle_nn::ops::softmax_last_dim(&logits.to_dtype(DType::F32)?)?;
            (logits, probabilities)
        };
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        ids.try_reserve_exact(selected).map_err(Error::wrap)?;
        weights.try_reserve_exact(selected).map_err(Error::wrap)?;
        let mut ranked: Vec<_> = (0..self.experts).collect();
        for (token, scores) in probabilities.to_vec2::<f32>()?.iter().enumerate() {
            if scores.iter().any(|score| !score.is_finite()) {
                bail!("qwen4 MoE: non-finite router probability at token {token}")
            }
            // Ties must keep the same membership and summation order even
            // after the previous token permuted the index buffer.
            let order = |&left: &usize, &right: &usize| {
                scores[right]
                    .total_cmp(&scores[left])
                    .then_with(|| left.cmp(&right))
            };
            if self.top_k < ranked.len() {
                ranked.select_nth_unstable_by(self.top_k, order);
            }
            ranked[..self.top_k].sort_unstable_by(order);
            let winners = &ranked[..self.top_k];
            let sum = if self.renormalize && gguf {
                let total = winners
                    .iter()
                    .map(|&expert| f64::from(scores[expert]))
                    .sum::<f64>();
                (total as f32).max(2f32.powi(-14))
            } else if self.renormalize {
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

pub struct Weights<D = Tensor, R = Tensor> {
    pub router: Tensor,
    /// Checkpoint-native `[experts, 2 * intermediate, hidden]`, gate before up.
    pub expert_gate_up: Tensor,
    pub expert_down: R,
    pub shared_gate: Tensor,
    pub shared_up: Tensor,
    pub shared_down: D,
    pub shared_router: Tensor,
}

#[derive(Debug)]
enum SharedDown {
    Dense(Tensor),
    OrderedBf16(Tensor),
    Packed(QMatMul),
}

pub(super) enum SerialSharedDown<'a> {
    Bf16(Tensor),
    Q8FromBf16(Tensor),
    PersistedQ8(&'a CpuSlice),
}

#[derive(Debug)]
enum RoutedProjection {
    Dense(Tensor),
    Selected { weights: Tensor, ids: Vec<u32> },
    Packed(RoutedDown),
}

impl RoutedProjection {
    fn ids(&self) -> Option<&[u32]> {
        match self {
            Self::Dense(_) => None,
            Self::Selected { ids, .. } => Some(ids),
            Self::Packed(weights) => Some(weights.experts()),
        }
    }
}

#[derive(Debug)]
pub struct Block {
    router: Router,
    expert_gate_up: Tensor,
    expert_down: RoutedProjection,
    intermediate: usize,
    shared_gate: Projection,
    shared_up: Projection,
    shared_down: SharedDown,
    shared_router: Projection,
    accurate_bf16: bool,
    ordered_routed_prefill: bool,
}

impl Block {
    pub fn new(weights: Weights, top_k: usize, renormalize: bool) -> Result<Self> {
        Self::build(
            weights,
            top_k,
            renormalize,
            RoutedProjection::Dense,
            dense_shared_down,
            false,
        )
    }

    /// Use an admitted packed shared down projection with the BF16 expert weights.
    pub fn new_q8(weights: Weights<&CpuSlice>, top_k: usize, renormalize: bool) -> Result<Self> {
        Self::build(
            weights,
            top_k,
            renormalize,
            RoutedProjection::Dense,
            persisted_shared_down,
            false,
        )
    }

    /// Replace only the routed down matrices. Use the full BF16 router and
    /// compact gate/up matrices in packet order. Refuse a missing routed expert.
    pub fn new_q8_routed(
        weights: Weights<Tensor, RoutedDown>,
        top_k: usize,
        renormalize: bool,
    ) -> Result<Self> {
        Self::build(
            weights,
            top_k,
            renormalize,
            RoutedProjection::Packed,
            dense_shared_down,
            false,
        )
    }

    pub(super) fn new_serial(
        weights: Weights<SerialSharedDown<'_>>,
        ids: Vec<u32>,
        top_k: usize,
        renormalize: bool,
        released_arithmetic: bool,
    ) -> Result<Self> {
        let accurate_bf16 = released_arithmetic
            && weights.router.dtype() == DType::BF16
            && cfg!(all(target_os = "windows", target_arch = "x86_64"));
        Self::build(
            weights,
            top_k,
            renormalize,
            |weights| RoutedProjection::Selected { weights, ids },
            |weight, dims, dtype| match weight {
                SerialSharedDown::Q8FromBf16(weight) => {
                    check_cpu_tensor(&weight, &dims, DType::BF16, "serial Q8 shared down")?;
                    let packed = QTensor::quantize(&weight, GgmlDType::Q8_0)?;
                    Ok(SharedDown::Packed(QMatMul::QTensor(packed.into())))
                }
                SerialSharedDown::Bf16(weight) if accurate_bf16 => {
                    check_cpu_tensor(&weight, &dims, DType::BF16, "serial BF16 shared down")?;
                    Ok(SharedDown::OrderedBf16(weight.contiguous()?))
                }
                SerialSharedDown::Bf16(weight) => dense_shared_down(weight, dims, dtype),
                SerialSharedDown::PersistedQ8(slice) => persisted_shared_down(slice, dims, dtype),
            },
            accurate_bf16,
        )
    }

    fn build<D, R>(
        weights: Weights<D, R>,
        top_k: usize,
        renormalize: bool,
        routed_down: impl FnOnce(R) -> RoutedProjection,
        shared_down: impl FnOnce(D, [usize; 2], DType) -> Result<SharedDown>,
        accurate_bf16: bool,
    ) -> Result<Self> {
        let router = Router::new(&weights.router, top_k, renormalize)?;
        let (hidden, dtype) = (router.hidden, router.dtype);
        let expert_down = routed_down(weights.expert_down);
        let (experts, intermediate) = match &expert_down {
            RoutedProjection::Dense(down) => {
                let (_, _, intermediate) = down.dims3()?;
                check_cpu_tensor(
                    down,
                    &[router.experts, hidden, intermediate],
                    dtype,
                    "expert down",
                )?;
                (router.experts, intermediate)
            }
            RoutedProjection::Selected { weights, ids } => {
                let (_, _, intermediate) = weights.dims3()?;
                if ids.is_empty()
                    || !ids.windows(2).all(|pair| pair[0] < pair[1])
                    || ids.iter().any(|&id| id as usize >= router.experts)
                {
                    bail!("qwen4 MoE: invalid ordered expert selection")
                }
                check_cpu_tensor(
                    weights,
                    &[ids.len(), hidden, intermediate],
                    dtype,
                    "selected expert down",
                )?;
                (ids.len(), intermediate)
            }
            RoutedProjection::Packed(down) => {
                let [packed_experts, packed_hidden, intermediate] = down.shape();
                if dtype != DType::BF16
                    || packed_hidden != hidden
                    || down
                        .experts()
                        .iter()
                        .any(|&id| id as usize >= router.experts)
                {
                    bail!("qwen4 MoE: packed routed down requires a compatible full BF16 router")
                }
                (packed_experts, intermediate)
            }
        };
        let (shared, _) = weights.shared_gate.dims2()?;
        let fused = intermediate
            .checked_mul(2)
            .ok_or_else(|| Error::Msg("qwen4 MoE: fused width overflow".into()))?;
        if intermediate == 0 || shared == 0 {
            bail!("qwen4 MoE: routed and shared intermediate widths must be positive")
        }
        for (tensor, dims, name) in [
            (
                &weights.expert_gate_up,
                &[experts, fused, hidden][..],
                "fused gate/up",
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
            expert_down,
            intermediate,
            shared_gate: Projection::ordered(&weights.shared_gate, accurate_bf16)?,
            shared_up: Projection::ordered(&weights.shared_up, accurate_bf16)?,
            shared_down: shared_down(weights.shared_down, [hidden, shared], dtype)?,
            shared_router: Projection::ordered(&weights.shared_router, accurate_bf16)?,
            accurate_bf16,
            ordered_routed_prefill: false,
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
        self.forward_routed(input, &routing)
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

    pub(super) fn routed(
        &self,
        input: &Tensor,
        routing: &Routing,
        observe: impl FnMut(usize, &[u32], &Tensor, &Tensor) -> Result<()>,
    ) -> Result<(Tensor, u64)> {
        self.routed_using(input, routing, transpose_f32, observe)
    }

    fn routed_using(
        &self,
        input: &Tensor,
        routing: &Routing,
        mut convert: impl FnMut(&Tensor) -> Result<Tensor>,
        mut observe: impl FnMut(usize, &[u32], &Tensor, &Tensor) -> Result<()>,
    ) -> Result<(Tensor, u64)> {
        let selected = self.expert_down.ids();
        let experts = selected.map_or(self.router.experts, <[u32]>::len);
        let mut assignments = vec![(Vec::new(), Vec::new()); experts];
        let ids = routing.expert_ids.to_vec2::<u32>()?;
        let weights = routing.weights.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        for (token, (ids, weights)) in ids.iter().zip(&weights).enumerate() {
            for (&expert, &weight) in ids.iter().zip(weights) {
                let row = match selected {
                    None => expert as usize,
                    Some(ids) => {
                        let Ok(row) = ids.binary_search(&expert) else {
                            bail!("qwen4 MoE: selected expert {expert} is absent from the packed packet")
                        };
                        row
                    }
                };
                let (tokens, scores) = &mut assignments[row];
                tokens.push(token as u32);
                scores.push(weight);
            }
        }
        let mut output = input.zeros_like()?;
        let mut cpu_matmuls = 0;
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
            let down = match &self.expert_down {
                RoutedProjection::Dense(weights) | RoutedProjection::Selected { weights, .. } => {
                    let weight = weights.get(expert)?;
                    if self.accurate_bf16 {
                        let weight = weight.contiguous()?;
                        if self.ordered_routed_prefill || input.dim(0)? == 1 {
                            bf16_projection::project(&activated, &weight)?
                        } else {
                            bf16_projection::expert_down(&activated, &weight)?
                        }
                    } else {
                        match bf16_projection::down(&activated, &weight)? {
                            Some(output) => output,
                            None => linear(&activated, &convert(&weight)?)?,
                        }
                    }
                }
                RoutedProjection::Packed(weights) => {
                    let (output, execution) = packed_down(&activated, &weights.matmul(expert)?)?;
                    cpu_matmuls += execution.cpu_matmuls;
                    output
                }
            };
            observe(expert, &tokens, &gate_up, &down)?;
            let weights = Tensor::from_vec(weights, (tokens.len(), 1), &Device::Cpu)?
                .to_dtype(self.router.dtype)?;
            output = output.index_add(&ids, &down.broadcast_mul(&weights)?, 0)?;
        }
        Ok((output, cpu_matmuls))
    }

    pub(super) fn with_ordered_routed_prefill(mut self, enabled: bool) -> Self {
        self.ordered_routed_prefill = enabled;
        self
    }

    fn shared(&self, input: &Tensor) -> Result<(Tensor, Tensor, NativeQ8Execution)> {
        let gate = silu(&self.shared_gate.forward(input)?)?;
        let up = self.shared_up.forward(input)?;
        let activated = gate.mul(&up)?;
        let (shared, execution) = match &self.shared_down {
            SharedDown::Dense(weight) => {
                (linear(&activated, weight)?, NativeQ8Execution::default())
            }
            SharedDown::OrderedBf16(weight) => (
                bf16_projection::project(&activated, weight)?,
                NativeQ8Execution::default(),
            ),
            SharedDown::Packed(weight) => packed_down(&activated, weight)?,
        };
        let gate = sigmoid(&self.shared_router.forward(input)?)?;
        Ok((shared, gate, execution))
    }

    pub(super) fn forward_routed(
        &self,
        input: &Tensor,
        routing: &Routing,
    ) -> Result<(Tensor, u64)> {
        let (routed, mut packed) = self.routed(input, routing, |_, _, _, _| Ok(()))?;
        let output = self.merge_shared(input, &routed, |_, _, _, execution| {
            packed += execution.cpu_matmuls;
            Ok(())
        })?;
        Ok((output, packed))
    }
}

fn dense_shared_down(weight: Tensor, dims: [usize; 2], dtype: DType) -> Result<SharedDown> {
    check_cpu_tensor(&weight, &dims, dtype, "shared down")?;
    Ok(SharedDown::Dense(transpose_f32(&weight)?))
}

fn persisted_shared_down(slice: &CpuSlice, dims: [usize; 2], dtype: DType) -> Result<SharedDown> {
    if dtype != DType::BF16 || slice.packed_down().shape().dims() != dims {
        bail!("qwen4 MoE: packed shared down requires BF16 expert weights and shape {dims:?}")
    }
    Ok(SharedDown::Packed(slice.packed_matmul()))
}

fn packed_down(activated: &Tensor, weight: &QMatMul) -> Result<(Tensor, NativeQ8Execution)> {
    if activated.track_op() {
        bail!("qwen4 MoE: packed down requires inference inputs")
    }
    let inputs = activated.to_dtype(DType::F32)?;
    let (output, execution) = with_native_q8_0(|| weight.forward(&inputs));
    let output = output?;
    if execution.cpu_matmuls != 1 {
        bail!("qwen4 MoE: packed down requires one native CPU matmul")
    }
    Ok((output.to_dtype(activated.dtype())?, execution))
}

fn transpose_f32(weight: &Tensor) -> Result<Tensor> {
    weight.to_dtype(DType::F32)?.t()
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
