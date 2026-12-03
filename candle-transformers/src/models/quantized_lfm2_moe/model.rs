use super::{cpu, inspect_gguf_metadata, project_q4_gemm_gemv, Lfm2MoeGgufMetadata};
use crate::models::{lfm2_moe::routing, quantized_lfm2::mixer::Mixer};
use candle::{
    quantized::{gguf_file, GgmlDType, QMatMul, QTensor},
    DType, Device, IndexOp, Module, Result, Tensor,
};
use candle_nn::RmsNorm;
use std::{
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

const PREFILL_CHUNK: usize = 128;

fn matrix(weight: QTensor) -> Result<QMatMul> {
    Ok(match weight.dtype() {
        GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => {
            QMatMul::Tensor(weight.dequantize(&weight.device())?.to_dtype(DType::F32)?)
        }
        _ => QMatMul::QTensor(Arc::new(weight)),
    })
}

fn forward_matrix(weight: &QMatMul, x: &Tensor) -> Result<Tensor> {
    // Bound CPU cache ownership: avoid retaining an extra repacked expert bank.
    candle::quantized::with_cpu_quantized_matmul_mode(
        candle::quantized::CpuQuantizedMatmulMode::GenericTiled,
        || weight.forward(x),
    )
}

fn forward_dense_gate_up(weight: &QMatMul, x: &Tensor) -> Result<Tensor> {
    project_q4_gemm_gemv(weight, x, forward_matrix)
}

fn forward_dense_silu(gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if gate.device().is_cuda() {
        return super::cuda::silu(gate);
    }
    cpu::silu(gate)
}

fn forward_dense_down(weight: &QMatMul, x: &Tensor) -> Result<Tensor> {
    if matches!(weight, QMatMul::QTensor(q) if q.dtype() == GgmlDType::Q6K) {
        if x.device().is_cpu() {
            return cpu::project(weight, x, cpu::Projection::DenseQ6KSingleRow);
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() {
            return weight.forward_cuda_q6k_q8k_dense(&x.contiguous()?);
        }
    }
    if cfg!(target_arch = "x86_64")
        && x.device().is_cpu()
        && x.dtype() == DType::F32
        && matches!(weight, QMatMul::QTensor(q) if q.dtype() == GgmlDType::Q8_0)
    {
        // Match the pinned reference's Q8_0 activation rounding for dense FFN down.
        return candle::quantized::with_cpu_quantized_matmul_mode(
            candle::quantized::CpuQuantizedMatmulMode::GenericTiled,
            || weight.forward_ggml_q8_0(x),
        );
    }
    forward_matrix(weight, x)
}

struct Expert {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}
impl Expert {
    fn quantized_matrices(&self) -> usize {
        [&self.gate, &self.up, &self.down]
            .iter()
            .filter(|w| matches!(w, QMatMul::QTensor(_)))
            .count()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with(x, forward_matrix, candle_nn::ops::silu, forward_matrix)
    }

    fn forward_with(
        &self,
        x: &Tensor,
        project_gate_up: impl Fn(&QMatMul, &Tensor) -> Result<Tensor>,
        activate: impl FnOnce(&Tensor) -> Result<Tensor>,
        project_down: impl FnOnce(&QMatMul, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        project_down(
            &self.down,
            &(activate(&project_gate_up(&self.gate, x)?)? * project_gate_up(&self.up, x)?)?,
        )
    }

    fn project_indexed(weight: &QMatMul, input: &Tensor) -> Result<Tensor> {
        if matches!(weight, QMatMul::QTensor(q)
            if matches!(q.dtype(), GgmlDType::Q2K | GgmlDType::Q4K | GgmlDType::Q6K))
        {
            cpu::project(weight, input, cpu::Projection::Indexed)
        } else {
            forward_matrix(weight, input)
        }
    }

    fn forward_indexed(&self, x: &Tensor) -> Result<Tensor> {
        let scheduled = [&self.gate, &self.up]
            .into_iter()
            .all(|w| matches!(w, QMatMul::QTensor(q) if q.dtype() == GgmlDType::Q4K))
            && matches!(&self.down, QMatMul::QTensor(q)
                if matches!(q.dtype(), GgmlDType::Q4K | GgmlDType::Q6K));
        let has_q2 = [&self.gate, &self.up, &self.down]
            .into_iter()
            .any(|w| matches!(w, QMatMul::QTensor(q) if q.dtype() == GgmlDType::Q2K));
        if x.device().is_cpu() && (scheduled || has_q2) {
            return self.forward_with(x, Self::project_indexed, cpu::silu, Self::project_indexed);
        }
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && (scheduled || has_q2) {
            let project = |weight: &QMatMul, input: &Tensor| {
                if matches!(weight, QMatMul::QTensor(q)
                    if matches!(q.dtype(), GgmlDType::Q2K | GgmlDType::Q4K | GgmlDType::Q6K))
                {
                    weight.forward_cuda_indexed_q8k(&input.contiguous()?)
                } else {
                    forward_matrix(weight, input)
                }
            };
            return self.forward_with(x, project, super::cuda::silu, project);
        }
        self.forward(x)
    }
}

enum FeedForward {
    Dense(Expert),
    Sparse {
        router: Tensor,
        bias: Tensor,
        experts: Vec<Expert>,
        topk: usize,
        normalization: routing::GgufNormalization,
    },
}

fn fold_expert_slots(weighted: &Tensor, topk: usize, hidden: usize) -> Result<Tensor> {
    let weighted = weighted.reshape(((), topk, hidden))?;
    let mut total = weighted.narrow(1, 0, 1)?.squeeze(1)?;
    for slot in 1..topk {
        total = (&total + weighted.narrow(1, slot, 1)?.squeeze(1)?)?;
    }
    Ok(total)
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(expert) => expert.forward_with(
                x,
                forward_dense_gate_up,
                forward_dense_silu,
                forward_dense_down,
            ),
            Self::Sparse {
                router,
                bias,
                experts,
                topk,
                normalization,
            } => {
                let (batch, length, hidden) = x.dims3()?;
                let flat = x.reshape(((), hidden))?;
                let logits = cpu::router(&flat, router)?;
                let (ids, weights) = routing::route_gguf(&logits, bias, *topk, *normalization)?;
                let weights = weights.flatten_all()?;
                // The Q2_K policy uses both GGML's clamp and selected-slot fold.
                let merge_slots = *normalization == routing::GgufNormalization::Clamp;
                let mut output = if merge_slots {
                    let slots = weights.elem_count();
                    if slots > u32::MAX as usize
                        || slots
                            .checked_mul(hidden)
                            .and_then(|n| n.checked_mul(4))
                            .is_none_or(|n| n > isize::MAX as usize)
                    {
                        candle::bail!("LFM2-MoE expert slot scratch exceeds supported dimensions")
                    }
                    Tensor::zeros((slots, hidden), flat.dtype(), flat.device())?
                } else {
                    flat.zeros_like()?
                };
                for (expert, (tokens, slots)) in
                    experts.iter().zip(routing::groups(&ids, experts.len())?)
                {
                    if tokens.is_empty() {
                        continue;
                    }
                    let tokens = Tensor::new(tokens.as_slice(), x.device())?;
                    let slots = Tensor::new(slots.as_slice(), x.device())?;
                    let values = expert.forward_indexed(&flat.index_select(&tokens, 0)?)?;
                    let weighted =
                        values.broadcast_mul(&weights.index_select(&slots, 0)?.unsqueeze(1)?)?;
                    if merge_slots {
                        let indices = slots
                            .unsqueeze(1)?
                            .broadcast_as(weighted.shape())?
                            .contiguous()?;
                        output.scatter_set(&indices, &weighted, 0)?;
                    } else {
                        output = output.index_add(&tokens, &weighted, 0)?;
                    }
                }
                if merge_slots {
                    output = fold_expert_slots(&output, *topk, hidden)?;
                }
                output.reshape((batch, length, hidden))
            }
        }
    }
}

struct Layer {
    mixer: Mixer,
    norm: RmsNorm,
    ffn_norm: RmsNorm,
    ff: FeedForward,
}

pub struct ModelWeights {
    embeddings: Arc<QTensor>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    head: QMatMul,
    metadata: Lfm2MoeGgufMetadata,
    position: usize,
    batch: Option<usize>,
}

fn read_expert<R: Read + Seek>(
    ct: &gguf_file::Content,
    reader: &mut R,
    name: &str,
    expert: usize,
    device: &Device,
) -> Result<QTensor> {
    let info = ct
        .tensor_infos
        .get(name)
        .ok_or_else(|| candle::Error::Msg(format!("missing expert bank {name}")))?;
    let (count, rows, cols) = info.shape.dims3()?;
    if expert >= count {
        candle::bail!("expert index is outside bank")
    }
    let bytes = rows
        .checked_mul(cols)
        .map(|n| n / info.ggml_dtype.block_size())
        .and_then(|n| n.checked_mul(info.ggml_dtype.type_size()))
        .ok_or_else(|| candle::Error::Msg("LFM2-MoE expert byte extent overflow".into()))?;
    let offset = expert
        .checked_mul(bytes)
        .and_then(|n| info.offset.checked_add(n as u64))
        .ok_or_else(|| candle::Error::Msg("LFM2-MoE expert byte offset overflow".into()))?;
    gguf_file::TensorInfo {
        ggml_dtype: info.ggml_dtype,
        shape: (rows, cols).into(),
        offset,
    }
    .read(reader, ct.tensor_data_offset, device)
}

impl ModelWeights {
    /// Retained quantized expert matrices; dense-prefix projections are excluded.
    pub fn quantized_expert_matrices(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| match &layer.ff {
                FeedForward::Sparse { experts, .. } => {
                    experts.iter().map(Expert::quantized_matrices).sum()
                }
                FeedForward::Dense(_) => 0,
            })
            .sum()
    }

    /// Bytes in retained packed routed-expert weights, excluding dense projections.
    pub fn packed_expert_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.ff {
                FeedForward::Sparse { experts, .. } => Some(experts),
                FeedForward::Dense(_) => None,
            })
            .flatten()
            .flat_map(|expert| [&expert.gate, &expert.up, &expert.down])
            .filter_map(|weight| match weight {
                QMatMul::QTensor(tensor) => Some(tensor.storage_size_in_bytes()),
                _ => None,
            })
            .sum()
    }

    pub fn from_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        if !device.is_cpu() && !device.is_cuda() {
            candle::bail!("LFM2-MoE supports CPU and CUDA devices only")
        }
        let metadata = inspect_gguf_metadata(&ct)?;
        let normalization = if metadata.has_q2_experts {
            routing::GgufNormalization::Clamp
        } else {
            routing::GgufNormalization::AddEpsilon
        };
        let file_len = reader.seek(SeekFrom::End(0))?;
        for role in &metadata.roles {
            let info = ct
                .tensor_infos
                .get(&role.name)
                .ok_or_else(|| candle::Error::Msg("validated tensor disappeared".into()))?;
            let end = ct
                .tensor_data_offset
                .checked_add(info.offset)
                .and_then(|n| n.checked_add(role.bytes as u64))
                .ok_or_else(|| candle::Error::Msg("LFM2-MoE payload range overflow".into()))?;
            if end > file_len {
                candle::bail!("truncated LFM2-MoE tensor payload: {}", role.name)
            }
        }
        let h = metadata.embedding_length;
        let head_dim = h / metadata.shared.head_count;
        let rotary = if device.is_cpu() || device.is_cuda() {
            let (cos, sin) = cpu::rotary(
                metadata.context_length,
                head_dim,
                metadata.shared.rope_freq_base,
            )?;
            (cos.to_device(device)?, sin.to_device(device)?)
        } else {
            let theta = (0..head_dim)
                .step_by(2)
                .map(|i| {
                    1f32 / metadata
                        .shared
                        .rope_freq_base
                        .powf(i as f32 / head_dim as f32)
                })
                .collect::<Vec<_>>();
            let theta = Tensor::new(theta.as_slice(), device)?.reshape((1, head_dim / 2))?;
            let positions = Tensor::arange(0u32, metadata.context_length as u32, device)?
                .to_dtype(DType::F32)?
                .reshape((metadata.context_length, 1))?;
            let freqs = positions.matmul(&theta)?;
            (freqs.cos()?, freqs.sin()?)
        };
        let embeddings = Arc::new(ct.tensor(reader, "token_embd.weight", device)?);
        let head = if metadata.shared.tied_output {
            match embeddings.dtype() {
                GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => {
                    QMatMul::Tensor(embeddings.dequantize(device)?.to_dtype(DType::F32)?)
                }
                _ => QMatMul::QTensor(embeddings.clone()),
            }
        } else {
            matrix(ct.tensor(reader, "output.weight", device)?)?
        };
        let mut layers = Vec::with_capacity(metadata.block_count);
        for i in 0..metadata.block_count {
            let prefix = format!("blk.{i}");
            let mixer = Mixer::new(&ct, reader, device, i, &metadata.shared, &rotary)?;
            let norm = RmsNorm::new(
                ct.tensor(reader, &format!("{prefix}.attn_norm.weight"), device)?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?,
                metadata.shared.rms_norm_eps,
            );
            let ffn_norm = RmsNorm::new(
                ct.tensor(reader, &format!("{prefix}.ffn_norm.weight"), device)?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?,
                metadata.shared.rms_norm_eps,
            );
            let ff = if i < metadata.leading_dense_block_count {
                FeedForward::Dense(Expert {
                    gate: matrix(ct.tensor(
                        reader,
                        &format!("{prefix}.ffn_gate.weight"),
                        device,
                    )?)?,
                    up: matrix(ct.tensor(reader, &format!("{prefix}.ffn_up.weight"), device)?)?,
                    down: matrix(ct.tensor(
                        reader,
                        &format!("{prefix}.ffn_down.weight"),
                        device,
                    )?)?,
                })
            } else {
                let router = ct
                    .tensor(reader, &format!("{prefix}.ffn_gate_inp.weight"), device)?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?;
                let bias = ct
                    .tensor(reader, &format!("{prefix}.exp_probs_b.bias"), device)?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?;
                let mut experts = Vec::with_capacity(metadata.expert_count);
                for expert in 0..metadata.expert_count {
                    experts.push(Expert {
                        gate: matrix(read_expert(
                            &ct,
                            reader,
                            &format!("{prefix}.ffn_gate_exps.weight"),
                            expert,
                            device,
                        )?)?,
                        up: matrix(read_expert(
                            &ct,
                            reader,
                            &format!("{prefix}.ffn_up_exps.weight"),
                            expert,
                            device,
                        )?)?,
                        down: matrix(read_expert(
                            &ct,
                            reader,
                            &format!("{prefix}.ffn_down_exps.weight"),
                            expert,
                            device,
                        )?)?,
                    });
                }
                FeedForward::Sparse {
                    router,
                    bias,
                    experts,
                    topk: metadata.expert_used_count,
                    normalization,
                }
            };
            layers.push(Layer {
                mixer,
                norm,
                ffn_norm,
                ff,
            });
        }
        let norm = RmsNorm::new(
            ct.tensor(reader, "token_embd_norm.weight", device)?
                .dequantize(device)?
                .to_dtype(DType::F32)?,
            metadata.shared.rms_norm_eps,
        );
        Ok(Self {
            embeddings,
            layers,
            norm,
            head,
            metadata,
            position: 0,
            batch: None,
        })
    }
    pub fn metadata(&self) -> &Lfm2MoeGgufMetadata {
        &self.metadata
    }
    pub fn vocab_size(&self) -> usize {
        self.metadata.vocab_size
    }
    pub fn clear_cache(&mut self) {
        for layer in &mut self.layers {
            layer.mixer.clear();
        }
        self.position = 0;
        self.batch = None;
    }
    pub fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        let (batch, length) = ids.dims2()?;
        if ids.dtype() != DType::U32
            || batch == 0
            || length == 0
            || ids
                .flatten_all()?
                .to_vec1::<u32>()?
                .iter()
                .any(|&id| id as usize >= self.metadata.vocab_size)
        {
            candle::bail!("quantized LFM2-MoE input requires nonempty U32 IDs within vocabulary")
        }
        self.embeddings
            .embedding(&ids.flatten_all()?.contiguous()?)?
            .reshape((batch, length, self.metadata.embedding_length))
    }
    fn chunk(
        &mut self,
        embeds: &Tensor,
        position: usize,
        observe: &mut impl FnMut(&str, Option<usize>, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let (_, length, _) = embeds.dims3()?;
        let mask = if length == 1 {
            None
        } else {
            Some(crate::utils::build_causal_mask(
                length,
                position,
                embeds.device(),
            )?)
        };
        let mut x = embeds.clone();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let mixer = {
                let norm = forward_norm(&layer.norm, &x)?;
                if index < 3 {
                    observe("mixer_norm", Some(index), &norm)?;
                }
                layer.mixer.forward(&norm, mask.as_ref(), position)?
            };
            if index < 3 {
                observe("mixer_output", Some(index), &mixer)?;
            }
            x = (&x + mixer)?;
            let ffn = {
                let norm = forward_norm(&layer.ffn_norm, &x)?;
                if index < 3 {
                    observe("after_mixer", Some(index), &x)?;
                    observe("ffn_norm", Some(index), &norm)?;
                }
                layer.ff.forward(&norm)?
            };
            if index < 3 {
                observe("ffn_output", Some(index), &ffn)?;
            }
            x = (&x + ffn)?;
            observe("residual", Some(index), &x)?;
        }
        let hidden = self
            .norm
            .forward(&x)?
            .i((.., length - 1, ..))?
            .contiguous()?;
        forward_matrix(&self.head, &hidden)
    }
    pub fn forward_embeds(&mut self, embeds: &Tensor, position: usize) -> Result<Tensor> {
        self.forward_embeds_observed(embeds, position, &mut |_, _, _| Ok(()))
    }

    /// Observe one bounded CPU prefill using the same layer operations as ordinary inference.
    #[doc(hidden)]
    pub fn trace_cpu_prefill(
        &mut self,
        ids: &Tensor,
        observe: impl FnMut(&str, Option<usize>, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        if !ids.device().is_cpu() {
            self.clear_cache();
            candle::bail!("LFM2-MoE trace requires one nonempty CPU prefill chunk");
        }
        self.trace_prefill(ids, observe)
    }

    /// Observe one CPU or CUDA chunk without changing the normal forward operations.
    #[doc(hidden)]
    pub fn trace_prefill(
        &mut self,
        ids: &Tensor,
        mut observe: impl FnMut(&str, Option<usize>, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let result = (|| {
            let (batch, length) = ids.dims2()?;
            let device = ids.device();
            if batch != 1
                || length == 0
                || length > PREFILL_CHUNK
                || !(device.is_cpu() || device.is_cuda())
                || !device.same_device(&self.embeddings.device())
            {
                candle::bail!("LFM2-MoE trace requires one nonempty CPU or CUDA prefill chunk on the model device");
            }
            let embeds = self.embed_tokens(ids)?;
            observe("embeddings", None, &embeds)?;
            self.forward_embeds_observed(&embeds, 0, &mut observe)
        })();
        if result.is_err() {
            self.clear_cache();
        }
        result
    }

    fn forward_embeds_observed(
        &mut self,
        embeds: &Tensor,
        position: usize,
        observe: &mut impl FnMut(&str, Option<usize>, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let result = (|| {
            let (batch, length, h) = embeds.dims3()?;
            let end = position
                .checked_add(length)
                .ok_or_else(|| candle::Error::Msg("LFM2-MoE context overflow".into()))?;
            if batch == 0
                || length == 0
                || h != self.metadata.embedding_length
                || end > self.metadata.context_length
                || (position != 0 && (position != self.position || self.batch != Some(batch)))
                || embeds.dtype() != DType::F32
                || !embeds.device().same_device(&self.embeddings.device())
            {
                candle::bail!("invalid quantized LFM2-MoE input, context, device or cache position")
            }
            if position == 0 {
                self.clear_cache();
            }
            let mut output = None;
            for start in (0..length).step_by(PREFILL_CHUNK) {
                output = Some(self.chunk(
                    &embeds.narrow(1, start, (length - start).min(PREFILL_CHUNK))?,
                    position + start,
                    observe,
                )?);
            }
            self.position = end;
            self.batch = Some(batch);
            output.ok_or_else(|| candle::Error::Msg("empty LFM2-MoE prefill".into()))
        })();
        if result.is_err() {
            self.clear_cache();
        }
        result
    }
    pub fn forward(&mut self, ids: &Tensor, position: usize) -> Result<Tensor> {
        let result = (|| {
            let (batch, length) = ids.dims2()?;
            let end = position
                .checked_add(length)
                .ok_or_else(|| candle::Error::Msg("LFM2-MoE context overflow".into()))?;
            if batch == 0 || length == 0 || end > self.metadata.context_length {
                candle::bail!(
                    "quantized LFM2-MoE input exceeds context before embedding allocation"
                )
            }
            self.forward_embeds(&self.embed_tokens(ids)?, position)
        })();
        if result.is_err() {
            self.clear_cache();
        }
        result
    }
}

fn forward_norm(norm: &RmsNorm, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() {
        return super::cuda::rms_norm(x, norm.weight(), norm.eps() as f32);
    }
    if x.device().is_cpu() {
        cpu::rms_norm(x, norm.weight(), norm.eps() as f32)
    } else {
        norm.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use routing::GgufNormalization;

    fn assert_q2_compatibility_merge(device: &Device) -> Result<()> {
        let one = Tensor::ones((1, 1), DType::F32, device)?;
        let input = Tensor::new(&[[[1f32]], [[2.]]], device)?;
        let run = |normalization| {
            let experts = [1e20f32, -1e20, 1.]
                .into_iter()
                .map(|value| {
                    Ok(Expert {
                        gate: QMatMul::Tensor(one.clone()),
                        up: QMatMul::Tensor(one.clone()),
                        down: QMatMul::Tensor(Tensor::new(&[[value]], device)?),
                    })
                })
                .collect::<Result<_>>()?;
            FeedForward::Sparse {
                router: Tensor::zeros((3, 1), DType::F32, device)?,
                bias: Tensor::new(&[2f32, 0., 1.], device)?,
                experts,
                topk: 3,
                normalization,
            }
            .forward(&input)?
            .flatten_all()?
            .to_vec1::<f32>()
        };
        // Equal weights and biased ranking give slots [0, 2, 1]. Adding the small term
        // between the large opposite terms rounds it away. Expert-ID order preserves it.
        assert_eq!(run(GgufNormalization::Clamp)?, [0., 0.]);
        assert!(run(GgufNormalization::AddEpsilon)?
            .iter()
            .all(|&value| value.is_finite() && value > 0.));

        let slots = Tensor::new(&[[-0.0f32], [0.0]], device)?;
        let single_slot = fold_expert_slots(&slots, 1, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(single_slot[0].to_bits(), (-0.0f32).to_bits());
        Ok(())
    }

    #[test]
    fn cpu_q2_compatibility_merge_uses_original_slot_order() -> Result<()> {
        assert_q2_compatibility_merge(&Device::Cpu)
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_q2_compatibility_merge_uses_original_slot_order() -> Result<()> {
        assert_q2_compatibility_merge(&Device::new_cuda(0)?)
    }

    #[test]
    fn mixed_gguf_uses_cpu_clamp_in_every_sparse_layer() -> Result<()> {
        use crate::models::quantized_lfm2_moe::tests::{fixture, load};

        let model = load(&fixture(6)?, &Device::Cpu)?;
        let mut sparse = model.layers.iter().filter_map(|layer| match &layer.ff {
            FeedForward::Sparse {
                normalization,
                experts,
                ..
            } => Some((*normalization, experts)),
            FeedForward::Dense(_) => None,
        });
        let dtypes = |experts: &[Expert]| {
            experts
                .iter()
                .flat_map(|expert| [&expert.gate, &expert.up, &expert.down])
                .map(|weight| match weight {
                    QMatMul::QTensor(q) => q.dtype(),
                    _ => unreachable!("fixture expert must remain packed"),
                })
                .collect::<Vec<_>>()
        };
        let (mode, first) = sparse.next().expect("mixed sparse layer");
        assert_eq!(mode, GgufNormalization::Clamp);
        assert!(dtypes(first).contains(&GgmlDType::Q2K));
        let (mode, second) = sparse.next().expect("all-Q4 sparse layer");
        assert_eq!(mode, GgufNormalization::Clamp);
        assert_eq!(dtypes(second), [GgmlDType::Q4K; 6]);
        assert!(sparse.next().is_none());

        let legacy = load(&fixture(1)?, &Device::Cpu)?;
        assert!(matches!(
            legacy.layers.last().expect("legacy sparse layer").ff,
            FeedForward::Sparse {
                normalization: GgufNormalization::AddEpsilon,
                ..
            }
        ));
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn dense_q8_0_down_rounds_activation_ties_to_even() -> Result<()> {
        use candle::quantized::QStorage;
        use std::borrow::Cow;

        let block_bytes = GgmlDType::Q8_0.type_size();
        let mut packed = vec![0; 2 * block_bytes];
        for (row, column) in [1, 2].into_iter().enumerate() {
            let offset = row * block_bytes;
            packed[offset..offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            packed[offset + 2 + column] = 1;
        }
        let device = Device::Cpu;
        let storage = QStorage::from_data(Cow::Owned(packed), &device, GgmlDType::Q8_0)?;
        let down = matrix(QTensor::new(storage, (2, 32))?)?;
        let mut row = [0f32; 32];
        row[..3].copy_from_slice(&[127., 2.5, -2.5]);
        for rows in [1, 37] {
            let activations = Tensor::from_vec(row.repeat(rows), (1, rows, 32), &device)?;
            let actual = forward_dense_down(&down, &activations)?;
            assert_eq!(actual.dims(), [1, rows, 2]);
            assert_eq!(
                actual.flatten_all()?.to_vec1::<f32>()?,
                [2., -2.].repeat(rows)
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_dense_q6k_down_matches_cpu_tiled_fold() -> Result<()> {
        let host = Device::Cpu;
        let device = Device::new_cuda(0)?;
        let (width, columns) = (768, 7);
        let weights = Tensor::from_vec(
            (0..columns * width)
                .map(|i| ((i * 37 % 131) as f32 - 65.) / 73.)
                .collect::<Vec<_>>(),
            (columns, width),
            &host,
        )?;
        let packed = QTensor::quantize(&weights, GgmlDType::Q6K)?;
        let gpu = matrix(candle::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::Q6K,
            &packed.data()?,
            vec![columns, width],
            &device,
        )?)?;
        let cpu = matrix(packed)?;
        let bits = |t: Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        for (batch, rows) in [(1, 1), (2, 5)] {
            let input = Tensor::from_vec(
                (0..batch * rows * width)
                    .map(|i| {
                        if i % width < 256 {
                            0.
                        } else {
                            ((i * 29 % 269) as f32 - 134.) / 83.
                        }
                    })
                    .collect::<Vec<_>>(),
                (batch, rows, width),
                &host,
            )?;
            let expected = forward_dense_down(&cpu, &input)?;
            let actual = forward_dense_down(&gpu, &input.to_device(&device)?)?;
            assert_eq!(actual.dims(), [batch, rows, columns]);
            assert_eq!(bits(actual)?, bits(expected)?);
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn cuda_grouped_expert_matches_cpu_indexed_schedules() -> Result<()> {
        let cpu = Device::Cpu;
        let cuda = Device::new_cuda(0)?;
        let tensor = |rows, width, seed| {
            Tensor::from_vec(
                (0..rows * width)
                    .map(|i| ((i * 29 + seed) % 251) as f32 / 251.0 - 0.5)
                    .collect::<Vec<_>>(),
                (rows, width),
                &cpu,
            )
        };
        let quant = |rows, width, seed, dtype| -> Result<(QMatMul, QMatMul)> {
            let host = QTensor::quantize(&tensor(rows, width, seed)?, dtype)?;
            let device = candle::quantized::ggml_file::qtensor_from_ggml(
                dtype,
                &host.data()?,
                vec![rows, width],
                &cuda,
            )?;
            Ok((matrix(host)?, matrix(device)?))
        };
        let bits = |x: Tensor| -> Result<Vec<u32>> {
            Ok(x.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let indexed = |weight: &QMatMul, input: &Tensor| {
            super::cpu::project(weight, input, super::cpu::Projection::Indexed)
        };
        for (gate_up, dtype) in [
            (GgmlDType::Q4K, GgmlDType::Q4K),
            (GgmlDType::Q4K, GgmlDType::Q6K),
            (GgmlDType::Q2K, GgmlDType::Q4K),
            (GgmlDType::Q2K, GgmlDType::Q6K),
        ] {
            let (cg, gg) = quant(256, 512, 7, gate_up)?;
            let (cu, gu) = quant(256, 512, 13, gate_up)?;
            let (cd, gd) = quant(512, 256, 17, dtype)?;
            let host = Expert {
                gate: cg.clone(),
                up: cu.clone(),
                down: cd,
            };
            let device = Expert {
                gate: gg.clone(),
                up: gu.clone(),
                down: gd,
            };
            for rows in [1, 7, 8, 16] {
                let x = tensor(rows, 512, 23)?;
                let expected = bits(host.forward_with(&x, indexed, cpu::silu, indexed)?)?;
                assert_eq!(bits(host.forward_indexed(&x)?)?, expected);
                let gpu_input = x.to_device(&cuda)?;
                for (cpu, gpu) in [(&host.gate, &device.gate), (&host.up, &device.up)] {
                    assert_eq!(
                        bits(gpu.forward_cuda_indexed_q8k(&gpu_input)?)?,
                        bits(indexed(cpu, &x)?)?,
                        "{gate_up:?} projection, gathered rows {rows}"
                    );
                }
                let observed = device.forward_indexed(&gpu_input)?;
                assert_eq!(observed.dims(), [rows, 512]);
                assert_eq!(
                    bits(observed)?,
                    expected,
                    "{gate_up:?}/{dtype:?}, gathered rows {rows}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn indexed_q2_rounds_positive_and_negative_half_ties_to_even() -> Result<()> {
        use candle::quantized::QStorage;
        use std::borrow::Cow;

        let device = &Device::Cpu;
        let width = 256;
        let mut raw = [0u8; 168];
        for (column, block) in raw.chunks_exact_mut(84).enumerate() {
            block[0] = 1;
            block[17 + column] = 1;
            block[80..82].copy_from_slice(&[0, 0x3c]);
        }
        let storage = QStorage::from_data(Cow::Borrowed(&raw), device, GgmlDType::Q2K)?;
        let weight = matrix(QTensor::new(storage, (2, width))?)?;
        #[cfg(feature = "cuda")]
        let cuda = Device::new_cuda(0)?;
        #[cfg(feature = "cuda")]
        let cuda_weight = matrix(candle::quantized::ggml_file::qtensor_from_ggml(
            GgmlDType::Q2K,
            &raw,
            vec![2, width],
            &cuda,
        )?)?;

        let mut rows = vec![0f32; 9 * width];
        for row in rows.chunks_exact_mut(width).skip(1) {
            row[..3].copy_from_slice(&[-127., 2.5, -2.5]);
        }
        let input = Tensor::from_vec(rows, (9, width), device)?;
        for rows in [1, 7, 8] {
            let gathered = input.narrow(0, 1, rows)?;
            let legacy = vec![vec![3., -3.]; rows];
            assert_eq!(
                forward_matrix(&weight, &gathered)?.to_vec2::<f32>()?,
                legacy
            );
            assert_eq!(
                Expert::project_indexed(&weight, &gathered)?.to_vec2::<f32>()?,
                vec![vec![2., -2.]; rows],
                "gathered rows: {rows}"
            );
            #[cfg(feature = "cuda")]
            assert_eq!(
                cuda_weight
                    .forward_cuda_indexed_q8k(&gathered.to_device(&cuda)?.contiguous()?)?
                    .to_vec2::<f32>()?,
                vec![vec![2., -2.]; rows],
                "CUDA gathered rows: {rows}"
            );
            assert_eq!(
                forward_matrix(&weight, &gathered)?.to_vec2::<f32>()?,
                legacy
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn indexed_q2_projection_switches_at_eight_gathered_rows() -> Result<()> {
        use candle::quantized::QStorage;
        use std::borrow::Cow;

        let device = &Device::Cpu;
        let width = 512;
        let mut raw = Vec::new();
        for block in 0..2u16 {
            raw.extend((0..80).map(|i| (29 * i + 47 * block + 5) as u8));
            raw.extend((0x2cd1 + block * 19).to_le_bytes());
            raw.extend((0x2bd3 + block * 13).to_le_bytes());
        }
        let storage = QStorage::from_data(Cow::Owned(raw), device, GgmlDType::Q2K)?;
        let weight = matrix(QTensor::new(storage, (1, width))?)?;
        let values = (0..9 * width)
            .map(|i| (((i % width * 13 + i / width * 17) % 97) as f32 - 48.) / 19.)
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(values, (9, width), device)?;
        let bits = |t: Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        let avx2 = std::is_x86_feature_detected!("avx2");
        // Independent nearest-even quantization and plain dot, with distinct x86
        // lane-FMA and scalar fold results for the authored two-block weight.
        let short = if avx2 && std::is_x86_feature_detected!("fma") {
            [
                0x4216208f, 0x40d1e5ba, 0xc2129c11, 0xc232d55c, 0xc20df055, 0x412e2b14, 0x424d1807,
                0xc1fc1aa3,
            ]
        } else {
            [
                0x4216208f, 0x40d1e5b6, 0xc2129c12, 0xc232d55c, 0xc20df055, 0x412e2b13, 0x424d1808,
                0xc1fc1aa4,
            ]
        };
        for rows in [1, 7] {
            let gathered = input.narrow(0, 1, rows)?;
            assert_eq!(
                bits(Expert::project_indexed(&weight, &gathered)?)?,
                short[..rows]
            );
        }
        let gathered = input.narrow(0, 1, 8)?;
        let observed = bits(Expert::project_indexed(&weight, &gathered)?)?;
        let plain = bits(candle::quantized::with_cpu_quantized_matmul_mode(
            candle::quantized::CpuQuantizedMatmulMode::GenericTiled,
            || weight.forward_ggml_q8_0(&gathered),
        )?)?;
        if avx2 {
            // Independent packed-block fold with a separately rounded F32 epilogue.
            assert_eq!(
                observed,
                [
                    0x4216208f, 0x40d1e5b5, 0xc2129c12, 0xc232d55c, 0xc20df055, 0x412e2b14,
                    0x424d1808, 0xc1fc1aa4,
                ]
            );
            assert_ne!(observed, plain);
        } else {
            assert_eq!(observed, short);
        }
        Ok(())
    }

    #[test]
    fn packed_q2_and_q4_grouping_matches_independent_dense_dot() -> Result<()> {
        let device = &Device::Cpu;
        let width = 256;
        let identity = Tensor::eye(width, DType::F32, device)?;
        let quant = |scale: f64, dtype: GgmlDType| -> Result<QMatMul> {
            let packed = QTensor::quantize(&(&identity * scale)?, dtype)?;
            assert_eq!(
                packed.storage_size_in_bytes(),
                width * width / dtype.block_size() * dtype.type_size()
            );
            let matrix = matrix(packed)?;
            assert!(matches!(&matrix, QMatMul::QTensor(q) if q.dtype() == dtype));
            Ok(matrix)
        };
        let experts = [
            [GgmlDType::Q2K, GgmlDType::Q2K, GgmlDType::Q2K],
            [GgmlDType::Q2K, GgmlDType::Q4K, GgmlDType::Q4K],
            [GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q4K],
        ]
        .into_iter()
        .enumerate()
        .map(|(i, [gate, up, down])| {
            Ok(Expert {
                gate: quant(1., gate)?,
                up: quant(0.5, up)?,
                down: quant((i + 1) as f64, down)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

        let slopes = [1f32, -1., 0.];
        let router = (Tensor::new(&slopes, device)?
            .unsqueeze(1)?
            .broadcast_as((slopes.len(), width))?
            / width as f64)?
            .contiguous()?;
        let bias = Tensor::zeros(slopes.len(), DType::F32, device)?;
        let signs = [1f32, -1., 0.5];
        let input = Tensor::new(&signs, device)?
            .reshape((3, 1))?
            .broadcast_as((3, width))?
            .contiguous()?;
        let routes = [[0, 2], [1, 2], [0, 2]];
        let (ids, _) = routing::route_gguf(
            &input.matmul(&router.t()?)?,
            &bias,
            2,
            GgufNormalization::Clamp,
        )?;
        assert_eq!(
            ids.to_vec2::<u32>()?,
            routes.map(|row| row.map(|i| i as u32))
        );

        // Reference the Q8_K input and dequantized weights with an ordinary F32 dot.
        let project = |weight: &QMatMul, x: &Tensor| -> Result<Tensor> {
            let QMatMul::QTensor(packed) = weight else {
                unreachable!("fixture expert must remain packed");
            };
            // Quantize the selected row's own storage, including nonzero-offset views.
            QTensor::quantize(&x.force_contiguous()?, GgmlDType::Q8K)?
                .dequantize(device)?
                .matmul(&packed.dequantize(device)?.t()?)
        };
        let close = |actual: &Tensor, reference: &Tensor, stage: &str| -> Result<()> {
            let max_abs = (actual - reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                max_abs <= 2e-5,
                "{stage}: maximum grouped Q2_K error {max_abs}; first actual {}, reference {}",
                actual.flatten_all()?.i(0)?.to_scalar::<f32>()?,
                reference.flatten_all()?.i(0)?.to_scalar::<f32>()?
            );
            Ok(())
        };
        let check_dot = |weight: &QMatMul, x: &Tensor, stage: &str| -> Result<Tensor> {
            let expected = project(weight, x)?;
            let packed = Expert::project_indexed(weight, x)?;
            close(&packed, &expected, stage)?;
            Ok(expected)
        };
        let mut rows = Vec::new();
        for (row, route) in routes.into_iter().enumerate() {
            let x = input.narrow(0, row, 1)?;
            let scores = route.map(|i| (1. + (-signs[row] * slopes[i]).exp()).recip());
            let denominator =
                (scores.iter().map(|&v| f64::from(v)).sum::<f64>() as f32).max(1. / 16384.);
            let mut expected = x.zeros_like()?;
            for (id, score) in route.into_iter().zip(scores) {
                let expert = &experts[id];
                let gate = check_dot(&expert.gate, &x, "gate projection")?;
                let gate = (&gate / (gate.neg()?.exp()? + 1.)?)?;
                let hidden = (gate * check_dot(&expert.up, &x, "up projection")?)?;
                let down = check_dot(&expert.down, &hidden, "down projection")?;
                close(&expert.forward_indexed(&x)?, &down, "individual expert")?;
                expected = (&expected + (down * (score / denominator) as f64)?)?;
            }
            rows.push(expected);
        }
        let expected = Tensor::stack(&rows, 1)?;
        assert!(expected.abs()?.max_all()?.to_scalar::<f32>()? > 0.1);
        let grouped = FeedForward::Sparse {
            router,
            bias,
            experts,
            topk: 2,
            normalization: GgufNormalization::Clamp,
        };
        let input = input.reshape((1, 3, width))?;
        close(&grouped.forward(&input)?, &expected, "grouped prefill")?;
        for row in 0..3 {
            close(
                &grouped.forward(&input.narrow(1, row, 1)?)?,
                &expected.narrow(1, row, 1)?,
                "one-row grouped decode",
            )?;
        }
        Ok(())
    }

    #[test]
    fn top_four_quantized_grouping_matches_individual_weighted_experts() -> Result<()> {
        let device = &Device::Cpu;
        let width = 256;
        let slopes = [0.8f32, 0.6, 0.4, 0.2, -0.8, 0.];
        let biases = [0f32, 0., 0., 0.25, 0., -1.];
        let router = (Tensor::new(&slopes, device)?
            .unsqueeze(1)?
            .matmul(&Tensor::ones((1, width), DType::F32, device)?)?
            / width as f64)?;
        let bias = Tensor::new(&biases, device)?;
        let identity = Tensor::eye(width, DType::F32, device)?;
        let experts = (0..slopes.len())
            .map(|i| {
                Ok(Expert {
                    gate: matrix(QTensor::quantize(&identity, GgmlDType::Q4K)?)?,
                    up: matrix(QTensor::quantize(&identity, GgmlDType::Q4K)?)?,
                    down: matrix(QTensor::quantize(
                        &(&identity * (i + 1) as f64)?,
                        GgmlDType::Q6K,
                    )?)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let signs = [1f32, -1., 1.];
        let input = Tensor::new(&signs, device)?
            .reshape((3, 1))?
            .broadcast_as((3, width))?
            .contiguous()?;
        let expected_routes = [[3usize, 0, 1, 2], [3, 4, 2, 1], [3, 0, 1, 2]];
        let (ids, _) = routing::route_gguf(
            &input.matmul(&router.t()?)?,
            &bias,
            4,
            GgufNormalization::AddEpsilon,
        )?;
        assert_eq!(
            ids.to_vec2::<u32>()?,
            expected_routes.map(|row| row.map(|i| i as u32))
        );
        let mut expected_rows = Vec::new();
        for (row, route) in expected_routes.iter().enumerate() {
            let token = input.narrow(0, row, 1)?;
            let scores = route.map(|expert| (1. + (-signs[row] * slopes[expert]).exp()).recip());
            let denom = scores.iter().sum::<f32>() + 1e-6;
            let mut expected = token.zeros_like()?;
            for (&expert, score) in route.iter().zip(scores) {
                expected =
                    (&expected + (experts[expert].forward(&token)? * (score / denom) as f64)?)?;
            }
            expected_rows.push(expected);
        }
        let expected = Tensor::stack(&expected_rows, 1)?;
        let grouped = FeedForward::Sparse {
            router,
            bias,
            experts,
            topk: 4,
            normalization: GgufNormalization::AddEpsilon,
        }
        .forward(&input.reshape((1, 3, width))?)?;
        let error = (&grouped - &expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error.is_finite() && error <= 1e-5, "maximum error {error}");
        Ok(())
    }
}
