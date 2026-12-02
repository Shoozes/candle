//! Crate-private reuse of the existing quantized LFM2 token operators.
use super::*;
#[cfg(feature = "cuda")]
use crate::models::quantized_lfm2_moe::cuda;
use crate::models::quantized_lfm2_moe::{cpu, cpu_attention, project_q4_gemm_gemv};
use candle::quantized::GgmlDType;

fn project_shortconv(weight: &QMatMul, input: &Tensor) -> Result<Tensor> {
    if cfg!(target_arch = "x86_64")
        && input.device().is_cpu()
        && input.dtype() == DType::F32
        && matches!(weight, QMatMul::QTensor(packed) if packed.dtype() == GgmlDType::Q8_0)
    {
        // The pinned CPU reference uses compact Q8_0 activations with ties-to-even rounding.
        return weight.forward_ggml_q8_0(input);
    }
    project_q4_gemm_gemv(weight, input, QMatMul::forward)
}

pub(crate) struct Mixer(LayerKind);

impl Mixer {
    pub(crate) fn new<R: Read + Seek>(
        ct: &gguf_file::Content,
        reader: &mut R,
        device: &Device,
        layer: usize,
        metadata: &Lfm2GgufMetadata,
        rotary: &(Tensor, Tensor),
    ) -> Result<Self> {
        let prefix = format!("blk.{layer}");
        let mut linear = |name: &str| -> Result<AdaptedLinear> {
            let key = format!("{prefix}.{name}.weight");
            let weight = ct.tensor(reader, &key, device)?;
            let matrix = match weight.dtype() {
                GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => {
                    QMatMul::Tensor(weight.dequantize(device)?.to_dtype(DType::F32)?)
                }
                _ => QMatMul::QTensor(Arc::new(weight)),
            };
            AdaptedLinear::new(key, matrix)
        };
        let kv = *metadata
            .head_count_kv
            .get(layer)
            .ok_or_else(|| candle::Error::Msg("LFM2 mixer layer is outside metadata".into()))?;
        let kind = if kv == 0 {
            let in_proj = linear("shortconv.in_proj")?;
            let out_proj = linear("shortconv.out_proj")?;
            let conv = ct
                .tensor(reader, &format!("{prefix}.shortconv.conv.weight"), device)?
                .dequantize(device)?
                .to_dtype(DType::F32)?;
            LayerKind::ShortConv(ShortConvLayer {
                in_proj,
                out_proj,
                conv,
                l_cache: metadata.shortconv_l_cache,
                cache: None,
            })
        } else {
            let wq = linear("attn_q")?;
            let wk = linear("attn_k")?;
            let wv = linear("attn_v")?;
            let wo = linear("attn_output")?;
            let q_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_q_norm.weight"), device)?,
                metadata.rms_norm_eps,
            )?;
            let k_norm = RmsNorm::from_qtensor(
                ct.tensor(reader, &format!("{prefix}.attn_k_norm.weight"), device)?,
                metadata.rms_norm_eps,
            )?;
            LayerKind::Attention(AttentionLayer {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                n_head: metadata.head_count,
                n_kv_head: kv,
                head_dim: metadata.embedding_length / metadata.head_count,
                cos: rotary.0.clone(),
                sin: rotary.1.clone(),
                neg_inf: Tensor::new(f32::NEG_INFINITY, device)?,
                kv_cache: None,
                span_attn: tracing::span!(tracing::Level::TRACE, "lfm2-moe-attn"),
                span_rot: tracing::span!(tracing::Level::TRACE, "lfm2-moe-rope"),
            })
        };
        Ok(Self(kind))
    }

    pub(crate) fn forward(
        &mut self,
        x: &Tensor,
        mask: Option<&Tensor>,
        position: usize,
    ) -> Result<Tensor> {
        match &mut self.0 {
            LayerKind::Attention(op) if x.device().is_cpu() => {
                let project = |weight: &QMatMul, input: &Tensor| {
                    cpu::project(weight, input, cpu::Projection::Dense)
                };
                let project_qkv = |weight: &QMatMul, input: &Tensor| {
                    cpu::project(weight, input, cpu::Projection::DenseQ6KSingleRow)
                };
                op.forward_with(
                    x,
                    mask,
                    position,
                    (project_qkv, project),
                    (
                        |norm: &RmsNorm, input: &Tensor| {
                            let (weight, epsilon) = norm.weight_and_epsilon();
                            cpu::rms_norm(input, weight, epsilon)
                        },
                        candle_nn::rotary_emb::rope,
                    ),
                    cpu_attention::forward,
                )
            }
            #[cfg(feature = "cuda")]
            LayerKind::Attention(op) if x.device().is_cuda() => op.forward_with(
                x,
                mask,
                position,
                (cuda::project_qkv, |weight, input| {
                    project_q4_gemm_gemv(weight, input, QMatMul::forward)
                }),
                (
                    |norm: &RmsNorm, input: &Tensor| {
                        let (weight, epsilon) = norm.weight_and_epsilon();
                        cuda::rms_norm(input, weight, epsilon)
                    },
                    cuda::rope,
                ),
                crate::models::quantized_lfm2_moe::cuda_attention::forward,
            ),
            LayerKind::Attention(op) => op.forward(x, mask, position),
            LayerKind::ShortConv(op) => op.forward_with(x, position, project_shortconv, true),
        }
    }

    pub(crate) fn clear(&mut self) {
        match &mut self.0 {
            LayerKind::Attention(op) => op.kv_cache = None,
            LayerKind::ShortConv(op) => op.cache = None,
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use candle::quantized::{QStorage, QTensor};
    use std::borrow::Cow;

    const WIDTH: usize = 32;

    fn q8_projection(name: &str, rows: usize, weights: &[(usize, usize)]) -> Result<AdaptedLinear> {
        let block_bytes = GgmlDType::Q8_0.type_size();
        let mut packed = vec![0; rows * block_bytes];
        for &(row, col) in weights {
            let offset = row * block_bytes;
            packed[offset..offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // F16 scale 1.
            packed[offset + 2 + col] = 1;
        }
        let storage = QStorage::from_data(Cow::Owned(packed), &Device::Cpu, GgmlDType::Q8_0)?;
        let weight = QMatMul::QTensor(Arc::new(QTensor::new(storage, (rows, WIDTH))?));
        AdaptedLinear::new(name.to_owned(), weight)
    }

    #[test]
    fn q8_shortconv_rounds_ties_to_even_in_both_projections() -> Result<()> {
        let in_proj = q8_projection(
            "shortconv.in_proj",
            3 * WIDTH,
            &[
                (0, 0),
                (1, 1),
                (WIDTH, 2),
                (WIDTH + 1, 2),
                (2 * WIDTH, 2),
                (2 * WIDTH + 1, 2),
            ],
        )?;
        let out_proj = q8_projection("shortconv.out_proj", WIDTH, &[(0, 0), (1, 1)])?;
        let mut taps = [[0f32; 3]; WIDTH];
        taps[0][2] = 1.;
        taps[1][2] = 1.25;
        let mut mixer = Mixer(LayerKind::ShortConv(ShortConvLayer {
            in_proj,
            out_proj,
            conv: Tensor::new(&taps, &Device::Cpu)?,
            l_cache: 3,
            cache: None,
        }));
        let mut row = [0f32; WIDTH];
        row[..3].copy_from_slice(&[127., 2.5, 1.]);
        let prefill = Tensor::new(&[[row; 37]], &Device::Cpu)?;
        let decode = prefill.narrow(1, 0, 1)?;
        let mut expected = [0f32; WIDTH];
        // Input B[1] rounds 2.5 to 2. The gate scales it back to a second 2.5 tie.
        expected[..2].copy_from_slice(&[127., 2.]);
        for (input, position, rows) in [(&prefill, 0, 37), (&decode, 37, 1)] {
            let output = mixer.forward(input, None, position)?;
            assert_eq!(output.dims3()?, (1, rows, WIDTH));
            assert_eq!(
                output.flatten_all()?.to_vec1::<f32>()?,
                expected.repeat(rows)
            );
        }
        Ok(())
    }
}
