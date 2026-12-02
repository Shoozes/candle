//! Crate-private reuse of the existing quantized LFM2 token operators.
use super::*;
#[cfg(feature = "cuda")]
use crate::models::quantized_lfm2_moe::cuda;
use crate::models::quantized_lfm2_moe::{cpu, cpu_attention, project_q4_gemm_gemv};
use candle::quantized::GgmlDType;

fn is_f32_q8_0(weight: &QMatMul, input: &Tensor) -> bool {
    input.dtype() == DType::F32
        && matches!(weight, QMatMul::QTensor(packed) if packed.dtype() == GgmlDType::Q8_0)
}

fn uses_compact_q8_0(weight: &QMatMul, input: &Tensor) -> bool {
    cfg!(target_arch = "x86_64") && input.device().is_cpu() && is_f32_q8_0(weight, input)
}

fn project_shortconv_input(weight: &QMatMul, input: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if input.device().is_cuda() && is_f32_q8_0(weight, input) {
        return weight.forward_ggml_q8_0(&input.contiguous()?);
    }
    project_shortconv(weight, input)
}

fn project_shortconv(weight: &QMatMul, input: &Tensor) -> Result<Tensor> {
    if uses_compact_q8_0(weight, input) {
        // The pinned CPU reference uses compact Q8_0 activations with ties-to-even rounding.
        return weight.forward_ggml_q8_0(input);
    }
    project_q4_gemm_gemv(weight, input, QMatMul::forward)
}

fn project_attention(weight: &QMatMul, input: &Tensor, mode: cpu::Projection) -> Result<Tensor> {
    if uses_compact_q8_0(weight, input) {
        return weight.forward_ggml_q8_0(input);
    }
    cpu::project(weight, input, mode)
}

fn normalize_attention(norm: &RmsNorm, input: &Tensor) -> Result<Tensor> {
    let (weight, epsilon) = norm.weight_and_epsilon();
    cpu::rms_norm(input, weight, epsilon)
}

fn forward_cpu_attention(
    op: &mut AttentionLayer,
    input: &Tensor,
    mask: Option<&Tensor>,
    position: usize,
    observe: impl Fn(&Tensor) -> Result<()> + Copy,
) -> Result<Tensor> {
    let observed = |result: Result<Tensor>| {
        let tensor = result?;
        observe(&tensor)?;
        Ok(tensor)
    };
    op.forward_with(
        input,
        mask,
        position,
        (
            |w, x| observed(project_attention(w, x, cpu::Projection::DenseQ6KSingleRow)),
            |w, x| observed(project_attention(w, x, cpu::Projection::Dense)),
        ),
        (
            |norm, x| observed(normalize_attention(norm, x)),
            |x, cos, sin| observed(candle_nn::rotary_emb::rope(x, cos, sin)),
        ),
        |q, k, v, mask| {
            cpu_attention::forward(q, k, v, mask)?
                .map(|t| observed(Ok(t)))
                .transpose()
        },
    )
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
                forward_cpu_attention(op, x, mask, position, |_| Ok(()))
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
            LayerKind::ShortConv(op) => op.forward_with(
                x,
                position,
                (project_shortconv_input, project_shortconv),
                true,
            ),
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

    fn q8_linear(name: &str, width: usize, rows: usize, packed: Vec<u8>) -> Result<AdaptedLinear> {
        let storage = QStorage::from_data(Cow::Owned(packed), &Device::Cpu, GgmlDType::Q8_0)?;
        let weight = QMatMul::QTensor(Arc::new(QTensor::new(storage, (rows, width))?));
        AdaptedLinear::new(name.to_owned(), weight)
    }

    fn q8_projection(
        name: &str,
        width: usize,
        rows: usize,
        weights: &[(usize, usize)],
    ) -> Result<AdaptedLinear> {
        let block_size = GgmlDType::Q8_0.block_size();
        let block_bytes = GgmlDType::Q8_0.type_size();
        let blocks_per_row = width / block_size;
        let mut packed = vec![0; rows * blocks_per_row * block_bytes];
        for &(row, col) in weights {
            let offset = (row * blocks_per_row + col / block_size) * block_bytes;
            packed[offset..offset + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // F16 scale 1.
            packed[offset + 2 + col % block_size] = 1;
        }
        q8_linear(name, width, rows, packed)
    }

    #[test]
    fn q8_shortconv_rounds_ties_to_even_in_both_projections() -> Result<()> {
        let in_proj = q8_projection(
            "shortconv.in_proj",
            WIDTH,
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
        let out_proj = q8_projection("shortconv.out_proj", WIDTH, WIDTH, &[(0, 0), (1, 1)])?;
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

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_shortconv_input_projection_matches_cpu() -> Result<()> {
        let block_bytes = GgmlDType::Q8_0.type_size();
        let mut packed = vec![0; 2 * block_bytes];
        for (index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[3 + index] = 1;
        }
        let weight = |device| -> Result<_> {
            let storage = QStorage::from_data(Cow::Borrowed(&packed), device, GgmlDType::Q8_0)?;
            Ok(QMatMul::QTensor(Arc::new(QTensor::new(
                storage,
                (2, WIDTH),
            )?)))
        };
        let cpu = weight(&Device::Cpu)?;
        let device = Device::new_cuda(0)?;
        let gpu = weight(&device)?;
        let mut values = vec![0f32; 37 * WIDTH];
        for (index, row) in values.chunks_exact_mut(WIDTH).enumerate() {
            if index % 3 != 1 {
                row[..3].copy_from_slice(&[127., 2.5 + index as f32, -2.5]);
            }
        }
        let prefill = Tensor::from_vec(values, (1, 37, WIDTH), &Device::Cpu)?;
        for rows in [1, 3, 37] {
            let input = prefill.narrow(1, 0, rows)?;
            let expected = project_shortconv_input(&cpu, &input)?;
            let actual = project_shortconv_input(&gpu, &input.to_device(&device)?)?;
            assert_eq!(actual.dims3()?, (1, rows, 2));
            assert_eq!(bits(&expected)?, bits(&actual.to_device(&Device::Cpu)?)?);
        }
        let one = prefill.narrow(1, 0, 1)?.to_device(&device)?;
        let generic = project_shortconv(&gpu, &one)?.to_device(&Device::Cpu)?;
        assert_eq!(generic.flatten_all()?.to_vec1::<f32>()?, [3., -3.]);
        Ok(())
    }

    fn attention_fixture(
        weights: [AdaptedLinear; 4],
        norms: [RmsNorm; 2],
        heads: (usize, usize),
    ) -> Result<AttentionLayer> {
        let [wq, wk, wv, wo] = weights;
        let [q_norm, k_norm] = norms;
        let head_dim = 64;
        let (cos, sin) = cpu::rotary(512, head_dim, 10_000_000.)?;
        Ok(AttentionLayer {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            n_head: heads.0,
            n_kv_head: heads.1,
            head_dim,
            cos,
            sin,
            neg_inf: Tensor::new(f32::NEG_INFINITY, &Device::Cpu)?,
            kv_cache: None,
            span_attn: tracing::Span::none(),
            span_rot: tracing::Span::none(),
        })
    }

    fn bits(value: &Tensor) -> Result<Vec<u32>> {
        Ok(value
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn cache(mixer: &Mixer) -> &(Tensor, Tensor) {
        let LayerKind::Attention(layer) = &mixer.0 else {
            panic!("expected attention fixture");
        };
        layer.kv_cache.as_ref().expect("populated KV cache")
    }

    fn f32_norm(data: Vec<u8>) -> Result<RmsNorm> {
        let storage = QStorage::from_data(Cow::Owned(data), &Device::Cpu, GgmlDType::F32)?;
        RmsNorm::from_qtensor(QTensor::new(storage, 64)?, 1e-5)
    }

    #[test]
    fn q8_attention_uses_compact_projections_for_prefill_and_decode() -> Result<()> {
        use candle::quantized::{with_cpu_quantized_matmul_mode, CpuQuantizedMatmulMode};

        let width = 256;
        let mut row = vec![0.; width];
        row[..3].copy_from_slice(&[127., 2.5, -2.5]);
        row[32] = 1016.;
        let selector = q8_projection("selector", width, 16, &[(0, 1), (1, 2)])?;
        let vnni = std::env::var("MISTRALRS_FORCE_AVX2").as_deref() != Ok("1")
            && ((std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vnni"))
                || std::is_x86_feature_detected!("avxvnni"));
        for rows in [37, 1] {
            let input = Tensor::from_vec(row.repeat(rows), (1, rows, width), &Device::Cpu)?;
            for mode in [cpu::Projection::DenseQ6KSingleRow, cpu::Projection::Dense] {
                let output = selector.forward_with(&input, |w, x| project_attention(w, x, mode))?;
                for values in output.squeeze(0)?.to_vec2::<f32>()? {
                    assert_eq!(&values[..2], &[2., -2.]);
                }
            }
            let generic =
                with_cpu_quantized_matmul_mode(CpuQuantizedMatmulMode::GenericTiled, || {
                    selector.forward(&input)
                })?;
            assert_eq!(&generic.squeeze(0)?.to_vec2::<f32>()?[0][..2], &[3., -3.]);
            if vnni {
                let auto = selector.forward(&input)?;
                assert_eq!(&auto.squeeze(0)?.to_vec2::<f32>()?[0][..2], &[0., 0.]);
            }
        }
        println!("Q8_0 selector VNNI Auto control exercised={vnni} rows=37,1");

        let norm = || f32_norm(1f32.to_le_bytes().repeat(64));
        let mut explicit = attention_fixture(
            [
                q8_projection("q", width, width, &[(0, 1), (1, 2), (64, 1)])?,
                q8_projection("k", width, 64, &[(0, 1), (1, 2)])?,
                q8_projection("v", width, 64, &[(0, 1), (1, 2), (3, 33)])?,
                q8_projection("o", width, width, &[(0, 0), (1, 1), (2, 64), (3, 3)])?,
            ],
            [norm()?, norm()?],
            (4, 1),
        )?;
        let mut mixer = Mixer(LayerKind::Attention(explicit.clone()));
        let mut prompt = Vec::with_capacity(37 * width);
        for index in 0..37 {
            row[1] = 2.5 + (index % 7) as f32;
            row[2] = -(3.5 + (index % 5) as f32);
            row[33] = 61. + (index % 4) as f32;
            prompt.extend_from_slice(&row);
        }
        let prompt = Tensor::from_vec(prompt, (1, 37, width), &Device::Cpu)?;
        let mask = crate::utils::build_causal_mask(37, 0, &Device::Cpu)?;
        let decode = Tensor::from_vec(row, (1, 1, width), &Device::Cpu)?;
        let mut prefill = Vec::new();
        for (input, mask, position, cache_rows) in
            [(&prompt, Some(&mask), 0, 37), (&decode, None, 37, 38)]
        {
            let actual = mixer.forward(input, mask, position)?;
            let expected = explicit.forward_with(
                input,
                mask,
                position,
                (QMatMul::forward_ggml_q8_0, QMatMul::forward_ggml_q8_0),
                (normalize_attention, candle_nn::rotary_emb::rope),
                cpu_attention::forward,
            )?;
            let actual_bits = bits(&actual)?;
            assert_eq!(actual_bits, bits(&expected)?);
            let (k, v) = cache(&mixer);
            let (expected_k, expected_v) = explicit.kv_cache.as_ref().expect("reference KV cache");
            assert_eq!(k.dims4()?, (1, 1, cache_rows, 64));
            assert_eq!(v.dims4()?, (1, 1, cache_rows, 64));
            assert_eq!(bits(k)?, bits(expected_k)?);
            assert_eq!(bits(v)?, bits(expected_v)?);
            if position == 0 {
                prefill = actual_bits;
            } else {
                mixer.clear();
                let uncached = mixer.forward(input, None, position)?;
                assert_ne!(actual_bits, bits(&uncached)?);
            }
        }
        mixer.clear();
        assert_eq!(bits(&mixer.forward(&prompt, Some(&mask), 0)?)?, prefill);
        Ok(())
    }

    #[test]
    #[ignore = "requires the retained QAD-Q2 layer 2 operands and GGML replay"]
    fn retained_qad_q2_attention_prefill_matches_ggml_checkpoints() -> Result<()> {
        use std::path::PathBuf;

        let root = std::env::var_os("CANDLE_QAD_Q2_ATTENTION_REPLAY")
            .map(PathBuf::from)
            .ok_or_else(|| candle::Error::Msg("set CANDLE_QAD_Q2_ATTENTION_REPLAY".into()))?;
        let input = root.join("inputs");
        let reference = root.join("reference");
        let dims = (37, 2048);
        let load = |name: &str, rows| {
            let data = std::fs::read(input.join(format!("attn_{name}.bin")))?;
            let expected =
                rows * dims.1 / GgmlDType::Q8_0.block_size() * GgmlDType::Q8_0.type_size();
            if data.len() != expected {
                candle::bail!("invalid Q8_0 extent for {name}");
            }
            q8_linear(name, dims.1, rows, data)
        };
        let norm =
            |name: &str| f32_norm(std::fs::read(input.join(format!("attn_{name}_norm.bin")))?);
        let layer = attention_fixture(
            [
                load("q", 2048)?,
                load("k", 512)?,
                load("v", 512)?,
                load("output", 2048)?,
            ],
            [norm("q")?, norm("k")?],
            (32, 8),
        )?;
        let bytes = std::fs::read(input.join("norm.f32"))?;
        if bytes.len() != dims.0 * dims.1 * 4 {
            candle::bail!("invalid retained normalized input extent");
        }
        let floats = bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(floats, (1, dims.0, dims.1), &Device::Cpu)?;
        let mask = crate::utils::build_causal_mask(dims.0, 0, &Device::Cpu)?;
        let compare = |name: &str, value: &Tensor| -> Result<()> {
            let expected = std::fs::read(reference.join(format!("{name}.f32")))?;
            let actual = bits(value)?
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            assert_eq!(actual.len(), expected.len(), "{name} extent");
            assert!(
                actual == expected,
                "{name} first differing float: {:?}",
                actual
                    .chunks_exact(4)
                    .zip(expected.chunks_exact(4))
                    .position(|(a, b)| a != b)
            );
            Ok(())
        };

        // Also check the ordinary Mixer entry point for the saved attention output.
        let mut mixer = Mixer(LayerKind::Attention(layer.clone()));
        compare("attention", &mixer.forward(&input, Some(&mask), 0)?)?;
        let stages = [
            "q",
            "k",
            "v",
            "q_norm",
            "k_norm",
            "q_rope",
            "k_rope",
            "context",
            "attention",
        ];
        let next = std::cell::Cell::new(0);
        forward_cpu_attention(&mut layer.clone(), &input, Some(&mask), 0, |tensor| {
            let index = next.get();
            let name = stages
                .get(index)
                .expect("unexpected CPU attention checkpoint");
            next.set(index + 1);
            if (3..=7).contains(&index) {
                compare(name, &tensor.transpose(1, 2)?.contiguous()?)
            } else {
                compare(name, tensor)
            }
        })?;
        assert_eq!(next.get(), stages.len());
        println!(
            "retained QAD-Q2 CPU dispatch: 9 exact checkpoints and 75776 exact Mixer output values"
        );
        Ok(())
    }
}
