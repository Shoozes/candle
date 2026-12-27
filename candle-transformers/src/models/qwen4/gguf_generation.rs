//! Decision-only vocabulary projection for packed GGUF generation.
//! Direct forward and trace calls always request every vocabulary row.
use super::*;
use crate::models::qwen4::{
    json_object::{JsonCompletion, JsonObjectConstraint, MAX_JSON_TOKENS},
    model::serial::{generate_steps_with_refusal, select_token, GenerationStep},
    tokenizer::Tokenizer,
};

/// Exact prefix use within a single trusted session. No generated answer
/// or decision logits are cached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct PromptCacheStats {
    pub reused_tokens: usize,
    pub computed_tokens: usize,
    pub retained_tokens: usize,
}

// Leave at least one whole chunk for the changing question and the
// partial final chunk for the vocabulary decision.
fn checkpoint_end(len: usize, chunk: usize) -> usize {
    len.saturating_sub(chunk) / chunk * chunk
}

fn can_resume(prefix: &[u32], prompt: &[u32]) -> bool {
    !prefix.is_empty() && prefix.len() < prompt.len() && prompt.starts_with(prefix)
}

/// Successful vocabulary projections since session start or reset.
/// Byte counts describe tensor payloads at the output head, excluding the weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct OutputProjectionStats {
    pub calls: usize,
    pub rows: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

fn decision_row(mixed: &Tensor) -> Result<Tensor> {
    let last = mixed
        .dim(0)?
        .checked_sub(1)
        .ok_or_else(|| Error::msg("qwen4 GGUF: empty output mixer"))?;
    if last == 0 {
        // A single-token mixer already produces a fresh one-row tensor.
        return Ok(mixed.clone());
    }
    // A contiguous narrow still shares every prompt row. Device copies
    // transfer the whole backing storage, so isolate the final row first.
    mixed.narrow(0, last, 1)?.force_contiguous()
}

impl OutputProjectionStats {
    pub(super) fn project(&mut self, output: &Projection, input: &Tensor) -> Result<Tensor> {
        let logits = output.forward(input)?;
        require_finite(&logits, "GGUF final logits")?;
        let bytes = |t: &Tensor| -> Result<u64> {
            let len = memory::product(&[t.elem_count(), t.dtype().size_in_bytes()])?;
            u64::try_from(len).map_err(Error::wrap)
        };
        // The pinned geometry and admitted context bound these totals.
        self.calls += 1;
        self.rows += logits.dim(0)?;
        self.input_bytes += bytes(input)?;
        self.output_bytes += bytes(&logits)?;
        Ok(logits)
    }

    #[cfg(test)]
    fn decide(
        &mut self,
        output: &Projection,
        mixed: &Tensor,
        step: GenerationStep,
        observe: impl FnOnce(&Tensor) -> Result<()>,
    ) -> Result<Option<u32>> {
        self.decide_with(output, mixed, step, |logits| {
            select_token(logits, observe).map(Some)
        })
    }

    fn decide_with(
        &mut self,
        output: &Projection,
        mixed: &Tensor,
        step: GenerationStep,
        select: impl FnOnce(&Tensor) -> Result<Option<u32>>,
    ) -> Result<Option<u32>> {
        // Preserve the full mixer and validate every row, including prompt
        // rows that never need a vocabulary distribution.
        require_finite(mixed, "GGUF output mixer")?;
        if step == GenerationStep::Prefill {
            return Ok(None);
        }
        let logits = self.project(output, &decision_row(mixed)?)?;
        select(&logits)
    }
}

impl Session<'_> {
    pub fn output_projection_stats(&self) -> OutputProjectionStats {
        self.projections
    }

    pub fn generate(&mut self, prompt: &[u32], max_new_tokens: usize) -> Result<Generation> {
        self.generate_observed(prompt, max_new_tokens, |_| Ok(()))
    }

    pub fn generate_observed(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        observe: impl FnMut(&Tensor) -> Result<()>,
    ) -> Result<Generation> {
        self.generate_observed_with_expert_reads(prompt, max_new_tokens, observe)
            .map(|(generation, _)| generation)
    }

    pub fn generate_observed_with_expert_reads(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        observe: impl FnMut(&Tensor) -> Result<()>,
    ) -> Result<(Generation, ExpertReads)> {
        self.generate_observed_with_stats(prompt, max_new_tokens, observe)
            .map(|(generation, stats)| (generation, stats.expert_reads))
    }

    pub fn generate_observed_with_stats(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        observe: impl FnMut(&Tensor) -> Result<()>,
    ) -> Result<(Generation, GenerationStats)> {
        self.generate_observed_with_tokens(prompt, max_new_tokens, observe, |_| Ok(()))
    }

    /// Observe the actual greedy choice after argmax, including a stop token.
    /// No token event is emitted for intermediate prefill chunks.
    pub fn generate_observed_with_tokens(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        mut observe: impl FnMut(&Tensor) -> Result<()>,
        mut selected: impl FnMut(u32) -> Result<()>,
    ) -> Result<(Generation, GenerationStats)> {
        self.generate_with_decision(prompt, max_new_tokens, false, |logits| {
            let token = select_token(logits, &mut observe)?;
            selected(token)?;
            Ok(Some(token))
        })
        .map(|(generation, stats, _)| (generation, stats))
    }

    /// Constrain greedy selection to one raw JSON object and a real stop token.
    /// Every request owns a fresh grammar. Prefix caching is excluded.
    pub fn generate_json_object_observed_with_stats(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        tokenizer: &Tokenizer,
        mut observe: impl FnMut(&Tensor) -> Result<()>,
    ) -> Result<(Generation, GenerationStats, JsonCompletion)> {
        if max_new_tokens > MAX_JSON_TOKENS || self.prompt_stats.is_some() {
            bail!("qwen4 JSON object: requires at most 256 decisions and no prefix reuse")
        }
        let mut constraint = JsonObjectConstraint::default();
        let (generation, stats, refused) =
            self.generate_with_decision(prompt, max_new_tokens, true, |logits| {
                let row = logits.get(
                    logits
                        .dim(0)?
                        .checked_sub(1)
                        .ok_or_else(|| Error::msg("qwen4 JSON object: empty logits"))?,
                )?;
                observe(&row)?;
                constraint.choose_token(&row, tokenizer)
            })?;
        let completion = constraint.finish(&generation, refused, max_new_tokens)?;
        Ok((generation, stats, completion))
    }

    fn generate_with_decision(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        allow_refusal: bool,
        mut select: impl FnMut(&Tensor) -> Result<Option<u32>>,
    ) -> Result<(Generation, GenerationStats, bool)> {
        self.limits
            .validate_generation(prompt.len(), max_new_tokens)?;
        if self.position() != 0 {
            bail!("qwen4 GGUF generation: reset the session before starting a new prompt")
        }
        if prompt.iter().any(|&id| id as usize >= self.head.vocab) {
            bail!("qwen4 GGUF generation: prompt token outside the vocabulary")
        }
        let mut stats = GenerationStats::default();
        // Validate the complete request before touching the saved state.
        // On a miss, drop the old pages before extending a different prompt.
        let mut checkpoint = self
            .checkpoint
            .take()
            .filter(|(ids, _)| can_resume(ids, prompt));
        if let Some((_, saved)) = &checkpoint {
            self.decoder.resume(saved);
        }
        let reused = self.position();
        let target = if self.prompt_stats.is_some() {
            checkpoint_end(prompt.len(), self.limits.max_chunk_tokens)
        } else {
            0
        };
        let (generation, refused) = generate_steps_with_refusal(
            &prompt[reused..],
            max_new_tokens,
            self.limits.max_chunk_tokens,
            allow_refusal,
            |tokens, step| {
                let token = self.with_output(
                    tokens,
                    false,
                    |_, _, _| {},
                    |output, mixed, projections| {
                        projections.decide_with(output, mixed, step, &mut select)
                    },
                )?;
                if step == GenerationStep::Prefill && self.position() == target {
                    checkpoint = Some((prompt[..target].to_vec(), self.decoder.checkpoint()));
                }
                let (total, route_rows, dispatches) = if step != GenerationStep::Decode {
                    (
                        &mut stats.expert_reads.prefill_bytes,
                        &mut stats.ternary_prefill_route_rows,
                        &mut stats.ternary_prefill_dispatches,
                    )
                } else {
                    (
                        &mut stats.expert_reads.decode_bytes,
                        &mut stats.ternary_decode_route_rows,
                        &mut stats.ternary_decode_dispatches,
                    )
                };
                *total = total
                    .checked_add(self.decoder.expert_read_bytes() as u64)
                    .ok_or_else(|| {
                        Error::msg("qwen4 GGUF generation: expert byte count overflow")
                    })?;
                let ternary = self.decoder.ternary_activity();
                *route_rows += ternary.route_rows;
                *dispatches += ternary.dispatches;
                Ok((token, 0))
            },
        )?;
        if let Some(report) = &mut self.prompt_stats {
            *report = PromptCacheStats {
                reused_tokens: reused,
                computed_tokens: prompt.len() - reused,
                retained_tokens: checkpoint.as_ref().map_or(0, |(ids, _)| ids.len()),
            };
            self.checkpoint = checkpoint;
        }
        Ok((generation, stats, refused))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::quantized::QTensor;
    use candle::Device;

    #[test]
    fn prefix_matches_only_exact_complete_chunks_with_a_decision_left() {
        for n in 0..=512 {
            let end = checkpoint_end(n, 64);
            assert!(end.is_multiple_of(64));
            if end > 0 {
                assert!((64..128).contains(&(n - end)));
            }
        }
        let mut prompt = vec![1; 129];
        let ids = prompt[..64].to_vec();
        assert!(can_resume(&ids, &prompt));
        assert!(!can_resume(&ids, &ids));
        assert!(!can_resume(&ids, &ids[..63]));
        prompt[64] = 3;
        assert!(can_resume(&ids, &prompt));
        prompt[63] = 2;
        assert!(!can_resume(&ids, &prompt));
        assert!(!can_resume(&[], &prompt));
    }

    #[test]
    fn decision_upload_contains_only_the_last_mixer_row() -> Result<()> {
        for rows in 1..=5 {
            let data: Vec<_> = (0..rows * 32).map(|i| i as f32).collect();
            let mixed = Tensor::from_slice(&data, (rows, 32), &Device::Cpu)?;
            let input = decision_row(&mixed)?;
            assert_eq!(input.dims(), [1, 32]);
            let (storage, layout) = input.storage_and_layout();
            assert_eq!(layout.start_offset(), 0);
            let candle::Storage::Cpu(cpu) = &*storage else {
                panic!("mixer row must stay on CPU until projection");
            };
            assert_eq!(cpu.as_slice::<f32>()?, &data[data.len() - 32..]);
        }
        Ok(())
    }

    #[test]
    fn packed_cpu_projects_only_decisions_and_keeps_the_full_row_bits() -> Result<()> {
        let matrix = |rows: usize| {
            let data: Vec<_> = (0..rows * 256)
                .map(|i| ((i * 11 + i / 256) % 37) as f32 / 17.0 - 1.0)
                .collect();
            Tensor::from_vec(data, (rows, 256), &Device::Cpu)
        };
        let mixed = matrix(5)?;
        for dtype in [GgmlDType::Q8_0, GgmlDType::Q6K] {
            let head = Projection::gguf(QTensor::quantize(&matrix(32)?, dtype)?);
            let mut stats = OutputProjectionStats::default();
            let full = stats.project(&head, &mixed)?;
            assert_eq!(full.dims(), &[5, 32]);
            assert_eq!(stats.rows, 5);
            let mut stats = OutputProjectionStats::default();
            assert!(stats
                .decide(&head, &mixed, GenerationStep::Prefill, |_| panic!(
                    "unused row"
                ))?
                .is_none());
            assert_eq!(stats, OutputProjectionStats::default());
            for (step, input, index) in [
                (GenerationStep::PromptEnd, mixed.clone(), 4),
                (GenerationStep::Decode, mixed.narrow(0, 0, 1)?, 0),
            ] {
                let expected = full.get(index)?;
                let id = stats.decide(&head, &input, step, |row| {
                    assert_eq!(
                        row.to_vec1::<f32>()?
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .to_vec1::<f32>()?
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>()
                    );
                    Ok(())
                })?;
                assert_eq!(id, Some(expected.argmax(0)?.to_scalar::<u32>()?));
            }
            assert_eq!(
                stats,
                OutputProjectionStats {
                    calls: 2,
                    rows: 2,
                    input_bytes: 2048,
                    output_bytes: 256
                }
            );
        }
        Ok(())
    }

    #[test]
    fn skipped_rows_and_projected_logits_must_be_finite() -> Result<()> {
        let cpu = &Device::Cpu;
        let weights = Tensor::ones((32, 256), DType::F32, cpu)?;
        let head = Projection::gguf(QTensor::quantize(&weights, GgmlDType::Q8_0)?);
        let mut values = vec![1f32; 512];
        values[0] = f32::NAN;
        let mixed = Tensor::from_vec(values, (2, 256), cpu)?;
        let mut stats = OutputProjectionStats::default();
        for step in [GenerationStep::Prefill, GenerationStep::PromptEnd] {
            let err = stats
                .decide(&head, &mixed, step, |_| panic!("non-finite input"))
                .unwrap_err();
            assert!(err.to_string().contains("non-finite GGUF output mixer"));
        }
        let bad = Projection::matmul(&Tensor::new(&[[f32::INFINITY]], cpu)?)?;
        let err = stats
            .project(&bad, &Tensor::new(&[[1f32]], cpu)?)
            .unwrap_err();
        assert!(err.to_string().contains("non-finite GGUF final logits"));
        assert_eq!(stats, OutputProjectionStats::default());
        Ok(())
    }
}
