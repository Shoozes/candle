//! LFM3 d1 set-attention sequence layout. No persistent sequence state.

use candle::{Device, Result, Tensor};

#[derive(Debug, Clone)]
pub struct DecisionLayout {
    groups: Vec<usize>,
    slots: Vec<u32>,
}

impl DecisionLayout {
    /// The state is group zero. Each subsequent nonempty extent is a separate
    /// question with its decision at the final token.
    pub fn new(state_length: usize, question_lengths: &[usize], context: usize) -> Result<Self> {
        if question_lengths.is_empty()
            || question_lengths.len() > 16
            || question_lengths.contains(&0)
        {
            candle::bail!("D1 requires 1..=16 nonempty question sequences")
        }
        let length = question_lengths
            .iter()
            .try_fold(state_length, |n, size| n.checked_add(*size))
            .ok_or_else(|| candle::Error::Msg("D1 sequence length overflow".into()))?;
        if length > context || context == 0 || length > u32::MAX as usize {
            candle::bail!("D1 sequence exceeds caller's context limit")
        }
        let mut groups = vec![0; state_length];
        let mut slots = Vec::with_capacity(question_lengths.len());
        for (index, &size) in question_lengths.iter().enumerate() {
            groups.resize(groups.len() + size, index + 1);
            slots.push((groups.len() - 1) as u32);
        }
        Ok(Self { groups, slots })
    }

    pub(super) fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    fn visible(&self, query: usize, key: usize, window: Option<usize>) -> bool {
        if let Some(window) = window {
            return key <= query && query - key < window;
        }
        let query = self.groups[query];
        let key = self.groups[key];
        query == 0 || key == 0 || query == key
    }

    pub(super) fn mask(
        &self,
        query: std::ops::Range<usize>,
        keys: std::ops::Range<usize>,
        window: Option<usize>,
        device: &Device,
    ) -> Result<Tensor> {
        let shape = (1, 1, query.len(), keys.len());
        let values = query
            .flat_map(|q| {
                keys.clone().map(move |k| {
                    if self.visible(q, k, window) {
                        0.0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, shape, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::lfm3::{tests, LayerType, Model};
    use candle::DType;
    use candle_nn::VarBuilder;

    #[test]
    fn set_attention_sees_state_and_own_question_but_sliding_stays_causal() -> Result<()> {
        let layout = DecisionLayout::new(2, &[2, 2], 6)?;
        assert_eq!(layout.slots(), &[3, 5]);
        assert!((0..6).all(|k| layout.visible(0, k, None)));
        assert!((0..4).all(|k| layout.visible(2, k, None)));
        assert!(!layout.visible(3, 4, None));
        assert!(!layout.visible(4, 2, None));
        assert!(layout.visible(4, 0, None));
        assert!(layout.visible(4, 5, None));
        assert!(!layout.visible(4, 5, Some(2)));
        assert!(layout.visible(4, 3, Some(2)));
        assert!(!layout.visible(4, 2, Some(2)));
        let single = DecisionLayout::new(1, &[2], 3)?;
        assert!((0..3).all(|q| (0..3).all(|k| single.visible(q, k, None))));
        assert!(DecisionLayout::new(2, &[0], 4).is_err());
        assert!(DecisionLayout::new(2, &[3], 4).is_err());
        assert!(DecisionLayout::new(usize::MAX, &[2], usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn slot_projection_matches_full_bidirectional_reference_and_replays() -> Result<()> {
        let mut cfg = tests::tiny_config();
        cfg.layer_types.fill(LayerType::FullAttention);
        let device = Device::Cpu;
        let model = Model::new(
            &cfg,
            VarBuilder::from_tensors(tests::weights(&cfg)?, DType::F32, &device),
            None,
        )?;
        cfg.is_causal = false;
        let reference = Model::new(
            &cfg,
            VarBuilder::from_tensors(tests::weights(&cfg)?, DType::F32, &device),
            None,
        )?;
        let ids = Tensor::new(&[[1u32, 2, 3, 4]], &device)?;
        let layout = DecisionLayout::new(2, &[2], 4)?;
        let full = reference
            .backbone
            .forward_uncached(&reference.embed_tokens(&ids)?)?;
        let expected = reference
            .project_logits(&full.narrow(1, 3, 1)?)?
            .squeeze(0)?;
        let actual = model.decision_logits(&ids, &layout)?;
        let replay = model.decision_logits(&ids, &layout)?;
        assert!(
            (&actual - &expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?
                < 1e-6
        );
        assert_eq!(
            (&actual - &replay)?.abs()?.max_all()?.to_scalar::<f32>()?,
            0.0
        );
        Ok(())
    }

    #[test]
    fn bf16_decisions_refuse_cpu_and_causal_constructor() -> Result<()> {
        let cfg = tests::tiny_config();
        let device = Device::Cpu;
        let weights = tests::weights(&cfg)?;
        let vb = VarBuilder::from_tensors(weights, DType::BF16, &device);
        assert!(Model::new(&cfg, vb.clone(), None).is_err());
        assert!(Model::new_decision(&cfg, vb, None).is_err());
        Ok(())
    }
}
