//! Pinned PTQ1_0 routed-down replacements for the authenticated GSQ-RCO parent.

use super::{gguf_split::Parts, gguf_weight::Location};
use candle::quantized::{ggml_file::qtensor_from_ggml, GgmlDType, QTensor};
use candle::{bail, Device, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path, sync::Arc};

pub(super) const LAYER: usize = 39;
pub(super) const EXPERT: u32 = 90;
const SLOT: &str = "blk.39.ffn_down_exps.weight";
const BANK_SHAPE: [usize; 3] = [256, 2048, 512];
const PARENT_SLICE_SHA256: &str =
    "f454538defb5dc705f1d6d822b570a9f0bfea4476de1eaef20f5a3938a979cf7";
// Exported from the pinned publisher BF16 slice by tools/qwen4/ternary_expert_export.py.
pub(super) const SHA256: &str = "2bb7268acabfec7a1ae486a3cfdab6540506eaf2f2348dd503381cb47eed099f";
pub(super) const BYTES: usize = 229_376;
pub(super) const PARENT_SLICE_BYTES: u64 = 450_560;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ptq1ExpertProfile {
    Expert90,
    Expert103,
}

impl TryFrom<u32> for Ptq1ExpertProfile {
    type Error = candle::Error;

    fn try_from(expert: u32) -> Result<Self> {
        match expert {
            90 => Ok(Self::Expert90),
            103 => Ok(Self::Expert103),
            _ => bail!("Qwen4 PTQ1_0 expert: unsupported expert {expert}"),
        }
    }
}

#[derive(Deserialize)]
struct ExpertLock<'a> {
    layer: usize,
    expert: u32,
    tensor: &'a str,
    shape: [usize; 2],
    parent_iq3_s_payload_bytes: u64,
    ptq1_payload_bytes: usize,
    parent_slice_sha256: &'a str,
    ptq1_sha256: &'a str,
}

impl Ptq1ExpertProfile {
    fn lock(self) -> Result<ExpertLock<'static>> {
        match self {
            Self::Expert90 => Ok(ExpertLock {
                layer: LAYER,
                expert: EXPERT,
                tensor: SLOT,
                shape: [BANK_SHAPE[1], BANK_SHAPE[2]],
                parent_iq3_s_payload_bytes: PARENT_SLICE_BYTES,
                ptq1_payload_bytes: BYTES,
                parent_slice_sha256: PARENT_SLICE_SHA256,
                ptq1_sha256: SHA256,
            }),
            Self::Expert103 => {
                let lock: ExpertLock<'static> = serde_json::from_str(include_str!(
                    "../../../../docs/qwen4/ptq1-expert-103.lock.json"
                ))
                .map_err(candle::Error::wrap)?;
                if (lock.layer, lock.expert, lock.tensor, lock.shape)
                    != (LAYER, 103, SLOT, [BANK_SHAPE[1], BANK_SHAPE[2]])
                    || lock.parent_iq3_s_payload_bytes != PARENT_SLICE_BYTES
                    || lock.ptq1_payload_bytes != BYTES
                {
                    bail!("Qwen4 PTQ1_0 expert: invalid expert 103 profile lock")
                }
                Ok(lock)
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Activity {
    pub route_rows: usize,
    pub dispatches: usize,
}

pub(super) struct Replacement {
    lock: ExpertLock<'static>,
    weight: Arc<QTensor>,
}

impl Replacement {
    pub(super) fn read(path: &Path, profile: Ptq1ExpertProfile) -> Result<Self> {
        let lock = profile.lock()?;
        let mut file = File::open(path)?;
        let stat = file.metadata()?;
        if !stat.is_file() || stat.len() != BYTES as u64 {
            bail!("Qwen4 PTQ1_0 expert: expected a regular {BYTES}-byte sidecar")
        }
        let mut payload = vec![0; BYTES];
        file.read_exact(&mut payload)?;
        if format!("{:x}", Sha256::digest(&payload)) != lock.ptq1_sha256 {
            bail!("Qwen4 PTQ1_0 expert: SHA-256 mismatch")
        }
        // Dimensions, scales, and all other bytes are fixed by the selected export's hash.
        let weight = qtensor_from_ggml(
            GgmlDType::PTQ1_0,
            &payload,
            BANK_SHAPE[1..].to_vec(),
            &Device::Cpu,
        )?;
        Ok(Self {
            lock,
            weight: Arc::new(weight),
        })
    }

    pub(super) fn identity(&self) -> (usize, u32, &'static str) {
        (self.lock.layer, self.lock.expert, self.lock.ptq1_sha256)
    }

    pub(super) fn bind_parent(self, parts: &mut Parts) -> Result<Arc<QTensor>> {
        if !parts.is_gsq_rco() {
            bail!("Qwen4 PTQ1_0 expert: expected authenticated, bound GSQ-RCO parent")
        }
        let slot = Location::find(parts, SLOT.into(), GgmlDType::Iq3S, &BANK_SHAPE)?;
        let parent = slot.read_routed(parts, self.lock.expert)?;
        self.verify_parent_slice(parent.data()?.as_ref())?;
        Ok(self.weight)
    }

    pub(super) fn verify_parent_slice(&self, data: &[u8]) -> Result<()> {
        if data.len() as u64 != self.lock.parent_iq3_s_payload_bytes
            || format!("{:x}", Sha256::digest(data)) != self.lock.parent_slice_sha256
        {
            bail!("Qwen4 PTQ1_0 expert: parent expert slice does not match the pinned IQ3_S bytes")
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn weight(&self) -> Arc<QTensor> {
        Arc::clone(&self.weight)
    }
}

#[cfg(test)]
#[test]
fn packed_ptq1_uses_away_ties_and_exact_zero() -> Result<()> {
    use super::bf16_projection::Projection;
    use candle::Tensor;

    let mut weights = vec![0.0f32; 128];
    weights[0] = 1.0;
    let weights = Tensor::from_vec(weights, (1, 128), &Device::Cpu)?;
    let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::PTQ1_0)?);
    let mut input = vec![0.0f32; 3 * 128];
    for (row, value) in input.chunks_exact_mut(128).zip([0.5, -0.5, 0.0]) {
        row[0] = value;
        row[31] = 127.0;
    }
    let input = Tensor::from_vec(input, (3, 128), &Device::Cpu)?;
    let result = Projection::TernaryDown(packed)
        .forward(&input)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(
        result
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [1.0f32.to_bits(), (-1.0f32).to_bits(), 0]
    );
    Ok(())
}
