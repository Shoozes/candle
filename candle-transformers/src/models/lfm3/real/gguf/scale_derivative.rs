//! A bound patch to the existing PTQ1_0 scale slots of an admitted parent.

use super::{is_sha256, read_bounded, RealW3Checkpoint, W3};
use candle::quantized::GgmlDType;
use candle::{bail, Error, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

const SCHEMA: &str = "candle.lfm3.single-w3-gguf-scale-derivative.v1";
const MAX_BYTES: usize = 2 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ScaleDerivative {
    schema: String,
    parent_manifest_sha256: String,
    role: String,
    packed_sha256: String,
    edits: Vec<(usize, u16)>,
}

impl ScaleDerivative {
    pub(super) fn decode(bytes: &[u8], sha256: &str, parent_sha256: &str) -> Result<Self> {
        if !is_sha256(sha256) || format!("{:x}", Sha256::digest(bytes)) != sha256 {
            bail!("LFM3 scale derivative SHA-256 differs from the selected digest")
        }
        if bytes
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace())
            != Some(b'{')
        {
            bail!("LFM3 scale derivative requires a JSON object")
        }
        let derivative: Self = serde_json::from_slice(bytes).map_err(Error::wrap)?;
        if derivative.schema != SCHEMA
            || !is_sha256(parent_sha256)
            || derivative.parent_manifest_sha256 != parent_sha256
            || derivative.role != W3
            || !is_sha256(&derivative.packed_sha256)
        {
            bail!("expected an LFM3 scale derivative for the selected GGUF parent and retained w3 role")
        }
        Ok(derivative)
    }

    pub(super) fn apply(&self, packed: &mut [u8]) -> Result<()> {
        let block_bytes = GgmlDType::PTQ1_0.type_size();
        let blocks = packed.len() / block_bytes;
        if !packed.len().is_multiple_of(block_bytes)
            || self.edits.is_empty()
            || self.edits.len() > blocks
        {
            bail!("invalid LFM3 scale derivative edit count")
        }
        let mut previous = None;
        for &(block, bits) in &self.edits {
            if block >= blocks || previous.is_some_and(|last| block <= last) {
                bail!("LFM3 scale edits must use strictly increasing in-range block indices")
            }
            let scale = half::f16::from_bits(bits).to_f32();
            if !scale.is_finite() || scale < 0.0 {
                bail!("LFM3 PTQ1 scale must be finite and nonnegative")
            }
            // The final two little-endian bytes of each PTQ1_0 block are its scale.
            let end = (block + 1) * block_bytes;
            let slot = &mut packed[end - 2..end];
            let encoded = bits.to_le_bytes();
            if slot == encoded {
                bail!("declared LFM3 PTQ1 scale edit does not change its block")
            }
            slot.copy_from_slice(&encoded);
            previous = Some(block);
        }
        if format!("{:x}", Sha256::digest(packed)) != self.packed_sha256 {
            bail!("LFM3 scale derivative packed payload SHA-256 differs")
        }
        Ok(())
    }
}

impl RealW3Checkpoint {
    /// Admit a scale-only derivative against the independently selected unchanged GGUF.
    /// The derivative changes only the retained packed projection in memory.
    pub fn open_gguf_scale_derivative(
        root: &Path,
        manifest_sha256: &str,
        derivative_path: &Path,
        derivative_sha256: &str,
    ) -> Result<Self> {
        let derivative = ScaleDerivative::decode(
            &read_bounded(derivative_path, MAX_BYTES)?,
            derivative_sha256,
            manifest_sha256,
        )?;
        let mut checkpoint = Self::open_gguf_bundle(root, manifest_sha256)?;
        derivative.apply(&mut checkpoint.raw_w3)?;
        Ok(checkpoint)
    }
}
