//! Authenticated CPU readers for the bounded mixed GGUF projection profile.

use super::gguf_split::{self, Parts, TABLE};
use super::gguf_weight::{require_weight_budget, Location};
use candle::quantized::{gguf_file::Value, GgmlDType, QTensor};
use candle::{bail, Error, Result};

pub use super::gguf_split::PartPin;

/// Exact geometry for the selected text roles and one optional MTP witness.
/// This profile opens projection inputs, without assembling a text decoder.
#[derive(Clone, Copy)]
pub struct Profile {
    pub text_blocks: u32,
    pub projection_block: u32,
    pub token: [usize; 2],
    pub ple: [usize; 2],
    pub ple_logical_rows: u64,
    pub qkv: [usize; 2],
    pub experts: [usize; 3],
}

/// Expected geometry and storage of a routed expert bank in the text part.
#[derive(Clone, Copy)]
pub struct ExpertBank {
    pub shape: [usize; 3],
    pub dtype: GgmlDType,
}

/// Complete routed projection bindings for the selected block.
/// The down bank geometry comes from `Profile::experts`.
#[derive(Clone, Copy)]
pub struct RoutedProfile {
    pub gate: ExpertBank,
    pub up: ExpertBank,
    pub down_dtype: GgmlDType,
}

#[derive(Clone, Copy)]
pub enum ExpertProjection {
    Gate,
    Up,
    Down,
}

/// Caps for files, authentication plus header I/O, and individual work requests.
#[derive(Clone, Copy)]
pub struct Limits {
    pub file_bytes: u64,
    pub startup_bytes: u64,
    pub decoded_row_bytes: usize,
    pub packed_weight_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    pub startup_bytes: u64,
    pub token_rows: usize,
    pub ple_rows: usize,
    pub experts: usize,
    pub projections: usize,
}

/// Read-only projection and embedding handles retained from authentication.
pub struct Weights {
    parts: Parts,
    token: Location,
    ple: Location,
    qkv: Location,
    head: Location,
    experts: Location,
    gate_up: Option<(Location, Location)>,
    profile: Profile,
    max_decoded_row_bytes: usize,
    reads: Reads,
}

impl Weights {
    pub fn open(pins: &[PartPin; 2], profile: Profile, limits: Limits) -> Result<Self> {
        Self::open_profile(pins, profile, limits, None)
    }

    pub fn open_routed(
        pins: &[PartPin; 2],
        profile: Profile,
        routed: RoutedProfile,
        limits: Limits,
    ) -> Result<Self> {
        let is_routed = |dtype: GgmlDType| dtype.is_imported_iq() && dtype != GgmlDType::Iq4Xs;
        if !is_routed(routed.down_dtype)
            || !is_routed(routed.gate.dtype)
            || !is_routed(routed.up.dtype)
            || routed.gate.shape.contains(&0)
            || routed.gate.shape != routed.up.shape
            || routed.gate.shape[0] != profile.experts[0]
        {
            bail!("Qwen4 mixed GGUF: invalid routed projection profile")
        }
        Self::open_profile(pins, profile, limits, Some(routed))
    }

    fn open_profile(
        pins: &[PartPin; 2],
        profile: Profile,
        limits: Limits,
        routed: Option<RoutedProfile>,
    ) -> Result<Self> {
        let blocks = profile
            .text_blocks
            .checked_add(1)
            .ok_or_else(|| Error::msg("Qwen4 mixed GGUF: block count overflow"))?;
        if profile.projection_block >= profile.text_blocks
            || profile.token.contains(&0)
            || profile.ple.contains(&0)
            || profile.qkv.contains(&0)
            || profile.experts.contains(&0)
            || profile.ple_logical_rows == 0
            || profile.ple_logical_rows > profile.ple[0] as u64
        {
            bail!("Qwen4 mixed GGUF: invalid profile geometry")
        }
        let (parts, startup_bytes) =
            gguf_split::open_mixed_authenticated(pins, limits.file_bytes, limits.startup_bytes)?;
        let meta = &parts[0].1.metadata;
        if !matches!(meta.get("qwen4exp.block_count"), Some(Value::U32(value)) if *value == blocks)
            || !matches!(
                meta.get("qwen4exp.nextn_predict_layers"),
                Some(Value::U32(1))
            )
        {
            bail!("Qwen4 mixed GGUF: text and MTP block counts differ from the profile")
        }
        let locate = |name: String, dtype, shape: &[usize], part| -> Result<Location> {
            let location = Location::find(&parts, name.clone(), dtype, shape)?;
            if location.part() != part {
                bail!("Qwen4 mixed GGUF: {name} is in the wrong part")
            }
            Ok(location)
        };
        let token = locate(
            "token_embd.weight".into(),
            GgmlDType::BF16,
            &profile.token,
            0,
        )?;
        let ple = locate(TABLE.into(), GgmlDType::BF16, &profile.ple, 1)?;
        let head = locate("output.weight".into(), GgmlDType::Q6K, &profile.token, 0)?;
        let qkv = locate(
            format!("blk.{}.attn_qkv_gate.weight", profile.projection_block),
            GgmlDType::Iq4Xs,
            &profile.qkv,
            0,
        )?;
        let experts = locate(
            format!("blk.{}.ffn_down_exps.weight", profile.projection_block),
            routed.map_or(GgmlDType::Iq3Xxs, |r| r.down_dtype),
            &profile.experts,
            0,
        )?;
        let gate_up = routed
            .map(|r| -> Result<_> {
                let gate = locate(
                    format!("blk.{}.ffn_gate_exps.weight", profile.projection_block),
                    r.gate.dtype,
                    &r.gate.shape,
                    0,
                )?;
                let up = locate(
                    format!("blk.{}.ffn_up_exps.weight", profile.projection_block),
                    r.up.dtype,
                    &r.up.shape,
                    0,
                )?;
                Ok((gate, up))
            })
            .transpose()?;
        // The split reader has already checked this extent. Validate its role
        // and geometry, then drop the descriptor before constructing readers.
        locate(
            format!("blk.{}.nextn.enorm.weight", profile.text_blocks),
            GgmlDType::F32,
            &profile.token[1..],
            0,
        )?;
        let text_tensors = if gate_up.is_some() { 7 } else { 5 };
        if parts[0].1.tensor_infos.len() != text_tensors || parts[1].1.tensor_infos.len() != 1 {
            bail!("Qwen4 mixed GGUF: unexpected tensor outside the projection profile")
        }
        // Charge one selected expert across all its banks before any weights
        // are read. The caller can stream other experts through the same pins.
        let selected_bytes = if let Some((gate, up)) = &gate_up {
            let up_bytes = up.expert_bytes()?;
            experts
                .expert_bytes()?
                .checked_add(gate.expert_bytes()?)
                .and_then(|bytes| bytes.checked_add(up_bytes))
                .ok_or_else(|| {
                    Error::msg("Qwen4 mixed GGUF: selected expert byte count overflow")
                })?
        } else {
            experts.expert_bytes()?
        };
        let projection_budget = limits
            .packed_weight_bytes
            .checked_sub(selected_bytes)
            .ok_or_else(|| {
                Error::msg("Qwen4 mixed GGUF: selected expert exceeds the packed weight byte limit")
            })?;
        require_weight_budget(&[&head, &qkv], projection_budget)?;
        Ok(Self {
            parts,
            token,
            ple,
            qkv,
            head,
            experts,
            gate_up,
            profile,
            max_decoded_row_bytes: limits.decoded_row_bytes,
            reads: Reads {
                startup_bytes,
                ..Reads::default()
            },
        })
    }

    pub fn read_counts(&self) -> Reads {
        self.reads
    }

    pub fn token_rows(&mut self, ids: &[u64]) -> Result<Vec<f32>> {
        self.token.bf16_rows(
            &mut self.parts,
            ids,
            self.profile.token[0] as u64,
            self.max_decoded_row_bytes,
            &mut self.reads.token_rows,
        )
    }

    pub fn ple_rows(&mut self, ids: &[u64]) -> Result<Vec<f32>> {
        self.ple.bf16_rows(
            &mut self.parts,
            ids,
            self.profile.ple_logical_rows,
            self.max_decoded_row_bytes,
            &mut self.reads.ple_rows,
        )
    }

    pub fn output_head(&mut self) -> Result<QTensor> {
        self.reads.projections = self.reads.projections.saturating_add(1);
        self.head.read(&mut self.parts)
    }

    pub fn qkv_projection(&mut self) -> Result<QTensor> {
        self.reads.projections = self.reads.projections.saturating_add(1);
        self.qkv.read(&mut self.parts)
    }

    pub fn expert(&mut self, id: u32) -> Result<QTensor> {
        self.routed_expert(ExpertProjection::Down, id)
    }

    pub fn routed_expert(&mut self, projection: ExpertProjection, id: u32) -> Result<QTensor> {
        if id as usize >= self.profile.experts[0] {
            bail!("Qwen4 mixed GGUF: expert {id} is out of range")
        }
        let bank = match (projection, &self.gate_up) {
            (ExpertProjection::Down, _) => &self.experts,
            (ExpertProjection::Gate, Some((gate, _))) => gate,
            (ExpertProjection::Up, Some((_, up))) => up,
            _ => bail!("Qwen4 mixed GGUF: routed projection is outside the profile"),
        };
        self.reads.experts = self.reads.experts.saturating_add(1);
        bank.read_expert(&mut self.parts, id, bank.dtype())
    }
}
