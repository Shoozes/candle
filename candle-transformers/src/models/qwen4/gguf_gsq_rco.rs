//! Exact CPU slot admission for the pinned Qwen4 GSQ-RCO and BF16 PLE pair.

use super::{gguf_prefix::memory, gguf_split::PartPin};
use candle::quantized::gguf_file::{Directory, Value};
use candle::{bail, Error, Result};
use std::path::Path;

// 0742705378427bf2655f4cfbbfa4cc1a03d37a97, in publisher split order.
const PARTS: [(&str, u64, u64, &str); 2] = [
    (
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        15_537_914_144,
        11_006_752,
        "187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d",
    ),
    (
        "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        40_960_917_696,
        192,
        "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    ),
];
pub(super) const FILE_BYTES: u64 = PARTS[0].1 + PARTS[1].1;
pub(super) const STARTUP_BYTES: u64 = FILE_BYTES + PARTS[0].2 + PARTS[1].2;
const TEXT_BLOCKS: usize = 40;
const EXPERTS: usize = 256;
const REQUIRED: usize = 882;
const MTP: usize = 30;
const SLOTS: &str = include_str!("gsq_rco_slots.tsv");

pub(super) struct Bindings {
    pub blocks: usize,
    pub largest_expert_bytes: usize,
    pub layer_expert_bytes: [usize; TEXT_BLOCKS],
}

pub(super) fn pins(directory: &Path) -> Result<[PartPin; 2]> {
    let pin = |(name, bytes, _, digest): (&str, u64, u64, &str)| -> Result<PartPin> {
        let mut sha256 = [0; 32];
        for (index, byte) in sha256.iter_mut().enumerate() {
            *byte =
                u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16).map_err(Error::wrap)?;
        }
        Ok(PartPin {
            path: directory.join(name),
            bytes,
            sha256,
        })
    };
    Ok([pin(PARTS[0])?, pin(PARTS[1])?])
}

pub(super) fn bind<'a>(directories: impl Iterator<Item = &'a Directory>) -> Result<Bindings> {
    let dirs = directories.collect::<Vec<_>>();
    if dirs.len() != PARTS.len() {
        bail!("Qwen4 GSQ-RCO: expected the main and BF16 PLE parts in split order")
    }
    for (index, (dir, &(_, file, header, _))) in dirs.iter().zip(&PARTS).enumerate() {
        let meta = &dir.metadata;
        if dir.file_size != file
            || dir.tensor_data_offset != header
            || dir.alignment != 32
            || !matches!(meta.get("split.no"), Some(Value::U16(n)) if usize::from(*n) == index)
            || !matches!(meta.get("split.count"), Some(Value::U16(2)))
            || !matches!(meta.get("split.tensors.count"), Some(Value::I32(n)) if *n as usize == REQUIRED + MTP)
        {
            bail!("Qwen4 GSQ-RCO: part {index} does not match its pinned split geometry")
        }
    }
    let main = dirs[0];
    if !matches!(main.metadata.get("general.architecture"), Some(Value::String(s)) if s == "qwen4exp")
        || memory::dimension(main, "block_count")? != TEXT_BLOCKS + 1
        || memory::dimension(main, "nextn_predict_layers")? != 1
        || memory::dimension(main, "expert_count")? != EXPERTS
        || memory::dimension(main, "full_attention_interval")? != 4
        || dirs.iter().map(|dir| dir.tensor_infos.len()).sum::<usize>() != REQUIRED + MTP
    {
        bail!("Qwen4 GSQ-RCO: unexpected decoder, expert, or MTP topology")
    }

    let mut required = 0;
    let mut mtp = 0;
    let mut previous = "";
    let mut expert_bytes = [[0; 3]; TEXT_BLOCKS];
    for line in SLOTS.lines() {
        let Ok([name, role, part, code, shape, offset, bytes]): std::result::Result<[&str; 7], _> =
            line.split('\t').collect::<Vec<_>>().try_into()
        else {
            bail!("Qwen4 GSQ-RCO: malformed pinned slot line")
        };
        if name <= previous {
            bail!("Qwen4 GSQ-RCO: duplicate or unordered pinned slot {name}")
        }
        previous = name;
        let part: usize = part.parse().map_err(Error::wrap)?;
        let code: u32 = code.parse().map_err(Error::wrap)?;
        let offset: u64 = offset.parse().map_err(Error::wrap)?;
        let bytes: usize = bytes.parse().map_err(Error::wrap)?;
        let shape = shape
            .split(',')
            .map(|dim| dim.parse::<usize>().map_err(Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        let dir = dirs
            .get(part)
            .ok_or_else(|| Error::msg("Qwen4 GSQ-RCO: invalid part"))?;
        let entry = dir.tensor_infos.get(name).ok_or_else(|| {
            Error::msg(format!(
                "Qwen4 GSQ-RCO: missing pinned {role} slot {name} in part {part}"
            ))
        })?;
        if entry.ggml_type != code
            || entry.shape.dims() != shape
            || entry.packed_size()? != bytes
            || dir.tensor_data_offset.checked_add(entry.offset) != Some(offset)
            || !entry.offset.is_multiple_of(dir.alignment)
            || !offset
                .checked_add(u64::try_from(bytes).map_err(Error::wrap)?)
                .is_some_and(|end| end <= dir.file_size)
        {
            bail!("Qwen4 GSQ-RCO: pinned {role} slot {name} differs in dtype, shape or span")
        }

        let block = name
            .strip_prefix("blk.")
            .and_then(|name| name.split_once('.'));
        if role == "optional_mtp" {
            if !matches!(block, Some(("40", _))) {
                bail!("Qwen4 GSQ-RCO: unexpected MTP placement for {name}")
            }
            mtp += 1;
            continue;
        }
        required += 1;
        if let Some((layer, suffix)) = block {
            let layer: usize = layer.parse().map_err(Error::wrap)?;
            let lanes = expert_bytes.get_mut(layer).ok_or_else(|| {
                Error::msg(format!(
                    "Qwen4 GSQ-RCO: required slot outside decoder: {name}"
                ))
            })?;
            let lane = match suffix {
                "ffn_gate_exps.weight" => Some(0),
                "ffn_up_exps.weight" => Some(1),
                "ffn_down_exps.weight" => Some(2),
                _ => None,
            };
            if let Some(lane) = lane {
                if role != "routed_expert"
                    || !entry.dtype()?.is_imported_iq()
                    || shape.first() != Some(&EXPERTS)
                    || !bytes.is_multiple_of(EXPERTS)
                {
                    bail!("Qwen4 GSQ-RCO: invalid routed expert bank {name}")
                }
                lanes[lane] = bytes / EXPERTS;
            }
        }
    }
    if required != REQUIRED || mtp != MTP || expert_bytes.iter().any(|lanes| lanes.contains(&0)) {
        bail!("Qwen4 GSQ-RCO: incomplete decoder, routed expert, or MTP inventory")
    }
    let mut layer_expert_bytes = [0; TEXT_BLOCKS];
    let mut largest_expert_bytes = 0;
    for (size, lanes) in layer_expert_bytes.iter_mut().zip(expert_bytes) {
        *size = memory::sum(&lanes)?;
        largest_expert_bytes = largest_expert_bytes.max(*size);
    }
    Ok(Bindings {
        blocks: TEXT_BLOCKS,
        largest_expert_bytes,
        layer_expert_bytes,
    })
}
