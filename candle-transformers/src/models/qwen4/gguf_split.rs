//! Shared directory admission for the bounded Qwen4-Exp GGUF CPU loaders.

use candle::quantized::gguf_file::{ContentReadLimits, Directory, Value};
use candle::{bail, Error, Result};
use std::{collections::HashSet, fs::File, path::PathBuf};

pub(super) const TABLE: &str = "per_layer_token_embd.weight";
const SCALE: &str = "per_layer_token_embd.scale";
pub(super) const IQ4_NL: u32 = 20;
pub(super) const BLOCK_WIDTH: usize = 32;
pub(super) const BLOCK_BYTES: usize = 18;
pub(super) const DIRECTORY_LIMITS: ContentReadLimits = ContentReadLimits {
    max_tensor_count: 4096,
    max_metadata_count: 256,
    max_string_length: 1024 * 1024,
    max_array_elements: 512 * 1024,
    max_header_bytes: 16 * 1024 * 1024,
};

pub(super) type Parts = Vec<(File, Directory)>;

pub(super) struct Table {
    pub part: usize,
    pub offset: u64,
    pub rows: usize,
    pub width: usize,
}

pub(super) fn open(paths: &[PathBuf]) -> Result<(Parts, Option<Table>)> {
    if paths.is_empty() || paths.len() > 16 {
        bail!("qwen4 GGUF: expected one to sixteen ordered split parts")
    }
    let mut parts = Vec::with_capacity(paths.len());
    let mut total = None;
    let mut seen = HashSet::new();
    let mut table = None;
    for (index, path) in paths.iter().enumerate() {
        let mut file = File::open(path)
            .map_err(|e| Error::msg(format!("qwen4 GGUF: opening {}: {e}", path.display())))?;
        let directory = Directory::read_with_limits(&mut file, DIRECTORY_LIMITS)?;
        let metadata = &directory.metadata;
        if !matches!(metadata.get("split.no"), Some(Value::U16(n)) if usize::from(*n)==index)
            || !matches!(metadata.get("split.count"), Some(Value::U16(n)) if usize::from(*n)==paths.len())
        {
            bail!("qwen4 GGUF: unexpected split ordinal or part count at part {index}")
        }
        let Some(Value::I32(count)) = metadata.get("split.tensors.count") else {
            bail!("qwen4 GGUF: missing I32 total tensor count at part {index}")
        };
        if *count <= 0 || total.is_some_and(|expected| expected != *count) {
            bail!("qwen4 GGUF: inconsistent split tensor counts")
        }
        total = Some(*count);
        let mut entries: Vec<_> = directory.tensor_infos.iter().collect();
        entries.sort_unstable_by_key(|(_, info)| info.offset);
        let mut previous_end = directory.tensor_data_offset;
        for (name, entry) in entries {
            if name == SCALE {
                bail!("qwen4 GGUF: separate table scale is unsupported")
            }
            if !seen.insert(name.clone()) {
                bail!("qwen4 GGUF: duplicate tensor {name} across split parts")
            }
            let start = directory
                .tensor_data_offset
                .checked_add(entry.offset)
                .ok_or_else(|| Error::msg("qwen4 GGUF: tensor offset overflow"))?;
            let bytes = if name == TABLE {
                let (rows, width) = entry.shape.dims2()?;
                if entry.ggml_type != IQ4_NL
                    || rows == 0
                    || width == 0
                    || !width.is_multiple_of(BLOCK_WIDTH)
                {
                    bail!("qwen4 GGUF: invalid IQ4_NL table geometry")
                }
                table = Some(Table {
                    part: index,
                    offset: start,
                    rows,
                    width,
                });
                let stride = (width / BLOCK_WIDTH)
                    .checked_mul(BLOCK_BYTES)
                    .ok_or_else(|| Error::msg("qwen4 GGUF: packed row stride overflow"))?;
                u64::try_from(
                    rows.checked_mul(stride)
                        .ok_or_else(|| Error::msg("qwen4 GGUF: packed table size overflow"))?,
                )
                .map_err(Error::wrap)?
            } else {
                u64::try_from(entry.packed_size()?).map_err(Error::wrap)?
            };
            let end = start
                .checked_add(bytes)
                .ok_or_else(|| Error::msg("qwen4 GGUF: tensor span overflow"))?;
            if !entry.offset.is_multiple_of(directory.alignment)
                || start < previous_end
                || end > directory.file_size
            {
                bail!("qwen4 GGUF: misaligned, overlapping or truncated tensor {name}")
            }
            previous_end = end;
        }
        parts.push((file, directory));
    }
    if total.and_then(|n| usize::try_from(n).ok()) != Some(seen.len()) {
        bail!("qwen4 GGUF: split tensor total does not match the directory")
    }
    if !matches!(parts[0].1.metadata.get("general.architecture"), Some(Value::String(value)) if value=="qwen4exp")
    {
        bail!("qwen4 GGUF: expected qwen4exp architecture")
    }
    Ok((parts, table))
}
