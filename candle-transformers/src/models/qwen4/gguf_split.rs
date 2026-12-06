//! Shared directory admission for the bounded Qwen4-Exp GGUF CPU loaders.

use candle::quantized::gguf_file::{ContentReadLimits, Directory, Value};
use candle::{bail, Error, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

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

/// Path and expected byte identity of one GGUF part, in split order.
#[derive(Debug, Clone)]
pub struct PartPin {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

pub(super) type Parts = Vec<(File, Directory)>;

pub(super) struct Table {
    pub part: usize,
    pub offset: u64,
    pub rows: usize,
    pub width: usize,
}

pub(super) fn open(paths: &[PathBuf]) -> Result<(Parts, Option<Table>)> {
    check_count(paths.len())?;
    let files = paths
        .iter()
        .map(|path| {
            File::open(path)
                .map_err(|e| Error::msg(format!("qwen4 GGUF: opening {}: {e}", path.display())))
        })
        .collect::<Result<Vec<_>>>()?;
    read_split(files)
}

pub(super) fn open_authenticated(pins: &[PartPin]) -> Result<(Parts, Option<Table>)> {
    check_count(pins.len())?;
    let mut buffer = vec![0; 1024 * 1024];
    let files = pins
        .iter()
        .map(|pin| authenticate(pin, &mut buffer))
        .collect::<Result<Vec<_>>>()?;
    read_split(files)
}

fn check_count(count: usize) -> Result<()> {
    if !(1..=16).contains(&count) {
        bail!("qwen4 GGUF: expected one to sixteen ordered split parts")
    }
    Ok(())
}

fn authenticate(pin: &PartPin, buffer: &mut [u8]) -> Result<File> {
    let path = pin.path.display();
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_DELETE: u32 = 4;
        // A pathname can move while the underlying file remains read-only.
        options.share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE);
    }
    let mut file = options
        .open(&pin.path)
        .map_err(|e| Error::msg(format!("qwen4 GGUF: opening pinned part {path}: {e}")))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != pin.bytes {
        bail!(
            "qwen4 GGUF: {path} must be a regular file of {} bytes, observed {}",
            pin.bytes,
            metadata.len()
        )
    }
    let mut digest = Sha256::new();
    let mut remaining = pin.bytes;
    while remaining != 0 {
        let len = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..len])
            .map_err(|e| Error::msg(format!("qwen4 GGUF: hashing {path}: {e}")))?;
        digest.update(&buffer[..len]);
        remaining -= len as u64;
    }
    let actual: [u8; 32] = digest.finalize().into();
    if actual != pin.sha256 {
        bail!("qwen4 GGUF: SHA-256 mismatch for pinned part {path}")
    }
    let after = file.metadata()?;
    if after.len() != pin.bytes || after.modified()? != metadata.modified()? {
        bail!("qwen4 GGUF: pinned part {path} changed during authentication")
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(file)
}

fn read_split(files: Vec<File>) -> Result<(Parts, Option<Table>)> {
    let count = files.len();
    let mut parts = Vec::with_capacity(count);
    let mut total = None;
    let mut seen = HashSet::new();
    let mut table = None;
    for (index, mut file) in files.into_iter().enumerate() {
        let directory = Directory::read_with_limits(&mut file, DIRECTORY_LIMITS)?;
        let metadata = &directory.metadata;
        if !matches!(metadata.get("split.no"), Some(Value::U16(n)) if usize::from(*n)==index)
            || !matches!(metadata.get("split.count"), Some(Value::U16(n)) if usize::from(*n)==count)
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
