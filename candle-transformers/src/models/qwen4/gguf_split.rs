//! Shared directory admission for the bounded Qwen4-Exp GGUF CPU loaders.

use super::attention::paged::{self, KvStorage};
use candle::quantized::{
    gguf_file::{ContentReadLimits, Directory, Value},
    GgmlDType,
};
use candle::{bail, Error, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{self, Read, Seek, SeekFrom},
    ops::{Deref, DerefMut},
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

pub(super) struct Parts {
    files: Vec<(File, Directory)>,
    gsq_expert_bytes: Option<usize>,
    pub(super) kv_storage: KvStorage,
}

impl Parts {
    #[cfg(test)]
    pub(super) fn from_test_headers(files: Vec<(File, Directory)>) -> Self {
        Self {
            files,
            gsq_expert_bytes: None,
            kv_storage: KvStorage::F32,
        }
    }

    // Synthetic planner fixtures have no released GSQ-RCO headers. Mark
    // only the eligibility/staging state that successful binding would set.
    #[cfg(test)]
    pub(super) fn mark_gsq_rco_for_memory_test(&mut self, largest_expert_bytes: usize) {
        self.gsq_expert_bytes = Some(largest_expert_bytes);
    }

    pub(super) fn is_gsq_rco(&self) -> bool {
        self.gsq_expert_bytes.is_some()
    }

    // Admission and every QSA block use the same storage decision.
    pub(super) fn kv_pages(&self, context: usize) -> Option<KvStorage> {
        paged::enabled(self.is_gsq_rco(), context).then_some(self.kv_storage)
    }

    // The pinned mixed loader constructs the selected map one expert at
    // a time. Keep the original full staging charge for other layouts.
    pub(super) fn expert_staging_bytes(&self, selected: usize) -> usize {
        self.gsq_expert_bytes.unwrap_or(selected).min(selected)
    }

    pub(super) fn bind_gsq_rco(&mut self) -> Result<super::gguf_gsq_rco::Bindings> {
        let bindings = super::gguf_gsq_rco::bind(self.files.iter().map(|(_, dir)| dir))?;
        self.gsq_expert_bytes = Some(bindings.largest_expert_bytes);
        Ok(bindings)
    }
}

impl Deref for Parts {
    type Target = [(File, Directory)];

    fn deref(&self) -> &Self::Target {
        &self.files
    }
}

impl DerefMut for Parts {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.files
    }
}

pub(super) struct Table {
    pub part: usize,
    pub offset: u64,
    pub rows: usize,
    pub width: usize,
    pub bf16: bool,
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
    read_split(authenticate_all(pins)?)
}

fn authenticate_all(pins: &[PartPin]) -> Result<Vec<File>> {
    let mut buffer = vec![0; 1024 * 1024];
    pins.iter()
        .map(|pin| authenticate(pin, &mut buffer))
        .collect()
}

pub(super) fn open_mixed_authenticated(
    pins: &[PartPin; 2],
    max_files_bytes: u64,
    max_startup_bytes: u64,
) -> Result<(Parts, u64)> {
    let (parts, _, bytes) = open_bf16_authenticated(pins, max_files_bytes, max_startup_bytes)?;
    Ok((parts, bytes))
}

pub(super) fn open_bf16_authenticated(
    pins: &[PartPin; 2],
    max_files_bytes: u64,
    max_startup_bytes: u64,
) -> Result<(Parts, Table, u64)> {
    let files_bytes = pins[0]
        .bytes
        .checked_add(pins[1].bytes)
        .ok_or_else(|| Error::msg("Qwen4 mixed GGUF: file size overflow"))?;
    if files_bytes > max_files_bytes || files_bytes >= max_startup_bytes {
        bail!("Qwen4 mixed GGUF: file or startup byte limit exceeded")
    }
    // The two independent SHA-256 streams share the same 1 MiB scratch
    // budget. Keep file order, error priority and the verified open handles.
    let mut buffer = vec![0; 1024 * 1024];
    let (a, b) = buffer.split_at_mut(512 * 1024);
    let (text, ngram) = rayon::join(|| authenticate(&pins[0], a), || authenticate(&pins[1], b));
    let files = vec![text?, ngram?];
    let mut remaining = max_startup_bytes - files_bytes;
    let (parts, table) = read_directories(files, true, &mut remaining)?;
    let table = table.filter(|table| table.part == 1).ok_or_else(|| {
        Error::msg("Qwen4 mixed GGUF: expected the BF16 PLE table in the second part")
    })?;
    Ok((parts, table, max_startup_bytes - remaining))
}

struct Metered<'a> {
    file: &'a mut File,
    remaining: &'a mut u64,
}

impl Read for Metered<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let allowed = buf
            .len()
            .min(usize::try_from(*self.remaining).unwrap_or(usize::MAX));
        if allowed == 0 && !buf.is_empty() {
            return Err(io::Error::other(
                "Qwen4 mixed GGUF: startup read byte limit exceeded",
            ));
        }
        let read = self.file.read(&mut buf[..allowed])?;
        *self.remaining -= read as u64;
        Ok(read)
    }
}

impl Seek for Metered<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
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
    read_directories(files, false, &mut { u64::MAX })
}

fn read_directories(
    files: Vec<File>,
    bf16_ple: bool,
    remaining: &mut u64,
) -> Result<(Parts, Option<Table>)> {
    let count = files.len();
    let mut parts = Vec::with_capacity(count);
    let mut total = None;
    let mut seen = HashSet::new();
    let mut table = None;
    for (index, mut file) in files.into_iter().enumerate() {
        let directory = Directory::read_with_limits(
            &mut Metered {
                file: &mut file,
                remaining,
            },
            DIRECTORY_LIMITS,
        )?;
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
                table = Some(Table {
                    part: index,
                    offset: start,
                    rows,
                    width,
                    bf16: bf16_ple,
                });
                if bf16_ple {
                    if entry.dtype()? != GgmlDType::BF16 || rows == 0 || width == 0 {
                        bail!("Qwen4 mixed GGUF: invalid BF16 PLE table geometry")
                    }
                    u64::try_from(entry.packed_size()?).map_err(Error::wrap)?
                } else {
                    if entry.ggml_type != IQ4_NL
                        || rows == 0
                        || width == 0
                        || !width.is_multiple_of(BLOCK_WIDTH)
                    {
                        bail!("qwen4 GGUF: invalid IQ4_NL table geometry")
                    }
                    let stride = (width / BLOCK_WIDTH)
                        .checked_mul(BLOCK_BYTES)
                        .ok_or_else(|| Error::msg("qwen4 GGUF: packed row stride overflow"))?;
                    u64::try_from(
                        rows.checked_mul(stride)
                            .ok_or_else(|| Error::msg("qwen4 GGUF: packed table size overflow"))?,
                    )
                    .map_err(Error::wrap)?
                }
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
    Ok((
        Parts {
            files: parts,
            gsq_expert_bytes: None,
            kv_storage: KvStorage::F32,
        },
        table,
    ))
}
