//! Bounded host reads for the Qwen4 PLE table in Safetensors files.

use super::ngram::Layout;
use candle::{bail, Error, Result};
use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum JSON header bytes per file. Only one header is held at a time.
    pub max_header_bytes: usize,
    /// Maximum requested payload bytes and returned buffer size per batch.
    /// Repeated row IDs count toward the limit.
    pub max_batch_bytes: usize,
}

/// Cumulative completed row reads and their bytes, including duplicate requests.
/// These counters measure reads through the file handle, regardless of OS caching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadStats {
    pub row_reads: u64,
    pub payload_bytes: u64,
}

#[derive(Debug)]
pub struct RowReader<'a> {
    layout: &'a Layout,
    limits: Limits,
    row_bytes: usize,
    files: Vec<CheckpointFile>,
    shards: Vec<Shard>,
    stats: ReadStats,
}

#[derive(Clone, Copy, Debug)]
struct Shard {
    file: usize,
    start: u64,
}

impl<'a> RowReader<'a> {
    /// Admit the files containing the table. Each must contribute at least one
    /// tensor named `{prefix}shard_{index}.weight`. File and header ordering
    /// have no bearing on the numeric shard indices.
    ///
    /// This validates storage geometry and file stability. The caller supplies
    /// the checkpoint identity and approved file list.
    pub fn open(
        layout: &'a Layout,
        prefix: &str,
        paths: &[PathBuf],
        limits: Limits,
    ) -> Result<Self> {
        if prefix.is_empty() || paths.is_empty() || paths.len() > layout.shard_count() {
            bail!("qwen4 PLE: invalid shard prefix or checkpoint file count")
        }
        let row_bytes = usize::try_from(layout.bf16_row_address(0)?.byte_len)
            .map_err(|_| invalid("BF16 row size exceeds host address space"))?;
        if limits.max_header_bytes == 0 || limits.max_batch_bytes < row_bytes {
            bail!("qwen4 PLE: header and batch limits must allow a header and one row")
        }
        let mut shards = Vec::new();
        shards
            .try_reserve_exact(layout.shard_count())
            .map_err(Error::wrap)?;
        shards.resize(layout.shard_count(), None);
        let mut files = Vec::new();
        files.try_reserve_exact(paths.len()).map_err(Error::wrap)?;
        for path in paths {
            let mut file = CheckpointFile::open(path)?;
            let (data_start, tensors) = file.header(limits.max_header_bytes)?;
            let mut count = 0;
            for (name, tensor) in tensors {
                let Some(suffix) = name.strip_prefix(prefix) else {
                    continue;
                };
                let index = shard_index(suffix).ok_or_else(|| {
                    invalid(format!(
                        "invalid shard name {name} in {}",
                        file.path.display()
                    ))
                })?;
                let slot = shards.get_mut(index).ok_or_else(|| {
                    invalid(format!(
                        "shard index out of range: {name} in {}",
                        file.path.display()
                    ))
                })?;
                if slot.is_some() {
                    bail!(
                        "qwen4 PLE: duplicate shard {index} in {}",
                        file.path.display()
                    )
                }
                let [start, end] = tensor.data_offsets;
                if tensor.dtype != "BF16"
                    || tensor.shape != [layout.rows_per_shard(), layout.row_width() as u64]
                    || layout.rows_per_shard().checked_mul(row_bytes as u64) != Some(end - start)
                {
                    bail!(
                        "qwen4 PLE: invalid BF16 tensor shape or byte count for {name} in {}",
                        file.path.display()
                    )
                }
                let start = data_start
                    .checked_add(start)
                    .ok_or_else(|| invalid("shard file offset overflow"))?;
                *slot = Some(Shard {
                    file: files.len(),
                    start,
                });
                count += 1;
            }
            if count == 0 {
                bail!("qwen4 PLE: no matching shards in {}", file.path.display())
            }
            file.check_current()?;
            files.push(file);
        }
        let shards = shards
            .into_iter()
            .enumerate()
            .map(|(index, shard)| shard.ok_or_else(|| invalid(format!("missing shard {index}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layout,
            limits,
            row_bytes,
            files,
            shards,
            stats: ReadStats::default(),
        })
    }

    pub fn stats(&self) -> ReadStats {
        self.stats
    }

    pub(super) fn layout(&self) -> &'a Layout {
        self.layout
    }

    /// Return little-endian BF16 rows in request order, preserving duplicates.
    /// Row buffers belong to the caller. The reader retains no payload bytes.
    pub fn read_rows(&mut self, rows: &[u64]) -> Result<Vec<u8>> {
        let bytes = rows
            .len()
            .checked_mul(self.row_bytes)
            .filter(|&bytes| bytes <= self.limits.max_batch_bytes)
            .ok_or_else(|| invalid("requested rows exceed the batch byte limit"))?;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        // Reject a bad ID in any part of the batch before reading any row.
        for &row in rows {
            self.layout.bf16_row_address(row)?;
        }
        for file in &self.files {
            file.check_current()?;
        }
        let mut output = buffer(bytes)?;
        for (&row, target) in rows.iter().zip(output.chunks_exact_mut(self.row_bytes)) {
            let address = self.layout.bf16_row_address(row)?;
            let shard = self.shards[address.shard_index];
            let file = &mut self.files[shard.file];
            let range = address.file_range(shard.start, file.admitted.len())?;
            at(
                &file.path,
                "seek to BF16 row",
                file.handle.seek(SeekFrom::Start(range.start)),
            )?;
            at(&file.path, "read BF16 row", file.handle.read_exact(target))?;
            self.stats.row_reads = self.stats.row_reads.saturating_add(1);
            self.stats.payload_bytes = self.stats.payload_bytes.saturating_add(address.byte_len);
        }
        for file in &self.files {
            file.check_current()?;
        }
        Ok(output)
    }
}

fn shard_index(suffix: &str) -> Option<usize> {
    let digits = suffix.strip_prefix("shard_")?.strip_suffix(".weight")?;
    let index = digits.parse::<usize>().ok()?;
    (index.to_string() == digits).then_some(index)
}

#[derive(Debug)]
pub(super) struct CheckpointFile {
    path: PathBuf,
    handle: File,
    admitted: Metadata,
}

impl CheckpointFile {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let path = at(path, "resolve path", std::path::absolute(path))?;
        let before = at(&path, "inspect file", fs::symlink_metadata(&path))?;
        if !before.is_file() {
            bail!(
                "qwen4 PLE: expected a regular checkpoint file at {}",
                path.display()
            )
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_SHARE_READ: u32 = 1;
            // Keep other readers compatible while refusing write and delete access.
            options.share_mode(FILE_SHARE_READ);
        }
        let handle = at(&path, "open checkpoint", options.open(&path))?;
        let admitted = at(&path, "inspect opened file", handle.metadata())?;
        let file = Self {
            path,
            handle,
            admitted,
        };
        file.check(&before)?;
        Ok(file)
    }

    fn check(&self, other: &Metadata) -> Result<()> {
        let modified =
            |metadata: &Metadata| at(&self.path, "read modification time", metadata.modified());
        if !other.is_file()
            || self.admitted.len() != other.len()
            || !same_identity(&self.admitted, other)
            || modified(&self.admitted)? != modified(other)?
        {
            bail!(
                "qwen4 PLE: checkpoint file changed or was replaced: {}",
                self.path.display()
            )
        }
        Ok(())
    }

    fn check_current(&self) -> Result<()> {
        self.check(&at(
            &self.path,
            "inspect opened file",
            self.handle.metadata(),
        )?)?;
        self.check(&at(
            &self.path,
            "recheck checkpoint path",
            fs::symlink_metadata(&self.path),
        )?)
    }

    pub(super) fn header(&mut self, limit: usize) -> Result<(u64, BTreeMap<String, TensorInfo>)> {
        let mut prefix = [0; 8];
        at(
            &self.path,
            "read Safetensors prefix",
            self.handle.read_exact(&mut prefix),
        )?;
        let len = u64::from_le_bytes(prefix);
        let data_start = len
            .checked_add(8)
            .filter(|&start| start <= self.admitted.len())
            .ok_or_else(|| {
                invalid(format!(
                    "truncated Safetensors header in {}",
                    self.path.display()
                ))
            })?;
        let len = usize::try_from(len)
            .ok()
            .filter(|&len| len > 0 && len <= limit)
            .ok_or_else(|| {
                invalid(format!(
                    "Safetensors header exceeds limits in {}",
                    self.path.display()
                ))
            })?;
        let mut raw = buffer(len)?;
        at(
            &self.path,
            "read Safetensors header",
            self.handle.read_exact(&mut raw),
        )?;
        let Header(tensors) = serde_json::from_slice(&raw).map_err(|err| {
            Error::wrap(err).context(format!(
                "qwen4 PLE: parse Safetensors header in {}",
                self.path.display()
            ))
        })?;
        let mut spans = tensors
            .values()
            .map(|tensor| tensor.data_offsets)
            .collect::<Vec<_>>();
        spans.sort_unstable();
        let mut offset = 0;
        for [start, end] in spans {
            if start != offset || end < start {
                bail!(
                    "qwen4 PLE: overlapping or incomplete tensor spans in {}",
                    self.path.display()
                )
            }
            offset = end;
        }
        if offset != self.admitted.len() - data_start {
            bail!(
                "qwen4 PLE: truncated or mismatched Safetensors payload in {}",
                self.path.display()
            )
        }
        Ok((data_start, tensors))
    }

    pub(super) fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.admitted.len())
        {
            bail!("qwen4 CPU text: tensor exceeds {}", self.path.display())
        }
        self.check_current()?;
        let mut raw = buffer(len)?;
        at(
            &self.path,
            "seek to tensor",
            self.handle.seek(SeekFrom::Start(offset)),
        )?;
        at(&self.path, "read tensor", self.handle.read_exact(&mut raw))?;
        self.check_current()?;
        Ok(raw)
    }

    pub(super) fn authenticate(&mut self, bytes: u64, expected_hash: &str) -> Result<()> {
        use sha2::{Digest, Sha256};

        if self.admitted.len() != bytes {
            bail!(
                "qwen4 CPU text: wrong pinned shard size: {}",
                self.path.display()
            )
        }
        let mut digest = Sha256::new();
        let mut remaining = bytes;
        let mut block = buffer(1024 * 1024)?;
        while remaining != 0 {
            let len = remaining.min(block.len() as u64) as usize;
            at(
                &self.path,
                "read shard for authentication",
                self.handle.read_exact(&mut block[..len]),
            )?;
            digest.update(&block[..len]);
            remaining -= len as u64;
        }
        if format!("{:x}", digest.finalize()) != expected_hash {
            bail!(
                "qwen4 CPU text: wrong pinned shard SHA-256: {}",
                self.path.display()
            )
        }
        self.check_current()?;
        at(
            &self.path,
            "rewind authenticated shard",
            self.handle.seek(SeekFrom::Start(0)),
        )?;
        Ok(())
    }
}

#[cfg(unix)]
fn same_identity(first: &Metadata, second: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    first.dev() == second.dev() && first.ino() == second.ino()
}

#[cfg(windows)]
fn same_identity(first: &Metadata, second: &Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    first.creation_time() == second.creation_time()
}

#[cfg(not(any(windows, unix)))]
fn same_identity(first: &Metadata, second: &Metadata) -> bool {
    first
        .created()
        .is_ok_and(|time| second.created().is_ok_and(|other| time == other))
}

#[derive(Deserialize)]
pub(super) struct TensorInfo {
    pub(super) dtype: String,
    pub(super) shape: Vec<u64>,
    pub(super) data_offsets: [u64; 2],
}

struct Header(BTreeMap<String, TensorInfo>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a Safetensors header with unique keys")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Header, M::Error> {
                let mut names = HashSet::new();
                let mut tensors = BTreeMap::new();
                while let Some(name) = map.next_key::<String>()? {
                    if !names.insert(name.clone()) {
                        return Err(de::Error::custom(format!("duplicate header key {name}")));
                    }
                    if name == "__metadata__" {
                        map.next_value::<BTreeMap<String, String>>()?;
                    } else {
                        tensors.insert(name, map.next_value()?);
                    }
                }
                Ok(Header(tensors))
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn buffer(size: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(Error::wrap)?;
    bytes.resize(size, 0);
    Ok(bytes)
}

fn invalid(reason: impl fmt::Display) -> Error {
    Error::Msg(format!("qwen4 PLE: {reason}"))
}

fn at<T>(path: &Path, operation: &str, result: io::Result<T>) -> Result<T> {
    result.map_err(|err| {
        Error::wrap(err).context(format!("qwen4 PLE: {operation} at {}", path.display()))
    })
}

#[cfg(test)]
#[path = "ple_rows_tests.rs"]
mod tests;
