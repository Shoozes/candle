//! Bounded, seek-based weight reads from held Qwen4 Safetensors handles.

use super::super::super::ple_rows::{CheckpointFile, TensorInfo};
use candle::{bail, DType, Device, Error, Result, Tensor};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const TEXT: &str = "model.language_model.";
const HEADER_LIMIT: usize = 128 * 1024;

#[derive(Deserialize)]
struct Pin {
    file_bytes: u64,
    declared_lfs_sha256: String,
}

#[derive(Deserialize)]
pub(super) struct ReleasePins {
    safetensors_files: BTreeMap<String, Pin>,
}

struct Entry {
    file: usize,
    offset: u64,
    info: TensorInfo,
}

pub(super) struct Shards {
    files: Vec<CheckpointFile>,
    paths: Vec<PathBuf>,
    entries: BTreeMap<String, Entry>,
}

impl Shards {
    pub(super) fn open_released(directory: &Path, lock: &ReleasePins) -> Result<Self> {
        let missing: Vec<_> = lock
            .safetensors_files
            .keys()
            .filter(|name| !directory.join(name).is_file())
            .collect();
        if !missing.is_empty() {
            bail!(
                "qwen4 CPU text: {} pinned shards missing from {} (first: {})",
                missing.len(),
                directory.display(),
                missing[0]
            )
        }
        let mut result = Self::empty();
        for (name, pin) in &lock.safetensors_files {
            result.add_pinned(directory, name, pin)?;
        }
        Ok(result)
    }

    fn add_pinned(&mut self, directory: &Path, name: &str, pin: &Pin) -> Result<()> {
        let path = directory.join(name);
        let mut file = CheckpointFile::open(&path)?;
        file.authenticate(pin.file_bytes, &pin.declared_lfs_sha256)?;
        self.add_file(path, file, true)
    }

    #[cfg(test)]
    pub(super) fn fixture(path: &Path) -> Result<Self> {
        let mut result = Self::empty();
        result.add_file(path.into(), CheckpointFile::open(path)?, false)?;
        Ok(result)
    }

    fn empty() -> Self {
        Self {
            files: Vec::new(),
            paths: Vec::new(),
            entries: BTreeMap::new(),
        }
    }

    fn add_file(
        &mut self,
        path: PathBuf,
        mut file: CheckpointFile,
        publisher_names: bool,
    ) -> Result<()> {
        let (data_start, tensors) = file.header(HEADER_LIMIT)?;
        let index = self.files.len();
        for (name, info) in tensors {
            let short = if publisher_names && name != "lm_head.weight" {
                let Some(text) = name.strip_prefix(TEXT) else {
                    continue;
                };
                text.to_owned()
            } else {
                name
            };
            if self
                .entries
                .insert(
                    short.clone(),
                    Entry {
                        file: index,
                        offset: data_start,
                        info,
                    },
                )
                .is_some()
            {
                bail!("qwen4 CPU text: duplicate pinned tensor {short}")
            }
        }
        self.paths.push(path);
        self.files.push(file);
        Ok(())
    }

    pub(super) fn ple_paths(&self, prefix: &str) -> Vec<PathBuf> {
        self.paths
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.entries
                    .iter()
                    .any(|(name, entry)| entry.file == *index && name.starts_with(prefix))
            })
            .map(|(_, path)| path.clone())
            .collect()
    }

    pub(super) fn stage(&mut self, limit: usize, dtype: DType) -> Stage<'_> {
        Stage {
            source: self,
            limit,
            dtype,
            payload_bytes: 0,
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires authenticated released Qwen4 shard 31"]
fn qwen4_serial_released_expert_readback() -> Result<()> {
    use sha2::{Digest, Sha256};

    let directory = std::env::var_os("CANDLE_QWEN4_SERIAL_SHARDS")
        .map(PathBuf::from)
        .ok_or_else(|| Error::Msg("set CANDLE_QWEN4_SERIAL_SHARDS".into()))?;
    let lock: ReleasePins =
        serde_json::from_slice(include_bytes!("../../../../docs/qwen4/sources.lock.json"))
            .map_err(Error::wrap)?;
    let name = "model-00031-of-00033.safetensors";
    let mut source = Shards::empty();
    source.add_pinned(&directory, name, &lock.safetensors_files[name])?;
    let tensor = source
        .stage(3 * 2_097_152, DType::BF16)
        .tensor("layers.39.mlp.experts.down_proj", Some(5))?;
    assert_eq!(tensor.dims(), &[2048, 512]);
    let mut digest = Sha256::new();
    for value in tensor.flatten_all()?.to_vec1::<half::bf16>()? {
        digest.update(value.to_bits().to_le_bytes());
    }
    let hash = format!("{:x}", digest.finalize());
    assert_eq!(
        hash,
        "5619d25100bd0dfdc0c66eab41ba3cd4954fab079edd547abb96c721524f2b4f"
    );
    println!("authenticated shard=31 layer=39 expert=5 bytes=2097152 sha256={hash}");
    Ok(())
}

pub(super) struct Stage<'a> {
    source: &'a mut Shards,
    limit: usize,
    dtype: DType,
    payload_bytes: usize,
}

impl Stage<'_> {
    pub(super) fn prefix(&self, prefix: &str) -> Vec<String> {
        self.source
            .entries
            .keys()
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect()
    }

    pub(super) fn tensor(&mut self, name: &str, expert: Option<u32>) -> Result<Tensor> {
        let entry =
            self.source.entries.get(name).ok_or_else(|| {
                Error::Msg(format!("qwen4 CPU text: missing pinned tensor {name}"))
            })?;
        let dtype = match entry.info.dtype.as_str() {
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            _ => bail!("qwen4 CPU text: unsupported weight dtype for {name}"),
        };
        if dtype != self.dtype {
            bail!("qwen4 CPU text: unexpected weight dtype for {name}")
        }
        let dims = |v: &[u64]| {
            v.iter()
                .map(|&n| usize::try_from(n).map_err(Error::wrap))
                .collect::<Result<Vec<_>>>()
        };
        let full_shape = dims(&entry.info.shape)?;
        let bytes = |shape: &[usize]| {
            shape
                .iter()
                .try_fold(dtype.size_in_bytes(), |size, &n| size.checked_mul(n))
                .filter(|&n| n != 0)
                .ok_or_else(|| Error::Msg(format!("qwen4 CPU text: invalid byte size for {name}")))
        };
        let [start, end] = entry.info.data_offsets;
        let full = bytes(&full_shape)?;
        if end - start != full as u64 {
            bail!("qwen4 CPU text: pinned tensor byte size mismatch for {name}")
        }
        let (within, shape) = if let Some(id) = expert {
            let [count, matrix @ ..] = full_shape.as_slice() else {
                bail!("qwen4 CPU text: expert tensor has no expert dimension for {name}")
            };
            if matrix.len() != 2 || id as usize >= *count {
                bail!("qwen4 CPU text: expert {id} is outside {name}")
            }
            (bytes(matrix)? * id as usize, matrix)
        } else {
            (0, full_shape.as_slice())
        };
        let len = bytes(shape)?;
        self.payload_bytes = self
            .payload_bytes
            .checked_add(len)
            .filter(|n| {
                n.checked_mul(3)
                    .is_some_and(|resident| resident <= self.limit)
            })
            .ok_or_else(|| {
                Error::Msg(format!(
                    "qwen4 CPU text: weight stage exceeds {} bytes at {name}",
                    self.limit
                ))
            })?;
        let offset = entry
            .offset
            .checked_add(start)
            .and_then(|base| base.checked_add(within as u64))
            .ok_or_else(|| {
                Error::Msg(format!("qwen4 CPU text: pinned offset overflow for {name}"))
            })?;
        let raw = self.source.files[entry.file].read_at(offset, len)?;
        Tensor::from_raw_buffer(&raw, dtype, shape, &Device::Cpu)
    }
}
