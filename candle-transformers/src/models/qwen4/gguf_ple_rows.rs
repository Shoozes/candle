//! Bounded CPU reads from the Qwen4-Exp GGUF PLE table.

use super::ngram::{self, Layout};
use candle::quantized::gguf_file::{ContentReadLimits, Directory, Value};
use candle::{bail, Error, Result};
use half::f16;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

const TABLE: &str = "per_layer_token_embd.weight";
const SCALE: &str = "per_layer_token_embd.scale";
const IQ4_NL: u32 = 20;
const BLOCK_WIDTH: usize = 32;
const BLOCK_BYTES: usize = 18;
const DIRECTORY_LIMITS: ContentReadLimits = ContentReadLimits {
    max_tensor_count: 4096,
    max_metadata_count: 256,
    max_string_length: 1024 * 1024,
    max_array_elements: 512 * 1024,
    max_header_bytes: 16 * 1024 * 1024,
};
const CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// PLE placement and a caller-selected upper bound on decoded row bytes per read.
pub struct Spec {
    pub layer: i32,
    pub convolution_kernel: u32,
    pub max_decoded_bytes: usize,
}

/// A validated split directory and one retained handle to the shared packed table.
pub struct RowReader {
    layout: Layout,
    convolution_kernel: u32,
    table: PackedTable,
}

pub(super) struct PackedTable {
    file: File,
    offset: u64,
    stride: usize,
    max_decoded_bytes: usize,
}

impl RowReader {
    /// Admit all parts in split order. `config.shard_count` describes the table,
    /// which occupies a single tensor even when the GGUF itself has multiple parts.
    pub fn open(
        paths: &[PathBuf],
        config: ngram::Config,
        limits: ngram::Limits,
        spec: Spec,
    ) -> Result<Self> {
        if paths.is_empty() || paths.len() > 16 || config.shard_count != 1 || spec.layer < 0 {
            bail!("qwen4 GGUF PLE: expected an ordered split and one table with a zero-based layer")
        }
        let width = config.row_width;
        let padded = config.padded_rows;
        if width == 0 || width > limits.max_row_width || !width.is_multiple_of(BLOCK_WIDTH) {
            bail!("qwen4 GGUF PLE: IQ4_NL row width must be a bounded multiple of 32")
        }
        let stride = (width / BLOCK_WIDTH)
            .checked_mul(BLOCK_BYTES)
            .ok_or_else(|| Error::msg("qwen4 GGUF PLE: row stride overflow"))?;
        let row_bytes = width
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| Error::msg("qwen4 GGUF PLE: decoded row size overflow"))?;
        if spec.max_decoded_bytes < row_bytes {
            bail!("qwen4 GGUF PLE: decoded byte limit must admit at least one row")
        }
        let mut parts = Vec::with_capacity(paths.len());
        let mut total = None;
        let mut seen = HashSet::new();
        let mut table = None;
        for (index, path) in paths.iter().enumerate() {
            let mut file = File::open(path).map_err(|e| {
                Error::msg(format!("qwen4 GGUF PLE: opening {}: {e}", path.display()))
            })?;
            let directory = Directory::read_with_limits(&mut file, DIRECTORY_LIMITS)?;
            let metadata = &directory.metadata;
            if !matches!(metadata.get("split.no"), Some(Value::U16(n)) if usize::from(*n)==index)
                || !matches!(metadata.get("split.count"), Some(Value::U16(n)) if usize::from(*n)==paths.len())
            {
                bail!("qwen4 GGUF PLE: unexpected split ordinal or part count at part {index}")
            }
            let Some(Value::I32(count)) = metadata.get("split.tensors.count") else {
                bail!("qwen4 GGUF PLE: missing I32 total tensor count at part {index}")
            };
            if *count <= 0 || total.is_some_and(|expected| expected != *count) {
                bail!("qwen4 GGUF PLE: inconsistent split tensor counts")
            }
            total = Some(*count);
            let mut entries: Vec<_> = directory.tensor_infos.iter().collect();
            entries.sort_unstable_by_key(|(_, info)| info.offset);
            let mut previous_end = directory.tensor_data_offset;
            for (name, entry) in entries {
                if name == SCALE {
                    bail!("qwen4 GGUF PLE: separate table scale is unsupported")
                }
                if !seen.insert(name.clone()) {
                    bail!("qwen4 GGUF PLE: duplicate tensor {name} across split parts")
                }
                let start = directory
                    .tensor_data_offset
                    .checked_add(entry.offset)
                    .ok_or_else(|| Error::msg("qwen4 GGUF PLE: tensor offset overflow"))?;
                let bytes = if name == TABLE {
                    if entry.ggml_type != IQ4_NL
                        || entry.shape.dims2()?
                            != (usize::try_from(padded).map_err(Error::wrap)?, width)
                    {
                        bail!(
                            "qwen4 GGUF PLE: table needs IQ4_NL and the configured padded geometry"
                        )
                    }
                    table = Some((index, start));
                    padded
                        .checked_mul(u64::try_from(stride).map_err(Error::wrap)?)
                        .ok_or_else(|| Error::msg("qwen4 GGUF PLE: packed table size overflow"))?
                } else {
                    u64::try_from(entry.packed_size()?).map_err(Error::wrap)?
                };
                let end = start
                    .checked_add(bytes)
                    .ok_or_else(|| Error::msg("qwen4 GGUF PLE: tensor span overflow"))?;
                if !entry.offset.is_multiple_of(directory.alignment)
                    || start < previous_end
                    || end > directory.file_size
                {
                    bail!("qwen4 GGUF PLE: misaligned, overlapping or truncated tensor {name}")
                }
                previous_end = end;
            }
            parts.push((file, directory.metadata));
        }
        if total.and_then(|n| usize::try_from(n).ok()) != Some(seen.len()) {
            bail!("qwen4 GGUF PLE: split tensor total does not match the directory")
        }
        let metadata = &parts[0].1;
        if !matches!(metadata.get("general.architecture"), Some(Value::String(value)) if value=="qwen4exp")
            || !matches!(metadata.get("qwen4exp.ple.layers"), Some(Value::Array(layers)) if matches!(layers.as_slice(), [Value::I32(layer)] if *layer==spec.layer))
            || !matches!(metadata.get("qwen4exp.ple.conv_kernel"), Some(Value::U32(n)) if *n==spec.convolution_kernel && *n>0)
        {
            bail!("qwen4 GGUF PLE: architecture, exact zero-based layer or convolution kernel differs")
        }
        let layout = Layout::from_gguf_metadata(config, metadata, limits)?;
        let (index, offset) =
            table.ok_or_else(|| Error::msg("qwen4 GGUF PLE: missing packed table"))?;
        let (file, _) = parts.swap_remove(index);
        Ok(Self {
            layout,
            convolution_kernel: spec.convolution_kernel,
            table: PackedTable {
                file,
                offset,
                stride,
                max_decoded_bytes: spec.max_decoded_bytes,
            },
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub(super) fn convolution_kernel(&self) -> u32 {
        self.convolution_kernel
    }

    pub(super) fn table_and_layout(&mut self) -> (&mut PackedTable, &Layout) {
        (&mut self.table, &self.layout)
    }

    /// Return only the requested FP32 rows in request order, including duplicates.
    pub fn read_rows(&mut self, rows: &[u64]) -> Result<Vec<f32>> {
        self.table.read_rows(&self.layout, rows)
    }
}

impl PackedTable {
    pub(super) fn read_rows(&mut self, layout: &Layout, rows: &[u64]) -> Result<Vec<f32>> {
        let count = rows
            .len()
            .checked_mul(layout.row_width())
            .ok_or_else(|| Error::msg("qwen4 GGUF PLE: row batch size overflow"))?;
        if count > self.max_decoded_bytes / std::mem::size_of::<f32>()
            || rows.iter().any(|row| *row >= layout.logical_rows())
        {
            bail!(
                "qwen4 GGUF PLE: request exceeds the decoded byte limit or contains a padding row"
            )
        }
        let mut output = Vec::new();
        output.try_reserve_exact(count).map_err(Error::wrap)?;
        let mut bytes = vec![0; self.stride];
        let stride = u64::try_from(self.stride).map_err(Error::wrap)?;
        for &row in rows {
            let start = row_offset(self.offset, stride, row)?;
            self.file.seek(SeekFrom::Start(start))?;
            self.file.read_exact(&mut bytes)?;
            decode_row(&bytes, &mut output)?;
        }
        Ok(output)
    }
}

fn row_offset(table: u64, stride: u64, row: u64) -> Result<u64> {
    row.checked_mul(stride)
        .and_then(|n| table.checked_add(n))
        .ok_or_else(|| Error::msg("qwen4 GGUF PLE: row offset overflow"))
}

fn decode_row(bytes: &[u8], output: &mut Vec<f32>) -> Result<()> {
    for block in bytes.chunks_exact(BLOCK_BYTES) {
        let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        if !scale.is_finite() {
            bail!("qwen4 GGUF PLE: non-finite IQ4_NL scale")
        }
        output.extend(
            block[2..]
                .iter()
                .map(|code| scale * f32::from(CODEBOOK[usize::from(code & 0xf)])),
        );
        output.extend(
            block[2..]
                .iter()
                .map(|code| scale * f32::from(CODEBOOK[usize::from(code >> 4)])),
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "gguf_ple_rows_tests.rs"]
pub(super) mod tests;
