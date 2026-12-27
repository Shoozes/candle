//! Bounded CPU reads from the Qwen4-Exp GGUF PLE table.

use super::gguf_split::{self, Parts, Table, BLOCK_BYTES, BLOCK_WIDTH};
use super::ngram::{self, Layout};
#[cfg(test)]
use candle::quantized::gguf_file::Directory;
use candle::quantized::gguf_file::Value;
use candle::{bail, Error, Result};
use half::{bf16, f16};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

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
    bf16: bool,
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
        let (mut parts, table) = gguf_split::open(paths)?;
        let (reader, ()) =
            Self::from_split(&mut parts, table, config, limits, spec, |_, _| Ok(()))?;
        Ok(reader)
    }

    pub(super) fn from_split<T>(
        parts: &mut Parts,
        table: Option<Table>,
        config: ngram::Config,
        limits: ngram::Limits,
        spec: Spec,
        load: impl FnOnce(&mut Parts, &Layout) -> Result<T>,
    ) -> Result<(Self, T)> {
        if config.shard_count != 1 || spec.layer < 0 {
            bail!("qwen4 GGUF PLE: expected an ordered split and one table with a zero-based layer")
        }
        let width = config.row_width;
        let padded = config.padded_rows;
        let table = table.ok_or_else(|| Error::msg("qwen4 GGUF PLE: missing packed table"))?;
        if width == 0
            || width > limits.max_row_width
            || (!table.bf16 && !width.is_multiple_of(BLOCK_WIDTH))
        {
            bail!("qwen4 GGUF PLE: row width is out of bounds for the table dtype")
        }
        let stride = if table.bf16 {
            width.checked_mul(2)
        } else {
            (width / BLOCK_WIDTH).checked_mul(BLOCK_BYTES)
        }
        .ok_or_else(|| Error::msg("qwen4 GGUF PLE: row stride overflow"))?;
        let row_bytes = width
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| Error::msg("qwen4 GGUF PLE: decoded row size overflow"))?;
        if spec.max_decoded_bytes < row_bytes {
            bail!("qwen4 GGUF PLE: decoded byte limit must admit at least one row")
        }
        let metadata = &parts[0].1.metadata;
        if !matches!(metadata.get("general.architecture"), Some(Value::String(value)) if value=="qwen4exp")
            || !matches!(metadata.get("qwen4exp.ple.layers"), Some(Value::Array(layers)) if matches!(layers.as_slice(), [Value::I32(layer)] if *layer==spec.layer))
            || !matches!(metadata.get("qwen4exp.ple.conv_kernel"), Some(Value::U32(n)) if *n==spec.convolution_kernel && *n>0)
        {
            bail!("qwen4 GGUF PLE: architecture, exact zero-based layer or convolution kernel differs")
        }
        let layout = Layout::from_gguf_metadata(config, metadata, limits)?;
        if u64::try_from(table.rows).map_err(Error::wrap)? != padded || table.width != width {
            bail!("qwen4 GGUF PLE: table differs from the configured padded geometry")
        }
        let loaded = load(parts, &layout)?;
        // Every sparse reader seeks before reading, including when a Prefix
        // alternates PLE reads with embedding and expert reads on this file.
        let file = parts[table.part].0.try_clone()?;
        let reader = Self {
            layout,
            convolution_kernel: spec.convolution_kernel,
            table: PackedTable {
                file,
                offset: table.offset,
                stride,
                bf16: table.bf16,
                max_decoded_bytes: spec.max_decoded_bytes,
            },
        };
        Ok((reader, loaded))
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
        if self.bf16 && !rows.is_empty() {
            return read_bf16_rows(
                &mut self.file,
                self.offset,
                layout.row_width(),
                layout.logical_rows(),
                rows,
                self.max_decoded_bytes,
                &mut 0,
            );
        }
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
            #[cfg(test)]
            super::gguf_weight::read_attempts::record(super::gguf_weight::read_attempts::Kind::Ple);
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

pub(super) fn read_bf16_rows(
    file: &mut File,
    offset: u64,
    width: usize,
    logical_rows: u64,
    rows: &[u64],
    max_bytes: usize,
    read_count: &mut usize,
) -> Result<Vec<f32>> {
    let (stride, mut output) = bf16_output(width, logical_rows, rows, max_bytes)?;
    fill_bf16_rows(offset, stride, rows, &mut output, |start, bytes| {
        file.seek(SeekFrom::Start(start))?;
        *read_count = read_count.saturating_add(1);
        file.read_exact(bytes)
    })?;
    Ok(output)
}

fn bf16_output(
    width: usize,
    logical_rows: u64,
    rows: &[u64],
    max_bytes: usize,
) -> Result<(usize, Vec<f32>)> {
    let elements = rows
        .len()
        .checked_mul(width)
        .ok_or_else(|| Error::msg("Qwen4 mixed GGUF: BF16 row batch too large"))?;
    if width == 0
        || rows.is_empty()
        || elements > max_bytes / std::mem::size_of::<f32>()
        || rows.iter().any(|&row| row >= logical_rows)
    {
        bail!("Qwen4 mixed GGUF: BF16 row request out of range or beyond the decoded byte limit")
    }
    let stride = width
        .checked_mul(2)
        .ok_or_else(|| Error::msg("Qwen4 mixed GGUF: BF16 stride overflow"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(elements).map_err(Error::wrap)?;
    output.resize(elements, 0.);
    Ok((stride, output))
}

fn fill_bf16_rows(
    offset: u64,
    stride: usize,
    rows: &[u64],
    output: &mut [f32],
    mut read: impl FnMut(u64, &mut [u8]) -> std::io::Result<()>,
) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(stride).map_err(Error::wrap)?;
    bytes.resize(stride, 0);
    for (&row, dst) in rows.iter().zip(output.chunks_exact_mut(stride / 2)) {
        let start = row_offset(offset, u64::try_from(stride).map_err(Error::wrap)?, row)?;
        read(start, &mut bytes)?;
        for (slot, pair) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
            let value = bf16::from_le_bytes([pair[0], pair[1]]);
            if !value.is_finite() {
                bail!("Qwen4 mixed GGUF: non-finite BF16 row value")
            }
            *slot = value.to_f32();
        }
    }
    Ok(())
}

/// Keep independent cursors on the authenticated file for resident PLE.
/// File::try_clone shares the cursor and opening by name can change the file.
#[cfg(all(windows, feature = "cuda"))]
pub(super) struct ResidentRows {
    lanes: Vec<File>,
    offset: u64,
    max_decoded_bytes: usize,
}

#[cfg(all(windows, feature = "cuda"))]
impl ResidentRows {
    pub(super) fn new(table: &PackedTable) -> Result<Self> {
        use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn ReOpenFile(file: RawHandle, access: u32, share: u32, flags: u32) -> RawHandle;
        }
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_DELETE: u32 = 4;
        if !table.bf16 {
            bail!("qwen4 CUDA: resident PLE requires a BF16 table")
        }
        let mut lanes = Vec::new();
        for _ in 0..rayon::current_num_threads().min(8) {
            // SAFETY: the borrowed handle stays live. ReOpenFile returns a new,
            // synchronous handle to the same object with writes still excluded.
            let handle = unsafe {
                ReOpenFile(
                    table.file.as_raw_handle(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_DELETE,
                    0,
                )
            };
            if handle as isize == -1 {
                return Err(std::io::Error::last_os_error().into());
            }
            // SAFETY: transfer this new, valid handle to exactly one File.
            lanes.push(unsafe { File::from_raw_handle(handle) });
        }
        Ok(Self {
            lanes,
            offset: table.offset,
            max_decoded_bytes: table.max_decoded_bytes,
        })
    }

    pub(super) fn read(&mut self, layout: &Layout, rows: &[u64]) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        use std::os::windows::fs::FileExt;
        let width = layout.row_width();
        let (stride, mut output) =
            bf16_output(width, layout.logical_rows(), rows, self.max_decoded_bytes)?;
        let chunk = rows.len().div_ceil(self.lanes.len());
        // A lane owns whole rows in the single admitted output, including duplicates.
        self.lanes
            .par_iter_mut()
            .zip(rows.par_chunks(chunk))
            .zip(output.par_chunks_mut(chunk * width))
            .try_for_each(|((file, ids), dst)| {
                fill_bf16_rows(self.offset, stride, ids, dst, |start, bytes| {
                    let n = file.seek_read(bytes, start)?;
                    file.read_exact(&mut bytes[n..])
                })
            })?;
        Ok(output)
    }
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
