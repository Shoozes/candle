//! CPU projection check for the pinned LFM2.5-230M layer-0 w3 experiment.

use anyhow::{ensure, Context, Result};
use candle::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle::{Device, Module, Tensor};
use clap::Parser;
use std::{borrow::Cow, fs::File, io::Read, path::PathBuf, sync::Arc};

const INPUT: usize = 1024;
const OUTPUT: usize = 2560;
const PACKED_BYTES: usize = 573_440;
const CASE_ROWS: usize = 3;

#[derive(Parser)]
struct Args {
    /// Fresh fixture directory exported by tools.lfm2.w3.
    bundle: PathBuf,
}

fn read_fixed(path: PathBuf, size: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(size + 1);
    File::open(&path)
        .with_context(|| format!("open {}", path.display()))?
        .take((size + 1) as u64)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() == size,
        "wrong byte count for {}",
        path.display()
    );
    Ok(bytes)
}

fn read_f32(path: PathBuf, len: usize) -> Result<Vec<f32>> {
    let bytes = read_fixed(path, len * size_of::<f32>())?;
    let (chunks, remainder) = bytes.as_chunks::<4>();
    ensure!(remainder.is_empty(), "partial F32 value");
    let values: Vec<_> = chunks.iter().copied().map(f32::from_le_bytes).collect();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite fixture values"
    );
    Ok(values)
}

fn main() -> Result<()> {
    let root = Args::parse().bundle;
    let bytes = read_fixed(root.join("w3.ptq1"), PACKED_BYTES)?;
    let input = read_f32(root.join("rotated-input.f32"), CASE_ROWS * INPUT)?;
    let expected = read_f32(root.join("expected-output.f32"), CASE_ROWS * OUTPUT)?;
    let cpu = &Device::Cpu;
    let storage = QStorage::from_data(Cow::Owned(bytes), cpu, GgmlDType::PTQ1_0)?;
    let weights = QTensor::new(storage, (OUTPUT, INPUT))?;
    let packed_bytes = weights.storage_size_in_bytes();
    ensure!(
        packed_bytes == PACKED_BYTES,
        "unexpected packed CPU storage size"
    );
    let matmul = QMatMul::QTensor(Arc::new(weights));
    let input = Tensor::from_vec(input, (CASE_ROWS, INPUT), cpu)?;
    let measure = |start: usize, rows: usize| -> Result<f32> {
        let actual = matmul
            .forward(&input.narrow(0, start, rows)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let target = &expected[start * OUTPUT..(start + rows) * OUTPUT];
        let mut max = 0f32;
        for (value, reference) in actual.iter().zip(target) {
            ensure!(value.is_finite(), "nonfinite Candle projection");
            max = max.max((value - reference).abs());
        }
        ensure!(
            actual.len() == target.len() && max <= 2e-5,
            "projection differs by {max}"
        );
        Ok(max)
    };
    let multirow = measure(0, 2)?;
    let single_row = measure(2, 1)?;
    println!("{{\"packed_bytes\":{packed_bytes},\"multirow_max_abs\":{multirow},\"single_row_max_abs\":{single_row}}}");
    Ok(())
}
