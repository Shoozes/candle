//! Shape-checked weight reads from an admitted Qwen4 GGUF split.

use super::{bf16_projection::Projection, gguf_split::Parts};
use candle::quantized::{
    gguf_file::{Directory, TensorInfo},
    GgmlDType, QTensor,
};
use candle::{bail, Device, Error, Result, Shape, Tensor};
use half::{bf16, f16};
use std::fs::File;

#[cfg(test)]
pub(super) mod read_attempts {
    use std::cell::Cell;
    use std::io::{Read, Seek, SeekFrom};
    use std::time::{Duration, Instant};

    // These GGUF file reads run synchronously on the caller's thread.
    thread_local! {
        static COUNTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
        static MEASURE: Cell<Option<Payload>> = const { Cell::new(None) };
    }

    pub(in crate::models::qwen4) enum Kind {
        Embedding,
        Expert,
        Ple,
    }

    pub(in crate::models::qwen4) fn record(kind: Kind) {
        let mut counts = COUNTS.get();
        counts[kind as usize] += 1;
        COUNTS.set(counts);
    }

    pub(in crate::models::qwen4) fn snapshot() -> [usize; 3] {
        COUNTS.get()
    }

    #[derive(Default, Clone, Copy)]
    pub(in crate::models::qwen4) struct Payload {
        pub bytes: usize,
        pub io: Duration,
        pub matrices: usize,
    }

    pub(in crate::models::qwen4) fn start() {
        MEASURE.set(Some(Payload::default()));
    }

    pub(in crate::models::qwen4) fn finish() -> Option<Payload> {
        MEASURE.take()
    }

    // Time the original reader. The remaining load time includes allocation,
    // validation and constructing the packed QTensor, without dequantizing it.
    struct TimedFile<'a>(&'a mut std::fs::File, Payload);

    impl Seek for TimedFile<'_> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            let start = Instant::now();
            let result = self.0.seek(pos);
            self.1.io += start.elapsed();
            result
        }
    }

    impl Read for TimedFile<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let start = Instant::now();
            let n = self.0.read(buf)?;
            self.1.io += start.elapsed();
            self.1.bytes += n;
            Ok(n)
        }
    }

    pub(super) fn measure(
        info: &super::TensorInfo,
        file: &mut std::fs::File,
        offset: u64,
    ) -> Option<candle::Result<super::QTensor>> {
        let mut reader = TimedFile(file, MEASURE.get()?);
        let weight = info.read(&mut reader, offset, &super::Device::Cpu);
        reader.1.matrices += 1;
        MEASURE.set(Some(reader.1));
        Some(weight)
    }
}

pub(super) struct Location {
    part: usize,
    info: TensorInfo,
    bytes: usize,
    name: String,
}

impl Location {
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn part(&self) -> usize {
        self.part
    }

    pub(super) fn dtype(&self) -> GgmlDType {
        self.info.ggml_dtype
    }

    pub(super) fn find_for(
        parts: &Parts,
        name: String,
        released: GgmlDType,
        shape: &[usize],
    ) -> Result<Self> {
        let dtype = if parts.is_gsq_rco() {
            parts
                .iter()
                .find_map(|(_, directory)| directory.tensor_infos.get(&name))
                .ok_or_else(|| Error::msg(format!("Qwen4 GSQ-RCO: missing bound tensor {name}")))?
                .dtype()?
        } else {
            released
        };
        Self::find(parts, name, dtype, shape)
    }

    pub(super) fn find(
        parts: &[(File, Directory)],
        name: String,
        dtype: GgmlDType,
        shape: &[usize],
    ) -> Result<Self> {
        let (part, raw) = parts
            .iter()
            .enumerate()
            .find_map(|(part, (_, directory))| {
                directory.tensor_infos.get(&name).map(|entry| (part, entry))
            })
            .ok_or_else(|| Error::msg(format!("qwen4 GGUF: missing tensor {name}")))?;
        if raw.dtype()? != dtype || raw.shape.dims() != shape {
            bail!("qwen4 GGUF: {name} requires {dtype:?} and shape {shape:?}")
        }
        Ok(Self {
            part,
            info: TensorInfo {
                ggml_dtype: dtype,
                shape: raw.shape.clone(),
                offset: raw.offset,
            },
            bytes: raw.packed_size()?,
            name,
        })
    }

    /// Read only requested token rows in the admitted storage format.
    pub(super) fn embedding(&self, parts: &mut [(File, Directory)], ids: &[u32]) -> Result<Tensor> {
        let (rows, width) = self.info.shape.dims2()?;
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= rows) {
            bail!(
                "qwen4 GGUF: {} received an empty or out-of-range token batch",
                self.name
            )
        }
        if self.dtype() == GgmlDType::BF16 {
            let bytes = super::gguf_prefix::memory::product(&[ids.len(), width, size_of::<f32>()])?;
            let row_ids = ids.iter().copied().map(u64::from).collect::<Vec<_>>();
            let values = self.bf16_rows(parts, &row_ids, rows as u64, bytes, &mut 0)?;
            return Tensor::from_vec(values, (ids.len(), width), &Device::Cpu);
        }
        let stride = self.bytes / rows;
        let (file, directory) = &mut parts[self.part];
        let mut output = Vec::new();
        output.try_reserve_exact(ids.len()).map_err(Error::wrap)?;
        for &id in ids {
            let offset = u64::from(id)
                .checked_mul(u64::try_from(stride).map_err(Error::wrap)?)
                .and_then(|row| self.info.offset.checked_add(row))
                .ok_or_else(|| Error::msg("qwen4 GGUF: token row offset overflow"))?;
            let info = TensorInfo {
                ggml_dtype: GgmlDType::Q8_0,
                shape: Shape::from((1, width)),
                offset,
            };
            #[cfg(test)]
            read_attempts::record(read_attempts::Kind::Embedding);
            let weight = info.read(file, directory.tensor_data_offset, &Device::Cpu)?;
            let data = weight.data()?;
            check_q8(&data, stride, &self.name)?;
            output.push(weight.dequantize(&Device::Cpu)?);
        }
        Tensor::cat(&output, 0)
    }

    pub(super) fn read(&self, parts: &mut [(File, Directory)]) -> Result<QTensor> {
        let (file, directory) = &mut parts[self.part];
        self.info
            .read(file, directory.tensor_data_offset, &Device::Cpu)
    }

    pub(super) fn bf16_rows(
        &self,
        parts: &mut [(File, Directory)],
        ids: &[u64],
        logical_rows: u64,
        max_bytes: usize,
        read_count: &mut usize,
    ) -> Result<Vec<f32>> {
        let (rows, width) = self.info.shape.dims2()?;
        if self.info.ggml_dtype != GgmlDType::BF16 || logical_rows > rows as u64 {
            bail!(
                "Qwen4 mixed GGUF: invalid BF16 row binding for {}",
                self.name
            )
        }
        let (file, directory) = &mut parts[self.part];
        let offset = directory
            .tensor_data_offset
            .checked_add(self.info.offset)
            .ok_or_else(|| Error::msg("Qwen4 mixed GGUF: BF16 table offset overflow"))?;
        super::gguf_ple_rows::read_bf16_rows(
            file,
            offset,
            width,
            logical_rows,
            ids,
            max_bytes,
            read_count,
        )
    }

    pub(super) fn read_q8(&self, parts: &mut [(File, Directory)]) -> Result<QTensor> {
        let tensor = self.read(parts)?;
        {
            let data = tensor.data()?;
            check_q8(&data, self.bytes, &self.name)?;
        }
        Ok(tensor)
    }

    pub(super) fn read_packed(&self, parts: &mut [(File, Directory)]) -> Result<QTensor> {
        match self.dtype() {
            GgmlDType::Q8_0 => self.read_q8(parts),
            GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K | GgmlDType::Iq4Xs => self.read(parts),
            dtype => bail!(
                "qwen4 GGUF: unsupported packed projection {dtype:?} for {}",
                self.name
            ),
        }
    }

    pub(super) fn read_projection(&self, parts: &mut [(File, Directory)]) -> Result<Projection> {
        if self.dtype() == GgmlDType::BF16 {
            Ok(Projection::GgufBf16(self.read_bf16(parts)?))
        } else {
            Ok(Projection::gguf(self.read_packed(parts)?))
        }
    }

    pub(super) fn read_bf16(&self, parts: &mut [(File, Directory)]) -> Result<Tensor> {
        let tensor = self.read(parts)?;
        let data = tensor.data()?;
        if data.len() != self.bytes || !data.len().is_multiple_of(2) {
            bail!("qwen4 GGUF: {} has invalid BF16 data", self.name)
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(data.len() / 2)
            .map_err(Error::wrap)?;
        for bytes in data.chunks_exact(2) {
            let value = bf16::from_le_bytes([bytes[0], bytes[1]]);
            if !value.is_finite() {
                bail!("qwen4 GGUF: {} has invalid BF16 data", self.name)
            }
            values.push(value);
        }
        Tensor::from_vec(values, self.info.shape.clone(), &Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn expert_shape(&self) -> Result<(usize, usize, usize)> {
        self.info.shape.dims3()
    }

    pub(super) fn expert_bytes(&self) -> Result<usize> {
        let (experts, _, _) = self.info.shape.dims3()?;
        self.bytes
            .checked_div(experts)
            .ok_or_else(|| Error::msg("qwen4 GGUF: empty expert bank"))
    }

    pub(super) fn read_q4k_expert(
        &self,
        parts: &mut [(File, Directory)],
        id: u32,
    ) -> Result<QTensor> {
        let weight = self.read_expert(parts, id, GgmlDType::Q4K)?;
        let bytes = self.expert_bytes()?;
        let data = weight.data()?;
        if data.len() != bytes
            || data.chunks_exact(GgmlDType::Q4K.type_size()).any(|block| {
                !f16::from_le_bytes([block[0], block[1]]).is_finite()
                    || !f16::from_le_bytes([block[2], block[3]]).is_finite()
            })
        {
            bail!(
                "qwen4 GGUF: {} has invalid Q4_K data for expert {id}",
                self.name
            )
        }
        drop(data);
        Ok(weight)
    }

    pub(super) fn read_routed(&self, parts: &mut [(File, Directory)], id: u32) -> Result<QTensor> {
        match self.dtype() {
            GgmlDType::Q4K => self.read_q4k_expert(parts, id),
            dtype if dtype.is_imported_iq() => self.read_expert(parts, id, dtype),
            dtype => bail!(
                "qwen4 GGUF: unsupported expert format {dtype:?} for {}",
                self.name
            ),
        }
    }

    pub(super) fn read_routed_down(
        &self,
        parts: &mut [(File, Directory)],
        id: u32,
    ) -> Result<QTensor> {
        if self.dtype() != GgmlDType::PTQ1_0 {
            return self.read_routed(parts, id);
        }
        let weight = self.read_expert(parts, id, GgmlDType::PTQ1_0)?;
        for block in weight.data()?.chunks_exact(GgmlDType::PTQ1_0.type_size()) {
            let scale_bytes = &block[block.len() - 2..];
            let scale = f16::from_le_bytes([scale_bytes[0], scale_bytes[1]]);
            if !scale.is_finite() {
                bail!(
                    "qwen4 GGUF: {} has invalid PTQ1_0 data for expert {id}",
                    self.name
                )
            }
        }
        Ok(weight)
    }

    pub(super) fn read_expert(
        &self,
        parts: &mut [(File, Directory)],
        id: u32,
        dtype: GgmlDType,
    ) -> Result<QTensor> {
        let (experts, rows, width) = self.info.shape.dims3()?;
        if id as usize >= experts || self.info.ggml_dtype != dtype {
            if dtype == GgmlDType::Q4K {
                bail!("qwen4 GGUF: invalid Q4_K expert {id} in {}", self.name)
            }
            bail!("qwen4 GGUF: invalid {dtype:?} expert {id} in {}", self.name)
        }
        let bytes = self.expert_bytes()?;
        let offset = u64::from(id)
            .checked_mul(u64::try_from(bytes).map_err(Error::wrap)?)
            .and_then(|offset| self.info.offset.checked_add(offset))
            .ok_or_else(|| Error::msg("qwen4 GGUF: expert offset overflow"))?;
        let info = TensorInfo {
            ggml_dtype: dtype,
            shape: Shape::from((rows, width)),
            offset,
        };
        let (file, directory) = &mut parts[self.part];
        #[cfg(test)]
        {
            read_attempts::record(read_attempts::Kind::Expert);
            if let Some(result) = read_attempts::measure(&info, file, directory.tensor_data_offset)
            {
                return result;
            }
        }
        info.read(file, directory.tensor_data_offset, &Device::Cpu)
    }

    pub(super) fn read_f32(&self, parts: &mut [(File, Directory)]) -> Result<Tensor> {
        let tensor = self.read(parts)?.dequantize(&Device::Cpu)?;
        if tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .any(|v| !v.is_finite())
        {
            bail!("qwen4 GGUF: {} has a non-finite weight", self.name)
        }
        Ok(tensor)
    }
}

fn check_q8(data: &[u8], bytes: usize, name: &str) -> Result<()> {
    if data.len() != bytes
        || data
            .chunks_exact(GgmlDType::Q8_0.type_size())
            .any(|block| !f16::from_le_bytes([block[0], block[1]]).is_finite())
    {
        bail!("qwen4 GGUF: {name} has invalid Q8_0 data")
    }
    Ok(())
}

pub(super) fn require_weight_budget(weights: &[&Location], max_bytes: usize) -> Result<()> {
    let bytes = weights
        .iter()
        .try_fold(0usize, |total, weight| total.checked_add(weight.bytes))
        .ok_or_else(|| Error::msg("qwen4 GGUF: weight byte total overflow"))?;
    if bytes > max_bytes {
        bail!("qwen4 GGUF: weights need {bytes} bytes, limit is {max_bytes}")
    }
    Ok(())
}
