//! Shape-checked weight reads from an admitted Qwen4 GGUF split.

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

    // These GGUF file reads run synchronously on the caller's thread.
    thread_local! {
        static COUNTS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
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

    /// Read only requested token rows, using the existing Q8_0 decoder.
    pub(super) fn embedding(&self, parts: &mut [(File, Directory)], ids: &[u32]) -> Result<Tensor> {
        let (rows, width) = self.info.shape.dims2()?;
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= rows) {
            bail!(
                "qwen4 GGUF: {} received an empty or out-of-range token batch",
                self.name
            )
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

    fn read(&self, parts: &mut [(File, Directory)]) -> Result<QTensor> {
        let (file, directory) = &mut parts[self.part];
        self.info
            .read(file, directory.tensor_data_offset, &Device::Cpu)
    }

    pub(super) fn read_q8(&self, parts: &mut [(File, Directory)]) -> Result<QTensor> {
        let tensor = self.read(parts)?;
        {
            let data = tensor.data()?;
            check_q8(&data, self.bytes, &self.name)?;
        }
        Ok(tensor)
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
        let (experts, rows, width) = self.info.shape.dims3()?;
        if id as usize >= experts || self.info.ggml_dtype != GgmlDType::Q4K {
            bail!("qwen4 GGUF: invalid Q4_K expert {id} in {}", self.name)
        }
        let bytes = self.expert_bytes()?;
        let offset = u64::from(id)
            .checked_mul(u64::try_from(bytes).map_err(Error::wrap)?)
            .and_then(|offset| self.info.offset.checked_add(offset))
            .ok_or_else(|| Error::msg("qwen4 GGUF: expert offset overflow"))?;
        let info = TensorInfo {
            ggml_dtype: GgmlDType::Q4K,
            shape: Shape::from((rows, width)),
            offset,
        };
        let (file, directory) = &mut parts[self.part];
        #[cfg(test)]
        read_attempts::record(read_attempts::Kind::Expert);
        let weight = info.read(file, directory.tensor_data_offset, &Device::Cpu)?;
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
