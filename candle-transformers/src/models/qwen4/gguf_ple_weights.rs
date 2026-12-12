//! Bounded loading of one Qwen4-Exp CPU PLE layer and its shared GGUF row table.

use super::{
    bf16_projection::Projection,
    gguf_ple_rows::{RowReader, Spec},
    gguf_split::{self, Parts, Table},
    gguf_weight::{require_weight_budget, Location},
    layer_math::Geometry,
    ngram, ple,
};
use candle::quantized::GgmlDType;
#[cfg(test)]
use candle::quantized::QTensor;
use candle::{DType, Error, Result, Tensor};
use std::path::PathBuf;

/// Admitted CPU geometry and the maximum total on-disk bytes for the six weights.
pub struct LayerSpec {
    pub streams: usize,
    pub hidden: usize,
    pub epsilon: f64,
    pub max_weight_bytes: usize,
}

/// One loaded F32 CPU PLE layer with a file-backed shared row table.
pub struct GgufLayer {
    layer: ple::Layer,
    rows: RowReader,
    packed_projection_bytes: usize,
}

impl GgufLayer {
    #[cfg(feature = "cuda")]
    pub(super) fn offload(
        &mut self,
        gpu: std::sync::Arc<super::gguf_hybrid::Hybrid>,
    ) -> Result<()> {
        self.layer.offload(gpu)
    }

    /// Load weights from the same admitted file handles as the table.
    /// Authenticate the input files separately when checkpoint identity matters.
    pub fn open(
        paths: &[PathBuf],
        config: ngram::Config,
        limits: ngram::Limits,
        spec: Spec,
        layer: LayerSpec,
    ) -> Result<Self> {
        let (mut parts, table) = gguf_split::open(paths)?;
        Self::from_split(&mut parts, table, config, limits, spec, layer)
    }

    pub(super) fn from_split(
        parts: &mut Parts,
        table: Option<Table>,
        config: ngram::Config,
        limits: ngram::Limits,
        spec: Spec,
        layer: LayerSpec,
    ) -> Result<Self> {
        let geometry = Geometry::new(layer.streams, layer.hidden, DType::F32)?;
        let kernel = usize::try_from(spec.convolution_kernel).map_err(Error::wrap)?;
        let layer_index = spec.layer;
        let (rows, (layer, packed_projection_bytes)) =
            RowReader::from_split(parts, table, config, limits, spec, |parts, layout| {
                let width = layout
                    .head_count()
                    .checked_mul(layout.row_width())
                    .ok_or_else(|| Error::msg("qwen4 GGUF PLE: projection input width overflow"))?;
                let weights = load_weights(
                    parts,
                    layer_index,
                    geometry,
                    width,
                    kernel,
                    layer.max_weight_bytes,
                )?;
                let packed_bytes = weights.projection_bytes;
                let layer = ple::Layer::from_gguf(geometry, width, kernel, layer.epsilon, weights)?;
                Ok((layer, packed_bytes))
            })?;
        Ok(Self {
            layer,
            rows,
            packed_projection_bytes,
        })
    }

    /// Resident bytes for both packed projections, excluding the row table and cache.
    pub fn packed_projection_bytes(&self) -> usize {
        self.packed_projection_bytes
    }

    /// Start a fresh, unpadded single-sequence CPU session.
    pub fn start(&mut self) -> Result<ple::PackedState<'_, '_>> {
        self.layer.start_gguf(&mut self.rows)
    }
}

pub(super) struct LoadedWeights {
    pub(super) key: Projection,
    pub(super) value: Projection,
    projection_bytes: usize,
    pub(super) key_norm: Tensor,
    pub(super) query_norm: Tensor,
    pub(super) conv_norm: Tensor,
    pub(super) conv: Tensor,
}

fn load_weights(
    parts: &mut Parts,
    layer: i32,
    geometry: Geometry,
    width: usize,
    kernel: usize,
    max_bytes: usize,
) -> Result<LoadedWeights> {
    let channels = geometry.channels;
    let locate = |role, dtype, shape: &[usize]| {
        Location::find_for(
            parts,
            format!("blk.{layer}.ple_{role}.weight"),
            dtype,
            shape,
        )
    };
    let key = locate("key", GgmlDType::Q8_0, &[channels, width])?;
    let value = locate("value", GgmlDType::Q8_0, &[geometry.hidden, width])?;
    let key_norm = locate("norm_key", GgmlDType::F32, &[channels])?;
    let query_norm = locate("norm_query", GgmlDType::F32, &[channels])?;
    let conv_norm = locate("norm_conv", GgmlDType::F32, &[channels])?;
    let conv = locate("conv1d", GgmlDType::BF16, &[channels, kernel])?;
    require_weight_budget(
        &[&key, &value, &key_norm, &query_norm, &conv_norm, &conv],
        max_bytes,
    )?;
    Ok(LoadedWeights {
        projection_bytes: super::gguf_prefix::memory::sum(&[key.bytes(), value.bytes()])?,
        key: key.read_projection(parts)?,
        value: value.read_projection(parts)?,
        key_norm: key_norm.read_f32(parts)?,
        query_norm: query_norm.read_f32(parts)?,
        conv_norm: conv_norm.read_f32(parts)?,
        conv: conv.read_f32(parts)?,
    })
}

#[cfg(test)]
#[path = "gguf_ple_weights_tests.rs"]
mod tests;
