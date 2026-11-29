//! Prism's GGUF folded-weight contract for the original Qwen hybrid text graph.

use super::admission::Config;
use candle::quantized::gguf_file::{Content, Value};
use candle::{bail, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

const PREFIX: &str = "prism.hadamard.";
pub(super) const EMBEDDING: &str = "token_embd.weight";
pub(super) const OUTPUT: &str = "output.weight";

#[derive(Debug, Clone)]
pub(super) struct Transform {
    block: usize,
    width: usize,
    signs: Option<Arc<[f32]>>,
    grouped: Option<GroupedHeads>,
}

#[derive(Debug, Clone, Copy)]
struct GroupedHeads {
    width: usize,
    groups: usize,
    repeats: usize,
}

#[derive(Debug)]
pub(super) struct Plan {
    folded: BTreeMap<String, Transform>,
    pub(super) embedding: Option<Transform>,
    pub(super) tied_output: bool,
}

impl Plan {
    pub(super) fn read(
        content: &Content,
        config: &Config,
        allowed: impl Fn(&str) -> bool,
    ) -> Result<Option<Self>> {
        let mut keys = BTreeMap::new();
        for (key, value) in &content.metadata {
            let Some(key) = key.strip_prefix(PREFIX) else {
                continue;
            };
            match key {
                "version"
                | "tied_output"
                | "block_size"
                | "transform"
                | "axis"
                | "sign_mode"
                | "sign_widths"
                | "sign_values"
                | "weight_names"
                | "inverse_weight_names"
                | "gdn_v_grouped" => {
                    keys.insert(key, value);
                }
                _ => bail!("qwen35: unsupported {PREFIX}{key}"),
            }
        }
        if keys.is_empty() {
            return Ok(None);
        }
        let required = |key: &str| {
            keys.get(key)
                .copied()
                .ok_or_else(|| candle::Error::Msg(format!("qwen35: missing {PREFIX}{key}")))
        };
        let flag = |key| -> Result<bool> {
            Ok(keys
                .get(key)
                .map(|value| value.to_bool())
                .transpose()?
                .unwrap_or(false))
        };
        let version = required("version")?.to_u32()?;
        let tied_output = flag("tied_output")?;
        if !matches!((version, tied_output), (1, false) | (2, true)) {
            bail!("qwen35: Hadamard version 1 requires untied metadata and version 2 requires tied_output")
        }
        let explicit_output = content.tensor_infos.contains_key(OUTPUT);
        if tied_output && explicit_output {
            bail!("qwen35: Hadamard tied_output requires output.weight to be absent")
        }
        let block = required("block_size")?.to_u32()? as usize;
        if !block.is_power_of_two() {
            bail!("qwen35: Hadamard block size {block} must be a positive power of two")
        }
        if required("transform")?.to_string()? != "normalized-sylvester-walsh-hadamard"
            || required("axis")?.to_string()? != "input-last-dimension"
        {
            bail!("qwen35: unsupported Hadamard transform or axis")
        }
        let signs = match required("sign_mode")?.to_string()?.as_str() {
            "identity"
                if !keys.contains_key("sign_widths") && !keys.contains_key("sign_values") =>
            {
                None
            }
            "explicit" => Some(sign_table(
                required("sign_widths")?.to_vec()?,
                required("sign_values")?.to_vec()?,
                block,
            )?),
            _ => bail!("qwen35: unsupported or inconsistent Hadamard sign mode"),
        };
        let grouped = flag("gdn_v_grouped")?;
        let bind = |name: &str| -> Result<Transform> {
            let info = content.tensor_infos.get(name).ok_or_else(|| {
                candle::Error::Msg(format!("qwen35: Hadamard tensor {name} is missing"))
            })?;
            let (_, width) = info.shape.dims2()?;
            if width == 0 || !width.is_multiple_of(block) {
                bail!("qwen35: Hadamard block size {block} does not divide width {width} of {name}")
            }
            let signs = signs
                .as_ref()
                .map(|table| {
                    table.get(&width).cloned().ok_or_else(|| {
                        candle::Error::Msg(format!(
                            "qwen35: missing Hadamard sign vector for {name} width {width}"
                        ))
                    })
                })
                .transpose()?;
            let grouped = if grouped && name.ends_with(".ssm_out.weight") {
                if width != config.inner_size {
                    bail!("qwen35: incompatible grouped GDN output width for {name}")
                }
                Some(GroupedHeads {
                    width: config.state_size,
                    groups: config.key_groups,
                    repeats: config.value_heads / config.key_groups,
                })
            } else {
                None
            };
            Ok(Transform {
                block,
                width,
                signs,
                grouped,
            })
        };
        let mut folded = BTreeMap::new();
        for item in required("weight_names")?.to_vec()? {
            let name = item.to_string()?;
            if !allowed(name) {
                bail!("qwen35: Hadamard weight {name} is not an eligible projection")
            }
            if folded.insert(name.clone(), bind(name)?).is_some() {
                bail!("qwen35: duplicate Hadamard weight {name}")
            }
        }
        if folded.is_empty() {
            bail!("qwen35: Hadamard weight_names is empty")
        }
        if grouped && !folded.values().any(|transform| transform.grouped.is_some()) {
            bail!("qwen35: gdn_v_grouped requires a folded recurrent output projection")
        }
        let mut embedding = None;
        if let Some(inverse) = keys.get("inverse_weight_names") {
            for item in inverse.to_vec()? {
                if item.to_string()? != EMBEDDING || embedding.is_some() {
                    bail!(
                        "qwen35: only a single token embedding may declare inverse Hadamard lookup"
                    )
                }
                embedding = Some(bind(EMBEDDING)?);
            }
        }
        if tied_output && embedding.is_none()
            || embedding.is_some() && !explicit_output && !tied_output
        {
            bail!("qwen35: latent tied embeddings require the Hadamard version 2 shared-head contract")
        }
        Ok(Some(Self {
            folded,
            embedding,
            tied_output,
        }))
    }

    pub(super) fn forward(&self, name: &str) -> Option<&Transform> {
        self.folded.get(name)
    }

    pub(super) fn covers(&self, name: &str) -> bool {
        self.folded.contains_key(name) || (name == EMBEDDING && self.embedding.is_some())
    }
}

fn sign_table(
    widths: &[Value],
    values: &[Value],
    block: usize,
) -> Result<BTreeMap<usize, Arc<[f32]>>> {
    let mut result = BTreeMap::new();
    let mut values = values;
    for width in widths {
        let width = match width {
            Value::I32(width) if *width > 0 => *width as usize,
            _ => bail!("qwen35: Hadamard sign widths must be positive I32 values"),
        };
        if !width.is_multiple_of(block) || result.contains_key(&width) {
            bail!("qwen35: duplicate or misaligned Hadamard sign width {width}")
        }
        let Some((slice, rest)) = values.split_at_checked(width) else {
            bail!("qwen35: Hadamard sign_values length mismatch")
        };
        let signs = slice
            .iter()
            .map(|value| match value {
                Value::I32(sign @ (-1 | 1)) => Ok(*sign as f32),
                _ => bail!("qwen35: Hadamard signs must be I32 values of -1 or +1"),
            })
            .collect::<Result<Vec<_>>>()?;
        result.insert(width, signs.into());
        values = rest;
    }
    if result.is_empty() || !values.is_empty() {
        bail!("qwen35: Hadamard explicit signs require a complete nonempty sign table")
    }
    Ok(result)
}

impl Transform {
    pub(super) fn forward(&self, input: &[f32]) -> Result<Vec<f32>> {
        self.check_width(input)?;
        let mut values = match self.grouped {
            Some(heads) => {
                let mut grouped = Vec::with_capacity(input.len());
                // GGML [head width, key groups, repeat] -> [head width, repeat, key groups].
                for key in 0..heads.groups {
                    for repeat in 0..heads.repeats {
                        let start = (repeat * heads.groups + key) * heads.width;
                        grouped.extend_from_slice(&input[start..start + heads.width]);
                    }
                }
                grouped
            }
            None => input.to_vec(),
        };
        self.apply_signs(&mut values);
        self.rotate(&mut values);
        Ok(values)
    }

    pub(super) fn inverse_lookup(&self, values: &mut [f32]) -> Result<()> {
        self.check_width(values)?;
        self.rotate(values);
        self.apply_signs(values);
        Ok(())
    }

    fn check_width(&self, input: &[f32]) -> Result<()> {
        if input.len() != self.width {
            bail!(
                "qwen35: Hadamard input width {}, expected {}",
                input.len(),
                self.width
            )
        }
        Ok(())
    }

    fn apply_signs(&self, values: &mut [f32]) {
        if let Some(signs) = &self.signs {
            for (value, sign) in values.iter_mut().zip(signs.iter()) {
                *value *= sign;
            }
        }
    }

    fn rotate(&self, values: &mut [f32]) {
        let scale = (self.block as f32).sqrt().recip();
        for block in values.chunks_exact_mut(self.block) {
            let mut stride = 1;
            while stride < self.block {
                for pair in block.chunks_exact_mut(2 * stride) {
                    let (left, right) = pair.split_at_mut(stride);
                    for (a, b) in left.iter_mut().zip(right) {
                        let sum = *a + *b;
                        *b = *a - *b;
                        *a = sum;
                    }
                }
                stride *= 2;
            }
            for value in block {
                *value *= scale;
            }
        }
    }
}
