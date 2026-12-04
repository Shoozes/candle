//! BF16 GDN QKV reduction for the qualified CPU inference path.

use super::super::bf16_projection;
use super::linear;
#[cfg(test)]
use candle::Device;
use candle::{DType, Result, Tensor};
#[cfg(test)]
use half::bf16;

#[derive(Debug)]
pub(super) enum Projection {
    Matmul(Tensor),
    BlockedBf16(Tensor),
}

impl Projection {
    pub(super) fn new(weight: &Tensor, input_width: usize) -> Result<Self> {
        if bf16_projection::eligible(weight, input_width) {
            Ok(Self::BlockedBf16(weight.contiguous()?))
        } else {
            Ok(Self::Matmul(weight.to_dtype(DType::F32)?.t()?))
        }
    }

    pub(super) fn forward(&self, input: &Tensor) -> Result<Tensor> {
        match self {
            Self::Matmul(weight) => linear(input, weight),
            Self::BlockedBf16(weight) if input.track_op() => {
                linear(input, &weight.to_dtype(DType::F32)?.t()?)
            }
            Self::BlockedBf16(weight) => bf16_projection::project(input, weight),
        }
    }
}

#[cfg(test)]
#[test]
fn qwen4_gdn_bf16_qkv_reduces_prefill_and_decode_blocks_before_cast() -> Result<()> {
    let width = 1536;
    let mut weight = vec![bf16::ZERO; width];
    weight[0] = bf16::ONE;
    weight[512] = bf16::from_f32(2.0_f32.powi(-25));
    weight[513] = bf16::from_f32(-1.0);
    let weight = Tensor::from_vec(weight, (1, width), &Device::Cpu)?;
    let projection = Projection::new(&weight, width)?;
    let decode = Tensor::ones((1, width), DType::BF16, &Device::Cpu)?;
    let prefill = Tensor::ones((2, width), DType::BF16, &Device::Cpu)?;
    assert_eq!(
        projection
            .forward(&decode)?
            .flatten_all()?
            .to_vec1::<bf16>()?,
        [bf16::ZERO],
    );
    assert_eq!(
        projection
            .forward(&prefill)?
            .flatten_all()?
            .to_vec1::<bf16>()?,
        [bf16::from_f32(2.0_f32.powi(-25)); 2],
    );
    assert!(projection
        .forward(candle::Var::from_tensor(&prefill)?.as_tensor())?
        .track_op());
    Ok(())
}
