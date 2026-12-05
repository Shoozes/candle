//! Regression coverage for the GDN QKV projection.

use super::Projection;
use candle::{DType, Device, Result, Tensor};
use half::bf16;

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
