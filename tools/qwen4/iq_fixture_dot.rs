use super::iq_fixture_float::finite_half;
#[path = "iq_fixture_q8.rs"]
mod iq_fixture_q8;
pub(super) use iq_fixture_q8::Q8_K_BYTES;
use iq_fixture_q8::{hsum_avx2, paired_blocks, q8_values};

const GROUP_VALUES: usize = 32;
const LANES_PER_SCALE: usize = 4;

pub(super) fn dot_avx2_order<const WEIGHT_BYTES: usize>(
    weights: &[u8],
    activations: &[u8],
    group_values: impl Fn(&[u8; WEIGHT_BYTES], usize) -> ([i32; GROUP_VALUES], [i32; 2]),
) -> Result<f32, &'static str> {
    let mut accumulators = [0.0_f32; 8];
    for (weights, activations) in paired_blocks::<WEIGHT_BYTES>(weights, activations)? {
        let weight_scale = finite_half(u16::from_le_bytes([weights[0], weights[1]]))?;
        let (activation_scale, quants) = q8_values(activations)?;

        let mut sums = [0_i32; 8];
        for (group, activation_group) in quants.chunks_exact(GROUP_VALUES).enumerate() {
            let (values, scales) = group_values(weights, group);
            for (lane, ((sum, weights), activations)) in sums
                .iter_mut()
                .zip(values.chunks_exact(4))
                .zip(activation_group.chunks_exact(4))
                .enumerate()
            {
                let part: i32 = weights
                    .iter()
                    .zip(activations)
                    .map(|(weight, &quant)| weight * i32::from(quant as i8))
                    .sum();
                *sum += part * scales[lane / LANES_PER_SCALE];
            }
        }
        let scale = weight_scale * activation_scale;
        for (accumulator, sum) in accumulators.iter_mut().zip(sums) {
            *accumulator = scale.mul_add(sum as f32, *accumulator);
        }
    }

    Ok(hsum_avx2(accumulators))
}
