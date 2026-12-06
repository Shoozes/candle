pub(crate) const Q8_K_BYTES: usize = 292;
const BLOCK_VALUES: usize = 256;

pub(super) fn paired_blocks<'a, const WEIGHT_BYTES: usize>(
    weights: &'a [u8],
    activations: &'a [u8],
) -> Result<impl Iterator<Item = (&'a [u8; WEIGHT_BYTES], &'a [u8; Q8_K_BYTES])>, &'static str> {
    let (weights, weight_tail) = weights.as_chunks::<WEIGHT_BYTES>();
    let (activations, activation_tail) = activations.as_chunks::<Q8_K_BYTES>();
    if weights.is_empty()
        || weights.len() != activations.len()
        || !weight_tail.is_empty()
        || !activation_tail.is_empty()
    {
        return Err("weights and Q8_K require the same nonzero number of complete blocks");
    }
    Ok(weights.iter().zip(activations))
}

pub(super) fn q8_values(packed: &[u8; Q8_K_BYTES]) -> Result<(f32, &[u8]), &'static str> {
    let [a, b, c, d, ..] = *packed;
    let scale = f32::from_le_bytes([a, b, c, d]);
    let quants = &packed[4..4 + BLOCK_VALUES];
    if !scale.is_finite() || quants.contains(&128) {
        return Err("expected finite Q8_K scale and signed quants in -127..=127");
    }
    Ok((scale, quants))
}

pub(super) fn hsum_avx2(accumulators: [f32; 8]) -> f32 {
    // ggml AVX2 adds the low and high halves before the final two pair sums.
    let [a, b, c, d, e, f, g, h] = accumulators;
    ((e + a) + (g + c)) + ((f + b) + (h + d))
}
