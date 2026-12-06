const HALF_SUBNORMAL_UNIT: f32 = 1.0 / 16_777_216.0;

pub(super) fn finite_half(bits: u16) -> Result<f32, &'static str> {
    let sign = u32::from(bits & 0x8000) << 16;
    let mantissa = u32::from(bits & 0x03ff);
    let exponent = u32::from((bits >> 10) & 31);
    let magnitude = match exponent {
        0 => (mantissa as f32 * HALF_SUBNORMAL_UNIT).to_bits(),
        31 => return Err("quantized block scale is non-finite"),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    Ok(f32::from_bits(sign | magnitude))
}
