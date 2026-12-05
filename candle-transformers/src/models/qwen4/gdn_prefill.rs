//! Blockwise Gated DeltaNet prefill for the released Qwen4 CPU path.

use candle::{DType, Result, Tensor};

const BLOCK: usize = 64;

pub(super) fn scan(
    initial: &Tensor,
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    beta: &Tensor,
    log_decay: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (tokens, heads, _) = key.dims3()?;
    let lower =
        Tensor::tril2(BLOCK, DType::U8, key.device())?.broadcast_as((heads, BLOCK, BLOCK))?;
    let mut state = initial.clone();
    let mut output = Vec::new();
    for start in (0..tokens).step_by(BLOCK) {
        let count = (tokens - start).min(BLOCK);
        let head_major = |tensor: &Tensor| {
            tensor
                .narrow(0, start, count)?
                .transpose(0, 1)?
                .pad_with_zeros(1, 0, BLOCK - count)?
                .contiguous()
        };
        let q = head_major(query)?;
        let k = head_major(key)?;
        let v = head_major(value)?;
        let beta = head_major(beta)?.unsqueeze(2)?;
        let c = head_major(log_decay)?
            .to_dtype(DType::F64)?
            .cumsum(1)?
            .to_dtype(DType::F32)?;
        let end = c.narrow(1, BLOCK - 1, 1)?;
        let position_decay = c.exp()?.unsqueeze(2)?;
        let difference = c.unsqueeze(2)?.broadcast_sub(&c.unsqueeze(1)?)?;
        let suppressed = Tensor::full(f32::NEG_INFINITY, difference.shape(), difference.device())?;
        let between = lower.where_cond(&difference, &suppressed)?.exp()?;

        // The unit-lower system expresses each token's delta as a function of
        // earlier deltas in this block. Solve values and past-state keys in
        // the same order before combining them with the incoming cache.
        let k_beta = k.broadcast_mul(&beta)?;
        let kt = k.transpose(1, 2)?;
        let coefficients = k_beta.matmul(&kt)?.mul(&between)?;
        let values = solve(&coefficients, &v.broadcast_mul(&beta)?)?;
        let past_keys = solve(&coefficients, &k_beta.broadcast_mul(&position_decay)?)?;
        let delta = values.sub(&past_keys.matmul(&state)?)?;
        let intra = q.matmul(&kt)?.mul(&between)?.matmul(&delta)?;
        let history = q.broadcast_mul(&position_decay)?.matmul(&state)?;
        output.push(history.add(&intra)?.narrow(1, 0, count)?.transpose(0, 1)?);

        let final_decay = end.exp()?.unsqueeze(2)?;
        let key_at_end = k.broadcast_mul(&end.broadcast_sub(&c)?.exp()?.unsqueeze(2)?)?;
        state = state
            .broadcast_mul(&final_decay)?
            .add(&key_at_end.transpose(1, 2)?.matmul(&delta)?)?;
    }
    Ok((Tensor::cat(&output, 0)?, state))
}

fn solve(lower: &Tensor, rhs: &Tensor) -> Result<Tensor> {
    let (heads, rows, width) = rhs.dims3()?;
    let coeffs = lower.flatten_all()?.to_vec1::<f32>()?;
    let mut result = rhs.flatten_all()?.to_vec1::<f32>()?;
    for (coeffs, panel) in coeffs
        .chunks_exact(rows * rows)
        .zip(result.chunks_exact_mut(rows * width))
    {
        for pivot in 0..rows {
            let (done, trailing) = panel.split_at_mut((pivot + 1) * width);
            let solved = &done[pivot * width..];
            for (offset, row) in trailing.chunks_exact_mut(width).enumerate() {
                let coefficient = coeffs[(pivot + 1 + offset) * rows + pivot];
                for (value, &known) in row.iter_mut().zip(solved) {
                    *value = (-coefficient).mul_add(known, *value);
                }
            }
        }
    }
    Tensor::from_vec(result, (heads, rows, width), rhs.device())
}
