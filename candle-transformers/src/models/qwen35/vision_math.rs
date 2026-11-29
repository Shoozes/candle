//! Windows Qwen GGUF image arithmetic for the AVX-512 BF16 CPU profile.
//!
//! Dot-product, interpolation and normalization ordering follows the pinned
//! MIT-licensed ggml reference listed in docs/qwen35/SOURCES.md.
use super::cpu::attention_softmax;
use super::vision::reference_cpu_available;
use candle::{DType, Result, Tensor};
use rayon::prelude::*;
use std::arch::x86_64::*;

fn require_cpu(input: &Tensor) -> Result<()> {
    if !input.device().is_cpu() || !reference_cpu_available() {
        candle::bail!("qwen vision: reference arithmetic requires an AVX-512 BF16 CPU")
    }
    Ok(())
}

#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn dot_bf16(a: &[u16], b: &[u16]) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for (x, y) in a.chunks(32).zip(b.chunks(32)) {
        let mut ax = [0u16; 32];
        let mut ay = [0u16; 32];
        let (x, y) = if x.len() < 32 {
            ax[..x.len()].copy_from_slice(x);
            ay[..y.len()].copy_from_slice(y);
            (&ax[..], &ay[..])
        } else {
            (x, y)
        };
        let va = std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(x.as_ptr().cast()));
        let vb = std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(y.as_ptr().cast()));
        acc = _mm512_dpbf16_ps(acc, va, vb);
    }
    _mm512_reduce_add_ps(acc)
}
#[target_feature(enable = "avx512f,f16c")]
unsafe fn dot_f16(a: &[u16], b: &[u16]) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        let va = _mm512_cvtph_ps(_mm256_loadu_si256(x.as_ptr().cast()));
        let vb = _mm512_cvtph_ps(_mm256_loadu_si256(y.as_ptr().cast()));
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    _mm512_reduce_add_ps(acc)
}
pub(crate) fn project(x: &Tensor, weight: &Tensor, dtype: DType) -> Result<Tensor> {
    type ProjectionDot = unsafe fn(&[u16], &[u16]) -> f32;

    require_cpu(x)?;
    let (rows, width) = x.dims2()?;
    let (columns, inner) = weight.dims2()?;
    if !weight.device().is_cpu()
        || rows == 0
        || columns == 0
        || width == 0
        || width != inner
        || !matches!(dtype, DType::BF16 | DType::F16)
        || (dtype == DType::F16 && !width.is_multiple_of(16))
    {
        candle::bail!("qwen vision: unsupported projection operands")
    }
    let (values, weights, dot): (Vec<u16>, Vec<u16>, ProjectionDot) = if dtype == DType::BF16 {
        (
            x.to_dtype(dtype)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect(),
            weight
                .to_dtype(dtype)?
                .flatten_all()?
                .to_vec1::<half::bf16>()?
                .into_iter()
                .map(half::bf16::to_bits)
                .collect(),
            dot_bf16,
        )
    } else {
        (
            x.to_dtype(dtype)?
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect(),
            weight
                .to_dtype(dtype)?
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect(),
            dot_f16,
        )
    };
    let out: Vec<_> = (0..rows * columns)
        .into_par_iter()
        .map(|i| {
            let r = i / columns * width;
            let c = i % columns * width;
            // CPU features and the common row width were verified above.
            unsafe { dot(&values[r..r + width], &weights[c..c + width]) }
        })
        .collect();
    Tensor::from_vec(out, (rows, columns), x.device())
}
#[target_feature(enable = "avx512f")]
unsafe fn center_and_scale(rs: &mut [f32], mean: f32, eps: f32) {
    let mut sum = 0.0f64;
    for chunk in rs.chunks_exact_mut(16) {
        let a = _mm512_sub_ps(_mm512_loadu_ps(chunk.as_ptr()), _mm512_set1_ps(mean));
        _mm512_storeu_ps(chunk.as_mut_ptr(), a);
        sum += f64::from(_mm512_reduce_add_ps(_mm512_mul_ps(a, a)));
    }
    let variance = (sum / rs.len() as f64) as f32;
    let magnitude = (variance + eps).sqrt().recip();
    for x in rs {
        *x *= magnitude;
    }
}
pub(crate) fn norm(x: &Tensor, norm: &candle_nn::LayerNorm) -> Result<Tensor> {
    require_cpu(x)?;
    let (rows, dim) = x.dims2()?;
    if dim == 0 || !dim.is_multiple_of(16) {
        candle::bail!("qwen vision: unsupported normalization width")
    }
    let mut values = x.flatten_all()?.to_vec1::<f32>()?;
    for row in values.chunks_exact_mut(dim) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() as f32 / dim as f32;
        unsafe {
            center_and_scale(row, mean, norm.eps() as f32);
        }
    }
    let y = Tensor::from_vec(values, (rows, dim), x.device())?.broadcast_mul(norm.weight())?;
    match norm.bias() {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = _mm512_setzero_ps();
    for (x, y) in a.chunks(16).zip(b.chunks(16)) {
        let mut ax = [0f32; 16];
        let mut ay = [0f32; 16];
        let (x, y) = if x.len() < 16 {
            ax[..x.len()].copy_from_slice(x);
            ay[..y.len()].copy_from_slice(y);
            (&ax[..], &ay[..])
        } else {
            (x, y)
        };
        acc = _mm512_fmadd_ps(
            _mm512_loadu_ps(x.as_ptr()),
            _mm512_loadu_ps(y.as_ptr()),
            acc,
        );
    }
    _mm512_reduce_add_ps(acc)
}
#[target_feature(enable = "avx512f")]
unsafe fn score_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut groups = [_mm512_setzero_ps(); 4];
    let tiled = a.len() / 64 * 64;
    for block in (0..tiled).step_by(64) {
        for (i, sum) in groups.iter_mut().enumerate() {
            let at = block + 16 * i;
            *sum = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.as_ptr().add(at)),
                _mm512_loadu_ps(b.as_ptr().add(at)),
                *sum,
            );
        }
    }
    let sum = _mm512_add_ps(
        _mm512_add_ps(groups[0], groups[2]),
        _mm512_add_ps(groups[1], groups[3]),
    );
    let mut result = _mm512_reduce_add_ps(sum);
    for (&x, &y) in a[tiled..].iter().zip(&b[tiled..]) {
        result = x.mul_add(y, result);
    }
    result
}
pub(crate) fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    require_cpu(q)?;
    let (n, h, d) = q.dims3()?;
    if n == 0
        || h == 0
        || d == 0
        || k.shape() != q.shape()
        || v.shape() != q.shape()
        || !k.device().is_cpu()
        || !v.device().is_cpu()
    {
        candle::bail!("qwen vision: incompatible attention operands")
    }
    let flat = |x: &Tensor| x.flatten_all()?.to_vec1::<f32>();
    let q = flat(q)?;
    let k = flat(k)?;
    let v = flat(v)?;
    let scale = (d as f32).sqrt().recip();
    let values: Vec<_> = (0..h * d)
        .flat_map(|i| {
            (0..n).map({
                let v = &v;
                move |j| v[j * h * d + i]
            })
        })
        .collect();
    let out: Vec<Vec<f32>> = (0..n * h)
        .into_par_iter()
        .map(|i| {
            let head = i % h;
            let query = &q[i * d..(i + 1) * d];
            let mut scores: Vec<_> = (0..n)
                .map(|j| {
                    let at = (j * h + head) * d;
                    (unsafe { score_dot(&k[at..at + d], query) }) * scale
                })
                .collect();
            attention_softmax(&mut scores);
            (0..d)
                .map(|j| {
                    let at = (head * d + j) * n;
                    unsafe { dot_f32(&values[at..at + n], &scores) }
                })
                .collect()
        })
        .collect();
    Tensor::from_vec(
        out.into_iter().flatten().collect::<Vec<_>>(),
        (n, h * d),
        &candle::Device::Cpu,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_preserves_bf16_tail_and_f16_outputs() -> Result<()> {
        let cpu = &candle::Device::Cpu;
        if !reference_cpu_available() {
            let tensor = Tensor::ones((1, 16), DType::F32, cpu)?;
            let error = project(&tensor, &tensor, DType::BF16).unwrap_err();
            assert!(error.to_string().contains("requires an AVX-512 BF16 CPU"));
            return Ok(());
        }
        for (dtype, width) in [(DType::BF16, 35), (DType::F16, 32)] {
            let input: Vec<_> = (0..2 * width).map(|i| (i % 7) as f32 - 2.).collect();
            let weights: Vec<_> = (0..3 * width).map(|i| (i % 5) as f32 - 1.).collect();
            let x = Tensor::from_slice(&input, (2, width), cpu)?;
            let w = Tensor::from_slice(&weights, (3, width), cpu)?;
            let output = project(&x, &w, dtype)?.to_vec2::<f32>()?;
            let expected: Vec<Vec<f32>> = input
                .chunks_exact(width)
                .map(|row| {
                    weights
                        .chunks_exact(width)
                        .map(|column| row.iter().zip(column).map(|(a, b)| a * b).sum())
                        .collect()
                })
                .collect();
            assert_eq!(output, expected);
            println!("{dtype:?} projection width {width}: {output:?}");
        }
        Ok(())
    }
}
