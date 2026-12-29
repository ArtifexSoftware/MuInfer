//! The bottleneck is 3x3 at both resolutions. Keep the nine tokens in
//! token-major order, with four 16-wide attention heads.
use super::Weights;

const TOKENS: usize = 9;
const D: usize = 64;

fn norm(x: &[f32], w: Weights, id: usize) -> Vec<f32> {
    let (scale, bias) = (w[id].iter(), w[id + 1].iter());
    let mut dst = Vec::with_capacity(x.len());
    for row in x.as_chunks::<D>().0 {
        let mut sum = 0.;
        let mut sq = 0.;
        for &v in row {
            let v = f64::from(v);
            sum += v;
            sq += v * v;
        }
        let mu = sum / D as f64;
        let inv = (1. / (sq / D as f64 - mu * mu + 1e-5).sqrt()) as f32;
        for ((&v, a), b) in row.iter().zip(scale.clone()).zip(bias.clone()) {
            dst.push((v - mu as f32) * inv * a + b);
        }
    }
    dst
}

// The pack compiler transposes Gemm (96) only. The three MatMuls
// consume rows in the original [out, in] order.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn linear(x: &[f32], w: Weights, id: usize, width: usize) -> Vec<f32> {
    let n = w[id].len() / width;
    let mut y = vec![0.; TOKENS * n];
    // Accumulate the nine tokens together. This also keeps the inner
    // weight reads contiguous for the three untransposed matrices.
    for j in 0..n {
        let mut sums = [0.; TOKENS];
        for k in 0..width {
            let offset = if id == 96 { k * n + j } else { j * width + k };
            let a = w[id][offset];
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum = x[i * width + k].mul_add(a, *sum);
            }
        }
        for (i, v) in sums.into_iter().enumerate() {
            y[i * n + j] = v + w[id + 1][j];
        }
    }
    y
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn mix(qkv: &[f32], trace: &mut impl FnMut(usize, &[f32])) -> Vec<f32> {
    let mut scores = [0.; 4 * TOKENS * TOKENS];
    let mut result = vec![0.; TOKENS * D];
    for head in 0..4 {
        for i in 0..TOKENS {
            let q = i * 3 * D + head * 16;
            let start = (head * TOKENS + i) * TOKENS;
            let row = &mut scores[start..start + TOKENS];
            for (j, s) in row.iter_mut().enumerate() {
                let key = j * 3 * D + D + head * 16;
                for k in 0..16 {
                    let a = qkv[q + k] * 0.5;
                    let b = qkv[key + k] * 0.5;
                    // The ninth column is the scalar tail of matmul_row.
                    *s = if j < 8 { a.mul_add(b, *s) } else { *s + a * b };
                }
            }
            let top = row.iter().copied().fold(f32::MIN, f32::max);
            let mut sum = 0.;
            for v in &mut *row {
                *v = (*v - top).exp();
                sum += *v;
            }
            for (j, v) in row.iter_mut().enumerate() {
                *v /= sum;
                for k in 0..16 {
                    let dst = &mut result[i * D + head * 16 + k];
                    *dst = v.mul_add(qkv[j * 3 * D + 2 * D + head * 16 + k], *dst);
                }
            }
        }
    }
    trace(482, &scores);
    result
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) unsafe fn run(w: Weights, plane: &mut [f32], trace: &mut impl FnMut(usize, &[f32])) {
    let mut tokens = [0.; TOKENS * D];
    for (i, t) in tokens.iter_mut().enumerate() {
        *t = plane[(i % D) * TOKENS + i / D];
    }
    let qkv = linear(&norm(&tokens, w, 92), w, 94, D);
    trace(414, &qkv);
    let values = linear(&mix(&qkv, trace), w, 96, D);
    for (i, t) in tokens.iter_mut().enumerate() {
        *t += w[90][i % D] * values[i];
    }
    trace(497, &tokens);
    let mut hidden = linear(&norm(&tokens, w, 98), w, 100, D);
    for x in &mut hidden {
        *x = *x * (crate::erf(*x / std::f32::consts::SQRT_2) + 1.) * 0.5;
    }
    let output = linear(&hidden, w, 102, 128);
    for (i, t) in tokens.iter().enumerate() {
        plane[(i % D) * TOKENS + i / D] = t + w[91][i % D] * output[i];
    }
    trace(518, plane);
}
