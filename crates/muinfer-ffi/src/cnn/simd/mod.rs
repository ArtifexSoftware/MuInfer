//! All functions here are reachable only after the network's AVX2/FMA check.
//! Loads/stores accept unaligned floats, with a slice bound for every vector.
mod activation;
mod conv;

use super::{Act, Layer, Op, Shape, Step};
use crate::lanes::*;
use crate::lanes::{
    __m256 as V, _mm256_add_ps as add, _mm256_div_ps as div, _mm256_fmadd_ps as fma,
    _mm256_max_ps as max, _mm256_min_ps as min, _mm256_mul_ps as mul, _mm256_set1_ps as set,
    _mm256_setzero_ps as zero, _mm256_sub_ps as sub,
};
use activation::{activate, softmax};

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn load(src: &[f32], i: usize) -> V {
    let lanes = &src[i..][..8];
    // SAFETY: a checked slice of eight floats, no alignment requirement.
    unsafe { _mm256_loadu_ps(lanes.as_ptr()) }
}
#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn store(dst: &mut [f32], i: usize, value: V) {
    let lanes = &mut dst[i..][..8];
    // SAFETY: a checked exclusive slice of eight floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), value) }
}

impl Layer<'_> {
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    pub(super) fn compute(&self, start: usize, dst: &mut [f32]) {
        use Op::*;
        let s = self.step;
        let [a, b, d, e] = s.src;
        let maps = self.maps;
        let src = &maps[a].data;
        let other = &maps[b].data;
        let x = maps[a].shape;
        let Shape { h, w, c } = self.shape;
        match s.op {
            Dense | Up => self.dense(start, dst),
            Dw => self.depthwise(start, dst),
            Mean | MeanH | Reduce => {
                let n = x.h * x.w / w;
                for (i, out) in dst.chunks_exact_mut(c).enumerate() {
                    let v = &src[(i / w * n * w + i % w) * c..];
                    if s.op == Reduce {
                        reduce(v, out, n);
                    } else {
                        for k in (0..c).step_by(8) {
                            let mut sum = zero();
                            for j in 0..n {
                                sum = add(sum, load(v, j * w * c + k));
                            }
                            store(out, k, div(sum, set(n as f32)));
                        }
                    }
                }
            }
            Mul => {
                for (i, out) in dst.chunks_exact_mut(c).enumerate() {
                    let p = start + i * c;
                    let q = p / (h * w * c) * c;
                    for k in (0..c).step_by(8) {
                        store(out, k, mul(load(src, p + k), load(other, q + k)));
                    }
                }
            }
            Add => {
                for k in (0..dst.len()).step_by(8) {
                    store(dst, k, add(load(src, start + k), load(other, start + k)));
                }
            }
            Norm => {
                for (i, out) in dst.chunks_exact_mut(c).enumerate() {
                    for k in (0..c).step_by(8) {
                        let v = mul(load(src, i * c + k), load(self.weights, s.weight + k));
                        store(
                            out,
                            k,
                            activate(add(v, load(self.weights, s.bias + k)), Act::Hardswish),
                        );
                    }
                }
            }
            Softmax => {
                for (out, v) in dst.chunks_exact_mut(c).zip(src[start..].chunks_exact(c)) {
                    softmax(v, out);
                }
            }
            Concat => {
                for (i, out) in dst.chunks_exact_mut(c).enumerate() {
                    let off = (start / c + i) * 8;
                    store(out, 0, load(src, off));
                    store(out, 8, load(other, off));
                    if d != 0 {
                        store(out, 16, load(&maps[d].data, off));
                        store(out, 24, load(&maps[e].data, off));
                    }
                }
            }
            Resize | Averagepool | Maxpool => {
                for (row, out) in dst.chunks_exact_mut(w * c).enumerate() {
                    let i = start / (w * c) + row;
                    if s.op == Resize {
                        let begin = i / s.kh * x.w * c;
                        let v = &src[begin..begin + x.w * c];
                        for (segment, pixel) in
                            out.chunks_exact_mut(s.kh * c).zip(v.chunks_exact(c))
                        {
                            for dst in segment.chunks_exact_mut(c) {
                                dst.copy_from_slice(pixel);
                            }
                        }
                    } else if s.op == Averagepool {
                        for (j, p) in out.chunks_exact_mut(c).enumerate() {
                            let off = (i * x.w + 2 * j) * c;
                            let d = if 2 * j + 1 < x.w { c } else { 0 };
                            for k in (0..c).step_by(8) {
                                store(
                                    p,
                                    k,
                                    mul(add(load(src, off + k), load(src, off + d + k)), set(0.5)),
                                );
                            }
                        }
                    } else {
                        let next = if i % h + 1 < h { w * c } else { 0 };
                        for (j, p) in out.chunks_exact_mut(c).enumerate() {
                            let u = (i * w + j) * c;
                            let v = u + next;
                            let d = if j + 1 < w { c } else { 0 };
                            store(
                                p,
                                0,
                                max(
                                    max(load(src, u), load(src, u + d)),
                                    max(load(src, v), load(src, v + d)),
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
}

// Reproduce the two four-lane NCHW accumulators, including the leading
// unaligned scalar values when the spatial plane has an odd length.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn reduce(v: &[f32], out: &mut [f32], n: usize) {
    let c = out.len();
    if !n.is_multiple_of(4) {
        for (k, p) in out.iter_mut().enumerate() {
            let first = ((4 - ((k * n) & 3)) & 3).min(n);
            let mut j = first;
            let mut lanes = [0.; 8];
            while j + 8 <= n {
                for t in 0..8 {
                    lanes[t] += v[(j + t) * c + k];
                }
                j += 8;
            }
            for t in 0..4 {
                lanes[t] += lanes[t + 4];
            }
            if j + 4 <= n {
                for t in 0..4 {
                    lanes[t] += v[(j + t) * c + k];
                }
                j += 4;
            }
            let mut sum = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
            for t in (0..first).chain(j..n) {
                sum += v[t * c + k];
            }
            *p = sum / n as f32;
        }
        return;
    }
    for k in (0..c).step_by(8) {
        let mut lanes = [zero(); 8];
        let mut j = 0;
        while j + 8 <= n {
            for (t, lane) in lanes.iter_mut().enumerate() {
                *lane = add(*lane, load(v, (j + t) * c + k));
            }
            j += 8;
        }
        for t in 0..4 {
            lanes[t] = add(lanes[t], lanes[t + 4]);
            if j < n {
                lanes[t] = add(lanes[t], load(v, (j + t) * c + k));
            }
        }
        let sum = add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3]));
        store(out, k, div(sum, set(n as f32)));
    }
}
