//! NHWC convolutions for the two statically reviewed OCR plans.
use super::*;

impl Layer<'_> {
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    pub(super) fn dense(&self, start: usize, dst: &mut [f32]) {
        // Specialize spatial filters so the im2col row copy and the
        // innermost channel reductions have compile-time bounds.
        let s = self.step;
        match (s.kh, s.channels, s.chunk) {
            (1, _, _) => self.tiles::<1, 0, 0>(start, dst),
            (2, 8, 1) => self.tiles::<2, 8, 1>(start, dst),
            (2, 8, 8) => self.tiles::<2, 8, 8>(start, dst),
            (3, 3, 1) => self.tiles::<3, 3, 1>(start, dst),
            (3, 16, 8) => self.tiles::<3, 16, 8>(start, dst),
            (3, 24, 8) => self.tiles::<3, 24, 8>(start, dst),
            (3, 32, 8) => self.tiles::<3, 32, 8>(start, dst),
            _ => unreachable!("unreviewed spatial filter"),
        }
    }

    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    fn tiles<const K: usize, const IC: usize, const GROUP: usize>(
        &self,
        start: usize,
        dst: &mut [f32],
    ) {
        let s = self.step;
        let x = &self.maps[s.src[0]];
        let Shape { h, w, c } = self.shape;
        let k = if K == 1 { x.shape.c } else { K * K * IC };
        let out = s.out.next_multiple_of(8);
        let up = s.op == Op::Up;
        let (first, n) = if up {
            (start / (4 * c), dst.len() / (4 * c))
        } else {
            (start / c, dst.len() / c)
        };
        let mut col = [0.; 6 * 320];
        let mut tile = [0.; 6 * 32];
        let weights = &self.weights[s.weight..s.bias];
        let bias = &self.weights[s.bias..s.bias + out];
        let residual = (s.src[1] != 0).then(|| &self.maps[s.src[1]].data);
        for i in (0..n).step_by(6) {
            let row = first + i;
            let count = (n - i).min(6);
            let input = if K != 1 {
                // Strided im2col, with even filters padded only at the end.
                let Shape { h: ih, w: iw, c: _ } = x.shape;
                for r in 0..count {
                    let t = (row + r) / w;
                    let y = t % h * s.sy;
                    let left = (row + r) % w * s.sx;
                    let pad = (K - 1) / 2;
                    let plane = t / h * ih * iw;
                    let from = left.saturating_sub(pad);
                    let to = (left + K - pad).min(iw);
                    let begin = pad.saturating_sub(left) * IC;
                    let end = begin + (to - from) * IC;
                    for dy in 0..K {
                        let iy = (y + dy).wrapping_sub(pad);
                        let p = r * k + dy * K * IC;
                        let line = &mut col[p..p + K * IC];
                        if iy >= ih {
                            line.fill(0.);
                            continue;
                        }
                        let offset = (plane + iy * iw + from) * IC;
                        if to - from == K {
                            line.copy_from_slice(&x.data[offset..offset + K * IC]);
                        } else {
                            line.fill(0.);
                            line[begin..end]
                                .copy_from_slice(&x.data[offset..offset + (to - from) * IC]);
                        }
                    }
                }
                &col[..6 * k]
            } else if count == 6 {
                &x.data[row * k..(row + 6) * k]
            } else {
                col[..count * k].copy_from_slice(&x.data[row * k..(row + count) * k]);
                &col[..6 * k]
            };
            let skip = residual.map(|map| &map[row * out..(row + count) * out]);
            let target = if up {
                &mut tile[..count * out]
            } else {
                &mut dst[i * out..(i + count) * out]
            };
            if out == 8 {
                gemm::<1, K, IC, GROUP>(s, input, weights, bias, skip, target);
            } else {
                gemm::<2, K, IC, GROUP>(s, input, weights, bias, skip, target);
            }
            if up {
                // Scatter four subpixels. Worker partitions start on a whole
                // pair of rows, so the two writes never cross partitions.
                for r in 0..count {
                    let p = ((i + r) / (w / 2) * w + (i + r) % (w / 2)) * 2 * c;
                    for d in 0..2 {
                        let a = p + d * w * c;
                        let b = r * out + d * 2 * c;
                        dst[a..a + 2 * c].copy_from_slice(&tile[b..b + 2 * c]);
                    }
                }
            }
        }
    }

    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    pub(super) fn depthwise(&self, start: usize, dst: &mut [f32]) {
        let s = self.step;
        let src = &self.maps[s.src[0]];
        let Shape { h: ih, w: iw, c } = src.shape;
        let Shape { h, w, .. } = self.shape;
        let filter = &self.weights[s.weight..s.bias];
        let bias = &self.weights[s.bias..s.bias + c];
        for (r, line) in dst.chunks_exact_mut(w * c).enumerate() {
            let row = start / (w * c) + r;
            let y = row % h * s.sy;
            let top = y.saturating_sub(s.kh / 2);
            let rows = (y + s.kh - s.kh / 2).min(ih) - top;
            let from = (row / h * ih + top) * iw * c;
            let pixels = &src.data[from..from + rows * iw * c];
            let weights = &filter[(s.kh / 2).saturating_sub(y) * s.kw * c..];
            for (j, out) in line.chunks_exact_mut(c).enumerate() {
                let x = j * s.sx;
                let left = x.saturating_sub(s.kw / 2);
                let cols = (x + s.kw - s.kw / 2).min(iw) - left;
                let a = &pixels[left * c..];
                let b = &weights[(s.kw / 2).saturating_sub(x) * c..];
                let window = Window {
                    rows,
                    cols,
                    stride: iw * c,
                    step: s.kw * c,
                };
                match c {
                    16 => window.filter::<2>(a, b, bias, out),
                    24 | 48 => window.filter::<3>(a, b, bias, out),
                    _ => window.filter::<4>(a, b, bias, out),
                }
            }
        }
    }
}

struct Window {
    rows: usize,
    cols: usize,
    stride: usize,
    step: usize,
}

impl Window {
    // All depthwise layers are linear. Share the coordinates between
    // independent 8-channel accumulators to hide FMA latency.
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    #[inline]
    fn filter<const N: usize>(&self, src: &[f32], weights: &[f32], bias: &[f32], dst: &mut [f32]) {
        let c = dst.len();
        assert!(c.is_multiple_of(8 * N));
        assert!((self.rows - 1) * self.stride + self.cols * c <= src.len());
        assert!((self.rows - 1) * self.step + self.cols * c <= weights.len());
        for z in (0..c).step_by(8 * N) {
            let mut sum = [zero(); N];
            for y in 0..self.rows {
                for x in 0..self.cols {
                    for (i, v) in sum.iter_mut().enumerate() {
                        let off = x * c + z + i * 8;
                        // SAFETY: the two last-row checks cover all columns
                        // and a full channel block, including the final lane.
                        unsafe {
                            let a = _mm256_loadu_ps(src.as_ptr().add(y * self.stride + off));
                            let b = _mm256_loadu_ps(weights.as_ptr().add(y * self.step + off));
                            *v = fma(a, b, *v);
                        }
                    }
                }
            }
            for (i, v) in sum.into_iter().enumerate() {
                let j = z + i * 8;
                store(dst, j, add(v, load(bias, j)));
            }
        }
    }
}

// The packed matrix stores either 8 or 16 output channels together.
// Six pixels reuse every weight vector. Source rows are padded to six,
// but only real rows and valid output vectors are written.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn gemm<const N: usize, const K: usize, const IC: usize, const GROUP: usize>(
    s: &Step,
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    skip: Option<&[f32]>,
    dst: &mut [f32],
) {
    let k = if K == 1 { s.channels } else { K * K * IC };
    let out = bias.len();
    let block = N * 8;
    let rows = dst.len() / out;
    assert_eq!(x.len(), 6 * k);
    for j in (0..out).step_by(block) {
        let w = &weights[j * k..(j + block) * k];
        let cols = N.min((out - j) / 8);
        let mut total = [[zero(); N]; 6];
        if let Some(skip) = skip {
            for (r, t) in total[..rows].iter_mut().enumerate() {
                for (i, v) in t[..cols].iter_mut().enumerate() {
                    *v = load(skip, r * out + j + i * 8);
                }
            }
        }
        if K != 1 {
            // Spatial products reduce the filter separately for each input
            // channel group. The order here affects threshold decisions.
            assert!(IC.is_multiple_of(GROUP));
            for first in (0..IC).step_by(GROUP) {
                let mut part = [[zero(); N]; 6];
                for pixel in 0..K * K {
                    let p = first + pixel * IC;
                    for t in p..p + GROUP {
                        // SAFETY: p is a group-aligned offset in this pixel.
                        unsafe {
                            accumulate::<N, true>(x, w, t, k, &mut part);
                        }
                    }
                }
                for r in 0..6 {
                    for i in 0..N {
                        total[r][i] = add(total[r][i], part[r][i]);
                    }
                }
            }
        } else if N == 1 {
            for t in 0..k {
                // SAFETY: t < k, x covers 6*k and w covers block*k.
                unsafe {
                    if s.chunk == 1 {
                        accumulate::<N, false>(x, w, t, k, &mut total);
                    } else {
                        accumulate::<N, true>(x, w, t, k, &mut total);
                    }
                }
            }
        } else {
            for p in (0..k).step_by(s.chunk) {
                let mut part = [[zero(); N]; 6];
                for t in p..(p + s.chunk).min(k) {
                    // SAFETY: as above, including the last partial reduction.
                    unsafe {
                        accumulate::<N, true>(x, w, t, k, &mut part);
                    }
                }
                for r in 0..6 {
                    for i in 0..N {
                        total[r][i] = add(total[r][i], part[r][i]);
                    }
                }
            }
        }
        // The recognition trunk and class projection almost always fill
        // the entire tile. Hoist the two bias loads out of the row loop.
        if N == 2 && rows == 6 && cols == 2 {
            let lo = load(bias, j);
            let hi = load(bias, j + 8);
            for (r, t) in total.iter().enumerate() {
                let offset = r * out + j;
                store(dst, offset, activate(add(t[0], lo), s.act));
                store(dst, offset + 8, activate(add(t[1], hi), s.act));
            }
            continue;
        }
        for (r, t) in total[..rows].iter().enumerate() {
            for (i, &v) in t[..cols].iter().enumerate() {
                let off = j + i * 8;
                store(dst, r * out + off, activate(add(v, load(bias, off)), s.act));
            }
        }
    }
}

// SAFETY: t < k, x has 6*k elements and w has 8*N*k elements.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
#[inline]
unsafe fn accumulate<const N: usize, const FUSED: bool>(
    x: &[f32],
    w: &[f32],
    t: usize,
    k: usize,
    part: &mut [[V; N]; 6],
) {
    let mut weight = [zero(); N];
    for (i, v) in weight.iter_mut().enumerate() {
        *v = unsafe { _mm256_loadu_ps(w.as_ptr().add((N * t + i) * 8)) };
    }
    for (r, row) in part.iter_mut().enumerate() {
        let z = set(unsafe { *x.get_unchecked(r * k + t) });
        for i in 0..N {
            row[i] = if FUSED {
                fma(z, weight[i], row[i])
            } else {
                add(mul(z, weight[i]), row[i])
            };
        }
    }
}
