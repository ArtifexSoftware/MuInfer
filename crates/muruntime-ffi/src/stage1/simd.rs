//! AVX2/FMA Stage 1 spatial kernels. One product microkernel serves both
//! patch convolution and each independent Winograd transform coordinate.
use super::{Affine, Destination, Kind, Workers};
use crate::lanes::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

type V = __m256;
type Block = [V; 3]; // 24 pixels or 24 independent tiles

// Only spatial() constructs this wrapper. A job owns its tile in every
// channel. No reference to an entire output plane is formed during a job.
struct Output(*mut f32);
// SAFETY: the task takes disjoint indices from a single atomic counter.
// Workers::parallel joins every job before the output can be borrowed again.
unsafe impl Sync for Output {}
impl Output {
    #[inline]
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn write<const N: usize>(&self, offset: usize, values: [V; N], count: usize) {
        debug_assert!(count <= 8 * N);
        unsafe {
            if count == 8 * N {
                std::ptr::copy_nonoverlapping(values.as_ptr().cast(), self.0.add(offset), 8 * N);
            } else {
                std::ptr::copy_nonoverlapping(values.as_ptr().cast(), self.0.add(offset), count);
            }
        }
    }
}

// SAFETY: f must initialize the whole destination exactly once.
unsafe fn spatial<'a>(
    workers: &Workers,
    dst: Destination<'a>,
    n: usize,
    cost: usize,
    f: impl Fn(&Output, usize) + Sync,
) -> &'a mut [f32] {
    let out = Output(dst.0.as_mut_ptr().cast());
    let next = AtomicUsize::new(0);
    workers.parallel(n, cost, || loop {
        let idx = next.fetch_add(1, Ordering::Relaxed);
        if idx >= n {
            break;
        }
        f(&out, idx);
    });
    unsafe { dst.finish() }
}

// Per-thread, independent of pack and session. No caller pointers or
// transformed filters survive here. Reuse across every tile of a layer.
thread_local! {
    static SCRATCH: RefCell<Vec<Block>> = const {RefCell::new(Vec::new())};
}

#[cfg(not(mr_avx2))]
fn product(input: &[Block], filters: &[f32], initial: [f32; 4]) -> [Block; 4] {
    assert_eq!(filters.len(), 4 * input.len());
    let mut out = initial.map(|v| [[v; 8]; 3]);
    for (x, w) in input.iter().zip(filters.as_chunks::<4>().0) {
        for (dst, &k) in out.iter_mut().zip(w) {
            for (y, &v) in dst.iter_mut().zip(x) {
                *y = _mm256_fmadd_ps(v, [k; 8], *y);
            }
        }
    }
    out
}

// Keep 12 accumulators, three input vectors and a broadcast in the 16
// AVX2 registers. LLVM otherwise spills inside the channel loop. This
// block implements a 4x24 outer product in the original FP32 FMA order.
#[cfg(mr_avx2)]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn product(input: &[Block], filters: &[f32], initial: [f32; 4]) -> [Block; 4] {
    assert!(!input.is_empty() && filters.len() == 4 * input.len());
    // SAFETY: Block consists of three aligned 32-byte vectors. Each
    // iteration reads exactly one Block and four unaligned coefficients.
    // All counters, flags and registers modified here are declared below.
    unsafe {
        let [s0, s1, s2, s3] = initial.map(|v| _mm256_set1_ps(v));
        let (a, b, c, d, e, f, g, h, i, j, k, l);
        std::arch::asm!(
            "2:",
            "vmovaps ymm12,[{x}]",
            "vmovaps ymm13,[{x}+32]",
            "vmovaps ymm14,[{x}+64]",
            "vbroadcastss ymm15,dword ptr [{w}]",
            "vfmadd231ps ymm0,ymm12,ymm15",
            "vfmadd231ps ymm1,ymm13,ymm15",
            "vfmadd231ps ymm2,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{w}+4]",
            "vfmadd231ps ymm3,ymm12,ymm15",
            "vfmadd231ps ymm4,ymm13,ymm15",
            "vfmadd231ps ymm5,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{w}+8]",
            "vfmadd231ps ymm6,ymm12,ymm15",
            "vfmadd231ps ymm7,ymm13,ymm15",
            "vfmadd231ps ymm8,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{w}+12]",
            "vfmadd231ps ymm9,ymm12,ymm15",
            "vfmadd231ps ymm10,ymm13,ymm15",
            "vfmadd231ps ymm11,ymm14,ymm15",
            "add {x},96", "add {w},16", "dec {n}", "jnz 2b",
            x=inout(reg) input.as_ptr()=>_,w=inout(reg) filters.as_ptr()=>_,
            n=inout(reg) input.len()=>_,
            inout("ymm0") s0=>a,inout("ymm1") s0=>b,inout("ymm2") s0=>c,
            inout("ymm3") s1=>d,inout("ymm4") s1=>e,inout("ymm5") s1=>f,
            inout("ymm6") s2=>g,inout("ymm7") s2=>h,inout("ymm8") s2=>i,
            inout("ymm9") s3=>j,inout("ymm10") s3=>k,inout("ymm11") s3=>l,
            out("ymm12") _,out("ymm13") _,out("ymm14") _,out("ymm15") _,
            options(readonly,nostack)
        );
        [[a, b, c], [d, e, f], [g, h, i], [j, k, l]]
    }
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn activate(x: V, a: &Affine, oc: usize) -> V {
    let v = _mm256_fmadd_ps(_mm256_set1_ps(a.scale[oc]), x, _mm256_set1_ps(a.bias[oc]));
    _mm256_blendv_ps(
        v,
        _mm256_mul_ps(v, _mm256_set1_ps(a.slope)),
        _mm256_cmp_ps::<_CMP_LT_OQ>(v, _mm256_setzero_ps()),
    )
}

struct Conv<'a> {
    src: &'a [f32],
    side: usize,
    channels: usize,
    weights: &'a [f32],
    post: Option<&'a Affine>,
}

#[derive(Copy, Clone)]
struct Strip {
    y: usize,
    x: usize,
    width: usize,
}

impl Conv<'_> {
    // Materialize only one 24-pixel im2col panel. Most rows use contiguous
    // loads. Cross-row panels share the same gather indices across channels.
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn direct(&self, dst: &Output, pos: usize, panel: &mut [Block]) {
        let s = self.side;
        let plane = s * s;
        let count = (plane - pos).min(24);
        for k in 0..9 {
            let row = (pos / s + k / 3).wrapping_sub(1);
            let col = (pos % s + k % 3).wrapping_sub(1);
            if row < s && col <= s.saturating_sub(24) && pos % s + 24 <= s {
                for (ch, x) in self.src.chunks_exact(plane).enumerate() {
                    // SAFETY: the 24-pixel interval lies inside this row.
                    let p = unsafe { x.as_ptr().add(row * s + col) };
                    panel[ch * 9 + k] =
                        std::array::from_fn(|i| unsafe { _mm256_loadu_ps(p.add(8 * i)) });
                }
            } else {
                let mut indices = [0i32; 24];
                let mut mask = [0i32; 24];
                for t in 0..count {
                    let y = ((pos + t) / s + k / 3).wrapping_sub(1);
                    let x = ((pos + t) % s + k % 3).wrapping_sub(1);
                    if y < s && x < s {
                        indices[t] = (y * s + x) as i32;
                        mask[t] = -1;
                    }
                }
                for (ch, x) in self.src.chunks_exact(plane).enumerate() {
                    // SAFETY: even padded lanes index a valid pixel (zero).
                    panel[ch * 9 + k] = std::array::from_fn(|i| unsafe {
                        let ix = _mm256_loadu_si256(indices.as_ptr().add(8 * i).cast());
                        let m = _mm256_loadu_si256(mask.as_ptr().add(8 * i).cast());
                        _mm256_and_ps(
                            _mm256_i32gather_ps::<4>(x.as_ptr(), ix),
                            _mm256_castsi256_ps(m),
                        )
                    });
                }
            }
        }
        for (group, w) in self.weights.chunks_exact(panel.len() * 4).enumerate() {
            let initial = self
                .post
                .and_then(|p| p.initial.as_ref())
                .map_or([0.; 4], |b| std::array::from_fn(|j| b[group * 4 + j]));
            let block = product(panel, w, initial);
            for (lane, mut values) in block.into_iter().enumerate() {
                let oc = group * 4 + lane;
                if let Some(a) = self.post {
                    for v in &mut values {
                        *v = activate(*v, a, oc);
                    }
                }
                unsafe {
                    dst.write(oc * plane + pos, values, count);
                }
            }
        }
    }

    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn winograd<const T: usize>(&self, dst: &Output, tile: usize, tmp: &mut [Block]) {
        let side = self.side;
        let ic = self.channels;
        let step = T - 2;
        let cols = side.div_ceil(8 * step);
        let n = cols * side.div_ceil(step);
        let strips: [Strip; 3] = std::array::from_fn(|j| {
            let idx = (tile * 3 + j).min(n - 1);
            let x = idx % cols * (8 * step);
            Strip {
                x,
                y: idx / cols * step,
                width: (side - x).min(8 * step),
            }
        });
        // Pad each transform coordinate to distribute vertical accesses
        // across cache sets. The extra Block is outside every reduction.
        let stride = ic + 1;
        const OUT_STRIDE: usize = 65;
        let (panel, products) = tmp.split_at_mut(T * T * stride);
        for (ch, src) in self.src.chunks_exact(side * side).enumerate() {
            for (j, strip) in strips.iter().enumerate() {
                let mut rows = [[_mm256_setzero_ps(); T]; T];
                for (r, row) in rows.iter_mut().enumerate() {
                    let y = (strip.y + r).wrapping_sub(1);
                    let x = strip.x.wrapping_sub(1);
                    let len = 8 * step + 2;
                    let mut pad = [0.; 34];
                    let p = if y < side && x < side && x + len <= side {
                        &src[y * side + x..y * side + x + len]
                    } else {
                        if y < side {
                            let left = strip.x.saturating_sub(1);
                            let right = (strip.x + len - 1).min(side);
                            let start = usize::from(strip.x == 0);
                            pad[start..start + right - left]
                                .copy_from_slice(&src[y * side + left..y * side + right]);
                        }
                        &pad[..len]
                    };
                    // SAFETY: p spans exactly 18 or 34 values including halo.
                    *row = unsafe { input_row::<T>(p.as_ptr()) };
                }
                for x in 0..T {
                    let col = transform::<T>(std::array::from_fn(|y| rows[y][x]));
                    for y in 0..T {
                        panel[(y * T + x) * stride + ch][j] = col[y];
                    }
                }
            }
        }
        for q in 0..T * T {
            let src = &panel[q * stride..][..ic];
            for g in 0..16 {
                let offset = (q * 16 + g) * 4 * ic;
                let d = q * OUT_STRIDE + g * 4;
                products[d..d + 4].copy_from_slice(&product(
                    src,
                    &self.weights[offset..offset + 4 * ic],
                    [0.; 4],
                ));
            }
        }
        let post = self.post.unwrap();
        for oc in 0..64 {
            for (j, strip) in strips.iter().enumerate().take((n - tile * 3).min(3)) {
                let mut rows = [[_mm256_setzero_ps(); 4]; T];
                for (y, row) in rows.iter_mut().enumerate() {
                    *row = inverse::<T>(std::array::from_fn(|x| {
                        products[(y * T + x) * OUT_STRIDE + oc][j]
                    }));
                }
                for x in 0..step {
                    let col = inverse::<T>(std::array::from_fn(|y| rows[y][x]));
                    for y in 0..step {
                        rows[y][x] = activate(col[y], post, oc);
                    }
                }
                for (r, row) in rows.into_iter().enumerate().take(step.min(side - strip.y)) {
                    let offset = (oc * side + strip.y + r) * side + strip.x;
                    // SAFETY: trim partial rows and columns. The inverse
                    // transposes restore consecutive pixels for each strip.
                    unsafe {
                        if T == 4 {
                            dst.write(
                                offset,
                                [
                                    _mm256_unpacklo_ps(row[0], row[1]),
                                    _mm256_unpackhi_ps(row[0], row[1]),
                                ],
                                strip.width,
                            );
                        } else {
                            dst.write(offset, transpose(row), strip.width);
                        }
                    }
                }
            }
        }
    }
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn transpose([a, b, c, d]: [V; 4]) -> [V; 4] {
    let ab = _mm256_unpacklo_ps(a, b);
    let cd = _mm256_unpacklo_ps(c, d);
    let ef = _mm256_unpackhi_ps(a, b);
    let gh = _mm256_unpackhi_ps(c, d);
    [
        _mm256_shuffle_ps::<0x44>(ab, cd),
        _mm256_shuffle_ps::<0xee>(ab, cd),
        _mm256_shuffle_ps::<0x44>(ef, gh),
        _mm256_shuffle_ps::<0xee>(ef, gh),
    ]
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
unsafe fn input_row<const T: usize>(p: *const f32) -> [V; T] {
    let load = |i| unsafe { _mm256_loadu_ps(p.add(i)) };
    let mut v = [_mm256_setzero_ps(); T];
    if T == 4 {
        v[0] = _mm256_shuffle_ps::<0x88>(load(0), load(8));
        v[1] = _mm256_shuffle_ps::<0xdd>(load(0), load(8));
        v[2] = _mm256_shuffle_ps::<0x88>(load(2), load(10));
        v[3] = _mm256_shuffle_ps::<0xdd>(load(2), load(10));
    } else {
        v[..4].copy_from_slice(&transpose([load(0), load(8), load(16), load(24)]));
        v[4..].copy_from_slice(&transpose([load(2), load(10), load(18), load(26)])[2..]);
    }
    transform(v)
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn transform<const T: usize>(mut p: [V; T]) -> [V; T] {
    let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
    if T == 4 {
        p[0] = _mm256_sub_ps(a, c);
        p[1] = _mm256_add_ps(b, c);
        p[2] = _mm256_sub_ps(c, b);
        p[3] = _mm256_sub_ps(b, d);
    } else {
        let (e, f) = (p[4], p[5]);
        let four = _mm256_set1_ps(4.);
        let two = _mm256_set1_ps(2.);
        let even = _mm256_fnmadd_ps(four, c, e);
        let odd = _mm256_fnmadd_ps(four, b, d);
        let diff = _mm256_sub_ps(e, c);
        let delta = _mm256_sub_ps(d, b);
        p[0] = _mm256_fmadd_ps(four, _mm256_sub_ps(a, c), diff);
        p[1] = _mm256_add_ps(even, odd);
        p[2] = _mm256_sub_ps(even, odd);
        p[3] = _mm256_fmadd_ps(two, delta, diff);
        p[4] = _mm256_fnmadd_ps(two, delta, diff);
        p[5] = _mm256_fmadd_ps(four, _mm256_sub_ps(b, d), _mm256_sub_ps(f, d));
    }
    p
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn inverse<const T: usize>(p: [V; T]) -> [V; 4] {
    let a = _mm256_add_ps(p[1], p[2]);
    let b = _mm256_sub_ps(p[1], p[2]);
    if T == 4 {
        [_mm256_add_ps(p[0], a), _mm256_sub_ps(b, p[3]), a, b]
    } else {
        let c = _mm256_add_ps(p[3], p[4]);
        let d = _mm256_sub_ps(p[3], p[4]);
        [
            _mm256_add_ps(p[0], _mm256_add_ps(a, c)),
            _mm256_fmadd_ps(_mm256_set1_ps(2.), d, b),
            _mm256_fmadd_ps(_mm256_set1_ps(4.), c, a),
            _mm256_add_ps(p[5], _mm256_fmadd_ps(_mm256_set1_ps(8.), d, b)),
        ]
    }
}

pub(super) fn conv<'a>(
    workers: &Workers,
    src: &[f32],
    side: usize,
    weights: &[f32],
    kind: Kind,
    post: Option<&Affine>,
    dst: Destination<'a>,
) -> &'a mut [f32] {
    let plane = side * side;
    let channels = src.len() / plane;
    assert_eq!(src.len(), channels * plane);
    assert!(channels > 0);
    assert_eq!(dst.0.len(), 64 * plane);
    let c = Conv {
        src,
        side,
        channels,
        weights,
        post,
    };
    let (tiles, blocks, size) = match kind {
        Kind::Direct => (plane.div_ceil(24), 9 * channels, 9),
        Kind::F2 => (
            (side.div_ceil(16) * side.div_ceil(2)).div_ceil(3),
            16 * (channels + 66),
            16,
        ),
        Kind::F4 => (
            (side.div_ceil(32) * side.div_ceil(4)).div_ceil(3),
            36 * (channels + 66),
            36,
        ),
    };
    assert_eq!(weights.len(), 64 * channels * size);
    // SAFETY: AVX2/FMA checked at session creation. Every job covers a
    // unique spatial interval or three non-overlapping Winograd strips.
    unsafe {
        spatial(workers, dst, tiles, plane * channels * 64, |out, idx| {
            SCRATCH.with_borrow_mut(|buf| {
                if buf.len() < blocks {
                    buf.resize(blocks, [_mm256_setzero_ps(); 3]);
                }
                let panel = &mut buf[..blocks];
                match kind {
                    Kind::Direct => c.direct(out, idx * 24, panel),
                    Kind::F2 => c.winograd::<4>(out, idx, panel),
                    Kind::F4 => c.winograd::<6>(out, idx, panel),
                }
            })
        })
    }
}
pub(super) fn probabilities<'a, const N: usize>(
    workers: &Workers,
    src: &[f32],
    dst: Destination<'a>,
) -> &'a mut [f32] {
    let plane = src.len() / N;
    assert_eq!(plane * N, dst.0.len());
    // SAFETY: contiguous, nonoverlapping 256-pixel spans in each plane.
    unsafe {
        spatial(
            workers,
            dst,
            plane.div_ceil(256),
            src.len() * 10,
            |out, k| {
                for i in k * 256..plane.min(k * 256 + 256) {
                    if N == 1 {
                        out.0.add(i).write(1. / (1. + (-src[i]).exp()));
                    } else {
                        let mut values: [f32; N] = std::array::from_fn(|c| src[c * plane + i]);
                        let top = values.iter().copied().fold(f32::MIN, f32::max);
                        let mut sum = 0.;
                        for v in &mut values {
                            *v = (*v - top).exp();
                            sum += *v;
                        }
                        for (c, v) in values.into_iter().enumerate() {
                            out.0.add(c * plane + i).write(v / sum);
                        }
                    }
                }
            },
        )
    }
}

pub(super) fn project<'a>(
    workers: &Workers,
    src: &[f32],
    w: &[f32],
    bias: &[f32],
    dst: Destination<'a>,
) -> &'a mut [f32] {
    let plane = src.len() / 64;
    let oc = w.len() / 64;
    assert_eq!(dst.0.len(), plane * oc);
    assert!(bias.len() >= oc);
    // SAFETY: distinct 128-pixel intervals, with a short final interval.
    unsafe {
        spatial(
            workers,
            dst,
            plane.div_ceil(128),
            plane * oc * 64,
            |out, i| {
                project_tile(src, plane, w, bias, out, i * 128);
            },
        )
    }
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
unsafe fn project_tile(
    src: &[f32],
    plane: usize,
    w: &[f32],
    bias: &[f32],
    out: &Output,
    start: usize,
) {
    let end = plane.min(start + 128);
    for (oc, weights) in w.as_chunks::<64>().0.iter().enumerate() {
        let mut i = start;
        while i + 64 <= end {
            let mut sums = [_mm256_set1_ps(bias[oc]); 8];
            for (c, &coef) in weights.iter().enumerate() {
                let a = _mm256_set1_ps(coef);
                for (j, v) in sums.iter_mut().enumerate() {
                    let x = unsafe { _mm256_loadu_ps(src.as_ptr().add(c * plane + i + 8 * j)) };
                    *v = _mm256_fmadd_ps(a, x, *v);
                }
            }
            unsafe { out.write(oc * plane + i, sums, 64) };
            i += 64;
        }
        for j in i..end {
            let mut v = bias[oc];
            for (c, &coef) in weights.iter().enumerate() {
                let x = src[c * plane + j];
                v = if j < plane / 8 * 8 {
                    x.mul_add(coef, v)
                } else {
                    v + x * coef
                };
            }
            unsafe { out.0.add(oc * plane + j).write(v) };
        }
    }
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) unsafe fn normalize(x: &mut [f32], a: f32, b: f32) {
    let (main, tail) = x.split_at_mut(x.len() / 8 * 8);
    for v in main {
        *v = v.mul_add(a, b);
    }
    for v in tail {
        *v = *v * a + b;
    }
}

// 2x half-pixel interpolation. Each pair uses the same two source
// columns with swapped fractions. Preserve separate adds and multiplies.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) unsafe fn expand(top: &[f32], bot: &[f32], u: f32, row: &mut [f32]) -> usize {
    let mut x = 0;
    while x + 8 < top.len() {
        let blend = |a, b| {
            let interp = |src: &[f32]| unsafe {
                let p = src.as_ptr().add(x);
                _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(a), _mm256_loadu_ps(p)),
                    _mm256_mul_ps(_mm256_set1_ps(b), _mm256_loadu_ps(p.add(1))),
                )
            };
            _mm256_add_ps(
                _mm256_mul_ps(_mm256_set1_ps(1. - u), interp(top)),
                _mm256_mul_ps(_mm256_set1_ps(u), interp(bot)),
            )
        };
        let (even, odd) = (blend(0.75, 0.25), blend(0.25, 0.75));
        let lo = _mm256_unpacklo_ps(even, odd);
        let hi = _mm256_unpackhi_ps(even, odd);
        unsafe {
            let p = row.as_mut_ptr().add(2 * x + 1);
            _mm256_storeu_ps(p, _mm256_permute2f128_ps::<0x20>(lo, hi));
            _mm256_storeu_ps(p.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
        }
        x += 8;
    }
    2 * x + 1
}
