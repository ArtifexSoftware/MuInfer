//! Four heads of width 24. The medium model attends to every node.
//! SGC reads the supplied neighbor sequence directly, including padding.
use super::{dense, Workers};
use crate::lanes::*;

const HEAD: usize = 24;
const D: usize = 4 * HEAD;

pub(crate) struct Attention<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub value: &'a [f32],
    pub local: &'a [f32],
    pub scale: f32,
}

fn softmax(scores: &mut [f32], scale: f32) {
    let mut peak = f32::MIN;
    for v in &mut *scores {
        *v *= scale;
        if *v > peak {
            peak = *v;
        }
    }
    let mut sum = 0.;
    for v in &mut *scores {
        *v = (*v - peak).exp();
        sum += *v;
    }
    for v in scores {
        *v /= sum;
    }
}

impl Attention<'_> {
    pub fn run(&self, pool: &Workers, neighbors: Option<&[f32]>, dst: &mut [f32]) {
        let n = self.q.len() / D;
        assert!(n > 0);
        assert_eq!(self.q.len(), n * D);
        assert_eq!(self.k.len(), n * D);
        assert_eq!(self.value.len(), n * D);
        assert_eq!(self.local.len(), n * D);
        assert_eq!(dst.len(), n * D * 2);
        if let Some(ids) = neighbors {
            let width = ids.len() / n;
            assert_eq!(width * n, ids.len());
            pool.split(
                dst,
                D * 2,
                if n >= 64 { usize::MAX } else { 0 },
                |start, out| {
                    // SAFETY: session creation verifies AVX2/FMA. Index bounds
                    // are checked by the plan and by slicing each selected row.
                    unsafe {
                        self.sparse(start / 2, out, ids, width);
                    }
                },
            );
        } else {
            let mut kt = vec![0.; n * D];
            let mut values = vec![0.; n * D];
            for head in 0..4 {
                let base = head * n * HEAD;
                for i in 0..n {
                    let p = i * D + head * HEAD;
                    for j in 0..HEAD {
                        kt[base + j * n + i] = self.k[p + j];
                    }
                    values[base + i * HEAD..][..HEAD].copy_from_slice(&self.value[p..][..HEAD]);
                }
            }
            pool.split(dst, 3 * D * 2, n * n * D, |start, out| {
                // SAFETY: as above. Three score rows per worker, no N² buffer.
                unsafe {
                    self.full(start / 2, out, &kt, &values, n);
                }
            });
        }
    }

    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn full(&self, first: usize, out: &mut [f32], kt: &[f32], values: &[f32], n: usize) {
        let mut scores = vec![0.; 3 * n];
        for (i, block) in out.chunks_mut(3 * 2 * D).enumerate() {
            let rows = block.len() / (2 * D);
            for head in 0..4 {
                let base = first + i * 3 * D + head * HEAD;
                let src = &self.q[base..];
                let k = &kt[head * n * HEAD..][..HEAD * n];
                let v = &values[head * n * HEAD..][..HEAD * n];
                // SAFETY: each live query has 24 coefficients. Reuse
                // the first for absent rows in the last block.
                let ptr = |r: usize| src[if r < rows { r * D } else { 0 }..][..HEAD].as_ptr();
                for j in (0..n / 32 * 32).step_by(32) {
                    let sum =
                        unsafe { dense::product(ptr(0), ptr(1), ptr(2), k[j..].as_ptr(), HEAD, n) };
                    for (r, vectors) in sum.iter().enumerate().take(rows) {
                        for (l, &value) in vectors.iter().enumerate() {
                            unsafe {
                                _mm256_storeu_ps(scores.as_mut_ptr().add(r * n + j + l * 8), value);
                            }
                        }
                    }
                }
                for r in 0..rows {
                    let q = &src[r * D..][..HEAD];
                    let row = &mut scores[r * n..][..n];
                    for j in n / 32 * 32..n {
                        let mut s = 0.;
                        for t in 0..HEAD {
                            let b = k[t * n + j];
                            s = if j < n / 8 * 8 {
                                q[t].mul_add(b, s)
                            } else {
                                s + q[t] * b
                            };
                        }
                        row[j] = s;
                    }
                    softmax(row, self.scale);
                }
                let mut sums = [[_mm256_setzero_ps(); 3]; 3];
                for j in 0..n {
                    for (l, values) in v[j * HEAD..][..HEAD].as_chunks::<8>().0.iter().enumerate() {
                        let val = unsafe { _mm256_loadu_ps(values.as_ptr()) };
                        for r in 0..rows {
                            sums[r][l] =
                                _mm256_fmadd_ps(_mm256_set1_ps(scores[r * n + j]), val, sums[r][l]);
                        }
                    }
                }
                for r in 0..rows {
                    let local = &self.local[base + r * D..][..HEAD];
                    let dst = &mut block[r * 2 * D + head * 2 * HEAD..][..HEAD * 2];
                    for (l, &acc) in sums[r].iter().enumerate() {
                        unsafe {
                            let x = _mm256_loadu_ps(local.as_ptr().add(l * 8));
                            _mm256_storeu_ps(dst.as_mut_ptr().add(l * 8), _mm256_add_ps(x, acc));
                            _mm256_storeu_ps(dst.as_mut_ptr().add(HEAD + l * 8), acc);
                        }
                    }
                }
            }
        }
    }

    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn sparse(&self, first: usize, out: &mut [f32], ids: &[f32], width: usize) {
        let mut scores = Vec::new();
        for (i, row) in out.as_chunks_mut::<{ D * 2 }>().0.iter_mut().enumerate() {
            let off = (first / D + i) * width;
            let indices = &ids[off..][..width];
            let count = indices.iter().rposition(|&v| v >= 0.).map_or(0, |p| p + 1);
            scores.resize(count, 0.);
            for head in 0..4 {
                let base = first + i * D + head * HEAD;
                let q = &self.q[base..][..HEAD];
                for (s, &id) in scores.iter_mut().zip(indices) {
                    *s = if id < 0. {
                        f32::NEG_INFINITY
                    } else {
                        let k = &self.k[id as usize * D + head * HEAD..][..HEAD];
                        // SAFETY: both slices contain 24 elements.
                        unsafe { dot24(q.as_ptr(), k.as_ptr()) }
                    };
                }
                softmax(&mut scores, self.scale);
                // The original model's fully masked softmax produces NaN.
                let mut sums = [_mm256_set1_ps(if count == 0 { f32::NAN } else { 0. }); 3];
                for (&prob, &id) in scores.iter().zip(indices) {
                    if id < 0. {
                        continue;
                    }
                    let v = &self.value[id as usize * D + head * HEAD..][..HEAD];
                    for (l, acc) in sums.iter_mut().enumerate() {
                        let x = unsafe { _mm256_loadu_ps(v.as_ptr().add(l * 8)) };
                        *acc = _mm256_fmadd_ps(_mm256_set1_ps(prob), x, *acc);
                    }
                }
                let dst = &mut row[head * 2 * HEAD..][..2 * HEAD];
                for (l, acc) in sums.into_iter().enumerate() {
                    // Keep (local + attention) - v and attention - v separate.
                    unsafe {
                        let x = _mm256_loadu_ps(self.local.as_ptr().add(base + l * 8));
                        let v = _mm256_loadu_ps(self.value.as_ptr().add(base + l * 8));
                        _mm256_storeu_ps(
                            dst.as_mut_ptr().add(l * 8),
                            _mm256_sub_ps(_mm256_add_ps(x, acc), v),
                        );
                        _mm256_storeu_ps(dst.as_mut_ptr().add(HEAD + l * 8), _mm256_sub_ps(acc, v));
                    }
                }
            }
        }
    }
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
unsafe fn dot24(q: *const f32, k: *const f32) -> f32 {
    unsafe {
        let mut a = _mm256_mul_ps(_mm256_loadu_ps(q), _mm256_loadu_ps(k));
        for j in [8, 16] {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(j)), _mm256_loadu_ps(k.add(j)), a);
        }
        let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let b = _mm_add_ps(b, _mm_movehl_ps(b, b));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<0x55>(b, b)))
    }
}
