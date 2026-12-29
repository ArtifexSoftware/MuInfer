//! The 0.2.4 Table plan switches to vector softmax at 16 nodes.
//! Preserve the C range reduction, polynomial and exact key order.
use crate::lanes::*;

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn exp8(x: __m256) -> __m256 {
    if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(x, _mm256_set1_ps(-87.))) != 0 {
        let mut a = [0.; 8];
        // SAFETY: a holds one complete vector.
        unsafe {
            _mm256_storeu_ps(a.as_mut_ptr(), x);
            for v in &mut a {
                *v = v.exp();
            }
            return _mm256_loadu_ps(a.as_ptr());
        }
    }
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_145_75), x);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.428_606_8e-6), r);
    let mut p = _mm256_set1_ps(1. / 40320.);
    for d in [5040., 720., 120., 24., 6., 2., 1., 1.] {
        p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1. / d));
    }
    let power = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(power)))
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) fn softmax(row: &mut [f32], scale: f32) {
    let (vectors, tail) = row.as_chunks_mut::<8>();
    let mut high = _mm256_set1_ps(f32::MIN);
    // SAFETY: all vector accesses span one complete 8-element chunk.
    unsafe {
        for v in &mut *vectors {
            let x = _mm256_mul_ps(_mm256_loadu_ps(v.as_ptr()), _mm256_set1_ps(scale));
            high = _mm256_max_ps(high, x);
            _mm256_storeu_ps(v.as_mut_ptr(), x);
        }
        let mut lanes = [0.; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), high);
        let mut peak = lanes.into_iter().fold(f32::MIN, f32::max);
        for v in &mut *tail {
            *v *= scale;
            peak = peak.max(*v);
        }
        for v in vectors {
            let x = _mm256_sub_ps(_mm256_loadu_ps(v.as_ptr()), _mm256_set1_ps(peak));
            _mm256_storeu_ps(v.as_mut_ptr(), exp8(x));
        }
        for v in tail {
            *v = (*v - peak).exp();
        }
    }
    let sum = row.iter().copied().fold(0., |a, b| a + b);
    for v in row {
        *v /= sum;
    }
}
use crate::{stage2::attention::Attention, workers::Workers};
const D: usize = 96;
const H: usize = 24;

// Each input row has k scalars and B has k contiguous rows of 24.
// Use the same kernel for QK and probability times value. Accumulate
// strictly in input order, including in the long second product.
#[cfg(not(mr_avx2))]
fn product(rows: [&[f32]; 4], b: &[f32]) -> [[__m256; 3]; 4] {
    assert!(rows.iter().all(|r| r.len() * H == b.len()));
    let mut out = [[[0.; 8]; 3]; 4];
    for (i, panel) in b.as_chunks::<H>().0.iter().enumerate() {
        for (dst, row) in out.iter_mut().zip(rows) {
            for (acc, &v) in dst.iter_mut().zip(panel.as_chunks::<8>().0) {
                *acc = _mm256_fmadd_ps(v, [row[i]; 8], *acc);
            }
        }
    }
    out
}

#[cfg(mr_avx2)]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn product(rows: [&[f32]; 4], b: &[f32]) -> [[__m256; 3]; 4] {
    let k = rows[0].len();
    assert!(k > 0 && b.len() == k * H && rows.iter().all(|r| r.len() == k));
    let (a0, a1, a2, b0, b1, b2, c0, c1, c2, d0, d1, d2);
    // SAFETY: every iteration reads one scalar from each validated row
    // and three unaligned vectors from B. All clobbers are listed.
    unsafe {
        std::arch::asm!(
            "vxorps ymm0,ymm0,ymm0","vxorps ymm1,ymm1,ymm1",
            "vxorps ymm2,ymm2,ymm2","vxorps ymm3,ymm3,ymm3",
            "vxorps ymm4,ymm4,ymm4","vxorps ymm5,ymm5,ymm5",
            "vxorps ymm6,ymm6,ymm6","vxorps ymm7,ymm7,ymm7",
            "vxorps ymm8,ymm8,ymm8","vxorps ymm9,ymm9,ymm9",
            "vxorps ymm10,ymm10,ymm10","vxorps ymm11,ymm11,ymm11",
            "xor {i},{i}","2:",
            "vmovups ymm12,[{w}]","vmovups ymm13,[{w}+32]","vmovups ymm14,[{w}+64]",
            "vbroadcastss ymm15,dword ptr [{q0}+{i}*4]",
            "vfmadd231ps ymm0,ymm12,ymm15","vfmadd231ps ymm1,ymm13,ymm15","vfmadd231ps ymm2,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{q1}+{i}*4]",
            "vfmadd231ps ymm3,ymm12,ymm15","vfmadd231ps ymm4,ymm13,ymm15","vfmadd231ps ymm5,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{q2}+{i}*4]",
            "vfmadd231ps ymm6,ymm12,ymm15","vfmadd231ps ymm7,ymm13,ymm15","vfmadd231ps ymm8,ymm14,ymm15",
            "vbroadcastss ymm15,dword ptr [{q3}+{i}*4]",
            "vfmadd231ps ymm9,ymm12,ymm15","vfmadd231ps ymm10,ymm13,ymm15","vfmadd231ps ymm11,ymm14,ymm15",
            "add {w},96","inc {i}","cmp {i},{k}","jb 2b",
            q0=in(reg) rows[0].as_ptr(),q1=in(reg) rows[1].as_ptr(),
            q2=in(reg) rows[2].as_ptr(),q3=in(reg) rows[3].as_ptr(),
            k=in(reg) k,i=out(reg) _,w=inout(reg)b.as_ptr()=>_,
            out("ymm0") a0,out("ymm1") a1,out("ymm2") a2,
            out("ymm3") b0,out("ymm4") b1,out("ymm5") b2,
            out("ymm6") c0,out("ymm7") c1,out("ymm8") c2,
            out("ymm9") d0,out("ymm10") d1,out("ymm11") d2,
            out("ymm12") _,out("ymm13") _,out("ymm14") _,out("ymm15") _,
            options(readonly,nostack)
        );
    }
    [[a0, a1, a2], [b0, b1, b2], [c0, c1, c2], [d0, d1, d2]]
}

pub(super) fn stream(a: &Attention, workers: &Workers, dst: &mut [f32]) {
    let n = a.q.len() / D;
    let width = n.next_multiple_of(H);
    let mut keys = vec![0.; 4 * width * H];
    let mut values = vec![0.; 4 * n * H];
    // Pack a transposed 24-key slab contiguously. All queries in this
    // head visit the same slabs, with zero padding only in the last one.
    for h in 0..4 {
        for i in 0..n {
            let off = i * D + h * H;
            let base = (h * width + i / H * H) * H + i % H;
            for j in 0..H {
                keys[base + j * H] = a.k[off + j];
            }
            values[(h * n + i) * H..][..H].copy_from_slice(&a.value[off..][..H]);
        }
    }
    workers.split(dst, 4 * D * 2, n * n * D, |start, out| {
        let mut scores = vec![0.; 4 * width];
        for h in 0..4 {
            let k = &keys[h * width * H..][..width * H];
            let v = &values[h * n * H..][..n * H];
            for (i, block) in out.chunks_mut(4 * D * 2).enumerate() {
                let first = start / 2 + i * 4 * D + h * H;
                let live = block.len() / (2 * D);
                // SAFETY: AVX2 and FMA checked before session creation.
                unsafe {
                    four(a, first, k, v, &mut scores, block, live);
                }
            }
        }
    });
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn four(
    a: &Attention,
    first: usize,
    k: &[f32],
    v: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
    live: usize,
) {
    let n = v.len() / H;
    let width = scores.len() / 4;
    let q = std::array::from_fn(|r| &a.q[first + r.min(live - 1) * D..][..H]);
    for (j, panel) in k.as_chunks::<{ H * H }>().0.iter().enumerate() {
        let sums = product(q, panel);
        for (r, row) in sums.iter().enumerate().take(live) {
            let slice = &mut scores[r * width + j * H..][..H];
            for (dst, &sum) in slice.as_chunks_mut::<8>().0.iter_mut().zip(row) {
                // SAFETY: the full padded slab has three vectors.
                unsafe {
                    _mm256_storeu_ps(dst.as_mut_ptr(), sum);
                }
            }
        }
    }
    for (r, row) in scores.chunks_exact_mut(width).take(live).enumerate() {
        // The C matmul tail uses separate multiply and add for the
        // last zero to seven keys. Never include padding in softmax.
        for (j, score) in row.iter_mut().enumerate().take(n).skip(n / 8 * 8) {
            let base = j / H * H * H + j % H;
            let mut s = 0.;
            for i in 0..H {
                s += q[r][i] * k[base + i * H];
            }
            *score = s;
        }
        softmax(&mut row[..n], a.scale);
    }
    let sums = product(
        std::array::from_fn(|r| &scores[r.min(live - 1) * width..][..n]),
        v,
    );
    for (r, row) in sums.iter().enumerate().take(live) {
        let local = &a.local[first + r * D..][..H];
        let dst = &mut out[r * D * 2 + (first % D) * 2..][..H * 2];
        for (l, &acc) in row.iter().enumerate() {
            // SAFETY: only live rows are stored and each slice spans
            // all three lanes of this head and its residual branch.
            unsafe {
                let x = _mm256_loadu_ps(local.as_ptr().add(l * 8));
                _mm256_storeu_ps(dst.as_mut_ptr().add(l * 8), _mm256_add_ps(x, acc));
                _mm256_storeu_ps(dst.as_mut_ptr().add(H + l * 8), acc);
            }
        }
    }
}
