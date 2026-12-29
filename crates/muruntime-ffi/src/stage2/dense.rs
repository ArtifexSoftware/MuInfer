//! Dense layers use the same increasing-K reduction as the C graph.
//! Pack weights once per session to keep a 32-column panel contiguous.
use super::Weights;
use crate::lanes::*;

#[derive(Clone, Copy)]
pub(crate) enum Act {
    Linear,
    Relu,
    Leaky,
}

pub(crate) struct Matrix {
    input: usize,
    output: usize,
    panels: Vec<f32>,
    bias: Vec<f32>,
    optimized: bool,
}

impl Matrix {
    pub(super) fn new(w: Weights, id: usize, output: usize, optimized: bool) -> Self {
        let transpose = matches!(id, 72 | 73);
        Self::pack(
            &w[id],
            (!transpose).then(|| &w[id + 1]),
            output,
            transpose,
            optimized,
        )
    }

    pub(crate) fn pack(
        data: &[f32],
        bias: Option<&[f32]>,
        output: usize,
        transpose: bool,
        optimized: bool,
    ) -> Self {
        assert!(output.is_multiple_of(32) && data.len().is_multiple_of(output));
        let input = data.len() / output;
        let mut panels = Vec::with_capacity(data.len());
        for j in (0..output).step_by(32) {
            for k in 0..input {
                if transpose {
                    for c in j..j + 32 {
                        panels.push(data[c * input + k]);
                    }
                } else {
                    panels.extend_from_slice(&data[k * output + j..][..32]);
                }
            }
        }
        let bias = bias.map_or_else(|| vec![0.; output], |b| b[..output].to_vec());
        Self {
            input,
            output,
            panels,
            bias,
            optimized,
        }
    }

    pub(crate) fn apply(&self, x: &[f32], dst: &mut [f32], act: Act) {
        assert_eq!(x.len() % self.input, 0);
        assert_eq!(dst.len(), x.len() / self.input * self.output);
        // SAFETY: feature checks precede creation. Matrices are private,
        // complete 32-column panels. The last block stores only live rows.
        if self.optimized {
            unsafe {
                self.blocks(x, dst, act);
            }
        } else {
            unsafe {
                self.reference(x, dst, act);
            }
        }
    }

    // Mode 0 keeps one output row at a time, with separate activation.
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    fn reference(&self, x: &[f32], dst: &mut [f32], act: Act) {
        for (src, row) in x
            .chunks_exact(self.input)
            .zip(dst.chunks_exact_mut(self.output))
        {
            for (out, panel) in row
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(self.panels.chunks_exact(32 * self.input))
            {
                out.fill(0.);
                for (&a, w) in src.iter().zip(panel.as_chunks::<32>().0) {
                    for i in 0..32 {
                        out[i] = a.mul_add(w[i], out[i]);
                    }
                }
            }
            for (v, b) in row.iter_mut().zip(&self.bias) {
                *v += b;
                match act {
                    Act::Relu => *v = v.max(0.),
                    Act::Leaky if *v < 0. => *v *= 0.01,
                    _ => (),
                }
            }
        }
    }
    #[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
    unsafe fn blocks(&self, x: &[f32], dst: &mut [f32], act: Act) {
        let k = self.input;
        let n = self.output;
        for (src, out) in x.chunks(3 * k).zip(dst.chunks_mut(3 * n)) {
            let rows = src.len() / k;
            let a = src.as_ptr();
            let b = if rows > 1 { unsafe { a.add(k) } } else { a };
            let c = if rows > 2 { unsafe { a.add(2 * k) } } else { a };
            for (j, panel) in self.panels.chunks_exact(k * 32).enumerate() {
                let sums = unsafe { product(a, b, c, panel.as_ptr(), k, 32) };
                for (r, row) in sums.iter().take(rows).enumerate() {
                    for (l, &v) in row.iter().enumerate() {
                        let offset = j * 32 + l * 8;
                        let value = _mm256_add_ps(v, unsafe {
                            _mm256_loadu_ps(self.bias.as_ptr().add(offset))
                        });
                        let z = _mm256_setzero_ps();
                        let activated = match act {
                            Act::Linear => value,
                            Act::Relu => _mm256_max_ps(z, value),
                            Act::Leaky => _mm256_blendv_ps(
                                value,
                                _mm256_mul_ps(value, _mm256_set1_ps(0.01)),
                                _mm256_cmp_ps::<_CMP_LT_OQ>(value, z),
                            ),
                        };
                        unsafe {
                            _mm256_storeu_ps(out.as_mut_ptr().add(r * n + offset), activated);
                        }
                    }
                }
            }
        }
    }
}

// SAFETY: a,b,c cover k scalars and w covers k rows of at least 32
// coefficients with the supplied stride. k must be nonzero. Keep the
// twelve accumulators in registers across the entire reduction.
#[cfg(not(mr_avx2))]
pub(super) unsafe fn product(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    w: *const f32,
    k: usize,
    stride: usize,
) -> [[__m256; 4]; 3] {
    let mut out = [[[0.; 8]; 4]; 3];
    for i in 0..k {
        // Each row contains k inputs and each weight row has 32 live lanes.
        for (dst, p) in out.iter_mut().zip([a, b, c]) {
            let x = unsafe { *p.add(i) };
            for (j, acc) in dst.iter_mut().enumerate() {
                let v = unsafe { _mm256_loadu_ps(w.add(i * stride + j * 8)) };
                *acc = _mm256_fmadd_ps([x; 8], v, *acc);
            }
        }
    }
    out
}

#[cfg(mr_avx2)]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn product(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    w: *const f32,
    k: usize,
    stride: usize,
) -> [[__m256; 4]; 3] {
    debug_assert!(k > 0 && stride >= 32);
    let (a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3);
    unsafe {
        std::arch::asm!(
            "vxorps ymm0,ymm0,ymm0", "vxorps ymm1,ymm1,ymm1",
            "vxorps ymm2,ymm2,ymm2", "vxorps ymm3,ymm3,ymm3",
            "vxorps ymm4,ymm4,ymm4", "vxorps ymm5,ymm5,ymm5",
            "vxorps ymm6,ymm6,ymm6", "vxorps ymm7,ymm7,ymm7",
            "vxorps ymm8,ymm8,ymm8", "vxorps ymm9,ymm9,ymm9",
            "vxorps ymm10,ymm10,ymm10", "vxorps ymm11,ymm11,ymm11",
            "xor {i},{i}",
            "2:",
            "vbroadcastss ymm12,dword ptr [{a}+{i}*4]",
            "vbroadcastss ymm13,dword ptr [{b}+{i}*4]",
            "vbroadcastss ymm14,dword ptr [{c}+{i}*4]",
            "vmovups ymm15,[{w}]",
            "vfmadd231ps ymm0,ymm12,ymm15",
            "vfmadd231ps ymm4,ymm13,ymm15",
            "vfmadd231ps ymm8,ymm14,ymm15",
            "vmovups ymm15,[{w}+32]",
            "vfmadd231ps ymm1,ymm12,ymm15",
            "vfmadd231ps ymm5,ymm13,ymm15",
            "vfmadd231ps ymm9,ymm14,ymm15",
            "vmovups ymm15,[{w}+64]",
            "vfmadd231ps ymm2,ymm12,ymm15",
            "vfmadd231ps ymm6,ymm13,ymm15",
            "vfmadd231ps ymm10,ymm14,ymm15",
            "vmovups ymm15,[{w}+96]",
            "vfmadd231ps ymm3,ymm12,ymm15",
            "vfmadd231ps ymm7,ymm13,ymm15",
            "vfmadd231ps ymm11,ymm14,ymm15",
            "add {w},{stride}", "inc {i}", "cmp {i},{k}", "jb 2b",
            a=in(reg) a,b=in(reg) b,c=in(reg) c,
            w=inout(reg) w=>_,stride=in(reg) stride*4,
            k=in(reg) k,i=out(reg) _,
            out("ymm0") a0,out("ymm1") a1,out("ymm2") a2,out("ymm3") a3,
            out("ymm4") b0,out("ymm5") b1,out("ymm6") b2,out("ymm7") b3,
            out("ymm8") c0,out("ymm9") c1,out("ymm10") c2,out("ymm11") c3,
            out("ymm12") _,out("ymm13") _,out("ymm14") _,out("ymm15") _,
            options(readonly,nostack)
        );
    }
    [[a0, a1, a2, a3], [b0, b1, b2, b3], [c0, c1, c2, c3]]
}

// The node head uses FMA for columns 0..8, then scalar products. The
// two-column edge head is entirely scalar. Neither may reassociate K.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(crate) fn classify<const N: usize>(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32]) {
    let mut sums = [0.; N];
    for (&v, weights) in x.iter().zip(w.as_chunks::<N>().0) {
        for j in 0..N {
            sums[j] = if j < N / 8 * 8 {
                v.mul_add(weights[j], sums[j])
            } else {
                sums[j] + v * weights[j]
            };
        }
    }
    for j in 0..N {
        out[j] = sums[j] + bias[j];
    }
}
