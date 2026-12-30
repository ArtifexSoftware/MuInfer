//! See native/NOTICE for the origin of the MLAS coefficients.
#![allow(clippy::excessive_precision)]
use super::*;

// Evaluate in Horner order, with exactly one rounding per multiply-add.
macro_rules! polynomial {
    ($x:expr, $head:expr, $($tail:expr),+) => {{
        let mut p = set($head);
        $(p = fma(p, $x, set($tail));)+
        p
    }};
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn negative_exp<const CTC: bool>(x: V) -> V {
    let b = max(x, set(-88.3762626647949));
    let magic = set(12582912.);
    let k = sub(fma(b, set(std::f32::consts::LOG2_E), magic), magic);
    let r = fma(k, set(-0.693145752), b);
    let r = fma(k, set(-1.42860677e-6), r);
    let p = if CTC {
        polynomial!(
            r,
            f32::from_bits(0x3ab4a000),
            f32::from_bits(0x3c092f6e),
            f32::from_bits(0x3d2aadad),
            f32::from_bits(0x3e2aaa28),
            f32::from_bits(0x3efffffb)
        )
    } else {
        polynomial!(
            r,
            1.38319808e-3,
            8.37550033e-3,
            4.16689515e-2,
            1.66664466e-1,
            4.99999851e-1
        )
    };
    let u = fma(fma(p, r, set(1.)), r, set(1.));
    let exponent = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    mul(u, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(exponent)))
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
fn gaussian(v: V) -> V {
    let sign = set(-0.);
    let x = min(
        set(3.925),
        mul(
            _mm256_andnot_ps(sign, v),
            set(std::f32::consts::FRAC_1_SQRT_2),
        ),
    );
    let a = polynomial!(
        mul(x, x),
        -5.99104969e-4,
        4.99339588e-3,
        -2.67667342e-2,
        1.12818025e-1,
        -3.76124859e-1,
        1.28379151e-1
    );
    let mut a = fma(a, x, x);
    let large = _mm256_cmp_ps::<_CMP_GT_OQ>(x, set(0.921875));
    if _mm256_movemask_ps(large) != 0 {
        let b = polynomial!(
            x,
            1.72948930e-5,
            -3.83208680e-4,
            3.88393435e-3,
            -2.42545605e-2,
            1.06777847e-1,
            6.34846687e-1,
            1.28717512e-1
        );
        let b = _mm256_xor_ps(fma(b, x, x), sign);
        a = _mm256_blendv_ps(a, sub(set(1.), negative_exp::<false>(b)), large);
    }
    let erf = _mm256_or_ps(a, _mm256_and_ps(sign, v));
    mul(mul(set(0.5), v), add(set(1.), erf))
}

#[inline]
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) fn activate(v: V, act: Act) -> V {
    use Act::*;
    match act {
        Linear => v,
        Relu => max(v, zero()),
        Gelu => gaussian(v),
        Sigmoid => {
            let x = min(max(v, set(-18.)), set(18.));
            let r = mul(x, x);
            let p = polynomial!(
                r,
                4.37031012579801e-11,
                1.15627324459942e-7,
                6.08574864600143e-5,
                8.51377133304701e-3,
                2.48287947061529e-1
            );
            let q = polynomial!(
                r,
                6.10247389755681e-13,
                5.76102136993427e-9,
                6.29106785017040e-6,
                1.70198817374094e-3,
                1.16817656904453e-1,
                9.93151921023180e-1
            );
            max(zero(), add(set(0.5), div(mul(p, x), q)))
        }
        _ => {
            let scale = match act {
                Gate => 0.2,
                Hardswish => 1. / 6.,
                _ => 0.16666670143604279,
            };
            let g = min(set(1.), max(zero(), add(mul(v, set(scale)), set(0.5))));
            if act == Hardswish {
                mul(v, g)
            } else {
                g
            }
        }
    }
}

// The last seven lanes are padding and must not affect the distribution.
#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) fn softmax(src: &[f32], dst: &mut [f32]) {
    const LAST: usize = muocr::CLASSES - 1;
    let mut top = set(src[LAST]);
    for j in (0..LAST).step_by(8) {
        top = max(top, load(src, j));
    }
    let mut t = [0.; 8];
    store(&mut t, 0, top);
    let mut peak = t[0];
    for &v in &t[1..] {
        if v > peak {
            peak = v;
        }
    }
    let mut sum = zero();
    for j in (0..LAST).step_by(8) {
        let e = negative_exp::<true>(sub(load(src, j), set(peak)));
        store(dst, j, e);
        sum = add(sum, e);
    }
    store(&mut t, 0, sum);
    dst[LAST] = _mm_cvtss_f32(_mm256_castps256_ps128(negative_exp::<true>(set(
        src[LAST] - peak
    ))));
    t[0] += dst[LAST];
    let a = (t[0] + t[1]) + (t[2] + t[3]);
    let b = (t[4] + t[5]) + (t[6] + t[7]);
    let inv = 1. / (a + b);
    for j in (0..LAST).step_by(8) {
        let p = mul(load(dst, j), set(inv));
        store(dst, j, p);
    }
    dst[LAST] *= inv;
}
