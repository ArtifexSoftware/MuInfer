//! Portable definitions for the subset of eight-lane operations used by
//! the model plans. Preserve lane order, sign masks and fused rounding.
//! Keeping the reductions shared also preserves cancellation at thresholds.
#![allow(non_camel_case_types)]
use std::array::from_fn;
pub type __m256 = [f32; 8];
type I = [i32; 8];
type Half = [f32; 4];

pub const _CMP_GT_OQ: i32 = 30;
pub const _CMP_LT_OQ: i32 = 17;
pub const _CMP_NGE_UQ: i32 = 9;
pub const _MM_FROUND_TO_NEAREST_INT: i32 = 0;
pub const _MM_FROUND_NO_EXC: i32 = 8;

#[inline]
pub fn _mm256_setzero_ps() -> __m256 {
    [0.; 8]
}
#[inline]
pub fn _mm256_set1_ps(v: f32) -> __m256 {
    [v; 8]
}
#[inline]
pub fn _mm256_set1_epi32(v: i32) -> I {
    [v; 8]
}

// The same caller bounds apply as for the x86 unaligned loads and stores.
#[inline]
pub unsafe fn _mm256_loadu_ps(p: *const f32) -> __m256 {
    unsafe { p.cast::<__m256>().read_unaligned() }
}
#[inline]
pub unsafe fn _mm256_storeu_ps(p: *mut f32, x: __m256) {
    unsafe { p.cast::<__m256>().write_unaligned(x) }
}
#[inline]
pub unsafe fn _mm256_loadu_si256(p: *const I) -> I {
    unsafe { p.read_unaligned() }
}
#[inline]
pub unsafe fn _mm256_i32gather_ps<const SCALE: i32>(p: *const f32, ix: I) -> __m256 {
    const {
        assert!(SCALE == 4);
    }
    ix.map(|i| unsafe { *p.offset(i as isize) })
}

macro_rules! pair {
    ($name:ident, $x:ident, $y:ident, $op:expr) => {
        #[inline]
        pub fn $name(a: __m256, b: __m256) -> __m256 {
            from_fn(|i| {
                let ($x, $y) = (a[i], b[i]);
                $op
            })
        }
    };
}
pair!(_mm256_add_ps, x, y, x + y);
pair!(_mm256_sub_ps, x, y, x - y);
pair!(_mm256_mul_ps, x, y, x * y);
pair!(_mm256_div_ps, x, y, x / y);
pair!(_mm256_min_ps, x, y, if x < y { x } else { y });
pair!(_mm256_max_ps, x, y, if x > y { x } else { y });
pair!(
    _mm256_or_ps,
    x,
    y,
    f32::from_bits(x.to_bits() | y.to_bits())
);
pair!(
    _mm256_xor_ps,
    x,
    y,
    f32::from_bits(x.to_bits() ^ y.to_bits())
);
pair!(
    _mm256_and_ps,
    x,
    y,
    f32::from_bits(x.to_bits() & y.to_bits())
);
pair!(
    _mm256_andnot_ps,
    x,
    y,
    f32::from_bits(!x.to_bits() & y.to_bits())
);
#[inline]
pub fn _mm256_fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    from_fn(|i| a[i].mul_add(b[i], c[i]))
}
#[inline]
pub fn _mm256_fnmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    from_fn(|i| (-a[i]).mul_add(b[i], c[i]))
}
#[inline]
pub fn _mm256_add_epi32(a: I, b: I) -> I {
    from_fn(|i| a[i].wrapping_add(b[i]))
}
#[inline]
pub fn _mm256_castsi256_ps(a: I) -> __m256 {
    a.map(|x| f32::from_bits(x as u32))
}
#[inline]
pub fn _mm256_cvttps_epi32(a: __m256) -> I {
    a.map(|x| if x < 2147483648. { x as i32 } else { i32::MIN })
}
#[inline]
pub fn _mm256_slli_epi32<const N: u32>(a: I) -> I {
    a.map(|x| x << N)
}
#[inline]
pub fn _mm256_round_ps<const MODE: i32>(a: __m256) -> __m256 {
    const {
        assert!(MODE == _MM_FROUND_NO_EXC);
    }
    a.map(f32::round_ties_even)
}
#[inline]
pub fn _mm256_cmp_ps<const P: i32>(a: __m256, b: __m256) -> __m256 {
    from_fn(|i| {
        let bit = match P {
            _CMP_GT_OQ => a[i] > b[i],
            _CMP_LT_OQ => a[i] < b[i],
            _CMP_NGE_UQ => a[i] < b[i] || a[i].is_nan() || b[i].is_nan(),
            _ => unreachable!(),
        };
        f32::from_bits(if bit { u32::MAX } else { 0 })
    })
}
#[inline]
pub fn _mm256_blendv_ps(a: __m256, b: __m256, mask: __m256) -> __m256 {
    from_fn(|i| {
        if mask[i].is_sign_negative() {
            b[i]
        } else {
            a[i]
        }
    })
}
#[inline]
pub fn _mm256_movemask_ps(v: __m256) -> i32 {
    v.iter()
        .enumerate()
        .fold(0, |m, (i, x)| m | ((x.is_sign_negative() as i32) << i))
}
#[inline]
pub fn _mm256_unpackhi_ps(a: __m256, b: __m256) -> __m256 {
    [a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]]
}
#[inline]
pub fn _mm256_unpacklo_ps(a: __m256, b: __m256) -> __m256 {
    [a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]]
}
#[inline]
pub fn _mm256_shuffle_ps<const M: usize>(a: __m256, b: __m256) -> __m256 {
    from_fn(|i| {
        let j = (i & 4) + ((M >> (2 * (i % 4))) & 3);
        if i & 2 == 0 {
            a[j]
        } else {
            b[j]
        }
    })
}
#[inline]
pub fn _mm256_permute2f128_ps<const M: usize>(a: __m256, b: __m256) -> __m256 {
    const {
        assert!(M == 0x20 || M == 0x31);
    }
    from_fn(|i| {
        if i < 4 {
            a[i + 4 * (M & 1)]
        } else {
            b[i - 4 + 4 * (M & 1)]
        }
    })
}
#[inline]
pub fn _mm256_extractf128_ps<const N: usize>(a: __m256) -> Half {
    from_fn(|i| a[i + 4 * N])
}
#[inline]
pub fn _mm256_castps256_ps128(a: __m256) -> Half {
    _mm256_extractf128_ps::<0>(a)
}
#[inline]
pub fn _mm_add_ps(a: Half, b: Half) -> Half {
    from_fn(|i| a[i] + b[i])
}
#[inline]
pub fn _mm_movehl_ps(a: Half, b: Half) -> Half {
    [b[2], b[3], a[2], a[3]]
}
#[inline]
pub fn _mm_shuffle_ps<const M: usize>(a: Half, b: Half) -> Half {
    [a[M & 3], a[(M >> 2) & 3], b[(M >> 4) & 3], b[(M >> 6) & 3]]
}
#[inline]
pub fn _mm_add_ss(mut a: Half, b: Half) -> Half {
    a[0] += b[0];
    a
}
#[inline]
pub fn _mm_cvtss_f32(a: Half) -> f32 {
    a[0]
}
