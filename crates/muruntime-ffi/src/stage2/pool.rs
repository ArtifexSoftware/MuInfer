//! Fuse the seven GridSample / ReduceMean pairs. Each box has a 7x7
//! mesh. Reuse the horizontal interpolation for repeated source rows.
use crate::lanes::*;

fn point(a: f32, b: f32, t: f32, side: usize) -> (usize, usize, f32) {
    let g = a + (b - a) * t;
    let end = side - 1;
    let p = ((g + 1.) * 0.5 * end as f32).max(0.).min(end as f32);
    let lo = p as usize;
    (lo, (lo + 1).min(end), p - lo as f32)
}

#[cfg_attr(mr_avx2, target_feature(enable = "avx2,fma"))]
pub(super) fn sample(src: &[f32], side: usize, coords: [f32; 4], mesh: &[f32], dst: &mut [f32]) {
    let plane = side * side;
    assert_eq!(src.len(), dst.len() * plane);
    let mut lo = [0i32; 8];
    let mut hi = [0i32; 8];
    let mut dx = [0.; 8];
    let mut dy = [0.; 7];
    let mut top = [0; 7];
    let mut bottom = [0; 7];
    let mut source = [0; 14];
    let mut count = 0;
    for i in 0..7 {
        let (l, r, u) = point(coords[0], coords[2], mesh[i], side);
        lo[i] = l as i32;
        hi[i] = r as i32;
        dx[i] = u;
        let (a, b, v) = point(coords[1], coords[3], mesh[i], side);
        dy[i] = v;
        let mut insert = |index| {
            if let Some(j) = source[..count].iter().position(|&row| row == index) {
                return j;
            }
            source[count] = index;
            count += 1;
            count - 1
        };
        top[i] = insert(a);
        bottom[i] = insert(b);
    }
    // SAFETY: point clamps both source coordinates to the plane, including
    // the unused eighth lane (zero). All array loads span eight elements.
    unsafe {
        let left = _mm256_loadu_si256(lo.as_ptr().cast());
        let right = _mm256_loadu_si256(hi.as_ptr().cast());
        let u = _mm256_loadu_ps(dx.as_ptr());
        let v = _mm256_sub_ps(_mm256_set1_ps(1.), u);
        for (ch, d) in src.chunks_exact(plane).zip(dst) {
            let mut scan = [_mm256_setzero_ps(); 14];
            for i in 0..count {
                let line = ch.as_ptr().add(source[i] * side);
                let a = _mm256_i32gather_ps::<4>(line, left);
                let b = _mm256_i32gather_ps::<4>(line, right);
                scan[i] = _mm256_add_ps(_mm256_mul_ps(v, a), _mm256_mul_ps(u, b));
            }
            let mut sum = 0.;
            for i in 0..7 {
                let a = _mm256_mul_ps(_mm256_set1_ps(1. - dy[i]), scan[top[i]]);
                let b = _mm256_mul_ps(_mm256_set1_ps(dy[i]), scan[bottom[i]]);
                let mut values = [0.; 8];
                _mm256_storeu_ps(values.as_mut_ptr(), _mm256_add_ps(a, b));
                for x in &values[..7] {
                    sum += x;
                }
            }
            *d = sum / 49.;
        }
    }
}
