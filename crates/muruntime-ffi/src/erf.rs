//! GELU uses the original x64 platform function on Windows and Linux.
//! AArch64 libm may fuse parts of the rational approximation, changing
//! logits by several ULPs. Use separate FP32 operations on the new targets.
#![allow(clippy::excessive_precision)]

/* origin: FreeBSD /usr/src/lib/msun/src/s_erff.c */
/*
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

// FP32 coefficients from rust-lang/libm 0.2.15, src/math/erff.rs.
const PP: [f32; 5] = [
    1.2837916613e-01,
    -3.2504209876e-01,
    -2.8481749818e-02,
    -5.7702702470e-03,
    -2.3763017452e-05,
];
const QQ: [f32; 6] = [
    1.0000000000e+00,
    3.9791721106e-01,
    6.5022252500e-02,
    5.0813062117e-03,
    1.3249473704e-04,
    -3.9602282413e-06,
];
const PA: [f32; 7] = [
    -2.3621185683e-03,
    4.1485610604e-01,
    -3.7220788002e-01,
    3.1834661961e-01,
    -1.1089469492e-01,
    3.5478305072e-02,
    -2.1663755178e-03,
];
const QA: [f32; 7] = [
    1.0000000000e+00,
    1.0642088205e-01,
    5.4039794207e-01,
    7.1828655899e-02,
    1.2617121637e-01,
    1.3637083583e-02,
    1.1984500103e-02,
];
const RA: [f32; 8] = [
    -9.8649440333e-03,
    -6.9385856390e-01,
    -1.0558626175e+01,
    -6.2375331879e+01,
    -1.6239666748e+02,
    -1.8460508728e+02,
    -8.1287437439e+01,
    -9.8143291473e+00,
];
const SA: [f32; 9] = [
    1.0000000000e+00,
    1.9651271820e+01,
    1.3765776062e+02,
    4.3456588745e+02,
    6.4538726807e+02,
    4.2900814819e+02,
    1.0863500214e+02,
    6.5702495575e+00,
    -6.0424413532e-02,
];
const RB: [f32; 7] = [
    -9.8649431020e-03,
    -7.9928326607e-01,
    -1.7757955551e+01,
    -1.6063638306e+02,
    -6.3756646729e+02,
    -1.0250950928e+03,
    -4.8351919556e+02,
];
const SB: [f32; 8] = [
    1.0000000000e+00,
    3.0338060379e+01,
    3.2579251099e+02,
    1.5367296143e+03,
    3.1998581543e+03,
    2.5530502930e+03,
    4.7452853394e+02,
    -2.2440952301e+01,
];

#[inline]
fn poly<const N: usize>(x: f32, a: [f32; N]) -> f32 {
    let mut out = a[N - 1];
    for &v in a[..N - 1].iter().rev() {
        out = v + x * out;
    }
    out
}
#[inline]
pub fn erf(x: f32) -> f32 {
    let y = x.abs();
    if y < f32::from_bits(0x31800000) {
        return if y < f32::MIN_POSITIVE {
            (8. * x + 1.0270333290 * x) * 0.125
        } else {
            x + 0.1283791671 * x
        };
    }
    if y < 0.84375 {
        let z = x * x;
        return x + x * (poly(z, PP) / poly(z, QQ));
    }
    let v = if y < 1.25 {
        let s = y - 1.;
        f32::from_bits(0x3f58560b) + poly(s, PA) / poly(s, QA)
    } else if y < 6. {
        let s = 1. / (y * y);
        let t = if y < f32::from_bits(0x4036db6d) {
            poly(s, RA) / poly(s, SA)
        } else {
            poly(s, RB) / poly(s, SB)
        };
        let z = f32::from_bits(y.to_bits() & 0xfffff000);
        1. - ((-z * z - 0.5625).exp() * ((z - y) * (z + y) + t).exp()) / y
    } else if y.is_nan() {
        return x;
    } else {
        1.
    };
    v.copysign(x)
}
