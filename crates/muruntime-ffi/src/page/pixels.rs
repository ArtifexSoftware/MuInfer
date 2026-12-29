//! Preserve the two truncations in layout preprocessing. Table luminance
//! is either 15-bit rounded (medium) or FP32 truncated (small).
use super::{Error, Result};

fn luminance([b, g, r]: [u8; 3]) -> u8 {
    (0.114 * b as f32 + 0.587 * g as f32 + 0.299 * r as f32) as u8
}

pub(super) fn gray(src: &[[u8; 3]], dst: &mut [u8], trunc: bool) {
    for (&pixel, v) in src.iter().zip(dst) {
        let [b, g, r] = pixel;
        *v = if trunc {
            luminance(pixel)
        } else {
            ((3735 * b as u32 + 19235 * g as u32 + 9798 * r as u32 + 16384) >> 15) as u8
        };
    }
}

fn axis(i: usize, n: usize, side: usize) -> (usize, usize, f64) {
    let p = (i as f64 + 0.5) * (n as f64 / side as f64) - 0.5;
    let j = p.floor();
    (j as usize, ((j + 1.) as usize).min(n - 1), p - j)
}

pub(super) fn image(src: &[[u8; 3]], w: usize, h: usize, out: &mut [f32], side: usize) {
    let cols: Vec<_> = (0..side).map(|i| axis(i, w, side)).collect();
    let (mut low, mut high) = (1f32, 0f32);
    for (i, row) in out.chunks_exact_mut(side).enumerate() {
        let (y, z, t) = axis(i, h, side);
        let top = &src[y * w..][..w];
        let bottom = &src[z * w..][..w];
        for (&(l, r, u), v) in cols.iter().zip(row) {
            let (a, b, c, d) = ((1. - u) * (1. - t), u * (1. - t), (1. - u) * t, u * t);
            let pixel = std::array::from_fn(|j| {
                (a * top[l][j] as f64
                    + b * top[r][j] as f64
                    + c * bottom[l][j] as f64
                    + d * bottom[r][j] as f64) as u8
            });
            *v = luminance(pixel) as f32 / 255.;
            low = low.min(*v);
            high = high.max(*v);
        }
    }
    if high > low {
        for x in out {
            *x = (*x - low) / (high - low)
        }
    }
}

pub(super) fn text(mut codes: &[u8], dst: &mut [[f32; 42]]) -> Result<()> {
    for row in dst {
        let len = codes.iter().position(|&x| x == 0).ok_or(Error::Argument)?;
        let mut pairs = row[..40].as_chunks_mut::<2>().0.iter_mut();
        let mut emit = |v: usize| {
            if let Some(p) = pairs.next() {
                p[0] = (v / 8) as f32 * 0.125;
                p[1] = (v % 8) as f32 * 0.125;
            }
        };
        let (mut digits, mut symbols) = (0, 0);
        for run in codes[..len].chunk_by(|a, b| a == b) {
            match run[0] {
                10 | 13 => {}
                11 => digits += run.len(),
                12 | 14..=32 => symbols += run.len(),
                _ => return Err(Error::Argument),
            }
            emit(run[0] as usize);
            let mut div = 10usize.pow(run.len().ilog10());
            while div > 0 {
                emit(run.len() / div % 10);
                div /= 10;
            }
        }
        if len != 0 {
            row[40] = (digits as f64 / len as f64) as f32;
            row[41] = (symbols as f64 / len as f64) as f32;
        }
        codes = &codes[len + 1..];
    }
    if !codes.is_empty() {
        return Err(Error::Argument);
    }
    Ok(())
}
