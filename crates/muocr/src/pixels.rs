//! Pixel-center resize with the two integer rounding stages used by 0.2.4.
use super::{Error, Image, MAX_PIXELS};

#[derive(Clone, Copy)]
struct Axis {
    lo: usize,
    hi: usize,
    weight: u32,
}

fn axis(i: usize, source: usize, target: usize, horizontal: bool) -> Axis {
    // Position is rounded to FP32 before computing the 11-bit fraction.
    let p = ((i as f64 + 0.5) * (source as f64 / target as f64) - 0.5) as f32;
    let j = p.floor();
    let lo = (j as usize).min(source - 1);
    let hi = if j < 0. { 0 } else { (lo + 1).min(source - 1) };
    let weight = if horizontal && lo == hi {
        0
    } else {
        ((f64::from(p) - f64::from(j)) * 2048.).round_ties_even() as u32
    };
    Axis { lo, hi, weight }
}

const fn values(rec: bool) -> [f32; 256] {
    let mut table = [0.; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = if rec {
            (i as f32 / 255. - 0.5) * 2.
        } else {
            (i as f32 - 127.5) * (1. / 127.5)
        };
        i += 1;
    }
    table
}
const DET: [f32; 256] = values(false);
const REC: [f32; 256] = values(true);

#[inline]
fn blend(lo: u8, hi: u8, u: u32) -> u32 {
    (lo as u32 * (2048 - u) + hi as u32 * u) >> 4
}

impl Image<'_> {
    fn row(&self, y: usize) -> &[[u8; 3]] {
        let start = y * self.stride;
        self.data[start..start + 3 * self.width].as_chunks::<3>().0
    }

    /// Write a planar BGR tensor. Detection replicates the nearest edge.
    /// Recognition pads the remainder of the batch width with zero.
    pub(super) fn pixels(
        self,
        [h, w]: [usize; 2],
        [rows, cols]: [usize; 2],
        recognition: bool,
        dst: &mut [f32],
    ) -> Result<(), Error> {
        if h == 0
            || w == 0
            || h > rows
            || w > cols
            || rows.saturating_mul(cols) > MAX_PIXELS
            || dst.len() != 3 * rows * cols
        {
            return Err(Error::Image);
        }
        let table = if recognition { &REC } else { &DET };
        let rescale = self.size() != [h, w];
        let xs: Vec<_> = if rescale {
            (0..w).map(|i| axis(i, self.width, w, true)).collect()
        } else {
            Vec::new()
        };
        let (first, rest) = dst.split_at_mut(rows * cols);
        let (green, last) = rest.split_at_mut(rows * cols);
        let (channel0, channel2) = if self.rgb {
            (last, first)
        } else {
            (first, last)
        };
        for i in 0..h {
            let mut rows = [&mut *channel0, &mut *green, &mut *channel2]
                .map(|p| &mut p[i * cols..(i + 1) * cols]);
            if rescale {
                let y = axis(i, self.height, h, false);
                let (a, b) = (self.row(y.lo), self.row(y.hi));
                for (j, x) in xs.iter().enumerate() {
                    let (al, ar, bl, br) = (a[x.lo], a[x.hi], b[x.lo], b[x.hi]);
                    for c in 0..3 {
                        let top = blend(al[c], ar[c], x.weight);
                        let bot = blend(bl[c], br[c], x.weight);
                        let v =
                            (((top * (2048 - y.weight)) >> 16) + ((bot * y.weight) >> 16) + 2) >> 2;
                        rows[c][j] = table[v as usize];
                    }
                }
            } else {
                for (j, p) in self.row(i).iter().enumerate() {
                    for c in 0..3 {
                        rows[c][j] = table[p[c] as usize];
                    }
                }
            }
            for row in &mut rows {
                let pad = if recognition { 0. } else { row[w - 1] };
                row[w..].fill(pad);
            }
        }
        for plane in [channel0, green, channel2] {
            let end = h * cols;
            for i in h..rows {
                plane.copy_within(end - cols..end, i * cols);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn channels_crop_stride_and_padding() {
        let data = [1, 2, 3, 4, 5, 6, 17, 7, 8, 9, 10, 11, 12];
        let img = Image::new(&data, 2, 2, 7, true).unwrap();
        let mut out = [0.; 27];
        img.pixels([2, 2], [3, 3], false, &mut out).unwrap();
        assert_eq!(out[..9], [3, 6, 6, 9, 12, 12, 9, 12, 12].map(|i| DET[i]));
        assert_eq!(out[18], DET[1]);
        let mut crop = [1.; 12];
        img.crop([1, 0, 2, 2])
            .pixels([2, 1], [2, 2], true, &mut crop)
            .unwrap();
        assert_eq!(crop[..4], [REC[6], 0., REC[12], 0.]);
        assert_eq!(
            img.pixels([2, 2], [3, 3], true, &mut crop),
            Err(Error::Image)
        );
    }
    #[test]
    fn asymmetric_edges() {
        assert_eq!(axis(0, 1, 2, true).weight, 0);
        assert_eq!(axis(0, 1, 2, false).weight, 1536);
        let mut out = [0.; 12];
        Image::new(&[0, 127, 255], 1, 1, 3, false)
            .unwrap()
            .pixels([2, 2], [2, 2], false, &mut out)
            .unwrap();
        assert_eq!(&out[..4], &[-1.; 4]);
        assert_eq!(&out[8..], &[1.; 4]);
    }
}
