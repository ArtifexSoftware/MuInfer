//! ViGraph 0.2.4 horizontal DB detection and greedy CTC, in image coordinates.
//! No PDF, model loader, or backend-specific state.
#![forbid(unsafe_code)]

mod ctc;
mod pixels;
mod regions;

pub use ctc::ctc;
pub use regions::{regions, Component, MAX_REGIONS};

pub const CLASSES: usize = 3273;
const MAX_PIXELS: usize = 1 << 26;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Image,
    Dictionary,
    Kernel,
}

#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    stride: usize,
    rgb: bool,
}

impl<'a> Image<'a> {
    pub fn new(
        data: &'a [u8],
        width: usize,
        height: usize,
        stride: usize,
        rgb: bool,
    ) -> Result<Self, Error> {
        if width == 0
            || height == 0
            || width.saturating_mul(height) > i32::MAX as usize
            || stride < width * 3
            || stride > isize::MAX as usize
            || (height - 1)
                .saturating_mul(stride)
                .saturating_add(width * 3)
                > data.len()
        {
            return Err(Error::Image);
        }
        Ok(Self {
            data,
            width,
            height,
            stride,
            rgb,
        })
    }

    pub fn size(self) -> [usize; 2] {
        [self.height, self.width]
    }

    fn crop(self, b: [usize; 4]) -> Self {
        let [x, y, right, bottom] = b;
        Self {
            data: &self.data[y * self.stride + 3 * x..],
            width: right - x,
            height: bottom - y,
            ..self
        }
    }

    fn geometry(self) -> Result<([usize; 2], [usize; 2], f64), Error> {
        let [h, w] = self.size().map(|i| i as f64);
        let mut scale = (2000. / h.max(w)).min(1.);
        let short = (h * scale).min(w * scale);
        if short < 736. {
            scale *= 736. / short;
        }
        let size = [h, w].map(|n| (n * scale).round_ties_even().max(1.) as usize);
        let padded = size.map(|n| n.next_multiple_of(32));
        if padded[0].saturating_mul(padded[1]) > MAX_PIXELS {
            return Err(Error::Image);
        }
        Ok((size, padded, scale))
    }
}

impl Component {
    fn project(&self, image: Image, scale: f64) -> Option<[usize; 4]> {
        let [x, y, w, h, _] = self.stats.map(f64::from);
        if w.min(h) < 3. || self.score < 0.5 {
            return None;
        }
        let d = w * h * 1.6 / (2. * (w + h));
        if ((x + w + d) - (x - d)).min((y + h + d) - (y - d)) < 5. {
            return None;
        }
        let clip = |n: f64, limit: usize| {
            (n.clamp(0., limit as f64 * scale) / scale).round_ties_even() as usize
        };
        let (l, t, r, b) = (
            clip(x - d, image.width),
            clip(y - d, image.height),
            clip(x + w + d, image.width),
            clip(y + h + d, image.height),
        );
        (l < r && t < b).then_some([l, t, r, b])
    }
}

/// Implementations use call-local scratch. Model buffers are immutable.
pub trait Backend {
    fn infer(
        &self,
        recognition: bool,
        batch: usize,
        size: [usize; 2],
        data: &[f32],
    ) -> Result<Vec<f32>, Error>;
}

#[derive(Debug)]
pub struct Line {
    pub bounds: [usize; 4],
    pub text: String,
    pub det_score: f64,
    pub rec_score: f32,
}

pub struct Dictionary(Vec<String>);

impl Dictionary {
    /// UTF-8 recognition metadata, excluding the implicit blank and final space.
    pub fn new(chars: &str) -> Result<Self, Error> {
        let mut tokens = vec![String::new()];
        for token in chars.trim_end_matches('\n').split('\n') {
            if token.is_empty() || token.contains('\0') || tokens.len() >= CLASSES - 1 {
                return Err(Error::Dictionary);
            }
            tokens.push(token.to_owned());
        }
        tokens.push(" ".into());
        if tokens.len() != CLASSES {
            return Err(Error::Dictionary);
        }
        Ok(Self(tokens))
    }

    pub fn lines(&self, backend: &impl Backend, image: Image) -> Result<Vec<Line>, Error> {
        let (size, padded, scale) = image.geometry()?;
        let regions = {
            let mut x = vec![0.; 3 * padded[0] * padded[1]];
            image.pixels(size, padded, false, &mut x)?;
            let prob = backend.infer(false, 1, padded, &x)?;
            drop(x);
            regions(padded, &prob)?
        };
        let mut lines = Vec::new();
        let mut order = Vec::new();
        for region in regions.into_iter().skip(1) {
            if let Some(bounds) = region.project(image, scale) {
                let [x, y, r, b] = bounds;
                let width = (48 * (r - x)).div_ceil(b - y).min(1280);
                order.push((width, lines.len()));
                lines.push(Line {
                    bounds,
                    text: String::new(),
                    det_score: region.score,
                    rec_score: 0.,
                });
            }
        }
        order.sort_unstable();
        for ids in order.chunks(6) {
            let w = ids.last().unwrap().0.next_multiple_of(8).max(16);
            let shape = [48, w];
            let mut batch = vec![0.; ids.len() * 3 * 48 * w];
            for (&(width, i), row) in ids.iter().zip(batch.chunks_exact_mut(3 * 48 * w)) {
                image
                    .crop(lines[i].bounds)
                    .pixels([48, width], shape, true, row)?;
            }
            let probs = backend.infer(true, ids.len(), shape, &batch)?;
            let step = w / 8 * CLASSES;
            if probs.len() != ids.len() * step {
                return Err(Error::Kernel);
            }
            for (&(_, i), p) in ids.iter().zip(probs.chunks_exact(step)) {
                let mut scores = Vec::new();
                for (id, score) in ctc(p)? {
                    lines[i].text.push_str(self.0.get(id).ok_or(Error::Kernel)?);
                    scores.push(score);
                }
                if !scores.is_empty() {
                    lines[i].rec_score = sum(&scores) / scores.len() as f32;
                }
            }
        }
        lines.retain(|line| line.rec_score >= 0.);
        lines.sort_by_key(|line| (line.bounds[1], line.bounds[0]));
        Ok(lines)
    }
}

// Match the FP32 pairwise reduction used by NumPy mean, including the tail.
fn sum(x: &[f32]) -> f32 {
    match x.len() {
        0..=7 => x.iter().fold(-0., |a, &b| a + b),
        8..=128 => {
            let (rows, tail) = x.as_chunks::<8>();
            let mut a = rows[0];
            for row in &rows[1..] {
                for (acc, &v) in a.iter_mut().zip(row) {
                    *acc += v;
                }
            }
            let total = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
            tail.iter().fold(total, |acc, &v| acc + v)
        }
        n => {
            let m = n / 16 * 8;
            sum(&x[..m]) + sum(&x[m..])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_and_stride() {
        let data = vec![0; 3 * 1001 * 736];
        let img = Image::new(&data, 1001, 736, 3003, true).unwrap();
        assert_eq!(img.geometry().unwrap(), ([736, 1001], [736, 1024], 1.));
        assert!(Image::new(&data, 2, 2, usize::MAX, false).is_err());
        assert!(Image::new(&data, 2, 2, 5, false).is_err());
        assert!(Image::new(&data[..11], 2, 2, 6, false).is_err());
        assert!(Image::new(&data, 1000, 1, 3000, false)
            .unwrap()
            .geometry()
            .is_err());
        assert!(Image::new(&data, 2000, 1000, 6000, false).is_err());
    }
    #[test]
    fn alphabet_and_scores() {
        assert!(Dictionary::new("a\nb").is_err());
        assert!(Dictionary::new(&"한\n".repeat(3271)).is_ok());
        assert!(Dictionary::new(&"a\n\n".repeat(3271)).is_err());
        assert_eq!(sum(&[0.5; 160]), 80.);
        assert_eq!(sum(&[0.25; 17]), 4.25);
    }
}
