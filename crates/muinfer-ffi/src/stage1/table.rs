//! Table's 150x150 encoder and decoder share the layout spatial kernels.
//! Its direct filters start at the bias. Winograd applies bias after the
//! inverse transform. Both apply PReLU before any subsequent batch norm.
use super::{pool, resize, simd, transform_weights, Affine, Destination, Kind, Workers};
use crate::{
    stage2::{
        dense::{Act::Linear, Matrix},
        graph::{gelu, norm},
    },
    table::Weights,
};

const SIDE: usize = 150;
const PLANE: usize = SIDE * SIDE;

#[derive(Default)]
pub(crate) struct Image {
    filters: Vec<Vec<f32>>,
}

fn normalize(workers: &Workers, w: Weights, id: usize, data: &mut [f32]) {
    let plane = data.len() / 64;
    workers.split(data, plane, data.len(), |start, part| {
        for (r, row) in part.chunks_exact_mut(plane).enumerate() {
            let i = start / plane + r;
            let scale = w[id][i] / (w[id + 3][i] + 1e-5).sqrt();
            let bias = w[id + 1][i] - w[id + 2][i] * scale;
            // SAFETY: all image operations run under the session CPU guard.
            unsafe {
                simd::normalize(row, scale, bias);
            }
        }
    });
}

struct Conv<'a> {
    w: Weights<'a>,
    workers: &'a Workers,
    filters: &'a mut [Vec<f32>],
    mode: u32,
}
impl Conv<'_> {
    fn run(&mut self, index: usize, side: usize, src: &[f32], dst: &mut [f32]) {
        let id = 114 + 2 * index;
        let slope = self.w[if index < 12 {
            162 + index
        } else {
            178 + index - 12
        }][0];
        let bias = std::array::from_fn(|i| self.w[id + 1][i]);
        let kind = Kind::select(false, self.mode >= 2, side, src.len() / (side * side));
        let direct = kind == Kind::Direct;
        let post = Affine {
            initial: direct.then_some(bias),
            scale: [1.; 64],
            bias: if direct { [0.; 64] } else { bias },
            slope,
        };
        let weights = if direct {
            &self.w[id]
        } else {
            let cached = &mut self.filters[index];
            if cached.is_empty() {
                *cached = transform_weights(&self.w[id], kind);
            }
            &cached[..]
        };
        simd::conv(
            self.workers,
            src,
            side,
            weights,
            kind,
            Some(&post),
            Destination::initialized(dst),
        );
    }
}

// Four 16-wide heads over a fixed 4x4 map. The Table pack stores matrices
// in [in,out] order and scales the completed QK product by 1/4.
fn bottleneck(w: Weights, x: &mut [f32], trace: &mut impl FnMut(usize, &[f32])) {
    let mut t = [0.; 16 * 64];
    let mut tmp = t;
    for (i, v) in t.iter_mut().enumerate() {
        *v = x[(i % 64) * 16 + i / 64];
    }
    let project = |id: usize, b: usize, src: &[f32], dst: &mut [f32]| {
        Matrix::pack(&w[id], Some(&w[b]), dst.len() / 16, false, true).apply(src, dst, Linear);
    };
    let normalize = |id: usize, x: &[f32], y: &mut [f32]| {
        for (a, b) in x
            .as_chunks::<64>()
            .0
            .iter()
            .zip(y.as_chunks_mut::<64>().0.iter_mut())
        {
            norm(w, id, a, b);
        }
    };
    normalize(14, &t, &mut tmp);
    let mut qkv = [0.; 16 * 192];
    project(174, 16, &tmp, &mut qkv);
    trace(390, &qkv);
    let mut values = [0.; 16 * 64];
    for h in 0..4 {
        for i in 0..16 {
            let mut scores = [0f32; 16];
            let mut peak = f32::MIN;
            for (j, s) in scores.iter_mut().enumerate() {
                for k in h * 16..h * 16 + 16 {
                    *s = qkv[i * 192 + k].mul_add(qkv[j * 192 + 64 + k], *s);
                }
                *s *= 0.25;
                peak = peak.max(*s);
            }
            let mut sum = 0.;
            for v in &mut scores {
                *v = (*v - peak).exp();
                sum += *v;
            }
            for (j, v) in scores.iter().enumerate() {
                for k in h * 16..h * 16 + 16 {
                    let out = &mut values[i * 64 + k];
                    *out = (*v / sum).mul_add(qkv[j * 192 + 128 + k], *out);
                }
            }
        }
    }
    project(175, 17, &values, &mut tmp);
    for (i, v) in t.iter_mut().enumerate() {
        *v += w[12][i % 64] * tmp[i];
    }
    trace(417, &t);
    normalize(18, &t, &mut tmp);
    let mut hidden = [0.; 16 * 128];
    project(176, 20, &tmp, &mut hidden);
    gelu(&mut hidden);
    project(177, 21, &hidden, &mut tmp);
    for (i, v) in t.iter().enumerate() {
        x[(i % 64) * 16 + i / 64] = *v + w[13][i % 64] * tmp[i];
    }
    trace(431, x);
}

impl Image {
    const FULL: usize = 64 * PLANE;
    pub(crate) const SCRATCH: usize = 3 * Self::FULL;

    pub(crate) fn execute<'a>(
        &mut self,
        workers: &Workers,
        w: Weights,
        mode: u32,
        x: &[f32],
        scratch: &'a mut [f32],
        trace: &mut impl FnMut(usize, &[f32]),
    ) -> (&'a [f32], &'a [f32]) {
        self.filters.resize_with(24, Vec::new);
        let mut conv = Conv {
            workers,
            w,
            filters: &mut self.filters,
            mode,
        };
        // Keep the full-size skip in the second half of the final concat.
        // Its first half doubles as the pooled input at every smaller scale.
        let (mid, joined) = scratch[..Self::SCRATCH].split_at_mut(Self::FULL);
        let (image, skip) = joined.split_at_mut(Self::FULL);
        conv.run(0, SIDE, x, mid);
        conv.run(1, SIDE, mid, skip);
        trace(356, skip);
        pool(workers, skip, SIDE, &mut image[..Self::FULL / 4]);

        // The four smaller skips together fit in half a full feature map.
        // The two temporary maps never exceed the 75x75 level.
        let (hidden, rest) = mid.split_at_mut(Self::FULL / 4);
        let (decoded, skips) = rest.split_at_mut(Self::FULL / 4);
        let mut saved = 0;
        for level in 1..6 {
            let s = SIDE >> level;
            let len = 64 * s * s;
            conv.run(level * 2, s, &image[..len], &mut hidden[..len]);
            let output = if level < 5 {
                let slot = &mut skips[saved..][..len];
                saved += len;
                slot
            } else {
                &mut decoded[..len]
            };
            conv.run(level * 2 + 1, s, &hidden[..len], output);
            trace(356 + 5 * level, output);
            if level < 5 {
                pool(workers, output, s, &mut image[..64 * (s / 2) * (s / 2)]);
            }
        }
        let bottom = &mut decoded[..64 * 16];
        normalize(workers, w, 8, bottom);
        trace(382, bottom);
        bottleneck(w, bottom, trace);
        for level in 0..4 {
            let s = SIDE >> (4 - level);
            let len = 64 * s * s;
            resize(
                workers,
                &decoded[..64 * (s / 2) * (s / 2)],
                s,
                &mut image[..len],
            );
            saved -= len;
            image[len..2 * len].copy_from_slice(&skips[saved..][..len]);
            conv.run(12 + level * 2, s, &image[..2 * len], &mut hidden[..len]);
            conv.run(13 + level * 2, s, &hidden[..len], &mut decoded[..len]);
            trace(440 + 9 * level, &decoded[..len]);
        }
        resize(workers, decoded, SIDE, image);
        conv.run(20, SIDE, joined, mid);
        // All skip connections have been consumed. Reuse the last skip for
        // the nine score maps, and return both views only through pooling.
        let (decoded, spare) = joined.split_at_mut(Self::FULL);
        conv.run(21, SIDE, mid, decoded);
        trace(476, decoded);
        normalize(workers, w, 22, decoded);
        conv.run(22, SIDE, decoded, mid);
        conv.run(23, SIDE, mid, decoded);
        trace(481, decoded);
        let scores = &mut spare[..9 * PLANE];
        simd::project(
            workers,
            decoded,
            &w[26],
            &w[27],
            Destination::initialized(scores),
        );
        workers.split(scores, 256, 9 * PLANE * 10, |_, p| {
            for v in p {
                *v = 1. / (1. + (-*v).exp());
            }
        });
        trace(483, scores);
        (scores, decoded)
    }
}
