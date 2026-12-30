//! Table encoders, two all-node attention blocks and three output heads.
//! Stream the wide per-edge intermediates through a worker-local tile.
use super::{attention, plans, Result, Weights, Workers};
use crate::{
    stage1::table::Image,
    stage2::{
        attention::Attention,
        dense::{classify, Act::*, Matrix},
        graph::{bounds, box_features, gelu, norm, resize, tiles},
    },
};
use std::ops::Index;
const D: usize = 96;
const BLOCK: usize = 24;
type Input<'a> = [&'a [f32]; 7];

struct Layers {
    matrices: Vec<Option<Matrix>>,
    alpha: [f32; 320],
    beta: [f32; 320],
}
impl Index<usize> for Layers {
    type Output = Matrix;
    fn index(&self, id: usize) -> &Matrix {
        self.matrices[id].as_ref().unwrap()
    }
}

impl Layers {
    fn new(w: Weights) -> Self {
        let mut matrices: Vec<_> = (0..194).map(|_| None).collect();
        for (id, width) in [
            (28, 64),
            (32, 64),
            (36, 64),
            (38, 64),
            (44, 32),
            (46, 32),
            (52, 32),
            (54, 32),
            (62, D),
            (66, 192),
            (68, D),
            (74, 192),
            (76, D),
            (78, D),
            (80, 192),
            (82, D),
            (88, 192),
            (90, D),
            (92, D),
            (94, 192),
            (96, D),
            (100, 128),
            (108, 128),
            (110, 128),
            (190, D),
            (191, D),
            (192, D),
            (193, D),
        ] {
            matrices[id] = Some(Matrix::pack(
                &w[id],
                (id < 190).then(|| &w[id + 1]),
                width,
                false,
                true,
            ));
        }
        let alpha = std::array::from_fn(|i| w[104][i] / (w[107][i] + 1e-5).sqrt());
        let beta = std::array::from_fn(|i| w[105][i] - w[106][i] * alpha[i]);
        Self {
            matrices,
            alpha,
            beta,
        }
    }

    fn encode(
        &self,
        w: Weights,
        x: &Input,
        area: [f32; 4],
        visual: &[f32],
        start: usize,
        state: &mut [f32],
    ) {
        let rows = state.len() / D;
        let mut joined = [0.; BLOCK * 160];
        let mut a = [0.; BLOCK * 96];
        let mut b = [0.; BLOCK * 96];
        self[28].apply(visual, &mut a[..rows * 64], Linear);
        for r in 0..rows {
            norm(w, 30, &a[r * 64..][..64], &mut b[r * 64..][..64]);
        }
        for v in &mut b[..rows * 64] {
            *v = v.max(0.);
        }
        self[32].apply(&b[..rows * 64], &mut a[..rows * 64], Linear);
        let mut other = [0.; BLOCK * 96];
        for r in 0..rows {
            norm(w, 58, &a[r * 64..][..64], &mut joined[r * 160..][..64]);
            let i = start + r;
            let mut geo = [0.; 84];
            geo[..8].copy_from_slice(&box_features(x[1].as_chunks::<4>().0[i], area));
            geo[8..12].copy_from_slice(&x[4][i * 4..][..4]);
            geo[12..].copy_from_slice(&x[5][i * 72..][..72]);
            norm(w, 34, &geo, &mut b[r * 84..][..84]);
        }
        self[36].apply(&b[..rows * 84], &mut a[..rows * 64], Relu);
        self[38].apply(&a[..rows * 64], &mut b[..rows * 64], Linear);
        for r in 0..rows {
            norm(w, 40, &b[r * 64..][..64], &mut other[r * 96..][..64]);
            norm(
                w,
                42,
                &x[3][(start + r) * 42..][..42],
                &mut a[r * 42..][..42],
            );
        }
        self[44].apply(&a[..rows * 42], &mut b[..rows * 32], Relu);
        self[46].apply(&b[..rows * 32], &mut a[..rows * 32], Linear);
        for r in 0..rows {
            norm(w, 48, &a[r * 32..][..32], &mut other[r * 96 + 64..][..32]);
            norm(
                w,
                60,
                &other[r * 96..][..96],
                &mut joined[r * 160 + 64..][..96],
            );
        }
        self[62].apply(&joined[..rows * 160], state, Linear);
        self.residual(w, [64, 66, 68], state);
    }
    fn residual(&self, w: Weights, [pre, up, down]: [usize; 3], state: &mut [f32]) {
        let mut tmp = [0.; BLOCK * D];
        let mut hidden = [0.; BLOCK * 192];
        let tmp = &mut tmp[..state.len()];
        let hidden = &mut hidden[..2 * state.len()];
        for (a, b) in state
            .as_chunks::<D>()
            .0
            .iter()
            .zip(tmp.as_chunks_mut::<D>().0.iter_mut())
        {
            norm(w, pre, a, b);
        }
        self[up].apply(tmp, hidden, Linear);
        gelu(hidden);
        self[down].apply(hidden, tmp, Linear);
        for (a, b) in state.iter_mut().zip(tmp) {
            *a += *b;
        }
    }
    fn values(&self, id: usize, offset: usize, src: &[f32], dst: &mut [f32]) {
        let mut pair = [0.; BLOCK * 192];
        let mut hidden = [0.; BLOCK * 192];
        for (x, row) in src
            .as_chunks::<D>()
            .0
            .iter()
            .zip(pair.as_chunks_mut::<192>().0.iter_mut())
        {
            row[offset..offset + D].copy_from_slice(x);
        }
        let h = &mut hidden[..src.len() * 2];
        self[id].apply(&pair[..h.len()], h, Linear);
        gelu(h);
        self[id + 2].apply(h, dst, Linear);
    }
    fn nodes(&self, w: Weights, state: &[f32], dst: &mut [f32]) {
        let mut a = [0.; BLOCK * D];
        let mut b = [0.; BLOCK * 128];
        for (x, row) in state
            .as_chunks::<D>()
            .0
            .iter()
            .zip(a.as_chunks_mut::<D>().0.iter_mut())
        {
            norm(w, 98, x, row);
        }
        let b = &mut b[..state.len() / D * 128];
        self[100].apply(&a[..state.len()], b, Leaky);
        for (x, row) in b
            .as_chunks::<128>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<36>().0.iter_mut())
        {
            // SAFETY: session creation verified AVX2 and FMA.
            unsafe {
                classify::<36>(x, &w[102], &w[103], row);
            }
        }
    }
    fn edges(&self, w: Weights, x: &Input, state: &[f32], start: usize, dst: &mut [f32]) {
        let count = dst.len() / 4;
        let mut joined = [0.; BLOCK * 320];
        let mut a = [0.; BLOCK * 128];
        let mut b = [0.; BLOCK * 128];
        for r in 0..count {
            norm(
                w,
                50,
                &x[6][(start + r) * 14..][..14],
                &mut a[r * 14..][..14],
            );
        }
        self[52].apply(&a[..count * 14], &mut b[..count * 32], Relu);
        self[54].apply(&b[..count * 32], &mut a[..count * 32], Linear);
        let edges = x[2].len() / 2;
        for (r, row) in joined
            .as_chunks_mut::<320>()
            .0
            .iter_mut()
            .take(count)
            .enumerate()
        {
            let i = start + r;
            let src = &state[x[2][i] as usize * D..][..D];
            let dest = &state[x[2][i + edges] as usize * D..][..D];
            row[..D].copy_from_slice(src);
            row[D..2 * D].copy_from_slice(dest);
            for j in 0..D {
                row[192 + j] = (src[j] - dest[j]).abs();
            }
            norm(w, 56, &a[r * 32..][..32], &mut row[288..]);
            for (j, v) in row.iter_mut().enumerate() {
                *v = *v * self.alpha[j] + self.beta[j];
            }
        }
        let a = &mut a[..count * 128];
        let b = &mut b[..count * 128];
        self[108].apply(&joined[..count * 320], a, Leaky);
        self[110].apply(a, b, Leaky);
        for (x, row) in b
            .as_chunks::<128>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            // SAFETY: AVX2/FMA precondition checked by the session.
            unsafe {
                classify::<4>(x, &w[112], &w[113], row);
            }
        }
    }
}

fn sample(w: Weights, bbox: [f32; 4], maps: (&[f32], &[f32]), out: &mut [f32]) {
    let [l, t, r, b] = bbox.map(|v| v / 149. * 2. - 1.);
    let [mx, my] = plans::GRID;
    let axis = |v: f32| {
        let p = ((v + 1.) * 0.5 * 149.).clamp(0., 149.);
        let lo = p as usize;
        (lo, (lo + 1).min(149), p - lo as f32)
    };
    let grid: [_; 16] = std::array::from_fn(|i| {
        (
            axis(l + (r - l) * w.0[mx + i]),
            axis(t + (b - t) * w.0[my + i]),
        )
    });
    let planes = maps
        .0
        .as_chunks::<22500>()
        .0
        .iter()
        .chain(maps.1.as_chunks::<22500>().0.iter());
    for (plane, v) in planes.zip(out) {
        let mut sum = 0.;
        for &((a, b, u), (y, z, t)) in &grid {
            let line = |i: usize| (1. - u) * plane[i * 150 + a] + u * plane[i * 150 + b];
            sum += (1. - t) * line(y) + t * line(z);
        }
        *v = sum / 16.;
    }
}
#[derive(Default)]
pub(super) struct State {
    image: Image,
    layers: Option<Layers>,
    scratch: Vec<f32>,
    pub outputs: [Vec<f32>; 3],
}

impl State {
    pub(super) fn execute(
        &mut self,
        workers: &Workers,
        w: Weights,
        mode: u32,
        x: &Input,
        mut trace: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let n = x[1].len() / 4;
        let edges = x[2].len() / 2;
        let Self {
            image,
            layers,
            scratch,
            outputs,
        } = self;
        let layers = layers.get_or_insert_with(|| Layers::new(w));
        // The pooled visual features survive the image pass. The rest of
        // the image storage becomes projections and attention outputs.
        let size = n * D;
        let needed = size + Image::SCRATCH.max(7 * size);
        if scratch.len() < needed {
            resize(scratch, needed)?;
        }
        let (normalized, arena) = scratch.split_at_mut(size);
        let maps = image.execute(workers, w, mode, x[0], arena, &mut trace);
        let pooled = &mut normalized[..n * 73];
        tiles::<73>(workers, pooled, |start, part| {
            for (i, out) in part.as_chunks_mut::<73>().0.iter_mut().enumerate() {
                sample(w, x[1].as_chunks::<4>().0[start + i], maps, out);
            }
        });
        trace(531, pooled);
        let (features, rest) = arena.split_at_mut(size);
        let (q, rest) = rest.split_at_mut(size);
        let (k, rest) = rest.split_at_mut(size);
        let (local, rest) = rest.split_at_mut(size);
        let (value, rest) = rest.split_at_mut(size);
        let mixed = &mut rest[..2 * size];
        let area = bounds(x[1]);
        tiles::<D>(workers, features, |start, out| {
            layers.encode(
                w,
                x,
                area,
                &pooled[start * 73..][..out.len() / D * 73],
                start,
                out,
            )
        });
        trace(599, features);
        for block in 0..2 {
            let base = 70 + block * 14;
            tiles::<D>(workers, normalized, |start, out| {
                for (a, b) in features[start * D..]
                    .as_chunks::<D>()
                    .0
                    .iter()
                    .zip(out.as_chunks_mut::<D>().0.iter_mut())
                {
                    norm(w, base, a, b);
                }
            });
            for (id, dst) in [(190, &mut *q), (191, &mut *k)] {
                tiles::<D>(workers, dst, |start, out| {
                    layers[id + block * 2].apply(&normalized[start * D..][..out.len()], out, Linear)
                });
            }
            for (offset, dst) in [(0, &mut *local), (D, &mut *value)] {
                tiles::<D>(workers, dst, |start, out| {
                    layers.values(base + 4, offset, &normalized[start * D..][..out.len()], out)
                });
            }
            let attn = Attention {
                q,
                k,
                value,
                local,
                scale: w.0[plans::SCALE[block]],
            };
            if mode == 3 && n >= 16 {
                attention::stream(&attn, workers, mixed);
            } else {
                attn.run(workers, None, mixed);
            }
            trace(645 + block * 57, mixed);
            tiles::<D>(workers, features, |start, out| {
                let mut tmp = [0.; BLOCK * D];
                let tmp = &mut tmp[..out.len()];
                layers[base + 8].apply(&mixed[start * 192..][..out.len() * 2], tmp, Linear);
                for (v, t) in out.iter_mut().zip(tmp) {
                    *v += *t;
                }
                layers.residual(w, [base + 2, base + 10, base + 12], out);
            });
            trace(656 + block * 57, features);
        }
        let [logits, spans, flags] = outputs;
        resize(logits, edges * 4)?;
        resize(spans, n * 32)?;
        resize(flags, n * 4)?;
        let nodes = &mut normalized[..n * 36];
        tiles::<36>(workers, nodes, |start, out| {
            layers.nodes(w, &features[start * D..][..out.len() / 36 * D], out)
        });
        for ((row, span), flag) in nodes
            .as_chunks::<36>()
            .0
            .iter()
            .zip(spans.as_chunks_mut::<32>().0.iter_mut())
            .zip(flags.as_chunks_mut::<4>().0.iter_mut())
        {
            span.copy_from_slice(&row[..32]);
            flag.copy_from_slice(&row[32..]);
        }
        trace(720, spans);
        trace(721, flags);
        tiles::<4>(workers, logits, |start, out| {
            layers.edges(w, x, features, start, out)
        });
        trace(729, logits);
        Ok(())
    }
}
