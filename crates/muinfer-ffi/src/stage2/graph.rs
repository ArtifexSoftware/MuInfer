//! Fused node encoder, attention residuals and node/edge classification.
//! Each worker keeps only a small tile of the wide intermediate matrices.
use super::{
    attention::Attention,
    dense::{self, Act::*, Matrix},
    plans, pool, Error, Network, Result, Weights, Workers,
};
use std::ops::Index;

const BLOCK: usize = 24;
const D: usize = 96;
type Features<'a> = [&'a [f32]; 14];

pub(crate) fn gelu(x: &mut [f32]) {
    for v in x {
        *v = (*v * (crate::erf(*v / std::f32::consts::SQRT_2) + 1.)) * 0.5;
    }
}

struct BatchNorm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}
impl BatchNorm {
    fn new(w: Weights, id: usize, width: usize) -> Self {
        let scale: Vec<_> = (0..width)
            .map(|j| w[id][j] / (w[id + 3][j] + 1e-5).sqrt())
            .collect();
        let bias = (0..width)
            .map(|j| w[id + 1][j] - w[id + 2][j] * scale[j])
            .collect();
        Self { scale, bias }
    }
    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.bias.len()) {
            for ((v, a), b) in row.iter_mut().zip(&self.scale).zip(&self.bias) {
                *v = *v * a + b;
            }
        }
    }
}

pub(crate) fn norm(w: impl Index<usize, Output = [f32]>, id: usize, src: &[f32], dst: &mut [f32]) {
    let d = src.len() as f64;
    let mut sum = 0.;
    let mut sq = 0.;
    for &v in src {
        let v = f64::from(v);
        sum += v;
        sq += v * v;
    }
    let mu = sum / d;
    let inv = (1. / (sq / d - mu * mu + 1e-5).sqrt()) as f32;
    for (((out, &v), a), b) in dst.iter_mut().zip(src).zip(&w[id]).zip(&w[id + 1]) {
        *out = (v - mu as f32) * inv * a + b;
    }
}

pub(crate) fn bounds(boxes: &[f32]) -> [f32; 4] {
    let (mut x, mut y, mut right, mut bottom) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &[l, t, r, b] in boxes.as_chunks::<4>().0 {
        x = x.min(l);
        y = y.min(t);
        right = right.max(r);
        bottom = bottom.max(b);
    }
    [x, y, (right - x).max(1.), (bottom - y).max(1.)]
}

pub(crate) fn box_features([l, t, r, b]: [f32; 4], [x, y, w, h]: [f32; 4]) -> [f32; 8] {
    let (a, b0, c, d) = ((l - x) / w, (t - y) / h, (r - x) / w, (b - y) / h);
    [
        a,
        b0,
        c,
        d,
        (a + c) * 0.5,
        (b0 + d) * 0.5,
        (c - a).max(0.),
        (d - b0).max(0.),
    ]
}

fn relation(a: &[f32], b: &[f32], out: &mut [f32]) {
    let extent = |l: f32, r: f32| (r - l).max(1e-6);
    let union = [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ];
    for ((src, dst), part) in [(a, b), (a, &union[..]), (b, &union[..])]
        .into_iter()
        .zip(out.as_chunks_mut::<6>().0)
    {
        for j in 0..2 {
            let u = extent(src[j], src[2 + j]);
            let v = extent(dst[j], dst[2 + j]);
            part[j] = (src[j] - dst[j]) / u;
            part[2 + j] = (dst[j] - src[j]) / v;
            part[4 + j] = (u / v).ln();
        }
    }
    // The ONNX nan_to_num sequence leaves large finite values untouched.
    for v in out {
        if v.is_nan() {
            *v = 0.;
        } else if v.is_infinite() {
            *v = 100_000f32.copysign(*v);
        }
    }
}

// IDs follow the checked-in medium graph, including the shared pair of
// projections 74/76 for the local and neighbor value branches.
struct Layers {
    matrices: Vec<Option<Matrix>>,
    norms: Vec<Option<BatchNorm>>,
}
impl Index<usize> for Layers {
    type Output = Matrix;
    fn index(&self, id: usize) -> &Matrix {
        self.matrices[id].as_ref().unwrap()
    }
}

impl Layers {
    fn new(w: Weights, optimized: bool) -> Self {
        let mut matrices: Vec<_> = (0..=100).map(|_| None).collect();
        for (id, n) in [
            (14, 128),
            (18, 128),
            (24, 64),
            (26, 64),
            (36, 32),
            (38, 32),
            (48, 32),
            (50, 32),
            (60, D),
            (64, 192),
            (66, D),
            (72, D),
            (73, D),
            (74, 192),
            (76, D),
            (78, D),
            (80, 192),
            (82, D),
            (88, 256),
            (90, 256),
            (98, 256),
            (100, 256),
        ] {
            matrices[id] = Some(Matrix::new(w, id, n, optimized));
        }
        let mut norms: Vec<_> = (0..=94).map(|_| None).collect();
        for (id, n) in [
            (20, 84),
            (28, 64),
            (32, 42),
            (40, 32),
            (44, 18),
            (52, 32),
            (84, D),
            (94, 224),
        ] {
            norms[id] = Some(BatchNorm::new(w, id, n));
        }
        Self { matrices, norms }
    }
    fn batch(&self, id: usize, values: &mut [f32]) {
        self.norms[id].as_ref().unwrap().apply(values);
    }

    fn encode(&self, input: &Input, start: usize, out: &mut [f32]) {
        let rows = out.len() / D;
        let w = input.w;
        let x = input.tensors;
        let mut features = [0.; BLOCK * 396];
        let mut tmp = [0.; BLOCK * 224];
        let mut joined = [0.; BLOCK * 224];
        let mut geo = [0.; BLOCK * 84];
        let mut text = [0.; BLOCK * 42];
        for r in 0..rows {
            let i = start + r;
            let bbox = x[1].as_chunks::<4>().0[i];
            let coords = bbox.map(|v| v / (input.side - 1) as f32 * 2. - 1.);
            let visual = &mut features[r * 396..][..396];
            // SAFETY: sessions require AVX2 and FMA. The plan checks all
            // six pyramid shapes and the 12-channel probability map.
            unsafe {
                pool::sample(x[0], input.side, coords, input.mesh, &mut visual[..12]);
                for j in 0..6 {
                    pool::sample(
                        x[j + 5],
                        input.side >> (5 - j),
                        coords,
                        input.mesh,
                        &mut visual[12 + 64 * j..][..64],
                    );
                }
            }
            let geom = &mut geo[r * 84..][..84];
            geom[..8].copy_from_slice(&box_features(bbox, input.bounds));
            geom[8..12].copy_from_slice(&x[11][i * 4..][..4]);
            geom[12..].copy_from_slice(&x[12][i * 72..][..72]);
            text[r * 42..][..42].copy_from_slice(&x[4][i * 42..][..42]);
        }
        let mut visual = [0.; BLOCK * 128];
        self[14].apply(&features[..rows * 396], &mut tmp[..rows * 128], Linear);
        for i in 0..rows {
            let dst = &mut visual[i * 128..][..128];
            norm(w, 16, &tmp[i * 128..][..128], dst);
            for v in dst {
                *v = v.max(0.);
            }
        }
        self[18].apply(&visual[..rows * 128], &mut tmp[..rows * 128], Linear);
        for i in 0..rows {
            norm(w, 56, &tmp[i * 128..][..128], &mut joined[i * 224..][..128]);
        }

        let geo = &mut geo[..rows * 84];
        self.batch(20, geo);
        self[24].apply(geo, &mut tmp[..rows * 64], Relu);
        let geom = &mut geo[..rows * 64];
        self[26].apply(&tmp[..rows * 64], geom, Linear);
        self.batch(28, geom);
        let text = &mut text[..rows * 42];
        self.batch(32, text);
        self[36].apply(text, &mut tmp[..rows * 32], Relu);
        let words = &mut text[..rows * 32];
        self[38].apply(&tmp[..rows * 32], words, Linear);
        self.batch(40, words);
        for i in 0..rows {
            let mut row = [0.; D];
            row[..64].copy_from_slice(&geom[i * 64..][..64]);
            row[64..].copy_from_slice(&words[i * 32..][..32]);
            norm(w, 58, &row, &mut joined[i * 224 + 128..][..D]);
        }

        self[60].apply(&joined[..rows * 224], out, Linear);
        self.residual(w, [62, 64, 66], out, &mut tmp, &mut joined);
    }

    fn residual(
        &self,
        w: Weights,
        [id, expand, project]: [usize; 3],
        state: &mut [f32],
        tmp: &mut [f32],
        hidden: &mut [f32],
    ) {
        let tmp = &mut tmp[..state.len()];
        let hidden = &mut hidden[..2 * state.len()];
        for (row, dst) in state
            .as_chunks::<D>()
            .0
            .iter()
            .zip(tmp.as_chunks_mut::<D>().0)
        {
            norm(w, id, row, dst);
        }
        self[expand].apply(tmp, hidden, Linear);
        gelu(hidden);
        self[project].apply(hidden, tmp, Linear);
        for (v, b) in state.iter_mut().zip(tmp) {
            *v += *b;
        }
    }

    fn values(&self, normalized: &[f32], dst: &mut [f32], offset: usize) {
        let mut x = [0.; BLOCK * 192];
        let mut hidden = [0.; BLOCK * 192];
        for (a, b) in normalized
            .as_chunks::<D>()
            .0
            .iter()
            .zip(x.as_chunks_mut::<192>().0)
        {
            b[offset..offset + D].copy_from_slice(a);
        }
        let hidden = &mut hidden[..2 * dst.len()];
        self[74].apply(&x[..hidden.len()], hidden, Linear);
        gelu(hidden);
        self[76].apply(hidden, dst, Linear);
    }

    fn finish_nodes(&self, w: Weights, attn: &[f32], state: &mut [f32]) {
        let mut tmp = [0.; BLOCK * D];
        let mut hidden = [0.; BLOCK * 192];
        self[78].apply(attn, &mut tmp[..state.len()], Linear);
        for (v, b) in state.iter_mut().zip(&tmp) {
            *v += *b;
        }
        self.residual(w, [70, 80, 82], state, &mut tmp, &mut hidden);
    }

    fn node_head(&self, w: Weights, state: &[f32], dst: &mut [f32]) {
        let rows = state.len() / D;
        let mut tmp = [0.; BLOCK * 256];
        let mut hidden = [0.; BLOCK * 256];
        tmp[..state.len()].copy_from_slice(state);
        self.batch(84, &mut tmp[..state.len()]);
        let hidden = &mut hidden[..rows * 256];
        self[88].apply(&tmp[..state.len()], hidden, Leaky);
        self[90].apply(hidden, &mut tmp[..rows * 256], Leaky);
        for (x, out) in tmp
            .as_chunks::<256>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<11>().0)
        {
            unsafe {
                dense::classify::<11>(x, &w[92], &w[93], out);
            }
        }
    }

    fn edge_head(&self, input: &Input, state: &[f32], start: usize, dst: &mut [f32]) {
        let rows = dst.len() / 2;
        let w = input.w;
        let boxes = input.tensors[1].as_chunks::<4>().0;
        let ids = input.tensors[3];
        let edges = ids.len() / 2;
        let mut joined = [0.; BLOCK * 224];
        let mut a = [0.; BLOCK * 256];
        let mut b = [0.; BLOCK * 256];
        for r in 0..rows {
            let i = start + r;
            let from = ids[i] as usize;
            let to = ids[edges + i] as usize;
            relation(&boxes[from], &boxes[to], &mut a[r * 18..][..18]);
            let row = &mut joined[r * 224..][..224];
            row[..D].copy_from_slice(&state[from * D..][..D]);
            row[D..2 * D].copy_from_slice(&state[to * D..][..D]);
        }
        self.batch(44, &mut a[..rows * 18]);
        self[48].apply(&a[..rows * 18], &mut b[..rows * 32], Relu);
        self[50].apply(&b[..rows * 32], &mut a[..rows * 32], Linear);
        self.batch(52, &mut a[..rows * 32]);
        for r in 0..rows {
            joined[r * 224 + 192..][..32].copy_from_slice(&a[r * 32..][..32]);
        }
        let joined = &mut joined[..rows * 224];
        self.batch(94, joined);
        let (a, b) = (&mut a[..rows * 256], &mut b[..rows * 256]);
        self[98].apply(joined, a, Leaky);
        self[100].apply(a, b, Leaky);
        for (x, out) in b
            .as_chunks::<256>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<2>().0)
        {
            unsafe {
                dense::classify::<2>(x, &w[102], &w[103], out);
            }
        }
    }
}

struct Input<'a> {
    tensors: &'a Features<'a>,
    w: Weights<'a>,
    mesh: &'a [f32],
    side: usize,
    bounds: [f32; 4],
}

pub(crate) fn resize(v: &mut Vec<f32>, len: usize) -> Result<()> {
    if len > v.len() {
        v.try_reserve_exact(len - v.len())
            .map_err(|_| Error::Kernel)?;
    }
    v.resize(len, 0.);
    Ok(())
}

// Keep three-row products intact at worker boundaries. Inside each
// worker, fuse up to BLOCK rows to avoid allocating layer-sized outputs.
pub(crate) fn tiles<const WIDTH: usize>(
    pool: &Workers,
    out: &mut [f32],
    op: impl Fn(usize, &mut [f32]) + Sync,
) {
    let count = out.len() / WIDTH;
    pool.split(out, 3 * WIDTH, count * 30_000, |start, part| {
        for (i, dst) in part.chunks_mut(BLOCK * WIDTH).enumerate() {
            op(start / WIDTH + i * BLOCK, dst);
        }
    });
}

#[derive(Default)]
pub(super) struct State {
    layers: Option<Layers>,
    features: Vec<f32>,
    normalized: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    local: Vec<f32>,
    value: Vec<f32>,
    mixed: Vec<f32>,
    pub nodes: Vec<f32>,
    pub edges: Vec<f32>,
}

impl State {
    pub(super) fn execute(
        &mut self,
        net: &Network,
        data: &[f32],
        x: &Features,
        mut trace: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let sparse = net.sparse;
        let [base, mesh, scale] = if sparse {
            plans::SGC_LAYOUT
        } else {
            plans::MEDIUM_LAYOUT
        };
        let w = Weights(&data[base..]);
        let n = x[1].len() / 4;
        let edges = x[3].len() / 2;
        let input = Input {
            tensors: x,
            w,
            mesh: &data[mesh..][..7],
            side: if sparse { 200 } else { 250 },
            bounds: bounds(x[1]),
        };
        let State {
            layers,
            features,
            normalized,
            q,
            k,
            local,
            value,
            mixed,
            nodes,
            edges: logits,
        } = self;
        let layers = layers.get_or_insert_with(|| Layers::new(w, net.optimized));
        for buffer in [
            &mut *features,
            &mut *normalized,
            &mut *q,
            &mut *k,
            &mut *local,
            &mut *value,
        ] {
            resize(buffer, n * D)?;
        }
        resize(mixed, n * 192)?;
        resize(nodes, n * 11)?;
        resize(logits, edges * 2)?;
        let workers = &net.workers;
        tiles::<D>(workers, features, |start, dst| {
            layers.encode(&input, start, dst)
        });
        trace(if sparse { 982 } else { 946 }, features);
        tiles::<D>(workers, normalized, |start, dst| {
            for (src, out) in features[start * D..]
                .as_chunks::<D>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<D>().0)
            {
                norm(w, 68, src, out);
            }
        });
        trace(if sparse { 985 } else { 949 }, normalized);
        for (id, dst) in [(72, &mut *q), (73, &mut *k)] {
            tiles::<D>(workers, dst, |start, out| {
                layers[id].apply(&normalized[start * D..][..out.len()], out, Linear)
            });
        }
        for (offset, dst) in [(0, &mut *local), (D, &mut *value)] {
            tiles::<D>(workers, dst, |start, out| {
                layers.values(&normalized[start * D..][..out.len()], out, offset)
            });
        }
        // The C SGC plan projects the value pair before Q and K.
        if sparse {
            trace(995, local);
            trace(1003, value);
            trace(1005, q);
            trace(1007, k);
        } else {
            trace(951, q);
            trace(971, k);
            trace(983, local);
            trace(991, value);
        }
        Attention {
            q,
            k,
            value,
            local,
            scale: data[scale],
        }
        .run(workers, sparse.then_some(x[13]), mixed);
        trace(if sparse { 1008 } else { 1003 }, mixed);
        tiles::<D>(workers, features, |start, state| {
            layers.finish_nodes(w, &mixed[start * 192..][..2 * state.len()], state);
        });
        trace(if sparse { 1019 } else { 1014 }, features);
        tiles::<11>(workers, nodes, |start, dst| {
            layers.node_head(w, &features[start * D..][..dst.len() / 11 * D], dst)
        });
        trace(if sparse { 1029 } else { 1024 }, nodes);
        let count = if sparse { edges / 2 } else { edges };
        tiles::<2>(workers, &mut logits[..count * 2], |start, dst| {
            layers.edge_head(&input, features, start, dst)
        });
        if sparse {
            logits.copy_within(..count * 2, count * 2);
        }
        trace(if sparse { 1147 } else { 1157 }, logits);
        Ok(())
    }
}
