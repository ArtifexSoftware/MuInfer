//! Fixed Stage 1 graph shared by ViGraph medium and small. The pack
//! contract fixes parameter order and the 307 lowered operations. Weights
//! remain borrowed, so loading another compatible pack needs no rebuild.
mod attention;
mod plans;
mod simd;
pub(crate) mod table;
#[cfg(test)]
mod tests;

use super::{workers::Workers, Error, Plan, Result, Tensor};
use std::{ffi::CStr, mem::MaybeUninit, ops::Index, sync::Mutex};

// Never create an initialized reference to caller storage until the
// spatial kernel has written every pixel and its workers have joined.
struct Destination<'a>(&'a mut [MaybeUninit<f32>]);
impl<'a> Destination<'a> {
    fn initialized(buffer: &'a mut [f32]) -> Self {
        // SAFETY: same layout. The private kernels only store initialized f32s.
        Self(unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast(), buffer.len()) })
    }
    unsafe fn finish(self) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len()) }
    }
}

pub(super) fn contract(plan: Plan) -> &'static CStr {
    match plan {
        Plan::SmallCnn => plans::SMALL,
        Plan::MediumCnn => plans::MEDIUM,
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
struct Weights<'a>(&'a [f32]);
impl Index<usize> for Weights<'_> {
    type Output = [f32];
    fn index(&self, id: usize) -> &[f32] {
        &self.0[plans::OFFSETS[id]..plans::OFFSETS[id + 1]]
    }
}

pub(super) struct Network {
    plan: Plan,
    weights: *const f32,
    bytes: usize,
    workers: Workers,
    optimized: bool,
    memory: Mutex<Memory>,
}

#[derive(Default)]
struct Memory {
    borrowed: [Vec<f32>; 16],
    scratch: Scratch,
}

#[derive(Default)]
struct Scratch {
    mid: Vec<f32>,
    image: Vec<f32>,
    skip: [Vec<f32>; 5],
    pooled: Vec<f32>,
    filters: Vec<Vec<f32>>,
}

impl Network {
    pub(super) fn new(
        plan: Plan,
        weights: *const f32,
        bytes: usize,
        threads: usize,
        optimized: bool,
    ) -> Self {
        Self {
            plan,
            weights,
            bytes,
            workers: Workers::new(threads),
            optimized,
            memory: Mutex::default(),
        }
    }

    /// The session guard excludes concurrent runs until borrowed results
    /// are released. All nonempty output buffers must be disjoint.
    pub(super) unsafe fn run(&self, input: &Tensor, out: &mut [Tensor]) -> Result<bool> {
        let sizes = self.plan.cnn_sizes();
        let bound = Tensor::check_binding(out, self.optimized, &sizes)?;
        let side = input.dims[3];
        let mut memory = self.memory.lock().map_err(|_| Error::Kernel)?;
        let Memory { borrowed, scratch } = &mut *memory;
        let mut buffers: [Destination; 16] = std::array::from_fn(|_| Destination(&mut []));
        for (i, ((slot, t), buf)) in buffers
            .iter_mut()
            .zip(out.iter_mut())
            .zip(borrowed.iter_mut())
            .enumerate()
        {
            let len = sizes[i] as usize;
            t.reserved = std::ptr::null_mut();
            t.elements = sizes[i];
            let s = match i {
                6..=11 => side >> (11 - i),
                13..=15 => side >> 3,
                _ => side,
            };
            t.rank = if len == 0 { 1 } else { 3 };
            t.dims = if len == 0 {
                [0; 6]
            } else {
                [t.elements / (s * s), s, s, 0, 0, 0]
            };
            if len == 0 {
                continue;
            }
            if !bound {
                buf.resize(len, 0.);
                *slot = Destination::initialized(buf);
            } else {
                // SAFETY: sizes, alignment and exclusivity verified above or by the host.
                unsafe {
                    *slot = Destination(std::slice::from_raw_parts_mut(t.data.cast(), len));
                }
            }
        }
        // SAFETY: the plan guards checked both lengths and the host keeps
        // aligned, immutable storage alive for this call.
        let x = unsafe { std::slice::from_raw_parts(input.data, input.elements as usize) };
        let w = Weights(unsafe { std::slice::from_raw_parts(self.weights, self.bytes / 4) });
        self.execute(w, x, side as usize, scratch, buffers, |_, _| {});
        if !bound {
            for (t, buf) in out.iter_mut().zip(borrowed) {
                if t.elements > 0 {
                    t.data = buf.as_mut_ptr();
                }
            }
        }
        Ok(!bound)
    }
}

struct Affine {
    // Table's direct convolutions seed the dot product with the bias.
    initial: Option<[f32; 64]>,
    scale: [f32; 64],
    bias: [f32; 64],
    slope: f32,
}
impl Affine {
    fn new(w: Weights, id: usize, slope: f32) -> Self {
        let scale = std::array::from_fn(|i| w[id][i] / (w[id + 3][i] + 1e-5).sqrt());
        let bias = std::array::from_fn(|i| w[id + 1][i] - w[id + 2][i] * scale[i]);
        Self {
            initial: None,
            scale,
            bias,
            slope,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Direct,
    F2,
    F4,
}
impl Kind {
    fn select(small: bool, fast: bool, side: usize, channels: usize) -> Self {
        if !fast || channels < 64 {
            return Self::Direct;
        }
        if small && channels == 64 && side >= 100 && side.is_multiple_of(4) {
            Self::F4
        } else if side >= if small { 25 } else { 62 } {
            Self::F2
        } else {
            Self::Direct
        }
    }
}

fn filter2([a, b, c]: [f32; 3]) -> [f32; 4] {
    [a, ((a + c) + b) * 0.5, ((a + c) - b) * 0.5, c]
}
fn filter4([a, b, c]: [f64; 3]) -> [f64; 6] {
    [
        a / 4.,
        -(a + b + c) / 6.,
        -(a - b + c) / 6.,
        (a + 2. * b + 4. * c) / 24.,
        (a - 2. * b + 4. * c) / 24.,
        c,
    ]
}

// The source is packed [out/4, in, y, x, lane]. F(4,3) rounds
// to FP32 only after both axes. F(2,3) uses FP32 throughout.
fn transform_weights(src: &[f32], kind: Kind) -> Vec<f32> {
    let stride = src.len() / 9;
    let mut dst = vec![0.; stride * if kind == Kind::F2 { 16 } else { 36 }];
    for offset in 0..stride {
        let at = |y: usize, x: usize| src[(offset / 4 * 9 + y * 3 + x) * 4 + offset % 4];
        if kind == Kind::F2 {
            let rows: [_; 3] = std::array::from_fn(|y| filter2(std::array::from_fn(|x| at(y, x))));
            for x in 0..4 {
                for (y, v) in filter2(rows.map(|r| r[x])).into_iter().enumerate() {
                    dst[(y * 4 + x) * stride + offset] = v;
                }
            }
        } else {
            let rows: [_; 3] =
                std::array::from_fn(|y| filter4(std::array::from_fn(|x| at(y, x) as f64)));
            for x in 0..6 {
                for (y, v) in filter4(rows.map(|r| r[x])).into_iter().enumerate() {
                    dst[(y * 6 + x) * stride + offset] = v as f32;
                }
            }
        }
    }
    dst
}

struct Layers<'a> {
    net: &'a Network,
    weights: Weights<'a>,
    filters: &'a mut [Vec<f32>],
}

impl Layers<'_> {
    fn norm(&self, data: &mut [f32], a: &Affine) {
        let plane = data.len() / 64;
        self.net
            .workers
            .split(data, plane, data.len(), |start, part| {
                for (i, row) in part.chunks_exact_mut(plane).enumerate() {
                    let ch = start / plane + i;
                    // SAFETY: session creation checked AVX2 and FMA support.
                    unsafe {
                        simd::normalize(row, a.scale[ch], a.bias[ch]);
                    }
                }
            });
    }

    fn conv(&mut self, id: usize, src: &[f32], side: usize, dst: &mut [f32]) {
        self.conv_into(id, src, side, Destination::initialized(dst));
    }
    fn conv_into<'b>(
        &mut self,
        id: usize,
        src: &[f32],
        side: usize,
        dst: Destination<'b>,
    ) -> &'b mut [f32] {
        let w = self.weights;
        let prelu = id < 184;
        let post = Affine::new(w, id + 1, if prelu { w[id + 5][0] } else { 0. });
        let kind = Kind::select(
            self.net.plan == Plan::SmallCnn,
            self.net.optimized,
            side,
            src.len() / (side * side),
        );
        let filter = if kind == Kind::Direct {
            &w[id]
        } else {
            let slot = &mut self.filters[id];
            if slot.is_empty() {
                *slot = transform_weights(&w[id], kind);
            }
            &slot[..]
        };
        let dst = simd::conv(
            &self.net.workers,
            src,
            side,
            filter,
            kind,
            self.net.optimized.then_some(&post),
            dst,
        );
        if !self.net.optimized {
            self.norm(dst, &post);
            for x in &mut *dst {
                if prelu {
                    if *x < 0. {
                        *x *= post.slope;
                    }
                } else {
                    *x = x.max(0.);
                }
            }
        }
        dst
    }

    fn project<'b>(&self, id: usize, src: &[f32], dst: Destination<'b>) -> &'b mut [f32] {
        simd::project(
            &self.net.workers,
            src,
            &self.weights[id],
            &self.weights[id + 1],
            dst,
        )
    }
}

fn pool(workers: &Workers, x: &[f32], side: usize, dst: &mut [f32]) {
    let h = side / 2;
    workers.split(dst, h * h, dst.len() * 4, |start, part| {
        for (i, channel) in part.chunks_exact_mut(h * h).enumerate() {
            let base = (start / (h * h) + i) * side * side;
            for (r, row) in channel.chunks_exact_mut(h).enumerate() {
                let p = &x[base + r * 2 * side..][..side * 2];
                for (j, v) in row.iter_mut().enumerate() {
                    let col = j * 2;
                    *v = (p[col] + p[col + 1] + p[side + col] + p[side + col + 1]) * 0.25;
                }
            }
        }
    });
}

fn resize(workers: &Workers, src: &[f32], side: usize, dst: &mut [f32]) {
    let h = side / 2;
    let axis: Vec<_> = (0..side)
        .map(|i| {
            let v = ((i as f32 + 0.5) / (side as f32 / h as f32) - 0.5).clamp(0., (h - 1) as f32);
            let lo = v as usize;
            (lo, (lo + 1).min(h - 1), v - lo as f32)
        })
        .collect();
    workers.split(dst, side, dst.len() * 8, |start, part| {
        for (i, row) in part.chunks_exact_mut(side).enumerate() {
            let r = start / side + i;
            let (a, b, u) = axis[r % side];
            let p = &src[r / side * h * h..];
            let top = &p[a * h..][..h];
            let bot = &p[b * h..][..h];
            let pixel = |j: usize| {
                let (l, r, v) = axis[j];
                (1. - u) * ((1. - v) * top[l] + v * top[r]) + u * ((1. - v) * bot[l] + v * bot[r])
            };
            let first = if side == 2 * h {
                row[0] = pixel(0);
                // SAFETY: both source rows hold h values and row holds 2*h.
                unsafe { simd::expand(top, bot, u, row) }
            } else {
                0
            };
            for (j, out) in row.iter_mut().enumerate().skip(first) {
                *out = pixel(j);
            }
        }
    });
}

impl Network {
    fn execute(
        &self,
        w: Weights,
        x: &[f32],
        side: usize,
        scratch: &mut Scratch,
        output: [Destination; 16],
        mut trace: impl FnMut(usize, &[f32]),
    ) {
        let Scratch {
            mid,
            image,
            skip,
            pooled,
            filters,
        } = scratch;
        let [logits, mask, _, probs, mask_probs, _, f1, f2, f3, f4, f5, f6, _, classes, boxes, score] =
            output;
        filters.resize_with(190, Vec::new);
        let mut layers = Layers {
            net: self,
            weights: w,
            filters,
        };
        mid.resize(64 * side * side, 0.);
        image.resize(64 * side * side, 0.);
        // Five skip connections. The first full-resolution feature map
        // is only pooled, so reuse its storage for the final resize.
        pooled.resize(64 * (side / 2) * (side / 2), 0.);
        for level in 0..=6 {
            let s = side >> level;
            let n = 64 * s * s;
            let id = 2 + level * 12;
            let input = if level == 0 { x } else { &pooled[..n] };
            layers.conv(id, input, s, &mut mid[..n]);
            trace(345 + level * 9, &mid[..n]);
            let dst = if level == 0 || level == 6 {
                &mut image[..n]
            } else {
                let slot = &mut skip[level - 1];
                slot.resize(n, 0.);
                &mut slot[..]
            };
            layers.conv(id + 6, &mid[..n], s, dst);
            trace(349 + level * 9, dst);
            if level < 6 {
                pool(&self.workers, dst, s, &mut pooled[..64 * (s / 2) * (s / 2)]);
            }
        }
        let mut bottom = [0.; 64 * 9];
        bottom.copy_from_slice(&image[..64 * 9]);
        layers.norm(&mut bottom, &Affine::new(w, 86, 0.));
        trace(404, &bottom);
        // SAFETY: AVX2 and FMA were checked at session creation.
        unsafe {
            attention::run(w, &mut bottom, &mut trace);
        }
        let mut prev: &[f32] = &bottom;
        let mut branch = None;
        for (level, dst) in [f1, f2, f3, f4, f5, f6].into_iter().enumerate() {
            let shift = 5 - level;
            let s = side >> shift;
            let n = 64 * s * s;
            resize(&self.workers, prev, s, &mut image[..n]);
            let (id, input) = if shift == 0 {
                layers.norm(&mut image[..n], &Affine::new(w, 164, 0.));
                (168, &image[..n])
            } else {
                image[n..2 * n].copy_from_slice(&skip[shift - 1]);
                (104 + level * 12, &image[..2 * n])
            };
            layers.conv(id, input, s, &mut mid[..n]);
            trace(531 + level * 17, &mid[..n]);
            let dst = layers.conv_into(id + 6, &mid[..n], s, dst);
            trace(535 + level * 17, dst);
            prev = dst;
            if shift == 3 {
                branch = Some(&*dst);
            }
        }
        let logits = layers.project(180, prev, logits);
        trace(621, logits);
        let mask = layers.project(182, prev, mask);
        trace(622, mask);
        let probs = simd::probabilities::<12>(&self.workers, logits, probs);
        trace(624, probs);
        let mask_probs = simd::probabilities::<1>(&self.workers, mask, mask_probs);
        trace(626, mask_probs);

        let s = side >> 3;
        let n = 64 * s * s;
        layers.conv(184, branch.unwrap(), s, &mut mid[..n]);
        trace(638, &mid[..n]);
        layers.conv(189, &mid[..n], s, &mut image[..n]);
        trace(641, &image[..n]);
        let classes = layers.project(194, &image[..n], classes);
        trace(642, classes);
        let boxes = layers.project(196, &image[..n], boxes);
        for v in &mut *boxes {
            *v = 1. / (1. + (-*v).exp());
        }
        trace(644, boxes);
        let score = layers.project(198, &image[..n], score);
        trace(645, score);
    }
}
