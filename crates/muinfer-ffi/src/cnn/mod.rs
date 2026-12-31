//! MuOCR FP32 networks. The two plans are build-time constants, never
//! deserialized from the caller. Only weights and dimensions are dynamic.
mod plans;
mod simd;
#[cfg(test)]
mod tests;

use super::{Error, Result};
use crate::workers::Workers;
use plans::*;
use std::ffi::CStr;
use std::mem::MaybeUninit;

pub(super) fn contract(rec: bool) -> (&'static CStr, usize) {
    if rec {
        (OCR_REC_ABI, OCR_REC_BYTES)
    } else {
        (OCR_DET_ABI, OCR_DET_BYTES)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op {
    Dense,
    Dw,
    Up,
    Mean,
    MeanH,
    Reduce,
    Maxpool,
    Averagepool,
    Mul,
    Add,
    Concat,
    Resize,
    Softmax,
    Norm,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Act {
    Linear,
    Relu,
    Gelu,
    Hardsigmoid,
    Hardswish,
    Gate,
    Sigmoid,
}
struct Step {
    last: usize,
    op: Op,
    act: Act,
    src: [usize; 4],
    kh: usize,
    kw: usize,
    sy: usize,
    sx: usize,
    channels: usize,
    out: usize,
    weight: usize,
    bias: usize,
    chunk: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    h: usize,
    w: usize,
    c: usize,
}

impl Step {
    const fn new(last: usize, op: Op, act: Act, args: [usize; 13]) -> Self {
        let [a, b, c, d, kh, kw, sy, sx, channels, out, weight, bias, chunk] = args;
        Self {
            last,
            op,
            act,
            src: [a, b, c, d],
            kh,
            kw,
            sy,
            sx,
            channels,
            out,
            weight,
            bias,
            chunk,
        }
    }

    fn shape(
        &self,
        Shape {
            mut h,
            mut w,
            mut c,
        }: Shape,
    ) -> Shape {
        use Op::*;
        match self.op {
            Up => {
                h *= 2;
                w *= 2;
                c = self.out / 4;
            }
            Dense | Dw => {
                h = h.div_ceil(self.sy);
                w = w.div_ceil(self.sx);
                c = self.out.next_multiple_of(8);
            }
            Reduce | Mean => {
                h = 1;
                w = 1;
            }
            MeanH => h = 1,
            Averagepool => w = w.div_ceil(2),
            Resize => {
                h *= self.kh;
                w *= self.kh;
            }
            Concat => c *= if self.src[2] == 0 { 2 } else { 4 },
            _ => (),
        }
        Shape { h, w, c }
    }
}

struct Map {
    shape: Shape,
    data: Vec<f32>,
}

struct Layer<'a> {
    step: &'a Step,
    maps: &'a [Map],
    shape: Shape,
    weights: &'a [f32],
}

pub(super) struct Network {
    pub(super) rec: bool,
    workers: Workers,
}

impl Network {
    pub(super) fn new(rec: bool, threads: usize) -> Result<Self> {
        if !crate::cpu_supported() {
            return Err(Error::Cpu);
        }
        Ok(Self {
            rec,
            workers: Workers::new(threads),
        })
    }

    /// Use the smallest expired activation buffer that fits. All buffers
    /// are owned by this invocation, including concurrent calls on one reader.
    pub(super) fn run(
        &self,
        weights: &[f32],
        dims: [usize; 3],
        input: &[f32],
        output: &mut [MaybeUninit<f32>],
    ) -> Result<()> {
        self.execute(weights, dims, input, output, |_, _| {})
    }

    fn execute(
        &self,
        weights: &[f32],
        [batch, h, w]: [usize; 3],
        input: &[f32],
        output: &mut [MaybeUninit<f32>],
        mut observe: impl FnMut(usize, &Map),
    ) -> Result<()> {
        let steps = if self.rec { OCR_REC } else { OCR_DET };
        if std::mem::size_of_val(weights) != contract(self.rec).1 {
            return Err(Error::Model);
        }
        // The public tensor validator has already checked all dimensions.
        if batch == 0
            || h == 0
            || w == 0
            || batch > 6
            || h > 1 << 26
            || w > 1 << 26
            || h * w > 1 << 26
            || input.len() != batch * h * w * 3
            || if self.rec {
                h != 48
                    || w > 1280
                    || w % 8 != 0
                    || output.len() != batch * (w / 8) * muocr::CLASSES
            } else {
                batch != 1 || h % 32 != 0 || w % 32 != 0 || output.len() != h * w
            }
        {
            return Err(Error::Tensor);
        }
        let mut maps = Vec::with_capacity(steps.len() + 1);
        let mut data = Vec::new();
        data.try_reserve_exact(input.len())
            .map_err(|_| Error::Kernel)?;
        let n = h * w;
        for src in input.chunks_exact(n * 3) {
            for i in 0..n {
                data.extend_from_slice(&[src[i], src[i + n], src[i + n * 2]]);
            }
        }
        maps.push(Map {
            shape: Shape { h, w, c: 3 },
            data,
        });
        for (i, step) in steps.iter().enumerate() {
            let id = i + 1;
            let shape = step.shape(maps[step.src[0]].shape);
            let size = batch * shape.h * shape.w * shape.c;
            if size > muinfer_core::MAX_ELEMENTS {
                return Err(Error::Kernel);
            }
            let reusable = maps
                .iter_mut()
                .enumerate()
                .filter(|(j, m)| {
                    m.data.len() >= size
                        && if *j == 0 {
                            id > 1
                        } else {
                            steps[*j - 1].last < id
                        }
                })
                .min_by_key(|(_, m)| m.data.len());
            let mut data = if let Some((_, m)) = reusable {
                std::mem::take(&mut m.data)
            } else {
                let mut v = Vec::new();
                v.try_reserve_exact(size).map_err(|_| Error::Kernel)?;
                v.resize(size, 0.);
                v
            };
            let layer = Layer {
                step,
                maps: &maps,
                shape,
                weights,
            };
            layer.run(&self.workers, &mut data[..size]);
            maps.push(Map { shape, data });
            observe(id, &maps[id]);
        }
        let y = maps.last().unwrap();
        if self.rec {
            for (row, src) in output
                .as_chunks_mut::<{ muocr::CLASSES }>()
                .0
                .iter_mut()
                .zip(y.data.chunks_exact(y.shape.c))
            {
                row.write_copy_of_slice(&src[..muocr::CLASSES]);
            }
        } else {
            output.write_copy_of_slice(&y.data[..output.len()]);
        }
        Ok(())
    }
}

impl Layer<'_> {
    fn run(&self, workers: &Workers, dst: &mut [f32]) {
        use Op::*;
        let s = self.step;
        let Shape { w, c, .. } = self.shape;
        // Use whole row pairs for transposed convolutions, six pixels per
        // tile for other dense maps and whole scanlines for depthwise ops.
        let (unit, cost) = match s.op {
            Dense => (6 * c, dst.len() * s.channels * s.kh * s.kw),
            Up => (2 * w * c, dst.len() * s.channels),
            Dw => (w * c, dst.len() * s.kh * s.kw),
            Softmax => (c, dst.len() * 10),
            Resize | Concat | Maxpool | Averagepool | Add | Mul => (w * c, dst.len()),
            _ => (dst.len(), 0),
        };
        workers.split(dst, unit, cost, |start, part| {
            self.compute_part(start, part)
        });
    }

    fn compute_part(&self, start: usize, part: &mut [f32]) {
        // SAFETY: Network::new checked the CPU features. All layer inputs
        // are immutable, and the output range belongs to just this worker.
        unsafe { self.compute(start, part) }
    }
}
