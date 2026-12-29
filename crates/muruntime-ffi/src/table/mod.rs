//! ViGraph Table, shared by the medium and small layout bundles.
mod attention;
mod graph;
mod plans;
#[cfg(test)]
mod tests;

use super::{stage1, workers::Workers, Error, Plan, Result, Tensor};
use std::{ffi::CStr, ops::Index, sync::Mutex};

pub(super) fn contract() -> &'static CStr {
    stage1::contract(Plan::MediumCnn)
}

#[derive(Clone, Copy)]
pub(crate) struct Weights<'a>(&'a [f32]);
impl Index<usize> for Weights<'_> {
    type Output = [f32];
    fn index(&self, id: usize) -> &[f32] {
        &self.0[plans::OFFSETS[id - 8]..plans::OFFSETS[id - 7]]
    }
}

pub(super) struct Network {
    weights: *const f32,
    bytes: usize,
    workers: Workers,
    mode: u32,
    state: Mutex<graph::State>,
}
impl Network {
    pub(super) fn new(weights: *const f32, bytes: usize, threads: usize, mode: u32) -> Self {
        Self {
            weights,
            bytes,
            workers: Workers::new(threads),
            mode,
            state: Mutex::default(),
        }
    }

    /// The v1 run guard keeps all three output views alive until release.
    pub(super) unsafe fn run(&self, inputs: &[Tensor], out: &mut [Tensor]) -> Result<bool> {
        Tensor::check_empty(out)?;
        {
            let n = inputs[1].dims[0];
            let e = inputs[2].dims[1];
            // SAFETY: Plan::Table has validated counts, shapes, indices,
            // alignment and weight length. The host owns immutable buffers.
            let x = std::array::from_fn(|i| unsafe {
                std::slice::from_raw_parts(inputs[i].data, inputs[i].elements as usize)
            });
            let w = Weights(unsafe { std::slice::from_raw_parts(self.weights, self.bytes / 4) });
            let mut state = self.state.lock().map_err(|_| Error::Kernel)?;
            state.execute(&self.workers, w, self.mode, &x, |_, _| {})?;
            for ((t, buf), dims) in
                out.iter_mut()
                    .zip(&mut state.outputs)
                    .zip([[e, 4, 0], [n, 2, 16], [n, 4, 0]])
            {
                *t = Tensor {
                    data: buf.as_mut_ptr(),
                    rank: if dims[2] == 0 { 2 } else { 3 },
                    dims: [dims[0], dims[1], dims[2], 0, 0, 0],
                    elements: buf.len() as i32,
                    ..Tensor::default()
                };
            }
            Ok(true)
        }
    }
}
