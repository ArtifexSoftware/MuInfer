//! ViGraph Stage 2. The model contract fixes the graph, but node/edge
//! counts, adjacency, feature maps and learned coefficients are dynamic.
pub(crate) mod attention;
pub(crate) mod dense;
pub(crate) mod graph;
mod plans;
mod pool;
#[cfg(test)]
mod tests;

use super::{workers::Workers, Error, Plan, Result, Tensor};
use std::{ffi::CStr, ops::Index, sync::Mutex};

pub(super) fn contract(plan: Plan) -> &'static CStr {
    match plan {
        Plan::MediumGnn => plans::MEDIUM,
        Plan::Sgc => plans::SGC,
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy)]
struct Weights<'a>(&'a [f32]);
impl Index<usize> for Weights<'_> {
    type Output = [f32];
    fn index(&self, id: usize) -> &[f32] {
        // Use medium tensor IDs throughout. The generator proves the
        // corresponding SGC tensors have identical relative offsets.
        &self.0[plans::OFFSETS[id - 14]..plans::OFFSETS[id - 13]]
    }
}

pub(super) struct Network {
    weights: *const f32,
    bytes: usize,
    sparse: bool,
    optimized: bool,
    workers: Workers,
    state: Mutex<graph::State>,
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
            weights,
            bytes,
            sparse: plan == Plan::Sgc,
            optimized,
            workers: Workers::new(threads),
            state: Mutex::default(),
        }
    }

    /// The plan validated shapes, lengths and indices. The run guard
    /// excludes the next invocation until the caller releases both views.
    pub(super) unsafe fn run(&self, inputs: &[Tensor], outputs: &mut [Tensor]) -> Result<bool> {
        Tensor::check_empty(outputs)?;
        {
            let n = inputs[1].dims[0] as usize;
            let edges = inputs[3].dims[1] as usize;
            let mut x = [&[][..]; 14];
            for (slot, t) in x.iter_mut().zip(inputs) {
                // SAFETY: the caller owns immutable inputs through release.
                *slot = unsafe { std::slice::from_raw_parts(t.data, t.elements as usize) };
            }
            if self.sparse && !paired(x[3]) {
                return Err(Error::Tensor);
            }
            // SAFETY: the host keeps this aligned, validated pack alive.
            let data = unsafe { std::slice::from_raw_parts(self.weights, self.bytes / 4) };
            let mut state = self.state.lock().map_err(|_| Error::Kernel)?;
            state.execute(self, data, &x, |_, _| {})?;
            outputs[0] = descriptor(&mut state.nodes, n, 11);
            outputs[1] = descriptor(&mut state.edges, edges, 2);
            Ok(true)
        }
    }
}

fn descriptor(values: &mut [f32], count: usize, channels: i32) -> Tensor {
    Tensor {
        data: values.as_mut_ptr(),
        rank: 2,
        dims: [count as i32, channels, 0, 0, 0, 0],
        elements: values.len() as i32,
        ..Tensor::default()
    }
}

fn paired(indices: &[f32]) -> bool {
    let h = indices.len() / 4;
    let (a, b) = indices.split_at(2 * h);
    (0..h).all(|i| a[i] < b[i] && a[i] == b[h + i] && b[i] == a[h + i])
}
