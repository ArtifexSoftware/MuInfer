//! Select the Rust network for a validated model pack.
use crate::{cnn, plan::Plan, Error, Result, Tensor};
use std::ffi::CStr;

pub struct Ocr {
    network: cnn::Network,
    weights: *const f32,
    bytes: usize,
}

pub enum Kernel {
    Stage1(Box<crate::stage1::Network>),
    Stage2(Box<crate::stage2::Network>),
    Table(Box<crate::table::Network>),
    Ocr(Ocr),
}

impl Kernel {
    pub fn new(
        plan: Plan,
        abi: &CStr,
        weights: *const f32,
        bytes: usize,
        threads: usize,
        mode: u32,
    ) -> Result<Self> {
        use Plan::*;
        // check_config already checked the weight length and execution mode.
        let check = |expected: &CStr| (expected == abi).then_some(()).ok_or(Error::Model);
        let optimized = mode == 1;
        Ok(match plan {
            MediumCnn | SmallCnn => {
                check(crate::stage1::contract(plan))?;
                let net = crate::stage1::Network::new(plan, weights, bytes, threads, optimized);
                Self::Stage1(Box::new(net))
            }
            MediumGnn | Sgc => {
                check(crate::stage2::contract(plan))?;
                let net = crate::stage2::Network::new(plan, weights, bytes, threads, optimized);
                Self::Stage2(Box::new(net))
            }
            Table => {
                check(crate::table::contract())?;
                Self::Table(Box::new(crate::table::Network::new(
                    weights, bytes, threads, mode,
                )))
            }
            Detection | Recognition => {
                let rec = plan == Recognition;
                check(cnn::contract(rec).0)?;
                Self::Ocr(Ocr {
                    network: cnn::Network::new(rec, threads)?,
                    weights,
                    bytes,
                })
            }
        })
    }
}

impl Ocr {
    /// Both tensors have been validated and the caller owns the output.
    pub unsafe fn run(&self, input: &Tensor, output: &mut Tensor) -> Result<()> {
        let [n, _, h, w, _, _] = input.dims;
        let (rank, dims, size) = if self.network.rec {
            (
                3,
                [n, w / 8, muocr::CLASSES as i32, 0, 0, 0],
                n * (w / 8) * muocr::CLASSES as i32,
            )
        } else {
            (4, [1, 1, h, w, 0, 0], h * w)
        };
        output.check_destination(size)?;
        // SAFETY: creation validated the weight alignment and length,
        // and both call sites validate input and output descriptors.
        // The host guarantees readable, non-overlapping storage.
        unsafe {
            self.network.run(
                std::slice::from_raw_parts(self.weights, self.bytes / 4),
                [n as usize, h as usize, w as usize],
                std::slice::from_raw_parts(input.data, input.elements as usize),
                std::slice::from_raw_parts_mut(output.data.cast(), size as usize),
            )?;
        }
        output.rank = rank;
        output.dims = dims;
        Ok(())
    }
}
