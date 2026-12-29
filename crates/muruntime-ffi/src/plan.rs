//! Product-specific contracts for the seven reviewed C plans. The shared
//! tensor code has no dependency on the graph, OCR or document products.
use crate::{Error, Result, Tensor};

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Plan {
    MediumCnn,
    MediumGnn,
    Table,
    SmallCnn,
    Sgc,
    Detection,
    Recognition,
}

impl Plan {
    pub fn parse(id: u32) -> Result<Self> {
        use Plan::*;
        [
            MediumCnn,
            MediumGnn,
            Table,
            SmallCnn,
            Sgc,
            Detection,
            Recognition,
        ]
        .get(id as usize)
        .copied()
        .ok_or(Error::Argument)
    }

    pub fn counts(self) -> (usize, usize) {
        use Plan::*;
        match self {
            MediumCnn | SmallCnn => (1, 16),
            MediumGnn => (13, 2),
            Sgc => (14, 2),
            Table => (7, 3),
            Detection | Recognition => (1, 1),
        }
    }

    pub fn check_config(self, size: usize, mode: u32) -> Result<()> {
        use Plan::*;
        // OCR's C entry point checks its weight length at execution. Reject
        // incompatible buffers before publishing a session as well.
        let (bytes, max_mode) = match self {
            MediumCnn | MediumGnn => (12_830_788, 1),
            Table => (12_830_788, 3),
            SmallCnn => (4_902_336, 1),
            Sgc => (1_989_508, 1),
            Detection | Recognition => (crate::cnn::contract(self == Recognition).1, 0),
        };
        if mode > max_mode {
            return Err(Error::Argument);
        }
        if size != bytes {
            return Err(Error::Model);
        }
        Ok(())
    }

    // All buffers passed these length checks before the first index read.
    pub fn check_inputs(self, x: &[Tensor]) -> Result<()> {
        use Plan::*;
        for t in x {
            t.check_input()?;
        }
        let n = x[0].dims;
        let ok = match self {
            MediumCnn => x[0].matches(&[1, 1, 250, 250]),
            SmallCnn => x[0].matches(&[1, 1, 200, 200]),
            Detection => {
                x[0].rank == 4
                    && n[0] == 1
                    && n[1] == 3
                    && n[2] > 0
                    && n[3] > 0
                    && n[2] % 32 == 0
                    && n[3] % 32 == 0
                    && n[2] * n[3] <= (1 << 26)
            }
            Recognition => {
                x[0].rank == 4
                    && (1..=6).contains(&n[0])
                    && n[1] == 3
                    && n[2] == 48
                    && (8..=1280).contains(&n[3])
                    && n[3] % 8 == 0
            }
            Table | MediumGnn | Sgc => {
                let nodes = x[1].dims[0];
                let edges = x[if self == Table { 2 } else { 3 }].dims[1];
                if nodes < 1 || (self != Sgc && nodes > 46340) || !x[1].matches(&[nodes, 4]) {
                    return Err(Error::Tensor);
                }
                if self == Table {
                    x[0].matches(&[1, 1, 150, 150])
                        && x[2].matches(&[2, edges])
                        && x[3].matches(&[nodes, 42])
                        && x[4].matches(&[nodes, 4])
                        && x[5].matches(&[nodes, 72])
                        && x[6].matches(&[edges, 14])
                        && indices(&x[2], 0, nodes)
                } else {
                    let size = if self == Sgc { 200 } else { 250 };
                    x[0].matches(&[12, size, size])
                        && x[2].matches(&[edges, 4])
                        && x[3].matches(&[2, edges])
                        && x[4].matches(&[nodes, 42])
                        && (0..6).all(|i| {
                            let side = size >> (5 - i);
                            x[i + 5].matches(&[64, side, side])
                        })
                        && x[11].matches(&[nodes, 4])
                        && x[12].matches(&[nodes, 72])
                        && indices(&x[3], 0, nodes)
                        && (self != Sgc
                            || (edges % 2 == 0
                                && x[13].rank == 2
                                && x[13].dims[0] == nodes
                                && x[13].dims[1] > 0
                                && indices(&x[13], -1, nodes)))
                }
            }
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Tensor)
        }
    }

    pub fn cnn_sizes(self) -> [i32; 16] {
        let s = if self == Self::SmallCnn { 200 } else { 250 };
        let f = |shift: u32| (s >> shift) * (s >> shift);
        [
            12 * f(0),
            f(0),
            0,
            12 * f(0),
            f(0),
            0,
            64 * f(5),
            64 * f(4),
            64 * f(3),
            64 * f(2),
            64 * f(1),
            64 * f(0),
            0,
            3 * f(3),
            4 * f(3),
            f(3),
        ]
    }
}

fn indices(t: &Tensor, min: i32, nodes: i32) -> bool {
    if t.elements == 0 {
        return true;
    }
    // The caller guarantees readable storage. check_input validated its shape,
    // alignment and non-null pointer, including when edges are empty.
    let data = unsafe { std::slice::from_raw_parts(t.data, t.elements as usize) };
    data.iter()
        .all(|&v| v >= min as f32 && v < nodes as f32 && (v as i32) as f32 == v)
}
