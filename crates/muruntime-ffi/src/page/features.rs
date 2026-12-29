//! Geometry, directed edge features and label decoding. Log transforms stay
//! in the adapter so both paths use exactly the same NumPy ufunc.
use super::{rows, Error, Rect, Result};

#[inline]
fn low(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn high(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

pub(super) fn union(a: Rect, b: Rect) -> Rect {
    [
        low(a[0], b[0]),
        low(a[1], b[1]),
        high(a[2], b[2]),
        high(a[3], b[3]),
    ]
}

pub(super) fn geometry(
    boxes: &[Rect],
    dist: &[f32],
    index: &[i32],
    size: [f32; 2],
    margin: &mut [f32],
    geo: &mut [[f32; 18]],
) -> Result<()> {
    let n = boxes.len();
    for (i, s) in boxes.iter().enumerate() {
        for k in 0..4 {
            let j = index[k * n + i];
            let f = &mut geo[4 * i + k];
            if j < 0 {
                margin[4 * i + k] = 1.;
                for block in f.as_chunks_mut::<6>().0 {
                    block[4..].fill(1.)
                }
                continue;
            }
            let d = boxes.get(j as usize).ok_or(Error::Argument)?;
            margin[4 * i + k] = low(dist[k * n + i].sqrt() / high(size[k / 2], 1.), 1.);
            for a in 0..2 {
                let sw = high(s[a + 2] - s[a], 1e-6);
                let dw = high(d[a + 2] - d[a], 1e-6);
                let start = low(s[a], d[a]);
                let width = high(high(s[a + 2], d[a + 2]) - start, 1e-6);
                f[a] = (s[a] - d[a]) / sw;
                f[2 + a] = (d[a] - s[a]) / dw;
                f[4 + a] = sw / dw;
                f[6 + a] = (s[a] - start) / sw;
                f[8 + a] = (start - s[a]) / width;
                f[10 + a] = sw / width;
                f[12 + a] = (d[a] - start) / dw;
                f[14 + a] = (start - d[a]) / width;
                f[16 + a] = dw / width;
            }
        }
    }
    Ok(())
}

pub(super) fn edges(boxes: &[Rect], indices: &[i64], out: &mut [[f32; 14]]) -> Result<()> {
    let n = boxes.len();
    let e = out.len();
    if e == 0 {
        return Ok(());
    }
    let mut heights: Vec<_> = boxes.iter().map(|r| high(r[3] - r[1], 0.001)).collect();
    heights.sort_unstable_by(f32::total_cmp);
    let med = high((heights[(n - 1) / 2] + heights[n / 2]) * 0.5, 1.);
    for (i, f) in out.iter_mut().enumerate() {
        let s = boxes.get(indices[i] as usize).ok_or(Error::Argument)?;
        let d = boxes.get(indices[i + e] as usize).ok_or(Error::Argument)?;
        for a in 0..2 {
            let end = a + 2;
            let sw = high(s[end] - s[a], 0.001);
            let dw = high(d[end] - d[a], 0.001);
            let overlap = low(s[end], d[end]) - high(s[a], d[a]);
            let delta = (d[a] + d[end]) * 0.5 - (s[a] + s[end]) * 0.5;
            f[1 - a] = high(overlap, 0.) / low(sw, dw);
            f[2 + a] = delta / med;
            f[4 + a] = high(-overlap, 0.) / med;
            f[7 - a] = dw / sw;
            for (j, x) in [s[a] - d[a], s[end] - d[end], delta]
                .into_iter()
                .enumerate()
            {
                f[8 + 3 * a + j] = if x.abs() < 0.5 * med { 1. } else { 0. };
            }
        }
    }
    Ok(())
}

// SGC rows are sorted, deduplicated and padded with -1. A hook may
// supply repeated edges so return the actual maximum after deduplication.
pub(super) fn neighbors(n: usize, indices: &[i64], width: usize, out: &mut [i64]) -> Result<i32> {
    let e = indices.len() / 2;
    let mut counts = vec![0usize; n];
    for i in 0..e {
        let (a, b) = (indices[i] as usize, indices[e + i]);
        if a >= n || b as usize >= n || counts[a] >= width {
            return Err(Error::Argument);
        }
        out[a * width + counts[a]] = b;
        counts[a] += 1;
    }
    let mut max = 1;
    for (row, len) in out.chunks_exact_mut(width).zip(counts) {
        row[..len].sort_unstable();
        let mut k = 0;
        for j in 0..len {
            if k == 0 || row[j] != row[k - 1] {
                row[k] = row[j];
                k += 1;
            }
        }
        max = max.max(k);
        row[k..].fill(-1);
    }
    Ok(max as i32)
}

pub(super) fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub(super) struct Groups<'a> {
    pub membership: &'a mut [i32],
    pub votes: &'a mut [[i32; 2]],
    pub rects: &'a mut [Rect],
}
impl Groups<'_> {
    pub(super) fn decode(
        &mut self,
        edges: &[i64],
        pred: &[i64],
        classes: &[i64],
        priority: &[i32],
        boxes: &[Rect],
    ) -> Result<i32> {
        let n = boxes.len();
        let mut parent: Vec<_> = (0..n).collect();
        for (j, &label) in pred.iter().enumerate() {
            let (a, b) = (edges[j] as usize, edges[pred.len() + j] as usize);
            if a >= n || b >= n {
                return Err(Error::Argument);
            }
            // The reverse prediction can disagree. Only the upper
            // triangle contributes to connected components.
            if a < b && label != 0 {
                let x = root(&mut parent, a);
                parent[x] = root(&mut parent, b);
            }
        }
        let mut ids = vec![usize::MAX; n];
        let mut counts = Vec::with_capacity(n);
        for (i, &class) in classes.iter().enumerate() {
            if !(0..11).contains(&class) {
                return Err(Error::Argument);
            }
            let id = &mut ids[root(&mut parent, i)];
            if *id == usize::MAX {
                *id = counts.len();
                counts.push([0usize; 11]);
                self.rects[*id] = boxes[i];
            } else {
                self.rects[*id] = union(self.rects[*id], boxes[i]);
            }
            self.membership[i] = *id as i32;
            counts[*id][class as usize] += 1;
        }
        for (c, v) in counts.iter().zip(&mut *self.votes) {
            let mut best = 0;
            let mut tie = false;
            for id in 1..11 {
                if c[id] > c[best] {
                    best = id;
                    tie = false;
                } else if c[id] == c[best] {
                    tie = true;
                    if priority[id] < priority[best] {
                        best = id;
                    }
                }
            }
            *v = [best as i32, if tie { best as i32 } else { -1 }];
        }
        Ok(counts.len() as i32)
    }
}

pub(super) fn lines(
    nodes: &[Rect],
    lines: &[Rect],
    best: &mut [i64],
    covered: &mut [u8],
    threads: i32,
) -> Result<()> {
    // Preserve argmax after FP32 division, including rounded ties. Pack
    // the coverage bit into the private result until the threads join.
    rows(
        best,
        threads,
        nodes.len() * lines.len() >= 500_000,
        |i, out| {
            let a = nodes[i];
            let area = high((a[2] - a[0]) * (a[3] - a[1]), 1e-6);
            let (mut top, mut pos) = (0., 0);
            for (j, b) in lines.iter().enumerate() {
                let dy = low(a[3], b[3]) - high(a[1], b[1]);
                if dy <= 0. {
                    continue;
                }
                let dx = low(a[2], b[2]) - high(a[0], b[0]);
                let ratio = high(dx, 0.) * dy / area;
                if ratio > top {
                    top = ratio;
                    pos = j
                }
            }
            *out = (pos as i64) * 2 + i64::from(top >= 0.5);
        },
    )?;
    for (id, flag) in best.iter_mut().zip(covered) {
        *flag = (*id & 1) as u8;
        *id >>= 1;
    }
    Ok(())
}
