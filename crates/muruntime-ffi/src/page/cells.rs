//! Decode the pinned four-channel bidirectional Table graph. Preserve
//! directed observation order even when the surviving root is not the
//! smallest node in a cell.
use super::{
    cluster,
    features::{root, union},
    Error, Rect, Result,
};

pub(super) struct Output<'a> {
    pub membership: &'a mut [i32],
    pub rects: &'a mut [Rect],
    pub labels: &'a mut [i64],
    pub medians: &'a mut [i64],
}

impl Output<'_> {
    pub(super) fn decode(
        &mut self,
        b: &[Rect],
        edges: &[i64],
        prob: &[[f64; 4]],
        spans: &[i64],
        thr: &[f64],
    ) -> Result<i32> {
        let n = b.len();
        let e = prob.len();
        let h = e / 2;
        let mut parent: Vec<_> = (0..n).collect();
        let mut prev = None;
        let mean = |i: usize, k: usize| (prob[i][k] + prob[i + h][k]) * 0.5;
        for i in 0..h {
            let (a, d) = (edges[i], edges[e + i]);
            if a < 0
                || a >= d
                || d as usize >= n
                || edges[i + h] != d
                || edges[e + i + h] != a
                || prev.is_some_and(|p| p >= (a, d))
            {
                return Err(Error::Argument);
            }
            prev = Some((a, d));
            if mean(i, 0) > thr[0] {
                let x = root(&mut parent, a as usize);
                let y = root(&mut parent, d as usize);
                parent[y] = x;
            }
        }
        // np.unique numbers groups by sorted root, not discovery order.
        let mut ids = vec![0usize; n];
        let mut g = 0;
        for (i, &p) in parent.iter().enumerate() {
            if p == i {
                ids[i] = g;
                g += 1;
            }
        }
        let mut members = vec![Vec::new(); g];
        for (i, &r) in b.iter().enumerate() {
            let j = ids[root(&mut parent, i)];
            self.membership[i] = j as i32;
            self.rects[j] = if members[j].is_empty() {
                r
            } else {
                union(self.rects[j], r)
            };
            members[j].push(i);
        }
        // Python round on a half-integer is ties to even.
        let mut values = Vec::new();
        for (j, m) in members.iter().enumerate() {
            for k in 0..2 {
                values.clear();
                values.extend(m.iter().map(|&i| spans[n * k + i]));
                values.sort_unstable();
                let mid = (values[(m.len() - 1) / 2] as f64 + values[m.len() / 2] as f64) * 0.5;
                self.medians[n * k + j] = mid.round_ties_even().max(1.) as i64;
            }
        }
        let mut records = Vec::with_capacity(h);
        for i in 0..h {
            let (u, v) = (edges[i] as usize, edges[e + i] as usize);
            let (a, d) = (self.membership[u], self.membership[v]);
            if a == d {
                continue;
            }
            let (left, right, x, y) = if a < d { (a, d, u, v) } else { (d, a, v, u) };
            records.push((left * g as i32 + right, (x * n + y) as u32, i as u32));
        }
        // The secondary key reproduces the row-major FP64 bincount sum.
        records.sort_unstable();
        let (mut left, mut right, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        let mut sums = [Vec::new(), Vec::new()];
        for group in records.chunk_by(|a, b| a.0 == b.0) {
            let key = group[0].0;
            left.push(key / g as i32);
            right.push(key % g as i32);
            counts.push(group.len() as f64);
            for (k, s) in sums.iter_mut().enumerate() {
                s.push(
                    group
                        .iter()
                        .fold(0., |v, &(_, _, i)| v + mean(i as usize, k + 1)),
                );
            }
        }
        for (k, s) in sums.iter().enumerate() {
            cluster::merge(
                &left,
                &right,
                s,
                &counts,
                thr[k + 1],
                &mut self.labels[k * n..][..g],
            )?;
        }
        Ok(g as i32)
    }
}
