//! Eight-connected detector regions. Number components by first occupied
//! 2x2 block, then accumulate their probabilities in original raster order.
use super::{Error, MAX_PIXELS};

pub const MAX_REGIONS: usize = 1000;

#[derive(Debug, PartialEq)]
pub struct Component {
    /// Left, top, width, height and area, matching the host's stats table.
    pub stats: [i32; 5],
    pub score: f64,
}

// A block's four bits are TL, TR, BL, BR. Any occupied subset in a
// block is connected. Its upper bits hold a provisional component ID.
fn union(parents: &mut [u32], a: u32, b: u32) -> u32 {
    fn root(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            let next = p[p[i as usize] as usize];
            p[i as usize] = next;
            i = next;
        }
        i
    }
    if a == 0 || a == b {
        return b;
    }
    let a = root(parents, a);
    let b = root(parents, b);
    let first = a.min(b);
    parents[a.max(b) as usize] = first;
    first
}

fn dilate(map: &[f32], w: usize, y: usize, out: &mut [u8]) {
    let now = y * w;
    let prev = now.saturating_sub(w);
    // Include the preceding row. The two horizontally adjacent values
    // are combined while constructing the 2x2 mask below.
    for ((flag, &a), &b) in out[1..=w]
        .iter_mut()
        .zip(&map[now..now + w])
        .zip(&map[prev..prev + w])
    {
        *flag = u8::from((a > 0.3) | (b > 0.3));
    }
}

fn label(map: &[f32], h: usize, w: usize) -> (Vec<u32>, Vec<u32>, usize) {
    let cols = w.div_ceil(2);
    let mut blocks = vec![0u32; cols * h.div_ceil(2)];
    let mut parents = vec![0u32];
    let mut top = vec![0u8; cols * 2 + 1];
    let mut bottom = top.clone();
    for y in (0..h).step_by(2) {
        dilate(map, w, y, &mut top);
        if y + 1 < h {
            dilate(map, w, y + 1, &mut bottom);
        } else {
            bottom.fill(0);
        }
        let (before, rest) = blocks.split_at_mut((y / 2) * cols);
        let up = &before[before.len().saturating_sub(cols)..];
        let row = &mut rest[..cols];
        let mut left = 0;
        for (x, dst) in row.iter_mut().enumerate() {
            let j = 2 * x;
            let mut mask = (top[j] | top[j + 1])
                | ((top[j + 1] | top[j + 2]) << 1)
                | ((bottom[j] | bottom[j + 1]) << 2)
                | ((bottom[j + 1] | bottom[j + 2]) << 3);
            if j + 1 == w {
                mask &= 5;
            }
            if mask == 0 {
                left = 0;
                continue;
            }
            let mut id = if mask & 5 != 0 && left & 10 != 0 {
                left >> 4
            } else {
                0
            };
            if y != 0 && mask & 3 != 0 {
                if x != 0 && mask & 1 != 0 && up[x - 1] & 8 != 0 {
                    id = union(&mut parents, id, up[x - 1] >> 4);
                }
                if up[x] & 12 != 0 {
                    id = union(&mut parents, id, up[x] >> 4);
                }
                if x + 1 < cols && mask & 2 != 0 && up[x + 1] & 4 != 0 {
                    id = union(&mut parents, id, up[x + 1] >> 4);
                }
            }
            if id == 0 {
                id = parents.len() as u32;
                parents.push(id);
            }
            left = (id << 4) | u32::from(mask);
            *dst = left;
        }
    }
    // Every parent points backwards. Resolve and renumber in one pass,
    // retaining only the first 1000 IDs for scoring.
    let mut count = 0;
    for i in 1..parents.len() {
        let p = parents[i] as usize;
        parents[i] = if p == i {
            count += 1;
            count.min(MAX_REGIONS + 1) as u32
        } else {
            parents[p]
        };
    }
    (blocks, parents, count.min(MAX_REGIONS))
}

impl Component {
    fn empty() -> Self {
        Self {
            stats: [i32::MAX, i32::MAX, -1, -1, 0],
            score: 0.,
        }
    }
    #[inline]
    fn span(&mut self, x0: usize, x1: usize, y: usize) {
        let s = &mut self.stats;
        s[0] = s[0].min(x0 as i32);
        s[1] = s[1].min(y as i32);
        s[2] = s[2].max(x1 as i32);
        s[3] = y as i32;
        s[4] += (x1 - x0 + 1) as i32;
    }
}

/// The first entry describes the background, including the empty-background
/// sentinel used by the combined host. Its mean is always zero.
pub fn regions([h, w]: [usize; 2], map: &[f32]) -> Result<Vec<Component>, Error> {
    if h == 0 || w == 0 || h.saturating_mul(w) > MAX_PIXELS || map.len() != h * w {
        return Err(Error::Kernel);
    }
    let (blocks, ids, n) = label(map, h, w);
    let mut result: Vec<_> = (0..=n).map(|_| Component::empty()).collect();
    let cols = w.div_ceil(2);
    for (y, row) in map.chunks_exact(w).enumerate() {
        let pos = (y / 2) * cols;
        let shift = (y % 2) * 2;
        let mut start = 0;
        for (x, &block) in blocks[pos..pos + cols].iter().enumerate() {
            let bits = (block >> shift) & 3;
            if bits == 0 {
                continue;
            }
            let l = 2 * x + usize::from(bits == 2);
            let r = 2 * x + usize::from(bits != 1);
            if l > start {
                result[0].span(start, l - 1, y);
            }
            start = r + 1;
            let id = ids[(block >> 4) as usize] as usize;
            if id <= n {
                let component = &mut result[id];
                component.span(l, r, y);
                component.score += f64::from(row[l]);
                if r > l {
                    component.score += f64::from(row[r]);
                }
            }
        }
        if start < w {
            result[0].span(start, w - 1, y);
        }
    }
    for v in &mut result {
        let s = &mut v.stats;
        if s[4] == 0 {
            v.stats = [-1, i32::MAX, 0, 0, 0];
        } else {
            s[2] += 1 - s[0];
            s[3] += 1 - s[1];
            v.score /= f64::from(s[4]);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagonals_and_odd_borders() {
        let mut p = [0.; 25];
        p[0] = 1.;
        p[12] = 1.;
        p[24] = 1.;
        let v = regions([5, 5], &p).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v[1].stats, [0, 0, 5, 5, 9]);
        assert_eq!(v[1].score, 3. / 9.);
        assert_eq!(v[0].stats, [0, 0, 5, 5, 16]);
        assert!(regions([1, 2], &p).is_err());
        assert_eq!(regions([1, 1], &[0.3]).unwrap().len(), 1);
    }
    #[test]
    fn block_order_and_late_merge() {
        let mut p = [0.; 60];
        p[7] = 1.;
        p[10] = 1.;
        let v = regions([6, 10], &p).unwrap();
        assert_eq!(v[1].stats, [0, 1, 2, 2, 4]);
        assert_eq!(v[2].stats, [7, 0, 2, 2, 4]);
        p[20..28].fill(1.);
        assert_eq!(regions([6, 10], &p).unwrap().len(), 2);
    }
    #[test]
    fn candidate_limit() {
        let mut p = vec![0.; 100 * 100];
        for y in (0..100).step_by(3) {
            for x in (0..100).step_by(3) {
                p[100 * y + x] = 1.;
            }
        }
        let v = regions([100, 100], &p).unwrap();
        assert_eq!(v.len(), 1001);
        assert_eq!(v[1000].stats, [39, 87, 2, 2, 4]);
    }
}
