//! Indexed directional search in source pixels and reverse margin search
//! in model coordinates. A Table crop shares both coordinate systems.
use super::{rows, Rect, Result};
const BLOCK: usize = 32;

#[derive(Clone, Copy)]
struct Hit {
    d: f32,
    id: i32,
}
const EMPTY: Hit = Hit {
    d: f32::INFINITY,
    id: -1,
};
impl Hit {
    #[inline]
    fn before(self, other: Hit) -> bool {
        self.d < other.d || (self.d == other.d && self.id < other.id)
    }
}

#[inline]
fn insert(best: &mut [Hit], d: f32, j: usize) {
    let hit = Hit { d, id: j as i32 };
    let mut at = best.len() - 1;
    if !hit.before(best[at]) {
        return;
    }
    while at > 0 && hit.before(best[at - 1]) {
        best[at] = best[at - 1];
        at -= 1;
    }
    best[at] = hit;
}
#[inline]
fn sq(x: f32) -> f32 {
    x * x
}

#[derive(Clone, Copy)]
struct BoxInfo {
    b: Rect,
    center: [f32; 2],
    lo: f32,
    hi: f32,
    id: usize,
}
impl BoxInfo {
    fn new(id: usize, b: Rect, gap: f32) -> Self {
        let pad = (b[3] - b[1]) * gap;
        Self {
            b,
            id,
            center: [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5],
            lo: b[1] - pad,
            hi: b[3] + pad,
        }
    }
}

struct Candidates {
    dir: [Hit; 7],
    near: [Hit; 4],
    band: [[Hit; 9]; 4],
}
impl Candidates {
    // Forward vertical distance uses the candidate top. The reverse
    // query uses its bottom. Stop only once both sides are out of range.
    fn vertical<const REV: bool>(&mut self, a: BoxInfo, order: &[BoxInfo], indexed: bool) {
        let k = if REV { 1 } else { 2 };
        let hits = if REV {
            &mut self.near[2..]
        } else {
            &mut self.dir[2..6]
        };
        let origin = a.b[if REV { 1 } else { 3 }];
        let coord = |b: &BoxInfo| b.b[if REV { 3 } else { 1 }];
        let mut r = if indexed {
            order.partition_point(|b| coord(b) < origin)
        } else {
            0
        };
        let mut l = r;
        while l > 0 || r < order.len() {
            let p = if l == 0
                || (r < order.len() && coord(&order[r]) - origin < origin - coord(&order[l - 1]))
            {
                r += 1;
                r - 1
            } else {
                l -= 1;
                l
            };
            let b = &order[p];
            let dy = sq(coord(b) - origin);
            if indexed && dy > hits[k - 1].d && dy > hits[2 * k - 1].d {
                break;
            }
            if b.id == a.id {
                continue;
            }
            let d = sq(b.b[0] - a.b[0]) + dy;
            if if REV {
                a.b[1] < b.b[1]
            } else {
                b.b[3] > a.b[3]
            } {
                insert(&mut hits[..k], d, b.id);
            }
            if if REV {
                a.b[3] > b.b[3]
            } else {
                b.b[1] < a.b[1]
            } {
                insert(&mut hits[k..], d, b.id);
            }
        }
    }

    #[inline]
    fn horizontal(&mut self, a: &BoxInfo, b: &BoxInfo, reverse: bool) {
        let (s, t, slots) = if reverse {
            (b, a, &mut self.near[..2])
        } else {
            (a, b, &mut self.dir[..2])
        };
        if t.center[1] >= s.lo && t.center[1] <= s.hi {
            let h = sq(t.b[0] - s.b[2]) + sq(t.b[1] - s.b[1]);
            if t.b[2] > s.b[2] && !reverse || reverse && t.b[0] < s.b[0] {
                insert(&mut slots[..1], h, b.id);
            }
            if t.b[0] < s.b[0] && !reverse || reverse && t.b[2] > s.b[2] {
                insert(&mut slots[1..], h, b.id);
            }
        }
    }
    #[inline]
    fn band(&mut self, a: &BoxInfo, b: &BoxInfo, axis: usize, k: usize, overlap: f32) {
        let l = 1 - axis;
        let r = l + 2;
        let width = a.b[r].min(b.b[r]) - a.b[l].max(b.b[l]);
        if width <= 0. {
            return;
        }
        let den = (a.b[r] - a.b[l]).min(b.b[r] - b.b[l]).max(1e-6);
        if width / den < overlap {
            return;
        }
        let d = b.center[axis] - a.center[axis];
        let side = axis * 2 + usize::from(d >= 0.);
        insert(&mut self.band[side][..=k], d.abs(), b.id);
    }
}

struct Order {
    points: Vec<BoxInfo>,
    // Bounds use padded y intervals or plain x intervals. Directional
    // and band tests both require intersection with the query interval.
    bounds: Vec<(f32, f32)>,
}
impl Order {
    fn new(points: &[BoxInfo], axis: usize, indexed: bool) -> Self {
        let mut points = points.to_vec();
        let mut bounds = Vec::new();
        if indexed {
            points.sort_unstable_by(|a, b| a.b[axis].total_cmp(&b.b[axis]));
            if axis < 2 {
                for block in points.chunks(BLOCK) {
                    let mut low = f32::INFINITY;
                    let mut high = f32::NEG_INFINITY;
                    for b in block {
                        let (l, h) = if axis == 0 {
                            (b.b[0], b.b[2])
                        } else {
                            (b.lo, b.hi)
                        };
                        low = low.min(l);
                        high = high.max(h);
                    }
                    bounds.push((low, high));
                }
            }
        }
        Self { points, bounds }
    }
    #[inline]
    fn visit(&self, lo: f32, hi: f32, mut f: impl FnMut(&BoxInfo)) {
        if self.bounds.is_empty() {
            self.points.iter().for_each(f);
        } else {
            for (block, &(start, end)) in self.points.chunks(BLOCK).zip(&self.bounds) {
                if start <= hi && end >= lo {
                    block.iter().for_each(&mut f)
                }
            }
        }
    }
}

struct Index {
    input: Vec<BoxInfo>,
    top: Order,
    left: Option<Order>,
    bottom: Option<Order>,
}
impl Index {
    fn new(b: &[Rect], gap: f32, indexed: bool, need_x: bool, reverse: bool) -> Self {
        let input: Vec<_> = b
            .iter()
            .enumerate()
            .map(|(i, &b)| BoxInfo::new(i, b, gap))
            .collect();
        let sorted = indexed && b.iter().all(|v| v[0] <= v[2] && v[1] <= v[3]);
        Self {
            top: Order::new(&input, 1, sorted),
            left: need_x.then(|| Order::new(&input, 0, sorted)),
            bottom: reverse.then(|| Order::new(&input, 3, sorted)),
            input,
        }
    }
    fn query<const FORWARD: bool, const REVERSE: bool>(
        &self,
        i: usize,
        k: usize,
        overlap: f32,
        h: &mut Candidates,
    ) {
        let a = &self.input[i];
        let sorted = !self.top.bounds.is_empty();
        if FORWARD {
            h.vertical::<false>(*a, &self.top.points, sorted);
        }
        if REVERSE {
            h.vertical::<true>(*a, &self.bottom.as_ref().unwrap().points, sorted);
        }
        self.top.visit(a.lo, a.hi, |b| {
            if b.id == i {
                return;
            }
            if FORWARD {
                h.horizontal(a, b, false)
            }
            if REVERSE {
                h.horizontal(a, b, true);
                if k > 0 {
                    h.band(a, b, 0, k, overlap)
                }
            }
        });
        if let Some(left) = &self.left {
            left.visit(a.b[0], a.b[2], |b| {
                if b.id == i {
                    return;
                }
                if FORWARD && b.b[3] > a.b[3] && b.center[0] >= a.b[0] && b.center[0] <= a.b[2] {
                    insert(&mut h.dir[6..], sq(b.b[1] - a.b[3]), b.id);
                }
                if REVERSE && k > 0 {
                    h.band(a, b, 1, k, overlap)
                }
            });
        }
    }
}

pub(super) struct Search {
    model: Index,
    source: Option<Index>,
    limit: i32,
    k: usize,
    overlap: f32,
}
#[derive(Clone)]
struct Row {
    keys: [i32; 39],
    used: usize,
    ties: u8,
    near: [Hit; 4],
}
impl Search {
    pub(super) fn new(
        src: &[Rect],
        b: &[Rect],
        gap: f32,
        limit: i32,
        k: usize,
        overlap: f32,
    ) -> Self {
        let indexed = b.len() >= 128 && gap >= 0.;
        let same = std::ptr::eq(src, b);
        Self {
            model: Index::new(b, gap, indexed, same || k > 0, true),
            source: (!same).then(|| Index::new(src, gap, indexed, true, false)),
            limit,
            k,
            overlap,
        }
    }
    pub(super) fn run(
        &self,
        threads: i32,
        keys: &mut [i32],
        ties: &mut [u8],
        dist: &mut [f32],
        index: &mut [i32],
    ) -> Result<i32> {
        let n = ties.len();
        let k = self.k;
        let mut result = vec![
            Row {
                keys: [0; 39],
                used: 0,
                ties: 0,
                near: [EMPTY; 4]
            };
            n
        ];
        rows(&mut result, threads, n >= 512, |i, row| {
            let mut h = Candidates {
                dir: [EMPTY; 7],
                near: [EMPTY; 4],
                band: [[EMPTY; 9]; 4],
            };
            if let Some(src) = &self.source {
                src.query::<true, false>(i, 0, 0., &mut h);
                self.model.query::<false, true>(i, k, self.overlap, &mut h);
            } else {
                self.model.query::<true, true>(i, k, self.overlap, &mut h);
            }
            row.near = h.near;
            let mut add = |j: i32| {
                let j = j as usize;
                row.keys[row.used] = (i.min(j) * n + i.max(j)) as i32;
                row.used += 1;
            };
            for d in h.dir {
                if d.id >= 0 && (i as i32 - d.id).abs() < self.limit {
                    add(d.id)
                }
            }
            for (side, band) in h.band.iter().enumerate() {
                // Only boundary ties need the original NumPy argsort.
                if k > 0 && band[k].id >= 0 && band[k].d == band[k - 1].d {
                    row.ties |= 1 << side;
                } else {
                    for hit in &band[..k] {
                        if hit.id >= 0 {
                            add(hit.id)
                        }
                    }
                }
            }
        })?;
        let mut at = 0;
        for (i, r) in result.iter().enumerate() {
            ties[i] = r.ties;
            keys[at..at + r.used].copy_from_slice(&r.keys[..r.used]);
            at += r.used;
            for (k, h) in r.near.iter().enumerate() {
                dist[k * n + i] = h.d;
                index[k * n + i] = h.id;
            }
        }
        Ok(at as i32)
    }
}
