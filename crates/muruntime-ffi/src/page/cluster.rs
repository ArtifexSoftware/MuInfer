//! Sparse average linkage. An indexed max heap and two intrusive
//! adjacency chains per link keep storage linear in live input size.
use super::{Error, Result};

const NONE: u32 = u32::MAX;
#[derive(Clone, Copy)]
struct Link {
    ends: [u32; 2],
    prev: [u32; 2],
    next: [u32; 2],
    pos: usize,
    sum: f64,
    count: f64,
    score: f64,
}
impl Link {
    fn side(self, v: u32) -> usize {
        usize::from(self.ends[1] == v)
    }
    fn other(self, v: u32) -> u32 {
        self.ends[1 - self.side(v)]
    }
    fn better(&self, b: &Link) -> bool {
        self.score > b.score || (self.score == b.score && self.ends < b.ends)
    }
}

struct Graph {
    links: Vec<Link>,
    heap: Vec<u32>,
    first: Vec<u32>,
}
impl Graph {
    fn put(&mut self, pos: usize, id: u32) {
        self.heap[pos] = id;
        self.links[id as usize].pos = pos;
    }
    fn sift(&mut self, mut pos: usize, id: u32) {
        let link = self.links[id as usize];
        while pos > 0 {
            let p = (pos - 1) / 2;
            let other = self.heap[p];
            if !link.better(&self.links[other as usize]) {
                break;
            }
            self.put(pos, other);
            pos = p;
        }
        while 2 * pos + 1 < self.heap.len() {
            let mut c = 2 * pos + 1;
            if c + 1 < self.heap.len()
                && self.links[self.heap[c + 1] as usize].better(&self.links[self.heap[c] as usize])
            {
                c += 1
            }
            let other = self.heap[c];
            if !self.links[other as usize].better(&link) {
                break;
            }
            self.put(pos, other);
            pos = c;
        }
        self.put(pos, id);
    }
    fn discard(&mut self, id: u32) {
        let pos = self.links[id as usize].pos;
        let last = self.heap.pop().unwrap();
        if pos < self.heap.len() {
            self.sift(pos, last)
        }
    }
    fn attach(&mut self, id: u32, a: u32, b: u32) {
        let ends = [a.min(b), a.max(b)];
        self.links[id as usize].ends = ends;
        for (side, v) in ends.into_iter().enumerate() {
            let old = std::mem::replace(&mut self.first[v as usize], id);
            let p = &mut self.links[id as usize];
            p.prev[side] = NONE;
            p.next[side] = old;
            if old != NONE {
                let old = &mut self.links[old as usize];
                old.prev[old.side(v)] = id;
            }
        }
    }
    fn detach(&mut self, id: u32) {
        let p = self.links[id as usize];
        for (side, v) in p.ends.into_iter().enumerate() {
            let (prev, next) = (p.prev[side], p.next[side]);
            if prev == NONE {
                self.first[v as usize] = next;
            } else {
                let x = &mut self.links[prev as usize];
                x.next[x.side(v)] = next;
            }
            if next != NONE {
                let x = &mut self.links[next as usize];
                x.prev[x.side(v)] = prev;
            }
        }
    }
    fn mark(&self, v: u32, lookup: &mut [u32], clear: bool) {
        let mut id = self.first[v as usize];
        while id != NONE {
            let l = self.links[id as usize];
            lookup[l.other(v) as usize] = if clear { NONE } else { id };
            id = l.next[l.side(v)];
        }
    }
    fn combine(&mut self, a: u32, b: u32, lookup: &mut [u32]) {
        self.mark(a, lookup, false);
        while self.first[b as usize] != NONE {
            let id = self.first[b as usize];
            let link = self.links[id as usize];
            let other = link.other(b);
            self.detach(id);
            let kept = lookup[other as usize];
            if kept == NONE {
                self.attach(id, a, other);
                self.sift(link.pos, id);
            } else {
                self.discard(id);
                let k = &mut self.links[kept as usize];
                k.sum += link.sum;
                k.count += link.count;
                k.score = k.sum / k.count;
                let pos = k.pos;
                self.sift(pos, kept);
            }
        }
        self.mark(a, lookup, true);
    }
}

pub(super) fn merge(
    left: &[i32],
    right: &[i32],
    sums: &[f64],
    counts: &[f64],
    threshold: f64,
    labels: &mut [i64],
) -> Result<()> {
    let n = labels.len();
    let m = left.len();
    let mut g = Graph {
        links: Vec::new(),
        heap: Vec::new(),
        first: vec![NONE; n],
    };
    g.links.try_reserve_exact(m).map_err(|_| Error::Kernel)?;
    g.heap.try_reserve_exact(m).map_err(|_| Error::Kernel)?;
    let mut previous = None;
    for i in 0..m {
        let (a, b) = (left[i], right[i]);
        let (sum, count) = (sums[i], counts[i]);
        if a < 0
            || a >= b
            || b as usize >= n
            || !sum.is_finite()
            || !count.is_finite()
            || count <= 0.
            || previous.is_some_and(|p| p >= (a, b))
        {
            return Err(Error::Argument);
        }
        previous = Some((a, b));
        let id = i as u32;
        g.links.push(Link {
            ends: [0; 2],
            prev: [NONE; 2],
            next: [NONE; 2],
            pos: i,
            sum,
            count,
            score: sum / count,
        });
        g.attach(id, a as u32, b as u32);
        g.heap.push(id);
        g.sift(i, id);
    }
    let mut lookup = vec![NONE; n];
    for (i, l) in labels.iter_mut().enumerate() {
        *l = i as i64;
    }
    while let Some(&id) = g.heap.first() {
        let best = g.links[id as usize];
        if best.score <= threshold {
            break;
        }
        let [a, b] = best.ends;
        labels[b as usize] = a as i64;
        g.discard(id);
        g.detach(id);
        g.combine(a, b, &mut lookup);
    }
    // Smaller roots survive, so every parent already has its compact ID.
    let mut next = 0;
    for i in 0..n {
        let parent = labels[i] as usize;
        labels[i] = if parent == i {
            next += 1;
            next - 1
        } else {
            labels[parent]
        };
    }
    Ok(())
}
