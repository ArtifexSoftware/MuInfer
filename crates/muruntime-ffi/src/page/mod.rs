//! Numeric page operations for the versioned ViGraph host. All inputs are
//! borrowed and all outputs belong to the caller. No PDF or Python objects.
mod cells;
mod cluster;
mod features;
mod graph;
mod pixels;

use crate::{status, valid, Error, Result};
type Rect = [f32; 4];

fn count(n: i32) -> Result<usize> {
    if !(0..=46340).contains(&n) {
        return Err(Error::Argument);
    }
    Ok(n as usize)
}

fn edge_count(n: usize, e: i32) -> Result<usize> {
    if e as usize > n * n {
        return Err(Error::Argument);
    }
    Ok(e as usize)
}

// SAFETY: each private ABI entry below specifies lengths from checked
// dimensions. As for mr_v1_run, the caller guarantees readable inputs,
// exclusive writable outputs, and valid lifetimes until the call returns.
unsafe fn input<'a, T>(p: *const T, n: usize) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if !valid(p) {
        return Err(Error::Argument);
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}

unsafe fn output<'a, T>(p: *mut T, n: usize) -> Result<&'a mut [T]> {
    if n == 0 {
        return Ok(&mut []);
    }
    if !valid(p) {
        return Err(Error::Argument);
    }
    // NumPy empty buffers are uninitialized. All destinations here consist
    // of integer or floating point scalars for which zero is valid.
    unsafe {
        p.write_bytes(0, n);
        Ok(std::slice::from_raw_parts_mut(p, n))
    }
}

// Partition by query row. Each call uses the owning deployment's budget,
// independent of other workers, the calling thread and OpenMP.
fn rows<T: Send>(
    dst: &mut [T],
    threads: i32,
    parallel: bool,
    f: impl Fn(usize, &mut T) + Sync,
) -> Result<()> {
    if !(1..=1024).contains(&threads) {
        return Err(Error::Argument);
    }
    let apply = |start: usize, part: &mut [T]| {
        for (i, row) in part.iter_mut().enumerate() {
            f(start + i, row);
        }
    };
    if threads == 1 || !parallel || dst.len() < 2 {
        apply(0, dst);
        return Ok(());
    }
    let limit = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(threads as usize);
    let width = dst.len().div_ceil(limit);
    std::thread::scope(|scope| {
        let (head, rest) = dst.split_at_mut(width);
        for (j, part) in rest.chunks_mut(width).enumerate() {
            let start = (j + 1) * width;
            let work = &apply;
            std::thread::Builder::new()
                .spawn_scoped(scope, move || work(start, part))
                .map_err(|_| Error::Kernel)?;
        }
        apply(0, head);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn mr_v1_doc_abi() -> u32 {
    1
}

// Paired Table observations, four channels per direction. Inputs for
// spans and thresholds use [2,N] and [3]. The group count is returned.
#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_cells(
    n: i32,
    e: i32,
    b: *const Rect,
    edges: *const i64,
    prob: *const f64,
    spans: *const i64,
    thresholds: *const f64,
    membership: *mut i32,
    rects: *mut Rect,
    labels: *mut i64,
    medians: *mut i64,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let e = edge_count(n, e)?;
        if e % 2 != 0 {
            return Err(Error::Argument);
        }
        let mut dst = cells::Output {
            membership: output(membership, n)?,
            rects: output(rects, n)?,
            labels: output(labels, 2 * n)?,
            medians: output(medians, 2 * n)?,
        };
        dst.decode(
            input(b, n)?,
            input(edges, 2 * e)?,
            input(prob.cast(), e)?,
            input(spans, 2 * n)?,
            input(thresholds, 3)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_image(
    src: *const u8,
    w: i32,
    h: i32,
    out: *mut f32,
    side: i32,
) -> i32 {
    status(|| unsafe {
        if !(1..=1_000_000).contains(&w)
            || !(1..=1_000_000).contains(&h)
            || !matches!(side, 200 | 250)
        {
            return Err(Error::Argument);
        }
        let (w, h, d) = (w as usize, h as usize, side as usize);
        pixels::image(input(src.cast(), w * h)?, w, h, output(out, d * d)?, d);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_gray(
    src: *const u8,
    pixels: i32,
    out: *mut u8,
    trunc: i32,
) -> i32 {
    status(|| unsafe {
        if pixels < 0 || !matches!(trunc, 0 | 1) {
            return Err(Error::Argument);
        }
        let n = pixels as usize;
        pixels::gray(input(src.cast(), n)?, output(out, n)?, trunc != 0);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_text(
    codes: *const u8,
    length: i32,
    n: i32,
    out: *mut f32,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        if length < n as i32 {
            return Err(Error::Argument);
        }
        pixels::text(input(codes, length as usize)?, output(out.cast(), n)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_graph(
    src: *const Rect,
    b: *const Rect,
    n: i32,
    gap: f32,
    limit: i32,
    k: i32,
    overlap: f32,
    keys: *mut i32,
    ties: *mut u8,
    dist: *mut f32,
    index: *mut i32,
    threads: i32,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        if !(0..=8).contains(&k) || !gap.is_finite() || !overlap.is_finite() {
            return Err(Error::Argument);
        }
        let k = k as usize;
        let search = graph::Search::new(input(src, n)?, input(b, n)?, gap, limit, k, overlap);
        search.run(
            threads,
            output(keys, (7 + 4 * k) * n)?,
            output(ties, n)?,
            output(dist, 4 * n)?,
            output(index, 4 * n)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_geometry(
    n: i32,
    b: *const Rect,
    dist: *const f32,
    index: *const i32,
    w: f32,
    h: f32,
    margin: *mut f32,
    features: *mut f32,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        features::geometry(
            input(b, n)?,
            input(dist, 4 * n)?,
            input(index, 4 * n)?,
            [w, h],
            output(margin, 4 * n)?,
            output(features.cast(), 4 * n)?,
        )?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_table_edges(
    n: i32,
    e: i32,
    b: *const Rect,
    edges: *const i64,
    out: *mut f32,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let e = edge_count(n, e)?;
        features::edges(input(b, n)?, input(edges, 2 * e)?, output(out.cast(), e)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_groups(
    n: i32,
    e: i32,
    edges: *const i64,
    pred: *const i64,
    classes: *const i64,
    priority: *const i32,
    b: *const Rect,
    membership: *mut i32,
    votes: *mut i32,
    rects: *mut Rect,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let e = edge_count(n, e)?;
        let mut groups = features::Groups {
            membership: output(membership, n)?,
            votes: output(votes.cast(), n)?,
            rects: output(rects, n)?,
        };
        groups.decode(
            input(edges, 2 * e)?,
            input(pred, e)?,
            input(classes, n)?,
            input(priority, 11)?,
            input(b, n)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_lines(
    n: i32,
    m: i32,
    nodes: *const Rect,
    lines: *const Rect,
    best: *mut i64,
    covered: *mut u8,
    threads: i32,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let m = count(m)?;
        if m == 0 {
            return Err(Error::Argument);
        }
        features::lines(
            input(nodes, n)?,
            input(lines, m)?,
            output(best, n)?,
            output(covered, n)?,
            threads,
        )?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_cluster(
    n: i32,
    m: i32,
    left: *const i32,
    right: *const i32,
    sums: *const f64,
    counts: *const f64,
    threshold: f64,
    labels: *mut i64,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        if m as usize > n * n.saturating_sub(1) / 2 {
            return Err(Error::Argument);
        }
        let m = m as usize;
        cluster::merge(
            input(left, m)?,
            input(right, m)?,
            input(sums, m)?,
            input(counts, m)?,
            threshold,
            output(labels, n)?,
        )?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_neighbors(
    n: i32,
    e: i32,
    edges: *const i64,
    width: i32,
    out: *mut i64,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let e = edge_count(n, e)?;
        if width <= 0 || width > e.max(1) as i32 || n * width as usize > i32::MAX as usize {
            return Err(Error::Argument);
        }
        features::neighbors(
            n,
            input(edges, e * 2)?,
            width as usize,
            output(out, n * width as usize)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn mr_v1_doc_union(
    n: i32,
    e: i32,
    b: *const Rect,
    edges: *const i64,
    out: *mut Rect,
) -> i32 {
    status(|| unsafe {
        let n = count(n)?;
        let e = edge_count(n, e)?;
        let boxes = input(b, n)?;
        let edges = input(edges, 2 * e)?;
        for (i, r) in output(out, e)?.iter_mut().enumerate() {
            *r = features::union(
                *boxes.get(edges[i] as usize).ok_or(Error::Argument)?,
                *boxes.get(edges[i + e] as usize).ok_or(Error::Argument)?,
            );
        }
        Ok(0)
    })
}
