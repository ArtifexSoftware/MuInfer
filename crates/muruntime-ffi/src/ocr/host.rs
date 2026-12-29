//! Private adapters for the combined Python pipeline. Standalone readers
//! call the same safe kernels directly, without crossing this ABI.
use super::{status, valid, Error, Input};
use std::slice;

/// # Safety
/// Image bytes must remain readable. Output must be exclusive, aligned
/// and cover exactly len FP32 values.
#[no_mangle]
pub unsafe extern "C" fn muocr_host_v1_pixels(
    image: *const Input,
    h: usize,
    w: usize,
    rows: usize,
    cols: usize,
    rec: u32,
    dst: *mut f32,
    len: usize,
) -> i32 {
    status(|| unsafe {
        if !valid(image) || !valid(dst) || rec > 1 || len > 3 * (1 << 26) || len == 0 {
            return Err(Error::Argument);
        }
        let source = (*image).view()?;
        source
            .pixels(
                [h, w],
                [rows, cols],
                rec == 1,
                slice::from_raw_parts_mut(dst, len),
            )
            .map_err(|_| Error::Tensor)?;
        Ok(0)
    })
}

/// # Safety
/// Provide a readable map of length len and disjoint writable arrays
/// with capacity rows of five integers and one double respectively.
#[no_mangle]
pub unsafe extern "C" fn muocr_host_v1_regions(
    data: *const f32,
    len: usize,
    h: usize,
    w: usize,
    stats: *mut [i32; 5],
    means: *mut f64,
    capacity: usize,
) -> i32 {
    status(|| unsafe {
        if !valid(data) || !valid(stats) || !valid(means) || len == 0 || len > 1 << 26 {
            return Err(Error::Argument);
        }
        let rows =
            muocr::regions([h, w], slice::from_raw_parts(data, len)).map_err(|_| Error::Tensor)?;
        if rows.len() > capacity {
            return Err(Error::Tensor);
        }
        for (i, r) in rows.iter().enumerate() {
            stats.add(i).write(r.stats);
            means.add(i).write(r.score);
        }
        Ok(rows.len() as i32)
    })
}

/// # Safety
/// Provide len FP32 inputs and two disjoint writable buffers of capacity
/// entries each. Each input row contains the complete recognition alphabet.
#[no_mangle]
pub unsafe extern "C" fn muocr_host_v1_ctc(
    data: *const f32,
    len: usize,
    ids: *mut i32,
    scores: *mut f32,
    capacity: usize,
) -> i32 {
    status(|| unsafe {
        if !valid(data) || !valid(ids) || !valid(scores) || len == 0 || len > 160 * muocr::CLASSES {
            return Err(Error::Argument);
        }
        let tokens = muocr::ctc(slice::from_raw_parts(data, len)).map_err(|_| Error::Tensor)?;
        if tokens.len() > capacity {
            return Err(Error::Tensor);
        }
        for (i, &(id, score)) in tokens.iter().enumerate() {
            ids.add(i).write(id as i32);
            scores.add(i).write(score);
        }
        Ok(tokens.len() as i32)
    })
}
