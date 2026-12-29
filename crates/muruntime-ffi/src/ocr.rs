//! Image API using existing MuRuntime sessions. The model host owns both packs.
mod host;
use super::{status, valid, Error, Kernel, Plan, Result, Session, Tensor};
use muocr::{Backend, Dictionary, Image, CLASSES};
use std::{ptr, slice, str};

pub struct Reader {
    det: *const Session,
    rec: *const Session,
    alphabet: Dictionary,
}

#[repr(C)]
pub struct Input {
    data: *const u8,
    bytes: usize,
    width: usize,
    height: usize,
    stride: usize,
    format: u32,
}

impl Input {
    unsafe fn view(&self) -> Result<Image<'_>> {
        if !valid(self.data) || self.format > 1 || self.bytes > isize::MAX as usize {
            return Err(Error::Argument);
        }
        Image::new(
            unsafe { slice::from_raw_parts(self.data, self.bytes) },
            self.width,
            self.height,
            self.stride,
            self.format == 1,
        )
        .map_err(|_| Error::Tensor)
    }
}

#[repr(C)]
pub struct Line {
    xy: [i32; 8],
    text: *const u8,
    bytes: usize,
    det_score: f64,
    rec_score: f64,
}

pub struct Output {
    view: Vec<Line>,
    _text: Vec<String>,
}

impl From<Vec<muocr::Line>> for Output {
    fn from(lines: Vec<muocr::Line>) -> Self {
        let mut view = Vec::with_capacity(lines.len());
        let mut strings = Vec::with_capacity(lines.len());
        for line in lines {
            let [x, y, r, b] = line.bounds.map(|v| v as i32);
            view.push(Line {
                xy: [x, y, r, y, r, b, x, b],
                text: if line.text.is_empty() {
                    ptr::null()
                } else {
                    line.text.as_ptr()
                },
                bytes: line.text.len(),
                det_score: line.det_score,
                rec_score: line.rec_score.into(),
            });
            strings.push(line.text);
        }
        Self {
            view,
            _text: strings,
        }
    }
}

use muocr::Error::Kernel as Failed;
impl Backend for Reader {
    fn infer(
        &self,
        rec: bool,
        n: usize,
        [h, w]: [usize; 2],
        data: &[f32],
    ) -> std::result::Result<Vec<f32>, muocr::Error> {
        let session = unsafe { &*if rec { self.rec } else { self.det } };
        let Kernel::Ocr(kernel) = &session.kernel else {
            return Err(Failed);
        };
        let mut x = Tensor {
            data: data.as_ptr().cast_mut(),
            rank: 4,
            dims: [1, 3, 1, 1, 0, 0],
            ..Default::default()
        };
        x.dims[0] = n.try_into().map_err(|_| Failed)?;
        x.dims[2] = h.try_into().map_err(|_| Failed)?;
        x.dims[3] = w.try_into().map_err(|_| Failed)?;
        x.elements = data.len().try_into().map_err(|_| Failed)?;
        session
            .plan
            .check_inputs(slice::from_ref(&x))
            .map_err(|_| Failed)?;
        let size = if rec { n * (w / 8) * CLASSES } else { h * w };
        let mut out = vec![0.; size];
        let mut dst = Tensor {
            data: out.as_mut_ptr(),
            elements: size as i32,
            ..Default::default()
        };
        unsafe { kernel.run(&x, &mut dst) }.map_err(|_| Failed)?;
        Ok(out)
    }
}

unsafe fn clear<T>(out: *mut *mut T) -> Result<()> {
    if !valid(out) {
        return Err(Error::Argument);
    }
    unsafe { out.write(ptr::null_mut()) };
    Ok(())
}

/// # Safety
/// Both verified sessions must remain live and immutable until destroy.
/// Supply readable UTF-8 metadata and an exclusive output slot.
#[no_mangle]
pub unsafe extern "C" fn muocr_v1_create(
    det: *const Session,
    rec: *const Session,
    chars: *const u8,
    bytes: usize,
    out: *mut *mut Reader,
) -> i32 {
    status(|| unsafe {
        clear(out)?;
        if !valid(det) || !valid(rec) || !valid(chars) || !(1..=65536).contains(&bytes) {
            return Err(Error::Argument);
        }
        if (*det).plan != Plan::Detection || (*rec).plan != Plan::Recognition {
            return Err(Error::Model);
        }
        let text = str::from_utf8(slice::from_raw_parts(chars, bytes)).map_err(|_| Error::Model)?;
        let reader = Reader {
            det,
            rec,
            alphabet: Dictionary::new(text).map_err(|_| Error::Model)?,
        };
        out.write(Box::into_raw(Box::new(reader)));
        Ok(0)
    })
}

/// # Safety
/// Reader, sessions, image descriptor and bytes must be live through the call.
/// The output slot must be writable and exclusive.
#[no_mangle]
pub unsafe extern "C" fn muocr_v1_run(
    reader: *const Reader,
    image: *const Input,
    out: *mut *mut Output,
) -> i32 {
    status(|| unsafe {
        clear(out)?;
        if !valid(reader) || !valid(image) {
            return Err(Error::Argument);
        }
        let image = (*image).view()?;
        let reader = &*reader;
        let lines = reader.alphabet.lines(reader, image).map_err(|e| match e {
            muocr::Error::Image => Error::Tensor,
            _ => Error::Kernel,
        })?;
        out.write(Box::into_raw(Box::new(Output::from(lines))));
        Ok(0)
    })
}

/// # Safety
/// Use distinct writable slots. The returned view borrows the live result.
#[no_mangle]
pub unsafe extern "C" fn muocr_v1_lines(
    result: *const Output,
    lines: *mut *const Line,
    count: *mut usize,
) -> i32 {
    status(|| unsafe {
        if !valid(result) || !valid(lines) || !valid(count) {
            return Err(Error::Argument);
        }
        let view = &(*result).view;
        lines.write(if view.is_empty() {
            ptr::null()
        } else {
            view.as_ptr()
        });
        count.write(view.len());
        Ok(0)
    })
}

/// # Safety
/// Caller owns this result exclusively and stops using all views.
#[no_mangle]
pub unsafe extern "C" fn muocr_v1_result_destroy(result: *mut Output) -> i32 {
    status(|| unsafe {
        if !valid(result) {
            return Err(Error::Argument);
        }
        drop(Box::from_raw(result));
        Ok(0)
    })
}

/// # Safety
/// Caller owns this live reader exclusively. The sessions are still caller-owned.
#[no_mangle]
pub unsafe extern "C" fn muocr_v1_destroy(reader: *mut Reader) -> i32 {
    status(|| unsafe {
        if !valid(reader) {
            return Err(Error::Argument);
        }
        drop(Box::from_raw(reader));
        Ok(0)
    })
}
