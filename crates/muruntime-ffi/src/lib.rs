//! Versioned C entry points for built-in layout, OCR and external kernels.
#![deny(unsafe_op_in_unsafe_fn)]
// Shared kernels use unsafe calls to target-feature functions on x86.
#![cfg_attr(not(mr_avx2), allow(unused_unsafe))]
#[cfg(mr_avx2)]
use std::arch::x86_64 as lanes;
mod cnn;
#[cfg(any(target_arch = "aarch64", target_os = "macos"))]
mod erf;
#[cfg(any(target_arch = "aarch64", target_os = "macos"))]
use erf::erf;
#[cfg(not(any(target_arch = "aarch64", target_os = "macos")))]
#[inline]
fn erf(x: f32) -> f32 {
    #[cfg_attr(all(target_os = "linux", not(target_env = "musl")), link(name = "m"))]
    extern "C" {
        fn erff(x: f32) -> f32;
    }
    // SAFETY: libm takes and returns scalar FP32 values.
    unsafe { erff(x) }
}
mod kernels;
#[cfg(not(mr_avx2))]
mod lanes;
mod library;
mod ocr;
mod page;
mod plan;
mod stage1;
mod stage2;
mod table;
mod workers;

use kernels::Kernel;
use library::Library;
use muruntime_core::{elements, MAX_RANK};

fn cpu_supported() -> bool {
    !cfg!(mr_avx2) || muruntime_core::cpu_supported()
}

/// 0 = portable FP32, 1 = AVX2 with FMA. Safe to query before creating a session.
#[no_mangle]
pub extern "C" fn mr_v1_cpu_profile() -> u32 {
    u32::from(cfg!(mr_avx2))
}
/// Safe to query on a baseline CPU before calling any SIMD kernel.
#[no_mangle]
pub extern "C" fn mr_v1_cpu_supported() -> u32 {
    u32::from(cpu_supported())
}
use plan::Plan;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU8, Ordering};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Error {
    Argument = -1,
    Cpu = -2,
    Library = -3,
    Model = -4,
    Tensor = -5,
    Busy = -6,
    Kernel = -7,
    Panic = -8,
}
type Result<T> = std::result::Result<T, Error>;

fn status(f: impl FnOnce() -> Result<i32> + std::panic::UnwindSafe) -> i32 {
    match std::panic::catch_unwind(f) {
        Ok(Ok(code)) => code,
        Ok(Err(e)) => e as i32,
        Err(_) => Error::Panic as i32,
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Tensor {
    data: *mut f32,
    rank: i32,
    dims: [i32; MAX_RANK],
    elements: i32,
    reserved: *mut c_void,
}

fn valid<T>(p: *const T) -> bool {
    !p.is_null() && p.is_aligned()
}

impl Tensor {
    fn matches(&self, shape: &[i32]) -> bool {
        self.rank as usize == shape.len() && self.dims[..shape.len()] == *shape
    }

    fn check_input(&self) -> Result<()> {
        let dims = self.dims.get(..self.rank as usize).ok_or(Error::Tensor)?;
        if !valid(self.data)
            || !self.reserved.is_null()
            || dims.iter().any(|&d| d > 1_000_000)
            || elements(dims) != Some(self.elements as usize)
        {
            return Err(Error::Tensor);
        }
        Ok(())
    }

    fn check_empty(outputs: &[Self]) -> Result<()> {
        if outputs
            .iter()
            .any(|t| !t.data.is_null() || t.elements != 0 || !t.reserved.is_null())
        {
            return Err(Error::Tensor);
        }
        Ok(())
    }

    fn check_binding(outputs: &[Self], supported: bool, sizes: &[i32; 16]) -> Result<bool> {
        if !outputs.iter().any(|t| !t.data.is_null() || t.elements != 0) {
            return Ok(false);
        }
        if !supported {
            return Err(Error::Tensor);
        }
        for (t, &n) in outputs.iter().zip(sizes) {
            t.check_destination(n)?;
        }
        Ok(true)
    }

    fn check_destination(&self, n: i32) -> Result<()> {
        if self.elements != n || (n != 0 && !valid(self.data)) || !self.reserved.is_null() {
            return Err(Error::Tensor);
        }
        Ok(())
    }
}

const IDLE: u8 = 0;
const RUNNING: u8 = 1;
const BORROWED: u8 = 2;

pub struct Session {
    plan: Plan,
    state: AtomicU8,
    kernel: Kernel,
    // Fields drop in declaration order. Unload only after vg_destroy.
    _library: Option<Library>,
}

struct RunGuard<'a>(&'a AtomicU8);
impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        self.0.store(IDLE, Ordering::Release);
    }
}

#[no_mangle]
pub extern "C" fn mr_abi_version() -> u32 {
    1
}

/// Return the built-in pack contract, or NULL for an unsupported plan.
#[no_mangle]
pub extern "C" fn mr_v1_ocr_abi(plan: u32) -> *const c_char {
    match Plan::parse(plan) {
        Ok(p @ (Plan::Detection | Plan::Recognition)) => {
            cnn::contract(p == Plan::Recognition).0.as_ptr()
        }
        _ => ptr::null(),
    }
}

/// Built-in Stage 1 pack contract, NULL for other plans.
#[no_mangle]
pub extern "C" fn mr_v1_stage1_abi(plan: u32) -> *const c_char {
    match Plan::parse(plan) {
        Ok(p @ (Plan::MediumCnn | Plan::SmallCnn)) => stage1::contract(p).as_ptr(),
        _ => ptr::null(),
    }
}

/// Built-in Stage 2 pack contract, NULL for other plans.
#[no_mangle]
pub extern "C" fn mr_v1_stage2_abi(plan: u32) -> *const c_char {
    match Plan::parse(plan) {
        Ok(p @ (Plan::MediumGnn | Plan::Sgc)) => stage2::contract(p).as_ptr(),
        _ => ptr::null(),
    }
}

/// The built-in Table model shares the medium layout pack.
#[no_mangle]
pub extern "C" fn mr_v1_table_abi(plan: u32) -> *const c_char {
    match Plan::parse(plan) {
        Ok(Plan::Table) => table::contract().as_ptr(),
        _ => ptr::null(),
    }
}

/// # Safety
/// Use NULL for built-in models, or a trusted, absolute UTF-8 path.
/// Supply a NUL-terminated ABI string. The
/// verified weights must remain immutable and alive until session destruction.
/// The output slot must be writable and exclusive.
#[no_mangle]
pub unsafe extern "C" fn mr_v1_session_create(
    engine: *const c_char,
    plan: u32,
    abi: *const c_char,
    weights: *const f32,
    bytes: usize,
    threads: u32,
    mode: u32,
    out: *mut *mut Session,
) -> i32 {
    status(|| {
        if !valid(out) {
            return Err(Error::Argument);
        }
        unsafe { out.write(ptr::null_mut()) };
        if !valid(abi) || !valid(weights) || !(1..=1024).contains(&threads) {
            return Err(Error::Argument);
        }
        let plan = Plan::parse(plan)?;
        plan.check_config(bytes, mode)?;
        let abi = unsafe { CStr::from_ptr(abi) };
        if abi.to_bytes().len() != 64 || !abi.to_bytes().iter().all(u8::is_ascii_hexdigit) {
            return Err(Error::Model);
        }
        if !cpu_supported() || (!engine.is_null() && !muruntime_core::cpu_supported()) {
            return Err(Error::Cpu);
        }
        let (kernel, library) = if engine.is_null() {
            (
                Kernel::builtin(plan, abi, weights, bytes, threads as usize, mode)?,
                None,
            )
        } else {
            let library = Library::open(unsafe { CStr::from_ptr(engine) })?;
            let kernel =
                unsafe { Kernel::load(&library, plan, abi, weights, bytes, threads as i32, mode) }?;
            (kernel, Some(library))
        };
        let session = Box::new(Session {
            plan,
            state: AtomicU8::new(IDLE),
            kernel,
            _library: library,
        });
        unsafe { out.write(Box::into_raw(session)) };
        Ok(0)
    })
}

/// # Safety
/// Handle must be live. Arrays must have the stated lengths. Provide
/// initialized descriptors, readable inputs and exclusive writable output
/// buffers. Keep inputs live until any borrowed output is released.
#[no_mangle]
pub unsafe extern "C" fn mr_v1_run(
    session: *mut Session,
    inputs: *const Tensor,
    nin: usize,
    outputs: *mut Tensor,
    nout: usize,
) -> i32 {
    status(|| {
        if !valid(session) || !valid(inputs) || !valid(outputs) {
            return Err(Error::Argument);
        }
        let s = unsafe { &*session };
        if s.plan.counts() != (nin, nout) {
            return Err(Error::Tensor);
        }
        let inputs = unsafe { std::slice::from_raw_parts(inputs, nin) };
        let outputs = unsafe { std::slice::from_raw_parts_mut(outputs, nout) };
        s.plan.check_inputs(inputs)?;
        match &s.kernel {
            graph @ (Kernel::Graph(_)
            | Kernel::Stage1(_)
            | Kernel::Stage2(_)
            | Kernel::Table(_)) => {
                s.state
                    .compare_exchange(IDLE, RUNNING, Ordering::Acquire, Ordering::Relaxed)
                    .map_err(|_| Error::Busy)?;
                let guard = RunGuard(&s.state);
                let borrowed = match graph {
                    Kernel::Graph(g) => unsafe { g.run(s.plan, inputs, outputs) }?,
                    Kernel::Stage1(g) => unsafe { g.run(&inputs[0], outputs) }?,
                    Kernel::Stage2(g) => unsafe { g.run(inputs, outputs) }?,
                    Kernel::Table(g) => unsafe { g.run(inputs, outputs) }?,
                    _ => unreachable!(),
                };
                if borrowed {
                    std::mem::forget(guard);
                    s.state.store(BORROWED, Ordering::Release);
                    return Ok(1);
                }
            }
            Kernel::Ocr(ocr) => unsafe { ocr.run(&inputs[0], &mut outputs[0])? },
        }
        Ok(0)
    })
}

/// # Safety
/// Only the owner of the session's current borrowed output may release it.
/// No thread may access a view after this call.
#[no_mangle]
pub unsafe extern "C" fn mr_v1_result_release(session: *mut Session) -> i32 {
    status(|| {
        if !valid(session) {
            return Err(Error::Argument);
        }
        unsafe { &*session }
            .state
            .compare_exchange(BORROWED, IDLE, Ordering::AcqRel, Ordering::Relaxed)
            .map_err(|_| Error::Argument)?;
        Ok(0)
    })
}

/// # Safety
/// Caller guarantees exclusive handle access. Destroy a live session once.
#[no_mangle]
pub unsafe extern "C" fn mr_v1_session_destroy(session: *mut Session) -> i32 {
    status(|| {
        if !valid(session) {
            return Err(Error::Argument);
        }
        if unsafe { &*session }.state.load(Ordering::Acquire) != IDLE {
            return Err(Error::Busy);
        }
        unsafe { drop(Box::from_raw(session)) };
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_abi() {
        assert_eq!(std::mem::size_of::<Tensor>(), 48);
        assert_eq!(std::mem::offset_of!(Tensor, reserved), 40);
        assert_eq!(std::mem::offset_of!(Tensor, elements), 36);
        assert_eq!(mr_abi_version(), 1);
        assert_eq!(status(|| panic!("test unwind")), Error::Panic as i32);
    }

    #[test]
    fn invalid_session_inputs() {
        let mut out = ptr::dangling_mut();
        assert_eq!(
            unsafe {
                mr_v1_session_create(ptr::null(), 0, ptr::null(), ptr::null(), 0, 1, 0, &mut out)
            },
            -1
        );
        assert!(out.is_null());
        assert_eq!(unsafe { mr_v1_session_destroy(out) }, -1);
        assert_eq!(unsafe { mr_v1_result_release(out) }, -1);
    }

    #[test]
    fn exact_shapes_and_lengths() {
        let data = [0f32; 48 * 8 * 3];
        let mut t = Tensor {
            data: data.as_ptr().cast_mut(),
            rank: 4,
            dims: [1, 3, 48, 8, 0, 0],
            elements: data.len() as i32,
            ..Tensor::default()
        };
        assert!(Plan::Recognition.check_inputs(&[t]).is_ok());
        assert!(Plan::Detection.check_inputs(&[t]).is_err());
        t.elements -= 1;
        assert!(Plan::Recognition.check_inputs(&[t]).is_err());
        t.rank = 7;
        assert!(t.check_input().is_err());
        assert!(Plan::SmallCnn.check_config(4_902_336, 2).is_err());
        assert!(Plan::MediumGnn.check_config(4_902_336, 1).is_err());
    }
}
