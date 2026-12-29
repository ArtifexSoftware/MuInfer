//! Built-in kernel selection and the private vg_* interface.
//! Never let an engine block owner escape through the public tensor descriptor.
use crate::{cnn, library::Library, plan::Plan, Error, Result, Tensor};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

type Context = *mut c_void;
type Abi = unsafe extern "C" fn() -> *const c_char;
type Create = unsafe extern "C" fn(*const c_char, i32, *const f32, usize, i32) -> Context;
type Mode = unsafe extern "C" fn(Context, i32);
type Run = unsafe extern "C" fn(Context, *const Tensor, *mut Tensor, *const Tensor) -> i32;
type Destroy = unsafe extern "C" fn(Context);
type OcrAbi = unsafe extern "C" fn(i32) -> *const c_char;
type OcrRun = unsafe extern "C" fn(
    i32,
    *const c_char,
    *const f32,
    usize,
    *const f32,
    i32,
    i32,
    i32,
    i32,
    *mut f32,
    usize,
) -> i32;

pub struct Graph {
    ctx: Context,
    run: Run,
    destroy: Destroy,
    bind: bool,
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.ctx) }
    }
}

enum Backend {
    Builtin(cnn::Network),
    External {
        run: OcrRun,
        abi: CString,
        threads: i32,
    },
}

pub struct Ocr {
    backend: Backend,
    rec: bool,
    weights: *const f32,
    bytes: usize,
}

pub enum Kernel {
    Graph(Graph),
    Stage1(Box<crate::stage1::Network>),
    Stage2(Box<crate::stage2::Network>),
    Table(Box<crate::table::Network>),
    Ocr(Ocr),
}

impl Kernel {
    pub fn builtin(
        plan: Plan,
        abi: &CStr,
        weights: *const f32,
        bytes: usize,
        threads: usize,
        mode: u32,
    ) -> Result<Self> {
        use Plan::*;
        // check_config already checked the weight length and execution mode.
        let check = |expected: &CStr| (expected == abi).then_some(()).ok_or(Error::Model);
        let optimized = mode == 1;
        Ok(match plan {
            MediumCnn | SmallCnn => {
                check(crate::stage1::contract(plan))?;
                let net = crate::stage1::Network::new(plan, weights, bytes, threads, optimized);
                Self::Stage1(Box::new(net))
            }
            MediumGnn | Sgc => {
                check(crate::stage2::contract(plan))?;
                let net = crate::stage2::Network::new(plan, weights, bytes, threads, optimized);
                Self::Stage2(Box::new(net))
            }
            Table => {
                check(crate::table::contract())?;
                Self::Table(Box::new(crate::table::Network::new(
                    weights, bytes, threads, mode,
                )))
            }
            Detection | Recognition => {
                let rec = plan == Recognition;
                check(cnn::contract(rec).0)?;
                Self::Ocr(Ocr {
                    backend: Backend::Builtin(cnn::Network::new(rec, threads)?),
                    rec,
                    weights,
                    bytes,
                })
            }
        })
    }

    /// Library and trusted weight buffer must outlive this kernel.
    pub unsafe fn load(
        lib: &Library,
        plan: Plan,
        abi: &CStr,
        weights: *const f32,
        bytes: usize,
        threads: i32,
        mode: u32,
    ) -> Result<Self> {
        use Plan::*;
        // Match the external kernel ABI to its role before creating a context.
        unsafe {
            if matches!(plan, Detection | Recognition) {
                let rec = plan == Recognition;
                let get: OcrAbi = lib.symbol(c"vg_ocr_abi")?;
                check_abi(get(rec as i32), abi)?;
                return Ok(Self::Ocr(Ocr {
                    backend: Backend::External {
                        run: lib.symbol(c"vg_ocr_run")?,
                        abi: abi.to_owned(),
                        threads,
                    },
                    rec,
                    weights,
                    bytes,
                }));
            }
            let (id, contract, switch) = match plan {
                MediumCnn => (0, c"vg_model_abi", c"vg_stage1_mode"),
                SmallCnn => (0, c"vg_small_abi", c"vg_stage1_mode"),
                MediumGnn => (1, c"vg_model_abi", c"vg_stage2_mode"),
                Sgc => (1, c"vg_sgc_abi", c"vg_stage2_mode"),
                Table => (2, c"vg_model_abi", c"vg_table_mode"),
                _ => unreachable!(),
            };
            let get: Abi = lib.symbol(contract)?;
            check_abi(get(), abi)?;
            let create: Create = lib.symbol(c"vg_create_checked")?;
            let set: Mode = lib.symbol(switch)?;
            let run = lib.symbol(c"vg_run_into")?;
            let destroy = lib.symbol(c"vg_destroy")?;
            let ctx = create(abi.as_ptr(), id, weights, bytes, threads);
            if ctx.is_null() {
                return Err(Error::Model);
            }
            set(ctx, mode as i32);
            Ok(Self::Graph(Graph {
                ctx,
                run,
                destroy,
                bind: id == 0 && mode == 1,
            }))
        }
    }
}

unsafe fn check_abi(expected: *const c_char, requested: &CStr) -> Result<()> {
    if expected.is_null() || unsafe { CStr::from_ptr(expected) } != requested {
        Err(Error::Model)
    } else {
        Ok(())
    }
}

impl Graph {
    /// Requires exclusive access to ctx until borrowed results are released.
    pub unsafe fn run(
        &self,
        plan: Plan,
        inputs: &[Tensor],
        outputs: &mut [Tensor],
    ) -> Result<bool> {
        let bound = Tensor::check_binding(outputs, self.bind, &plan.cnn_sizes())?;
        let dst = if bound { outputs.as_ptr() } else { ptr::null() };
        let mut raw = [Tensor::default(); 16];
        let rc = unsafe { (self.run)(self.ctx, inputs.as_ptr(), raw.as_mut_ptr(), dst) };
        if rc != 0 {
            return Err(Error::Kernel);
        }
        for (t, mut value) in outputs.iter_mut().zip(raw) {
            value.reserved = ptr::null_mut();
            *t = value;
        }
        Ok(!bound)
    }
}

impl Ocr {
    /// Both paths use immutable weights and an exclusive caller-owned output.
    pub unsafe fn run(&self, input: &Tensor, output: &mut Tensor) -> Result<()> {
        let [n, _, h, w, _, _] = input.dims;
        let (rank, dims, size) = if self.rec {
            (3, [n, w / 8, 3273, 0, 0, 0], n * (w / 8) * 3273)
        } else {
            (4, [1, 1, h, w, 0, 0], h * w)
        };
        output.check_destination(size)?;
        match &self.backend {
            Backend::Builtin(network) => {
                // SAFETY: creation validated the weight alignment and length,
                // and both call sites validate input and output descriptors.
                // The host guarantees readable, non-overlapping storage.
                unsafe {
                    network.run(
                        std::slice::from_raw_parts(self.weights, self.bytes / 4),
                        [n as usize, h as usize, w as usize],
                        std::slice::from_raw_parts(input.data, input.elements as usize),
                        std::slice::from_raw_parts_mut(output.data.cast(), size as usize),
                    )?;
                }
            }
            Backend::External { run, abi, threads } => {
                let rc = unsafe {
                    run(
                        self.rec as i32,
                        abi.as_ptr(),
                        self.weights,
                        self.bytes,
                        input.data,
                        n,
                        h,
                        w,
                        *threads,
                        output.data,
                        size as usize,
                    )
                };
                if rc != 0 {
                    return Err(Error::Kernel);
                }
            }
        }
        output.rank = rank;
        output.dims = dims;
        Ok(())
    }
}
