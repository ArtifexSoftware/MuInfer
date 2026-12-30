//! Reuse worker threads across layers and images. There is no global
//! scheduler. Concurrent callers can always run on their own thread.
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        mpsc::{sync_channel, Receiver, SyncSender},
        Mutex,
    },
    thread::{self, JoinHandle},
};

pub(super) struct Workers {
    limit: usize,
    pool: Mutex<Pool>,
}

#[derive(Default)]
struct Pool {
    workers: Vec<Worker>,
    #[cfg(target_os = "linux")]
    owner: u32,
}

#[cfg(target_os = "linux")]
impl Pool {
    fn ensure_local(&mut self) {
        let pid = std::process::id();
        if self.owner != pid {
            // fork copies the endpoints, but only the calling thread survives.
            // Neither sending (including shutdown) nor joining is valid here.
            // Abandon just the inherited handles in the child. The vector
            // storage, model and scratch buffers remain reusable.
            self.workers.drain(..).for_each(std::mem::forget);
            self.owner = pid;
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for Pool {
    fn drop(&mut self) {
        // A child may destroy a session without ever dispatching a job.
        if !self.workers.is_empty() {
            self.ensure_local();
        }
    }
}

struct Worker {
    jobs: SyncSender<Option<Job>>,
    finished: Receiver<bool>,
    handle: Option<JoinHandle<()>>,
}

// Bound the spin period. Long gaps, including the interval between
// pages, use blocking channel receives and consume no CPU.
fn receive<T>(rx: &Receiver<T>) -> Option<T> {
    // Linux wakeup costs dominate the short layers of a six-crop batch.
    let spins = if cfg!(target_os = "linux") {
        32768
    } else {
        2048
    };
    for _ in 0..spins {
        if let Ok(value) = rx.try_recv() {
            return Some(value);
        }
        std::hint::spin_loop();
    }
    rx.recv().ok()
}

struct Job {
    task: *const (),
    invoke: unsafe fn(*const (), usize, &mut [f32]),
    start: usize,
    dst: *mut [f32],
}

// SAFETY: only Batch::submit constructs jobs. Each borrows a shared closure
// (Sync) and a distinct output slice. Batch waits even on caller unwind.
unsafe impl Send for Job {}

impl Worker {
    fn spawn() -> std::io::Result<Self> {
        let (jobs, rx) = sync_channel::<Option<Job>>(1);
        let (tx, finished) = sync_channel(1);
        let handle = thread::Builder::new().spawn(move || {
            while let Some(Some(job)) = receive(&rx) {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: the sender holds all borrows until our reply.
                    unsafe {
                        (job.invoke)(job.task, job.start, &mut *job.dst);
                    }
                }));
                if tx.send(result.is_ok()).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self {
            jobs,
            finished,
            handle: Some(handle),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.jobs.send(None);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// Only the synchronous split method can own this guard. There is one
// outstanding job per worker. No caller can reuse its destination until
// the last completion has been received, even if a kernel panics.
struct Batch<'a, F> {
    task: &'a F,
    workers: &'a [Worker],
    sent: usize,
    received: usize,
}
impl<'a, F> Batch<'a, F> {
    fn submit(&mut self, start: usize, dst: &'a mut [f32])
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let job = Job {
            task: std::ptr::from_ref(self.task).cast(),
            // The same F supplies the pointer and this monomorphized callback.
            invoke: |ptr, start, dst| unsafe { (&*ptr.cast::<F>())(start, dst) },
            start,
            dst,
        };
        self.workers[self.sent]
            .jobs
            .send(Some(job))
            .expect("CNN worker stopped");
        self.sent += 1;
    }
    fn wait(&mut self) -> bool {
        let mut ok = true;
        while self.received < self.sent {
            ok &= receive(&self.workers[self.received].finished).unwrap_or(false);
            self.received += 1;
        }
        ok
    }
}
impl<F> Drop for Batch<'_, F> {
    fn drop(&mut self) {
        self.wait();
    }
}

impl Workers {
    pub(super) fn new(threads: usize) -> Self {
        let limit = if threads == 1 {
            1
        } else {
            threads.min(thread::available_parallelism().map_or(1, usize::from))
        };
        Self {
            limit,
            pool: Mutex::default(),
        }
    }
    pub(super) fn split(
        &self,
        dst: &mut [f32],
        unit: usize,
        cost: usize,
        task: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        self.dispatch(dst.len().div_ceil(unit), dst, unit, cost, task)
    }

    // Spatial jobs share a tile queue and have no contiguous destination
    // to partition. Each worker gets an empty output slice.
    pub(super) fn parallel(&self, jobs: usize, cost: usize, task: impl Fn() + Sync) {
        self.dispatch(jobs, &mut [], 0, cost, |_, _| task())
    }

    fn dispatch(
        &self,
        units: usize,
        dst: &mut [f32],
        unit: usize,
        cost: usize,
        task: impl Fn(usize, &mut [f32]) + Sync,
    ) {
        let count = if cost > 160_000 {
            self.limit.min(units)
        } else {
            1
        };
        if count <= 1 {
            return task(0, dst);
        }
        let Ok(mut pool) = self.pool.try_lock() else {
            return task(0, dst);
        };
        #[cfg(target_os = "linux")]
        pool.ensure_local();
        let workers = &mut pool.workers;
        while workers.len() < count - 1 {
            let Ok(worker) = Worker::spawn() else {
                break;
            };
            workers.push(worker);
        }
        let count = count.min(workers.len() + 1);
        let mut rest = dst;
        let mut batch = Batch {
            task: &task,
            workers,
            sent: 0,
            received: 0,
        };
        let mut start = 0;
        for i in 1..count {
            let end = units * i / count * unit;
            let (part, tail) = rest.split_at_mut(end - start);
            batch.submit(start, part);
            rest = tail;
            start = end;
        }
        task(start, rest);
        assert!(batch.wait(), "CNN worker failed");
    }
}
