use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type TaskFn = Box<dyn FnOnce() + Send + 'static>;

struct PoolState {
    queue: Vec<TaskFn>,
    pending: usize,
    panicked: bool,
    shutdown: bool,
}

struct SharedPool {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct PoolOwner {
    shared: Arc<SharedPool>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for PoolOwner {
    fn drop(&mut self) {
        {
            let mut st = match self.shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.shutdown = true;
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Lightweight persistent worker pool built on pure Rust `std` (zero external crates).
///
/// Separates owner lifetime (`PoolOwner`) from worker state (`Arc<SharedPool>`) so dropping
/// the last `ThreadPool` clone always shuts down and joins every worker cleanly.
#[derive(Clone)]
pub struct ThreadPool {
    owner: Arc<PoolOwner>,
    num_threads: usize,
}

impl ThreadPool {
    /// Creates a persistent pool with `num_threads` workers (minimum 1).
    pub fn new(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let shared = Arc::new(SharedPool {
            state: Mutex::new(PoolState {
                queue: Vec::new(),
                pending: 0,
                panicked: false,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            let worker_shared = Arc::clone(&shared);
            workers.push(thread::spawn(move || worker_loop(worker_shared)));
        }

        Self {
            owner: Arc::new(PoolOwner { shared, workers }),
            num_threads: count,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `tasks` across the persistent workers and blocks until all complete.
    ///
    /// Returns `Err` if any task panicked while still waiting for all remaining tasks to finish.
    pub fn execute_batch<I>(&self, tasks: I) -> crate::error::Result<()>
    where
        I: IntoIterator<Item = TaskFn>,
    {
        let mut st = self
            .owner
            .shared
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        st.panicked = false;
        let start_len = st.queue.len();
        for task in tasks {
            st.queue.push(task);
        }
        let added = st.queue.len() - start_len;
        if added == 0 {
            return Ok(());
        }
        st.pending += added;
        self.owner.shared.work_cv.notify_all();

        while st.pending > 0 {
            st = self
                .owner
                .shared
                .done_cv
                .wait(st)
                .unwrap_or_else(|p| p.into_inner());
        }

        if st.panicked {
            st.panicked = false;
            return Err(crate::error::NyrakError::InvalidData {
                context: "ThreadPool::execute_batch",
                message: "one or more worker tasks panicked".to_string(),
            });
        }
        Ok(())
    }
}

fn worker_loop(shared: Arc<SharedPool>) {
    loop {
        let task = {
            let mut st = shared.state.lock().unwrap_or_else(|p| p.into_inner());
            while st.queue.is_empty() && !st.shutdown {
                st = shared.work_cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            if st.shutdown && st.queue.is_empty() {
                return;
            }
            st.queue.pop()
        };

        if let Some(job) = task {
            let res = catch_unwind(AssertUnwindSafe(job));
            let mut st = shared.state.lock().unwrap_or_else(|p| p.into_inner());
            if res.is_err() {
                st.panicked = true;
            }
            st.pending -= 1;
            if st.pending == 0 {
                shared.done_cv.notify_all();
            }
        }
    }
}

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

/// Context broadcast to spin-pool workers for a single synchronous parallel-for invocation.
///
/// The caller always blocks until every worker finishes reading `func`/`data` before returning,
/// guaranteeing borrowed stack lifetimes remain valid for the duration of the dispatch.
struct SpinJob {
    func: fn(*const (), usize, usize),
    data: *const (),
}

unsafe impl Send for SpinJob {}
unsafe impl Sync for SpinJob {}

struct SpinShared {
    job: AtomicPtr<SpinJob>,
    gen: AtomicUsize,
    remaining: AtomicUsize,
    busy: AtomicBool,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    parked: AtomicUsize,
}

struct SpinOwner {
    shared: Arc<SpinShared>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for SpinOwner {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.gen.fetch_add(1, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.shared.park_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Hybrid spin-then-park barrier pool for ultra-low-latency matvecs and ~0% idle CPU usage.
///
/// Spins briefly between adjacent transformer layers, then parks idle workers on a `Condvar`
/// between generation turns so laptops stay cool and quiet.
#[derive(Clone)]
pub struct SpinPool {
    owner: Arc<SpinOwner>,
    num_threads: usize,
}

impl SpinPool {
    /// Creates a pool with `num_threads` total participants (caller + `num_threads - 1` workers).
    pub fn new(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let worker_count = count.saturating_sub(1);
        let shared = Arc::new(SpinShared {
            job: AtomicPtr::new(std::ptr::null_mut()),
            gen: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            parked: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(worker_count);
        for worker_id in 1..count {
            let w_shared = Arc::clone(&shared);
            workers.push(thread::spawn(move || spin_worker_loop(w_shared, worker_id, count)));
        }

        Self {
            owner: Arc::new(SpinOwner { shared, workers }),
            num_threads: count,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `f(chunk_idx)` across `num_threads` workers for `chunk_idx in 0..total_chunks`.
    ///
    /// Guarantees every worker finishes reading borrowed stack data before returning,
    /// even if a task panics on either the caller or a worker thread.
    pub fn parallel_for<F>(&self, total_chunks: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_chunks <= 1 || self.num_threads <= 1 {
            for idx in 0..total_chunks {
                f(idx);
            }
            return;
        }

        fn trampoline<F: Fn(usize) + Sync>(data: *const (), worker_id: usize, num_threads: usize) {
            // SAFETY: caller blocks until all workers complete, keeping `data` alive and immutable.
            let ctx = unsafe { &*(data as *const (&F, usize)) };
            let (func, total) = ctx;
            let mut idx = worker_id;
            while idx < *total {
                func(idx);
                idx += num_threads;
            }
        }

        let shared = &self.owner.shared;

        // Serialize concurrent callers on cloned `SpinPool` handles without a Mutex.
        while shared
            .busy
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }

        let ctx: (&F, usize) = (&f, total_chunks);
        let mut job = SpinJob {
            func: trampoline::<F>,
            data: (&ctx as *const (&F, usize)) as *const (),
        };

        let worker_count = self.num_threads - 1;
        shared.panicked.store(false, Ordering::Relaxed);
        shared.remaining.store(worker_count, Ordering::Relaxed);
        shared.job.store(&mut job, Ordering::Release);
        shared.gen.fetch_add(1, Ordering::SeqCst);
        if shared.parked.load(Ordering::SeqCst) > 0 {
            let _g = shared.park_lock.lock().unwrap_or_else(|p| p.into_inner());
            shared.park_cv.notify_all();
        }

        // Caller participates as worker 0, catching panics so we still wait for workers before unwinding.
        let caller_res = catch_unwind(AssertUnwindSafe(|| {
            trampoline::<F>(job.data, 0, self.num_threads);
        }));

        // Always wait until every worker stops reading `job` and `ctx`.
        while shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        shared.job.store(std::ptr::null_mut(), Ordering::Release);
        let worker_panicked = shared.panicked.swap(false, Ordering::Relaxed);
        shared.busy.store(false, Ordering::Release);

        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        assert!(
            !worker_panicked,
            "SpinPool worker task panicked during parallel_for"
        );
    }
}

fn spin_worker_loop(shared: Arc<SpinShared>, worker_id: usize, num_threads: usize) {
    let mut last_gen = 0usize;
    loop {
        let mut spins = 0u32;
        loop {
            let cur_gen = shared.gen.load(Ordering::Acquire);
            if cur_gen != last_gen {
                last_gen = cur_gen;
                break;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins = spins.wrapping_add(1);
            if spins < 1024 {
                std::hint::spin_loop();
            } else if spins < 1152 {
                thread::yield_now();
            } else {
                // Park cleanly on Condvar when idle between turns (~0% CPU usage).
                let guard = shared.park_lock.lock().unwrap_or_else(|p| p.into_inner());
                shared.parked.fetch_add(1, Ordering::SeqCst);
                if shared.gen.load(Ordering::SeqCst) == last_gen
                    && !shared.shutdown.load(Ordering::SeqCst)
                {
                    drop(shared.park_cv.wait(guard));
                }
                shared.parked.fetch_sub(1, Ordering::Release);
                spins = 0;
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        let job_ptr = shared.job.load(Ordering::Acquire);
        if !job_ptr.is_null() {
            // SAFETY: caller blocks until `remaining` reaches 0 before dropping `job`.
            let job = unsafe { &*job_ptr };
            let res = catch_unwind(AssertUnwindSafe(|| {
                (job.func)(job.data, worker_id, num_threads);
            }));
            if res.is_err() {
                shared.panicked.store(true, Ordering::Release);
            }
            shared.remaining.fetch_sub(1, Ordering::Release);
        }
    }
}
