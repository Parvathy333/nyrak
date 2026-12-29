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
