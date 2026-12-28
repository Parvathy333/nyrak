use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type TaskFn = Box<dyn FnOnce() + Send + 'static>;

struct PoolState {
    queue: Vec<TaskFn>,
    pending: usize,
    shutdown: bool,
}

/// Lightweight persistent worker pool built on pure Rust `std` (zero external crates).
///
/// Reuses OS threads across matrix-vector calls to eliminate per-call thread-spawn overhead.
#[derive(Clone)]
pub struct ThreadPool {
    inner: Arc<PoolInner>,
    num_threads: usize,
}

struct PoolInner {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
    _workers: Mutex<Vec<JoinHandle<()>>>,
}

impl ThreadPool {
    /// Creates a persistent pool with `num_threads` workers (minimum 1).
    pub fn new(num_threads: usize) -> Self {
        let count = num_threads.max(1);
        let state = Arc::new(PoolInner {
            state: Mutex::new(PoolState {
                queue: Vec::new(),
                pending: 0,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            _workers: Mutex::new(Vec::with_capacity(count)),
        });

        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let shared = Arc::clone(&state);
            handles.push(thread::spawn(move || worker_loop(shared)));
        }
        *state._workers.lock().expect("worker lock poisoned") = handles;

        Self {
            inner: state,
            num_threads: count,
        }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `tasks` across the persistent workers and blocks until all complete.
    pub fn execute_batch<I>(&self, tasks: I)
    where
        I: IntoIterator<Item = TaskFn>,
    {
        let mut st = self.inner.state.lock().expect("pool lock poisoned");
        let start_len = st.queue.len();
        for task in tasks {
            st.queue.push(task);
        }
        let added = st.queue.len() - start_len;
        if added == 0 {
            return;
        }
        st.pending += added;
        self.inner.work_cv.notify_all();

        while st.pending > 0 {
            st = self.inner.done_cv.wait(st).expect("pool done wait poisoned");
        }
    }
}

fn worker_loop(inner: Arc<PoolInner>) {
    loop {
        let task = {
            let mut st = inner.state.lock().expect("pool lock poisoned");
            while st.queue.is_empty() && !st.shutdown {
                st = inner.work_cv.wait(st).expect("pool work wait poisoned");
            }
            if st.shutdown && st.queue.is_empty() {
                return;
            }
            st.queue.pop()
        };

        if let Some(job) = task {
            job();
            let mut st = inner.state.lock().expect("pool lock poisoned");
            st.pending -= 1;
            if st.pending == 0 {
                inner.done_cv.notify_all();
            }
        }
    }
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        {
            let mut st = self.state.lock().expect("pool lock poisoned");
            st.shutdown = true;
            self.work_cv.notify_all();
        }
        if let Ok(mut workers) = self._workers.lock() {
            for handle in workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}
