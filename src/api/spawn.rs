// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use crate::pool::{self, ThreadPool};

impl ThreadPool {
    /// Starts `task` in the background and returns at once.
    ///
    /// Nobody waits for the task, so it cannot borrow from the caller; for
    /// tasks that do, use [`scope`](Self::scope). To get a result back, send
    /// it over a channel. Each call allocates a box for the task.
    ///
    /// Tasks start in the order in which they were spawned, and up to
    /// [`num_threads`](Self::num_threads) of them run at a time. The workers
    /// run them when no parallel call needs them, and the first `spawn` on a
    /// pool starts one more thread, which takes the place that the caller has
    /// in a parallel call. A parallel call never waits for a task: it goes on
    /// without the workers that are busy with one. Parallel calls inside a
    /// task use this pool; calls on another pool run on the task's own thread
    /// there, as in any parallel closure.
    ///
    /// Dropping the pool waits until every task has finished, except when a
    /// task itself drops it. Tasks on the global pool that are not finished
    /// when `main` returns are lost.
    ///
    /// ```
    /// use std::sync::mpsc;
    ///
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let (sender, receiver) = mpsc::channel();
    /// pool.spawn(move || sender.send(6 * 7).unwrap());
    /// // ... do something else meanwhile ...
    /// assert_eq!(receiver.recv(), Ok(42));
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the pool has one thread only and the thread for the tasks
    /// cannot be started.
    ///
    /// If `task` panics, the handler set with
    /// [`ThreadPoolBuilder::panic_handler`](crate::ThreadPoolBuilder::panic_handler)
    /// is called. Without one, the process is aborted, as with rayon.
    pub fn spawn<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.registry().spawn_task(Box::new(task));
    }
}

/// Starts `task` in the background on the current pool and returns at once.
///
/// See [`ThreadPool::spawn`].
///
/// ```
/// use std::sync::mpsc;
///
/// let (sender, receiver) = mpsc::channel();
/// for i in 0..4 {
///     let sender = sender.clone();
///     looma::spawn(move || sender.send(i * i).unwrap());
/// }
/// drop(sender);
/// assert_eq!(receiver.iter().sum::<i32>(), 14);
/// ```
pub fn spawn<F>(task: F)
where
    F: FnOnce() + Send + 'static,
{
    pool::with_current(|pool| pool.spawn(task));
}
