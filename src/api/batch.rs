// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use crate::pool::{ThreadPool, global};

impl ThreadPool {
    /// Runs every task in `tasks` once, in parallel, with a single wake-up
    /// of the pool for the whole batch.
    ///
    /// Tasks of different types can be batched through trait objects:
    ///
    /// ```
    /// let (mut a, mut b) = (0, String::new());
    /// let mut tasks: [&mut (dyn FnMut() + Send); 2] = [&mut || a = 42, &mut || b.push('x')];
    /// spindle::ThreadPool::builder().num_threads(2).build()?.run_all(&mut tasks);
    /// assert_eq!((a, b.as_str()), (42, "x"));
    /// # Ok::<(), spindle::BuildError>(())
    /// ```
    pub fn run_all<F>(&self, tasks: &mut [F])
    where
        F: FnMut() + Send,
    {
        self.for_each_mut(tasks, |task| task());
    }
}

/// Runs every task in `tasks` once, in parallel, on the global pool.
///
/// See [`ThreadPool::run_all`].
pub fn run_all<F>(tasks: &mut [F])
where
    F: FnMut() + Send,
{
    global::get().run_all(tasks);
}
