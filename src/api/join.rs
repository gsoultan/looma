// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::pool::{self, ThreadPool};

impl ThreadPool {
    /// Runs `a` and `b` in parallel and returns both results.
    ///
    /// The calling thread usually runs `a` while a worker runs `b`.
    ///
    /// Called from inside a closure running on this pool, `b` is pushed onto
    /// the current thread's work-stealing deque while it runs `a`; idle
    /// threads steal it. This makes recursive divide-and-conquer parallel at
    /// every level, without allocating: `b` stays on this stack frame.
    ///
    /// ```
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let (a, b) = pool.join(|| 1 + 1, || "two");
    /// assert_eq!((a, b), (2, "two"));
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// If either closure panics, the panic is propagated after both have
    /// finished or unwound.
    pub fn join<A, B, RA, RB>(&self, a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        if let Some(me) = self.current_participant() {
            let registry = self.registry();
            return registry
                .stealing()
                .join(me, registry.spin(), registry.stats(), a, b);
        }
        let active = self.parallelism();
        if active == 1 {
            // Single-threaded pool or budget, or nested in another pool.
            // Install the pool so calls made inside `a` and `b` use it,
            // not the global one.
            return self.install(|| (a(), b()));
        }
        let Some(session) = self.registry().try_begin(self) else {
            // Another thread is running a call on this pool, so every core
            // is busy: run both here rather than wait. The pool is
            // installed, so calls made inside `a` and `b` still use it
            // once it is free.
            return self.install(|| (a(), b()));
        };
        let job = JoinJob::new(a, b);
        session.run(active, &|_| job.run_unclaimed());
        job.into_results()
    }
}

/// Two one-shot tasks and their result slots, living on the caller's stack.
struct JoinJob<A, B, RA, RB> {
    next: AtomicUsize,
    a: UnsafeCell<Option<A>>,
    b: UnsafeCell<Option<B>>,
    result_a: UnsafeCell<Option<RA>>,
    result_b: UnsafeCell<Option<RB>>,
}

// SAFETY: each task index is claimed by exactly one thread through the
// `next` counter; that thread alone takes the closure out and writes its
// result. The submitter reads the results only after the round completed,
// which happens-after every participant finished. So values merely move
// between threads, which `Send` allows.
unsafe impl<A: Send, B: Send, RA: Send, RB: Send> Sync for JoinJob<A, B, RA, RB> {}

impl<A, B, RA, RB> JoinJob<A, B, RA, RB>
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    fn new(a: A, b: B) -> Self {
        Self {
            next: AtomicUsize::new(0),
            a: UnsafeCell::new(Some(a)),
            b: UnsafeCell::new(Some(b)),
            result_a: UnsafeCell::new(None),
            result_b: UnsafeCell::new(None),
        }
    }

    /// Claims and runs tasks until none are left.
    fn run_unclaimed(&self) {
        loop {
            // Relaxed: the counter only decides ownership; the data each
            // owner touches is never shared with another thread meanwhile.
            match self.next.fetch_add(1, Ordering::Relaxed) {
                0 => {
                    // SAFETY: index 0 is claimed exactly once (see `Sync`).
                    let task = unsafe { (*self.a.get()).take() };
                    let result = task.expect("join task claimed twice")();
                    // SAFETY: as above.
                    unsafe { *self.result_a.get() = Some(result) };
                }
                1 => {
                    // SAFETY: index 1 is claimed exactly once (see `Sync`).
                    let task = unsafe { (*self.b.get()).take() };
                    let result = task.expect("join task claimed twice")();
                    // SAFETY: as above.
                    unsafe { *self.result_b.get() = Some(result) };
                }
                _ => return,
            }
        }
    }

    fn into_results(self) -> (RA, RB) {
        let missing = "join task did not complete";
        (
            self.result_a.into_inner().expect(missing),
            self.result_b.into_inner().expect(missing),
        )
    }
}

/// Runs `a` and `b` in parallel on the current pool.
///
/// See [`ThreadPool::join`].
pub fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    pool::with_current(|pool| pool.join(a, b))
}
