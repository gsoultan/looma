// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::{self, ThreadPool};

impl ThreadPool {
    /// Runs `a` and `b` in parallel and returns both results.
    ///
    /// The calling thread runs `a` while a worker, if one is free, runs `b`.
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
            return self.registry().join(me, a, b);
        }
        let active = self.parallelism();
        if active == 1 {
            // Single-threaded pool or budget, or nested in another pool.
            // Install the pool so calls made inside `a` and `b` use it,
            // not the global one.
            return self.install(|| (a(), b()));
        }
        let Some(session) = self.registry().try_begin(self) else {
            // Another thread is running a call on this pool. Rather than
            // wait for it, run `a` here and offer `b` to workers that the
            // other call leaves idle.
            return match self.registry().guest(self, active) {
                Some(guest) => guest.run(|me| self.registry().join(me, a, b)),
                // More callers than the pool has room for. The pool is
                // installed, so calls made inside `a` and `b` still use it.
                None => self.install(|| (a(), b())),
            };
        };
        let job = JoinJob::new(a, b);
        session.run(active, &|me| job.run_share(me));
        job.into_results()
    }
}

/// Two one-shot tasks and their result slots, living on the caller's stack.
///
/// The caller always runs `a` itself, so that when both closures run, every
/// thread left over is a worker, which may help another caller. Whoever
/// comes first runs `b`.
struct JoinJob<A, B, RA, RB> {
    b_claimed: AtomicBool,
    a: UnsafeCell<Option<A>>,
    b: UnsafeCell<Option<B>>,
    result_a: UnsafeCell<Option<RA>>,
    result_b: UnsafeCell<Option<RB>>,
}

// SAFETY: only participant 0 touches `a` and `result_a` during the round,
// and only the one thread that sets `b_claimed` touches `b` and `result_b`.
// The submitter reads the results only after the round completed, which
// happens-after every participant finished. So values merely move between
// threads, which `Send` allows.
unsafe impl<A: Send, B: Send, RA: Send, RB: Send> Sync for JoinJob<A, B, RA, RB> {}

impl<A, B, RA, RB> JoinJob<A, B, RA, RB>
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB,
{
    fn new(a: A, b: B) -> Self {
        Self {
            b_claimed: AtomicBool::new(false),
            a: UnsafeCell::new(Some(a)),
            b: UnsafeCell::new(Some(b)),
            result_a: UnsafeCell::new(None),
            result_b: UnsafeCell::new(None),
        }
    }

    /// Participant `me`'s share of the round.
    fn run_share(&self, me: usize) {
        if me == 0 {
            // SAFETY: a round runs participant 0 once, on one thread.
            let task = unsafe { (*self.a.get()).take() };
            let result = task.expect("join task claimed twice")();
            // SAFETY: as above.
            unsafe { *self.result_a.get() = Some(result) };
        }
        // Relaxed: the flag only decides ownership; the data its owner
        // touches is never shared with another thread meanwhile. The load
        // spares latecomers the write.
        if !self.b_claimed.load(Ordering::Relaxed) && !self.b_claimed.swap(true, Ordering::Relaxed)
        {
            // SAFETY: only one thread gets here (see `Sync`).
            let task = unsafe { (*self.b.get()).take() };
            let result = task.expect("join task claimed twice")();
            // SAFETY: as above.
            unsafe { *self.result_b.get() = Some(result) };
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
