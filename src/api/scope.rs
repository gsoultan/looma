// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Scoped tasks of different shapes: the one part of looma that allocates.

use core::cell::Cell;
use core::marker::PhantomData;
use std::any::Any;
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::pool::{self, ThreadPool};

thread_local! {
    /// Scope tasks running on this thread, counting tasks under tasks.
    static TASKS_RUNNING_HERE: Cell<usize> = const { Cell::new(0) };
}

type Task<'scope> = Box<dyn FnOnce(&Scope<'scope>) + Send + 'scope>;

/// A set of tasks spawned with [`Scope::spawn`], all finished before
/// [`scope`] returns.
///
/// Unlike the rest of looma, a scope allocates: each spawned task is boxed
/// and queued. Use it for a handful of unrelated tasks of different types;
/// for loops, reductions and recursive splits, [`join`](crate::join) and
/// the iterator API stay allocation-free and are faster.
pub struct Scope<'scope> {
    queue: Mutex<VecDeque<Task<'scope>>>,
    /// Signalled when a task is queued or the last one finishes.
    wake: Condvar,
    /// Tasks spawned but not finished, plus one while the scope's own
    /// closure runs.
    pending: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    spin: crate::sync::SpinPolicy,
    /// Invariant in `'scope`, as `std::thread::Scope` is.
    _marker: PhantomData<fn(&'scope ()) -> &'scope ()>,
}

impl core::fmt::Debug for Scope<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scope")
            .field("pending", &self.pending.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl<'scope> Scope<'scope> {
    /// Queues `task` to run on the pool. It may borrow anything that
    /// outlives the scope and may spawn further tasks.
    ///
    /// The task is boxed, so each call allocates.
    pub fn spawn<F>(&self, task: F)
    where
        F: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        // Counted before it is visible, so `pending` never reads 0 while
        // a task is queued.
        self.pending.fetch_add(1, Ordering::Relaxed);
        let task: Task<'scope> = Box::new(task);
        self.lock_queue().push_back(task);
        self.wake.notify_one();
    }

    fn lock_queue(&self) -> std::sync::MutexGuard<'_, VecDeque<Task<'scope>>> {
        // Tasks never run while the lock is held, so it cannot be poisoned
        // by user code; recover anyway rather than panic twice.
        self.queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn pop(&self) -> Option<Task<'scope>> {
        self.lock_queue().pop_front()
    }

    fn has_queued(&self) -> bool {
        !self.lock_queue().is_empty()
    }

    fn is_finished(&self) -> bool {
        // Acquire pairs with the release in `finish_one`, so every task's
        // effects are visible once this reads 0.
        self.pending.load(Ordering::Acquire) == 0
    }

    fn finish_one(&self) {
        if self.pending.fetch_sub(1, Ordering::Release) == 1 {
            // The last task: wake every sleeping thread so it can leave.
            // Taking the lock orders this after a sleeper's check.
            drop(self.lock_queue());
            self.wake.notify_all();
        }
    }

    fn run(&self, task: Task<'scope>) {
        TASKS_RUNNING_HERE.set(TASKS_RUNNING_HERE.get() + 1);
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| task(self)));
        TASKS_RUNNING_HERE.set(TASKS_RUNNING_HERE.get() - 1);
        if let Err(payload) = outcome {
            self.record_panic(payload);
        }
        self.finish_one();
    }

    fn record_panic(&self, payload: Box<dyn Any + Send>) {
        let mut slot = self
            .panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Keep the first panic, as `join` does.
        slot.get_or_insert(payload);
    }

    /// Runs queued tasks until every task has finished. Called by the
    /// scope's own thread and by each helper; a thread with nothing to run
    /// spins briefly, then, if `may_sleep`, sleeps until a task is queued
    /// or the last one finishes. Without `may_sleep` it leaves as soon as
    /// the queue is empty.
    ///
    /// A helper must not sleep while a task of this scope cannot finish
    /// until the helper returns: see [`help_in_lanes`].
    fn work(&self, may_sleep: bool) {
        loop {
            while let Some(task) = self.pop() {
                self.run(task);
            }
            if self.is_finished() || !may_sleep {
                return;
            }
            if self
                .spin
                .spin_until(|| self.has_queued() || self.is_finished())
            {
                continue;
            }
            let queue = self.lock_queue();
            // Checked under the lock: `spawn` pushes and `finish_one`
            // notifies while holding it, so no wake-up is lost.
            if queue.is_empty() && !self.is_finished() {
                drop(
                    self.wake
                        .wait(queue)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
            }
        }
    }
}

/// Identifies the calling thread, for telling whether a lane was stolen.
fn thread_token() -> usize {
    TASKS_RUNNING_HERE.with(|count| core::ptr::from_ref(count) as usize)
}

/// Starts `lanes` helpers through nested `join`s, which idle threads steal.
///
/// A helper sleeps until the scope finishes, so it must not sleep while
/// anything waits for it to return, or that wait never ends:
///
/// * the thread running it may have a scope task, or a stolen job whose
///   owner waits for it, further down its stack (a thread waiting in a
///   nested `join` runs whatever it steals on top of what it waits in);
/// * the thread that started its lane may have had the same, and waits in
///   the lane's `join` for this half.
///
/// So a lane that runs on another thread than the one that started it
/// (`owner` is that thread's token) checks the thread it is on; the stolen
/// lane itself, which only waits for the scope, does not count. A lane that
/// stayed on its thread sits right on top of the one that started it, which
/// has checked already. The result is handed down in `may_sleep`, which is
/// `true` at the top.
fn help_in_lanes(
    pool: &ThreadPool,
    scope: &Scope<'_>,
    lanes: usize,
    may_sleep: bool,
    owner: usize,
) {
    let here = thread_token();
    let waited_on_below = here != owner
        // Not counted at all when the lane is a worker's share of a round.
        && (TASKS_RUNNING_HERE.get() + pool::stolen_jobs_running()).saturating_sub(1) > 0;
    let may_sleep = may_sleep && !waited_on_below;
    if lanes <= 1 {
        scope.work(may_sleep);
    } else {
        let half = lanes / 2;
        pool.join(
            || help_in_lanes(pool, scope, half, may_sleep, here),
            || help_in_lanes(pool, scope, lanes - half, may_sleep, here),
        );
    }
}

impl ThreadPool {
    /// Runs `op` with a [`Scope`] on which it can spawn tasks of any type;
    /// returns once `op` and every spawned task (including tasks spawned
    /// by tasks) have finished.
    ///
    /// Tasks may borrow from the caller's stack. Each spawn boxes its task,
    /// so this is the one looma API that allocates per task; see [`Scope`].
    ///
    /// ```
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let mut words = Vec::new();
    /// let mut total = 0;
    /// let numbers = [1, 2, 3];
    /// pool.scope(|s| {
    ///     s.spawn(|_| words.push("spawned"));
    ///     s.spawn(|_| total = numbers.iter().sum());
    /// });
    /// assert_eq!((words, total), (vec!["spawned"], 6));
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// If `op` or a task panics, the other tasks still run to completion,
    /// then the first panic is resumed on the calling thread.
    pub fn scope<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R + Send,
        R: Send,
    {
        let scope = Scope {
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
            pending: AtomicUsize::new(1),
            panic: Mutex::new(None),
            spin: self.registry().spin(),
            _marker: PhantomData,
        };
        let helpers = self.parallelism().saturating_sub(1);
        let caller = thread_token();
        let (result, ()) = self.join(
            || {
                let result = panic::catch_unwind(AssertUnwindSafe(|| op(&scope)));
                scope.finish_one();
                // The scope's own thread: nothing waits for it to return.
                scope.work(true);
                result
            },
            || {
                if helpers > 0 {
                    help_in_lanes(self, &scope, helpers, true, caller);
                }
            },
        );
        // Every task has finished: `work` returns only once `pending`
        // reached 0.
        if let Some(payload) = scope
            .panic
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            panic::resume_unwind(payload);
        }
        match result {
            Ok(value) => value,
            Err(payload) => panic::resume_unwind(payload),
        }
    }
}

/// Runs `op` with a [`Scope`] on the current pool.
///
/// See [`ThreadPool::scope`].
///
/// ```
/// let mut left = 0;
/// let mut right = 0;
/// let right_ref = &mut right;
/// looma::scope(|s| {
///     s.spawn(|_| left = (0..100).sum());
///     // A task can spawn more tasks; `move` hands it the borrow.
///     s.spawn(move |s| s.spawn(move |_| *right_ref = 7));
/// });
/// assert_eq!((left, right), (4950, 7));
/// ```
pub fn scope<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R + Send,
    R: Send,
{
    pool::with_current(|pool| pool.scope(op))
}
