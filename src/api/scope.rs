// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Scoped tasks of different shapes: the one part of looma that allocates.

use core::marker::PhantomData;
use std::panic::{RefUnwindSafe, UnwindSafe};

use crate::pool::task_scope::TaskScope;
use crate::pool::{self, ThreadPool};

/// A set of tasks spawned with [`Scope::spawn`], all finished before
/// [`scope`] returns.
///
/// Unlike the rest of looma, a scope allocates: each spawned task is boxed.
/// Use it for tasks of different types, or whose number is only known as
/// they are spawned; for loops, reductions and recursive splits,
/// [`join`](crate::join) and the iterator API stay allocation-free and are
/// faster.
///
/// Tasks run in no particular order. A thread runs the tasks it spawned
/// itself starting with the latest, and idle threads take its oldest.
#[repr(transparent)]
pub struct Scope<'scope> {
    tasks: TaskScope,
    /// Invariant in `'scope`, as `std::thread::Scope` is.
    _marker: PhantomData<fn(&'scope ()) -> &'scope ()>,
}

// A panic in a task is caught, and leaves nothing half-updated.
impl UnwindSafe for Scope<'_> {}
impl RefUnwindSafe for Scope<'_> {}

impl core::fmt::Debug for Scope<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Scope").finish_non_exhaustive()
    }
}

impl<'scope> Scope<'scope> {
    /// Makes `task` available to the threads of the pool. It may borrow
    /// anything that outlives the scope and may spawn further tasks. It
    /// never runs before `spawn` returns on the thread that called it.
    ///
    /// The task is boxed, so each call allocates.
    pub fn spawn<F>(&self, task: F)
    where
        F: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        // SAFETY: a `&Scope` is only handed to the scope's closure and its
        // tasks, for as long as they run, so the scope is not over; it ends
        // within `'scope`, for which the task is valid. The task runs before
        // that with a pointer to this very scope, whose only field with a
        // size is the `TaskScope`.
        unsafe {
            self.tasks.spawn(move |scope: *const TaskScope| {
                task(&*scope.cast::<Scope<'scope>>());
            });
        }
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
        let run = || {
            self.run_task_scope(|tasks| {
                // SAFETY: `Scope` is a transparent wrapper of `TaskScope`.
                // `'scope` is chosen by the caller and outlives this call, in
                // which every task finishes.
                op(unsafe { &*core::ptr::from_ref(tasks).cast::<Scope<'scope>>() })
            })
        };
        if self.current_participant().is_some() {
            run()
        } else {
            // Starts a call with nothing in it for the other threads, which
            // therefore look for tasks to steal.
            self.join(run, || ()).0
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
