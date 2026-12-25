// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The tasks behind [`Scope`](crate::Scope).
//!
//! A task is a box whose head is a [`JobHeader`], so it goes on the same
//! deques as the jobs of nested `join` calls: the thread that spawns it
//! pushes it on its own deque, and idle threads steal it. The deques have a
//! fixed size. Tasks that find theirs full, or that are spawned by a thread
//! that has none in this call, go to the scope's *backlog*, from which
//! threads refill their deques when they run dry. A task never runs inside
//! `spawn`, where the caller might hold a lock that the task wants.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::ThreadPool;
use super::context;
use super::registry::Registry;
use super::stack_job::{JobHeader, ROUND};
use super::stealing::{self, Backlog};
use crate::sync::CachePadded;
use crate::sync::atomic::{AtomicUsize, Ordering};

/// Most tasks that move from a backlog to a deque at once.
const REFILL: usize = 128;

/// The untyped part of a [`Scope`](crate::Scope).
pub(crate) struct TaskScope {
    /// Tasks spawned but not finished, plus one while the scope's own closure
    /// runs. The scope may be gone as soon as this is 0.
    pending: CachePadded<AtomicUsize>,
    /// The pool's registry, which outlives the scope.
    registry: *const Registry,
    /// Whose deques the tasks go on: a guest's party or [`ROUND`]. `None` if
    /// only the scope's own thread runs them, straight from the backlog.
    party: Option<usize>,
    backlog: Mutex<VecDeque<*const JobHeader>>,
    /// Length of `backlog`, so that looking for tasks takes no lock.
    backlog_len: AtomicUsize,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: the pointers in it lead to the registry, which is `Sync`, and to
// tasks, which are `Send` (see `spawn`) and leave the backlog only once.
unsafe impl Sync for TaskScope {}
// SAFETY: as above.
unsafe impl Send for TaskScope {}

/// The start of every [`Task`], whatever its closure.
#[repr(C)]
struct TaskHeader {
    // Must stay the first field: deques store pointers to it.
    job: JobHeader,
    scope: *const TaskScope,
}

/// A boxed task.
#[repr(C)]
struct Task<F> {
    // Must stay the first field, as in `TaskHeader`.
    header: TaskHeader,
    run: F,
}

impl<F: FnOnce(*const TaskScope)> Task<F> {
    /// # Safety
    ///
    /// See [`JobHeader::execute`].
    unsafe fn execute_erased(job: *const JobHeader) {
        // SAFETY: `job` starts a `Task<F>` made by `spawn` (the only place
        // this function pointer is stored), and running it is the caller's
        // right alone, once.
        let task = unsafe { Box::from_raw(job.cast_mut().cast::<Self>()) };
        let Self { header, run } = *task;
        let scope = header.scope;
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| run(scope)));
        // SAFETY: the task is still counted in `pending`.
        unsafe {
            if let Err(payload) = outcome {
                (*scope).record_panic(payload);
            }
            TaskScope::refill_if_idle(scope);
            TaskScope::finish_one(scope);
        }
    }
}

/// Returns a task to its scope, for a thread that has to do something else.
///
/// # Safety
///
/// `task` must be a live task that has not been executed, and the caller
/// must be the only one who can execute it.
pub(super) unsafe fn hand_back(task: *const JobHeader) {
    // SAFETY: every task starts with a `TaskHeader`, and is live.
    let scope = unsafe { (*task.cast::<TaskHeader>()).scope };
    // SAFETY: the task keeps the scope alive until it has run, which another
    // thread may do as soon as it is in the backlog. So count as a task
    // meanwhile.
    unsafe {
        (*scope).pending.fetch_add(1, Ordering::Relaxed);
        (*scope).push_backlog(task);
        TaskScope::finish_one(scope);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // No user code runs under these locks, so they cannot be poisoned;
    // recover anyway rather than panic twice.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl TaskScope {
    /// Spawns a task that calls `run` with a pointer to this scope.
    ///
    /// # Safety
    ///
    /// The caller must be running the scope's own closure or one of its
    /// tasks, or be waited for by one, so that the scope is not over. `run`
    /// may be called and dropped on any thread until the scope is over, so
    /// it must be `Send` (which the bound cannot say about a closure that
    /// takes a raw pointer to its scope) and live that long.
    pub(crate) unsafe fn spawn<F: FnOnce(*const Self) + Send>(&self, run: F) {
        // Counted before anyone can run it.
        self.pending.fetch_add(1, Ordering::Relaxed);
        let task = Box::into_raw(Box::new(Task {
            header: TaskHeader {
                job: JobHeader::new(Task::<F>::execute_erased, self.party.unwrap_or(ROUND)),
                scope: self,
            },
            run,
        }));
        let task = task.cast::<JobHeader>().cast_const();
        if let Some(party) = self.party
            && self.registry().offer_task(party, task)
        {
            return;
        }
        self.push_backlog(task);
    }

    fn registry(&self) -> &Registry {
        // SAFETY: see the field.
        unsafe { &*self.registry }
    }

    fn push_backlog(&self, task: *const JobHeader) {
        {
            let mut backlog = lock(&self.backlog);
            backlog.push_back(task);
            self.backlog_len.store(backlog.len(), Ordering::Relaxed);
        }
        if let Some(party) = self.party {
            // The scope's own thread may be asleep. Its look at
            // `backlog_len` is ordered by the fence in here.
            self.registry().notify(party);
        }
    }

    /// Takes a task to run on the scope's own thread.
    fn pop_backlog(&self) -> Option<*const JobHeader> {
        let mut backlog = lock(&self.backlog);
        let task = backlog.pop_front();
        self.backlog_len.store(backlog.len(), Ordering::Relaxed);
        task
    }

    /// Called by a thread that just ran a task of the scope: if its deque is
    /// empty, moves tasks there from the backlog.
    ///
    /// # Safety
    ///
    /// `this` must be alive, for which the unfinished task is enough.
    unsafe fn refill_if_idle(this: *const Self) {
        // SAFETY: per the caller's contract.
        let scope = unsafe { &*this };
        if scope.has_tasks()
            && let Some(party) = scope.party
            && scope.registry().needs_tasks(party)
        {
            scope.refill();
        }
    }

    fn record_panic(&self, payload: Box<dyn Any + Send>) {
        // Keep the first panic, as `join` does.
        lock(&self.panic).get_or_insert(payload);
    }

    /// Counts a finished task. The scope may be gone afterwards, which is
    /// why this takes a pointer.
    ///
    /// # Safety
    ///
    /// `this` must be alive, and the caller must have been counted in
    /// `pending` and touch the scope no more.
    unsafe fn finish_one(this: *const Self) {
        // SAFETY: alive until the count below.
        let (registry, party) = unsafe { ((*this).registry, (*this).party) };
        // Release pairs with the acquire in `is_finished`.
        // SAFETY: as above.
        let last = unsafe { (*this).pending.fetch_sub(1, Ordering::Release) } == 1;
        if last && let Some(party) = party {
            // SAFETY: this thread takes part in a call of the pool, or is
            // one of its workers, so the registry is still there.
            unsafe { &*registry }.notify(party);
        }
    }

    fn is_finished(&self) -> bool {
        // Acquire: every task's effects are visible once this reads 0.
        self.pending.load(Ordering::Acquire) == 0
    }
}

impl Backlog for TaskScope {
    fn refill(&self) -> bool {
        let Some(party) = self.party.filter(|_| self.has_tasks()) else {
            return false;
        };
        let mut backlog = lock(&self.backlog);
        let refilled = self.registry().offer_tasks(party, &mut backlog, REFILL);
        self.backlog_len.store(backlog.len(), Ordering::Relaxed);
        refilled
    }

    fn has_tasks(&self) -> bool {
        self.backlog_len.load(Ordering::Relaxed) != 0
    }
}

impl ThreadPool {
    /// Runs `op` with a [`TaskScope`] and waits for the tasks it spawns. A
    /// panic of a task, or else of `op`, is resumed here after that.
    ///
    /// The tasks are shared with other threads if this one takes part in a
    /// call of this pool with a thread budget above 1.
    pub(crate) fn run_task_scope<R>(&self, op: impl FnOnce(&TaskScope) -> R) -> R {
        let registry = self.registry();
        let me = self
            .current_participant()
            .filter(|_| context::max_threads() != Some(1));
        let mark = me.map(|me| registry.mark(me));
        let scope = TaskScope {
            pending: CachePadded::new(AtomicUsize::new(1)),
            registry,
            party: me.map(|me| registry.party_of(me)),
            backlog: Mutex::new(VecDeque::new()),
            backlog_len: AtomicUsize::new(0),
            panic: Mutex::new(None),
        };
        let result = panic::catch_unwind(AssertUnwindSafe(|| op(&scope)));
        scope.pending.fetch_sub(1, Ordering::Release);
        if let (Some(me), Some(mark)) = (me, mark) {
            registry.help_until(me, mark, || scope.is_finished(), &scope);
        } else {
            while let Some(task) = scope.pop_backlog() {
                // SAFETY: just popped, so live and ours alone to run.
                unsafe { stealing::run_stolen(task) };
            }
        }
        debug_assert!(scope.is_finished());
        let task_panic = lock(&scope.panic).take();
        if let Some(payload) = task_panic {
            panic::resume_unwind(payload);
        }
        result.unwrap_or_else(|payload| panic::resume_unwind(payload))
    }
}
