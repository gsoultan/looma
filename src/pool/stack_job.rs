// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::thread;

use crate::sync::atomic::{AtomicBool, Ordering};

/// The party of jobs that belong to the round rather than to a guest.
pub(super) const ROUND: usize = usize::MAX;

/// The type-erased head of a [`StackJob`] or of a scope's task (see
/// [`TaskScope`](super::task_scope::TaskScope)); deques store pointers to it.
#[repr(C)]
pub(crate) struct JobHeader {
    execute: unsafe fn(*const JobHeader),
    /// The guest's party the job belongs to (see
    /// [`Guests`](super::guests::Guests)), or [`ROUND`].
    party: usize,
}

impl JobHeader {
    /// `execute` gets the pointer passed to [`JobHeader::execute`].
    pub(super) fn new(execute: unsafe fn(*const Self), party: usize) -> Self {
        Self { execute, party }
    }

    /// Runs the job this header belongs to.
    ///
    /// # Safety
    ///
    /// `this` must point to the header of a live job that has not been
    /// executed yet, and no other thread may execute it.
    pub(crate) unsafe fn execute(this: *const Self) {
        // SAFETY: `this` is valid per the caller's contract.
        unsafe { ((*this).execute)(this) }
    }

    /// The party given to [`StackJob::new`].
    ///
    /// # Safety
    ///
    /// As for [`execute`](Self::execute), and before it: the job may be gone
    /// once it has run.
    pub(crate) unsafe fn party(this: *const Self) -> usize {
        // SAFETY: `this` is valid per the caller's contract.
        unsafe { (*this).party }
    }
}

/// A closure and its result slot, living on the stack of the thread that
/// called `join`. Another thread may steal and run it through its header;
/// the owner does not leave the frame until [`is_done`](Self::is_done).
#[repr(C)]
pub(crate) struct StackJob<F, R> {
    // Must stay the first field: `execute_erased` casts header to job.
    header: JobHeader,
    func: UnsafeCell<Option<F>>,
    result: UnsafeCell<Option<thread::Result<R>>>,
    done: AtomicBool,
}

impl<F, R> StackJob<F, R>
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    pub(crate) fn new(func: F, party: usize) -> Self {
        Self {
            header: JobHeader {
                execute: Self::execute_erased,
                party,
            },
            func: UnsafeCell::new(Some(func)),
            result: UnsafeCell::new(None),
            done: AtomicBool::new(false),
        }
    }

    /// Pointer to the header, with provenance over the whole job so that
    /// `execute_erased` may cast it back to `StackJob`.
    pub(crate) fn header(&self) -> *const JobHeader {
        core::ptr::from_ref(self).cast::<JobHeader>()
    }

    /// # Safety
    ///
    /// See [`JobHeader::execute`].
    unsafe fn execute_erased(header: *const JobHeader) {
        // SAFETY: `header` is the first field of a `#[repr(C)]` StackJob<F, R>
        // (the only place this function pointer is stored), so the cast
        // recovers the job, which the caller guarantees is live.
        let job = unsafe { &*header.cast::<Self>() };
        // SAFETY: only the single thread executing the job touches `func`
        // and `result` until `done` is set; the owner waits for `done`.
        let func = unsafe { (*job.func.get()).take() }.expect("job executed twice");
        let result = panic::catch_unwind(AssertUnwindSafe(func));
        // SAFETY: as above.
        unsafe { *job.result.get() = Some(result) };
        // Release publishes `result`. This is the last access to `job`: the
        // owner may pop its stack frame as soon as it observes the flag.
        job.done.store(true, Ordering::Release);
    }

    /// Whether a thief has finished running the job.
    pub(crate) fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Runs the job on the current thread, which must be the owner, after it
    /// took the job back (or never published it).
    pub(crate) fn run_inline(self) -> R {
        let func = self.func.into_inner().expect("job executed twice");
        func()
    }

    /// Takes the result of a job a thief has finished; resumes its panic.
    pub(crate) fn into_result(self) -> R {
        debug_assert!(self.is_done());
        match self.result.into_inner().expect("stolen job did not finish") {
            Ok(value) => value,
            Err(payload) => panic::resume_unwind(payload),
        }
    }
}
