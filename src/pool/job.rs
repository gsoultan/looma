// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

/// A type-erased, borrowed reference to the closure of the current round.
///
/// This is the whole "job queue": one pointer to a closure that lives on the
/// submitting thread's stack, plus a monomorphized trampoline to call it. No
/// boxing, no reference counting.
#[derive(Clone, Copy)]
pub(crate) struct JobRef {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: a `JobRef` is only built from `&F` with `F: Sync`, so calling the
// closure through it from any thread is allowed. Liveness is the caller's
// obligation, stated on `execute`.
unsafe impl Send for JobRef {}

impl JobRef {
    /// Erases the type of `job`.
    pub(crate) fn new<F: Fn(usize) + Sync>(job: &F) -> Self {
        /// # Safety
        /// `data` must point to a live `F`.
        unsafe fn call<F: Fn(usize) + Sync>(data: *const (), participant: usize) {
            // SAFETY: `data` came from `&F` in `JobRef::new`, and the caller
            // of `execute` guarantees that borrow is still live.
            let job = unsafe { &*data.cast::<F>() };
            job(participant);
        }

        Self {
            data: core::ptr::from_ref(job).cast(),
            call: call::<F>,
        }
    }

    /// Runs the closure for `participant`.
    ///
    /// # Safety
    ///
    /// The closure this `JobRef` was created from must still be alive, i.e.
    /// the submitting thread must not have returned from the round yet.
    #[inline]
    pub(crate) unsafe fn execute(self, participant: usize) {
        // SAFETY: forwarded to the caller.
        unsafe { (self.call)(self.data, participant) }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::JobRef;

    #[test]
    fn calls_the_erased_closure() {
        let total = AtomicUsize::new(0);
        let job = |i: usize| {
            total.fetch_add(i, Ordering::Relaxed);
        };
        let erased = JobRef::new(&job);
        // SAFETY: `job` is alive for both calls.
        unsafe {
            erased.execute(3);
            erased.execute(4);
        }
        assert_eq!(total.load(Ordering::Relaxed), 7);
    }
}
