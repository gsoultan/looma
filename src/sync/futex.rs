// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Thin wrapper over the OS wait-on-address primitive (`futex` on Linux,
//! `WaitOnAddress` on Windows, `__ulock` on macOS) via `atomic-wait`.
//!
//! `wait` may return spuriously; every caller re-checks its condition.

use std::sync::atomic::AtomicU32;

/// Sleeps while `*atomic == expected`, or returns spuriously.
#[cfg(not(miri))]
#[inline]
pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
    atomic_wait::wait(atomic, expected);
}

/// Wakes one thread sleeping in [`wait`] on `atomic`.
#[cfg(not(miri))]
#[inline]
pub(crate) fn wake_one(atomic: &AtomicU32) {
    atomic_wait::wake_one(atomic);
}

/// Wakes every thread sleeping in [`wait`] on `atomic`.
#[cfg(not(miri))]
#[inline]
pub(crate) fn wake_all(atomic: &AtomicU32) {
    atomic_wait::wake_all(atomic);
}

// Miri rejects how `atomic-wait` passes the address to the variadic
// `syscall`, so under Miri a "wait" is a yield. That is a legal (spurious)
// wake-up for every caller, and it keeps all of this crate's own unsafe code
// under Miri's checks.
#[cfg(miri)]
pub(crate) fn wait(_atomic: &AtomicU32, _expected: u32) {
    std::thread::yield_now();
}

#[cfg(miri)]
pub(crate) fn wake_one(_atomic: &AtomicU32) {}

#[cfg(miri)]
pub(crate) fn wake_all(_atomic: &AtomicU32) {}
