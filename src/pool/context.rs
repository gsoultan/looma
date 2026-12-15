// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Tracks whether the current thread is already inside a parallel call.
//!
//! Nested parallel calls run sequentially on the calling thread. That keeps
//! the runtime deadlock-free with a single, non-recursive submission lock,
//! and the outer call already keeps every core busy.

use std::cell::Cell;

thread_local! {
    // `const` initialization and a `Copy` payload: no lazy init, no
    // destructor registration, no allocation.
    static IN_PARALLEL: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` if this thread is a pool worker or is currently running
/// its share of a parallel call.
#[inline]
pub(crate) fn is_nested() -> bool {
    IN_PARALLEL.get()
}

/// Marks the current thread as a pool worker for its whole lifetime.
pub(crate) fn mark_worker_thread() {
    IN_PARALLEL.set(true);
}

/// Marks the current thread as inside a parallel call until dropped.
#[must_use = "the flag is cleared when the guard is dropped"]
pub(crate) struct NestedGuard {
    previous: bool,
}

impl NestedGuard {
    pub(crate) fn enter() -> Self {
        Self {
            previous: IN_PARALLEL.replace(true),
        }
    }
}

impl Drop for NestedGuard {
    fn drop(&mut self) {
        IN_PARALLEL.set(self.previous);
    }
}
