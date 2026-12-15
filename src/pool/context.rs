// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Tracks which pool participant, if any, the current thread is.
//!
//! Nested `join` calls use this to push work onto the current participant's
//! deque. Other nested parallel calls run sequentially on the calling
//! thread: the outer call already keeps every core busy.

use core::ptr::NonNull;
use std::cell::Cell;

use super::registry::Registry;

/// Identifies a participant of a running round.
#[derive(Clone, Copy)]
pub(crate) struct Participant {
    /// Only compared, never dereferenced, so it cannot dangle unsafely.
    registry: NonNull<Registry>,
    pub(crate) index: usize,
}

impl Participant {
    /// Whether this participant belongs to `registry`.
    pub(crate) fn is_in(self, registry: &Registry) -> bool {
        core::ptr::eq(self.registry.as_ptr(), registry)
    }
}

thread_local! {
    // `const` initialization and a `Copy` payload: no lazy init, no
    // destructor registration, no allocation.
    static CURRENT: Cell<Option<Participant>> = const { Cell::new(None) };
}

/// The participant the current thread is acting as, if any.
#[inline]
pub(crate) fn current() -> Option<Participant> {
    CURRENT.get()
}

/// Returns `true` if this thread is a pool worker or is currently running
/// its share of a parallel call.
#[inline]
pub(crate) fn is_nested() -> bool {
    current().is_some()
}

/// Marks the current thread as worker `index` of `registry` for its whole
/// lifetime.
pub(crate) fn mark_worker_thread(registry: &Registry, index: usize) {
    CURRENT.set(Some(Participant {
        registry: NonNull::from(registry),
        index,
    }));
}

/// Marks the current thread as participant 0 of `registry` until dropped.
#[must_use = "the marker is cleared when the guard is dropped"]
pub(crate) struct NestedGuard {
    previous: Option<Participant>,
}

impl NestedGuard {
    pub(crate) fn enter(registry: &Registry) -> Self {
        Self {
            previous: CURRENT.replace(Some(Participant {
                registry: NonNull::from(registry),
                index: 0,
            })),
        }
    }
}

impl Drop for NestedGuard {
    fn drop(&mut self) {
        CURRENT.set(self.previous);
    }
}
