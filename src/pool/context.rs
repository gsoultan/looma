// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Tracks which pool participant, if any, the current thread is.
//!
//! Nested calls use this to push work onto the current participant's deque
//! instead of starting a new round.

use core::ptr::NonNull;
use std::cell::Cell;
use std::num::NonZeroUsize;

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
    // `const` initialization and `Copy` payloads: no lazy init, no
    // destructor registration, no allocation.
    static CURRENT: Cell<Option<Participant>> = const { Cell::new(None) };
    static MAX_THREADS: Cell<Option<NonZeroUsize>> = const { Cell::new(None) };
}

/// The thread budget set by [`with_max_threads`] on this thread, if any.
#[inline]
pub(crate) fn max_threads() -> Option<usize> {
    MAX_THREADS.get().map(NonZeroUsize::get)
}

/// Runs `f` with every looma call it makes on this thread limited to at
/// most `max_threads` threads (including the calling thread).
///
/// This caps how many cores a call may occupy without building a separate
/// pool, for example to leave room for other work. `0` is treated as `1`.
/// Budgets nest: the innermost one applies. Calls nested inside a parallel
/// closure share the threads of the call that started the parallel work,
/// so they inherit its budget; a budget of 1 set inside the closure makes
/// them run on the current thread only.
///
/// ```
/// let pool = looma::ThreadPool::builder().num_threads(4).build()?;
/// let sum = looma::with_max_threads(2, || {
///     pool.map_reduce(0..1000, || 0u64, |i| i as u64, |a, b| a + b)
/// });
/// assert_eq!(sum, 499_500);
/// # Ok::<(), looma::BuildError>(())
/// ```
pub fn with_max_threads<R>(max_threads: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<NonZeroUsize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MAX_THREADS.set(self.0);
        }
    }
    let budget = NonZeroUsize::new(max_threads).unwrap_or(NonZeroUsize::MIN);
    let _restore = Restore(MAX_THREADS.replace(Some(budget)));
    f()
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
