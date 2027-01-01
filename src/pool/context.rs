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
use super::{ThreadPool, global};

/// Identifies a participant of a running round.
#[derive(Clone, Copy)]
pub(crate) struct Participant {
    /// Valid whenever user code can observe this participant: a worker's
    /// registry outlives the worker thread, and a submitter is only marked
    /// while its call borrows the pool.
    registry: NonNull<Registry>,
    /// The participant's index in the round, or, in a guest's call,
    /// `num_threads()` plus the thread's lane (see
    /// [`Registry::join`](super::registry::Registry::join)).
    pub(crate) index: usize,
}

impl Participant {
    /// Whether this participant belongs to `registry`.
    pub(crate) fn is_in(self, registry: &Registry) -> bool {
        core::ptr::eq(self.registry.as_ptr(), registry)
    }
}

// `const` initialization and `Copy` payloads: no lazy init, no destructor
// registration, no allocation.
#[cfg(not(all(test, loom)))]
thread_local! {
    static CURRENT: Cell<Option<Participant>> = const { Cell::new(None) };
    static MAX_THREADS: Cell<Option<NonZeroUsize>> = const { Cell::new(None) };
    /// The pool made current by the innermost `ThreadPool::install` on this
    /// thread, unless a parallel call was entered since.
    static INSTALLED: Cell<Option<NonNull<ThreadPool>>> = const { Cell::new(None) };
}
#[cfg(all(test, loom))]
use loom_cells::{CURRENT, INSTALLED, MAX_THREADS};

/// loom runs all threads of a model on one real thread, so the variables
/// above must be loom's.
#[cfg(all(test, loom))]
mod loom_cells {
    use super::{Cell, NonNull, NonZeroUsize, Participant, ThreadPool};

    /// The part of `LocalKey<Cell<T>>` used here, which loom's key lacks.
    pub(super) struct Local<T: 'static>(&'static loom::thread::LocalKey<Cell<T>>);

    impl<T: Copy> Local<T> {
        pub(super) fn get(&'static self) -> T {
            self.0.with(Cell::get)
        }

        pub(super) fn set(&'static self, value: T) {
            self.replace(value);
        }

        pub(super) fn replace(&'static self, value: T) -> T {
            self.0.with(|cell| cell.replace(value))
        }

        pub(super) fn take(&'static self) -> T
        where
            T: Default,
        {
            self.replace(T::default())
        }
    }

    loom::thread_local! {
        static CURRENT_KEY: Cell<Option<Participant>> = Cell::new(None);
        static MAX_THREADS_KEY: Cell<Option<NonZeroUsize>> = Cell::new(None);
        static INSTALLED_KEY: Cell<Option<NonNull<ThreadPool>>> = Cell::new(None);
    }
    pub(super) static CURRENT: Local<Option<Participant>> = Local(&CURRENT_KEY);
    pub(super) static MAX_THREADS: Local<Option<NonZeroUsize>> = Local(&MAX_THREADS_KEY);
    pub(super) static INSTALLED: Local<Option<NonNull<ThreadPool>>> = Local(&INSTALLED_KEY);
}

/// Runs `f` with the pool that free functions and parallel iterators use on
/// this thread right now: the pool of the innermost enclosing
/// [`ThreadPool::install`] or parallel closure, otherwise the global pool.
pub(crate) fn with_current<R>(f: impl FnOnce(&ThreadPool) -> R) -> R {
    with_enclosing(|pool| match pool {
        Some(pool) => f(pool),
        None => f(global::get()),
    })
}

/// Like [`with_current`], but passes `None` instead of the global pool if
/// the current thread is not running anything for a pool.
pub(crate) fn with_enclosing<R>(f: impl FnOnce(Option<&ThreadPool>) -> R) -> R {
    if let Some(pool) = INSTALLED.get() {
        // SAFETY: `install` keeps the pool borrowed for as long as the
        // marker is set, and clears it before returning or unwinding.
        return f(Some(unsafe { pool.as_ref() }));
    }
    if let Some(participant) = CURRENT.get() {
        // SAFETY: user code only runs on a marked thread while that thread
        // takes part in a round or a guest's call or runs a task (see
        // `Participant::registry`). The registry is alive until that ends,
        // and `f` returns before.
        return f(Some(unsafe { participant.registry.as_ref().handle() }));
    }
    f(None)
}

/// Whether `pool` is the one made current by [`ThreadPool::install`].
pub(crate) fn is_installed(pool: &ThreadPool) -> bool {
    INSTALLED.get().is_some_and(|installed| {
        // SAFETY: as in `with_enclosing`.
        let installed = unsafe { installed.as_ref() };
        core::ptr::eq(installed.registry(), pool.registry())
    })
}

impl ThreadPool {
    /// Runs `f` with this pool as the current one: free functions such as
    /// [`for_each_index`](crate::for_each_index) and parallel iterators
    /// called inside `f` on this thread use this pool instead of the global
    /// one.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let sum: u64 = pool.install(|| (0..1000u64).into_par_iter().sum());
    /// assert_eq!(sum, 499_500);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn install<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<NonNull<ThreadPool>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                INSTALLED.set(self.0);
            }
        }
        let _restore = Restore(INSTALLED.replace(Some(NonNull::from(self))));
        f()
    }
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

/// Undoes [`mark_worker_thread`], before the thread lets go of the registry.
pub(crate) fn unmark_worker_thread() {
    CURRENT.set(None);
}

/// Marks the current thread as participant `index` of `registry` until
/// dropped.
#[must_use = "the marker is cleared when the guard is dropped"]
pub(crate) struct NestedGuard {
    previous: Option<Participant>,
    installed: Option<NonNull<ThreadPool>>,
}

impl NestedGuard {
    pub(crate) fn enter(registry: &Registry, index: usize) -> Self {
        Self {
            previous: CURRENT.replace(Some(Participant {
                registry: NonNull::from(registry),
                index,
            })),
            // Inside the round, the round's own pool is the current one.
            installed: INSTALLED.take(),
        }
    }
}

impl Drop for NestedGuard {
    fn drop(&mut self) {
        CURRENT.set(self.previous);
        INSTALLED.set(self.installed);
    }
}
