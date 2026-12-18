// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::pool::{self, ThreadPool};

/// A flag for stopping parallel work early, from any thread.
///
/// Cancellation is cooperative: the work that honours a token checks it
/// between chunks, so it stops soon after [`cancel`](Self::cancel), not
/// instantly. Checking costs one relaxed atomic load, and a token never
/// allocates.
///
/// Use it with
/// [`for_each_range_cancellable`](ThreadPool::for_each_range_cancellable),
/// with [`ParallelIterator::with_cancel`](crate::iter::ParallelIterator::with_cancel),
/// or check [`is_cancelled`](Self::is_cancelled) inside any closure.
///
/// ```
/// use looma::CancelToken;
///
/// let token = CancelToken::new();
/// let finished = looma::for_each_range_cancellable(0..1_000_000, &token, |piece| {
///     if piece.contains(&500_000) {
///         token.cancel();
///     }
/// });
/// assert!(token.is_cancelled());
/// // `finished` is `false` unless the other threads had already done every
/// // other piece by the time the token was cancelled.
/// # let _ = finished;
/// ```
#[derive(Debug, Default)]
pub struct CancelToken {
    cancelled: AtomicBool,
}

impl CancelToken {
    /// Creates a token that is not cancelled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
        }
    }

    /// Asks the work that observes this token to stop.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether [`cancel`](Self::cancel) has been called since creation or
    /// the last [`reset`](Self::reset).
    #[inline]
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        // Relaxed: cancellation is a hint with no ordering guarantees;
        // whatever the work produced is returned through other channels.
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Clears the token so it can be reused for another run.
    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Relaxed);
    }
}

/// Largest sub-range passed to the closure of
/// [`ThreadPool::for_each_range_cancellable`] between two token checks.
const CANCEL_BLOCK: usize = 4096;

impl ThreadPool {
    /// Like [`for_each_range`](Self::for_each_range), but stops calling
    /// `f` once `token` is cancelled. Returns `true` if the whole range was
    /// processed, `false` if it was cut short.
    ///
    /// `f` receives sub-ranges of at most 4,096 indices, and the token is
    /// checked before each of them. If a single call of `f` can take long,
    /// also check [`CancelToken::is_cancelled`] inside it.
    pub fn for_each_range_cancellable<F>(
        &self,
        range: Range<usize>,
        token: &CancelToken,
        f: F,
    ) -> bool
    where
        F: Fn(Range<usize>) + Sync,
    {
        let skipped = AtomicBool::new(false);
        self.for_each_range(range, |piece| {
            let mut start = piece.start;
            while start < piece.end {
                if token.is_cancelled() {
                    // Relaxed: read after the call returns, which happens
                    // after every thread finished.
                    skipped.store(true, Ordering::Relaxed);
                    return;
                }
                let end = piece.end.min(start + CANCEL_BLOCK);
                f(start..end);
                start = end;
            }
        });
        !skipped.into_inner()
    }
}

/// Like [`for_each_range`](crate::for_each_range) on the current pool, but
/// stops once `token` is cancelled.
///
/// See [`ThreadPool::for_each_range_cancellable`].
pub fn for_each_range_cancellable<F>(range: Range<usize>, token: &CancelToken, f: F) -> bool
where
    F: Fn(Range<usize>) + Sync,
{
    pool::with_current(|pool| pool.for_each_range_cancellable(range, token, f))
}
