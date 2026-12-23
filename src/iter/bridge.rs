// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! `par_bridge`: a sequential iterator as a parallel source.

use core::ops::Range;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use super::{Internal, ParallelIterator};
use crate::ThreadPool;
use crate::pool;

/// `par_bridge()` for every sequential iterator that can be sent to
/// another thread.
pub trait ParallelBridge: Sized {
    /// Returns a parallel iterator that takes its items from this
    /// sequential one.
    ///
    /// The threads take turns calling `next`, one item at a time, and
    /// process the items in parallel. Nothing is read ahead, so this also
    /// works for iterators that wait for their items, such as
    /// [`mpsc::Receiver::into_iter`](std::sync::mpsc::Receiver).
    ///
    /// * **The order is lost.** `collect` returns the items in any order,
    ///   and `find_first` may return any match.
    /// * **It only pays off for expensive items.** Every item passes
    ///   through a lock. A slice, `Vec` or range is much faster with
    ///   `par_iter` or `into_par_iter`, and cheap items are faster
    ///   collected into a `Vec` first.
    /// * **After a [`chain`](ParallelIterator::chain) with a much longer
    ///   iterator**, a single thread may end up with all of the items. Make
    ///   two calls instead.
    ///
    /// If a consumer stops early, or a closure or `next` panics, no more
    /// items are taken.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let text = "3 5\n10 20\n7 7";
    /// let total: u32 = text
    ///     .lines()
    ///     .par_bridge()
    ///     .map(|line| line.split(' ').map(|n| n.parse::<u32>().unwrap()).product::<u32>())
    ///     .sum();
    /// assert_eq!(total, 15 + 200 + 49);
    /// ```
    fn par_bridge(self) -> IterBridge<Self>;
}

impl<I> ParallelBridge for I
where
    I: Iterator + Send,
    I::Item: Send,
{
    fn par_bridge(self) -> IterBridge<I> {
        IterBridge {
            iter: Mutex::new(self),
            stopped: AtomicBool::new(false),
            tickets: OnceLock::new(),
        }
    }
}

/// Parallel iterator over the items of a sequential one. See
/// [`ParallelBridge::par_bridge`].
///
/// The number of items is unknown, so the base indices are not items but
/// *tickets*, one per thread: whoever holds one takes items until there are
/// none left. A ticket that is requested late simply yields nothing.
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct IterBridge<I> {
    iter: Mutex<I>,
    /// Set once no more items should be taken: the iterator ended, or some
    /// ticket was dropped before that.
    stopped: AtomicBool,
    /// Fixed when first asked for, because the length of a source must not
    /// change while it is in use.
    tickets: OnceLock<usize>,
}

impl<I> ParallelIterator for IterBridge<I>
where
    I: Iterator + Send,
    I::Item: Send,
{
    type Item = I::Item;

    fn base_len(&self, _: Internal) -> usize {
        *self
            .tickets
            .get_or_init(|| pool::with_current(ThreadPool::num_threads))
    }

    unsafe fn piece(&self, _: Internal, _: Range<usize>) -> impl Iterator<Item = I::Item> {
        Ticket {
            bridge: self,
            finished: false,
        }
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        // Poisoned only if `next` panicked, but then nobody gets here.
        self.iter
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<I> IterBridge<I> {
    /// Locks the iterator, or returns `None` if this thread should leave
    /// the rest of the items to the others.
    ///
    /// `next` runs with the lock held and may make parallel calls of its
    /// own. A thread that waits for such a call to finish runs stolen jobs
    /// meanwhile, possibly another ticket of this bridge. So a thread must
    /// not block on the lock if the holder may be waiting for it:
    ///
    /// * if it is inside `next` itself, of this bridge or another one;
    /// * if it runs a stolen job other than the ticket, which may be part
    ///   of the holder's `next`.
    ///
    /// Leaving is always fine: the holder goes on taking items until there
    /// are none.
    fn lock(&self) -> Option<MutexGuard<'_, I>> {
        if IN_NEXT.get() || pool::stolen_jobs_running() > 1 {
            return self.iter.try_lock().ok();
        }
        // Poisoned if `next` panicked: the iterator is not usable any more.
        self.iter.lock().ok()
    }
}

thread_local! {
    /// Whether this thread is running the `next` of a bridged iterator.
    static IN_NEXT: Cell<bool> = const { Cell::new(false) };
}

/// Calls `next` with [`IN_NEXT`] set.
fn guarded_next<I: Iterator>(iter: &mut I) -> Option<I::Item> {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_NEXT.set(self.0);
        }
    }
    let _restore = Restore(IN_NEXT.replace(true));
    iter.next()
}

/// Takes items from the shared iterator until there are none.
struct Ticket<'a, I> {
    bridge: &'a IterBridge<I>,
    /// Whether this ticket is done taking items.
    finished: bool,
}

impl<I: Iterator> Iterator for Ticket<'_, I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        if self.finished {
            return None;
        }
        let item = self.bridge.lock().and_then(|mut iter| {
            // Relaxed: the end of the iterator is recorded with the lock
            // held, and an early stop is only a hint.
            if self.bridge.stopped.load(Ordering::Relaxed) {
                return None;
            }
            let item = guarded_next(&mut *iter);
            if item.is_none() {
                self.bridge.stopped.store(true, Ordering::Relaxed);
            }
            item
        });
        self.finished = item.is_none();
        item
    }
}

impl<I> Drop for Ticket<'_, I> {
    fn drop(&mut self) {
        // Dropped before the end: an early-exit consumer found what it was
        // looking for, a token was cancelled, or a closure panicked. No
        // consumer needs the remaining items then, and without this the
        // other threads would still take all of them.
        if !self.finished {
            self.bridge.stopped.store(true, Ordering::Relaxed);
        }
    }
}
