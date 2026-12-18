// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Collecting parallel iterators into vectors.

use core::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Internal, IntoParallelIterator, ParallelIterator};
use crate::pool;

/// Conversion from a [`ParallelIterator`], used by
/// [`collect`](ParallelIterator::collect).
pub trait FromParallelIterator<T> {
    /// Builds the collection from the items of `iter`, in order.
    fn from_par_iter<I>(iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>;
}

impl<T: Send> FromParallelIterator<T> for Vec<T> {
    fn from_par_iter<I>(iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        let iter = iter.into_par_iter();
        if I::Iter::EXACT {
            let mut vec = Vec::new();
            exact_into(&iter, &mut vec);
            vec
        } else {
            in_runs(&iter)
        }
    }
}

/// A raw pointer that may be shared between threads, for writing disjoint
/// elements of one buffer.
struct SendPtr<T>(*mut T);

impl<T> SendPtr<T> {
    /// Accessed through a method so closures capture the whole wrapper
    /// (which is `Sync`) rather than the raw pointer field.
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: only used to move `T` values into disjoint slots from several
// threads, which needs `T: Send`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

/// Collects an iterator that claims to yield one item per base index
/// straight into `target`, replacing its contents.
///
/// The claim is checked rather than trusted: the items are only exposed
/// if every slot was written.
pub(super) fn exact_into<I>(iter: &I, target: &mut Vec<I::Item>)
where
    I: ParallelIterator,
    I::Item: Send,
{
    let len = iter.base_len(Internal);
    target.clear();
    target.reserve(len);
    let buffer = SendPtr(target.as_mut_ptr());
    let written = AtomicUsize::new(0);
    pool::with_current(|pool| {
        pool.for_each_range_min(0..len, iter.min_len(Internal), |range: Range<usize>| {
            let mut count = 0;
            // SAFETY: the pool passes every index exactly once, and `iter`
            // is borrowed from the consumer that owns it.
            let items = unsafe { iter.piece(Internal, range.clone()) };
            for (index, item) in range.zip(items) {
                // SAFETY: `index < len <= capacity`, and each index belongs
                // to exactly one piece, so this slot is in bounds and
                // written by this thread only.
                unsafe { buffer.get().add(index).write(item) };
                count += 1;
            }
            // Relaxed: read after the call returns, which happens after
            // every thread finished.
            written.fetch_add(count, Ordering::Relaxed);
        });
    });
    // Each piece writes a prefix of its own slots, so every slot is
    // initialized exactly when the total count is `len`. If a closure
    // panicked we never get here and the written items are leaked.
    assert!(
        written.into_inner() == len,
        "a parallel iterator yielded fewer items than its length"
    );
    // SAFETY: all `len` slots are initialized (checked above) and within
    // the capacity reserved above.
    unsafe { target.set_len(len) };
}

/// Items produced from a contiguous run of base indices starting at `start`.
struct Run<T> {
    start: usize,
    end: usize,
    items: Vec<T>,
}

/// Collects an iterator that may skip items: each thread buffers the items
/// of the contiguous runs it processed, and the runs are put back in base
/// order at the end.
fn in_runs<I>(iter: &I) -> Vec<I::Item>
where
    I: ParallelIterator,
    I::Item: Send,
{
    let mut runs: Vec<Run<I::Item>> = pool::with_current(|pool| {
        pool.fold_reduce_min(
            0..iter.base_len(Internal),
            iter.min_len(Internal),
            Vec::new,
            |mut runs: Vec<Run<I::Item>>, range| {
                // SAFETY: `fold_reduce` passes every index exactly once,
                // and `iter` is borrowed from the consumer that owns it.
                let items = unsafe { iter.piece(Internal, range.clone()) };
                match runs.last_mut() {
                    Some(run) if run.end == range.start => {
                        run.end = range.end;
                        run.items.extend(items);
                    }
                    _ => runs.push(Run {
                        start: range.start,
                        end: range.end,
                        items: items.collect(),
                    }),
                }
                runs
            },
            |mut a, mut b| {
                a.append(&mut b);
                a
            },
        )
    });
    runs.sort_unstable_by_key(|run| run.start);
    let mut result = Vec::with_capacity(runs.iter().map(|run| run.items.len()).sum());
    for run in runs {
        result.extend(run.items);
    }
    result
}
