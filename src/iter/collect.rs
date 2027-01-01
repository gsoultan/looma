// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Collecting parallel iterators into vectors.

use core::ops::Range;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::{Exact, Internal, IntoParallelIterator, ParallelIterator};
use crate::{CancelToken, pool};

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
        if I::Iter::EXACT == Exact::No {
            return in_runs(&iter);
        }
        let mut vec = Vec::new();
        exact_into(&iter, &mut vec);
        vec
    }
}

/// Extending a collection with the items of a parallel iterator.
pub trait ParallelExtend<T> {
    /// Appends the items of `iter`, in order.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut squares = vec![0u32];
    /// squares.par_extend((1..4u32).into_par_iter().map(|x| x * x));
    /// assert_eq!(squares, [0, 1, 4, 9]);
    /// ```
    fn par_extend<I>(&mut self, iter: I)
    where
        I: IntoParallelIterator<Item = T>;
}

impl<T: Send> ParallelExtend<T> for Vec<T> {
    fn par_extend<I>(&mut self, iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let iter = iter.into_par_iter();
        if I::Iter::EXACT == Exact::No {
            self.append(&mut in_runs(&iter));
        } else {
            exact_append(&iter, self);
        }
    }
}

/// Implements `FromParallelIterator` for collections that are built from
/// a `Vec` collected in parallel. Building them is sequential.
macro_rules! from_vec {
    ($(
        $(#[$doc:meta])*
        impl[$($param:tt)*] for $target:ty, item $item:ty, where ($($bounds:tt)*);
    )*) => {$(
        $(#[$doc])*
        impl<$($param)*> FromParallelIterator<$item> for $target
        where
            $($bounds)*
        {
            fn from_par_iter<I>(iter: I) -> Self
            where
                I: IntoParallelIterator<Item = $item>,
            {
                Vec::from_par_iter(iter).into_iter().collect()
            }
        }
    )*};
}

from_vec! {
    /// Collects key-value pairs; later pairs win, as with `Iterator::collect`.
    impl[K, V, S] for HashMap<K, V, S>, item (K, V),
        where (K: Eq + Hash + Send, V: Send, S: BuildHasher + Default);
    impl[T, S] for HashSet<T, S>, item T, where (T: Eq + Hash + Send, S: BuildHasher + Default);
    /// Collects key-value pairs; later pairs win, as with `Iterator::collect`.
    impl[K, V] for BTreeMap<K, V>, item (K, V), where (K: Ord + Send, V: Send);
    impl[T] for BTreeSet<T>, item T, where (T: Ord + Send);
    impl[T] for BinaryHeap<T>, item T, where (T: Ord + Send);
    impl[T] for VecDeque<T>, item T, where (T: Send);
    impl[T] for Box<[T]>, item T, where (T: Send);
    impl[] for String, item char, where ();
    impl['a] for String, item &'a str, where ();
    impl[] for String, item String, where ();
}

/// Collects an iterator of results: `Ok` with every value if no item is
/// an error, otherwise `Err` with one of the errors. All threads stop soon
/// after the first error.
///
/// ```
/// use looma::prelude::*;
///
/// let parsed: Result<Vec<u32>, _> = ["1", "2", "3"].par_iter().map(|s| s.parse::<u32>()).collect();
/// assert_eq!(parsed, Ok(vec![1, 2, 3]));
/// let parsed: Result<Vec<u32>, _> = ["1", "x", "3"].par_iter().map(|s| s.parse::<u32>()).collect();
/// assert!(parsed.is_err());
/// ```
impl<C, T, E> FromParallelIterator<Result<T, E>> for Result<C, E>
where
    C: FromParallelIterator<T>,
    T: Send,
    E: Send,
{
    fn from_par_iter<I>(iter: I) -> Self
    where
        I: IntoParallelIterator<Item = Result<T, E>>,
    {
        let error = Mutex::new(None);
        let token = CancelToken::new();
        let values = C::from_par_iter(iter.into_par_iter().with_cancel(&token).filter_map(
            |item| match item {
                Ok(value) => Some(value),
                Err(failure) => {
                    lock(&error).get_or_insert(failure);
                    token.cancel();
                    None
                }
            },
        ));
        match error.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(failure) => Err(failure),
            None => Ok(values),
        }
    }
}

/// Collects an iterator of options: `Some` with every value if no item is
/// `None`, otherwise `None`. All threads stop soon after the first `None`.
///
/// ```
/// use looma::prelude::*;
///
/// let halves: Option<Vec<u32>> = [2, 4, 6].par_iter().map(|x| (x % 2 == 0).then(|| x / 2)).collect();
/// assert_eq!(halves, Some(vec![1, 2, 3]));
/// let halves: Option<Vec<u32>> = [2, 5, 6].par_iter().map(|x| (x % 2 == 0).then(|| x / 2)).collect();
/// assert_eq!(halves, None);
/// ```
impl<C, T> FromParallelIterator<Option<T>> for Option<C>
where
    C: FromParallelIterator<T>,
    T: Send,
{
    fn from_par_iter<I>(iter: I) -> Self
    where
        I: IntoParallelIterator<Item = Option<T>>,
    {
        let token = CancelToken::new();
        let values =
            C::from_par_iter(iter.into_par_iter().with_cancel(&token).filter_map(|item| {
                if item.is_none() {
                    token.cancel();
                }
                item
            }));
        (!token.is_cancelled()).then_some(values)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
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
pub(super) fn exact_into<I>(iter: &I, target: &mut Vec<I::Item>)
where
    I: ParallelIterator,
    I::Item: Send,
{
    target.clear();
    exact_append(iter, target);
}

/// Appends the items of an iterator that claims to yield one item per
/// base index straight to the end of `target`.
///
/// The claim is checked rather than trusted: the items are only exposed
/// if every slot was written.
fn exact_append<I>(iter: &I, target: &mut Vec<I::Item>)
where
    I: ParallelIterator,
    I::Item: Send,
{
    let len = iter.base_len(Internal);
    let offset = target.len();
    target.reserve(len);
    // SAFETY: `offset + len <= capacity` after the reserve above.
    let buffer = SendPtr(unsafe { target.as_mut_ptr().add(offset) });
    let written = AtomicUsize::new(0);
    pool::with_current(|pool| {
        pool.for_each_piece(0..len, iter.piece_len(Internal), |range: Range<usize>| {
            let (start, room) = (range.start, range.len());
            // SAFETY: the pool passes every index exactly once, and `iter`
            // is borrowed from the consumer that owns it.
            let items = unsafe { iter.piece(Internal, range) };
            // Read once: the compiler cannot know that writing an item leaves
            // the captured pointer alone, and would load it for each one.
            let slots = buffer.get();
            // `fold`, not a `for` loop: adapters such as `chain` only get a
            // tight inner loop that way.
            let count = items.fold(0, |count, item| {
                // Not checked for looma's own iterators in release builds,
                // where it would keep simple loops from being vectorized.
                if cfg!(debug_assertions) || I::EXACT != Exact::Yes {
                    assert!(count < room, "a piece yielded more items than its length");
                }
                // SAFETY: `count < room`: either that was just checked, or
                // the iterator is `Exact::Yes`, which only this crate can
                // set and which promises one item per index. So
                // `start + count` is in this piece's range. That is within
                // `0..len` and belongs to no other piece: the slot is in
                // bounds and written only here.
                unsafe { slots.add(start + count).write(item) };
                count + 1
            });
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
    // SAFETY: all `len` slots after `offset` are initialized (checked
    // above) and within the capacity reserved above.
    unsafe { target.set_len(offset + len) };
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
        pool.fold_reduce_pieces(
            0..iter.base_len(Internal),
            iter.piece_len(Internal),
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
    let total: usize = runs.iter().map(|run| run.items.len()).sum();
    let mut runs = runs.into_iter();
    // The first run's buffer becomes the result, so its items are not
    // copied again; with one run (small inputs) nothing is.
    let Some(first) = runs.next() else {
        return Vec::new();
    };
    let mut result = first.items;
    result.reserve_exact(total - result.len());
    for run in runs {
        result.extend(run.items);
    }
    result
}
