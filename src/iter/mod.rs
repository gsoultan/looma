// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators in the style of rayon's `par_iter()`.
//!
//! Bring the traits into scope with `use looma::prelude::*;`, then turn a
//! slice, `Vec` or integer range into a parallel iterator, chain adapters,
//! and finish with a consumer:
//!
//! ```
//! use looma::prelude::*;
//!
//! let values: Vec<u64> = (0..10_000).collect();
//! let sum_of_even_squares: u64 = values
//!     .par_iter()
//!     .filter(|&&x| x % 2 == 0)
//!     .map(|&x| x * x)
//!     .sum();
//! assert_eq!(sum_of_even_squares, (0..10_000u64).filter(|x| x % 2 == 0).map(|x| x * x).sum());
//! ```
//!
//! ## How it differs from rayon
//!
//! A looma parallel iterator is a *source* with a known number of base
//! items (a slice, a `Vec`, a range, chunks of a slice or the bytes of a
//! string) plus a chain of
//! adapters. Consumers hand contiguous pieces of the source to the pool's
//! loop scheduler, and each piece runs as an ordinary sequential
//! [`Iterator`], fully inlined. There are no boxed jobs and no recursive
//! splitting, so every consumer except the collecting ones is
//! allocation-free.
//!
//! Supported adapters: [`map`](ParallelIterator::map),
//! [`filter`](ParallelIterator::filter),
//! [`filter_map`](ParallelIterator::filter_map),
//! [`copied`](ParallelIterator::copied), [`cloned`](ParallelIterator::cloned),
//! [`flat_map`](ParallelIterator::flat_map),
//! [`flatten`](ParallelIterator::flatten),
//! [`chain`](ParallelIterator::chain), [`fold`](ParallelIterator::fold),
//! [`try_fold`](ParallelIterator::try_fold),
//! [`map_init`](ParallelIterator::map_init),
//! [`map_with`](ParallelIterator::map_with),
//! [`inspect`](ParallelIterator::inspect),
//! [`update`](ParallelIterator::update),
//! [`with_cancel`](ParallelIterator::with_cancel),
//! [`enumerate`](IndexedParallelIterator::enumerate),
//! [`zip`](IndexedParallelIterator::zip),
//! [`chunks`](IndexedParallelIterator::chunks),
//! [`rev`](IndexedParallelIterator::rev),
//! [`take`](IndexedParallelIterator::take),
//! [`skip`](IndexedParallelIterator::skip) and
//! [`step_by`](IndexedParallelIterator::step_by). Any sequential iterator
//! can be a source too, through [`par_bridge`](ParallelBridge::par_bridge), and
//! so can your own collections, through the traits in [`plumbing`]. See
//! `MIGRATION.md` in the repository for what is not supported and how to
//! rewrite it.
//!
//! ## Which pool runs it
//!
//! The pool of the enclosing parallel closure or
//! [`ThreadPool::install`](crate::ThreadPool::install) call if there is
//! one, otherwise the global pool.

mod adapters;
mod bridge;
mod chunk_by;
mod collect;
mod collections;
mod moving;
pub mod plumbing;
mod sort;
mod sources;
mod text;

use core::iter::{Product, Sum};
use core::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use adapters::Prototype;
pub use adapters::{
    Chain, Cloned, Copied, Enumerate, Filter, FilterMap, FlatMap, FlatMapIter, Flatten,
    FlattenIter, Fold, FoldWith, Inspect, ItemChunks, Map, MapInit, MapWith, MaxLen, MinLen,
    Positions, Rev, Skip, StepBy, Take, TryFold, TryFoldWith, Update, WithCancel, Zip,
};
pub use bridge::{IterBridge, ParallelBridge};
pub use chunk_by::ChunkBy;
pub use collect::{FromParallelIterator, ParallelExtend};
pub use moving::{Drain, IntoIter, ParallelDrainFull, ParallelDrainRange};
pub use sources::{
    Chunks, ChunksMut, IntoParallelRefIterator, IntoParallelRefMutIterator, Iter, IterMut,
    ParallelSlice, ParallelSliceMut, RangeIter, Windows,
};
pub use text::{CharIndices, Chars, Lines, ParallelString, SplitWhitespace};

use crate::CancelToken;
use crate::pool::{self, PieceLen};
use sealed::{Exact, Internal};

/// Keeps the traits' internal methods out of reach of other crates.
mod sealed {
    /// Passed to the internal methods of [`ParallelIterator`] and
    /// [`IndexedParallelIterator`](super::IndexedParallelIterator). Other
    /// crates cannot name this type, so they can neither call those methods
    /// nor implement the traits, which keeps them free to change.
    #[derive(Clone, Copy, Debug)]
    #[allow(unreachable_pub)]
    pub struct Internal;

    /// Whether an iterator yields exactly one item per base index.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[allow(unreachable_pub)]
    pub enum Exact {
        /// Not in general.
        No,
        /// Another crate promised it in safe code, so that `unsafe` code
        /// must not rely on it.
        Promised,
        /// `unsafe` code may rely on it.
        Yes,
    }

    impl Exact {
        /// For an iterator made of two others.
        pub(crate) const fn and(self, other: Self) -> Self {
            match (self, other) {
                (Self::No, _) | (_, Self::No) => Self::No,
                (Self::Promised, _) | (_, Self::Promised) => Self::Promised,
                (Self::Yes, Self::Yes) => Self::Yes,
            }
        }
    }
}

/// Base items searched between two checks of the shared "found" flag by
/// the early-exit consumers. Small enough to stop quickly, large enough
/// that the check does not show up in the inner loop.
const SEARCH_BLOCK: usize = 64;

/// Conversion into a [`ParallelIterator`].
///
/// Implemented for slices, arrays, `Vec`, ranges of integers, the standard
/// library's maps, sets, deques, lists and heaps, `Option` and `Result`, by
/// value and by reference where that makes sense, and for every parallel
/// iterator itself.
///
/// ```
/// use looma::prelude::*;
/// use std::collections::HashMap;
///
/// let mut stock = HashMap::from([("bolts", 40), ("nuts", 7), ("gears", 0)]);
/// stock.par_iter_mut().for_each(|(_, count)| *count += 1);
/// assert_eq!(stock.par_iter().map(|(_, count)| count).sum::<i32>(), 50);
/// ```
///
/// Slices, arrays by reference, `Vec`s, deques and ranges are split between
/// the threads as they are. For the others, the calling thread first gathers
/// the items, or references to them, into a `Vec`.
pub trait IntoParallelIterator {
    /// The parallel iterator produced.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// The type of item the iterator yields.
    type Item;

    /// Converts `self` into a parallel iterator.
    fn into_par_iter(self) -> Self::Iter;
}

impl<I: ParallelIterator> IntoParallelIterator for I {
    type Iter = I;
    type Item = I::Item;

    fn into_par_iter(self) -> I {
        self
    }
}

/// An iterator whose items are processed in parallel.
///
/// See the [module docs](self) for an overview.
///
/// The trait is sealed: its implementations are the sources and adapters
/// in this module. To iterate over a collection of your own, implement one
/// of the small traits in [`plumbing`], which turn into a
/// `ParallelIterator`.
///
/// ```compile_fail
/// use looma::prelude::*;
///
/// struct Mine;
/// impl ParallelIterator for Mine {
///     type Item = u32;
/// }
/// ```
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub trait ParallelIterator: Sized + Sync {
    /// The type of item this iterator yields.
    type Item;

    /// Whether the iterator yields exactly one item per base index, in
    /// index order. Lets `collect` write straight into its destination.
    #[doc(hidden)]
    const EXACT: Exact = Exact::No;

    /// Number of base indices of the source.
    #[doc(hidden)]
    fn base_len(&self, _: Internal) -> usize;

    /// How many base indices to hand to a thread at a time. Set by
    /// [`with_min_len`](IndexedParallelIterator::with_min_len) and
    /// [`with_max_len`](IndexedParallelIterator::with_max_len).
    #[doc(hidden)]
    fn piece_len(&self, _: Internal) -> PieceLen {
        PieceLen::ANY
    }

    /// A sequential iterator over the items that come from the base
    /// indices in `range`.
    ///
    /// # Safety
    ///
    /// `range` must lie within `0..self.base_len(Internal)`, and over the whole
    /// life of `self` no base index may be requested more than once.
    /// Sources that hand out `&mut` or owned items rely on this.
    #[doc(hidden)]
    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item>;

    /// All items as one sequential iterator that owns its source, for
    /// iterators that are walked inside another one's piece.
    ///
    /// Counts as requesting every base index, so by the contract of
    /// [`piece`](Self::piece) nothing was requested before.
    #[doc(hidden)]
    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item>;

    /// Calls `f` on every item.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values = vec![1, 2, 3, 4];
    /// values.par_iter_mut().for_each(|v| *v *= 10);
    /// assert_eq!(values, [10, 20, 30, 40]);
    /// ```
    fn for_each<F>(self, f: F)
    where
        F: Fn(Self::Item) + Sync,
    {
        pool::with_current(|pool| {
            pool.for_each_piece(
                0..self.base_len(Internal),
                self.piece_len(Internal),
                |range| {
                    // SAFETY: the pool passes every index exactly once.
                    let piece = unsafe { self.piece(Internal, range) };
                    // Not `for_each`: on slices, only the loop that `fold`
                    // runs is simple enough to be vectorized.
                    piece.fold((), |(), item| f(item));
                },
            );
        });
    }

    /// Transforms every item with `f`.
    fn map<F, R>(self, f: F) -> Map<Self, F>
    where
        F: Fn(Self::Item) -> R + Sync,
    {
        Map::new(self, f)
    }

    /// Transforms every item with `f`, which also gets mutable access to
    /// a state made by `init`.
    ///
    /// Use it for scratch buffers, random number generators or anything
    /// else that is expensive to create per item. `init` runs once per
    /// piece of work, so a thread may create several states; never rely on
    /// how many.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words = ["looma", "parallel", "iterators"];
    /// let upper: Vec<String> = words
    ///     .par_iter()
    ///     .map_init(String::new, |buffer, word| {
    ///         buffer.clear();
    ///         buffer.extend(word.chars().map(|c| c.to_ascii_uppercase()));
    ///         buffer.clone()
    ///     })
    ///     .collect();
    /// assert_eq!(upper, ["LOOMA", "PARALLEL", "ITERATORS"]);
    /// ```
    fn map_init<Init, S, F, R>(self, init: Init, f: F) -> MapInit<Self, Init, F>
    where
        Init: Fn() -> S + Sync,
        F: Fn(&mut S, Self::Item) -> R + Sync,
    {
        MapInit::new(self, init, f)
    }

    /// Calls `f` on every item with mutable access to a state made by
    /// `init`, which runs once per piece of work. See
    /// [`map_init`](Self::map_init).
    ///
    /// ```
    /// use looma::prelude::*;
    /// use std::sync::atomic::{AtomicU64, Ordering};
    ///
    /// let total = AtomicU64::new(0);
    /// (0..10_000u64).into_par_iter().for_each_init(Vec::new, |scratch, x| {
    ///     scratch.clear();
    ///     scratch.push(x);
    ///     total.fetch_add(scratch[0], Ordering::Relaxed);
    /// });
    /// assert_eq!(total.into_inner(), 49_995_000);
    /// ```
    fn for_each_init<Init, S, F>(self, init: Init, f: F)
    where
        Init: Fn() -> S + Sync,
        F: Fn(&mut S, Self::Item) + Sync,
    {
        self.map_init(init, f).for_each(|()| {});
    }

    /// Transforms every item with `f`, which also gets mutable access to a
    /// clone of `init`.
    ///
    /// Like [`map_init`](Self::map_init), with a value to clone instead of a
    /// function: `init` is cloned once per piece of work.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let sizes: Vec<usize> = (0..4usize)
    ///     .into_par_iter()
    ///     .map_with(Vec::new(), |scratch, n| {
    ///         scratch.clear();
    ///         scratch.resize(n * n, 0u8);
    ///         scratch.len()
    ///     })
    ///     .collect();
    /// assert_eq!(sizes, [0, 1, 4, 9]);
    /// ```
    fn map_with<T, F, R>(self, init: T, f: F) -> MapWith<Self, T, F>
    where
        T: Send + Clone,
        F: Fn(&mut T, Self::Item) -> R + Sync,
    {
        MapWith::new(self, init, f)
    }

    /// Calls `f` on every item with mutable access to a clone of `init`,
    /// which is cloned once per piece of work. Handy for channels:
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let (sender, receiver) = std::sync::mpsc::channel();
    /// (0..100u32).into_par_iter().for_each_with(sender, |sender, x| {
    ///     sender.send(x).unwrap();
    /// });
    /// assert_eq!(receiver.iter().sum::<u32>(), 4950);
    /// ```
    fn for_each_with<T, F>(self, init: T, f: F)
    where
        T: Send + Clone,
        F: Fn(&mut T, Self::Item) + Sync,
    {
        self.map_with(init, f).for_each(|()| {});
    }

    /// Calls `f` on a reference to every item, then passes the item on.
    ///
    /// ```
    /// use looma::prelude::*;
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    ///
    /// let seen = AtomicUsize::new(0);
    /// let even = (0..100u32)
    ///     .into_par_iter()
    ///     .inspect(|_| {
    ///         seen.fetch_add(1, Ordering::Relaxed);
    ///     })
    ///     .filter(|x| x % 2 == 0)
    ///     .count();
    /// assert_eq!((seen.into_inner(), even), (100, 50));
    /// ```
    fn inspect<F>(self, f: F) -> Inspect<Self, F>
    where
        F: Fn(&Self::Item) + Sync,
    {
        Inspect::new(self, f)
    }

    /// Changes every item in place with `f` before passing it on.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let rows = vec![vec![3, 1, 2], vec![9, 8]];
    /// let sorted: Vec<Vec<i32>> = rows.into_par_iter().update(|row| row.sort()).collect();
    /// assert_eq!(sorted, [vec![1, 2, 3], vec![8, 9]]);
    /// ```
    fn update<F>(self, f: F) -> Update<Self, F>
    where
        F: Fn(&mut Self::Item) + Sync,
    {
        Update::new(self, f)
    }

    /// Folds the items of each piece of work into an accumulator that
    /// starts at `identity()`, and yields the accumulators.
    ///
    /// Follow it with a consumer that combines them, usually
    /// [`reduce`](Self::reduce) or [`sum`](Self::sum). How many
    /// accumulators there are depends on how the work was split, so
    /// `fold` must give the same final result for any split.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// // Count words longer than 4 letters, with one counter per piece.
    /// let words = ["a", "parallel", "fold", "accumulates", "counts"];
    /// let long: usize = words
    ///     .par_iter()
    ///     .fold(|| 0usize, |count, w| count + usize::from(w.len() > 4))
    ///     .sum();
    /// assert_eq!(long, 3);
    /// ```
    fn fold<Id, F, T>(self, identity: Id, fold: F) -> Fold<Self, Id, F>
    where
        Id: Fn() -> T + Sync,
        F: Fn(T, Self::Item) -> T + Sync,
    {
        Fold::new(self, identity, fold)
    }

    /// Like [`fold`](Self::fold), with an accumulator that starts as a clone
    /// of `init`.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let sum: u32 = (1..=10u32).into_par_iter().fold_with(0, |sum, x| sum + x).sum();
    /// assert_eq!(sum, 55);
    /// ```
    fn fold_with<F, T>(self, init: T, fold: F) -> FoldWith<Self, T, F>
    where
        T: Send + Clone,
        F: Fn(T, Self::Item) -> T + Sync,
    {
        FoldWith::new(self, init, fold)
    }

    /// Like [`fold`](Self::fold), for a function that can fail: yields one
    /// `Result` per piece of work, and leaves a piece at its first error.
    ///
    /// Follow it with [`try_reduce`](Self::try_reduce), which stops the other
    /// pieces too.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let total = |inputs: &[&str]| {
    ///     inputs
    ///         .par_iter()
    ///         .try_fold(|| 0u32, |sum, s| s.parse::<u32>().map(|x| sum + x))
    ///         .try_reduce(|| 0, |a, b| Ok(a + b))
    /// };
    /// assert_eq!(total(&["1", "2", "3"]), Ok(6));
    /// assert!(total(&["1", "two", "3"]).is_err());
    /// ```
    fn try_fold<T, E, Id, F>(self, identity: Id, fold: F) -> TryFold<Self, Id, F>
    where
        Id: Fn() -> T + Sync,
        F: Fn(T, Self::Item) -> Result<T, E> + Sync,
    {
        TryFold::new(self, identity, fold)
    }

    /// Like [`try_fold`](Self::try_fold), with an accumulator that starts as
    /// a clone of `init`.
    fn try_fold_with<T, E, F>(self, init: T, fold: F) -> TryFoldWith<Self, T, F>
    where
        T: Send + Clone,
        F: Fn(T, Self::Item) -> Result<T, E> + Sync,
    {
        TryFoldWith::new(self, init, fold)
    }

    /// Keeps the items for which `predicate` returns `true`.
    fn filter<P>(self, predicate: P) -> Filter<Self, P>
    where
        P: Fn(&Self::Item) -> bool + Sync,
    {
        Filter::new(self, predicate)
    }

    /// Transforms every item with `f` and keeps the `Some` results.
    fn filter_map<F, R>(self, f: F) -> FilterMap<Self, F>
    where
        F: Fn(Self::Item) -> Option<R> + Sync,
    {
        FilterMap::new(self, f)
    }

    /// Transforms every item into a parallel iterator with `f`, and yields
    /// the items of all of those, in order.
    ///
    /// Only the outer iterator is split between threads: the items that
    /// come from one outer item are processed on one thread, one after the
    /// other. With few outer items that expand to very many, make the
    /// parallel call inside the closure instead, for example
    /// `outer.map(|x| inner(x).sum::<u64>()).sum()`.
    ///
    /// For closures that return an array, an `Option` or any other
    /// sequential iterator, use [`flat_map_iter`](Self::flat_map_iter).
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let triangle: Vec<u32> = (0..5u32).into_par_iter().flat_map(|row| 0..row).collect();
    /// assert_eq!(triangle, [0, 0, 1, 0, 1, 2, 0, 1, 2, 3]);
    /// ```
    fn flat_map<F, R>(self, f: F) -> FlatMap<Self, F>
    where
        F: Fn(Self::Item) -> R + Sync,
        R: IntoParallelIterator,
    {
        FlatMap::new(self, f)
    }

    /// Like [`flat_map`](Self::flat_map), for closures that return a
    /// sequential iterator or collection.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let letters: String = ["loo", "ma"].par_iter().flat_map_iter(|word| word.chars()).collect();
    /// assert_eq!(letters, "looma");
    /// ```
    fn flat_map_iter<F, R>(self, f: F) -> FlatMapIter<Self, F>
    where
        F: Fn(Self::Item) -> R + Sync,
        R: IntoIterator,
    {
        FlatMapIter::new(self, f)
    }

    /// Yields the items of the collections or parallel iterators that this
    /// iterator yields, in order.
    ///
    /// The same as [`flat_map`](Self::flat_map) with a function that returns
    /// its argument: one inner collection is processed on one thread.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let rows = vec![vec![1, 2], vec![], vec![3]];
    /// let all: Vec<i32> = rows.into_par_iter().flatten().collect();
    /// assert_eq!(all, [1, 2, 3]);
    /// ```
    fn flatten(self) -> Flatten<Self>
    where
        Self::Item: IntoParallelIterator,
    {
        Flatten::new(self)
    }

    /// Like [`flatten`](Self::flatten), for items that are sequential
    /// iterators or collections.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let some = [Some(1), None, Some(3)];
    /// let sum: i32 = some.par_iter().flatten_iter().sum();
    /// assert_eq!(sum, 4);
    /// ```
    fn flatten_iter(self) -> FlattenIter<Self>
    where
        Self::Item: IntoIterator,
    {
        FlattenIter::new(self)
    }

    /// Yields the items of this iterator, then those of `other`.
    ///
    /// The result is indexed if both sides are. To set a minimum piece
    /// size, call [`with_min_len`](IndexedParallelIterator::with_min_len)
    /// after `chain`: of two different minimums, the smaller one applies.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let (head, tail) = (vec![1, 2, 3], vec![4, 5]);
    /// let all: Vec<i32> = head.par_iter().chain(&tail).copied().collect();
    /// assert_eq!(all, [1, 2, 3, 4, 5]);
    /// ```
    ///
    /// # Panics
    ///
    /// The consumer panics if the sides have more than `usize::MAX` items
    /// together.
    fn chain<C>(self, other: C) -> Chain<Self, C::Iter>
    where
        C: IntoParallelIterator<Item = Self::Item>,
    {
        Chain::new(self, other.into_par_iter())
    }

    /// Copies the items of an iterator over references.
    fn copied<'a, T>(self) -> Copied<Self>
    where
        Self: ParallelIterator<Item = &'a T>,
        T: Copy + 'a,
    {
        Copied::new(self)
    }

    /// Clones the items of an iterator over references.
    fn cloned<'a, T>(self) -> Cloned<Self>
    where
        Self: ParallelIterator<Item = &'a T>,
        T: Clone + 'a,
    {
        Cloned::new(self)
    }

    /// Stops yielding items soon after `token` is cancelled.
    ///
    /// The token is checked every few dozen items on each thread, so some
    /// items may still be processed after the call to
    /// [`CancelToken::cancel`]. Items that are skipped are dropped.
    ///
    /// ```
    /// use looma::CancelToken;
    /// use looma::prelude::*;
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    ///
    /// let token = CancelToken::new();
    /// let seen = AtomicUsize::new(0);
    /// (0..1_000_000usize).into_par_iter().with_cancel(&token).for_each(|i| {
    ///     seen.fetch_add(1, Ordering::Relaxed);
    ///     if i == 10 {
    ///         token.cancel();
    ///     }
    /// });
    /// assert!(token.is_cancelled());
    /// assert!(seen.into_inner() < 1_000_000);
    /// ```
    fn with_cancel(self, token: &CancelToken) -> WithCancel<'_, Self> {
        WithCancel::new(self, token)
    }

    /// Combines all items with `op`, starting each thread from `identity()`.
    ///
    /// `op` must be associative and commutative, and `identity()` must be
    /// its identity element. Returns `identity()` for an empty iterator.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let longest = ["a", "bbb", "cc"].par_iter().map(|s| s.len()).reduce(|| 0, usize::max);
    /// assert_eq!(longest, 3);
    /// ```
    fn reduce<Id, Op>(self, identity: Id, op: Op) -> Self::Item
    where
        Self::Item: Send,
        Id: Fn() -> Self::Item + Sync,
        Op: Fn(Self::Item, Self::Item) -> Self::Item + Sync,
    {
        fold_reduce(
            &self,
            &identity,
            // SAFETY: see `fold_reduce`.
            &|acc, range| unsafe { self.piece(Internal, range) }.fold(acc, &op),
            &op,
        )
    }

    /// Combines all items with `op`, which must be associative and
    /// commutative. Returns `None` for an empty iterator.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words = ["to", "parallel", "or"];
    /// let longest = words.par_iter().copied().reduce_with(|a, b| if b.len() > a.len() { b } else { a });
    /// assert_eq!(longest, Some("parallel"));
    /// ```
    fn reduce_with<Op>(self, op: Op) -> Option<Self::Item>
    where
        Self::Item: Send,
        Op: Fn(Self::Item, Self::Item) -> Self::Item + Sync,
    {
        self.map(Some).reduce(
            || None,
            |a, b| match (a, b) {
                (Some(a), Some(b)) => Some(op(a, b)),
                (a, b) => a.or(b),
            },
        )
    }

    /// Sums the items.
    ///
    /// Floating-point sums depend on how the work was split; use
    /// [`fold_reduce_deterministic`](crate::fold_reduce_deterministic) when
    /// the result must be reproducible.
    fn sum<S>(self) -> S
    where
        S: Send + Sum<Self::Item> + Sum<S>,
    {
        fold_reduce(
            &self,
            &|| core::iter::empty::<Self::Item>().sum::<S>(),
            &|acc, range| {
                // SAFETY: see `fold_reduce`.
                let piece = unsafe { self.piece(Internal, range) };
                [acc, piece.sum::<S>()].into_iter().sum()
            },
            &|a, b| [a, b].into_iter().sum(),
        )
    }

    /// Multiplies the items.
    fn product<P>(self) -> P
    where
        P: Send + Product<Self::Item> + Product<P>,
    {
        fold_reduce(
            &self,
            &|| core::iter::empty::<Self::Item>().product::<P>(),
            &|acc, range| {
                // SAFETY: see `fold_reduce`.
                let piece = unsafe { self.piece(Internal, range) };
                [acc, piece.product::<P>()].into_iter().product()
            },
            &|a, b| [a, b].into_iter().product(),
        )
    }

    /// Counts the items.
    fn count(self) -> usize {
        fold_reduce(
            &self,
            &|| 0,
            // SAFETY: see `fold_reduce`.
            &|acc, range| acc + unsafe { self.piece(Internal, range) }.count(),
            &|a, b| a + b,
        )
    }

    /// Returns the smallest item, or `None` if the iterator is empty.
    /// Among equal minima, which one is returned is unspecified.
    fn min(self) -> Option<Self::Item>
    where
        Self::Item: Ord + Send,
    {
        self.select(Internal, |candidate, best| candidate < best)
    }

    /// Returns the largest item, or `None` if the iterator is empty.
    /// Among equal maxima, which one is returned is unspecified.
    fn max(self) -> Option<Self::Item>
    where
        Self::Item: Ord + Send,
    {
        self.select(Internal, |candidate, best| candidate > best)
    }

    /// Returns the item with the smallest key, or `None` if the iterator
    /// is empty. Among equal minima, which one is returned is unspecified.
    ///
    /// `key` is called once per item.
    fn min_by_key<K, F>(self, key: F) -> Option<Self::Item>
    where
        Self::Item: Send,
        K: Ord + Send,
        F: Fn(&Self::Item) -> K + Sync,
    {
        select_by_key(&self, &key, |candidate, best| candidate < best)
    }

    /// Returns the item with the largest key, or `None` if the iterator
    /// is empty. Among equal maxima, which one is returned is unspecified.
    ///
    /// `key` is called once per item.
    fn max_by_key<K, F>(self, key: F) -> Option<Self::Item>
    where
        Self::Item: Send,
        K: Ord + Send,
        F: Fn(&Self::Item) -> K + Sync,
    {
        select_by_key(&self, &key, |candidate, best| candidate > best)
    }

    /// Returns the smallest item according to `compare`, or `None` if the
    /// iterator is empty. Among equal minima, which one is returned is
    /// unspecified.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let values = [2.5f64, -1.0, 7.25];
    /// assert_eq!(values.par_iter().min_by(|a, b| a.total_cmp(b)), Some(&-1.0));
    /// ```
    fn min_by<F>(self, compare: F) -> Option<Self::Item>
    where
        Self::Item: Send,
        F: Fn(&Self::Item, &Self::Item) -> core::cmp::Ordering + Sync,
    {
        self.select(Internal, |candidate, best| compare(candidate, best).is_lt())
    }

    /// Returns the largest item according to `compare`, or `None` if the
    /// iterator is empty. Among equal maxima, which one is returned is
    /// unspecified.
    fn max_by<F>(self, compare: F) -> Option<Self::Item>
    where
        Self::Item: Send,
        F: Fn(&Self::Item, &Self::Item) -> core::cmp::Ordering + Sync,
    {
        self.select(Internal, |candidate, best| compare(candidate, best).is_gt())
    }

    /// Keeps the item that `better(candidate, best)` prefers.
    #[doc(hidden)]
    fn select<B>(self, _: Internal, better: B) -> Option<Self::Item>
    where
        Self::Item: Send,
        B: Fn(&Self::Item, &Self::Item) -> bool + Sync,
    {
        let pick = |best: Option<Self::Item>, candidate: Self::Item| match best {
            Some(best) if !better(&candidate, &best) => Some(best),
            _ => Some(candidate),
        };
        fold_reduce(
            &self,
            &|| None,
            // SAFETY: see `fold_reduce`.
            &|acc, range| unsafe { self.piece(Internal, range) }.fold(acc, pick),
            &|a, b| match b {
                Some(b) => pick(a, b),
                None => a,
            },
        )
    }

    /// Collects the items into a collection, in order.
    ///
    /// This is the one family of consumers that allocates: the destination
    /// has to live on the heap. Collecting an iterator without `filter`,
    /// `filter_map`, `flat_map`, `with_cancel` or `par_bridge` into a `Vec` makes exactly one
    /// allocation; with them, each thread also buffers the items it keeps.
    /// To reuse a buffer, see
    /// [`collect_into_vec`](IndexedParallelIterator::collect_into_vec).
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let squares: Vec<u32> = (0..5u32).into_par_iter().map(|x| x * x).collect();
    /// assert_eq!(squares, [0, 1, 4, 9, 16]);
    /// ```
    fn collect<C>(self) -> C
    where
        C: FromParallelIterator<Self::Item>,
    {
        C::from_par_iter(self)
    }

    /// Splits the items of pairs into two collections, in order.
    ///
    /// The items are collected in parallel; filling the two collections
    /// is sequential.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let (small, big): (Vec<u32>, Vec<u32>) = (0..4u32).into_par_iter().map(|x| (x, x * 100)).unzip();
    /// assert_eq!(small, [0, 1, 2, 3]);
    /// assert_eq!(big, [0, 100, 200, 300]);
    /// ```
    fn unzip<A, B, FromA, FromB>(self) -> (FromA, FromB)
    where
        Self: ParallelIterator<Item = (A, B)>,
        A: Send,
        B: Send,
        FromA: Default + Extend<A>,
        FromB: Default + Extend<B>,
    {
        self.collect::<Vec<_>>().into_iter().unzip()
    }

    /// Splits the items into those for which `predicate` returns `true`
    /// and the others, keeping their order.
    ///
    /// `predicate` runs in parallel; filling the two collections is
    /// sequential.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let (even, odd): (Vec<u32>, Vec<u32>) = (0..6u32).into_par_iter().partition(|x| x % 2 == 0);
    /// assert_eq!(even, [0, 2, 4]);
    /// assert_eq!(odd, [1, 3, 5]);
    /// ```
    fn partition<A, B, P>(self, predicate: P) -> (A, B)
    where
        Self::Item: Send,
        A: Default + Extend<Self::Item>,
        B: Default + Extend<Self::Item>,
        P: Fn(&Self::Item) -> bool + Sync,
    {
        let tagged: Vec<(bool, Self::Item)> = self.map(|item| (predicate(&item), item)).collect();
        let (mut yes, mut no) = (A::default(), B::default());
        for (keep, item) in tagged {
            if keep {
                yes.extend(Some(item));
            } else {
                no.extend(Some(item));
            }
        }
        (yes, no)
    }

    /// Returns some item for which `predicate` returns `true`, stopping
    /// all threads soon after one is found. Not necessarily the first.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let found = (0..1_000_000u32).into_par_iter().find_any(|&x| x % 1000 == 999);
    /// assert!(found.is_some_and(|x| x % 1000 == 999));
    /// ```
    fn find_any<P>(self, predicate: P) -> Option<Self::Item>
    where
        Self::Item: Send,
        P: Fn(&Self::Item) -> bool + Sync,
    {
        search(&self, Match::Any, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }.find(&predicate)
        })
    }

    /// Returns the first item, in iteration order, for which `predicate`
    /// returns `true`. Threads stop searching positions after the best
    /// match found so far.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let first = (0..1_000_000u32).into_par_iter().find_first(|&x| x > 0 && x % 1000 == 0);
    /// assert_eq!(first, Some(1000));
    /// ```
    fn find_first<P>(self, predicate: P) -> Option<Self::Item>
    where
        Self::Item: Send,
        P: Fn(&Self::Item) -> bool + Sync,
    {
        search(&self, Match::First, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }.find(&predicate)
        })
    }

    /// Returns the last item, in iteration order, for which `predicate`
    /// returns `true`. The search starts at the end, and threads stop
    /// searching positions before the best match found so far.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let last = (0..1_000_000u32).into_par_iter().find_last(|&x| x % 1000 == 0);
    /// assert_eq!(last, Some(999_000));
    /// ```
    fn find_last<P>(self, predicate: P) -> Option<Self::Item>
    where
        Self::Item: Send,
        P: Fn(&Self::Item) -> bool + Sync,
    {
        search(&self, Match::Last, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }
                .filter(&predicate)
                .last()
        })
    }

    /// Returns `true` if `predicate` holds for any item, stopping all
    /// threads soon after one is found.
    fn any<P>(self, predicate: P) -> bool
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        search(&self, Match::Any, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }
                .any(&predicate)
                .then_some(())
        })
        .is_some()
    }

    /// Returns `true` if `predicate` holds for every item, stopping all
    /// threads soon after a counterexample is found.
    fn all<P>(self, predicate: P) -> bool
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        !self.any(|item| !predicate(item))
    }

    /// Applies `f` to items until it returns some, stopping all threads
    /// soon after; returns that result. Not necessarily the first in
    /// iteration order.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words = ["7", "x", "42", "y"];
    /// let number = words.par_iter().find_map_any(|w| w.parse::<u32>().ok());
    /// assert!(matches!(number, Some(7 | 42)));
    /// ```
    fn find_map_any<F, R>(self, f: F) -> Option<R>
    where
        F: Fn(Self::Item) -> Option<R> + Sync,
        R: Send,
    {
        search(&self, Match::Any, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }.find_map(&f)
        })
    }

    /// Returns `f` of the first item, in iteration order, for which it
    /// returns some.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words = ["x", "7", "y", "42"];
    /// assert_eq!(words.par_iter().find_map_first(|w| w.parse::<u32>().ok()), Some(7));
    /// ```
    fn find_map_first<F, R>(self, f: F) -> Option<R>
    where
        F: Fn(Self::Item) -> Option<R> + Sync,
        R: Send,
    {
        search(&self, Match::First, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }.find_map(&f)
        })
    }

    /// Returns `f` of the last item, in iteration order, for which it
    /// returns some. See [`find_last`](Self::find_last).
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words = ["x", "7", "y", "42", "z"];
    /// assert_eq!(words.par_iter().find_map_last(|w| w.parse::<u32>().ok()), Some(42));
    /// ```
    fn find_map_last<F, R>(self, f: F) -> Option<R>
    where
        F: Fn(Self::Item) -> Option<R> + Sync,
        R: Send,
    {
        search(&self, Match::Last, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }.filter_map(&f).last()
        })
    }

    /// Calls `f` on every item until one call returns an error, then stops
    /// all threads soon after and returns that error.
    ///
    /// If several items fail, which error is returned is unspecified.
    /// Items after the failing one may or may not have been processed.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let inputs = ["1", "2", "three", "4"];
    /// let result = inputs.par_iter().try_for_each(|s| s.parse::<u32>().map(drop));
    /// assert!(result.is_err());
    /// assert!(inputs[..2].par_iter().try_for_each(|s| s.parse::<u32>().map(drop)).is_ok());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error returned by `f`.
    fn try_for_each<F, E>(self, f: F) -> Result<(), E>
    where
        F: Fn(Self::Item) -> Result<(), E> + Sync,
        E: Send,
    {
        let failed = search(&self, Match::Any, &|block| {
            // SAFETY: see `search`.
            unsafe { self.piece(Internal, block) }
                .try_for_each(&f)
                .err()
        });
        match failed {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Like [`try_for_each`](Self::try_for_each), with mutable access to a
    /// state made by `init`, which runs once per piece of work. See
    /// [`map_init`](Self::map_init).
    ///
    /// ```
    /// use looma::prelude::*;
    /// use std::fmt::Write;
    ///
    /// let checked = (0..100u32).into_par_iter().try_for_each_init(String::new, |text, x| {
    ///     text.clear();
    ///     write!(text, "{x}")
    /// });
    /// assert_eq!(checked, Ok(()));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error returned by `f`.
    fn try_for_each_init<Init, S, F, E>(self, init: Init, f: F) -> Result<(), E>
    where
        Init: Fn() -> S + Sync,
        F: Fn(&mut S, Self::Item) -> Result<(), E> + Sync,
        E: Send,
    {
        // Not a `search`, whose small blocks would each get a new state.
        self.try_fold(&init, |mut state, item| f(&mut state, item).map(|()| state))
            .map(|folded| folded.map(drop))
            .try_reduce(|| (), |(), ()| Ok(()))
    }

    /// Like [`try_for_each`](Self::try_for_each), with mutable access to a
    /// clone of `init`, which is cloned once per piece of work.
    ///
    /// # Errors
    ///
    /// Returns an error returned by `f`.
    fn try_for_each_with<T, F, E>(self, init: T, f: F) -> Result<(), E>
    where
        T: Send + Clone,
        F: Fn(&mut T, Self::Item) -> Result<(), E> + Sync,
        E: Send,
    {
        let init = Prototype::new(init);
        self.try_for_each_init(|| init.get(), f)
    }

    /// Combines the `Ok` values of an iterator of results with `op`,
    /// stopping all threads soon after an item or a call of `op` is an
    /// error, and returning that error.
    ///
    /// `op` must be associative and commutative, and `identity()` must be
    /// its identity element. If several errors occur, which one is
    /// returned is unspecified.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let checked_sum = |values: &[u8]| {
    ///     values
    ///         .par_iter()
    ///         .map(|&v| Ok::<u8, &str>(v))
    ///         .try_reduce(|| 0, |a, b| a.checked_add(b).ok_or("overflow"))
    /// };
    /// assert_eq!(checked_sum(&[1, 2, 3]), Ok(6));
    /// assert_eq!(checked_sum(&[200, 100]), Err("overflow"));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error yielded by the iterator or returned by `op`.
    fn try_reduce<T, E, Id, Op>(self, identity: Id, op: Op) -> Result<T, E>
    where
        Self: ParallelIterator<Item = Result<T, E>>,
        T: Send,
        E: Send,
        Id: Fn() -> T + Sync,
        Op: Fn(T, T) -> Result<T, E> + Sync,
    {
        let stop = AtomicBool::new(false);
        let combine = |a: Result<T, E>, b: Result<T, E>| match (a, b) {
            (Ok(a), Ok(b)) => op(a, b).inspect_err(|_| stop.store(true, Ordering::Relaxed)),
            (Err(error), _) | (_, Err(error)) => Err(error),
        };
        fold_reduce(
            &self,
            &|| Ok(identity()),
            &|acc, range| {
                // SAFETY: see `fold_reduce`.
                let items = unsafe { self.piece(Internal, range) };
                if acc.is_err() || stop.load(Ordering::Relaxed) {
                    // A failure was seen: drop the items unprocessed.
                    drop(items);
                    return acc;
                }
                let mut acc = acc?;
                for item in items {
                    let next = item.and_then(|value| op(acc, value));
                    acc = match next {
                        Ok(value) => value,
                        Err(error) => {
                            stop.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    };
                }
                Ok(acc)
            },
            &combine,
        )
    }

    /// Like [`try_reduce`](Self::try_reduce) without an identity element:
    /// returns `None` for an empty iterator.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let product = |values: &[u8]| {
    ///     values
    ///         .par_iter()
    ///         .map(|&v| Ok::<u8, &str>(v))
    ///         .try_reduce_with(|a, b| a.checked_mul(b).ok_or("overflow"))
    /// };
    /// assert_eq!(product(&[]), None);
    /// assert_eq!(product(&[4, 5]), Some(Ok(20)));
    /// assert_eq!(product(&[40, 50]), Some(Err("overflow")));
    /// ```
    fn try_reduce_with<T, E, Op>(self, op: Op) -> Option<Result<T, E>>
    where
        Self: ParallelIterator<Item = Result<T, E>>,
        T: Send,
        E: Send,
        Op: Fn(T, T) -> Result<T, E> + Sync,
    {
        self.map(|item| item.map(Some))
            .try_reduce(
                || None,
                |a, b| match (a, b) {
                    (Some(a), Some(b)) => op(a, b).map(Some),
                    (a, b) => Ok(a.or(b)),
                },
            )
            .transpose()
    }
}

/// A [`ParallelIterator`] that yields exactly one item per position, so
/// items have indices and two iterators can be walked in lockstep.
///
/// Slices, vectors, chunks and ranges are indexed, and stay so through every
/// adapter except `filter`, `filter_map`, `flat_map`, `fold` and
/// `with_cancel`. Iterators from [`par_bridge`](ParallelBridge::par_bridge)
/// are not.
pub trait IndexedParallelIterator: ParallelIterator {
    /// Shortens the iterator to its first `len` items, dropping the rest.
    #[doc(hidden)]
    fn truncate(&mut self, _: Internal, len: usize);

    /// Drops the first `n` items, or all of them if there are fewer. Base
    /// index 0 is the first item left afterwards.
    #[doc(hidden)]
    fn advance(&mut self, _: Internal, n: usize);

    /// Like [`piece`](ParallelIterator::piece), from the last item to the
    /// first.
    ///
    /// # Safety
    ///
    /// The same as for [`piece`](ParallelIterator::piece): an index may be
    /// requested once, from either method.
    #[doc(hidden)]
    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = Self::Item>;

    /// Number of items.
    #[must_use]
    fn len(&self) -> usize {
        self.base_len(Internal)
    }

    /// Whether the iterator has no items.
    #[must_use]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pairs every item with its index.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values = vec![0usize; 100];
    /// values.par_iter_mut().enumerate().for_each(|(i, v)| *v = i * 2);
    /// assert_eq!(values[7], 14);
    /// ```
    fn enumerate(self) -> Enumerate<Self> {
        Enumerate::new(self)
    }

    /// Hands out at least `min` items at a time, so that inputs of up to
    /// `min` items run on the calling thread and larger ones use at most
    /// `len / min` threads.
    ///
    /// Dispatching a parallel call costs a few microseconds, which is more
    /// than a cheap loop over a few thousand items takes on one core. Set
    /// `min` to the number of items that take roughly 10 to 50 µs, and
    /// small inputs skip the pool without a separate sequential path.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let values: Vec<u64> = (0..1000).collect();
    /// // Under 100k items: summed on the calling thread.
    /// let sum: u64 = values.par_iter().with_min_len(100_000).sum();
    /// assert_eq!(sum, 499_500);
    /// ```
    fn with_min_len(self, min: usize) -> MinLen<Self> {
        MinLen::new(self, min)
    }

    /// Hands out at most `max` items at a time.
    ///
    /// By default a thread takes a 16th of its share of the items at a
    /// time. That is fine unless a few of the items take far longer than
    /// the rest: one thread may then hold several of them while the others
    /// run out of work. With `with_max_len(1)` every item can go to another
    /// thread, at the cost of one atomic operation per item.
    ///
    /// A minimum set with [`with_min_len`](Self::with_min_len) wins over a
    /// smaller maximum. A call that runs on one thread only may take all
    /// items at once.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let sizes = [1usize, 2, 1, 50_000, 60_000, 1, 2, 1];
    /// let sums: Vec<usize> = sizes
    ///     .par_iter()
    ///     .with_max_len(1)
    ///     .map(|&size| (0..size).sum())
    ///     .collect();
    /// assert_eq!(sums[3], 1_249_975_000);
    /// ```
    fn with_max_len(self, max: usize) -> MaxLen<Self> {
        MaxLen::new(self, max)
    }

    /// Keeps the first `n` items. Owned items after them are dropped.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let first: Vec<u32> = (0..100u32).into_par_iter().take(3).collect();
    /// assert_eq!(first, [0, 1, 2]);
    /// ```
    fn take(self, n: usize) -> Take<Self> {
        Take::new(self, n)
    }

    /// Skips the first `n` items. Owned skipped items are dropped right
    /// away.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let rest: Vec<u32> = (0..5u32).into_par_iter().skip(3).collect();
    /// assert_eq!(rest, [3, 4]);
    /// ```
    fn skip(self, n: usize) -> Skip<Self> {
        Skip::new(self, n)
    }

    /// Yields the first item and then every `step`-th one.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let every_third: Vec<u32> = (0..10u32).into_par_iter().step_by(3).collect();
    /// assert_eq!(every_third, [0, 3, 6, 9]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `step` is 0.
    fn step_by(self, step: usize) -> StepBy<Self> {
        StepBy::new(self, step)
    }

    /// Yields the items in reverse order.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let countdown: Vec<u32> = (1..4u32).into_par_iter().rev().collect();
    /// assert_eq!(countdown, [3, 2, 1]);
    /// // The last match: the first one from the back.
    /// let last = [5, 8, 1, 8, 3].par_iter().enumerate().rev().find_first(|(_, x)| **x == 8);
    /// assert_eq!(last, Some((3, &8)));
    /// ```
    fn rev(self) -> Rev<Self> {
        Rev::new(self)
    }

    /// Walks two indexed iterators in lockstep, stopping at the shorter.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let (a, b) = (vec![1, 2, 3], vec![10, 20, 30]);
    /// let dot: i32 = a.par_iter().zip(b.par_iter()).map(|(x, y)| x * y).sum();
    /// assert_eq!(dot, 140);
    /// ```
    fn zip<Z>(self, other: Z) -> Zip<Self, Z::Iter>
    where
        Z: IntoParallelIterator,
        Z::Iter: IndexedParallelIterator,
    {
        Zip::new(self, other.into_par_iter())
    }

    /// Like [`zip`](Self::zip), for iterators that must have the same length.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut totals = [1, 2, 3];
    /// totals.par_iter_mut().zip_eq(&[10, 20, 30]).for_each(|(total, x)| *total += x);
    /// assert_eq!(totals, [11, 22, 33]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the lengths differ.
    fn zip_eq<Z>(self, other: Z) -> Zip<Self, Z::Iter>
    where
        Z: IntoParallelIterator,
        Z::Iter: IndexedParallelIterator,
    {
        let other = other.into_par_iter();
        assert_eq!(
            self.len(),
            other.len(),
            "the iterators must have the same length"
        );
        Zip::new(self, other)
    }

    /// Groups the items into vectors of `size` items; the last one may be
    /// shorter.
    ///
    /// Every group is allocated. To group the items of a slice, use
    /// [`par_chunks`](ParallelSlice::par_chunks), which does not allocate.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let groups: Vec<Vec<u32>> = (0..5u32).into_par_iter().chunks(2).collect();
    /// assert_eq!(groups, [vec![0, 1], vec![2, 3], vec![4]]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `size` is 0.
    fn chunks(self, size: usize) -> ItemChunks<Self> {
        ItemChunks::new(self, size)
    }

    /// Compares the items with those of `other` like [`Iterator::cmp`]: the
    /// first pair that differs decides, then the lengths do.
    ///
    /// ```
    /// use looma::prelude::*;
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!([1, 2, 3].par_iter().cmp(&[1, 3]), Ordering::Less);
    /// ```
    fn cmp<C>(self, other: C) -> core::cmp::Ordering
    where
        C: IntoParallelIterator<Item = Self::Item>,
        C::Iter: IndexedParallelIterator,
        Self::Item: Ord,
    {
        let other = other.into_par_iter();
        let lengths = self.len().cmp(&other.len());
        self.zip(other)
            .map(|(a, b)| a.cmp(&b))
            .find_first(|order| order.is_ne())
            .unwrap_or(lengths)
    }

    /// Compares the items with those of `other` like
    /// [`Iterator::partial_cmp`]: the first pair that differs, or cannot be
    /// compared, decides, then the lengths do.
    fn partial_cmp<C>(self, other: C) -> Option<core::cmp::Ordering>
    where
        C: IntoParallelIterator,
        C::Iter: IndexedParallelIterator,
        Self::Item: PartialOrd<C::Item>,
    {
        let other = other.into_par_iter();
        let lengths = self.len().cmp(&other.len());
        self.zip(other)
            .map(|(a, b)| a.partial_cmp(&b))
            .find_first(|&order| order != Some(core::cmp::Ordering::Equal))
            .unwrap_or(Some(lengths))
    }

    /// Whether the items are equal to those of `other`, and as many.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// assert!((0..1000u32).into_par_iter().eq((0..1000u32).into_par_iter()));
    /// ```
    fn eq<C>(self, other: C) -> bool
    where
        C: IntoParallelIterator,
        C::Iter: IndexedParallelIterator,
        Self::Item: PartialEq<C::Item>,
    {
        let other = other.into_par_iter();
        self.len() == other.len() && self.zip(other).all(|(a, b)| a == b)
    }

    /// Whether the items differ from those of `other`, or their number does.
    fn ne<C>(self, other: C) -> bool
    where
        C: IntoParallelIterator,
        C::Iter: IndexedParallelIterator,
        Self::Item: PartialEq<C::Item>,
    {
        !self.eq(other)
    }

    /// Collects the items into `target`, in order, replacing its contents.
    ///
    /// Reuses `target`'s buffer: if its capacity is at least
    /// [`len`](Self::len), this does not allocate.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut doubled = Vec::with_capacity(4);
    /// [1, 2, 3, 4].par_iter().map(|x| x * 2).collect_into_vec(&mut doubled);
    /// assert_eq!(doubled, [2, 4, 6, 8]);
    /// ```
    fn collect_into_vec(self, target: &mut Vec<Self::Item>)
    where
        Self::Item: Send,
    {
        collect::exact_into(&self, target);
    }

    /// The indices of the items for which `predicate` returns `true`.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let even: Vec<usize> = [3, 8, 1, 6].par_iter().positions(|x| x % 2 == 0).collect();
    /// assert_eq!(even, [1, 3]);
    /// ```
    fn positions<P>(self, predicate: P) -> Positions<Self, P>
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        Positions::new(self, predicate)
    }

    /// Returns the index of some item for which `predicate` returns
    /// `true`, stopping all threads soon after one is found.
    fn position_any<P>(self, predicate: P) -> Option<usize>
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        search(&self, Match::Any, &|block| {
            let start = block.start;
            // SAFETY: see `search`.
            let offset = unsafe { self.piece(Internal, block) }.position(&predicate)?;
            Some(start + offset)
        })
    }

    /// Returns the index of the first item for which `predicate` returns
    /// `true`.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let values = [3, 8, 1, 8, 5];
    /// assert_eq!(values.par_iter().position_first(|&x| x == 8), Some(1));
    /// ```
    fn position_first<P>(self, predicate: P) -> Option<usize>
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        search(&self, Match::First, &|block| {
            let start = block.start;
            // SAFETY: see `search`.
            let offset = unsafe { self.piece(Internal, block) }.position(&predicate)?;
            Some(start + offset)
        })
    }

    /// Returns the index of the last item for which `predicate` returns
    /// `true`.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let values = [3, 8, 1, 8, 5];
    /// assert_eq!(values.par_iter().position_last(|&x| x == 8), Some(3));
    /// ```
    fn position_last<P>(self, predicate: P) -> Option<usize>
    where
        P: Fn(Self::Item) -> bool + Sync,
    {
        let len = self.len();
        self.rev()
            .position_first(predicate)
            .map(|from_back| len - 1 - from_back)
    }
}

/// Keeps the item whose key `better(candidate_key, best_key)` prefers,
/// computing each item's key once.
fn select_by_key<I, K>(
    iter: &I,
    key: &(impl Fn(&I::Item) -> K + Sync),
    better: impl Fn(&K, &K) -> bool + Sync,
) -> Option<I::Item>
where
    I: ParallelIterator,
    I::Item: Send,
    K: Send,
{
    let pick = |best: Option<(K, I::Item)>, candidate: (K, I::Item)| match best {
        Some(best) if !better(&candidate.0, &best.0) => Some(best),
        _ => Some(candidate),
    };
    fold_reduce(
        iter,
        &|| None,
        &|acc, range| {
            // SAFETY: `fold_reduce` passes every base index exactly once,
            // and `iter` is borrowed from the consumer that owns it.
            unsafe { iter.piece(Internal, range) }
                .map(|item| (key(&item), item))
                .fold(acc, pick)
        },
        &|a, b| match b {
            Some(b) => pick(a, b),
            None => a,
        },
    )
    .map(|(_, item)| item)
}

/// Folds base ranges into a per-thread accumulator and reduces those.
///
/// Every base index of `iter` is covered by exactly one range passed to
/// `fold`, and `iter` is borrowed from a consumer that owns it, so `fold`
/// may call [`ParallelIterator::piece`] on the ranges it receives.
fn fold_reduce<I, T>(
    iter: &I,
    identity: &(impl Fn() -> T + Sync),
    fold: &(impl Fn(T, Range<usize>) -> T + Sync),
    reduce: &(impl Fn(T, T) -> T + Sync),
) -> T
where
    I: ParallelIterator,
    T: Send,
{
    pool::with_current(|pool| {
        pool.fold_reduce_pieces(
            0..iter.base_len(Internal),
            iter.piece_len(Internal),
            identity,
            fold,
            reduce,
        )
    })
}

/// Which match a [`search`] returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Match {
    /// Whichever is found first, by any thread.
    Any,
    /// The first in iteration order.
    First,
    /// The last in iteration order.
    Last,
}

/// Shared engine of the early-exit consumers.
///
/// Calls `look` on blocks of at most [`SEARCH_BLOCK`] base items until one
/// returns a match. Every base index is covered by at most one block, and
/// `iter` is borrowed from a consumer that owns it, so `look` may call
/// [`ParallelIterator::piece`] on the block it receives. If the first or the
/// last match is `wanted`, only blocks behind the best match so far are
/// skipped; otherwise a match stops every thread. Skipped items are dropped.
fn search<I, T>(
    iter: &I,
    wanted: Match,
    look: &(impl Fn(Range<usize>) -> Option<T> + Sync),
) -> Option<T>
where
    I: ParallelIterator,
    T: Send,
{
    let len = iter.base_len(Internal);
    // A search for the last match walks the blocks from the back. Positions
    // below are steps of the walk, and this gives the base items at some.
    let base = |steps: Range<usize>| match wanted {
        Match::Any | Match::First => steps,
        Match::Last => len - steps.end..len - steps.start,
    };
    // Blocks starting at or after this position cannot improve the result.
    let limit = AtomicUsize::new(usize::MAX);
    let earlier = |a: Option<(usize, T)>, b: Option<(usize, T)>| match (a, b) {
        (Some(a), Some(b)) => Some(if b.0 < a.0 { b } else { a }),
        (a, b) => a.or(b),
    };
    pool::with_current(|pool| {
        pool.fold_reduce_pieces(
            0..len,
            iter.piece_len(Internal),
            || None,
            |mut best, range| {
                let mut start = range.start;
                while start < range.end {
                    // Relaxed: the flag is only a hint to stop early. The
                    // result itself travels through `fold_reduce`.
                    if start >= limit.load(Ordering::Relaxed) {
                        // SAFETY: these indices were not requested yet, and
                        // will not be: the loop ends here.
                        drop(unsafe { iter.piece(Internal, base(start..range.end)) });
                        break;
                    }
                    let block = start..range.end.min(start + SEARCH_BLOCK);
                    start = block.end;
                    let position = block.start;
                    if let Some(found) = look(base(block)) {
                        let stop_at = if wanted == Match::Any { 0 } else { position };
                        limit.fetch_min(stop_at, Ordering::Relaxed);
                        best = earlier(best, Some((position, found)));
                    }
                }
                best
            },
            earlier,
        )
    })
    .map(|(_, found)| found)
}
