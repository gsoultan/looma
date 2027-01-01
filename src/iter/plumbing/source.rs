// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! [`Source`]: items that are read through a shared reference.

use core::ops::Range;

use super::super::{Exact, IndexedParallelIterator, Internal, ParallelIterator};
use super::piece_len;
use crate::pool::PieceLen;

/// Data of which any range of items can be read through a shared reference.
///
/// Typical for anything that stores its items in a slice or finds an item by
/// its number. For `&mut` or owned items, which must not be handed out
/// twice, there is [`Producer`](super::Producer).
///
/// See the [module docs](super) for a complete example.
pub trait Source: Sync {
    /// The type of item.
    type Item;

    /// Number of items. Asked for once, by [`from_source`].
    fn len(&self) -> usize;

    /// Whether there are no items.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The items at `range`, which lies within `0..self.len()`. There must
    /// be exactly `range.len()` of them.
    ///
    /// Several threads call this at the same time, for ranges of any
    /// length. If the iterator returned has a loop that is faster than
    /// repeated `next`, implement [`fold`](Iterator::fold) for it: most
    /// consumers use that.
    fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = Self::Item>;

    /// The fewest items worth handing to a thread, as with
    /// [`with_min_len`](IndexedParallelIterator::with_min_len).
    fn min_len(&self) -> usize {
        1
    }

    /// The most items to hand to a thread at a time, as with
    /// [`with_max_len`](IndexedParallelIterator::with_max_len).
    fn max_len(&self) -> usize {
        usize::MAX
    }
}

/// Turns a [`Source`] into a parallel iterator.
///
/// ```
/// use looma::iter::plumbing::{Source, from_source};
/// use looma::prelude::*;
/// use std::ops::Range;
///
/// /// One bit per item.
/// struct Bits<'a>(&'a [u64]);
///
/// impl Source for Bits<'_> {
///     type Item = bool;
///
///     fn len(&self) -> usize {
///         self.0.len() * 64
///     }
///
///     fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = bool> {
///         range.map(|i| self.0[i / 64] >> (i % 64) & 1 == 1)
///     }
/// }
///
/// let set: Vec<usize> = from_source(Bits(&[0b101, 1])).positions(|bit| bit).collect();
/// assert_eq!(set, [0, 2, 64]);
/// ```
///
/// A source that yields another number of items than it should gives wrong
/// results or makes the consumer panic.
pub fn from_source<S: Source>(source: S) -> FromSource<S> {
    FromSource {
        range: 0..source.len(),
        piece_len: piece_len(source.min_len(), source.max_len()),
        source,
    }
}

/// Parallel iterator over the items of a [`Source`]. See [`from_source`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FromSource<S> {
    source: S,
    /// The items that were not cut off.
    range: Range<usize>,
    piece_len: PieceLen,
}

impl<S: Source> FromSource<S> {
    /// The items at `range`, counted from the first one not cut off.
    #[inline]
    fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = S::Item> {
        self.source
            .items(self.range.start + range.start..self.range.start + range.end)
    }
}

impl<S: Source> ParallelIterator for FromSource<S> {
    type Item = S::Item;
    const EXACT: Exact = Exact::Promised;

    fn base_len(&self, _: Internal) -> usize {
        self.range.len()
    }

    fn piece_len(&self, _: Internal) -> PieceLen {
        self.piece_len
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = S::Item> {
        self.items(range)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = S::Item> {
        Owned(self)
    }
}

impl<S: Source> IndexedParallelIterator for FromSource<S> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.range.end = self.range.start + len.min(self.range.len());
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.range.start += n.min(self.range.len());
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = S::Item> {
        self.items(range).rev()
    }
}

/// Walks a source that it owns. It cannot also hold an iterator that borrows
/// from the source, so `next` asks for one item at a time.
struct Owned<S>(FromSource<S>);

impl<S: Source> Iterator for Owned<S> {
    type Item = S::Item;

    fn next(&mut self) -> Option<S::Item> {
        let index = self.0.range.next()?;
        self.0.source.items(index..index + 1).next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.range.size_hint()
    }

    fn fold<B, F: FnMut(B, S::Item) -> B>(self, init: B, f: F) -> B {
        self.0.items(0..self.0.range.len()).fold(init, f)
    }
}
