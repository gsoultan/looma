// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! [`MapItem`]: what `map` does, with a name.

use core::ops::Range;

use super::super::{Exact, IndexedParallelIterator, Internal, ParallelIterator};
use crate::pool::PieceLen;

/// A function on items whose type has a name, unlike that of a closure.
///
/// For collections that keep their items in a `Vec` or another collection
/// with a parallel iterator, and yield them in another form.
/// [`IntoParallelIterator::Iter`](super::super::IntoParallelIterator::Iter)
/// must be a type that can be written down.
pub trait MapItem<T>: Sync {
    /// The type of the new item.
    type Output;

    /// Makes the new item from the old one.
    fn map_item(&self, item: T) -> Self::Output;
}

/// Transforms every item of `iter` with `f`, like
/// [`map`](ParallelIterator::map).
///
/// ```
/// use looma::iter::plumbing::{MapItem, MapItems, map_items};
/// use looma::iter::{Enumerate, IntoIter};
/// use looma::prelude::*;
///
/// #[derive(Debug, PartialEq)]
/// struct Id { arena: u32, index: usize }
///
/// struct Arena<T> { number: u32, items: Vec<T> }
///
/// /// Turns an index into an id of this arena.
/// struct WithId(u32);
///
/// impl<T> MapItem<(usize, T)> for WithId {
///     type Output = (Id, T);
///
///     fn map_item(&self, (index, item): (usize, T)) -> (Id, T) {
///         (Id { arena: self.0, index }, item)
///     }
/// }
///
/// impl<T: Send> IntoParallelIterator for Arena<T> {
///     type Iter = MapItems<Enumerate<IntoIter<T>>, WithId>;
///     type Item = (Id, T);
///
///     fn into_par_iter(self) -> Self::Iter {
///         map_items(self.items.into_par_iter().enumerate(), WithId(self.number))
///     }
/// }
///
/// let arena = Arena { number: 7, items: vec!["a", "b"] };
/// let last = arena.into_par_iter().find_last(|_| true);
/// assert_eq!(last, Some((Id { arena: 7, index: 1 }, "b")));
/// ```
pub fn map_items<I, F>(iter: I, f: F) -> MapItems<I, F>
where
    I: ParallelIterator,
    F: MapItem<I::Item>,
{
    MapItems { base: iter, f }
}

/// Parallel iterator that transforms the items of another one. See
/// [`map_items`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct MapItems<I, F> {
    base: I,
    f: F,
}

impl<I, F> ParallelIterator for MapItems<I, F>
where
    I: ParallelIterator,
    F: MapItem<I::Item>,
{
    type Item = F::Output;
    const EXACT: Exact = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn piece_len(&self, _: Internal) -> PieceLen {
        self.base.piece_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = F::Output> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.map(|item| self.f.map_item(item))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = F::Output> {
        let Self { base, f } = self;
        base.into_seq(Internal).map(move |item| f.map_item(item))
    }
}

impl<I, F> IndexedParallelIterator for MapItems<I, F>
where
    I: IndexedParallelIterator,
    F: MapItem<I::Item>,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = F::Output> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.map(|item| self.f.map_item(item))
    }
}
