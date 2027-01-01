// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ops::Range;

use super::{IndexedParallelIterator, Internal, ParallelIterator};

/// See [`IndexedParallelIterator::positions`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Positions<I, P> {
    base: I,
    predicate: P,
}

impl<I, P> Positions<I, P> {
    pub(in crate::iter) fn new(base: I, predicate: P) -> Self {
        Self { base, predicate }
    }
}

/// The numbers from `start` on of the items that match.
fn matching<T>(
    start: usize,
    items: impl Iterator<Item = T>,
    predicate: impl Fn(T) -> bool,
) -> impl Iterator<Item = usize> {
    (start..)
        .zip(items)
        .filter_map(move |(index, item)| predicate(item).then_some(index))
}

impl<I, P> ParallelIterator for Positions<I, P>
where
    I: IndexedParallelIterator,
    P: Fn(I::Item) -> bool + Sync,
{
    type Item = usize;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = usize> {
        let start = range.start;
        // SAFETY: forwarded from our caller.
        let items = unsafe { self.base.piece(Internal, range) };
        matching(start, items, &self.predicate)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = usize> {
        matching(0, self.base.into_seq(Internal), self.predicate)
    }
}
