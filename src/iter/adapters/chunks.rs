// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The adapter that groups items into vectors.

use core::ops::Range;

use super::{Exact, IndexedParallelIterator, Internal, ParallelIterator, PieceLen};

/// See [`IndexedParallelIterator::chunks`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct ItemChunks<I> {
    base: I,
    size: usize,
}

impl<I: IndexedParallelIterator> ItemChunks<I> {
    pub(in crate::iter) fn new(base: I, size: usize) -> Self {
        assert!(size != 0, "chunk size must not be zero");
        Self { base, size }
    }

    /// The base items in the chunks at `range`.
    fn base_range(&self, range: &Range<usize>) -> Range<usize> {
        let len = self.base.base_len(Internal);
        let bound = |index: usize| index.saturating_mul(self.size).min(len);
        bound(range.start)..bound(range.end)
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for ItemChunks<I> {
    type Item = Vec<I::Item>;
    const EXACT: Exact = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal).div_ceil(self.size)
    }

    fn piece_len(&self, _: Internal) -> PieceLen {
        self.base.piece_len(Internal).div_ceil(self.size)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item> {
        let range = self.base_range(&range);
        FromFront {
            left: range.len(),
            // SAFETY: disjoint chunks cover disjoint base ranges, all within
            // the base; otherwise forwarded from our caller.
            items: unsafe { self.base.piece(Internal, range) },
            size: self.size,
        }
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item> {
        FromFront {
            left: self.base.base_len(Internal),
            items: self.base.into_seq(Internal),
            size: self.size,
        }
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for ItemChunks<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len.saturating_mul(self.size));
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n.saturating_mul(self.size));
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = Self::Item> {
        FromBack {
            base: &self.base,
            left: self.base_range(&range),
            size: self.size,
        }
    }
}

/// Groups `items`, of which there are `left`, from the first on.
struct FromFront<S> {
    items: S,
    left: usize,
    size: usize,
}

impl<S: Iterator> Iterator for FromFront<S> {
    type Item = Vec<S::Item>;

    fn next(&mut self) -> Option<Vec<S::Item>> {
        if self.left == 0 {
            return None;
        }
        let len = self.left.min(self.size);
        self.left -= len;
        let mut chunk = Vec::with_capacity(len);
        chunk.extend(self.items.by_ref().take(len));
        Some(chunk)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let chunks = self.left.div_ceil(self.size);
        (chunks, Some(chunks))
    }
}

/// Groups the base items at `left`, which starts at a chunk's first item,
/// from the last chunk to the first. None of them was requested yet.
struct FromBack<'a, I: IndexedParallelIterator> {
    base: &'a I,
    left: Range<usize>,
    size: usize,
}

impl<I: IndexedParallelIterator> Iterator for FromBack<'_, I> {
    type Item = Vec<I::Item>;

    fn next(&mut self) -> Option<Vec<I::Item>> {
        let last = self.left.len().div_ceil(self.size).checked_sub(1)?;
        let chunk = self.left.start + last * self.size..self.left.end;
        self.left.end = chunk.start;
        // SAFETY: in bounds, and requested once because it was cut off
        // `left` first.
        Some(unsafe { self.base.piece(Internal, chunk) }.collect())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let chunks = self.left.len().div_ceil(self.size);
        (chunks, Some(chunks))
    }
}

impl<I: IndexedParallelIterator> Drop for FromBack<'_, I> {
    fn drop(&mut self) {
        // Takes out what was not reached, so that owned items are dropped.
        // SAFETY: as in `next`.
        drop(unsafe { self.base.piece(Internal, self.left.clone()) });
    }
}
