// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iteration over runs of a slice that belong together.

use core::fmt;
use core::ops::Range;

use super::{Internal, ParallelIterator};

/// Parallel iterator over the runs of a slice. See
/// [`ParallelSlice::par_chunk_by`](super::ParallelSlice::par_chunk_by).
///
/// The base indices are the items of the slice. A run belongs to the piece in
/// which its first item is.
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct ChunkBy<'a, T, P> {
    slice: &'a [T],
    together: P,
}

impl<'a, T, P> ChunkBy<'a, T, P> {
    pub(super) fn new(slice: &'a [T], together: P) -> Self {
        Self { slice, together }
    }
}

impl<T, P: Clone> Clone for ChunkBy<'_, T, P> {
    fn clone(&self) -> Self {
        Self::new(self.slice, self.together.clone())
    }
}

impl<T: fmt::Debug, P> fmt::Debug for ChunkBy<'_, T, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkBy")
            .field("slice", &self.slice)
            .finish_non_exhaustive()
    }
}

impl<'a, T, P> ParallelIterator for ChunkBy<'a, T, P>
where
    T: Sync,
    P: Fn(&T, &T) -> bool + Sync,
{
    type Item = &'a [T];

    fn base_len(&self, _: Internal) -> usize {
        self.slice.len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a [T]> {
        let mut runs = Runs {
            chunk_by: self,
            next: range.start,
            end: range.end,
        };
        if range.start > 0 && !range.is_empty() {
            // The run that reaches into this piece from the front is not ours.
            runs.next = self.run_end(range.start - 1, range.end);
        }
        runs
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a [T]> {
        self.slice.chunk_by(self.together)
    }
}

impl<T, P: Fn(&T, &T) -> bool> ChunkBy<'_, T, P> {
    /// Where the run that item `index` is in ends, or `limit` if it goes on
    /// at least that far.
    fn run_end(&self, index: usize, limit: usize) -> usize {
        self.slice[index..limit]
            .windows(2)
            .position(|pair| !(self.together)(&pair[0], &pair[1]))
            .map_or(limit, |last| index + last + 1)
    }
}

/// The runs that begin in `next..end`. A run begins at `next`, if that is
/// before `end`.
struct Runs<'i, 'a, T, P> {
    chunk_by: &'i ChunkBy<'a, T, P>,
    next: usize,
    end: usize,
}

impl<'a, T, P: Fn(&T, &T) -> bool> Iterator for Runs<'_, 'a, T, P> {
    type Item = &'a [T];

    fn next(&mut self) -> Option<&'a [T]> {
        if self.next >= self.end {
            return None;
        }
        let slice = self.chunk_by.slice;
        let start = self.next;
        self.next = self.chunk_by.run_end(start, slice.len());
        Some(&slice[start..self.next])
    }
}
