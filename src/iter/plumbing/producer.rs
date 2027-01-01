// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! [`Producer`]: data that can be cut in two at an index.

use core::fmt;
use core::hint;
use core::ops::Range;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};

use super::super::{Exact, IndexedParallelIterator, Internal, ParallelIterator};
use super::piece_len;
use crate::ThreadPool;
use crate::pool::{self, PieceLen};
use crate::sync::CachePadded;

/// Data that can be cut in two at any index, such as a `&mut` slice.
///
/// This is rayon's trait of the same name without `fold_with`, so an
/// implementation of one is an implementation of the other.
///
/// If any range of items can be read through a shared reference, implement
/// [`Source`](super::Source) instead: it needs no lock and no allocation.
pub trait Producer: Send + Sized {
    /// The type of item.
    type Item;
    /// The sequential iterator over a part.
    type IntoIter: Iterator<Item = Self::Item> + DoubleEndedIterator + ExactSizeIterator;

    /// The items of this part, one after the other.
    ///
    /// If the iterator has a loop that is faster than repeated `next`,
    /// implement [`fold`](Iterator::fold) for it: most consumers use that.
    fn into_iter(self) -> Self::IntoIter;

    /// Cuts this part in two: the first `index` items, and the rest.
    /// `index` is at most the number of items.
    ///
    /// Called once or twice per piece of work, with a lock held, so this
    /// should be quick, and must not make parallel calls.
    #[must_use]
    fn split_at(self, index: usize) -> (Self, Self);

    /// The fewest items worth handing to a thread, as with
    /// [`with_min_len`](IndexedParallelIterator::with_min_len). Asked for
    /// once, by [`from_producer`].
    fn min_len(&self) -> usize {
        1
    }

    /// The most items to hand to a thread at a time, as with
    /// [`with_max_len`](IndexedParallelIterator::with_max_len). Asked for
    /// once, by [`from_producer`].
    fn max_len(&self) -> usize {
        usize::MAX
    }
}

/// Turns a [`Producer`] of `len` items into a parallel iterator.
///
/// ```
/// use looma::iter::plumbing::{Producer, from_producer};
/// use looma::prelude::*;
/// use std::{iter, slice};
///
/// /// Two columns of a table, walked together.
/// struct Columns<'a>(&'a mut [f32], &'a mut [f32]);
///
/// impl<'a> Producer for Columns<'a> {
///     type Item = (&'a mut f32, &'a mut f32);
///     type IntoIter = iter::Zip<slice::IterMut<'a, f32>, slice::IterMut<'a, f32>>;
///
///     fn into_iter(self) -> Self::IntoIter {
///         self.0.iter_mut().zip(self.1)
///     }
///
///     fn split_at(self, index: usize) -> (Self, Self) {
///         let (a, rest_a) = self.0.split_at_mut(index);
///         let (b, rest_b) = self.1.split_at_mut(index);
///         (Self(a, b), Self(rest_a, rest_b))
///     }
/// }
///
/// let (mut position, mut speed) = (vec![0.0, 1.0, 2.0], vec![1.0, 1.0, 8.0]);
/// from_producer(3, Columns(&mut position, &mut speed)).for_each(|(position, speed)| {
///     *position += *speed;
///     *speed /= 2.0;
/// });
/// assert_eq!((position, speed), (vec![1.0, 2.0, 10.0], vec![0.5, 0.5, 4.0]));
/// ```
///
/// A producer that yields another number of items than it should gives wrong
/// results or makes the consumer panic.
pub fn from_producer<P: Producer>(len: usize, producer: P) -> FromProducer<P> {
    FromProducer {
        len,
        piece_len: piece_len(producer.min_len(), producer.max_len()),
        whole: Mutex::new(Some(producer)),
        blocks: OnceLock::new(),
    }
}

/// Parallel iterator over the items of a [`Producer`]. See
/// [`from_producer`].
///
/// Parts that a consumer does not reach are dropped with the iterator.
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FromProducer<P> {
    len: usize,
    piece_len: PieceLen,
    /// Empty once `blocks` is set.
    whole: Mutex<Option<P>>,
    /// Cut when a consumer starts, as only then is it known which pool does
    /// the work.
    blocks: OnceLock<Blocks<P>>,
}

/// The items in blocks of equal length, about one per thread.
///
/// Each thread starts in a block of the range of its own, so that it mostly
/// has one of these locks for itself. With a single lock for all, threads
/// would often have to sleep for it, which costs far more than a cut.
struct Blocks<P> {
    /// Length of each block but the last.
    size: usize,
    blocks: Box<[CachePadded<Mutex<Block<P>>>]>,
}

/// What was not requested yet of a block, in order. As threads take their
/// items from the front of what they have, this rarely is more than one or
/// two parts.
type Block<P> = Vec<Part<P>>;

struct Part<P> {
    /// Not empty.
    range: Range<usize>,
    producer: P,
}

impl<P> fmt::Debug for FromProducer<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FromProducer")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

/// Attempts to take a lock before a thread sleeps for it. A cut takes far
/// less time than it takes to fall asleep and wake up again. `Mutex` itself
/// gives up spinning as soon as any other thread sleeps for it.
const SPINS: u32 = 200;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    for _ in 0..SPINS {
        match mutex.try_lock() {
            Err(TryLockError::WouldBlock) => hint::spin_loop(),
            Ok(guard) => return guard,
            Err(TryLockError::Poisoned(guard)) => return guard.into_inner(),
        }
    }
    // A panic in `split_at` loses the part it was called on, and leaves the
    // others as they were.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<P: Producer> Blocks<P> {
    /// Cuts `whole`, which has `len` items, into at most `count` blocks.
    fn new(whole: Option<P>, len: usize, count: usize) -> Self {
        let size = len.div_ceil(count.max(1)).max(1);
        let mut blocks = Vec::with_capacity(len.div_ceil(size));
        let (mut rest, mut start) = (whole, 0);
        while let Some(producer) = rest.take_if(|_| start < len) {
            let end = len.min(start + size);
            let (producer, after) = if end < len {
                let (producer, after) = producer.split_at(size);
                (producer, Some(after))
            } else {
                (producer, None)
            };
            let range = start..end;
            blocks.push(CachePadded::new(Mutex::new(vec![Part { range, producer }])));
            (rest, start) = (after, end);
        }
        Self {
            size,
            blocks: blocks.into(),
        }
    }

    /// Takes out the items at `range`, which was not requested before.
    fn take(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = P::Item> {
        let blocks = if range.is_empty() {
            0..0
        } else {
            range.start / self.size..(range.end - 1) / self.size + 1
        };
        blocks.flat_map(move |index| {
            let start = index * self.size;
            let range = range.start.max(start)..range.end.min(start.saturating_add(self.size));
            take_from(&mut lock(&self.blocks[index]), &range).into_iter()
        })
    }
}

/// Takes the items at `range` out of a block.
///
/// # Panics
///
/// Panics if some of them are gone, which happens only after a panic in
/// `split_at`.
fn take_from<P: Producer>(block: &mut Block<P>, range: &Range<usize>) -> P {
    let index = block
        .partition_point(|part| part.range.start <= range.start)
        .checked_sub(1)
        .filter(|&index| range.end <= block[index].range.end)
        .expect("the producer panicked");
    let Part {
        range: part,
        producer,
    } = block.remove(index);

    let (before, producer) = if part.start < range.start {
        let (before, producer) = producer.split_at(range.start - part.start);
        (Some(before), producer)
    } else {
        (None, producer)
    };
    let (producer, after) = if range.end < part.end {
        let (producer, after) = producer.split_at(range.len());
        (producer, Some(after))
    } else {
        (producer, None)
    };
    if let Some(producer) = after {
        let range = range.end..part.end;
        block.insert(index, Part { range, producer });
    }
    if let Some(producer) = before {
        let range = part.start..range.start;
        block.insert(index, Part { range, producer });
    }
    producer
}

impl<P: Producer> FromProducer<P> {
    fn blocks(&self) -> &Blocks<P> {
        self.blocks.get_or_init(|| {
            let threads = pool::with_current(ThreadPool::num_threads);
            let count = threads.min(self.len.div_ceil(self.piece_len.min));
            Blocks::new(lock(&self.whole).take(), self.len, count)
        })
    }

    /// Replaces the producer, of which nothing was requested yet.
    fn cut(&mut self, cut: impl FnOnce(P) -> P) {
        debug_assert!(self.blocks.get().is_none(), "already in use");
        let whole = self.whole.get_mut().unwrap_or_else(PoisonError::into_inner);
        *whole = whole.take().map(cut);
    }
}

impl<P: Producer> ParallelIterator for FromProducer<P> {
    type Item = P::Item;
    const EXACT: Exact = Exact::Promised;

    fn base_len(&self, _: Internal) -> usize {
        self.len
    }

    fn piece_len(&self, _: Internal) -> PieceLen {
        // Every consumer asks for this right before it starts the other
        // threads. Cut now, because they would all have to wait for it
        // otherwise.
        self.blocks();
        self.piece_len
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = P::Item> {
        self.blocks().take(range)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = P::Item> {
        // Not in use yet, so this is all there is.
        let whole = self.whole.into_inner();
        whole
            .unwrap_or_else(PoisonError::into_inner)
            .into_iter()
            .flat_map(P::into_iter)
    }
}

impl<P: Producer> IndexedParallelIterator for FromProducer<P> {
    fn truncate(&mut self, _: Internal, len: usize) {
        if len < self.len {
            self.len = len;
            self.cut(|producer| producer.split_at(len).0);
        }
    }

    fn advance(&mut self, _: Internal, n: usize) {
        let n = n.min(self.len);
        if n > 0 {
            self.len -= n;
            self.cut(|producer| producer.split_at(n).1);
        }
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = P::Item> {
        self.blocks().take(range).rev()
    }
}
