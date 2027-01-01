// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! [`UnindexedProducer`]: data that can be cut in two, but not at a chosen
//! index.

use core::fmt;
use core::mem;
use core::ops::Range;
use std::sync::{Mutex, OnceLock, PoisonError};

use super::super::{Internal, ParallelIterator};
use crate::ThreadPool;
use crate::pool;

/// Parts to cut the data into, per thread. As many pieces as a loop over
/// indices hands out.
const PARTS_PER_THREAD: usize = 16;

/// Data that can be cut in two, but not at a chosen index, or whose number
/// of items is unknown: trees, hash tables, strings.
///
/// Like rayon's trait of the same name, with
/// [`into_iter`](Self::into_iter) in place of `fold_with`. Where that says
/// `folder.consume_iter(items)`, this returns `items`.
pub trait UnindexedProducer: Send + Sized {
    /// The type of item.
    type Item;

    /// Cuts this part in two, the first of which has the items that come
    /// first. Returns `None` in place of the second if it is too small to
    /// be worth it or cannot be cut.
    ///
    /// The closer to the middle the cut is, the better. The calling thread
    /// makes all the cuts before the work starts, at most a few dozen
    /// per thread of the pool, so this should be quick.
    #[must_use]
    fn split(self) -> (Self, Option<Self>);

    /// The items of this part, one after the other.
    ///
    /// If the iterator has a loop that is faster than repeated `next`,
    /// implement [`fold`](Iterator::fold) for it: most consumers use that.
    fn into_iter(self) -> impl Iterator<Item = Self::Item>;
}

/// Turns an [`UnindexedProducer`] into a parallel iterator.
///
/// The order of the items is kept, so that `collect` and `find_first` return
/// what they would for a sequential iterator.
///
/// ```
/// use looma::iter::plumbing::{UnindexedProducer, from_unindexed};
/// use looma::prelude::*;
///
/// /// A hash table: some slots are free.
/// struct Slots<'a>(&'a [Option<u32>]);
///
/// impl<'a> UnindexedProducer for Slots<'a> {
///     type Item = &'a u32;
///
///     fn split(self) -> (Self, Option<Self>) {
///         if self.0.len() < 2 {
///             return (self, None);
///         }
///         let (first, second) = self.0.split_at(self.0.len() / 2);
///         (Self(first), Some(Self(second)))
///     }
///
///     fn into_iter(self) -> impl Iterator<Item = &'a u32> {
///         self.0.iter().flatten()
///     }
/// }
///
/// let table = [None, Some(3), None, Some(4), Some(5)];
/// let found: Vec<&u32> = from_unindexed(Slots(&table)).filter(|x| **x != 4).collect();
/// assert_eq!(found, [&3, &5]);
/// ```
pub fn from_unindexed<P: UnindexedProducer>(producer: P) -> FromUnindexed<P> {
    FromUnindexed {
        whole: slot(producer),
        parts: OnceLock::new(),
    }
}

/// Parallel iterator over the items of an [`UnindexedProducer`]. See
/// [`from_unindexed`].
///
/// Its base indices are the parts. Those that a consumer does not reach are
/// dropped with the iterator.
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FromUnindexed<P> {
    /// Empty once `parts` is set.
    whole: Slot<P>,
    /// Cut when the number of parts is first asked for, as only then is it
    /// known which pool does the work.
    parts: OnceLock<Box<[Slot<P>]>>,
}

/// Something that one thread takes out.
type Slot<P> = Mutex<Option<P>>;

fn slot<P>(producer: P) -> Slot<P> {
    Mutex::new(Some(producer))
}

fn take<P>(slot: &Slot<P>) -> Option<P> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).take()
}

impl<P> fmt::Debug for FromUnindexed<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FromUnindexed").finish_non_exhaustive()
    }
}

impl<P: UnindexedProducer> FromUnindexed<P> {
    fn parts(&self) -> &[Slot<P>] {
        self.parts.get_or_init(|| {
            let threads = pool::with_current(ThreadPool::num_threads);
            let wanted = if threads == 1 {
                1
            } else {
                threads * PARTS_PER_THREAD
            };
            let parts = take(&self.whole).map_or_else(Vec::new, |whole| cut(whole, wanted));
            parts.into_iter().map(slot).collect()
        })
    }
}

/// Cuts `whole` into about `wanted` parts, or fewer if it does not have as
/// many, and returns them in order.
fn cut<P: UnindexedProducer>(whole: P, wanted: usize) -> Vec<P> {
    /// A part, and whether it may be possible to cut it further.
    type Cuttable<P> = (P, bool);

    let mut parts: Vec<Cuttable<P>> = Vec::with_capacity(wanted);
    parts.push((whole, true));
    let mut next: Vec<Cuttable<P>> = Vec::with_capacity(wanted);
    // Even cuts need one round per power of two. A few more serve data that
    // is cut unevenly; a limit, because data that loses one item per cut
    // would take as many rounds as there are parts.
    let rounds = 2 * (usize::BITS - wanted.leading_zeros());
    for _ in 0..rounds {
        let (mut left, mut progress) = (wanted.saturating_sub(parts.len()), false);
        for (part, cuttable) in parts.drain(..) {
            if !cuttable || left == 0 {
                next.push((part, cuttable));
                continue;
            }
            let (first, second) = part.split();
            next.push((first, second.is_some()));
            if let Some(second) = second {
                next.push((second, true));
                left -= 1;
                progress = true;
            }
        }
        mem::swap(&mut parts, &mut next);
        if !progress {
            break;
        }
    }
    parts.into_iter().map(|(part, _)| part).collect()
}

impl<P: UnindexedProducer> ParallelIterator for FromUnindexed<P> {
    type Item = P::Item;

    fn base_len(&self, _: Internal) -> usize {
        self.parts().len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = P::Item> {
        self.parts()[range]
            .iter()
            .filter_map(take)
            .flat_map(P::into_iter)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = P::Item> {
        // `parts` is not set: nothing was requested yet, nor was the length.
        let whole = self.whole.into_inner();
        let parts = self.parts.into_inner().unwrap_or_default();
        whole
            .unwrap_or_else(PoisonError::into_inner)
            .into_iter()
            .chain(parts.into_iter().filter_map(|part| take(&part)))
            .flat_map(P::into_iter)
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::{UnindexedProducer, cut};
    use core::ops::Range;

    /// A range that is cut at a fraction of its length.
    struct Cut(Range<usize>, usize);

    impl UnindexedProducer for Cut {
        type Item = usize;

        fn split(self) -> (Self, Option<Self>) {
            let Self(range, fraction) = self;
            if range.len() < 2 {
                return (Self(range, fraction), None);
            }
            let middle = range.start + range.len().div_ceil(fraction).min(range.len() - 1);
            (
                Self(range.start..middle, fraction),
                Some(Self(middle..range.end, fraction)),
            )
        }

        fn into_iter(self) -> impl Iterator<Item = usize> {
            self.0
        }
    }

    #[test]
    fn cuts_into_the_wanted_number_of_parts_in_order() {
        for fraction in [2, 3, 10] {
            for wanted in [1, 2, 7, 64, 100] {
                let parts = cut(Cut(0..10_000, fraction), wanted);
                assert_eq!(parts.len(), wanted, "cut at 1/{fraction}");
                assert!(parts.into_iter().flat_map(Cut::into_iter).eq(0..10_000));
            }
        }
    }

    #[test]
    fn stops_when_nothing_can_be_cut() {
        assert_eq!(cut(Cut(0..5, 2), 64).len(), 5);
        assert_eq!(cut(Cut(0..0, 2), 64).len(), 1);
    }

    #[test]
    fn limits_the_rounds_for_very_uneven_cuts() {
        // One item comes off per cut.
        let parts = cut(Cut(0..10_000, usize::MAX), 64);
        assert!((8..64).contains(&parts.len()), "{}", parts.len());
        assert!(parts.into_iter().flat_map(Cut::into_iter).eq(0..10_000));
    }
}
