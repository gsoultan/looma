// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The stable sort: a parallel merge sort.
//!
//! The slice is halved until a piece is worth sorting on one thread. Sorted
//! pieces are merged back and forth between the slice and a buffer of the
//! same length, so that each round of merges moves every item once. Large
//! merges are split into independent ones that run in parallel.
//!
//! # Safety
//!
//! Merging copies items bit by bit, so for a while they exist twice. Which
//! copy counts is settled by one rule: **whenever a comparison may panic,
//! the slice as a whole can be made to hold every item exactly once.**
//!
//! * While pieces are merged into the buffer, the slice keeps its copies.
//!   An item is not compared again between being copied to the buffer and
//!   the end of the merge, so both copies stay identical even if comparing
//!   changes items through interior mutability.
//! * Merging back into the slice starts only once both halves are complete
//!   in the buffer. From then on, a [`Merge`] owns its part of the job, and
//!   dropping it, for whatever reason, moves the items still left.
//!
//! The buffer never drops items.

use core::cmp::Ordering;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr;

use super::{LARGE_ITEM, SEQUENTIAL, half_of_blocks, is_sorted, reverse};

/// Most large items sorted by reference at a time. More would no longer fit
/// the cache, where looking them up in random order is slow.
const LARGE_RUN: usize = 1 << 14;

/// Sorts `slice` with `compare`, keeping equal items in their order.
pub(in crate::iter) fn stable<T, F>(slice: &mut [T], compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let len = slice.len();
    let threads = crate::current_num_threads();
    if len <= SEQUENTIAL || threads == 1 || size_of::<T>() == 0 {
        slice.sort_by(compare);
        return;
    }
    // Input in order, forwards or backwards, needs no buffer.
    if is_sorted(slice, &|a, b| compare(b, a) != Ordering::Less) {
        return;
    }
    if is_sorted(slice, &|a, b| compare(b, a) == Ordering::Less) {
        reverse(slice);
        return;
    }

    // A power of two of blocks, about two per thread, none tiny.
    let blocks = (threads * 2)
        .next_power_of_two()
        .min((len / SEQUENTIAL).next_power_of_two().max(2));
    let grain = len.div_ceil(blocks);
    let run = if size_of::<T>() > LARGE_ITEM {
        grain.min(LARGE_RUN)
    } else {
        grain
    };
    Sorter {
        run,
        grain,
        compare,
    }
    .sort_slice(slice);
}

struct Sorter<'a, F> {
    /// Pieces of at most this many items are sorted on their own.
    run: usize,
    /// At most this many items are sorted, or merged, on one thread.
    /// Two or more, as fewer cannot be split off a merge.
    grain: usize,
    compare: &'a F,
}

impl<F> Sorter<'_, F> {
    /// Sorts `slice` with a new buffer.
    fn sort_slice<T>(&self, slice: &mut [T])
    where
        T: Send,
        F: Fn(&T, &T) -> Ordering + Sync,
    {
        debug_assert!(self.grain >= 2);
        let len = slice.len();
        let mut buffer = Vec::with_capacity(len);
        // SAFETY: `MaybeUninit<T>` has the layout of `T`. The view is used
        // only by `sort`, which leaves every item in the slice, also if it
        // panics.
        let items = unsafe { &mut *(ptr::from_mut(slice) as *mut [MaybeUninit<T>]) };
        // SAFETY: `items` is initialized, and the buffer is as long.
        unsafe { self.sort(items, &mut buffer.spare_capacity_mut()[..len], false) };
    }

    /// Sorts `items`, leaving the result in `buffer` if `into_buffer` or
    /// else in `items`. In the first case, or on a panic, `items` still
    /// holds every item once, in any order.
    ///
    /// # Safety
    ///
    /// `items` must be initialized, and `buffer` must have the same length.
    unsafe fn sort<T>(
        &self,
        items: &mut [MaybeUninit<T>],
        buffer: &mut [MaybeUninit<T>],
        into_buffer: bool,
    ) where
        T: Send,
        F: Fn(&T, &T) -> Ordering + Sync,
    {
        let len = items.len();
        if len <= self.run {
            // SAFETY: `items` is initialized, and `sort_run` keeps every item
            // in it.
            let run = unsafe { &mut *(ptr::from_mut(items) as *mut [T]) };
            self.sort_run(run, buffer, into_buffer);
            return;
        }

        let mid = if len > self.grain {
            half_of_blocks(len, self.grain)
        } else {
            len / 2
        };
        {
            let (left, right) = items.split_at_mut(mid);
            let (left_buffer, right_buffer) = buffer.split_at_mut(mid);
            // The halves go to where the merge takes them from.
            // SAFETY: parts of `items` are initialized, and each has a part
            // of the buffer of its own length.
            let mut left = || unsafe { self.sort(left, left_buffer, !into_buffer) };
            // SAFETY: as above.
            let mut right = || unsafe { self.sort(right, right_buffer, !into_buffer) };
            if len > self.grain {
                crate::join(left, right);
            } else {
                left();
                right();
            }
        }
        let (from, to) = if into_buffer {
            (items, buffer)
        } else {
            (buffer, items)
        };
        let (left, right) = from.split_at_mut(mid);
        // SAFETY: neither half panicked, so `from` holds every item, sorted
        // in halves. It does not overlap `to`, which is as long.
        self.merge(unsafe { Merge::new(left, right, to) });
    }

    /// Sorts a run on one thread, leaving the result in `buffer` or `items`
    /// like [`sort`](Self::sort).
    fn sort_run<T>(&self, items: &mut [T], buffer: &mut [MaybeUninit<T>], into_buffer: bool)
    where
        F: Fn(&T, &T) -> Ordering,
    {
        let len = items.len();
        assert_eq!(len, buffer.len());
        if size_of::<T>() > LARGE_ITEM {
            // Sorting references moves every item only once.
            let mut order: Vec<&T> = items.iter().collect();
            order.sort_by(|a, b| (self.compare)(a, b));
            for (to, item) in buffer.iter_mut().zip(order) {
                // SAFETY: an item is copied to its own place in the buffer.
                // All comparisons are done, so the copies stay identical.
                unsafe { ptr::copy_nonoverlapping(item, to.as_mut_ptr(), 1) };
            }
            if !into_buffer {
                // SAFETY: the buffer is as long, and now holds every item
                // exactly once, because `order` did.
                unsafe {
                    ptr::copy_nonoverlapping(buffer.as_ptr().cast(), items.as_mut_ptr(), len);
                };
            }
            return;
        }
        items.sort_by(self.compare);
        if into_buffer {
            // SAFETY: the buffer is as long, and does not overlap `items`.
            unsafe { ptr::copy_nonoverlapping(items.as_ptr(), buffer.as_mut_ptr().cast(), len) };
        }
    }

    /// Does `merge`, in parallel if it is large.
    fn merge<T>(&self, merge: Merge<'_, T>)
    where
        T: Send,
        F: Fn(&T, &T) -> Ordering + Sync,
    {
        if merge.left_len + merge.right_len <= self.grain {
            merge.run(self.compare);
            return;
        }
        let (front, back) = merge.split(self.compare);
        crate::join(|| self.merge(front), || self.merge(back));
    }
}

/// Two sorted runs being merged into a place for both.
///
/// Dropping it moves the items that are left, without comparing them, so
/// that none is lost if a comparison panics.
struct Merge<'a, T> {
    /// The next item of the left run, and how many are left.
    left: *const T,
    left_len: usize,
    /// The same for the right run.
    right: *const T,
    right_len: usize,
    /// Where the next item goes, with room for all that are left.
    to: *mut T,
    borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: a `Merge` has exclusive access to the items of its runs and to
// their destination, like the `&mut [T]`s it was made from.
unsafe impl<T: Send> Send for Merge<'_, T> {}

impl<'a, T> Merge<'a, T> {
    /// # Safety
    ///
    /// `left` and `right` must be initialized and together as long as `to`.
    /// Their items move to `to`: the caller must not use both copies.
    unsafe fn new(
        left: &'a mut [MaybeUninit<T>],
        right: &'a mut [MaybeUninit<T>],
        to: &'a mut [MaybeUninit<T>],
    ) -> Self {
        debug_assert_eq!(left.len() + right.len(), to.len());
        Self {
            left: left.as_ptr().cast(),
            left_len: left.len(),
            right: right.as_ptr().cast(),
            right_len: right.len(),
            to: to.as_mut_ptr().cast(),
            borrow: PhantomData,
        }
    }

    fn runs(&self) -> (&[T], &[T]) {
        // SAFETY: both runs are initialized, and borrowed by `self`.
        unsafe {
            (
                core::slice::from_raw_parts(self.left, self.left_len),
                core::slice::from_raw_parts(self.right, self.right_len),
            )
        }
    }

    /// Splits off a second merge, whose items all belong after those of the
    /// first. Both have about a quarter of the items or more.
    fn split<F>(mut self, compare: &F) -> (Self, Self)
    where
        F: Fn(&T, &T) -> Ordering,
    {
        // Halve the longer run, and find where its middle belongs in the
        // other one. Of equal items, those of the left run come first.
        let (left, right) = self.runs();
        let (left_mid, right_mid);
        if left.len() >= right.len() {
            left_mid = left.len() / 2;
            let middle = &left[left_mid];
            right_mid = right.partition_point(|item| compare(item, middle) == Ordering::Less);
        } else {
            right_mid = right.len() / 2;
            let middle = &right[right_mid];
            left_mid = left.partition_point(|item| compare(middle, item) != Ordering::Less);
        }
        debug_assert!(left_mid <= left.len() && right_mid <= right.len());
        // SAFETY: the middles lie within the runs, so all pointers stay
        // within the slices they came from, and the parts do not overlap.
        let back = unsafe {
            Self {
                left: self.left.add(left_mid),
                left_len: self.left_len - left_mid,
                right: self.right.add(right_mid),
                right_len: self.right_len - right_mid,
                to: self.to.add(left_mid + right_mid),
                borrow: PhantomData,
            }
        };
        self.left_len = left_mid;
        self.right_len = right_mid;
        (self, back)
    }

    fn run<F>(mut self, compare: &F)
    where
        F: Fn(&T, &T) -> Ordering,
    {
        let (left, right) = self.runs();
        if let (Some(last), Some(first)) = (left.last(), right.first())
            && compare(first, last) != Ordering::Less
        {
            // Already in order: dropping `self` moves the runs as they are.
            return;
        }
        while self.left_len > 0 && self.right_len > 0 {
            // SAFETY: neither run is empty, so there are two items to
            // compare and room for one. Moving on by the one that was
            // copied keeps `self` valid for the next round and for `drop`.
            // There is no branch on the comparison, which is hard to
            // predict.
            unsafe {
                let take_right = compare(&*self.right, &*self.left) == Ordering::Less;
                let next = if take_right { self.right } else { self.left };
                ptr::copy_nonoverlapping(next, self.to, 1);
                self.to = self.to.add(1);
                self.right = self.right.add(usize::from(take_right));
                self.right_len -= usize::from(take_right);
                self.left = self.left.add(usize::from(!take_right));
                self.left_len -= usize::from(!take_right);
            }
        }
    }
}

impl<T> Drop for Merge<'_, T> {
    fn drop(&mut self) {
        // SAFETY: `to` has room for the rest of both runs, and overlaps
        // neither.
        unsafe {
            ptr::copy_nonoverlapping(self.left, self.to, self.left_len);
            ptr::copy_nonoverlapping(self.right, self.to.add(self.left_len), self.right_len);
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    /// Short runs and grains, so that short slices take every path.
    const SHAPES: [(usize, usize); 4] = [(1, 2), (3, 3), (4, 20), (7, 1000)];

    fn scrambled(len: usize, keys: u64) -> Vec<u64> {
        (0..len as u64)
            .map(|i| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) % keys)
            .collect()
    }

    /// Sorts `keys` as items with `PAD` words of ballast.
    fn check<const PAD: usize>(keys: &[u64], run: usize, grain: usize) {
        type Item<const PAD: usize> = (u64, Box<usize>, [u64; PAD]);
        let mut items: Vec<Item<PAD>> = keys
            .iter()
            .enumerate()
            .map(|(i, &key)| (key, Box::new(i), [key; PAD]))
            .collect();
        let compare = |a: &Item<PAD>, b: &Item<PAD>| a.0.cmp(&b.0);
        let sorter = Sorter {
            run,
            grain,
            compare: &compare,
        };
        sorter.sort_slice(&mut items);
        let mut expected: Vec<_> = keys.iter().copied().zip(0..).collect();
        expected.sort_unstable();
        let actual = items.iter().map(|(key, index, _)| (*key, **index));
        assert!(actual.eq(expected), "{} items, {run}, {grain}", keys.len());
        assert!(items.iter().all(|(key, _, pad)| *pad == [*key; PAD]));
    }

    #[test]
    fn equal_items_keep_their_order_in_every_shape() {
        for (run, grain) in SHAPES {
            let longest = if cfg!(miri) { 50 } else { 257 };
            for len in [0, 1, 2, 3, 5, 8, 21, longest] {
                for keys in [1, 6, 1 << 40] {
                    let mut keys = scrambled(len, keys);
                    check::<0>(&keys, run, grain);
                    check::<4>(&keys, run, grain);
                    keys.sort_unstable();
                    check::<4>(&keys, run, grain);
                }
            }
        }
    }

    /// Comparing replaces a heap allocation in both items, so that a stale
    /// copy of an item would be freed twice. Whichever comparison panics,
    /// every item must be left exactly once.
    #[test]
    fn a_panic_at_any_comparison_keeps_every_item() {
        fn check<const PAD: usize>(run: usize, grain: usize) {
            type Item<const PAD: usize> = (u64, RefCell<Box<u64>>, Cell<[u64; PAD]>);
            let keys = scrambled(24, 1 << 40);
            let mut expected = keys.clone();
            expected.sort_unstable();
            // Miri takes long to unwind.
            for panic_at in (0..).step_by(if cfg!(miri) { 17 } else { 1 }) {
                let mut items: Vec<Item<PAD>> = keys
                    .iter()
                    .map(|&key| (key, RefCell::new(Box::new(key)), Cell::new([0; PAD])))
                    .collect();
                let comparisons = AtomicUsize::new(0);
                let compare = |a: &Item<PAD>, b: &Item<PAD>| {
                    for item in [a, b] {
                        let renewed = Box::new(**item.1.borrow());
                        *item.1.borrow_mut() = renewed;
                    }
                    assert_ne!(comparisons.fetch_add(1, Relaxed), panic_at);
                    a.0.cmp(&b.0)
                };
                let sorter = Sorter {
                    run,
                    grain,
                    compare: &compare,
                };
                let result = catch_unwind(AssertUnwindSafe(|| sorter.sort_slice(&mut items)));
                if result.is_ok() {
                    assert!(items.is_sorted_by_key(|item| item.0));
                }
                let mut left: Vec<u64> = items.iter().map(|item| **item.1.borrow()).collect();
                left.sort_unstable();
                assert_eq!(left, expected, "panic at {panic_at}, {run}, {grain}");
                if result.is_ok() {
                    return;
                }
            }
        }
        for (run, grain) in SHAPES {
            check::<0>(run, grain);
            if !cfg!(miri) || grain == 3 {
                check::<4>(run, grain);
            }
        }
    }
}
