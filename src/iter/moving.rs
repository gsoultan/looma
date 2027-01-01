// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Sources that move items out of a `Vec`: all of them, or a range of them
//! from a vector that stays.

use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::ops::{Bound, Range, RangeBounds};
use core::ptr::NonNull;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicBool, Ordering};

use super::{Exact, IndexedParallelIterator, Internal, IntoParallelIterator, ParallelIterator};

/// `par_drain(range)`: moves a range of items out of a collection that
/// keeps the others and its buffer.
pub trait ParallelDrainRange<Idx = usize> {
    /// The parallel iterator produced.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// The type of item the iterator yields.
    type Item: Send;

    /// Moves the items at `range` out of the collection.
    ///
    /// They are gone from it afterwards even if the iterator was not used.
    /// For a `Vec` this allocates nothing.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut words = vec!["a".to_string(), "b".into(), "c".into(), "d".into()];
    /// let taken: Vec<String> = words.par_drain(1..3).collect();
    /// assert_eq!(taken, ["b", "c"]);
    /// assert_eq!(words, ["a", "d"]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the range starts after it ends or ends after the last item.
    fn par_drain<R: RangeBounds<Idx>>(self, range: R) -> Self::Iter;
}

/// `par_drain()`: moves every item out of a collection that keeps its
/// buffer.
pub trait ParallelDrainFull {
    /// The parallel iterator produced.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// The type of item the iterator yields.
    type Item: Send;

    /// Moves every item out of the collection, in no particular order. The
    /// calling thread first gathers them into a `Vec`.
    ///
    /// ```
    /// use looma::prelude::*;
    /// use std::collections::HashMap;
    ///
    /// let mut stock = HashMap::from([("bolts", 40), ("nuts", 7)]);
    /// let total: i32 = stock.par_drain().map(|(_, count)| count).sum();
    /// assert_eq!(total, 47);
    /// assert!(stock.is_empty());
    /// ```
    fn par_drain(self) -> Self::Iter;
}

/// The calling thread first gathers the items into a `Vec`.
impl<T: Send> ParallelDrainRange<usize> for &mut VecDeque<T> {
    type Iter = IntoIter<T>;
    type Item = T;

    fn par_drain<R: RangeBounds<usize>>(self, range: R) -> IntoIter<T> {
        self.drain(range).collect::<Vec<_>>().into_par_iter()
    }
}

impl<K: Eq + Hash + Send, V: Send, S: BuildHasher> ParallelDrainFull for &mut HashMap<K, V, S> {
    type Iter = IntoIter<(K, V)>;
    type Item = (K, V);

    fn par_drain(self) -> IntoIter<(K, V)> {
        self.drain().collect::<Vec<_>>().into_par_iter()
    }
}

impl<T: Eq + Hash + Send, S: BuildHasher> ParallelDrainFull for &mut HashSet<T, S> {
    type Iter = IntoIter<T>;
    type Item = T;

    fn par_drain(self) -> IntoIter<T> {
        self.drain().collect::<Vec<_>>().into_par_iter()
    }
}

impl<T: Ord + Send> ParallelDrainFull for &mut BinaryHeap<T> {
    type Iter = IntoIter<T>;
    type Item = T;

    fn par_drain(self) -> IntoIter<T> {
        self.drain().collect::<Vec<_>>().into_par_iter()
    }
}

/// Initialized items in a buffer that somebody else owns, and that owns them
/// no longer: each one is moved out, or dropped here.
struct Items<T> {
    ptr: NonNull<T>,
    /// The items are in the `len` slots from `start` on: these were
    /// initialized when the iterator was created.
    start: usize,
    len: usize,
    /// Set once any item may have been moved out, after which the items
    /// are no longer ours to drop as a whole.
    started: AtomicBool,
}

// SAFETY: this owns its items like the `Vec<T>` they come from.
unsafe impl<T: Send> Send for Items<T> {}
// SAFETY: the only access through a shared reference is `moved`, whose
// contract makes each thread move out a disjoint set of items. Moving
// items to other threads only needs `T: Send`.
unsafe impl<T: Send> Sync for Items<T> {}

impl<T> Items<T> {
    /// Moves out the items at `range`.
    ///
    /// # Safety
    ///
    /// As for [`ParallelIterator::piece`].
    unsafe fn moved(&self, range: Range<usize>) -> Moved<'_, T> {
        debug_assert!(range.start <= range.end && range.end <= self.len);
        // Relaxed: only read with exclusive access.
        self.started.store(true, Ordering::Relaxed);
        Moved {
            ptr: self.ptr,
            range: self.start + range.start..self.start + range.end,
            _owner: PhantomData,
        }
    }

    /// Drops all but the first `len` items.
    fn truncate(&mut self, len: usize) {
        if len < self.len {
            let surplus = self.start + len..self.start + self.len;
            // Shrink first, so that a panicking destructor cannot lead to a
            // second drop of the same items.
            self.len = len;
            // SAFETY: nothing has been moved out yet (this needs
            // `&mut self`, and consumers take the iterator by value), so
            // these slots hold initialized items that are not ours any more.
            unsafe { drop_slots(self.ptr, surplus) };
        }
    }

    /// Drops the first `n` items.
    fn advance(&mut self, n: usize) {
        let n = n.min(self.len);
        let cut = self.start..self.start + n;
        self.start += n;
        self.len -= n;
        // SAFETY: as in `truncate`.
        unsafe { drop_slots(self.ptr, cut) };
    }
}

impl<T> Drop for Items<T> {
    fn drop(&mut self) {
        // If a consumer started, every item was either moved out, dropped
        // by `Moved`, or (after a panic) leaked.
        if !*self.started.get_mut() {
            // SAFETY: nothing was moved out, so these are initialized, and
            // `self` is going away.
            unsafe { drop_slots(self.ptr, self.start..self.start + self.len) };
        }
    }
}

/// Drops the items in slots `range` of the buffer at `ptr`.
///
/// # Safety
///
/// The slots must be in bounds and initialized, and nothing may use the
/// items in them afterwards.
unsafe fn drop_slots<T>(ptr: NonNull<T>, range: Range<usize>) {
    // SAFETY: per the contract.
    unsafe {
        core::ptr::drop_in_place(core::ptr::slice_from_raw_parts_mut(
            ptr.as_ptr().add(range.start),
            range.len(),
        ));
    }
}

/// Implements the iterator traits for a struct with the fields `items`, an
/// [`Items`], and `buffer`, which keeps the items' buffer alive.
macro_rules! moves_items {
    ($name:ident<$($life:lifetime,)? T>) => {
        impl<$($life,)? T> core::fmt::Debug for $name<$($life,)? T> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("len", &self.items.len)
                    .finish_non_exhaustive()
            }
        }

        impl<$($life,)? T: Send> ParallelIterator for $name<$($life,)? T> {
            type Item = T;
            const EXACT: Exact = Exact::Yes;

            fn base_len(&self, _: Internal) -> usize {
                self.items.len
            }

            unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
                // SAFETY: forwarded from our caller.
                unsafe { self.items.moved(range) }
            }

            fn into_seq(mut self, _: Internal) -> impl Iterator<Item = T> {
                if *self.items.started.get_mut() {
                    // Some items are gone already (never the case, see
                    // `piece`).
                    self.items.len = 0;
                }
                Owned {
                    items: self.items,
                    _buffer: self.buffer,
                }
            }
        }

        impl<$($life,)? T: Send> IndexedParallelIterator for $name<$($life,)? T> {
            fn truncate(&mut self, _: Internal, len: usize) {
                self.items.truncate(len);
            }

            fn advance(&mut self, _: Internal, n: usize) {
                self.items.advance(n);
            }

            unsafe fn piece_rev(
                &self,
                _: Internal,
                range: Range<usize>,
            ) -> impl Iterator<Item = T> {
                // SAFETY: forwarded from our caller.
                unsafe { self.items.moved(range) }.rev()
            }
        }
    };
}

/// Parallel iterator that moves the items out of a `Vec`.
///
/// Items that a consumer does not reach (after an early exit, a
/// cancellation or a shorter `zip` partner) are dropped. If a closure
/// panics, the items not yet processed are leaked rather than dropped.
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct IntoIter<T> {
    // Before `buffer`, which must outlive the items.
    items: Items<T>,
    buffer: Buffer<T>,
}

moves_items!(IntoIter<T>);

/// The allocation of a `Vec`, without the items in it.
struct Buffer<T> {
    ptr: NonNull<T>,
    capacity: usize,
}

// SAFETY: this is a `Vec<T>` that holds no items, and a shared reference
// gives no access to it.
unsafe impl<T: Send> Send for Buffer<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Buffer<T> {}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `capacity` come from a `Vec<T>` that was not
        // dropped, and nothing uses the buffer after this.
        drop(unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), 0, self.capacity) });
    }
}

impl<T: Send> IntoParallelIterator for Vec<T> {
    type Iter = IntoIter<T>;
    type Item = T;

    fn into_par_iter(self) -> IntoIter<T> {
        let mut vec = ManuallyDrop::new(self);
        // SAFETY: a `Vec`'s pointer is never null.
        let ptr = unsafe { NonNull::new_unchecked(vec.as_mut_ptr()) };
        IntoIter {
            items: Items {
                ptr,
                start: 0,
                len: vec.len(),
                started: AtomicBool::new(false),
            },
            buffer: Buffer {
                ptr,
                capacity: vec.capacity(),
            },
        }
    }
}

/// Parallel iterator that moves a range of items out of a `Vec` and leaves
/// the vector its buffer and the other items.
///
/// The range is gone from the vector once this is dropped, whether or not
/// the items were used; those that a consumer did not reach are dropped. If
/// a closure panics, the items not yet processed are leaked rather than
/// dropped. If this is leaked itself, so are the items from the start of the
/// range on.
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Drain<'a, T> {
    // Before `buffer`, whose destructor moves other items into the slots.
    items: Items<T>,
    buffer: Gap<'a, T>,
}

moves_items!(Drain<'a, T>);

/// A vector cut off in front of a gap in its items. Closes the gap when it
/// is dropped.
struct Gap<'a, T> {
    /// Its length is where the gap starts.
    vec: &'a mut Vec<T>,
    /// The initialized items behind the gap.
    tail: Range<usize>,
}

// SAFETY: a shared reference gives no access to the vector.
unsafe impl<T: Send> Sync for Gap<'_, T> {}

impl<T> Drop for Gap<'_, T> {
    fn drop(&mut self) {
        let len = self.vec.len();
        let tail = self.tail.len();
        // SAFETY: the slots of `tail` are in bounds and hold items that
        // belong to the vector, which nothing else can access. They move to
        // the free slots right behind the vector's items, where the gap was.
        unsafe {
            let ptr = self.vec.as_mut_ptr();
            core::ptr::copy(ptr.add(self.tail.start), ptr.add(len), tail);
            self.vec.set_len(len + tail);
        }
    }
}

impl<'a, T: Send> ParallelDrainRange<usize> for &'a mut Vec<T> {
    type Iter = Drain<'a, T>;
    type Item = T;

    fn par_drain<R: RangeBounds<usize>>(self, range: R) -> Drain<'a, T> {
        let range = bounds_in(&range, self.len());
        let tail = range.end..self.len();
        // From here on the vector no longer owns the items in the range or
        // behind it, so that none is used twice if the iterator is leaked.
        // SAFETY: shortens the vector.
        unsafe { self.set_len(range.start) };
        Drain {
            items: Items {
                // SAFETY: a `Vec`'s pointer is never null.
                ptr: unsafe { NonNull::new_unchecked(self.as_mut_ptr()) },
                start: range.start,
                len: range.len(),
                started: AtomicBool::new(false),
            },
            buffer: Gap { vec: self, tail },
        }
    }
}

/// The range that `bounds` selects from `len` items.
///
/// # Panics
///
/// Panics if it starts after it ends or ends after `len`, as slicing does.
fn bounds_in(bounds: &impl RangeBounds<usize>, len: usize) -> Range<usize> {
    let start = match bounds.start_bound() {
        Bound::Included(&start) => Some(start),
        Bound::Excluded(&start) => start.checked_add(1),
        Bound::Unbounded => Some(0),
    };
    let end = match bounds.end_bound() {
        Bound::Included(&end) => end.checked_add(1),
        Bound::Excluded(&end) => Some(end),
        Bound::Unbounded => Some(len),
    };
    match (start, end) {
        (Some(start), Some(end)) if start <= end && end <= len => start..end,
        _ => panic!("the range to drain is out of bounds for {len} items"),
    }
}

/// Moves items out on one thread, front to back. The ones it did not reach
/// are dropped along with `items`.
struct Owned<T, B> {
    items: Items<T>,
    /// Dropped after the items.
    _buffer: B,
}

impl<T, B> Iterator for Owned<T, B> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        let items = &mut self.items;
        items.len = items.len.checked_sub(1)?;
        let slot = items.start;
        items.start += 1;
        // SAFETY: the slot was the first of the initialized ones, and was
        // given up above, so its item is read exactly once.
        Some(unsafe { items.ptr.as_ptr().add(slot).read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.items.len, Some(self.items.len))
    }
}

/// Moves the items in slots `range` out of a buffer, dropping the ones it
/// did not yield when it is dropped itself.
struct Moved<'a, T> {
    ptr: NonNull<T>,
    range: Range<usize>,
    _owner: PhantomData<&'a Items<T>>,
}

impl<T> Iterator for Moved<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        let index = self.range.next()?;
        // SAFETY: `index` is in bounds and, per the contract of `piece`,
        // requested only by this iterator; taking it from `range` first
        // means it is read exactly once.
        Some(unsafe { self.ptr.as_ptr().add(index).read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.range.size_hint()
    }
}

impl<T> DoubleEndedIterator for Moved<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        let index = self.range.next_back()?;
        // SAFETY: as in `next`.
        Some(unsafe { self.ptr.as_ptr().add(index).read() })
    }
}

impl<T> ExactSizeIterator for Moved<'_, T> {}

impl<T> Drop for Moved<'_, T> {
    fn drop(&mut self) {
        let rest = core::mem::take(&mut self.range);
        // SAFETY: the slots in `rest` are in bounds, still initialized and
        // owned by this iterator alone. `range` was emptied first, so a
        // panicking destructor cannot cause a second drop.
        unsafe { drop_slots(self.ptr, rest) };
    }
}
