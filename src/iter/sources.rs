// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Sources: slices, vectors, chunks of slices and integer ranges.

use core::marker::PhantomData;
use core::ops::{Range, RangeInclusive};
use core::ptr::NonNull;
use core::slice;

use super::{
    ChunkBy, Exact, IndexedParallelIterator, Internal, IntoParallelIterator, ParallelIterator,
};

/// `par_iter()` for anything whose shared reference converts into a
/// parallel iterator: slices, `Vec`s, arrays.
pub trait IntoParallelRefIterator<'data> {
    /// The parallel iterator produced.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// The type of item the iterator yields, usually `&'data T`.
    type Item: 'data;

    /// Returns a parallel iterator over shared references to the items.
    fn par_iter(&'data self) -> Self::Iter;
}

impl<'data, C: 'data + ?Sized> IntoParallelRefIterator<'data> for C
where
    &'data C: IntoParallelIterator,
{
    type Iter = <&'data C as IntoParallelIterator>::Iter;
    type Item = <&'data C as IntoParallelIterator>::Item;

    fn par_iter(&'data self) -> Self::Iter {
        self.into_par_iter()
    }
}

/// `par_iter_mut()` for anything whose mutable reference converts into a
/// parallel iterator: slices, `Vec`s, arrays.
pub trait IntoParallelRefMutIterator<'data> {
    /// The parallel iterator produced.
    type Iter: ParallelIterator<Item = Self::Item>;
    /// The type of item the iterator yields, usually `&'data mut T`.
    type Item: 'data;

    /// Returns a parallel iterator over mutable references to the items.
    fn par_iter_mut(&'data mut self) -> Self::Iter;
}

impl<'data, C: 'data + ?Sized> IntoParallelRefMutIterator<'data> for C
where
    &'data mut C: IntoParallelIterator,
{
    type Iter = <&'data mut C as IntoParallelIterator>::Iter;
    type Item = <&'data mut C as IntoParallelIterator>::Item;

    fn par_iter_mut(&'data mut self) -> Self::Iter {
        self.into_par_iter()
    }
}

/// Parallel methods on shared slices.
pub trait ParallelSlice<T: Sync> {
    /// Returns a parallel iterator over chunks of `chunk_size` items; the
    /// last chunk may be shorter.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let sums: Vec<i32> = [1, 2, 3, 4, 5].par_chunks(2).map(|c| c.iter().sum()).collect();
    /// assert_eq!(sums, [3, 7, 5]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is 0.
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T>;

    /// Returns a parallel iterator over chunks of exactly `chunk_size`
    /// items. The last `len % chunk_size` items are left out; get them
    /// with `slice.chunks_exact(n).remainder()`.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let sums: Vec<i32> = [1, 2, 3, 4, 5].par_chunks_exact(2).map(|c| c[0] + c[1]).collect();
    /// assert_eq!(sums, [3, 7]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is 0.
    fn par_chunks_exact(&self, chunk_size: usize) -> Chunks<'_, T>;

    /// Returns a parallel iterator over all overlapping windows of `size`
    /// items, like [`slice::windows`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let rising = [1, 3, 2, 5, 8].par_windows(2).filter(|w| w[0] < w[1]).count();
    /// assert_eq!(rising, 3);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `size` is 0.
    fn par_windows(&self, size: usize) -> Windows<'_, T>;

    /// Returns a parallel iterator over the longest runs of neighbours that
    /// `together(a, b)` holds for, like [`slice::chunk_by`].
    ///
    /// Several threads look for the borders between runs, so `together` may
    /// be called twice for the same pair of neighbours.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let runs: Vec<&[i32]> = [1, 1, 2, 3, 3, 3].par_chunk_by(|a, b| a == b).collect();
    /// assert_eq!(runs, [&[1, 1][..], &[2], &[3, 3, 3]]);
    /// ```
    fn par_chunk_by<P>(&self, together: P) -> ChunkBy<'_, T, P>
    where
        P: Fn(&T, &T) -> bool + Sync;
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        Chunks {
            slice: self,
            chunk_size,
        }
    }

    fn par_chunks_exact(&self, chunk_size: usize) -> Chunks<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        Chunks {
            slice: &self[..self.len() - self.len() % chunk_size],
            chunk_size,
        }
    }

    fn par_windows(&self, size: usize) -> Windows<'_, T> {
        assert!(size != 0, "window size must not be zero");
        Windows { slice: self, size }
    }

    fn par_chunk_by<P>(&self, together: P) -> ChunkBy<'_, T, P>
    where
        P: Fn(&T, &T) -> bool + Sync,
    {
        ChunkBy::new(self, together)
    }
}

/// Parallel methods on mutable slices.
pub trait ParallelSliceMut<T: Send> {
    /// Returns a parallel iterator over mutable chunks of `chunk_size`
    /// items; the last chunk may be shorter.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values = [1, 2, 3, 4, 5];
    /// values.par_chunks_mut(2).for_each(|chunk| chunk.reverse());
    /// assert_eq!(values, [2, 1, 4, 3, 5]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is 0.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T>;

    /// Returns a parallel iterator over mutable chunks of exactly
    /// `chunk_size` items. The last `len % chunk_size` items are left out.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values = [1, 2, 3, 4, 5];
    /// values.par_chunks_exact_mut(2).for_each(|pair| pair.swap(0, 1));
    /// assert_eq!(values, [2, 1, 4, 3, 5]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `chunk_size` is 0.
    fn par_chunks_exact_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T>;

    /// Sorts the slice in parallel, keeping equal items in their order.
    ///
    /// Like [`slice::sort`], this allocates a buffer. Blocks are sorted in
    /// parallel and then merged pairwise.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values: Vec<u32> = (0..100_000).rev().collect();
    /// values.par_sort();
    /// assert!(values.is_sorted());
    /// ```
    fn par_sort(&mut self)
    where
        T: Ord,
    {
        self.par_sort_by(T::cmp);
    }

    /// Sorts the slice in parallel with a comparator, keeping equal items
    /// in their order. See [`par_sort`](Self::par_sort).
    fn par_sort_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Sync;

    /// Sorts the slice in parallel by a key, keeping equal items in their
    /// order. `key` is called about twice per comparison.
    fn par_sort_by_key<K, F>(&mut self, key: F)
    where
        K: Ord,
        F: Fn(&T) -> K + Sync,
    {
        self.par_sort_by(|a, b| key(a).cmp(&key(b)));
    }

    /// Sorts the slice in parallel by a key, keeping equal items in their
    /// order, and calls `key` only once per item.
    ///
    /// Use it when computing the key takes longer than moving an item. Like
    /// [`slice::sort_by_cached_key`], this allocates a list of the keys. The
    /// keys are computed and sorted in parallel; moving the items to their
    /// places is sequential.
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values = [10, 9, 100, 1];
    /// values.par_sort_by_cached_key(|x| x.to_string());
    /// assert_eq!(values, [1, 10, 100, 9]);
    /// ```
    fn par_sort_by_cached_key<K, F>(&mut self, key: F)
    where
        K: Ord + Send,
        F: Fn(&T) -> K + Sync;

    /// Sorts the slice in parallel without keeping equal items in order.
    ///
    /// Allocation-free: the slice is split at its median and both halves
    /// are sorted with `join`, down to blocks sorted with
    /// [`slice::sort_unstable`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let mut values: Vec<u64> = (0..100_000u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
    /// values.par_sort_unstable();
    /// assert!(values.is_sorted());
    /// ```
    fn par_sort_unstable(&mut self)
    where
        T: Ord,
    {
        self.par_sort_unstable_by(T::cmp);
    }

    /// Sorts the slice in parallel with a comparator, without keeping
    /// equal items in order. See [`par_sort_unstable`](Self::par_sort_unstable).
    fn par_sort_unstable_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Sync;

    /// Sorts the slice in parallel by a key, without keeping equal items in
    /// order. `key` is called about twice per comparison.
    fn par_sort_unstable_by_key<K, F>(&mut self, key: F)
    where
        K: Ord,
        F: Fn(&T) -> K + Sync,
    {
        self.par_sort_unstable_by(|a, b| key(a).cmp(&key(b)));
    }
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        ChunksMut {
            slice: RawSliceMut::new(self),
            chunk_size,
        }
    }

    fn par_chunks_exact_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        let exact = self.len() - self.len() % chunk_size;
        ChunksMut {
            slice: RawSliceMut::new(&mut self[..exact]),
            chunk_size,
        }
    }

    fn par_sort_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Sync,
    {
        super::sort::stable(self, &compare);
    }

    fn par_sort_by_cached_key<K, F>(&mut self, key: F)
    where
        K: Ord + Send,
        F: Fn(&T) -> K + Sync,
    {
        super::sort::by_cached_key(self, &key);
    }

    fn par_sort_unstable_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> core::cmp::Ordering + Sync,
    {
        super::sort::unstable(self, &compare);
    }
}

/// Parallel iterator over shared references to the items of a slice.
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Iter<'a, T> {
    slice: &'a [T],
}

impl<T> Clone for Iter<'_, T> {
    fn clone(&self) -> Self {
        Self { slice: self.slice }
    }
}

impl<'a, T: Sync> ParallelIterator for Iter<'a, T> {
    type Item = &'a T;
    const EXACT: Exact = Exact::Yes;

    fn base_len(&self, _: Internal) -> usize {
        self.slice.len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a T> {
        self.slice[range].iter()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a T> {
        self.slice.iter()
    }
}

impl<'a, T: Sync> IndexedParallelIterator for Iter<'a, T> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.slice = &self.slice[..len.min(self.slice.len())];
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.slice = &self.slice[n.min(self.slice.len())..];
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a T> {
        self.slice[range].iter().rev()
    }
}

impl<'a, T: Sync> IntoParallelIterator for &'a [T] {
    type Iter = Iter<'a, T>;
    type Item = &'a T;

    fn into_par_iter(self) -> Iter<'a, T> {
        Iter { slice: self }
    }
}

impl<'a, T: Sync> IntoParallelIterator for &'a Vec<T> {
    type Iter = Iter<'a, T>;
    type Item = &'a T;

    fn into_par_iter(self) -> Iter<'a, T> {
        Iter { slice: self }
    }
}

impl<'a, T: Sync, const N: usize> IntoParallelIterator for &'a [T; N] {
    type Iter = Iter<'a, T>;
    type Item = &'a T;

    fn into_par_iter(self) -> Iter<'a, T> {
        Iter { slice: self }
    }
}

/// A mutably borrowed slice that hands out disjoint parts through `&self`.
#[derive(Debug)]
struct RawSliceMut<'a, T> {
    ptr: NonNull<T>,
    len: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

// SAFETY: this is a `&'a mut [T]` in disguise, which is `Send` for
// `T: Send`.
unsafe impl<T: Send> Send for RawSliceMut<'_, T> {}
// SAFETY: the only access through a shared reference is `part`, whose
// contract makes the returned `&mut` slices disjoint. Handing disjoint
// `&mut [T]` to several threads only needs `T: Send`.
unsafe impl<T: Send> Sync for RawSliceMut<'_, T> {}

impl<'a, T> RawSliceMut<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        Self {
            len: slice.len(),
            ptr: NonNull::from(slice).cast(),
            _borrow: PhantomData,
        }
    }

    /// Cuts the first `n` items off, or all of them if there are fewer.
    fn advance(&mut self, n: usize) {
        let n = n.min(self.len);
        // SAFETY: `n <= len`, so this stays within the borrowed slice.
        self.ptr = unsafe { self.ptr.add(n) };
        self.len -= n;
    }

    /// The whole slice.
    fn into_slice(self) -> &'a mut [T] {
        // SAFETY: in bounds. No part was handed out before: iterators call
        // this only from `into_seq`, which counts as requesting every item.
        unsafe { self.part(0..self.len) }
    }

    /// The part of the slice at `range`.
    ///
    /// # Safety
    ///
    /// `range` must lie within `0..self.len`, and must not overlap any
    /// other range passed to this method on the same value.
    unsafe fn part(&self, range: Range<usize>) -> &'a mut [T] {
        debug_assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: in bounds per the contract, so the pointer arithmetic
        // stays inside the borrowed slice; disjoint from every other part
        // per the contract, so the `&mut` is unique; and the slice is
        // borrowed mutably for `'a`, so nothing else accesses it.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().add(range.start), range.len()) }
    }
}

/// Parallel iterator over mutable references to the items of a slice.
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct IterMut<'a, T> {
    slice: RawSliceMut<'a, T>,
}

impl<'a, T: Send> ParallelIterator for IterMut<'a, T> {
    type Item = &'a mut T;
    const EXACT: Exact = Exact::Yes;

    fn base_len(&self, _: Internal) -> usize {
        self.slice.len
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a mut T> {
        // SAFETY: our caller requests every index at most once and within
        // bounds, so the ranges are in bounds and disjoint.
        unsafe { self.slice.part(range) }.iter_mut()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a mut T> {
        self.slice.into_slice().iter_mut()
    }
}

impl<'a, T: Send> IndexedParallelIterator for IterMut<'a, T> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.slice.len = len.min(self.slice.len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.slice.advance(n);
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = &'a mut T> {
        // SAFETY: as in `piece`.
        unsafe { self.slice.part(range) }.iter_mut().rev()
    }
}

impl<'a, T: Send> IntoParallelIterator for &'a mut [T] {
    type Iter = IterMut<'a, T>;
    type Item = &'a mut T;

    fn into_par_iter(self) -> IterMut<'a, T> {
        IterMut {
            slice: RawSliceMut::new(self),
        }
    }
}

impl<'a, T: Send> IntoParallelIterator for &'a mut Vec<T> {
    type Iter = IterMut<'a, T>;
    type Item = &'a mut T;

    fn into_par_iter(self) -> IterMut<'a, T> {
        self.as_mut_slice().into_par_iter()
    }
}

impl<'a, T: Send, const N: usize> IntoParallelIterator for &'a mut [T; N] {
    type Iter = IterMut<'a, T>;
    type Item = &'a mut T;

    fn into_par_iter(self) -> IterMut<'a, T> {
        self.as_mut_slice().into_par_iter()
    }
}

/// Parallel iterator over chunks of a slice. See
/// [`ParallelSlice::par_chunks`].
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Chunks<'a, T> {
    slice: &'a [T],
    chunk_size: usize,
}

impl<T> Clone for Chunks<'_, T> {
    fn clone(&self) -> Self {
        Self {
            slice: self.slice,
            chunk_size: self.chunk_size,
        }
    }
}

/// The items covered by chunks `range` of a slice of `len` items.
fn chunk_items(range: &Range<usize>, chunk_size: usize, len: usize) -> Range<usize> {
    // Chunk indices are below `len.div_ceil(chunk_size)`, so the products
    // cannot overflow past `len + chunk_size`; saturate to be safe.
    let start = range.start.saturating_mul(chunk_size).min(len);
    let end = range.end.saturating_mul(chunk_size).min(len);
    start..end
}

impl<'a, T: Sync> ParallelIterator for Chunks<'a, T> {
    type Item = &'a [T];
    const EXACT: Exact = Exact::Yes;

    fn base_len(&self, _: Internal) -> usize {
        self.slice.len().div_ceil(self.chunk_size)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a [T]> {
        self.slice[chunk_items(&range, self.chunk_size, self.slice.len())].chunks(self.chunk_size)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a [T]> {
        self.slice.chunks(self.chunk_size)
    }
}

impl<'a, T: Sync> IndexedParallelIterator for Chunks<'a, T> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.slice = &self.slice[chunk_items(&(0..len), self.chunk_size, self.slice.len())];
    }

    fn advance(&mut self, _: Internal, n: usize) {
        let cut = chunk_items(&(0..n), self.chunk_size, self.slice.len()).end;
        self.slice = &self.slice[cut..];
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a [T]> {
        self.slice[chunk_items(&range, self.chunk_size, self.slice.len())]
            .chunks(self.chunk_size)
            .rev()
    }
}

/// Parallel iterator over overlapping windows of a slice. See
/// [`ParallelSlice::par_windows`].
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Windows<'a, T> {
    slice: &'a [T],
    size: usize,
}

impl<T> Clone for Windows<'_, T> {
    fn clone(&self) -> Self {
        Self {
            slice: self.slice,
            size: self.size,
        }
    }
}

impl<'a, T> Windows<'a, T> {
    /// The windows at `range`, which must be within the iterator's length.
    fn windows(&self, range: Range<usize>) -> slice::Windows<'a, T> {
        // They cover items `range.start..range.end + size - 1`.
        let items = if range.is_empty() {
            &self.slice[..0]
        } else {
            &self.slice[range.start..range.end + self.size - 1]
        };
        items.windows(self.size)
    }
}

impl<'a, T: Sync> ParallelIterator for Windows<'a, T> {
    type Item = &'a [T];
    const EXACT: Exact = Exact::Yes;

    fn base_len(&self, _: Internal) -> usize {
        (self.slice.len() + 1).saturating_sub(self.size)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a [T]> {
        self.windows(range)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a [T]> {
        self.slice.windows(self.size)
    }
}

impl<'a, T: Sync> IndexedParallelIterator for Windows<'a, T> {
    fn truncate(&mut self, _: Internal, len: usize) {
        if len < self.base_len(Internal) {
            self.slice = &self.slice[..len + self.size - 1];
        }
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.slice = &self.slice[n.min(self.base_len(Internal))..];
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a [T]> {
        self.windows(range).rev()
    }
}

/// Parallel iterator over mutable chunks of a slice. See
/// [`ParallelSliceMut::par_chunks_mut`].
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct ChunksMut<'a, T> {
    slice: RawSliceMut<'a, T>,
    chunk_size: usize,
}

impl<'a, T: Send> ParallelIterator for ChunksMut<'a, T> {
    type Item = &'a mut [T];
    const EXACT: Exact = Exact::Yes;

    fn base_len(&self, _: Internal) -> usize {
        self.slice.len.div_ceil(self.chunk_size)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a mut [T]> {
        let items = chunk_items(&range, self.chunk_size, self.slice.len);
        // SAFETY: our caller requests every chunk index at most once and
        // within bounds; distinct chunk indices cover disjoint item ranges
        // inside the slice.
        unsafe { self.slice.part(items) }.chunks_mut(self.chunk_size)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a mut [T]> {
        self.slice.into_slice().chunks_mut(self.chunk_size)
    }
}

impl<'a, T: Send> IndexedParallelIterator for ChunksMut<'a, T> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.slice.len = chunk_items(&(0..len), self.chunk_size, self.slice.len).end;
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.slice
            .advance(chunk_items(&(0..n), self.chunk_size, self.slice.len).end);
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = &'a mut [T]> {
        let items = chunk_items(&range, self.chunk_size, self.slice.len);
        // SAFETY: as in `piece`.
        unsafe { self.slice.part(items) }
            .chunks_mut(self.chunk_size)
            .rev()
    }
}

/// Parallel iterator over a range of integers.
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct RangeIter<T> {
    start: T,
    len: usize,
}

macro_rules! range_iter {
    ($($int:ty),*) => {$(
        impl RangeIter<$int> {
            /// The integers at `range`, which must be within `0..self.len`.
            // The offsets are below `len`, which was computed from a range
            // of this integer type, so the casts and additions are exact.
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_lossless)]
            fn integers(&self, range: &Range<usize>) -> RangeInclusive<$int> {
                // Inclusive, because an inclusive range that ends at the
                // type's maximum has no exclusive end.
                if range.is_empty() {
                    #[allow(clippy::reversed_empty_ranges)]
                    return 1..=0;
                }
                let first = self.start.wrapping_add(range.start as $int);
                let last = self.start.wrapping_add((range.end - 1) as $int);
                first..=last
            }
        }

        impl ParallelIterator for RangeIter<$int> {
            type Item = $int;
            const EXACT: Exact = Exact::Yes;

            fn base_len(&self, _: Internal) -> usize {
                self.len
            }

            unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = $int> {
                self.integers(&range)
            }

            // An exclusive range with an offset, because an inclusive one
            // checks for its last item in every step, which `flat_map` over
            // many short ranges feels. Exact as in `integers`.
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_lossless)]
            fn into_seq(self, _: Internal) -> impl Iterator<Item = $int> {
                (0..self.len).map(move |index| self.start.wrapping_add(index as $int))
            }
        }

        impl IndexedParallelIterator for RangeIter<$int> {
            fn truncate(&mut self, _: Internal, len: usize) {
                self.len = len.min(self.len);
            }

            // Exact as in `integers`, except that cutting off a range that
            // ends at the type's maximum wraps; no item is left then.
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_lossless)]
            fn advance(&mut self, _: Internal, n: usize) {
                let n = n.min(self.len);
                self.start = self.start.wrapping_add(n as $int);
                self.len -= n;
            }

            unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = $int> {
                self.integers(&range).rev()
            }
        }

        impl IntoParallelIterator for Range<$int> {
            type Iter = RangeIter<$int>;
            type Item = $int;

            /// # Panics
            ///
            /// Panics if the range has more than `usize::MAX` items.
            fn into_par_iter(self) -> RangeIter<$int> {
                let len = if self.start < self.end {
                    usize::try_from(self.end.abs_diff(self.start))
                        .expect("range is too long for a parallel iterator")
                } else {
                    0
                };
                RangeIter { start: self.start, len }
            }
        }

        impl IntoParallelIterator for RangeInclusive<$int> {
            type Iter = RangeIter<$int>;
            type Item = $int;

            fn into_par_iter(self) -> RangeIter<$int> {
                let (start, end) = (*self.start(), *self.end());
                let len = if self.is_empty() {
                    0
                } else {
                    usize::try_from(end.abs_diff(start))
                        .ok()
                        .and_then(|len| len.checked_add(1))
                        .expect("range is too long for a parallel iterator")
                };
                RangeIter { start, len }
            }
        }
    )*};
}

range_iter!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
