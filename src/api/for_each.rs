// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ops::Range;
use core::slice;

use crate::pool::{self, PieceLen, ThreadPool};

impl ThreadPool {
    /// Calls `f(i)` for every `i` in `range`, in parallel.
    ///
    /// ```
    /// use std::sync::atomic::{AtomicU64, Ordering};
    ///
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let total = AtomicU64::new(0);
    /// pool.for_each_index(0..100, |i| {
    ///     total.fetch_add(i as u64, Ordering::Relaxed);
    /// });
    /// assert_eq!(total.into_inner(), 4950);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn for_each_index<F>(&self, range: Range<usize>, f: F)
    where
        F: Fn(usize) + Sync,
    {
        self.for_each_range(range, |piece| piece.for_each(&f));
    }

    /// Calls `f` on disjoint sub-ranges that together cover `range`.
    ///
    /// Prefer this over [`for_each_index`](Self::for_each_index) when the
    /// loop body benefits from seeing a contiguous block, for example so the
    /// compiler can vectorize it.
    pub fn for_each_range<F>(&self, range: Range<usize>, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        self.for_each_piece(range, PieceLen::ANY, f);
    }

    /// [`for_each_range`](Self::for_each_range) with pieces of a given
    /// length.
    pub(crate) fn for_each_piece<F>(&self, range: Range<usize>, piece_len: PieceLen, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        self.split(range, piece_len, &|| (), &|(), piece| f(piece), &|()| {});
    }

    /// Calls `f` on every element of `items`, in parallel.
    pub fn for_each<T, F>(&self, items: &[T], f: F)
    where
        T: Sync,
        F: Fn(&T) + Sync,
    {
        // `fold`: see `for_each_mut`.
        self.for_each_range(0..items.len(), |piece| {
            items[piece].iter().fold((), |(), item| f(item));
        });
    }

    /// Calls `f` on every element of `items` with mutable access, in parallel.
    ///
    /// ```
    /// let mut values = vec![1, 2, 3, 4];
    /// looma::ThreadPool::builder()
    ///     .num_threads(2)
    ///     .build()?
    ///     .for_each_mut(&mut values, |v| *v *= 10);
    /// assert_eq!(values, [10, 20, 30, 40]);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn for_each_mut<T, F>(&self, items: &mut [T], f: F)
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        // Not the slice iterator's own `for_each`: only the loop that `fold`
        // runs is simple enough for the compiler to vectorize.
        self.for_each_subslice_mut(items, |_, piece| {
            piece.iter_mut().fold((), |(), item| f(item));
        });
    }

    /// Calls `f(offset, piece)` on disjoint sub-slices that together cover
    /// `items`, where `offset` is the index of `piece[0]` in `items`.
    pub fn for_each_subslice_mut<T, F>(&self, items: &mut [T], f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let len = items.len();
        let base = SendPtr(items.as_mut_ptr());
        self.for_each_range(0..len, |piece| {
            // SAFETY: `piece` lies within `0..len`, and the scheduler hands
            // out every index exactly once, so the sub-slices built here are
            // in bounds and never overlap. `items` stays mutably borrowed for
            // the whole call, so nothing else can access it meanwhile.
            let piece_slice =
                unsafe { slice::from_raw_parts_mut(base.get().add(piece.start), piece.len()) };
            f(piece.start, piece_slice);
        });
    }
}

/// A raw pointer that may be shared between threads.
///
/// Used to hand out disjoint mutable sub-slices of one slice.
struct SendPtr<T>(*mut T);

impl<T> SendPtr<T> {
    /// Accessed through a method so closures capture the whole wrapper
    /// (which is `Sync`) rather than the raw pointer field.
    #[inline]
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: the pointer is only used to create disjoint `&mut [T]`, which is
// sound to send to (and therefore share among) other threads when `T: Send`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

/// Calls `f(i)` for every `i` in `range` on the current pool.
///
/// See [`ThreadPool::for_each_index`].
pub fn for_each_index<F>(range: Range<usize>, f: F)
where
    F: Fn(usize) + Sync,
{
    pool::with_current(|pool| pool.for_each_index(range, f));
}

/// Calls `f` on disjoint sub-ranges covering `range` on the current pool.
///
/// See [`ThreadPool::for_each_range`].
pub fn for_each_range<F>(range: Range<usize>, f: F)
where
    F: Fn(Range<usize>) + Sync,
{
    pool::with_current(|pool| pool.for_each_range(range, f));
}

/// Calls `f` on every element of `items` on the current pool.
///
/// See [`ThreadPool::for_each`].
pub fn for_each<T, F>(items: &[T], f: F)
where
    T: Sync,
    F: Fn(&T) + Sync,
{
    pool::with_current(|pool| pool.for_each(items, f));
}

/// Calls `f` on every element of `items`, mutably, on the current pool.
///
/// See [`ThreadPool::for_each_mut`].
pub fn for_each_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    pool::with_current(|pool| pool.for_each_mut(items, f));
}

/// Calls `f(offset, piece)` on disjoint sub-slices of `items` on the global
/// pool.
///
/// See [`ThreadPool::for_each_subslice_mut`].
pub fn for_each_subslice_mut<T, F>(items: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    pool::with_current(|pool| pool.for_each_subslice_mut(items, f));
}
