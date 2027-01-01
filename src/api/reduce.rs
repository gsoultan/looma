// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use crate::pool::{self, PieceLen, ThreadPool};
use crate::sync::MergeSlot;
use core::ops::Range;

impl ThreadPool {
    /// Maps every index of `range` and combines the results with `reduce`.
    ///
    /// Each participant folds its pieces into a private accumulator that
    /// starts at `identity()`; the accumulators are combined once per
    /// participant at the end. Because work is stolen dynamically, results
    /// are combined in an unspecified order, so `reduce` must be associative
    /// **and** commutative, and `identity()` must be its identity element.
    /// (Floating-point sums are therefore not bit-for-bit reproducible.)
    ///
    /// Returns `identity()` for an empty range.
    ///
    /// ```
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let sum_of_squares = pool.map_reduce(0..1000, || 0u64, |i| (i * i) as u64, |a, b| a + b);
    /// assert_eq!(sum_of_squares, 332_833_500);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn map_reduce<T, Id, M, R>(&self, range: Range<usize>, identity: Id, map: M, reduce: R) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        M: Fn(usize) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        self.fold_reduce(
            range,
            &identity,
            |acc, piece| piece.fold(acc, |acc, i| reduce(acc, map(i))),
            &reduce,
        )
    }

    /// Folds disjoint sub-ranges of `range` and combines the per-participant
    /// results with `reduce`.
    ///
    /// `fold` sees a whole contiguous piece at a time, which lets the
    /// compiler vectorize the inner loop. The same requirements as
    /// [`map_reduce`](Self::map_reduce) apply to `identity` and `reduce`.
    ///
    /// ```
    /// let data: Vec<f32> = (0..10_000).map(|i| i as f32).collect();
    /// let pool = looma::ThreadPool::builder().num_threads(2).build()?;
    /// let max = pool.fold_reduce(
    ///     0..data.len(),
    ///     || f32::MIN,
    ///     |acc, piece| data[piece].iter().copied().fold(acc, f32::max),
    ///     f32::max,
    /// );
    /// assert_eq!(max, 9999.0);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn fold_reduce<T, Id, F, R>(
        &self,
        range: Range<usize>,
        identity: Id,
        fold: F,
        reduce: R,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        F: Fn(T, Range<usize>) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        self.fold_reduce_pieces(range, PieceLen::ANY, identity, fold, reduce)
    }

    /// [`fold_reduce`](Self::fold_reduce) with pieces of a given
    /// length.
    pub(crate) fn fold_reduce_pieces<T, Id, F, R>(
        &self,
        range: Range<usize>,
        piece_len: PieceLen,
        identity: Id,
        fold: F,
        reduce: R,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        F: Fn(T, Range<usize>) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        // One slot on the caller's stack. `reduce` runs outside the lock, so
        // user code never runs while it is held.
        let merged = MergeSlot::new();
        self.split(range, piece_len, &identity, &fold, &|partial| {
            let mut partial = partial;
            while let Err((stored, mine)) = merged.put_or_take(partial) {
                partial = reduce(stored, mine);
            }
        });
        merged.into_inner().unwrap_or_else(identity)
    }
}

impl ThreadPool {
    /// Like [`map_reduce`](Self::map_reduce), but the result is
    /// **bit-for-bit reproducible**: identical across runs, thread counts,
    /// thread budgets and scheduling, even for floating-point math.
    ///
    /// `range` is cut into fixed chunks of `chunk_len` items (the last may
    /// be shorter). Each chunk is folded left to right from `identity()`,
    /// and chunk results are combined with `reduce` in a fixed binary tree
    /// whose shape depends only on `range.len()` and `chunk_len`. Work is
    /// balanced by stealing whole subtrees, which never changes that shape.
    ///
    /// Because the combine order is fixed, `reduce` only needs to be
    /// associative (not commutative) to match a sequential fold. Choose
    /// `chunk_len` large enough to amortize scheduling (a few thousand
    /// cheap items); `0` is treated as `1`.
    ///
    /// ```
    /// let pool = looma::ThreadPool::builder().num_threads(4).build()?;
    /// let values: Vec<f32> = (0..100_000).map(|i| 1.0 / (i as f32 + 1.0)).collect();
    /// let sum = |pool: &looma::ThreadPool| {
    ///     pool.map_reduce_deterministic(0..values.len(), 4096, || 0.0f32, |i| values[i], |a, b| a + b)
    /// };
    /// let one = looma::ThreadPool::builder().num_threads(1).build()?;
    /// assert_eq!(sum(&pool).to_bits(), sum(&one).to_bits());
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn map_reduce_deterministic<T, Id, M, R>(
        &self,
        range: Range<usize>,
        chunk_len: usize,
        identity: Id,
        map: M,
        reduce: R,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        M: Fn(usize) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        self.fold_reduce_deterministic(
            range,
            chunk_len,
            &identity,
            |acc, piece| piece.fold(acc, |acc, i| reduce(acc, map(i))),
            &reduce,
        )
    }

    /// Like [`fold_reduce`](Self::fold_reduce), but bit-for-bit
    /// reproducible. `fold` receives exactly one fixed chunk at a time. See
    /// [`map_reduce_deterministic`](Self::map_reduce_deterministic).
    pub fn fold_reduce_deterministic<T, Id, F, R>(
        &self,
        range: Range<usize>,
        chunk_len: usize,
        identity: Id,
        fold: F,
        reduce: R,
    ) -> T
    where
        T: Send,
        Id: Fn() -> T + Sync,
        F: Fn(T, Range<usize>) -> T + Sync,
        R: Fn(T, T) -> T + Sync,
    {
        if range.is_empty() {
            return identity();
        }
        let tree = ChunkTree {
            pool: self,
            chunk_len: chunk_len.max(1),
            identity: &identity,
            fold: &fold,
            reduce: &reduce,
        };
        tree.reduce(range)
    }
}

/// The fixed reduction tree of the deterministic reductions.
struct ChunkTree<'a, Id, F, R> {
    pool: &'a ThreadPool,
    chunk_len: usize,
    identity: &'a Id,
    fold: &'a F,
    reduce: &'a R,
}

impl<T, Id, F, R> ChunkTree<'_, Id, F, R>
where
    T: Send,
    Id: Fn() -> T + Sync,
    F: Fn(T, Range<usize>) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    /// Reduces a non-empty, chunk-aligned `range`. The split point depends
    /// only on the range and the chunk length, never on scheduling.
    fn reduce(&self, range: Range<usize>) -> T {
        let chunks = range.len().div_ceil(self.chunk_len);
        if chunks <= 1 {
            return (self.fold)((self.identity)(), range);
        }
        let mid = range.start + chunks / 2 * self.chunk_len;
        let (left, right) = self.pool.join(
            || self.reduce(range.start..mid),
            || self.reduce(mid..range.end),
        );
        (self.reduce)(left, right)
    }
}

/// Maps and reduces `range` on the current pool.
///
/// See [`ThreadPool::map_reduce`].
pub fn map_reduce<T, Id, M, R>(range: Range<usize>, identity: Id, map: M, reduce: R) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    M: Fn(usize) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    pool::with_current(|pool| pool.map_reduce(range, identity, map, reduce))
}

/// Folds sub-ranges of `range` and reduces the results on the current pool.
///
/// See [`ThreadPool::fold_reduce`].
pub fn fold_reduce<T, Id, F, R>(range: Range<usize>, identity: Id, fold: F, reduce: R) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    F: Fn(T, Range<usize>) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    pool::with_current(|pool| pool.fold_reduce(range, identity, fold, reduce))
}

/// Deterministic [`map_reduce`] on the current pool.
///
/// See [`ThreadPool::map_reduce_deterministic`].
pub fn map_reduce_deterministic<T, Id, M, R>(
    range: Range<usize>,
    chunk_len: usize,
    identity: Id,
    map: M,
    reduce: R,
) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    M: Fn(usize) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    pool::with_current(|pool| {
        pool.map_reduce_deterministic(range, chunk_len, identity, map, reduce)
    })
}

/// Deterministic [`fold_reduce`] on the current pool.
///
/// See [`ThreadPool::fold_reduce_deterministic`].
pub fn fold_reduce_deterministic<T, Id, F, R>(
    range: Range<usize>,
    chunk_len: usize,
    identity: Id,
    fold: F,
    reduce: R,
) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    F: Fn(T, Range<usize>) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    pool::with_current(|pool| {
        pool.fold_reduce_deterministic(range, chunk_len, identity, fold, reduce)
    })
}
