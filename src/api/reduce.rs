use core::ops::Range;
use std::sync::Mutex;

use crate::pool::{ThreadPool, global};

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
    /// let pool = spindle::ThreadPool::builder().num_threads(2).build()?;
    /// let sum_of_squares = pool.map_reduce(0..1000, || 0u64, |i| (i * i) as u64, |a, b| a + b);
    /// assert_eq!(sum_of_squares, 332_833_500);
    /// # Ok::<(), spindle::BuildError>(())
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
    /// let pool = spindle::ThreadPool::builder().num_threads(2).build()?;
    /// let max = pool.fold_reduce(
    ///     0..data.len(),
    ///     || f32::MIN,
    ///     |acc, piece| data[piece].iter().copied().fold(acc, f32::max),
    ///     f32::max,
    /// );
    /// assert_eq!(max, 9999.0);
    /// # Ok::<(), spindle::BuildError>(())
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
        // One slot on the caller's stack; each participant locks it once.
        let merged: Mutex<Option<T>> = Mutex::new(None);
        self.split(range, &identity, &fold, &|partial| {
            let mut slot = crate::pool::lock(&merged);
            let combined = match slot.take() {
                Some(previous) => reduce(previous, partial),
                None => partial,
            };
            *slot = Some(combined);
        });
        merged
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or_else(identity)
    }
}

/// Maps and reduces `range` on the global pool.
///
/// See [`ThreadPool::map_reduce`].
pub fn map_reduce<T, Id, M, R>(range: Range<usize>, identity: Id, map: M, reduce: R) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    M: Fn(usize) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    global::get().map_reduce(range, identity, map, reduce)
}

/// Folds sub-ranges of `range` and reduces the results on the global pool.
///
/// See [`ThreadPool::fold_reduce`].
pub fn fold_reduce<T, Id, F, R>(range: Range<usize>, identity: Id, fold: F, reduce: R) -> T
where
    T: Send,
    Id: Fn() -> T + Sync,
    F: Fn(T, Range<usize>) -> T + Sync,
    R: Fn(T, T) -> T + Sync,
{
    global::get().fold_reduce(range, identity, fold, reduce)
}
