// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters: parallel iterators that wrap another one.
//!
//! Each adapter forwards `piece` to its base and applies the matching
//! sequential adapter from `core::iter`, so a whole chain compiles down to
//! one ordinary loop per piece.

use core::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use super::{IndexedParallelIterator, Internal, ParallelIterator};
use crate::CancelToken;

/// Items yielded between two checks of the token by [`WithCancel`].
const CANCEL_CHECK_INTERVAL: u32 = 64;

/// See [`ParallelIterator::map`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Map<I, F> {
    base: I,
    f: F,
}

impl<I, F> Map<I, F> {
    pub(super) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

impl<I, F, R> ParallelIterator for Map<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> R + Sync,
{
    type Item = R;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.map(&self.f)
    }
}

impl<I, F, R> IndexedParallelIterator for Map<I, F>
where
    I: IndexedParallelIterator,
    F: Fn(I::Item) -> R + Sync,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`ParallelIterator::map_init`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct MapInit<I, Init, F> {
    base: I,
    init: Init,
    f: F,
}

impl<I, Init, F> MapInit<I, Init, F> {
    pub(super) fn new(base: I, init: Init, f: F) -> Self {
        Self { base, init, f }
    }
}

impl<I, Init, S, F, R> ParallelIterator for MapInit<I, Init, F>
where
    I: ParallelIterator,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, I::Item) -> R + Sync,
{
    type Item = R;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        let mut state = (self.init)();
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.map(move |item| (self.f)(&mut state, item))
    }
}

impl<I, Init, S, F, R> IndexedParallelIterator for MapInit<I, Init, F>
where
    I: IndexedParallelIterator,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, I::Item) -> R + Sync,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`ParallelIterator::fold`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Fold<I, Id, F> {
    base: I,
    identity: Id,
    op: F,
}

impl<I, Id, F> Fold<I, Id, F> {
    pub(super) fn new(base: I, identity: Id, op: F) -> Self {
        Self { base, identity, op }
    }
}

impl<I, Id, F, T> ParallelIterator for Fold<I, Id, F>
where
    I: ParallelIterator,
    Id: Fn() -> T + Sync,
    F: Fn(T, I::Item) -> T + Sync,
{
    type Item = T;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        let items = unsafe { self.base.piece(Internal, range) };
        core::iter::once(items.fold((self.identity)(), &self.op))
    }
}

/// See [`ParallelIterator::filter`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Filter<I, P> {
    base: I,
    predicate: P,
}

impl<I, P> Filter<I, P> {
    pub(super) fn new(base: I, predicate: P) -> Self {
        Self { base, predicate }
    }
}

impl<I, P> ParallelIterator for Filter<I, P>
where
    I: ParallelIterator,
    P: Fn(&I::Item) -> bool + Sync,
{
    type Item = I::Item;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.filter(&self.predicate)
    }
}

/// See [`ParallelIterator::filter_map`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FilterMap<I, F> {
    base: I,
    f: F,
}

impl<I, F> FilterMap<I, F> {
    pub(super) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

impl<I, F, R> ParallelIterator for FilterMap<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> Option<R> + Sync,
{
    type Item = R;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.filter_map(&self.f)
    }
}

/// See [`ParallelIterator::copied`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Copied<I> {
    base: I,
}

impl<I> Copied<I> {
    pub(super) fn new(base: I) -> Self {
        Self { base }
    }
}

impl<'a, I, T> ParallelIterator for Copied<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: Copy + 'a,
{
    type Item = T;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.copied()
    }
}

impl<'a, I, T> IndexedParallelIterator for Copied<I>
where
    I: IndexedParallelIterator<Item = &'a T>,
    T: Copy + 'a,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`ParallelIterator::cloned`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Cloned<I> {
    base: I,
}

impl<I> Cloned<I> {
    pub(super) fn new(base: I) -> Self {
        Self { base }
    }
}

impl<'a, I, T> ParallelIterator for Cloned<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: Clone + 'a,
{
    type Item = T;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.cloned()
    }
}

impl<'a, I, T> IndexedParallelIterator for Cloned<I>
where
    I: IndexedParallelIterator<Item = &'a T>,
    T: Clone + 'a,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`IndexedParallelIterator::enumerate`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Enumerate<I> {
    base: I,
}

impl<I> Enumerate<I> {
    pub(super) fn new(base: I) -> Self {
        Self { base }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Enumerate<I> {
    type Item = (usize, I::Item);
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = (usize, I::Item)> {
        // An indexed iterator yields one item per base index, in order, so
        // the base indices are the item indices.
        // SAFETY: forwarded from our caller.
        range
            .clone()
            .zip(unsafe { self.base.piece(Internal, range) })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Enumerate<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`IndexedParallelIterator::zip`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Zip<A, B> {
    a: A,
    b: B,
}

impl<A: IndexedParallelIterator, B: IndexedParallelIterator> Zip<A, B> {
    pub(super) fn new(mut a: A, mut b: B) -> Self {
        // Cut both sides to the common length now, so that the surplus
        // items of an owning source are dropped rather than never visited.
        let len = a.base_len(Internal).min(b.base_len(Internal));
        a.truncate(Internal, len);
        b.truncate(Internal, len);
        Self { a, b }
    }
}

impl<A: IndexedParallelIterator, B: IndexedParallelIterator> ParallelIterator for Zip<A, B> {
    type Item = (A::Item, B::Item);
    const EXACT: bool = A::EXACT && B::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.a.base_len(Internal).min(self.b.base_len(Internal))
    }

    fn min_len(&self, _: Internal) -> usize {
        self.a.min_len(Internal).max(self.b.min_len(Internal))
    }

    unsafe fn piece(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = (A::Item, B::Item)> {
        // SAFETY: forwarded from our caller; `range` is within both sides
        // because `base_len` is the smaller of the two.
        unsafe {
            self.a
                .piece(Internal, range.clone())
                .zip(self.b.piece(Internal, range))
        }
    }
}

impl<A: IndexedParallelIterator, B: IndexedParallelIterator> IndexedParallelIterator for Zip<A, B> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.a.truncate(Internal, len);
        self.b.truncate(Internal, len);
    }
}

/// See [`IndexedParallelIterator::with_min_len`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct MinLen<I> {
    base: I,
    min: usize,
}

impl<I> MinLen<I> {
    pub(super) fn new(base: I, min: usize) -> Self {
        Self {
            base,
            min: min.max(1),
        }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for MinLen<I> {
    type Item = I::Item;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal).max(self.min)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for MinLen<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`IndexedParallelIterator::take`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Take<I> {
    base: I,
}

impl<I: IndexedParallelIterator> Take<I> {
    pub(super) fn new(mut base: I, len: usize) -> Self {
        base.truncate(Internal, len);
        Self { base }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Take<I> {
    type Item = I::Item;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Take<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }
}

/// See [`IndexedParallelIterator::skip`].
#[derive(Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Skip<I: IndexedParallelIterator> {
    base: I,
    offset: usize,
    /// Whether any piece was requested; if not, `drop` takes out the
    /// remaining items so that owned ones are dropped.
    driven: AtomicBool,
}

impl<I: IndexedParallelIterator + Clone> Clone for Skip<I> {
    fn clone(&self) -> Self {
        Self {
            base: self.base.clone(),
            offset: self.offset,
            driven: AtomicBool::new(self.driven.load(Ordering::Relaxed)),
        }
    }
}

impl<I: IndexedParallelIterator> Drop for Skip<I> {
    fn drop(&mut self) {
        if !*self.driven.get_mut() {
            let len = self.base.base_len(Internal);
            // SAFETY: no piece past the skipped prefix was requested.
            drop(unsafe { self.base.piece(Internal, self.offset..len) });
        }
    }
}

impl<I: IndexedParallelIterator> Skip<I> {
    pub(super) fn new(base: I, skip: usize) -> Self {
        let skip = skip.min(base.base_len(Internal));
        // Take the skipped items out now and drop them, so that owned
        // items are dropped exactly once. No later piece asks for these
        // base indices again.
        // SAFETY: `0..skip` is within the base, and nothing requested any
        // base index yet (`base` was just moved in by value).
        drop(unsafe { base.piece(Internal, 0..skip) });
        Self {
            base,
            offset: skip,
            driven: AtomicBool::new(false),
        }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Skip<I> {
    type Item = I::Item;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal) - self.offset
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // Relaxed: only read by `drop`, which has exclusive access.
        self.driven.store(true, Ordering::Relaxed);
        // SAFETY: shifted past the skipped prefix, which was requested
        // once in `new`; otherwise forwarded from our caller.
        unsafe {
            self.base
                .piece(Internal, range.start + self.offset..range.end + self.offset)
        }
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Skip<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base
            .truncate(Internal, len.saturating_add(self.offset));
    }
}

/// See [`IndexedParallelIterator::step_by`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct StepBy<I> {
    base: I,
    step: usize,
}

impl<I> StepBy<I> {
    pub(super) fn new(base: I, step: usize) -> Self {
        assert!(step != 0, "step must not be zero");
        Self { base, step }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for StepBy<I> {
    type Item = I::Item;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal).div_ceil(self.step)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal).div_ceil(self.step)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        let len = self.base.base_len(Internal);
        let start = range.start.saturating_mul(self.step).min(len);
        let end = range.end.saturating_mul(self.step).min(len);
        // SAFETY: disjoint output ranges map to disjoint base ranges, all
        // within the base; forwarded from our caller otherwise. The items
        // between steps are yielded by the base and dropped by `step_by`.
        unsafe { self.base.piece(Internal, start..end) }.step_by(self.step)
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for StepBy<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        if len < self.base_len(Internal) {
            // Keep base items up to and including the last one stepped on.
            let base_len = if len == 0 {
                0
            } else {
                (len - 1) * self.step + 1
            };
            self.base.truncate(Internal, base_len);
        }
    }
}

/// See [`ParallelIterator::with_cancel`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct WithCancel<'t, I> {
    base: I,
    token: &'t CancelToken,
}

impl<'t, I> WithCancel<'t, I> {
    pub(super) fn new(base: I, token: &'t CancelToken) -> Self {
        Self { base, token }
    }
}

impl<I: ParallelIterator> ParallelIterator for WithCancel<'_, I> {
    type Item = I::Item;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        UntilCancelled {
            // SAFETY: forwarded from our caller.
            inner: unsafe { self.base.piece(Internal, range) },
            token: self.token,
            until_check: 0,
        }
    }
}

/// Yields from `inner` until the token is cancelled, checking the token
/// before the first item and then every [`CANCEL_CHECK_INTERVAL`] items.
/// Dropping `inner` early drops whatever it had left.
struct UntilCancelled<'t, I> {
    inner: I,
    token: &'t CancelToken,
    until_check: u32,
}

impl<I: Iterator> Iterator for UntilCancelled<'_, I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        if self.until_check == 0 {
            if self.token.is_cancelled() {
                return None;
            }
            self.until_check = CANCEL_CHECK_INTERVAL;
        }
        self.until_check -= 1;
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, self.inner.size_hint().1)
    }
}
