// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters: parallel iterators that wrap another one.
//!
//! Each adapter forwards `piece` to its base and applies the matching
//! sequential adapter from `core::iter`, so a whole chain compiles down to
//! one ordinary loop per piece.

use core::ops::Range;

use super::{IndexedParallelIterator, Internal, IntoParallelIterator, ParallelIterator};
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R> {
        self.base.into_seq(Internal).map(self.f)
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

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.map(&self.f)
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R> {
        let Self { base, init, f } = self;
        let mut state = init();
        base.into_seq(Internal).map(move |item| f(&mut state, item))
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

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        let mut state = (self.init)();
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.map(move |item| (self.f)(&mut state, item))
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = T> {
        let items = self.base.into_seq(Internal);
        core::iter::once(items.fold((self.identity)(), self.op))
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal).filter(self.predicate)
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R> {
        self.base.into_seq(Internal).filter_map(self.f)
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = T> {
        self.base.into_seq(Internal).copied()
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

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.copied()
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = T> {
        self.base.into_seq(Internal).cloned()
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

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.cloned()
    }
}

/// See [`IndexedParallelIterator::enumerate`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Enumerate<I> {
    base: I,
    /// Index of the first item: not 0 once items were cut off the front.
    first: usize,
}

impl<I> Enumerate<I> {
    pub(super) fn new(base: I) -> Self {
        Self { base, first: 0 }
    }

    /// The indices of the items at `range`.
    fn indices(&self, range: &Range<usize>) -> Range<usize> {
        self.first + range.start..self.first + range.end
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
        self.indices(&range)
            .zip(unsafe { self.base.piece(Internal, range) })
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = (usize, I::Item)> {
        (self.first..).zip(self.base.into_seq(Internal))
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Enumerate<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.first += n.min(self.base.base_len(Internal));
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = (usize, I::Item)> {
        // SAFETY: forwarded from our caller.
        self.indices(&range)
            .rev()
            .zip(unsafe { self.base.piece_rev(Internal, range) })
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = (A::Item, B::Item)> {
        self.a.into_seq(Internal).zip(self.b.into_seq(Internal))
    }
}

impl<A: IndexedParallelIterator, B: IndexedParallelIterator> IndexedParallelIterator for Zip<A, B> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.a.truncate(Internal, len);
        self.b.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.a.advance(Internal, n);
        self.b.advance(Internal, n);
    }

    unsafe fn piece_rev(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = (A::Item, B::Item)> {
        // SAFETY: as in `piece`. Both sides walk the same positions
        // backwards, so the pairs stay together.
        unsafe {
            self.a
                .piece_rev(Internal, range.clone())
                .zip(self.b.piece_rev(Internal, range))
        }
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal)
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for MinLen<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal)
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Take<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }
    }
}

/// See [`IndexedParallelIterator::skip`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Skip<I> {
    base: I,
}

impl<I: IndexedParallelIterator> Skip<I> {
    pub(super) fn new(mut base: I, skip: usize) -> Self {
        base.advance(Internal, skip);
        Self { base }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Skip<I> {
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal)
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Skip<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        self.base.truncate(Internal, len);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }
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

impl<I: ParallelIterator> StepBy<I> {
    /// The base items that the items at `range` step over.
    fn base_range(&self, range: &Range<usize>) -> Range<usize> {
        let len = self.base.base_len(Internal);
        let bound = |index: usize| index.saturating_mul(self.step).min(len);
        bound(range.start)..bound(range.end)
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
        // SAFETY: disjoint output ranges map to disjoint base ranges, all
        // within the base; forwarded from our caller otherwise. The items
        // between steps are yielded by the base and dropped by `step_by`.
        unsafe { self.base.piece(Internal, self.base_range(&range)) }.step_by(self.step)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal).step_by(self.step)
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

    fn advance(&mut self, _: Internal, n: usize) {
        self.base.advance(Internal, n.saturating_mul(self.step));
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        let base = self.base_range(&range);
        // Walk back from the last item stepped on. The base items after it
        // are not yielded, but have to be taken out and dropped.
        let end = if range.is_empty() {
            base.start
        } else {
            (range.end - 1) * self.step + 1
        };
        // SAFETY: as in `piece`; `base` is cut into two disjoint parts.
        unsafe {
            drop(self.base.piece(Internal, end..base.end));
            self.base.piece_rev(Internal, base.start..end)
        }
        .step_by(self.step)
    }
}

/// See [`IndexedParallelIterator::rev`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Rev<I> {
    base: I,
}

impl<I: IndexedParallelIterator> Rev<I> {
    pub(super) fn new(base: I) -> Self {
        Self { base }
    }

    /// The base range that holds the items at `range`, mirrored.
    fn mirrored(&self, range: &Range<usize>) -> Range<usize> {
        let len = self.base.base_len(Internal);
        len - range.end..len - range.start
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Rev<I> {
    type Item = I::Item;
    const EXACT: bool = I::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: mirroring keeps ranges in bounds and disjoint; otherwise
        // forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, self.mirrored(&range)) }
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        FromBack {
            left: self.base.base_len(Internal),
            base: self.base,
        }
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Rev<I> {
    fn truncate(&mut self, _: Internal, len: usize) {
        let surplus = self.base.base_len(Internal).saturating_sub(len);
        self.base.advance(Internal, surplus);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        let kept = self.base.base_len(Internal).saturating_sub(n);
        self.base.truncate(Internal, kept);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: as in `piece`.
        unsafe { self.base.piece(Internal, self.mirrored(&range)) }
    }
}

/// Walks an indexed iterator it owns from the back. The items before
/// `left` were not requested yet.
struct FromBack<I: IndexedParallelIterator> {
    base: I,
    left: usize,
}

impl<I: IndexedParallelIterator> Iterator for FromBack<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        self.left = self.left.checked_sub(1)?;
        // SAFETY: in bounds, and requested once because `left` only goes
        // down and was lowered first.
        unsafe { self.base.piece(Internal, self.left..self.left + 1) }.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }

    fn fold<B, F: FnMut(B, I::Item) -> B>(mut self, init: B, f: F) -> B {
        let rest = 0..core::mem::take(&mut self.left);
        // SAFETY: as in `next`; `left` is 0 now, so nothing in `rest` is
        // requested again.
        unsafe { self.base.piece_rev(Internal, rest) }.fold(init, f)
    }
}

impl<I: IndexedParallelIterator> Drop for FromBack<I> {
    fn drop(&mut self) {
        // Takes out what was not reached, so that owned items are dropped.
        // SAFETY: as in `next`.
        drop(unsafe { self.base.piece(Internal, 0..self.left) });
    }
}

/// See [`ParallelIterator::chain`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Chain<A, B> {
    a: A,
    b: B,
}

impl<A: ParallelIterator, B: ParallelIterator<Item = A::Item>> Chain<A, B> {
    pub(super) fn new(a: A, b: B) -> Self {
        Self { a, b }
    }

    /// Cuts `range` at the seam into a range of `a` and one of `b`.
    fn split(&self, range: &Range<usize>) -> (Range<usize>, Range<usize>) {
        let seam = self.a.base_len(Internal);
        (
            range.start.min(seam)..range.end.min(seam),
            range.start.saturating_sub(seam)..range.end.saturating_sub(seam),
        )
    }
}

impl<A: ParallelIterator, B: ParallelIterator<Item = A::Item>> ParallelIterator for Chain<A, B> {
    type Item = A::Item;
    const EXACT: bool = A::EXACT && B::EXACT;

    fn base_len(&self, _: Internal) -> usize {
        self.a
            .base_len(Internal)
            .checked_add(self.b.base_len(Internal))
            .expect("chain is too long for a parallel iterator")
    }

    fn min_len(&self, _: Internal) -> usize {
        // The smaller one, so that neither side is held back by a minimum
        // that was meant for the other.
        self.a.min_len(Internal).min(self.b.min_len(Internal))
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = A::Item> {
        let (a, b) = self.split(&range);
        // SAFETY: disjoint ranges are cut into disjoint ranges within each
        // side; otherwise forwarded from our caller.
        let a = Side((!a.is_empty()).then(|| unsafe { self.a.piece(Internal, a) }));
        // SAFETY: as above.
        let b = Side((!b.is_empty()).then(|| unsafe { self.b.piece(Internal, b) }));
        a.chain(b)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = A::Item> {
        self.a.into_seq(Internal).chain(self.b.into_seq(Internal))
    }
}

impl<A, B> IndexedParallelIterator for Chain<A, B>
where
    A: IndexedParallelIterator,
    B: IndexedParallelIterator<Item = A::Item>,
{
    fn truncate(&mut self, _: Internal, len: usize) {
        let rest = len.saturating_sub(self.a.base_len(Internal));
        self.a.truncate(Internal, len);
        self.b.truncate(Internal, rest);
    }

    fn advance(&mut self, _: Internal, n: usize) {
        let rest = n.saturating_sub(self.a.base_len(Internal));
        self.a.advance(Internal, n);
        self.b.advance(Internal, rest);
    }

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = A::Item> {
        let (a, b) = self.split(&range);
        // SAFETY: as in `piece`.
        let a = Side((!a.is_empty()).then(|| unsafe { self.a.piece_rev(Internal, a) }));
        // SAFETY: as in `piece`.
        let b = Side((!b.is_empty()).then(|| unsafe { self.b.piece_rev(Internal, b) }));
        b.chain(a)
    }
}

/// The part of a piece that lies on one side of a [`Chain`], if any. Most
/// pieces lie on one side only, and the other is then never asked for a
/// piece: that would run `map_init`'s `init`, for example.
///
/// Unlike `Option::into_iter().flatten()`, this knows its length.
struct Side<I>(Option<I>);

impl<I: Iterator> Iterator for Side<I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        self.0.as_mut()?.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.as_ref().map_or((0, Some(0)), I::size_hint)
    }

    #[inline]
    fn fold<B, F: FnMut(B, I::Item) -> B>(self, init: B, f: F) -> B {
        match self.0 {
            Some(items) => items.fold(init, f),
            None => init,
        }
    }
}

/// See [`ParallelIterator::flat_map`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FlatMap<I, F> {
    base: I,
    f: F,
}

impl<I, F> FlatMap<I, F> {
    pub(super) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

impl<I, F, R> ParallelIterator for FlatMap<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> R + Sync,
    R: IntoParallelIterator,
{
    type Item = R::Item;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }
            .flat_map(|item| (self.f)(item).into_par_iter().into_seq(Internal))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R::Item> {
        let Self { base, f } = self;
        base.into_seq(Internal)
            .flat_map(move |item| f(item).into_par_iter().into_seq(Internal))
    }
}

/// See [`ParallelIterator::flat_map_iter`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FlatMapIter<I, F> {
    base: I,
    f: F,
}

impl<I, F> FlatMapIter<I, F> {
    pub(super) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

impl<I, F, R> ParallelIterator for FlatMapIter<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> R + Sync,
    R: IntoIterator,
{
    type Item = R::Item;

    fn base_len(&self, _: Internal) -> usize {
        self.base.base_len(Internal)
    }

    fn min_len(&self, _: Internal) -> usize {
        self.base.min_len(Internal)
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.flat_map(&self.f)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R::Item> {
        self.base.into_seq(Internal).flat_map(self.f)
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

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        UntilCancelled {
            inner: self.base.into_seq(Internal),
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
