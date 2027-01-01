// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters that look at every item or change it in place.

use core::ops::Range;

use super::{Exact, IndexedParallelIterator, Internal, ParallelIterator};

/// See [`ParallelIterator::inspect`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Inspect<I, F> {
    base: I,
    f: F,
}

impl<I, F> Inspect<I, F> {
    pub(in crate::iter) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

impl<I, F> ParallelIterator for Inspect<I, F>
where
    I: ParallelIterator,
    F: Fn(&I::Item) + Sync,
{
    type Item = I::Item;
    const EXACT: Exact = I::EXACT;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.inspect(&self.f)
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal).inspect(self.f)
    }
}

impl<I, F> IndexedParallelIterator for Inspect<I, F>
where
    I: IndexedParallelIterator,
    F: Fn(&I::Item) + Sync,
{
    super::forward_cuts!();

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.inspect(&self.f)
    }
}

/// See [`ParallelIterator::update`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Update<I, F> {
    base: I,
    f: F,
}

impl<I, F> Update<I, F> {
    pub(in crate::iter) fn new(base: I, f: F) -> Self {
        Self { base, f }
    }
}

/// `f` as a function from the old item to the new one.
fn updated<T>(f: impl Fn(&mut T)) -> impl Fn(T) -> T {
    move |mut item| {
        f(&mut item);
        item
    }
}

impl<I, F> ParallelIterator for Update<I, F>
where
    I: ParallelIterator,
    F: Fn(&mut I::Item) + Sync,
{
    type Item = I::Item;
    const EXACT: Exact = I::EXACT;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.map(updated(&self.f))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = I::Item> {
        self.base.into_seq(Internal).map(updated(self.f))
    }
}

impl<I, F> IndexedParallelIterator for Update<I, F>
where
    I: IndexedParallelIterator,
    F: Fn(&mut I::Item) + Sync,
{
    super::forward_cuts!();

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = I::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.map(updated(&self.f))
    }
}
