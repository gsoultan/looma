// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters that yield the items of the iterators or collections that
//! another iterator yields.

use core::ops::Range;

use super::{Internal, IntoParallelIterator, ParallelIterator};

/// See [`ParallelIterator::flatten`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Flatten<I> {
    base: I,
}

impl<I> Flatten<I> {
    pub(in crate::iter) fn new(base: I) -> Self {
        Self { base }
    }
}

impl<I> ParallelIterator for Flatten<I>
where
    I: ParallelIterator,
    I::Item: IntoParallelIterator,
{
    type Item = <I::Item as IntoParallelIterator>::Item;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }
            .flat_map(|items| items.into_par_iter().into_seq(Internal))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item> {
        self.base
            .into_seq(Internal)
            .flat_map(|items| items.into_par_iter().into_seq(Internal))
    }
}

/// See [`ParallelIterator::flatten_iter`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FlattenIter<I> {
    base: I,
}

impl<I> FlattenIter<I> {
    pub(in crate::iter) fn new(base: I) -> Self {
        Self { base }
    }
}

impl<I> ParallelIterator for FlattenIter<I>
where
    I: ParallelIterator,
    I::Item: IntoIterator,
{
    type Item = <I::Item as IntoIterator>::Item;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item> {
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.flatten()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item> {
        self.base.into_seq(Internal).flatten()
    }
}
