// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters that fold each piece of work into a `Result`.

use core::ops::Range;

use super::with::Prototype;
use super::{Internal, ParallelIterator};

/// See [`ParallelIterator::try_fold`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct TryFold<I, Id, F> {
    base: I,
    identity: Id,
    op: F,
}

impl<I, Id, F> TryFold<I, Id, F> {
    pub(in crate::iter) fn new(base: I, identity: Id, op: F) -> Self {
        Self { base, identity, op }
    }
}

impl<I, Id, F, T, E> ParallelIterator for TryFold<I, Id, F>
where
    I: ParallelIterator,
    Id: Fn() -> T + Sync,
    F: Fn(T, I::Item) -> Result<T, E> + Sync,
{
    type Item = Result<T, E>;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item> {
        // SAFETY: forwarded from our caller.
        let mut items = unsafe { self.base.piece(Internal, range) };
        core::iter::once_with(move || items.try_fold((self.identity)(), &self.op))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item> {
        let Self { base, identity, op } = self;
        let mut items = base.into_seq(Internal);
        core::iter::once_with(move || items.try_fold(identity(), op))
    }
}

/// See [`ParallelIterator::try_fold_with`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct TryFoldWith<I, T: Clone, F> {
    base: I,
    init: Prototype<T>,
    op: F,
}

impl<I, T: Clone, F> TryFoldWith<I, T, F> {
    pub(in crate::iter) fn new(base: I, init: T, op: F) -> Self {
        Self {
            base,
            init: Prototype::new(init),
            op,
        }
    }
}

impl<I, T, F, E> ParallelIterator for TryFoldWith<I, T, F>
where
    I: ParallelIterator,
    T: Send + Clone,
    F: Fn(T, I::Item) -> Result<T, E> + Sync,
{
    type Item = Result<T, E>;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = Self::Item> {
        // SAFETY: forwarded from our caller.
        let mut items = unsafe { self.base.piece(Internal, range) };
        core::iter::once_with(move || items.try_fold(self.init.get(), &self.op))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = Self::Item> {
        let Self { base, init, op } = self;
        let mut items = base.into_seq(Internal);
        core::iter::once_with(move || items.try_fold(init.into_inner(), op))
    }
}
