// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Adapters that give every piece of work a clone of a value.

use core::ops::Range;
use std::sync::{Mutex, PoisonError};

use super::{Exact, IndexedParallelIterator, Internal, ParallelIterator};

/// A value that every piece of work gets a clone of. The mutex lets several
/// threads clone a value that is `Send` but not `Sync`; it is taken once per
/// piece, so it is rarely contended.
#[derive(Debug)]
pub(in crate::iter) struct Prototype<T>(Mutex<T>);

impl<T: Clone> Prototype<T> {
    pub(in crate::iter) fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }

    /// A clone of the value.
    pub(in crate::iter) fn get(&self) -> T {
        // Poisoned only if `T::clone` panicked, which has nothing to do with
        // the value itself: it was only borrowed.
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(in crate::iter) fn into_inner(self) -> T {
        self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T: Clone> Clone for Prototype<T> {
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

/// See [`ParallelIterator::map_with`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct MapWith<I, T: Clone, F> {
    base: I,
    state: Prototype<T>,
    f: F,
}

impl<I, T: Clone, F> MapWith<I, T, F> {
    pub(in crate::iter) fn new(base: I, state: T, f: F) -> Self {
        Self {
            base,
            state: Prototype::new(state),
            f,
        }
    }
}

impl<I, T, F, R> ParallelIterator for MapWith<I, T, F>
where
    I: ParallelIterator,
    T: Send + Clone,
    F: Fn(&mut T, I::Item) -> R + Sync,
{
    type Item = R;
    const EXACT: Exact = I::EXACT;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        let mut state = self.state.get();
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece(Internal, range) }.map(move |item| (self.f)(&mut state, item))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = R> {
        let Self { base, state, f } = self;
        let mut state = state.into_inner();
        base.into_seq(Internal).map(move |item| f(&mut state, item))
    }
}

impl<I, T, F, R> IndexedParallelIterator for MapWith<I, T, F>
where
    I: IndexedParallelIterator,
    T: Send + Clone,
    F: Fn(&mut T, I::Item) -> R + Sync,
{
    super::forward_cuts!();

    unsafe fn piece_rev(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = R> {
        let mut state = self.state.get();
        // SAFETY: forwarded from our caller.
        unsafe { self.base.piece_rev(Internal, range) }.map(move |item| (self.f)(&mut state, item))
    }
}

/// See [`ParallelIterator::fold_with`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct FoldWith<I, T: Clone, F> {
    base: I,
    init: Prototype<T>,
    op: F,
}

impl<I, T: Clone, F> FoldWith<I, T, F> {
    pub(in crate::iter) fn new(base: I, init: T, op: F) -> Self {
        Self {
            base,
            init: Prototype::new(init),
            op,
        }
    }
}

impl<I, T, F> ParallelIterator for FoldWith<I, T, F>
where
    I: ParallelIterator,
    T: Send + Clone,
    F: Fn(T, I::Item) -> T + Sync,
{
    type Item = T;

    super::forward_len!();

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = T> {
        // SAFETY: forwarded from our caller.
        let items = unsafe { self.base.piece(Internal, range) };
        core::iter::once_with(move || items.fold(self.init.get(), &self.op))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = T> {
        let Self { base, init, op } = self;
        let items = base.into_seq(Internal);
        core::iter::once_with(move || items.fold(init.into_inner(), op))
    }
}
