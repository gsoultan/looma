// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators over the standard library's other collections.
//!
//! Maps, sets and lists have no way to start in the middle, so references to
//! their items are first gathered into a `Vec`, on the calling thread. This
//! costs a few nanoseconds per item and one allocation; the work on the items
//! then runs in parallel.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque};

use super::{Chain, IndexedParallelIterator, IntoIter, IntoParallelIterator, Iter, IterMut};

/// Implements `IntoParallelIterator` by gathering the items into a `Vec`.
macro_rules! through_vec {
    ($(
        $(#[$doc:meta])*
        impl[$($param:tt)*] for $collection:ty, item $item:ty, where ($($bounds:tt)*);
    )*) => {$(
        $(#[$doc])*
        impl<$($param)*> IntoParallelIterator for $collection
        where
            $($bounds)*
        {
            type Iter = IntoIter<$item>;
            type Item = $item;

            fn into_par_iter(self) -> IntoIter<$item> {
                self.into_iter().collect::<Vec<_>>().into_par_iter()
            }
        }
    )*};
}

through_vec! {
    impl[K, V, S] for HashMap<K, V, S>, item (K, V), where (K: Send, V: Send);
    impl['a, K, V, S] for &'a HashMap<K, V, S>, item (&'a K, &'a V), where (K: Sync, V: Sync);
    impl['a, K, V, S] for &'a mut HashMap<K, V, S>, item (&'a K, &'a mut V),
        where (K: Sync, V: Send);
    impl[K, V] for BTreeMap<K, V>, item (K, V), where (K: Send, V: Send);
    impl['a, K, V] for &'a BTreeMap<K, V>, item (&'a K, &'a V), where (K: Sync, V: Sync);
    impl['a, K, V] for &'a mut BTreeMap<K, V>, item (&'a K, &'a mut V), where (K: Sync, V: Send);
    impl[T, S] for HashSet<T, S>, item T, where (T: Send);
    impl['a, T, S] for &'a HashSet<T, S>, item &'a T, where (T: Sync);
    impl[T] for BTreeSet<T>, item T, where (T: Send);
    impl['a, T] for &'a BTreeSet<T>, item &'a T, where (T: Sync);
    impl[T] for LinkedList<T>, item T, where (T: Send);
    impl['a, T] for &'a LinkedList<T>, item &'a T, where (T: Sync);
    impl['a, T] for &'a mut LinkedList<T>, item &'a mut T, where (T: Send);
    /// In no particular order, like the sequential iterator.
    impl[T] for BinaryHeap<T>, item T, where (T: Send);
    /// In no particular order, like the sequential iterator.
    impl['a, T] for &'a BinaryHeap<T>, item &'a T, where (T: Sync);
    impl[T] for VecDeque<T>, item T, where (T: Send);
    /// Moves the items into a `Vec` first.
    impl[T, const N: usize] for [T; N], item T, where (T: Send);
    /// One item or none. For a closure that returns an `Option`,
    /// [`flat_map_iter`](super::ParallelIterator::flat_map_iter) and
    /// [`filter_map`](super::ParallelIterator::filter_map) are cheaper than
    /// [`flat_map`](super::ParallelIterator::flat_map): they do not allocate.
    impl[T] for Option<T>, item T, where (T: Send);
    /// See the implementation for `Option<T>`.
    impl['a, T] for &'a Option<T>, item &'a T, where (T: Sync);
    /// See the implementation for `Option<T>`.
    impl['a, T] for &'a mut Option<T>, item &'a mut T, where (T: Send);
    /// The value, or no item for an error.
    impl[T, E] for Result<T, E>, item T, where (T: Send);
}

/// Walks the two halves of the deque's buffer in place.
impl<'a, T: Sync> IntoParallelIterator for &'a VecDeque<T> {
    type Iter = Chain<Iter<'a, T>, Iter<'a, T>>;
    type Item = &'a T;

    fn into_par_iter(self) -> Self::Iter {
        let (front, back) = self.as_slices();
        both(front.into_par_iter(), back.into_par_iter())
    }
}

/// Walks the two halves of the deque's buffer in place.
impl<'a, T: Send> IntoParallelIterator for &'a mut VecDeque<T> {
    type Iter = Chain<IterMut<'a, T>, IterMut<'a, T>>;
    type Item = &'a mut T;

    fn into_par_iter(self) -> Self::Iter {
        let (front, back) = self.as_mut_slices();
        both(front.into_par_iter(), back.into_par_iter())
    }
}

/// `front`, then `back`.
fn both<I: IndexedParallelIterator>(front: I, back: I) -> Chain<I, I> {
    Chain::new(front, back)
}
