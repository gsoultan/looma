// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators over types from outside looma.

use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{slice, vec};

use looma::ThreadPool;
use looma::iter::plumbing::{
    FromProducer, FromSource, FromUnindexed, MapItem, Producer, Source, UnindexedProducer,
    from_producer, from_source, from_unindexed, map_items,
};
use looma::prelude::*;

const LEN: usize = if cfg!(miri) { 120 } else { 20_000 };

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

/// Runs `test` on pools of several sizes.
fn on_pools(test: impl Fn() + Sync) {
    for threads in if cfg!(miri) { &[1, 3][..] } else { &[1, 2, 4] } {
        pool(*threads).install(&test);
    }
}

/// The squares below `len`.
#[derive(Clone, Debug)]
struct Squares {
    len: usize,
}

impl Source for Squares {
    type Item = usize;

    fn len(&self) -> usize {
        self.len
    }

    fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = usize> {
        assert!(range.end <= self.len);
        range.map(|i| i * i)
    }
}

/// A `&mut` slice.
struct Cells<'a, T>(&'a mut [T]);

impl<'a, T: Send> Producer for Cells<'a, T> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (a, b) = self.0.split_at_mut(index);
        (Self(a), Self(b))
    }
}

/// Owned items, which the parts hold.
struct Owned<T>(Vec<T>);

impl<T: Send> Producer for Owned<T> {
    type Item = T;
    type IntoIter = vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }

    fn split_at(mut self, index: usize) -> (Self, Self) {
        let rest = self.0.split_off(index);
        (self, Self(rest))
    }
}

/// A binary tree.
enum Tree {
    Leaf(Vec<usize>),
    Node(Box<Tree>, Box<Tree>),
}

impl Tree {
    /// The numbers in `range`, in leaves of up to 8, more or less balanced.
    fn new(range: Range<usize>) -> Self {
        if range.len() <= 8 {
            return Self::Leaf(range.collect());
        }
        let middle = range.start + range.len() / 3;
        Self::Node(
            Box::new(Self::new(range.start..middle)),
            Box::new(Self::new(middle..range.end)),
        )
    }
}

/// Trees still to be walked, the next one last.
struct Walk<'a> {
    trees: Vec<&'a Tree>,
    leaf: slice::Iter<'a, usize>,
}

impl<'a> Iterator for Walk<'a> {
    type Item = &'a usize;

    fn next(&mut self) -> Option<&'a usize> {
        loop {
            if let Some(item) = self.leaf.next() {
                return Some(item);
            }
            match self.trees.pop()? {
                Tree::Leaf(items) => self.leaf = items.iter(),
                Tree::Node(a, b) => self.trees.extend([&**b, &**a]),
            }
        }
    }
}

impl<'a> UnindexedProducer for &'a Tree {
    type Item = &'a usize;

    fn split(self) -> (Self, Option<Self>) {
        match self {
            Tree::Leaf(_) => (self, None),
            Tree::Node(a, b) => (a, Some(b)),
        }
    }

    fn into_iter(self) -> impl Iterator<Item = &'a usize> {
        Walk {
            trees: vec![self],
            leaf: [].iter(),
        }
    }
}

impl<'a> IntoParallelIterator for &'a Tree {
    type Iter = FromUnindexed<&'a Tree>;
    type Item = &'a usize;

    fn into_par_iter(self) -> Self::Iter {
        from_unindexed(self)
    }
}

fn squares(len: usize) -> FromSource<Squares> {
    from_source(Squares { len })
}

fn owned(len: usize) -> FromProducer<Owned<String>> {
    from_producer(len, Owned((0..len).map(|i| i.to_string()).collect()))
}

/// Compares an indexed iterator, which `make` creates, with a sequential
/// one.
fn check_indexed<I>(make: impl Fn() -> I + Sync, expected: &[I::Item])
where
    I: IndexedParallelIterator,
    I::Item: Send + Sync + PartialEq + Clone + std::fmt::Debug,
{
    on_pools(|| {
        let len = expected.len();
        assert_eq!(make().len(), len);
        assert_eq!(make().count(), len);
        assert_eq!(make().collect::<Vec<_>>(), expected);
        assert_eq!(make().with_max_len(1).collect::<Vec<_>>(), expected);
        let mut target = Vec::new();
        make().collect_into_vec(&mut target);
        assert_eq!(target, expected);

        let filtered: Vec<_> = make().filter(|x| *x != expected[len / 2]).collect();
        assert_eq!(filtered.len(), len - 1);
        let reversed: Vec<_> = make().rev().collect();
        assert!(reversed.iter().eq(expected.iter().rev()));
        let cut: Vec<_> = make().skip(7).take(len / 2).collect();
        assert_eq!(cut, expected[7..7 + len / 2]);
        let cut: Vec<_> = make().rev().skip(7).step_by(3).collect();
        assert!(cut.iter().eq(expected.iter().rev().skip(7).step_by(3)));
        assert_eq!(make().skip(len + 1).count(), 0);
        assert_eq!(make().take(0).collect::<Vec<_>>(), []);

        let (_, seen): (Vec<_>, Vec<_>) = make().enumerate().unzip();
        assert_eq!(seen, expected);
        assert!(make().zip(make()).all(|(a, b)| a == b));
        let groups: Vec<_> = make().chunks(6).collect();
        assert!(groups.iter().eq(expected.chunks(6)));
        let twice: Vec<_> = make().chain(make()).collect();
        assert_eq!(twice, [expected, expected].concat());

        for position in [0, 1, len / 3, len - 1] {
            let wanted = &expected[position];
            assert_eq!(make().position_first(|x| x == *wanted), Some(position));
            assert_eq!(make().position_last(|x| x == *wanted), Some(position));
            assert_eq!(make().find_any(|x| x == wanted).as_ref(), Some(wanted));
        }

        // Walked inside a piece of another iterator.
        let nested: Vec<_> = (0..3usize).into_par_iter().flat_map(|_| make()).collect();
        assert_eq!(nested, [expected, expected, expected].concat());
        let nested = (0..3usize)
            .into_par_iter()
            .flat_map(|_| make().skip(2).rev());
        assert_eq!(nested.find_first(|_| true).as_ref(), expected.last());
    });
}

#[test]
fn source_behaves_like_a_sequential_iterator() {
    let expected: Vec<usize> = (0..LEN).map(|i| i * i).collect();
    check_indexed(|| squares(LEN), &expected);
}

#[test]
fn producer_behaves_like_a_sequential_iterator() {
    let expected: Vec<String> = (0..LEN / 4).map(|i| i.to_string()).collect();
    check_indexed(|| owned(LEN / 4), &expected);
}

#[test]
fn mapped_items_behave_like_a_sequential_iterator() {
    /// Adds a number to an item.
    struct Add(usize);
    impl MapItem<usize> for Add {
        type Output = Box<usize>;
        fn map_item(&self, item: usize) -> Box<usize> {
            Box::new(item + self.0)
        }
    }
    let expected: Vec<Box<usize>> = (0..LEN / 4).map(|i| Box::new(i + 5)).collect();
    check_indexed(
        || map_items((0..LEN / 4).into_par_iter(), Add(5)),
        &expected,
    );
    check_indexed(
        || map_items(squares(2), Add(5)).chain(map_items((2..LEN / 4).into_par_iter(), Add(5))),
        &expected,
    );
}

#[test]
fn producer_hands_out_every_mutable_item_once() {
    on_pools(|| {
        let mut values = vec![1usize; LEN];
        from_producer(LEN, Cells(&mut values))
            .enumerate()
            .for_each(|(i, x)| *x += i);
        assert!(values.iter().enumerate().all(|(i, x)| *x == i + 1));
        from_producer(LEN, Cells(&mut values))
            .zip(squares(LEN))
            .with_max_len(3)
            .for_each(|(x, square)| *x = square);
        assert!(values.iter().enumerate().all(|(i, x)| *x == i * i));
    });
}

#[test]
fn unindexed_keeps_the_order() {
    let tree = Tree::new(0..LEN);
    on_pools(|| {
        assert_eq!(tree.par_iter().count(), LEN);
        assert!(
            tree.par_iter()
                .copied()
                .collect::<Vec<_>>()
                .into_iter()
                .eq(0..LEN)
        );
        assert_eq!(
            tree.par_iter().find_first(|x| **x >= LEN / 2),
            Some(&(LEN / 2))
        );
        assert_eq!(
            tree.par_iter().find_last(|x| **x < LEN / 2),
            Some(&(LEN / 2 - 1))
        );
        assert!(tree.par_iter().any(|x| *x == LEN - 1));
        let sum: usize = tree.par_iter().chain(&tree).sum();
        assert_eq!(sum, LEN * (LEN - 1));
        let nested: Vec<usize> = (0..3u8)
            .into_par_iter()
            .flat_map(|_| &tree)
            .copied()
            .collect();
        assert!(nested.into_iter().eq((0..LEN).chain(0..LEN).chain(0..LEN)));
    });
}

#[test]
fn empty_collections() {
    on_pools(|| {
        assert_eq!(squares(0).collect::<Vec<_>>(), []);
        assert_eq!(owned(0).rev().collect::<Vec<_>>(), [""; 0]);
        assert_eq!(owned(0).skip(3).count(), 0);
        assert_eq!(Tree::new(0..0).par_iter().max(), None);
    });
}

/// Counts how many exist.
struct Tracked(Arc<AtomicUsize>);

impl Tracked {
    fn new(alive: &Arc<AtomicUsize>) -> Self {
        alive.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(alive))
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[test]
fn owned_items_are_dropped_once() {
    let alive = Arc::new(AtomicUsize::new(0));
    let make = || from_producer(LEN, Owned((0..LEN).map(|_| Tracked::new(&alive)).collect()));
    on_pools(|| {
        let check = |what| assert_eq!(alive.load(Ordering::Relaxed), 0, "{what}");
        drop(make());
        check("unused");
        drop(make().skip(5).take(20).rev());
        check("cut, unused");
        make().for_each(drop);
        check("for_each");
        drop(make().find_any(|_| true));
        check("find_any");
        drop(make().zip(squares(10)).collect::<Vec<_>>());
        check("zip with a shorter one");
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            make().enumerate().for_each(|(i, _)| assert_ne!(i, LEN / 2));
        }));
        assert!(panicked.is_err());
        check("panic in the closure");
    });
}

/// Claims `claimed` items and yields `actual` for each range.
struct Liar {
    claimed: usize,
    actual: fn(usize) -> usize,
}

impl Source for Liar {
    type Item = usize;

    fn len(&self) -> usize {
        self.claimed
    }

    fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = usize> {
        0..(self.actual)(range.len())
    }
}

#[test]
fn a_source_that_lies_about_its_length_cannot_corrupt_memory() {
    let lies: [fn(usize) -> usize; 3] = [|n| n + 1, |n| n - 1, |_| 0];
    on_pools(|| {
        for actual in lies {
            let make = || {
                from_source(Liar {
                    claimed: 100,
                    actual,
                })
            };
            let panics = |f: &dyn Fn()| {
                assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
            };
            panics(&|| drop(make().collect::<Vec<_>>()));
            panics(&|| {
                make()
                    .rev()
                    .map(|x| x + 1)
                    .collect_into_vec(&mut Vec::new());
            });
            panics(&|| drop(make().chain(make()).collect::<Vec<_>>()));
            // No item is written anywhere here, so any count will do.
            let _ = make().filter(|x| x % 3 == 1).collect::<Vec<_>>();
            let _ = make().chunks(7).collect::<Vec<_>>();
        }
    });
}

#[test]
fn a_panic_in_split_at_reaches_the_caller() {
    struct Fragile(Range<usize>);
    impl Producer for Fragile {
        type Item = usize;
        type IntoIter = Range<usize>;
        fn into_iter(self) -> Range<usize> {
            self.0
        }
        fn split_at(self, index: usize) -> (Self, Self) {
            let middle = self.0.start + index;
            assert!(!(1..LEN / 2).contains(&middle), "cut in the wrong place");
            (Self(self.0.start..middle), Self(middle..self.0.end))
        }
    }
    for threads in [2, 4] {
        let pool = pool(threads);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.install(|| from_producer(LEN, Fragile(0..LEN)).sum::<usize>())
        }));
        assert!(result.is_err());
        // The pool still works.
        assert_eq!(pool.install(|| squares(3).sum::<usize>()), 5);
    }
}

#[test]
fn min_len_of_a_source_keeps_small_loops_on_one_thread() {
    struct Cheap;
    impl Source for Cheap {
        type Item = ();
        fn len(&self) -> usize {
            1000
        }
        fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = ()> {
            range.map(|_| ())
        }
        fn min_len(&self) -> usize {
            1000
        }
        fn max_len(&self) -> usize {
            0 // nonsense, and smaller than the minimum
        }
    }
    let caller = std::thread::current().id();
    pool(4).install(|| {
        from_source(Cheap).for_each(|()| assert_eq!(std::thread::current().id(), caller));
    });
}
