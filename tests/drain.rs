// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! `par_drain`, `with_max_len` and `positions`.

use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use looma::ThreadPool;
use looma::prelude::*;

const LEN: usize = if cfg!(miri) { 40 } else { 1000 };

fn on_pool(f: impl Fn() + Copy) {
    for threads in [1, 2, 4] {
        let pool = ThreadPool::builder().num_threads(threads).build().unwrap();
        pool.install(f);
    }
}

/// A number that shows, through the `Arc`, how many like it are alive.
struct Token(usize, #[allow(dead_code)] Arc<()>);

fn tokens(len: usize) -> (Vec<Token>, Arc<()>) {
    let alive = Arc::new(());
    let tokens = (0..len).map(|i| Token(i, Arc::clone(&alive))).collect();
    (tokens, alive)
}

fn numbers(tokens: &[Token]) -> Vec<usize> {
    tokens.iter().map(|token| token.0).collect()
}

#[test]
fn draining_a_vec_matches_the_sequential_drain() {
    on_pool(|| {
        for range in [0..0, 0..LEN, 0..7, 5..LEN, 3..LEN - 2, LEN..LEN] {
            let (mut ours, alive) = tokens(LEN);
            let mut theirs: Vec<usize> = (0..LEN).collect();
            let capacity = ours.capacity();
            let drained: Vec<Token> = ours.par_drain(range.clone()).collect();
            let expected: Vec<usize> = theirs.drain(range).collect();
            assert_eq!(numbers(&drained), expected);
            assert_eq!(numbers(&ours), theirs);
            assert_eq!(ours.capacity(), capacity);
            assert_eq!(Arc::strong_count(&alive), 1 + LEN);
            drop(drained);
            assert_eq!(Arc::strong_count(&alive), 1 + ours.len());
        }
    });
}

#[test]
fn every_kind_of_range_works() {
    let drained = |f: &dyn Fn(&mut Vec<usize>) -> Vec<usize>| {
        let mut items: Vec<usize> = (0..6).collect();
        (f(&mut items), items)
    };
    let pair = |a: &[usize], b: &[usize]| (a.to_vec(), b.to_vec());
    assert_eq!(
        drained(&|v| v.par_drain(..).collect()),
        pair(&[0, 1, 2, 3, 4, 5], &[])
    );
    assert_eq!(
        drained(&|v| v.par_drain(..2).collect()),
        pair(&[0, 1], &[2, 3, 4, 5])
    );
    assert_eq!(
        drained(&|v| v.par_drain(4..).collect()),
        pair(&[4, 5], &[0, 1, 2, 3])
    );
    assert_eq!(
        drained(&|v| v.par_drain(1..=2).collect()),
        pair(&[1, 2], &[0, 3, 4, 5])
    );
}

#[test]
#[allow(clippy::reversed_empty_ranges)]
fn a_bad_range_panics_and_leaves_the_vec_alone() {
    for range in [3..2, 0..5, 5..5] {
        let mut items = vec![1, 2, 3, 4];
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            drop(items.par_drain(range));
        }));
        assert!(result.is_err());
        assert_eq!(items, [1, 2, 3, 4]);
    }
    let mut items = vec![1];
    assert!(
        panic::catch_unwind(AssertUnwindSafe(|| drop(items.par_drain(0..=usize::MAX)))).is_err()
    );
}

/// Items that no consumer reaches are dropped, and the gap is closed.
#[test]
fn unused_items_are_dropped_once() {
    on_pool(|| {
        let cut = 2..LEN - 3;
        let left = |used: &dyn Fn(looma::iter::Drain<'_, Token>)| {
            let (mut items, alive) = tokens(LEN);
            used(items.par_drain(cut.clone()));
            assert_eq!(numbers(&items), [0, 1, LEN - 3, LEN - 2, LEN - 1]);
            assert_eq!(Arc::strong_count(&alive), 6);
        };
        left(&|drain| drop(drain));
        left(&|drain| assert_eq!(drain.take(5).count(), 5));
        left(&|drain| assert_eq!(drain.skip(7).rev().map(|t| t.0).max(), Some(LEN - 4)));
        left(&|drain| assert_eq!(drain.zip(0..3usize).count(), 3));
        left(&|drain| assert!(drain.find_any(|token| token.0 == 9).is_some()));
        // Walked sequentially, inside another iterator's piece.
        left(&|drain| {
            let drain = std::sync::Mutex::new(Some(drain));
            let all: Vec<usize> = (0..1usize)
                .into_par_iter()
                .flat_map(|_| drain.lock().unwrap().take().unwrap().map(|t| t.0))
                .collect();
            assert_eq!(all.len(), LEN - 5);
        });
    });
}

#[test]
fn a_leaked_drain_leaves_the_vec_usable() {
    let mut items = vec![1, 2, 3, 4];
    std::mem::forget(items.par_drain(1..2));
    assert_eq!(items, [1]);
    items.push(7);
    assert_eq!(items, [1, 7]);
}

#[test]
fn a_panic_closes_the_gap_too() {
    let mut items: Vec<usize> = (0..LEN).collect();
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        items.par_drain(1..LEN - 1).for_each(|i| assert_ne!(i, 20));
    }));
    assert!(result.is_err());
    assert_eq!(items, [0, LEN - 1]);
}

#[test]
fn zero_sized_items_are_counted() {
    let mut items = vec![(); LEN];
    assert_eq!(items.par_drain(3..).count(), LEN - 3);
    assert_eq!(items.len(), 3);
}

#[test]
fn other_collections_drain() {
    let mut deque: VecDeque<usize> = (5..10).collect();
    (0..5).rev().for_each(|i| deque.push_front(i));
    let drained: Vec<usize> = deque.par_drain(2..=7).collect();
    assert_eq!(drained, [2, 3, 4, 5, 6, 7]);
    assert_eq!(deque, [0, 1, 8, 9]);

    let sum = |values: Vec<usize>| values.into_iter().sum::<usize>();
    let mut set: HashSet<usize> = (0..50).collect();
    assert_eq!((sum(set.par_drain().collect()), set.len()), (1225, 0));
    let mut heap: BinaryHeap<usize> = (0..50).collect();
    assert_eq!((sum(heap.par_drain().collect()), heap.len()), (1225, 0));
    let mut map: HashMap<usize, usize> = (0..50).map(|i| (i, 2 * i)).collect();
    let pairs: Vec<(usize, usize)> = map.par_drain().collect();
    assert!(map.is_empty() && pairs.iter().all(|&(k, v)| v == 2 * k));
    assert_eq!(pairs.len(), 50);
}

/// The largest piece that the pool hands out, seen through `map_init`.
fn largest_piece(iter: impl IndexedParallelIterator<Item = usize>) -> usize {
    struct Piece<'a>(usize, &'a AtomicUsize);
    impl Drop for Piece<'_> {
        fn drop(&mut self) {
            self.1.fetch_max(self.0, Ordering::Relaxed);
        }
    }
    let largest = AtomicUsize::new(0);
    iter.for_each_init(|| Piece(0, &largest), |piece, _| piece.0 += 1);
    largest.into_inner()
}

#[test]
fn a_maximum_length_bounds_every_piece() {
    let pool = ThreadPool::builder().num_threads(2).build().unwrap();
    pool.install(|| {
        let items = || (0..1000usize).into_par_iter();
        assert_eq!(largest_piece(items().with_max_len(1)), 1);
        assert_eq!(largest_piece(items().with_max_len(0)), 1);
        assert_eq!(largest_piece(items().with_max_len(5).with_max_len(3)), 3);
        assert_eq!(largest_piece(items().with_max_len(2).with_min_len(4)), 4);
        assert_eq!(
            largest_piece(items().zip(items().with_max_len(1)).map(|(a, _)| a)),
            1
        );
        assert_eq!(largest_piece(items().with_max_len(3).step_by(2)), 2);
        // Nested, and with a second caller.
        looma::join(
            || assert_eq!(largest_piece(items().with_max_len(1)), 1),
            || assert_eq!(largest_piece(items().with_max_len(1)), 1),
        );
        let sum: usize = items().with_max_len(1).sum();
        assert_eq!(sum, 499_500);
    });
}

#[test]
fn positions_match_the_sequential_ones() {
    on_pool(|| {
        let items: Vec<usize> = (0..LEN).map(|i| i * 7 % 10).collect();
        let expected: Vec<usize> = (0..LEN).filter(|&i| items[i] < 4).collect();
        let found: Vec<usize> = items.par_iter().positions(|&x| x < 4).collect();
        assert_eq!(found, expected);
        let found: Vec<usize> = items.par_iter().skip(3).positions(|&x| x < 4).collect();
        let expected: Vec<usize> = (3..LEN).filter(|&i| items[i] < 4).map(|i| i - 3).collect();
        assert_eq!(found, expected);
    });
}
