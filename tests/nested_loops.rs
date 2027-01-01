// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel loops and reductions called from inside other parallel calls.

use std::collections::HashSet;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::thread::ThreadId;
use std::time::Duration;

use looma::ThreadPool;

fn scaled(n: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { n }
}

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

#[test]
fn nested_loop_visits_every_pair_exactly_once() {
    let pool = pool(4);
    let (rows, cols) = (scaled(37, 5), scaled(301, 23));
    let hits: Vec<AtomicU32> = (0..rows * cols).map(|_| AtomicU32::new(0)).collect();
    pool.for_each_index(0..rows, |row| {
        pool.for_each_index(0..cols, |col| {
            hits[row * cols + col].fetch_add(1, Ordering::Relaxed);
        });
    });
    assert!(hits.iter().all(|hit| hit.load(Ordering::Relaxed) == 1));
}

#[test]
fn nested_reductions_are_correct() {
    let pool = pool(4);
    let (rows, cols) = (scaled(50, 4), scaled(2000, 40));
    let total = pool.map_reduce(
        0..rows,
        || 0u64,
        |row| {
            let by_map = pool.map_reduce(0..cols, || 0u64, |col| (row * col) as u64, |a, b| a + b);
            let by_fold = pool.fold_reduce(
                0..cols,
                || 0u64,
                |acc, piece| piece.fold(acc, |acc, col| acc + (row * col) as u64),
                |a, b| a + b,
            );
            assert_eq!(by_map, by_fold);
            by_map
        },
        |a, b| a + b,
    );
    let expected: u64 = (0..rows)
        .flat_map(|row| (0..cols).map(move |col| (row * col) as u64))
        .sum();
    assert_eq!(total, expected);
}

#[test]
fn nested_mutable_loops_and_batches() {
    let pool = pool(4);
    let mut grid = vec![vec![1u32; scaled(500, 16)]; scaled(24, 3)];
    pool.for_each_mut(&mut grid, |row| {
        pool.for_each_mut(row, |cell| *cell += 1);
        pool.for_each_subslice_mut(row, |offset, piece| {
            for (i, cell) in piece.iter_mut().enumerate() {
                *cell += u32::try_from(offset + i).unwrap();
            }
        });
        let mid = row.len() / 2;
        let (front, back) = row.split_at_mut(mid);
        let mut tasks: [&mut (dyn FnMut() + Send); 2] = [
            &mut || front.iter_mut().for_each(|cell| *cell *= 2),
            &mut || back.iter_mut().for_each(|cell| *cell *= 2),
        ];
        pool.run_all(&mut tasks);
    });
    for row in &grid {
        for (i, &cell) in row.iter().enumerate() {
            assert_eq!(cell, (2 + u32::try_from(i).unwrap()) * 2);
        }
    }
}

#[test]
fn short_outer_loop_spreads_its_inner_loop_over_several_threads() {
    let pool = pool(4);
    let used = Mutex::new(HashSet::<ThreadId>::new());
    // One outer item: without nested parallelism a single thread would do
    // everything. Sleeping bodies give idle threads time to steal even on
    // a slow, shared CI machine.
    pool.for_each_index(0..1, |_| {
        pool.for_each_index(0..scaled(64, 8), |_| {
            std::thread::sleep(Duration::from_millis(1));
            used.lock().unwrap().insert(std::thread::current().id());
        });
    });
    assert!(
        used.into_inner().unwrap().len() >= 2,
        "the nested loop never left its thread"
    );
}

/// Threads that run the inner loops of an outer loop with two items.
fn threads_used_by_two_long_rows(pool: &ThreadPool) -> usize {
    let used = Mutex::new(HashSet::<ThreadId>::new());
    pool.for_each_index(0..2, |_| {
        pool.for_each_index(0..scaled(64, 8), |_| {
            std::thread::sleep(Duration::from_millis(1));
            used.lock().unwrap().insert(std::thread::current().id());
        });
    });
    used.into_inner().unwrap().len()
}

#[test]
fn threads_without_an_outer_item_help_with_the_inner_loops() {
    let pool = pool(4);
    assert!(threads_used_by_two_long_rows(&pool) > 2);
}

#[test]
fn helpers_of_a_short_outer_loop_stay_within_the_budget() {
    let pool = pool(4);
    let used = looma::with_max_threads(2, || threads_used_by_two_long_rows(&pool));
    assert!(used <= 2);
}

#[test]
fn three_levels_mixed_with_join() {
    let pool = pool(4);
    let count = AtomicUsize::new(0);
    let (a, b, c) = (scaled(6, 2), scaled(7, 3), scaled(40, 5));
    pool.for_each_index(0..a, |_| {
        pool.join(
            || {
                pool.for_each_index(0..b, |_| {
                    pool.for_each_index(0..c, |_| {
                        count.fetch_add(1, Ordering::Relaxed);
                    });
                });
            },
            || {
                let sum = pool.map_reduce_deterministic(0..c, 4, || 0, |i| i, |x, y| x + y);
                assert_eq!(sum, c * (c - 1) / 2);
            },
        );
    });
    assert_eq!(count.into_inner(), a * b * c);
}

#[test]
fn nested_loop_started_from_top_level_join() {
    let pool = pool(4);
    let n = scaled(10_000, 100);
    let (left, right) = pool.join(
        || pool.map_reduce(0..n, || 0usize, |i| i, |a, b| a + b),
        || pool.map_reduce(0..n, || 0usize, |i| 2 * i, |a, b| a + b),
    );
    assert_eq!(left, n * (n - 1) / 2);
    assert_eq!(right, n * (n - 1));
}

#[test]
fn budget_of_one_keeps_a_nested_loop_on_its_thread() {
    let pool = pool(4);
    pool.for_each_index(0..4, |_| {
        let me = std::thread::current().id();
        looma::with_max_threads(1, || {
            pool.for_each_index(0..scaled(200, 20), |_| {
                assert_eq!(std::thread::current().id(), me);
            });
        });
    });
}

#[test]
fn nested_calls_respect_the_outer_thread_budget() {
    let pool = pool(4);
    let used = Mutex::new(HashSet::<ThreadId>::new());
    looma::with_max_threads(2, || {
        pool.for_each_index(0..2, |_| {
            pool.for_each_index(0..scaled(32, 8), |_| {
                std::thread::sleep(Duration::from_micros(200));
                used.lock().unwrap().insert(std::thread::current().id());
            });
        });
    });
    assert!(used.into_inner().unwrap().len() <= 2);
}

#[test]
fn nested_call_on_another_pool_runs_on_the_calling_thread() {
    let (outer, inner) = (pool(2), pool(2));
    outer.for_each_index(0..4, |_| {
        let me = std::thread::current().id();
        inner.for_each_index(0..scaled(100, 10), |_| {
            assert_eq!(std::thread::current().id(), me);
        });
    });
}

#[test]
fn panic_in_nested_loop_propagates_and_pool_recovers() {
    let pool = pool(4);
    for round in 0..scaled(20, 3) {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.for_each_index(0..8, |outer| {
                pool.for_each_index(0..64, |inner| {
                    assert!(!(outer == round % 8 && inner == 40), "boom in nested loop");
                });
            });
        }));
        assert!(result.is_err());
        let sum = pool.map_reduce(
            0..10,
            || 0,
            |i| pool.map_reduce(0..10, || 0, |j| i * j, |a, b| a + b),
            |a, b| a + b,
        );
        assert_eq!(sum, 45 * 45);
    }
}

#[test]
fn many_rounds_of_nested_loops() {
    let pool = ThreadPool::builder()
        .num_threads(4)
        .spin_duration(Duration::ZERO)
        .yield_iterations(0)
        .build()
        .unwrap();
    for round in 0..scaled(2000, 10) {
        let outer = 1 + round % 5;
        let inner = 1 + round % 97;
        let sum = pool.map_reduce(
            0..outer,
            || 0usize,
            |_| pool.map_reduce(0..inner, || 0usize, |i| i, |a, b| a + b),
            |a, b| a + b,
        );
        assert_eq!(sum, outer * inner * (inner - 1) / 2);
    }
}
