// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Recursive `join` trees: correctness, panics and deque overflow.

use std::collections::HashSet;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::ThreadId;

use spindle::ThreadPool;

fn scaled(n: u32, miri: u32) -> u32 {
    if cfg!(miri) { miri } else { n }
}

fn fib_seq(n: u32) -> u64 {
    if n < 2 {
        u64::from(n)
    } else {
        fib_seq(n - 1) + fib_seq(n - 2)
    }
}

fn fib(pool: &ThreadPool, n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = pool.join(|| fib(pool, n - 1), || fib(pool, n - 2));
    a + b
}

fn walk(pool: &ThreadPool, depth: u32, used: &Mutex<HashSet<ThreadId>>) {
    if depth == 0 {
        // Blocking leaves give idle threads time to steal even on a slow,
        // shared CI machine; computed leaves can be folded away entirely.
        std::thread::sleep(std::time::Duration::from_millis(1));
        used.lock().unwrap().insert(std::thread::current().id());
        return;
    }
    pool.join(
        || walk(pool, depth - 1, used),
        || walk(pool, depth - 1, used),
    );
}

fn chain(pool: &ThreadPool, depth: u32) -> u32 {
    if depth == 0 {
        return 0;
    }
    let (a, b) = pool.join(|| chain(pool, depth - 1), || 1);
    a + b
}

#[test]
fn recursive_join_computes_correct_results() {
    for threads in [1, 2, 3, 4, 8] {
        let pool = ThreadPool::builder().num_threads(threads).build().unwrap();
        let n = scaled(22, 8);
        assert_eq!(fib(&pool, n), fib_seq(n), "threads={threads}");
    }
}

#[test]
fn recursive_join_actually_uses_several_threads() {
    if cfg!(miri) {
        return;
    }
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let used = Mutex::new(HashSet::new());

    pool.join(|| walk(&pool, 6, &used), || walk(&pool, 6, &used));
    assert!(
        used.lock().unwrap().len() > 2,
        "nested work was never stolen"
    );
}

#[test]
fn nested_join_inside_parallel_loops() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let n = scaled(15, 6);
    let total = pool.map_reduce(0..8, || 0, |_| fib(&pool, n), |a, b| a + b);
    assert_eq!(total, 8 * fib_seq(n));
    let hits = AtomicUsize::new(0);
    pool.for_each_index(0..16, |_| {
        let (a, b) = pool.join(|| fib(&pool, n), || fib(&pool, n));
        assert_eq!(a, b);
        hits.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(hits.into_inner(), 16);
}

#[test]
fn deep_join_chain_overflows_the_deque_gracefully() {
    let pool = ThreadPool::builder()
        .num_threads(2)
        .stack_size(64 << 20)
        .build()
        .unwrap();

    let depth = scaled(3_000, 40);
    // The chain is deeper than the deque, so it needs a big caller stack.
    let result = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn_scoped(scope, || chain(&pool, depth))
            .unwrap()
            .join()
            .unwrap()
    });
    assert_eq!(result, depth);
}

#[test]
fn panic_in_nested_join_propagates_and_pool_recovers() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    for side in 0..2 {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            fn boom(pool: &ThreadPool, depth: u32, side: u32) -> u32 {
                if depth == 0 {
                    return 1;
                }
                let (a, b) = pool.join(
                    || {
                        assert!(!(side == 0 && depth == 3), "left boom");
                        boom(pool, depth - 1, side)
                    },
                    || {
                        assert!(!(side == 1 && depth == 3), "right boom");
                        boom(pool, depth - 1, side)
                    },
                );
                a + b
            }
            pool.join(|| boom(&pool, 8, side), || boom(&pool, 8, side))
        }));
        assert!(result.is_err());
        let n = scaled(16, 6);
        assert_eq!(fib(&pool, n), fib_seq(n));
    }
}

#[test]
fn many_rounds_of_nested_joins() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let rounds = scaled(300, 3);
    let n = scaled(12, 5);
    for _ in 0..rounds {
        assert_eq!(fib(&pool, n), fib_seq(n));
    }
}
