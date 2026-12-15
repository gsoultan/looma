// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Deterministic reductions, per-call thread budgets and live stats, alone
//! and combined.

use std::collections::HashSet;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::thread::{self, ThreadId};
use std::time::Duration;

use looma::{ThreadPool, with_max_threads};

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

fn size(n: usize) -> usize {
    if cfg!(miri) { n.min(300) } else { n }
}

/// Values whose float sum depends heavily on association order.
// Small, bounded test indices: the casts are exact.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn values() -> Vec<f32> {
    (0..size(200_000))
        .map(|i| {
            let x = (i as f32 * 0.618_034).sin();
            x * 10f32.powi((i % 7) as i32 - 3)
        })
        .collect()
}

fn det_sum(pool: &ThreadPool, values: &[f32], chunk: usize) -> u32 {
    pool.map_reduce_deterministic(
        0..values.len(),
        chunk,
        || 0.0f32,
        |i| values[i],
        |a, b| a + b,
    )
    .to_bits()
}

#[test]
fn deterministic_sum_is_bit_identical_across_thread_counts_and_runs() {
    let values = values();
    let reference = det_sum(&pool(1), &values, 1024);
    for threads in [2, 3, 4, 8] {
        let pool = pool(threads);
        for _ in 0..if cfg!(miri) { 1 } else { 20 } {
            assert_eq!(
                det_sum(&pool, &values, 1024),
                reference,
                "threads={threads}"
            );
        }
    }
}

#[test]
fn deterministic_sum_is_identical_under_budgets_and_nesting() {
    let values = values();
    let pool = pool(4);
    let reference = det_sum(&pool, &values, 512);
    for budget in [1, 2, 3, 4] {
        assert_eq!(
            with_max_threads(budget, || det_sum(&pool, &values, 512)),
            reference
        );
    }
    // Called from inside a parallel loop (nested), still identical.
    let nested = Mutex::new(Vec::new());
    pool.for_each_index(0..4, |_| {
        nested.lock().unwrap().push(det_sum(&pool, &values, 512));
    });
    assert!(
        nested
            .into_inner()
            .unwrap()
            .iter()
            .all(|&bits| bits == reference)
    );
}

#[test]
fn deterministic_reduce_preserves_order_for_non_commutative_ops() {
    let pool = pool(4);
    let len = size(5_000);
    let ordered = pool.fold_reduce_deterministic(
        0..len,
        64,
        Vec::new,
        |mut acc, piece| {
            acc.extend(piece);
            acc
        },
        |mut left, mut right| {
            left.append(&mut right);
            left
        },
    );
    assert_eq!(ordered, (0..len).collect::<Vec<_>>());
}

#[test]
fn deterministic_edge_cases() {
    let pool = pool(4);
    assert_eq!(
        pool.map_reduce_deterministic(0..0, 8, || 7, |_| 1, |a, b| a + b),
        7
    );
    assert_eq!(
        pool.map_reduce_deterministic(3..4, 8, || 0, |i| i, |a, b| a + b),
        3
    );
    // Chunk length 0 is treated as 1.
    assert_eq!(
        pool.map_reduce_deterministic(0..100, 0, || 0, |i| i, |a, b| a + b),
        4950
    );
    // Chunk longer than the range.
    assert_eq!(
        pool.map_reduce_deterministic(0..100, 1000, || 0, |i| i, |a, b| a + b),
        4950
    );
    assert_eq!(
        looma::map_reduce_deterministic(0..10, 3, || 0, |i| i, |a, b| a + b),
        45
    );
}

fn threads_used(pool: &ThreadPool, run: impl FnOnce(&Mutex<HashSet<ThreadId>>)) -> usize {
    let used = Mutex::new(HashSet::new());
    let _ = pool;
    run(&used);
    used.into_inner().unwrap().len()
}

fn note(used: &Mutex<HashSet<ThreadId>>) {
    used.lock().unwrap().insert(thread::current().id());
    if !cfg!(miri) {
        thread::sleep(Duration::from_micros(200));
    }
}

fn tree(pool: &ThreadPool, depth: u32, used: &Mutex<HashSet<ThreadId>>) {
    if depth == 0 {
        note(used);
        return;
    }
    pool.join(
        || tree(pool, depth - 1, used),
        || tree(pool, depth - 1, used),
    );
}

#[test]
fn budget_limits_loops_broadcasts_and_joins() {
    let pool = pool(4);
    for budget in 1..=4 {
        with_max_threads(budget, || {
            let loop_threads = threads_used(&pool, |used| {
                pool.for_each_index(0..size(200), |_| note(used));
            });
            assert!(
                loop_threads <= budget,
                "loop used {loop_threads} > {budget}"
            );

            pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), budget));

            let join_threads = threads_used(&pool, |used| tree(&pool, 6, used));
            assert!(
                join_threads <= budget,
                "joins used {join_threads} > {budget}"
            );
        });
    }
}

#[test]
fn budget_is_scoped_nests_and_survives_panics() {
    let pool = pool(4);
    with_max_threads(3, || {
        with_max_threads(1, || {
            pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 1));
        });
        pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 3));
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            with_max_threads(2, || panic!("inside budget"));
        }));
        assert!(result.is_err());
        pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 3));
    });
    pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 4));
    // Zero means one; budgets above the pool size are capped.
    with_max_threads(0, || {
        pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 1));
    });
    with_max_threads(64, || {
        pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 4));
    });
}

#[test]
fn budget_results_stay_correct() {
    let pool = pool(4);
    let len = size(100_000);
    for budget in 1..=4 {
        let sum = with_max_threads(budget, || {
            pool.map_reduce(0..len, || 0, |i| i, |a, b| a + b)
        });
        assert_eq!(sum, len * (len - 1) / 2);
        let mut data = vec![1u32; len];
        with_max_threads(budget, || pool.for_each_mut(&mut data, |x| *x += 1));
        assert!(data.iter().all(|&x| x == 2));
    }
}

#[cfg(feature = "stats")]
mod stats {
    use super::*;

    #[test]
    fn counts_items_rounds_and_steals() {
        let pool = pool(4);
        pool.reset_stats();
        let len = size(100_000);
        pool.for_each_index(0..len, |_| {});
        let total = pool.total_stats();
        assert_eq!(total.items, len as u64);
        assert!(total.rounds >= 1);

        pool.reset_stats();
        assert_eq!(pool.total_stats(), looma::WorkerStats::default());

        let used = Mutex::new(HashSet::new());
        tree(&pool, if cfg!(miri) { 3 } else { 6 }, &used);
        if !cfg!(miri) {
            assert!(pool.total_stats().job_steals > 0);
        }
        assert!(pool.worker_stats(4).is_none());
        assert!(pool.worker_stats(0).is_some());
    }

    #[test]
    fn workers_outside_the_budget_do_no_work() {
        let pool = pool(4);
        pool.reset_stats();
        with_max_threads(2, || {
            pool.for_each_index(0..size(10_000), |_| {});
            pool.map_reduce_deterministic(0..size(10_000), 128, || 0, |i| i, |a, b| a + b);
        });
        for index in 2..4 {
            let stats = pool.worker_stats(index).unwrap();
            assert_eq!(stats.items, 0);
            assert_eq!(stats.rounds, 0);
            assert_eq!(stats.job_steals, 0);
        }
        assert_eq!(pool.total_stats().items, size(10_000) as u64);
    }
}

#[cfg(all(feature = "affinity", target_os = "linux", not(miri)))]
mod affinity {
    use looma::ThreadPool;
    use std::sync::Mutex;

    /// The cores the calling thread may run on, as the kernel reports them.
    fn allowed_cores() -> String {
        let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .unwrap()
            .trim()
            .to_owned()
    }

    #[test]
    fn pin_to_cores_confines_workers_and_sets_the_default_size() {
        let pool = ThreadPool::builder().pin_to_cores([0, 1]).build().unwrap();
        assert_eq!(pool.num_threads(), 2);

        // More threads than cores wrap around the list.
        let pool = ThreadPool::builder()
            .num_threads(4)
            .pin_to_cores([1])
            .build()
            .unwrap();
        assert_eq!(pool.num_threads(), 4);
        let seen = Mutex::new(Vec::new());
        pool.broadcast(|ctx| {
            // Participant 0 is the caller, which is never pinned.
            if ctx.index() != 0 {
                seen.lock().unwrap().push(allowed_cores());
            }
        });
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen.iter().all(|cores| cores == "1"), "{seen:?}");
    }

    #[test]
    fn an_empty_core_list_leaves_workers_unpinned() {
        let unpinned = allowed_cores();
        let pool = ThreadPool::builder()
            .num_threads(2)
            .pin_to_cores([])
            .build()
            .unwrap();
        let seen = Mutex::new(Vec::new());
        pool.broadcast(|ctx| {
            if ctx.index() != 0 {
                seen.lock().unwrap().push(allowed_cores());
            }
        });
        assert_eq!(seen.into_inner().unwrap(), [unpinned]);
    }
}
