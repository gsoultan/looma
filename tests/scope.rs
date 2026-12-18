// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Scoped tasks: completion, borrowing, nesting and panics.

use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use looma::ThreadPool;

const TASKS: usize = if cfg!(miri) { 40 } else { 2_000 };

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

#[test]
fn every_task_runs_before_scope_returns() {
    for threads in [1, 2, 4] {
        let pool = pool(threads);
        let count = AtomicUsize::new(0);
        let returned = pool.scope(|s| {
            for _ in 0..TASKS {
                s.spawn(|_| {
                    count.fetch_add(1, Ordering::Relaxed);
                });
            }
            "done"
        });
        assert_eq!(returned, "done");
        assert_eq!(count.load(Ordering::Relaxed), TASKS);
    }
}

#[test]
fn tasks_can_write_through_borrows() {
    let mut slots = vec![0usize; 64];
    let pool = pool(4);
    pool.scope(|s| {
        for (i, slot) in slots.iter_mut().enumerate() {
            s.spawn(move |_| *slot = i * i);
        }
    });
    assert!(slots.iter().enumerate().all(|(i, &v)| v == i * i));
}

/// Each task spawns two children down to a depth: a tree of tasks.
fn spawn_tree<'scope>(s: &looma::Scope<'scope>, depth: u32, count: &'scope AtomicUsize) {
    count.fetch_add(1, Ordering::Relaxed);
    if depth > 0 {
        s.spawn(move |s| spawn_tree(s, depth - 1, count));
        s.spawn(move |s| spawn_tree(s, depth - 1, count));
    }
}

#[test]
fn tasks_can_spawn_tasks() {
    let depth = if cfg!(miri) { 4 } else { 11 };
    let count = AtomicUsize::new(0);
    pool(4).scope(|s| spawn_tree(s, depth, &count));
    assert_eq!(count.load(Ordering::Relaxed), (1 << (depth + 1)) - 1);
}

#[test]
fn tasks_can_use_parallel_calls() {
    let pool = pool(4);
    let sums = Mutex::new(Vec::new());
    pool.scope(|s| {
        for k in 1..=4u64 {
            let sums = &sums;
            s.spawn(move |_| {
                let sum = looma::map_reduce(0..1000, || 0u64, |i| i as u64 * k, |a, b| a + b);
                sums.lock().unwrap().push(sum);
            });
        }
    });
    let mut sums = sums.into_inner().unwrap();
    sums.sort_unstable();
    assert_eq!(sums, [499_500, 999_000, 1_498_500, 1_998_000]);
}

#[test]
fn scopes_nest_inside_parallel_calls() {
    let pool = pool(4);
    let count = AtomicUsize::new(0);
    pool.for_each_index(0..8, |_| {
        looma::scope(|s| {
            for _ in 0..10 {
                s.spawn(|_| {
                    count.fetch_add(1, Ordering::Relaxed);
                });
            }
        });
    });
    assert_eq!(count.load(Ordering::Relaxed), 80);
}

#[test]
fn a_panicking_task_is_resumed_after_the_others_finish() {
    let pool = pool(4);
    let count = AtomicUsize::new(0);
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.scope(|s| {
            for i in 0..100 {
                let count = &count;
                s.spawn(move |_| {
                    assert!(i != 37, "task 37 fails");
                    count.fetch_add(1, Ordering::Relaxed);
                });
            }
        });
    }));
    let payload = result.expect_err("the panic should propagate");
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    assert_eq!(message, Some("task 37 fails"));
    assert_eq!(count.load(Ordering::Relaxed), 99);

    // A panic in the scope's own closure waits for its tasks too.
    let count = AtomicUsize::new(0);
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.scope(|s| {
            for _ in 0..10 {
                s.spawn(|_| {
                    count.fetch_add(1, Ordering::Relaxed);
                });
            }
            panic!("body fails");
        })
    }));
    assert!(result.is_err());
    assert_eq!(count.load(Ordering::Relaxed), 10);

    // The pool still works.
    assert_eq!(pool.scope(|_| 5), 5);
}

#[test]
fn concurrent_scopes_on_one_pool() {
    let pool = pool(4);
    let count = AtomicUsize::new(0);
    std::thread::scope(|threads| {
        for _ in 0..4 {
            threads.spawn(|| {
                pool.scope(|s| {
                    for _ in 0..50 {
                        s.spawn(|_| {
                            count.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            });
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 200);
}
