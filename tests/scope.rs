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

/// Regression test for a deadlock: a thread running a task stole a helper
/// lane while waiting in the task's nested `join`, another thread stole
/// half of that lane and slept until the scope finished, and the task
/// waited for that half. It hung in about one run in five of
/// `tasks_can_use_parallel_calls` on a 14-core Linux VM.
#[test]
fn tasks_with_parallel_calls_never_wait_on_sleeping_helpers() {
    // Miri is far too slow for the full count, and reports a deadlock by
    // itself as long as no watchdog thread keeps the program alive.
    let (pools, rounds): (&[usize], usize) = if cfg!(miri) {
        (&[4], 2)
    } else {
        (&[3, 4, 8], 100)
    };
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watchdog = (!cfg!(miri)).then(|| {
        let done = std::sync::Arc::clone(&done);
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            while !done.load(Ordering::Relaxed) {
                if start.elapsed() > std::time::Duration::from_secs(60) {
                    eprintln!("scope deadlocked: tasks wait on sleeping helpers");
                    std::process::abort();
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        })
    });
    for &threads in pools {
        let pool = pool(threads);
        for _ in 0..rounds {
            let total = AtomicUsize::new(0);
            pool.scope(|s| {
                for k in 1..=4 {
                    let total = &total;
                    s.spawn(move |_| {
                        let sum = looma::map_reduce(0..1000, || 0, |i| i * k, |a, b| a + b);
                        total.fetch_add(sum, Ordering::Relaxed);
                    });
                }
            });
            assert_eq!(total.load(Ordering::Relaxed), 499_500 * 10);
        }
    }
    done.store(true, Ordering::Relaxed);
    if let Some(watchdog) = watchdog {
        watchdog.join().unwrap();
    }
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
