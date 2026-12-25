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

/// More tasks than any deque holds, spawned by a caller that holds a lock
/// every task wants: running one inside `spawn` would be a deadlock.
#[test]
fn spawn_never_runs_the_task_itself() {
    let tasks = if cfg!(miri) { 1_100 } else { 20_000 };
    for threads in [1, 2, 4] {
        let pool = pool(threads);
        let total = Mutex::new(0);
        pool.scope(|s| {
            let held = total.lock().unwrap();
            for i in 0..tasks {
                let total = &total;
                s.spawn(move |_| *total.lock().unwrap() += i);
            }
            drop(held);
        });
        assert_eq!(total.into_inner().unwrap(), tasks * (tasks - 1) / 2);
    }
}

/// The same from inside a task, whose thread then leaves the rest to others.
#[test]
fn a_task_can_spawn_more_tasks_than_a_deque_holds() {
    let children = if cfg!(miri) { 300 } else { 5_000 };
    let pool = pool(4);
    let count = AtomicUsize::new(0);
    pool.scope(|s| {
        for _ in 0..3 {
            let count = &count;
            s.spawn(move |s| {
                for _ in 0..children {
                    s.spawn(move |_| {
                        count.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 3 * children);
}

/// Tasks for an outer scope end up on top of the jobs of the `join`s and
/// loops that are running where they are spawned.
#[test]
fn parallel_calls_can_spawn_on_a_scope_around_them() {
    fn tree<'scope>(s: &looma::Scope<'scope>, depth: u32, count: &'scope AtomicUsize) {
        s.spawn(move |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        if depth > 0 {
            looma::join(|| tree(s, depth - 1, count), || tree(s, depth - 1, count));
        }
    }
    let (depth, rounds) = if cfg!(miri) { (3, 2) } else { (8, 50) };
    for threads in [1, 2, 4] {
        let pool = pool(threads);
        for _ in 0..rounds {
            let count = AtomicUsize::new(0);
            pool.scope(|s| {
                tree(s, depth, &count);
                s.spawn(|s| tree(s, depth, &count));
                looma::for_each_index(0..100, |_| {
                    s.spawn(|_| {
                        count.fetch_add(1, Ordering::Relaxed);
                    });
                });
            });
            let nodes = (1 << (depth + 1)) - 1;
            assert_eq!(count.load(Ordering::Relaxed), 2 * nodes + 100);
        }
    }
}

/// Inner scopes that wait while tasks of the outer one lie around, and
/// tasks that spawn on both.
#[test]
fn scopes_nest_inside_scopes() {
    let rounds = if cfg!(miri) { 1 } else { 100 };
    let pool = pool(4);
    for _ in 0..rounds {
        let (outer, inner) = (AtomicUsize::new(0), AtomicUsize::new(0));
        pool.scope(|s| {
            for _ in 0..8 {
                s.spawn(|s| {
                    let here = AtomicUsize::new(0);
                    looma::scope(|t| {
                        for _ in 0..8 {
                            t.spawn(|_| {
                                here.fetch_add(1, Ordering::Relaxed);
                                s.spawn(|_| {
                                    outer.fetch_add(1, Ordering::Relaxed);
                                });
                            });
                        }
                    });
                    assert_eq!(here.load(Ordering::Relaxed), 8);
                    inner.fetch_add(8, Ordering::Relaxed);
                });
            }
        });
        assert_eq!((outer.into_inner(), inner.into_inner()), (64, 64));
    }
}

/// A thread that is not part of the pool may spawn too, even while the
/// scope's own thread and every worker sleep.
#[test]
fn other_threads_can_spawn() {
    for threads in [1, 3] {
        let pool = pool(threads);
        let count = AtomicUsize::new(0);
        let add = |_: &looma::Scope<'_>| {
            count.fetch_add(1, Ordering::Relaxed);
        };
        pool.scope(|s| {
            s.spawn(|s| {
                std::thread::scope(|other| {
                    other.spawn(|| {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        for _ in 0..10 {
                            s.spawn(add);
                        }
                    });
                });
            });
            std::thread::scope(|other| {
                other.spawn(|| (0..10).for_each(|_| s.spawn(add)));
            });
        });
        assert_eq!(count.load(Ordering::Relaxed), 20);
    }
}

/// Two tasks that wait for each other finish only on two threads.
#[test]
fn a_nested_scope_uses_other_threads() {
    let pool = pool(3);
    pool.scope(|s| {
        s.spawn(|_| {
            let barrier = std::sync::Barrier::new(2);
            looma::scope(|s| {
                s.spawn(|_| {
                    barrier.wait();
                });
                s.spawn(|_| {
                    barrier.wait();
                });
            });
        });
    });
}

#[test]
fn a_budget_of_one_keeps_tasks_on_the_calling_thread() {
    let pool = pool(4);
    let check = || {
        let here = std::thread::current().id();
        looma::with_max_threads(1, || {
            pool.scope(|s| {
                for _ in 0..50 {
                    s.spawn(move |s| {
                        assert_eq!(std::thread::current().id(), here);
                        s.spawn(move |_| assert_eq!(std::thread::current().id(), here));
                    });
                }
            });
        });
    };
    check();
    pool.for_each_index(0..8, |_| check());
}

/// Scopes of callers that share the pool, whose tasks leave tasks behind on
/// workers that must go back to the other caller's rounds.
#[test]
fn a_second_callers_tasks_are_never_lost() {
    let rounds = if cfg!(miri) { 3 } else { 300 };
    let pool = pool(4);
    std::thread::scope(|threads| {
        for _ in 0..3 {
            threads.spawn(|| {
                for _ in 0..rounds {
                    let count = AtomicUsize::new(0);
                    pool.scope(|s| spawn_tree(s, 5, &count));
                    assert_eq!(count.load(Ordering::Relaxed), 63);
                    pool.for_each_index(0..64, |i| {
                        std::hint::black_box(i);
                    });
                }
            });
        }
    });
}

/// Captured values of a task are dropped once, whether it panics or not.
#[test]
fn tasks_drop_what_they_own() {
    let owned = std::sync::Arc::new(());
    let pool = pool(4);
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        pool.scope(|s| {
            for i in 0..50 {
                let owned = std::sync::Arc::clone(&owned);
                s.spawn(move |_| {
                    assert!(i % 10 != 0, "fails");
                    drop(owned);
                });
            }
        });
    }));
    assert!(result.is_err());
    assert_eq!(std::sync::Arc::strong_count(&owned), 1);
}
