// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Calls from a second thread while the pool runs another call: idle workers
//! help with them, and the first caller never waits for that help.
//!
//! Most of these tests make threads wait for one another inside parallel
//! closures, so they would hang, not just run slowly, if a call did not get
//! the threads it should or waited for something it should not.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use looma::ThreadPool;
use looma::prelude::*;

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

/// A pool whose threads fall asleep as soon as they have nothing to do.
fn sleepy_pool(threads: usize) -> ThreadPool {
    ThreadPool::builder()
        .num_threads(threads)
        .spin_duration(Duration::ZERO)
        .yield_iterations(0)
        .build()
        .unwrap()
}

fn rounds(n: usize) -> usize {
    if cfg!(miri) { 2 } else { n }
}

fn wait_for(flag: &AtomicBool) {
    while !flag.load(Ordering::Acquire) {
        thread::yield_now();
    }
}

/// Runs `f` while a `join` from another thread occupies two threads of
/// `pool`: that thread and one worker.
fn beside_a_join<R: Send>(pool: &ThreadPool, f: impl FnOnce() -> R + Send) -> R {
    let done = AtomicBool::new(false);
    let started = Barrier::new(3);
    thread::scope(|s| {
        s.spawn(|| {
            let hold = || {
                started.wait();
                wait_for(&done);
            };
            pool.join(hold, hold);
        });
        started.wait();
        let result = f();
        done.store(true, Ordering::Release);
        result
    })
}

/// Occupies every worker of `pool` with a guest's loop, runs `f`, and only
/// then lets the loop finish.
fn while_workers_help_a_guest<R: Send>(pool: &ThreadPool, f: impl FnOnce() -> R + Send) -> R {
    let threads = pool.num_threads();
    let release = AtomicBool::new(false);
    let all_running = Barrier::new(threads + 1);
    let (first_started, wait_first) = mpsc::channel();
    let first_may_end = AtomicBool::new(false);
    thread::scope(|s| {
        // Another call, only so that the guest finds the pool busy.
        s.spawn(|| {
            looma::with_max_threads(2, || {
                pool.join(
                    || {
                        first_started.send(()).unwrap();
                        wait_for(&first_may_end);
                    },
                    || {},
                );
            });
        });
        wait_first.recv().unwrap();
        s.spawn(|| {
            // The guest itself and every worker hold one item each.
            pool.for_each_index(0..threads, |_| {
                all_running.wait();
                wait_for(&release);
            });
        });
        all_running.wait();
        first_may_end.store(true, Ordering::Release);
        let result = f();
        release.store(true, Ordering::Release);
        result
    })
}

#[test]
fn idle_workers_run_a_second_callers_loop() {
    for pool in [pool(4), sleepy_pool(4)] {
        for _ in 0..rounds(50) {
            beside_a_join(&pool, || {
                // Only passes once three threads run an item each.
                let together = Barrier::new(3);
                pool.for_each_index(0..3, |_| {
                    together.wait();
                });
                pool.install(|| {
                    [0, 1, 2].par_iter().for_each(|_| {
                        together.wait();
                    });
                });
            });
        }
    }
}

#[test]
fn idle_workers_run_a_second_callers_join() {
    for pool in [pool(4), sleepy_pool(4)] {
        for _ in 0..rounds(50) {
            let (a, (b, c)) = beside_a_join(&pool, || {
                let together = Barrier::new(3);
                let meet = |value| {
                    together.wait();
                    value
                };
                pool.join(|| meet(1), || looma::join(|| meet(2), || meet(3)))
            });
            assert_eq!((a, b, c), (1, 2, 3));
        }
    }
}

#[test]
fn idle_workers_run_a_second_callers_scope() {
    for _ in 0..rounds(50) {
        let pool = pool(4);
        beside_a_join(&pool, || {
            let together = Barrier::new(3);
            let ran = AtomicUsize::new(0);
            pool.scope(|s| {
                for _ in 0..3 {
                    s.spawn(|s| {
                        together.wait();
                        ran.fetch_add(1, Ordering::Relaxed);
                        // Tasks spawned later find helpers as well.
                        s.spawn(|_| {
                            together.wait();
                            ran.fetch_add(1, Ordering::Relaxed);
                        });
                    });
                }
            });
            assert_eq!(ran.into_inner(), 6);
        });
    }
}

#[test]
fn idle_workers_run_a_second_callers_bridge() {
    for pool in [pool(4), sleepy_pool(4)] {
        for _ in 0..rounds(50) {
            beside_a_join(&pool, || {
                let together = Barrier::new(3);
                pool.install(|| {
                    (0..3).par_bridge().for_each(|_| {
                        together.wait();
                    });
                });
            });
        }
    }
}

/// `next` runs with the bridge locked and waits for other threads, which
/// must not wait for the lock in turn.
#[test]
fn a_second_callers_bridge_may_run_in_parallel_inside() {
    // Uneven pauses, so that threads run out of work and steal.
    let pause = |i: usize| thread::sleep(Duration::from_micros(i as u64 % 3 * 20));
    for pool in [pool(4), sleepy_pool(4)] {
        for _ in 0..rounds(50) {
            let one_bridge = || {
                (0..12usize)
                    .inspect(|_| (0..6usize).into_par_iter().for_each(pause))
                    .par_bridge()
                    .map(|x| {
                        (0..6usize).into_par_iter().for_each(pause);
                        x
                    })
                    .sum::<usize>()
            };
            // Several at once, so that a thread waiting in one steals others.
            let sum: usize = beside_a_join(&pool, || {
                pool.install(|| (0..3usize).into_par_iter().map(|_| one_bridge()).sum())
            });
            assert_eq!(sum, 3 * 66);
        }
    }
}

#[test]
fn a_call_returns_while_its_workers_still_help_a_guest() {
    for pool in [pool(4), sleepy_pool(4)] {
        for _ in 0..rounds(50) {
            // Returning from here already shows it for the first call.
            while_workers_help_a_guest(&pool, || {
                // The pool has a free seat for a round, but no free worker.
                for n in [1, 7, 1000] {
                    let sum = pool.map_reduce(0..n, || 0, |i| i, |a, b| a + b);
                    assert_eq!(sum, n * (n - 1) / 2);
                    assert_eq!(pool.join(|| 1, || 2), (1, 2));
                }
                let sum = looma::with_max_threads(2, || {
                    pool.map_reduce(0..100, || 0, |i| i, |a, b| a + b)
                });
                assert_eq!(sum, 4950);
            });
            // Everyone is back for the next one.
            let seen = AtomicUsize::new(0);
            pool.broadcast(|_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(seen.into_inner(), 4);
        }
    }
}

#[test]
fn a_broadcast_waits_for_workers_that_help_a_guest() {
    for pool in [pool(3), sleepy_pool(3)] {
        for _ in 0..rounds(50) {
            let seen = Mutex::new(HashSet::new());
            thread::scope(|s| {
                while_workers_help_a_guest(&pool, || {
                    let started = Barrier::new(2);
                    let (pool, seen) = (&pool, &seen);
                    let started = std::sync::Arc::new(started);
                    let starting = std::sync::Arc::clone(&started);
                    s.spawn(move || {
                        starting.wait();
                        pool.broadcast(|ctx| {
                            assert!(seen.lock().unwrap().insert(ctx.index()));
                        });
                    });
                    started.wait();
                });
            });
            assert_eq!(seen.into_inner().unwrap(), HashSet::from([0, 1, 2]));
        }
    }
}

#[test]
fn a_guest_keeps_its_thread_budget() {
    let pool = pool(6);
    for _ in 0..rounds(20) {
        beside_a_join(&pool, || {
            for budget in [1, 2, 3] {
                let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
                looma::with_max_threads(budget, || {
                    pool.for_each_index(0..64, |_| {
                        most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    });
                });
                assert!(most.into_inner() <= budget);
            }
        });
    }
}

#[test]
fn a_guests_panic_reaches_the_guest_only() {
    let pool = pool(4);
    for _ in 0..rounds(20) {
        beside_a_join(&pool, || {
            // Thrown on a worker: the guest runs the front of the range.
            let together = Barrier::new(3);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.for_each_index(0..3, |i| {
                    together.wait();
                    assert!(i != 2, "guest item failed");
                });
            }));
            let payload = result.unwrap_err();
            assert_eq!(*payload.downcast::<&str>().unwrap(), "guest item failed");
            // The guest's place is free again and works.
            assert_eq!(pool.join(|| 1, || 2), (1, 2));
        });
        assert_eq!(pool.map_reduce(0..10, || 0, |i| i, |a, b| a + b), 45);
    }
}

#[test]
fn a_guests_closures_run_with_its_pool_installed() {
    let pool = pool(5);
    beside_a_join(&pool, || {
        let together = Barrier::new(4);
        pool.for_each_index(0..4, |_| {
            together.wait();
            assert_eq!(looma::current_num_threads(), 5);
            // A nested broadcast runs on the current thread only.
            pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 1));
        });
    });
    // The caller's own thread is not marked any more.
    assert_eq!(
        looma::ThreadPool::builder()
            .num_threads(2)
            .build()
            .unwrap()
            .install(looma::current_num_threads),
        2
    );
}

/// More callers than the pool has places for, with every kind of call.
#[test]
fn many_callers_get_correct_results() {
    let callers = if cfg!(miri) { 4 } else { 40 };
    for pool in [pool(2), pool(4), sleepy_pool(3)] {
        thread::scope(|s| {
            for caller in 0..callers {
                let pool = &pool;
                s.spawn(move || {
                    for round in 0..rounds(40) {
                        let n = [3, 100, 20_000][(caller + round) % if cfg!(miri) { 2 } else { 3 }];
                        let expected = n * (n - 1) / 2;
                        assert_eq!(pool.map_reduce(0..n, || 0, |i| i, |a, b| a + b), expected);
                        assert_eq!(
                            pool.map_reduce_deterministic(0..n, 16, || 0, |i| i, |a, b| a + b),
                            expected
                        );
                        if round % 4 == 0 {
                            let total = AtomicUsize::new(0);
                            pool.scope(|s| {
                                for part in 0..4 {
                                    let total = &total;
                                    s.spawn(move |_| {
                                        let sum =
                                            pool.map_reduce(0..n, || 0, |i| i * part, |a, b| a + b);
                                        total.fetch_add(sum, Ordering::Relaxed);
                                    });
                                }
                            });
                            assert_eq!(total.into_inner(), expected * 6);
                        }
                        if round % 8 == 0 {
                            let seen = AtomicUsize::new(0);
                            pool.broadcast(|_| {
                                seen.fetch_add(1, Ordering::Relaxed);
                            });
                            assert_eq!(seen.into_inner(), pool.num_threads());
                        }
                    }
                });
            }
        });
    }
}

/// Short calls from several threads on pools that keep falling asleep: the
/// case where a lost wake-up would hang a caller.
#[test]
fn short_calls_from_several_threads_never_hang() {
    for spin in [0, 5, 20] {
        for threads in [2, 3, 4] {
            let pool = ThreadPool::builder()
                .num_threads(threads)
                .spin_duration(Duration::from_micros(spin))
                .yield_iterations(0)
                .build()
                .unwrap();
            thread::scope(|s| {
                for caller in 0..3 {
                    let pool = &pool;
                    s.spawn(move || {
                        for round in 0..rounds(3_000) {
                            if (round + caller) % 3 == 0 {
                                let (a, b) = pool.join(|| round, || caller);
                                assert_eq!((a, b), (round, caller));
                            } else {
                                // Few items, so a guest offers them at once.
                                let sum = pool.map_reduce(0..8, || 0, |i| i, |a, b| a + b);
                                assert_eq!(sum, 28);
                            }
                        }
                    });
                }
            });
            // Shuts down right after the last call.
            drop(pool);
        }
    }
}
