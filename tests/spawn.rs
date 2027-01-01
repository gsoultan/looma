// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Background tasks (`spawn`) and `current_thread_index`.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Barrier, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use looma::ThreadPool;
use looma::prelude::*;

/// Long enough for a loaded machine, short enough to report a hang.
const PATIENCE: Duration = Duration::from_secs(if cfg!(miri) { 600 } else { 60 });
const MANY: usize = if cfg!(miri) { 60 } else { 20_000 };

fn pool(threads: usize) -> ThreadPool {
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

fn receive<T>(receiver: &Receiver<T>) -> T {
    receiver.recv_timeout(PATIENCE).expect("a task never ran")
}

#[test]
fn tasks_run_on_pools_of_every_size() {
    for threads in 1..=4 {
        let pool = pool(threads);
        let (sender, receiver) = channel();
        for i in 0..MANY {
            let sender = sender.clone();
            pool.spawn(move || sender.send(i).unwrap());
        }
        let mut seen: Vec<_> = (0..MANY).map(|_| receive(&receiver)).collect();
        seen.sort_unstable();
        assert!(seen.into_iter().eq(0..MANY), "{threads} threads");
    }
}

#[test]
fn a_task_never_runs_on_the_spawning_thread() {
    let pool = pool(1);
    let (sender, receiver) = channel();
    pool.spawn(move || sender.send(thread::current().id()).unwrap());
    assert_ne!(receive(&receiver), thread::current().id());
}

/// As many tasks as the pool has threads run at the same time, while the
/// caller does something else.
#[test]
fn every_thread_of_the_pool_runs_tasks() {
    for threads in 1..=4 {
        let pool = pool(threads);
        for _ in 0..3 {
            let all_here = Arc::new(Barrier::new(threads));
            let (sender, receiver) = channel();
            for _ in 0..threads {
                let (all_here, sender) = (Arc::clone(&all_here), sender.clone());
                pool.spawn(move || {
                    all_here.wait();
                    sender.send(()).unwrap();
                });
            }
            for _ in 0..threads {
                receive(&receiver);
            }
        }
    }
}

#[test]
fn a_thread_of_one_pool_starts_tasks_in_order() {
    let pool = pool(1);
    let (sender, receiver) = channel();
    for i in 0..100 {
        let sender = sender.clone();
        pool.spawn(move || sender.send(i).unwrap());
    }
    assert!((0..100).all(|i| receive(&receiver) == i));
}

#[test]
fn dropping_the_pool_waits_for_tasks_and_what_they_spawn() {
    for threads in 1..=3 {
        let ran = Arc::new(AtomicUsize::new(0));
        let pool = pool(threads);
        for _ in 0..20 {
            let ran = Arc::clone(&ran);
            pool.spawn(move || {
                let again = Arc::clone(&ran);
                // Inside a task, this is the task's pool.
                looma::spawn(move || {
                    again.fetch_add(1, Ordering::Relaxed);
                });
                ran.fetch_add(1, Ordering::Relaxed);
            });
        }
        drop(pool);
        assert_eq!(ran.load(Ordering::Relaxed), 40);
    }
}

#[test]
fn a_task_may_drop_the_last_handle_to_its_pool() {
    for threads in 1..=3 {
        let pool = Arc::new(pool(threads));
        let (sender, receiver) = channel();
        let (own, go) = (Arc::clone(&pool), Arc::new(Barrier::new(2)));
        let wait = Arc::clone(&go);
        let other = sender.clone();
        pool.spawn(move || {
            wait.wait();
            drop(own);
            // The pool still works for the rest of the task.
            let sum: usize = (0..1000usize).into_par_iter().sum();
            sender.send(sum).unwrap();
        });
        pool.spawn(move || other.send(1).unwrap());
        drop(pool);
        go.wait();
        assert_eq!(receive(&receiver) + receive(&receiver), 499_501);
    }
}

/// The handle may move while tasks use the pool.
#[test]
#[allow(clippy::replace_box)] // a new place every time is the point
fn the_pool_may_move_while_tasks_run() {
    let first = pool(3);
    let (sender, receiver) = channel();
    let go = Arc::new(Barrier::new(2));
    let wait = Arc::clone(&go);
    first.spawn(move || {
        wait.wait();
        for _ in 0..50 {
            assert_eq!(looma::current_num_threads(), 3);
            sender
                .send((0..500usize).into_par_iter().sum::<usize>())
                .unwrap();
        }
    });
    let mut boxed = Box::new(first);
    go.wait();
    for _ in 0..50 {
        let moved = *boxed;
        boxed = Box::new(moved);
        boxed.for_each_index(0..100, |_| {});
        assert_eq!(receive(&receiver), 124_750);
    }
}

#[test]
fn parallel_calls_in_a_task_share_the_pool() {
    let pool = Arc::new(pool(4));
    let (sender, receiver) = channel();
    pool.spawn(move || {
        // Both run at once, or this never ends.
        let both = Barrier::new(2);
        looma::join(|| both.wait(), || both.wait());
        let mut doubled: Vec<usize> = (0..MANY).into_par_iter().map(|i| 2 * i).collect();
        doubled.par_sort_unstable_by(|a, b| b.cmp(a));
        let count = AtomicUsize::new(0);
        looma::scope(|s| {
            for _ in 0..10 {
                s.spawn(|_| {
                    count.fetch_add(1, Ordering::Relaxed);
                });
            }
        });
        looma::broadcast(|context| assert_eq!(context.num_participants(), 1));
        sender.send((doubled[0], count.into_inner())).unwrap();
    });
    assert_eq!(receive(&receiver), (2 * (MANY - 1), 10));
}

/// Every worker is stuck in a task, which must not hold up other calls.
#[test]
fn a_parallel_call_never_waits_for_a_task() {
    let pool = pool(3);
    let (stuck, release) = (Arc::new(Barrier::new(4)), Arc::new(Barrier::new(4)));
    for _ in 0..3 {
        let (stuck, release) = (Arc::clone(&stuck), Arc::clone(&release));
        pool.spawn(move || {
            stuck.wait();
            release.wait();
        });
    }
    stuck.wait();
    for _ in 0..10 {
        let sum = pool.install(|| (0..10_000usize).into_par_iter().sum::<usize>());
        assert_eq!(sum, 49_995_000);
        assert_eq!(pool.join(|| 1, || 2), (1, 2));
    }
    release.wait();
}

/// Tasks are spawned from inside a round and while rounds go on.
#[test]
fn tasks_and_parallel_calls_run_side_by_side() {
    let pool = Arc::new(pool(3));
    let ran = Arc::new(AtomicUsize::new(0));
    let rounds = if cfg!(miri) { 5 } else { 300 };
    thread::scope(|threads| {
        for _ in 0..2 {
            threads.spawn(|| {
                for _ in 0..rounds {
                    let sum = AtomicUsize::new(0);
                    pool.for_each_index(0..100, |i| {
                        if i % 10 == 0 {
                            let ran = Arc::clone(&ran);
                            looma::spawn(move || {
                                let n: usize = (0..50usize).into_par_iter().map(|_| 1).sum();
                                ran.fetch_add(n, Ordering::Relaxed);
                            });
                        }
                        sum.fetch_add(i, Ordering::Relaxed);
                    });
                    assert_eq!(sum.into_inner(), 4950);
                }
            });
        }
    });
    drop(pool);
    assert_eq!(ran.load(Ordering::Relaxed), 2 * rounds * 10 * 50);
}

/// The pool is asleep each time.
#[test]
fn a_sleeping_pool_wakes_up_for_a_task() {
    for threads in 1..=3 {
        let pool = pool(threads);
        let (sender, receiver) = channel();
        for _ in 0..if cfg!(miri) { 3 } else { 50 } {
            let sender = sender.clone();
            thread::sleep(Duration::from_millis(1));
            pool.spawn(move || sender.send(()).unwrap());
            receive(&receiver);
        }
    }
}

#[test]
fn the_panic_handler_gets_the_payload_and_the_pool_goes_on() {
    for threads in 1..=2 {
        let (sender, receiver) = channel();
        let panics = sender.clone();
        let pool = ThreadPool::builder()
            .num_threads(threads)
            .panic_handler(move |payload| {
                panics.send(*payload.downcast::<&str>().unwrap()).unwrap();
            })
            .build()
            .unwrap();
        pool.spawn(|| panic!("first"));
        assert_eq!(receive(&receiver), "first");
        pool.spawn(move || sender.send("second").unwrap());
        assert_eq!(receive(&receiver), "second");
    }
}

/// Runs this test again in a process of its own, which must die.
#[test]
#[cfg(not(miri))]
fn a_panic_without_a_handler_aborts() {
    const CHILD: &str = "LOOMA_TEST_ABORT";
    if std::env::var_os(CHILD).is_some() {
        pool(2).spawn(|| panic!("nobody handles this"));
        thread::sleep(PATIENCE);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_panic_without_a_handler_aborts", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("nobody handles this") && message.contains("no panic handler"));
}

#[test]
fn handlers_and_names_cover_the_stand_in() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let (starts, exits) = (Arc::clone(&events), Arc::clone(&events));
    let pool = ThreadPool::builder()
        .num_threads(1)
        .thread_name(|i| format!("mine-{i}"))
        .start_handler(move |i| starts.lock().unwrap().push(format!("start {i}")))
        .exit_handler(move |i| exits.lock().unwrap().push(format!("exit {i}")))
        .build()
        .unwrap();
    assert!(events.lock().unwrap().is_empty());
    let names = Arc::clone(&events);
    pool.spawn(move || {
        let name = thread::current().name().unwrap().to_owned();
        names.lock().unwrap().push(name);
    });
    drop(pool);
    assert_eq!(*events.lock().unwrap(), ["start 0", "mine-0", "exit 0"]);
}

#[test]
fn the_index_is_known_inside_the_pool_only() {
    assert_eq!(looma::current_thread_index(), None);
    for threads in 1..=4 {
        let pool = pool(threads);
        assert_eq!(pool.current_thread_index(), None);
        pool.install(|| {
            assert_eq!(pool.current_thread_index(), Some(0));
            assert_eq!(looma::current_thread_index(), Some(0));
        });
        // One item, which runs without a round, and many.
        for items in [1, 1000] {
            pool.for_each_index(0..items, |_| {
                let index = looma::current_thread_index().unwrap();
                assert!(index < threads);
                assert_eq!(pool.current_thread_index(), Some(index));
            });
        }
        pool.broadcast(|context| {
            assert_eq!(looma::current_thread_index(), Some(context.index()));
        });
        let (sender, receiver) = channel();
        pool.spawn(move || sender.send(looma::current_thread_index()).unwrap());
        assert!(receive(&receiver).unwrap() < threads);
        assert_eq!(looma::current_thread_index(), None);
    }
}

/// With a single caller and no tasks, one index is one thread, also in
/// nested calls.
#[test]
fn a_single_callers_threads_have_different_indices() {
    let pool = pool(4);
    let seen: Mutex<HashSet<(usize, ThreadId)>> = Mutex::default();
    pool.for_each_index(0..64, |_| {
        pool.for_each_index(0..64, |_| {
            let index = pool.current_thread_index().unwrap();
            seen.lock().unwrap().insert((index, thread::current().id()));
        });
    });
    let seen = seen.into_inner().unwrap();
    let indices: HashSet<_> = seen.iter().map(|(index, _)| index).collect();
    let threads: HashSet<_> = seen.iter().map(|(_, thread)| thread).collect();
    assert_eq!((indices.len(), threads.len()), (seen.len(), seen.len()));
}

#[test]
fn another_pools_index_is_not_ours() {
    let (a, b) = (pool(2), pool(2));
    a.install(|| {
        assert_eq!(b.current_thread_index(), None);
        b.install(|| assert_eq!(looma::current_thread_index(), Some(0)));
    });
}

#[test]
fn an_in_place_scope_stays_on_its_thread() {
    for threads in 1..=3 {
        let pool = pool(threads);
        let local = Cell::new(0);
        let (mut a, mut b) = (0, 0);
        let caller = thread::current().id();
        let returned = pool.in_place_scope(|s| {
            s.spawn(|_| a = 1);
            s.spawn(|_| b = 2);
            local.set(5);
            assert_eq!(thread::current().id(), caller);
            &local
        });
        assert_eq!((returned.get(), a, b), (5, 1, 2));
    }
}
