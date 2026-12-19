// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Calls that run their closures on the calling thread, without starting a
//! round, still make their pool the current one: free functions called
//! inside those closures must not fall through to the global pool.
//!
//! Pools are told apart by their thread count. The global pool gets a count
//! no other pool here uses.

use std::sync::{Barrier, Once, mpsc};
use std::thread;

use looma::ThreadPool;

const GLOBAL_THREADS: usize = 5;

fn init_global() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        looma::ThreadPoolBuilder::new()
            .num_threads(GLOBAL_THREADS)
            .build_global()
            .expect("the global pool is built only here");
    });
}

fn pool(threads: usize) -> ThreadPool {
    init_global();
    ThreadPool::builder().num_threads(threads).build().unwrap()
}

/// Runs `f` while another thread holds a round on `pool`, so calls made
/// from this thread find the pool busy.
fn while_busy<R: Send>(pool: &ThreadPool, f: impl FnOnce() -> R + Send) -> R {
    let (started_tx, started_rx) = mpsc::channel();
    let release = Barrier::new(2);
    thread::scope(|s| {
        s.spawn(|| {
            pool.join(
                || {
                    started_tx.send(()).unwrap();
                    release.wait();
                },
                || {},
            );
        });
        started_rx.recv().unwrap();
        let result = f();
        release.wait();
        result
    })
}

#[test]
fn join_on_single_thread_pool_installs_it() {
    let pool = pool(1);
    let (a, b) = pool.join(looma::current_num_threads, looma::current_num_threads);
    assert_eq!((a, b), (1, 1));
}

#[test]
fn free_functions_inside_single_thread_join_use_the_pool() {
    let pool = pool(1);
    let ((a, b), sum) = pool.join(
        || looma::join(looma::current_num_threads, looma::current_num_threads),
        || looma::map_reduce(0..100, || 0, |_| looma::current_num_threads(), |x, y| x + y),
    );
    assert_eq!((a, b, sum), (1, 1, 100));
}

#[test]
fn join_on_busy_pool_installs_it() {
    let pool = pool(2);
    let (a, b) = while_busy(&pool, || {
        pool.join(looma::current_num_threads, looma::current_num_threads)
    });
    assert_eq!((a, b), (2, 2));
}

#[test]
fn scope_on_busy_pool_installs_it() {
    let pool = pool(2);
    let threads = while_busy(&pool, || pool.scope(|_| looma::current_num_threads()));
    assert_eq!(threads, 2);
}

#[test]
fn join_under_budget_of_one_installs_it() {
    let pool = pool(3);
    let (a, b) = looma::with_max_threads(1, || {
        pool.join(looma::current_num_threads, looma::current_num_threads)
    });
    assert_eq!((a, b), (3, 3));
}

#[test]
fn map_reduce_on_single_thread_pool_installs_it() {
    let pool = pool(1);
    let sum = pool.map_reduce(0..100, || 0, |_| looma::current_num_threads(), |x, y| x + y);
    assert_eq!(sum, 100);
}

#[test]
fn map_reduce_on_busy_pool_installs_it() {
    let pool = pool(2);
    let sum = while_busy(&pool, || {
        pool.map_reduce(0..100, || 0, |_| looma::current_num_threads(), |x, y| x + y)
    });
    assert_eq!(sum, 200);
}

#[test]
fn broadcast_on_single_thread_pool_installs_it() {
    let pool = pool(1);
    pool.broadcast(|_| assert_eq!(looma::current_num_threads(), 1));
}

#[test]
fn inner_pool_join_from_outer_pool_installs_inner() {
    let outer = pool(2);
    let inner = pool(3);
    let (a, b) = outer.join(
        || inner.join(looma::current_num_threads, looma::current_num_threads),
        || {},
    );
    assert_eq!(a, (3, 3));
    let () = b;
}
