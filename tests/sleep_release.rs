// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Workers that fall asleep before a round ends are counted out of it by
//! the submitter instead of being woken. These tests make that happen as
//! often as possible (no spinning, uneven work) and check that results stay
//! right, that the next round still gets every thread, and that a pool
//! dropped right after such a round shuts down.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use looma::ThreadPool;

fn sleepy_pool(threads: usize) -> ThreadPool {
    ThreadPool::builder()
        .num_threads(threads)
        .spin_duration(Duration::ZERO)
        .yield_iterations(0)
        .build()
        .unwrap()
}

fn rounds(n: usize) -> usize {
    if cfg!(miri) { 3 } else { n }
}

fn busy(micros: u64) -> u64 {
    let start = std::time::Instant::now();
    let mut x = 0u64;
    while start.elapsed() < Duration::from_micros(micros) {
        x = x.wrapping_add(1);
        std::hint::spin_loop();
    }
    x
}

fn fib(n: u32) -> u64 {
    if n < 2 {
        u64::from(n)
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

fn fib_join(pool: &ThreadPool, n: u32) -> u64 {
    if n < 12 {
        return fib(n);
    }
    let (a, b) = pool.join(|| fib_join(pool, n - 1), || fib_join(pool, n - 2));
    a + b
}

#[test]
fn uneven_joins_with_sleeping_helpers() {
    for threads in [2, 3, 4, 8] {
        let pool = sleepy_pool(threads);
        for round in 0..rounds(300) {
            // Either side may finish last, so either the submitter or a
            // worker is the last to arrive.
            let (short, long) = if round % 2 == 0 { (0, 200) } else { (200, 0) };
            let (a, b) = pool.join(|| (busy(short), 1), || (busy(long), 2));
            assert_eq!((a.1, b.1), (1, 2));
        }
    }
}

#[test]
fn rounds_after_released_rounds_use_every_thread() {
    let threads = 4;
    let pool = sleepy_pool(threads);
    for _ in 0..rounds(200) {
        pool.join(|| busy(150), || busy(10));
        // Every participant must take part in this broadcast, including
        // the workers released from the join above.
        let seen = AtomicUsize::new(0);
        pool.broadcast(|_| {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), threads);
    }
}

#[test]
fn nested_joins_and_skewed_loops_stay_correct() {
    let pool = sleepy_pool(4);
    for round in 0..rounds(100) {
        assert_eq!(fib_join(&pool, 20), fib(20));
        let total = pool.map_reduce(
            0..64,
            || 0u64,
            |i| {
                if i == round % 64 {
                    busy(300);
                }
                i as u64
            },
            |a, b| a + b,
        );
        assert_eq!(total, 63 * 64 / 2);
    }
}

#[test]
fn pool_drops_right_after_a_released_round() {
    for round in 0..rounds(200) {
        let pool = sleepy_pool(4);
        let (short, long) = if round % 2 == 0 { (0, 100) } else { (100, 0) };
        pool.join(|| busy(short), || busy(long));
        drop(pool);
    }
}

/// Runs `f` on another thread and fails if it does not return in time,
/// instead of hanging the test run.
fn within(limit: Duration, f: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = done.send(());
    });
    assert!(
        finished.recv_timeout(limit).is_ok(),
        "deadlock: still running after {limit:?}"
    );
}

/// Many short rounds back to back. A worker released from one round may
/// wake only after the next has started; it must then take part in it, not
/// sleep through it (which would hang the next round).
#[test]
fn back_to_back_short_rounds_never_hang() {
    if cfg!(miri) {
        return;
    }
    for spin in [
        Duration::ZERO,
        Duration::from_micros(5),
        Duration::from_micros(20),
    ] {
        for threads in [2, 4, 8] {
            within(Duration::from_secs(60), move || {
                let pool = ThreadPool::builder()
                    .num_threads(threads)
                    .spin_duration(spin)
                    .build()
                    .unwrap();
                let data: Vec<u64> = (0..1000).collect();
                for round in 0..20_000u64 {
                    let sum = pool.fold_reduce(
                        0..data.len(),
                        || 0u64,
                        |acc, piece| acc + data[piece].iter().sum::<u64>(),
                        |a, b| a + b,
                    );
                    assert_eq!(sum, 999 * 1000 / 2);
                    if round % 16 == 0 {
                        let (a, b) = pool.join(|| busy(round % 40), || busy(0));
                        let _ = (a, b);
                    }
                }
            });
        }
    }
}
