// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Several threads calling into one pool at the same time, on looma and
//! rayon: `cargo run --release --example contention`.
//!
//! Prints the median wall-clock time of each case in milliseconds. The
//! machine should have at least four free cores.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use looma::ThreadPool;
use rayon::prelude::*;

const THREADS: usize = 4;
const RUNS: usize = 15;

/// A few microseconds of arithmetic that the compiler cannot remove.
fn work(i: usize) -> u64 {
    let mut x = i as u64 | 1;
    for _ in 0..2_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    x
}

fn spin_until(flag: &AtomicBool) {
    while !flag.load(Ordering::Relaxed) {
        std::hint::spin_loop();
    }
}

/// The parts of a pool that the cases need.
trait Pool: Sync {
    fn join(&self, a: impl FnOnce() + Send, b: impl FnOnce() + Send);
    /// Sums `work(i)` over `0..len`.
    fn sum_work(&self, len: usize) -> u64;
    fn sum(&self, data: &[u64]) -> u64;
}

impl Pool for ThreadPool {
    fn join(&self, a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
        self.join(a, b);
    }
    fn sum_work(&self, len: usize) -> u64 {
        self.map_reduce(0..len, || 0, work, u64::wrapping_add)
    }
    fn sum(&self, data: &[u64]) -> u64 {
        self.fold_reduce(
            0..data.len(),
            || 0,
            |acc, piece| acc + data[piece].iter().sum::<u64>(),
            |a, b| a + b,
        )
    }
}

impl Pool for rayon::ThreadPool {
    fn join(&self, a: impl FnOnce() + Send, b: impl FnOnce() + Send) {
        self.join(a, b);
    }
    fn sum_work(&self, len: usize) -> u64 {
        self.install(|| {
            (0..len)
                .into_par_iter()
                .map(work)
                .reduce(|| 0, u64::wrapping_add)
        })
    }
    fn sum(&self, data: &[u64]) -> u64 {
        self.install(|| data.par_iter().sum())
    }
}

/// The median of `RUNS` times returned by `run`, in milliseconds.
fn median(mut run: impl FnMut() -> f64) -> f64 {
    let mut times: Vec<f64> = (0..RUNS).map(|_| run()).collect();
    times.sort_by(f64::total_cmp);
    times[RUNS / 2]
}

fn millis(run: impl FnOnce()) -> f64 {
    let start = Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1e3
}

/// A loop while another thread's `join` keeps two threads of the pool busy.
fn loop_beside_a_join(pool: &impl Pool, len: usize) -> f64 {
    median(|| {
        let done = AtomicBool::new(false);
        let (started, both_started) = mpsc::channel();
        let also_started = started.clone();
        thread::scope(|s| {
            s.spawn(|| {
                pool.join(
                    || {
                        started.send(()).unwrap();
                        spin_until(&done);
                    },
                    || {
                        also_started.send(()).unwrap();
                        spin_until(&done);
                    },
                );
            });
            both_started.recv().unwrap();
            both_started.recv().unwrap();
            let time = millis(|| {
                std::hint::black_box(pool.sum_work(len));
            });
            done.store(true, Ordering::Relaxed);
            time
        })
    })
}

/// `callers` threads that each run `calls` sums of `data`.
fn many_callers(pool: &impl Pool, callers: usize, calls: usize, data: &[u64]) -> f64 {
    median(|| {
        millis(|| {
            thread::scope(|s| {
                for _ in 0..callers {
                    s.spawn(|| {
                        for _ in 0..calls {
                            std::hint::black_box(pool.sum(std::hint::black_box(data)));
                        }
                    });
                }
            });
        })
    })
}

/// Two threads that start one long loop each at the same time.
fn two_long_loops(pool: &impl Pool, len: usize) -> f64 {
    median(|| {
        millis(|| {
            thread::scope(|s| {
                for _ in 0..2 {
                    s.spawn(|| std::hint::black_box(pool.sum_work(len)));
                }
            });
        })
    })
}

/// Median time of a short loop while another thread runs long ones.
fn short_beside_long(pool: &impl Pool, short: usize, long: usize) -> f64 {
    let done = AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                std::hint::black_box(pool.sum_work(long));
            }
        });
        let mut times: Vec<f64> = (0..400)
            .map(|_| {
                millis(|| {
                    std::hint::black_box(pool.sum_work(short));
                })
            })
            .collect();
        times.sort_by(f64::total_cmp);
        done.store(true, Ordering::Relaxed);
        times[times.len() / 2]
    })
}

fn report(name: &str, looma: f64, rayon: f64) {
    println!("| {name} | {looma:.2} | {rayon:.2} |");
}

fn main() {
    let looma = ThreadPool::builder().num_threads(THREADS).build().unwrap();
    let rayon = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap();
    let len = 10_000;
    let sequential = median(|| {
        millis(|| {
            std::hint::black_box((0..len).map(work).fold(0, u64::wrapping_add));
        })
    });
    println!("The long loop takes {sequential:.2} ms on one thread.\n");
    println!("| case | looma | rayon |\n|---|---|---|");
    report(
        "long loop beside a two-thread join",
        loop_beside_a_join(&looma, len),
        loop_beside_a_join(&rayon, len),
    );
    report(
        "two long loops at once",
        two_long_loops(&looma, len),
        two_long_loops(&rayon, len),
    );
    for (items, calls) in [(1_000, 500), (100_000, 500)] {
        let data: Vec<u64> = (0..items).collect();
        for callers in [2, 4] {
            report(
                &format!("{callers} callers, {calls} sums of {items} each"),
                many_callers(&looma, callers, calls, &data),
                many_callers(&rayon, callers, calls, &data),
            );
        }
    }
    report(
        "100-item loop beside long loops",
        short_beside_long(&looma, 100, len),
        short_beside_long(&rayon, 100, len),
    );
}
