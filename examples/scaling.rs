// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Thread-count scaling report: runs each workload on looma and rayon pools
//! of 1, 2, 4, ... threads up to the machine's parallelism and prints the
//! median time per call and the speedup over one thread.
//!
//! Run with `cargo run --release --example scaling`. Pass thread counts to
//! measure only those, e.g. `-- 1 8 16 32`; set `LOOMA_SCALING_PIN=1` to
//! pin looma's workers.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::hint::black_box;
use std::time::{Duration, Instant};

/// About 100 ns of dependent integer work per item, so loops are
/// compute-bound and the speedup should follow the thread count.
fn spin_work(i: usize) -> u64 {
    let mut x = i as u64 | 1;
    for _ in 0..64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    x
}

fn skewed_work(i: usize) -> u64 {
    // Items near the end cost up to 40x more than items at the start.
    let rounds = 1 + (i * 40) / 20_000;
    (0..rounds).fold(i as u64, |acc, _| black_box(spin_work(acc as usize)))
}

fn fib(n: u32) -> u64 {
    if n < 2 {
        u64::from(n)
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

fn fib_looma(n: u32, cutoff: u32) -> u64 {
    if n <= cutoff {
        return fib(n);
    }
    let (a, b) = looma::join(|| fib_looma(n - 1, cutoff), || fib_looma(n - 2, cutoff));
    a + b
}

fn fib_rayon(n: u32, cutoff: u32) -> u64 {
    if n <= cutoff {
        return fib(n);
    }
    let (a, b) = rayon::join(|| fib_rayon(n - 1, cutoff), || fib_rayon(n - 2, cutoff));
    a + b
}

/// Median wall time of `f`, run until both `min_runs` runs and 300 ms have
/// passed (after a short warm-up).
fn median(min_runs: usize, mut f: impl FnMut()) -> Duration {
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(50) {
        f();
    }
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < min_runs || start.elapsed() < Duration::from_millis(300) {
        let t = Instant::now();
        f();
        times.push(t.elapsed());
        if times.len() >= 100_000 {
            break;
        }
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn fmt(d: Duration) -> String {
    let ns = d.as_nanos() as f64;
    if ns < 1e3 {
        format!("{ns:.0} ns")
    } else if ns < 1e6 {
        format!("{:.1} µs", ns / 1e3)
    } else {
        format!("{:.2} ms", ns / 1e6)
    }
}

struct Pools {
    looma: looma::ThreadPool,
    rayon: rayon::ThreadPool,
}

type Workload = (&'static str, fn(&Pools) -> Duration, fn(&Pools) -> Duration);

#[allow(clippy::too_many_lines)] // one table of closures
fn workloads() -> Vec<Workload> {
    const SMALL: usize = 100_000;
    const BIG: usize = 10_000_000;
    vec![
        (
            "empty round (broadcast)",
            |p| median(1000, || p.looma.broadcast(|_| {})),
            |p| {
                median(1000, || {
                    p.rayon.broadcast(|_| {});
                })
            },
        ),
        (
            "spin work, 100k items",
            |p| {
                median(20, || {
                    black_box(p.looma.fold_reduce(
                        0..SMALL,
                        || 0u64,
                        |acc, r| r.fold(acc, |a, i| a ^ spin_work(i)),
                        |a, b| a ^ b,
                    ));
                })
            },
            |p| {
                use rayon::prelude::*;
                median(20, || {
                    p.rayon.install(|| {
                        black_box(
                            (0..SMALL)
                                .into_par_iter()
                                .fold(|| 0u64, |a, i| a ^ spin_work(i))
                                .reduce(|| 0, |a, b| a ^ b),
                        );
                    });
                })
            },
        ),
        (
            "skewed work, 20k items",
            |p| {
                median(20, || {
                    black_box(
                        p.looma
                            .map_reduce(0..20_000, || 0u64, skewed_work, |a, b| a ^ b),
                    );
                })
            },
            |p| {
                use rayon::prelude::*;
                median(20, || {
                    p.rayon.install(|| {
                        black_box(
                            (0..20_000usize)
                                .into_par_iter()
                                .map(skewed_work)
                                .reduce(|| 0, |a, b| a ^ b),
                        );
                    });
                })
            },
        ),
        (
            "sum 10M u64 (memory-bound)",
            |p| {
                let data: Vec<u64> = (0..BIG as u64).collect();
                median(20, || {
                    black_box(p.looma.fold_reduce(
                        0..data.len(),
                        || 0u64,
                        |acc, r| acc + data[r].iter().sum::<u64>(),
                        |a, b| a + b,
                    ));
                })
            },
            |p| {
                use rayon::prelude::*;
                let data: Vec<u64> = (0..BIG as u64).collect();
                median(20, || {
                    p.rayon.install(|| black_box(data.par_iter().sum::<u64>()));
                })
            },
        ),
        (
            "fib(32) join, cutoff 18",
            |p| {
                median(10, || {
                    black_box(p.looma.install(|| fib_looma(32, 18)));
                })
            },
            |p| {
                median(10, || {
                    black_box(p.rayon.install(|| fib_rayon(32, 18)));
                })
            },
        ),
        (
            "fib(32) join, cutoff 10",
            |p| {
                median(10, || {
                    black_box(p.looma.install(|| fib_looma(32, 10)));
                })
            },
            |p| {
                median(10, || {
                    black_box(p.rayon.install(|| fib_rayon(32, 10)));
                })
            },
        ),
    ]
}

fn main() {
    let max = std::thread::available_parallelism().map_or(1, usize::from);
    let mut counts: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    if counts.is_empty() {
        let mut n = 1;
        while n < max {
            counts.push(n);
            n *= 2;
        }
        counts.push(max);
    }
    let pin = cfg!(feature = "affinity") && std::env::var_os("LOOMA_SCALING_PIN").is_some();
    println!("available parallelism: {max}, looma pinned: {pin}");

    let pools: Vec<(usize, Pools)> = counts
        .iter()
        .map(|&n| {
            let builder = looma::ThreadPool::builder().num_threads(n);
            #[cfg(feature = "affinity")]
            let builder = builder.pin_threads(pin);
            let looma = builder.build().expect("looma pool");
            let rayon = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("rayon pool");
            (n, Pools { looma, rayon })
        })
        .collect();

    for (name, looma_fn, rayon_fn) in workloads() {
        println!("\n## {name}\n");
        println!("| threads | looma | speedup | rayon | speedup | looma vs rayon |");
        println!("|---:|---:|---:|---:|---:|---:|");
        let mut base = None;
        for (n, p) in &pools {
            let l = looma_fn(p);
            let r = rayon_fn(p);
            let (bl, br) = *base.get_or_insert((l, r));
            println!(
                "| {n} | {} | {:.2}x | {} | {:.2}x | {:.2}x |",
                fmt(l),
                bl.as_secs_f64() / l.as_secs_f64(),
                fmt(r),
                br.as_secs_f64() / r.as_secs_f64(),
                r.as_secs_f64() / l.as_secs_f64(),
            );
        }
    }
}
