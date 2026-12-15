// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Criterion benchmarks comparing spindle with rayon and a sequential loop.
//!
//! Run with `cargo bench --bench vs_rayon`. Both runtimes use their global
//! pool, sized to the number of available cores.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rayon::prelude::*;

/// Simulated work whose cost grows with `i`, to create load imbalance.
fn skewed_work(i: usize) -> u64 {
    let mut x = i as u64;
    for _ in 0..(i % 2048) {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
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

/// Sequential cutoff for the recursive benchmarks: below it, no `join`.
/// 20 gives coarse tasks (about 180 joins for fib(30)); 10 gives fine ones
/// (about 17,000 joins), which stresses per-join overhead.
fn fib_spindle(n: u32, cutoff: u32) -> u64 {
    if n < cutoff {
        return fib(n);
    }
    let (a, b) = spindle::join(|| fib_spindle(n - 1, cutoff), || fib_spindle(n - 2, cutoff));
    a + b
}

fn fib_rayon(n: u32, cutoff: u32) -> u64 {
    if n < cutoff {
        return fib(n);
    }
    let (a, b) = rayon::join(|| fib_rayon(n - 1, cutoff), || fib_rayon(n - 2, cutoff));
    a + b
}

fn sum(c: &mut Criterion) {
    let mut group = c.benchmark_group("sum_u64");
    for len in [1_000usize, 100_000, 10_000_000] {
        let data: Vec<u64> = (0..len as u64).collect();
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("sequential", len), &data, |b, data| {
            b.iter(|| black_box(data.iter().sum::<u64>()));
        });
        group.bench_with_input(BenchmarkId::new("rayon", len), &data, |b, data| {
            b.iter(|| black_box(data.par_iter().sum::<u64>()));
        });
        group.bench_with_input(BenchmarkId::new("spindle", len), &data, |b, data| {
            b.iter(|| {
                black_box(spindle::fold_reduce(
                    0..data.len(),
                    || 0u64,
                    |acc, piece| acc + data[piece].iter().sum::<u64>(),
                    |a, b| a + b,
                ))
            });
        });
    }
    group.finish();
}

fn deterministic_sum(c: &mut Criterion) {
    let mut group = c.benchmark_group("sum_f64_deterministic");
    for len in [100_000usize, 10_000_000] {
        #[allow(clippy::cast_precision_loss)]
        let data: Vec<f64> = (0..len).map(|i| (i as f64).sqrt()).collect();
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("rayon_sum", len), &data, |b, data| {
            b.iter(|| black_box(data.par_iter().sum::<f64>()));
        });
        group.bench_with_input(
            BenchmarkId::new("spindle_fold_reduce", len),
            &data,
            |b, data| {
                b.iter(|| {
                    black_box(spindle::fold_reduce(
                        0..data.len(),
                        || 0.0,
                        |acc, piece| acc + data[piece].iter().sum::<f64>(),
                        |a, b| a + b,
                    ))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("spindle_deterministic", len),
            &data,
            |b, data| {
                b.iter(|| {
                    black_box(spindle::fold_reduce_deterministic(
                        0..data.len(),
                        8192,
                        || 0.0,
                        |acc, piece| acc + data[piece].iter().sum::<f64>(),
                        |a, b| a + b,
                    ))
                });
            },
        );
    }
    group.finish();
}

fn map_in_place(c: &mut Criterion) {
    let mut group = c.benchmark_group("map_f32_in_place");
    for len in [1_000usize, 1_000_000] {
        let mut data = vec![1.0f32; len];
        group.throughput(Throughput::Elements(len as u64));
        group.bench_function(BenchmarkId::new("sequential", len), |b| {
            b.iter(|| data.iter_mut().for_each(|x| *x = x.mul_add(0.5, 1.0)));
        });
        group.bench_function(BenchmarkId::new("rayon", len), |b| {
            b.iter(|| data.par_iter_mut().for_each(|x| *x = x.mul_add(0.5, 1.0)));
        });
        group.bench_function(BenchmarkId::new("spindle", len), |b| {
            b.iter(|| spindle::for_each_mut(&mut data, |x| *x = x.mul_add(0.5, 1.0)));
        });
    }
    group.finish();
}

fn skewed(c: &mut Criterion) {
    let mut group = c.benchmark_group("skewed_work");
    let len = 20_000usize;
    group.throughput(Throughput::Elements(len as u64));
    group.bench_function("rayon", |b| {
        b.iter(|| {
            black_box(
                (0..len)
                    .into_par_iter()
                    .map(skewed_work)
                    .reduce(|| 0, u64::wrapping_add),
            )
        });
    });
    group.bench_function("spindle", |b| {
        b.iter(|| {
            black_box(spindle::map_reduce(
                0..len,
                || 0,
                skewed_work,
                u64::wrapping_add,
            ))
        });
    });
    group.finish();
}

fn batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_64_tasks");
    let data: Vec<u64> = (0..640_000).collect();
    let chunks: Vec<&[u64]> = data.chunks(10_000).collect();
    let mut out = vec![0u64; chunks.len()];
    group.bench_function("rayon_scope", |b| {
        b.iter(|| {
            rayon::scope(|s| {
                for (slot, chunk) in out.iter_mut().zip(&chunks) {
                    s.spawn(move |_| *slot = chunk.iter().sum());
                }
            });
        });
    });
    group.bench_function("spindle_run_all", |b| {
        b.iter(|| {
            let mut jobs = out.iter_mut().zip(&chunks);
            let mut tasks: [_; 64] = std::array::from_fn(|_| {
                let (slot, chunk) = jobs.next().expect("64 chunks");
                move || *slot = chunk.iter().sum()
            });
            spindle::run_all(&mut tasks);
        });
    });
    group.finish();
}

fn join(c: &mut Criterion) {
    let mut group = c.benchmark_group("join");
    let data: Vec<u64> = (0..2_000_000).collect();
    let (left, right) = data.split_at(data.len() / 2);
    group.bench_function("flat/rayon", |b| {
        b.iter(|| {
            black_box(rayon::join(
                || left.iter().sum::<u64>(),
                || right.iter().sum::<u64>(),
            ))
        });
    });
    group.bench_function("flat/spindle", |b| {
        b.iter(|| {
            black_box(spindle::join(
                || left.iter().sum::<u64>(),
                || right.iter().sum::<u64>(),
            ))
        });
    });
    for cutoff in [20, 10] {
        group.bench_function(format!("recursive_fib30_cutoff{cutoff}/rayon"), |b| {
            b.iter(|| black_box(fib_rayon(30, cutoff)));
        });
        group.bench_function(format!("recursive_fib30_cutoff{cutoff}/spindle"), |b| {
            b.iter(|| black_box(fib_spindle(30, cutoff)));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    sum,
    deterministic_sum,
    map_in_place,
    skewed,
    batch,
    join
);
criterion_main!(benches);
