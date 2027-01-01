// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Criterion benchmarks comparing looma with rayon and a sequential loop.
//!
//! Run with `cargo bench --bench vs_rayon`. Both runtimes use their global
//! pool, sized to the number of available cores.

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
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
fn fib_looma(n: u32, cutoff: u32) -> u64 {
    if n < cutoff {
        return fib(n);
    }
    let (a, b) = looma::join(|| fib_looma(n - 1, cutoff), || fib_looma(n - 2, cutoff));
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
        group.bench_with_input(BenchmarkId::new("looma", len), &data, |b, data| {
            b.iter(|| {
                black_box(looma::fold_reduce(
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
            BenchmarkId::new("looma_fold_reduce", len),
            &data,
            |b, data| {
                b.iter(|| {
                    black_box(looma::fold_reduce(
                        0..data.len(),
                        || 0.0,
                        |acc, piece| acc + data[piece].iter().sum::<f64>(),
                        |a, b| a + b,
                    ))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("looma_deterministic", len),
            &data,
            |b, data| {
                b.iter(|| {
                    black_box(looma::fold_reduce_deterministic(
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
        group.bench_function(BenchmarkId::new("looma", len), |b| {
            b.iter(|| looma::for_each_mut(&mut data, |x| *x = x.mul_add(0.5, 1.0)));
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
    group.bench_function("looma", |b| {
        b.iter(|| {
            black_box(looma::map_reduce(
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
    group.bench_function("looma_run_all", |b| {
        b.iter(|| {
            let mut jobs = out.iter_mut().zip(&chunks);
            let mut tasks: [_; 64] = std::array::from_fn(|_| {
                let (slot, chunk) = jobs.next().expect("64 chunks");
                move || *slot = chunk.iter().sum()
            });
            looma::run_all(&mut tasks);
        });
    });
    group.finish();
}

/// About a microsecond of work, too little to pay for a wake-up of its own.
fn small_task(seed: u64) {
    black_box((0..black_box(1000)).fold(seed, |acc, x| acc.rotate_left(5) ^ x));
}

/// A scope whose tasks spawn two more tasks each, `depth` levels deep.
macro_rules! task_tree {
    ($name:ident, $scope:ty) => {
        fn $name<'s>(scope: &$scope, depth: u32) {
            small_task(u64::from(depth));
            if depth > 0 {
                scope.spawn(move |scope| $name(scope, depth - 1));
                scope.spawn(move |scope| $name(scope, depth - 1));
            }
        }
    };
}
task_tree!(rayon_tree, rayon::Scope<'s>);
task_tree!(looma_tree, looma::Scope<'s>);

fn scopes(c: &mut Criterion) {
    let mut group = c.benchmark_group("scope");
    for tasks in [64u64, 1_000, 10_000] {
        group.throughput(Throughput::Elements(tasks));
        group.bench_function(BenchmarkId::new("small_tasks/rayon", tasks), |b| {
            b.iter(|| rayon::scope(|s| (0..tasks).for_each(|i| s.spawn(move |_| small_task(i)))));
        });
        group.bench_function(BenchmarkId::new("small_tasks/looma", tasks), |b| {
            b.iter(|| looma::scope(|s| (0..tasks).for_each(|i| s.spawn(move |_| small_task(i)))));
        });
    }
    let depth = 10;
    group.throughput(Throughput::Elements((2 << depth) - 1));
    group.bench_function("tree/rayon", |b| {
        b.iter(|| rayon::scope(|s| rayon_tree(s, depth)));
    });
    group.bench_function("tree/looma", |b| {
        b.iter(|| looma::scope(|s| looma_tree(s, depth)));
    });
    group.finish();
}

/// Background tasks: a burst of them, and one at a time on an idle pool.
fn spawns(c: &mut Criterion) {
    use std::sync::mpsc::channel;

    let mut group = c.benchmark_group("spawn");
    for tasks in [1u64, 1_000] {
        group.throughput(Throughput::Elements(tasks));
        macro_rules! bench {
            ($name:literal, $spawn:path) => {
                group.bench_function(BenchmarkId::new($name, tasks), |b| {
                    b.iter(|| {
                        let (sender, receiver) = channel::<()>();
                        for i in 0..tasks {
                            let sender = sender.clone();
                            $spawn(move || {
                                small_task(i);
                                drop(sender);
                            });
                        }
                        drop(sender);
                        // Fails once the last task has dropped its sender.
                        assert!(receiver.recv().is_err());
                    });
                });
            };
        }
        bench!("rayon", rayon::spawn);
        bench!("looma", looma::spawn);
    }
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
    group.bench_function("flat/looma", |b| {
        b.iter(|| {
            black_box(looma::join(
                || left.iter().sum::<u64>(),
                || right.iter().sum::<u64>(),
            ))
        });
    });
    for cutoff in [20, 10] {
        group.bench_function(format!("recursive_fib30_cutoff{cutoff}/rayon"), |b| {
            b.iter(|| black_box(fib_rayon(30, cutoff)));
        });
        group.bench_function(format!("recursive_fib30_cutoff{cutoff}/looma"), |b| {
            b.iter(|| black_box(fib_looma(30, cutoff)));
        });
    }
    group.finish();
}

/// Row sums of a matrix: an outer loop over rows with a parallel inner
/// reduction per row. `wide` has many short rows (the outer loop alone
/// fills every core); `tall` has two long rows (only the inner loops can).
fn nested(c: &mut Criterion) {
    let mut group = c.benchmark_group("nested_loops");
    for (name, rows, cols) in [
        ("wide_256x4096", 256usize, 4096usize),
        ("tall_2x1000000", 2, 1_000_000),
    ] {
        let matrix: Vec<Vec<u64>> = (0..rows)
            .map(|row| (0..cols).map(|col| (row * col) as u64).collect())
            .collect();
        group.bench_function(format!("{name}/sequential"), |b| {
            b.iter(|| {
                black_box(
                    matrix
                        .iter()
                        .map(|row| row.iter().sum::<u64>())
                        .fold(0u64, u64::wrapping_add),
                )
            });
        });
        group.bench_function(format!("{name}/rayon"), |b| {
            b.iter(|| {
                black_box(
                    matrix
                        .par_iter()
                        .map(|row| row.par_iter().sum::<u64>())
                        .reduce(|| 0u64, u64::wrapping_add),
                )
            });
        });
        group.bench_function(format!("{name}/looma"), |b| {
            b.iter(|| {
                black_box(looma::map_reduce(
                    0..matrix.len(),
                    || 0u64,
                    |row| {
                        let row = &matrix[row];
                        looma::fold_reduce(
                            0..row.len(),
                            || 0u64,
                            |acc, piece| acc + row[piece].iter().sum::<u64>(),
                            |a, b| a + b,
                        )
                    },
                    u64::wrapping_add,
                ))
            });
        });
    }
    group.finish();
}

/// The looma side of the iterator benchmarks, in its own module so that
/// its prelude does not clash with rayon's.
mod looma_iter {
    use looma::prelude::*;

    pub(super) fn sum(data: &[u64]) -> u64 {
        data.par_iter().sum()
    }

    pub(super) fn filter_map_sum(data: &[u64]) -> u64 {
        data.par_iter()
            .filter(|&&x| x % 3 == 0)
            .map(|&x| x * 2)
            .sum()
    }

    pub(super) fn map_collect(data: &[u64]) -> Vec<u64> {
        data.par_iter().map(|&x| x * 3).collect()
    }

    pub(super) fn for_each_mut(data: &mut [u64]) {
        data.par_iter_mut().for_each(|x| *x = x.wrapping_mul(3));
    }

    pub(super) fn find_any(data: &[u64], target: u64) -> Option<&u64> {
        data.par_iter().find_any(|&&x| x == target)
    }

    pub(super) fn position_first(data: &[u64], target: u64) -> Option<usize> {
        data.par_iter().position_first(|&x| x == target)
    }

    pub(super) fn range_sum(len: u64) -> u64 {
        (0..len).into_par_iter().map(|x| x ^ 5).sum()
    }

    pub(super) fn filter_collect(data: &[u64]) -> Vec<u64> {
        data.par_iter().copied().filter(|&x| x % 3 == 0).collect()
    }

    pub(super) fn owned_sum(data: Vec<u64>) -> u64 {
        data.into_par_iter().reduce(|| 0, u64::wrapping_add)
    }

    pub(super) fn min_by_key(data: &[u64]) -> Option<&u64> {
        data.par_iter()
            .min_by_key(|&&x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    pub(super) fn flat_map_sum(data: &[u64]) -> u64 {
        data.par_iter().flat_map(|&x| 0..x % 16).sum()
    }

    pub(super) fn chain_sum(a: &[u64], b: &[u64]) -> u64 {
        a.par_iter().chain(b).sum()
    }

    pub(super) fn chain_collect(a: &[u64], b: &[u64]) -> Vec<u64> {
        a.par_iter().chain(b).map(|&x| x * 3).collect()
    }

    pub(super) fn rev_collect(data: &[u64]) -> Vec<u64> {
        data.par_iter().rev().map(|&x| x * 3).collect()
    }

    pub(super) fn bridge_sum(len: usize, work: impl Fn(usize) -> u64 + Sync) -> u64 {
        (0..len).par_bridge().map(work).sum()
    }

    pub(super) fn sort_unstable(data: &mut [u64]) {
        data.par_sort_unstable();
    }

    pub(super) fn sort(data: &mut [u64]) {
        data.par_sort();
    }
}

/// The same iterator chains written against both preludes.
fn iterators(c: &mut Criterion) {
    let mut group = c.benchmark_group("par_iter");
    for len in [1_000usize, 1_000_000] {
        let data: Vec<u64> = (0..len as u64).collect();
        group.bench_function(BenchmarkId::new("sum/rayon", len), |b| {
            b.iter(|| black_box(data.par_iter().sum::<u64>()));
        });
        group.bench_function(BenchmarkId::new("sum/looma", len), |b| {
            b.iter(|| black_box(looma_iter::sum(&data)));
        });
        group.bench_function(BenchmarkId::new("filter_map_sum/rayon", len), |b| {
            b.iter(|| {
                black_box(
                    data.par_iter()
                        .filter(|&&x| x % 3 == 0)
                        .map(|&x| x * 2)
                        .sum::<u64>(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("filter_map_sum/looma", len), |b| {
            b.iter(|| black_box(looma_iter::filter_map_sum(&data)));
        });
        group.bench_function(BenchmarkId::new("map_collect/rayon", len), |b| {
            b.iter(|| black_box(data.par_iter().map(|&x| x * 3).collect::<Vec<u64>>()));
        });
        group.bench_function(BenchmarkId::new("map_collect/looma", len), |b| {
            b.iter(|| black_box(looma_iter::map_collect(&data)));
        });
        let mut scratch = data.clone();
        group.bench_function(BenchmarkId::new("for_each_mut/rayon", len), |b| {
            b.iter(|| scratch.par_iter_mut().for_each(|x| *x = x.wrapping_mul(3)));
        });
        group.bench_function(BenchmarkId::new("for_each_mut/looma", len), |b| {
            b.iter(|| looma_iter::for_each_mut(&mut scratch));
        });
        // The match sits in the middle of one thread's share, not at its start.
        let target = (len * 5 / 8 + 7) as u64;
        group.bench_function(BenchmarkId::new("find_any/rayon", len), |b| {
            b.iter(|| black_box(data.par_iter().find_any(|&&x| x == target)));
        });
        group.bench_function(BenchmarkId::new("find_any/looma", len), |b| {
            b.iter(|| black_box(looma_iter::find_any(&data, target)));
        });
        group.bench_function(BenchmarkId::new("position_first/rayon", len), |b| {
            b.iter(|| black_box(data.par_iter().position_first(|&x| x == target)));
        });
        group.bench_function(BenchmarkId::new("position_first/looma", len), |b| {
            b.iter(|| black_box(looma_iter::position_first(&data, target)));
        });
        group.bench_function(BenchmarkId::new("range_sum/rayon", len), |b| {
            b.iter(|| black_box((0..len as u64).into_par_iter().map(|x| x ^ 5).sum::<u64>()));
        });
        group.bench_function(BenchmarkId::new("range_sum/looma", len), |b| {
            b.iter(|| black_box(looma_iter::range_sum(len as u64)));
        });
    }
    group.finish();
}

/// Chains and operations added in 0.3, plus tiny inputs where per-call
/// overhead dominates.
fn more_iterators(c: &mut Criterion) {
    let mut group = c.benchmark_group("par_iter_more");
    for len in [16usize, 1_000, 1_000_000] {
        let data: Vec<u64> = (0..len as u64)
            .map(|x| x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 7)
            .collect();
        group.bench_function(BenchmarkId::new("filter_collect/rayon", len), |b| {
            b.iter(|| {
                black_box(
                    data.par_iter()
                        .copied()
                        .filter(|&x| x % 3 == 0)
                        .collect::<Vec<u64>>(),
                )
            });
        });
        group.bench_function(BenchmarkId::new("filter_collect/looma", len), |b| {
            b.iter(|| black_box(looma_iter::filter_collect(&data)));
        });
        group.bench_function(BenchmarkId::new("owned_sum/rayon", len), |b| {
            b.iter_batched(
                || data.clone(),
                |data| black_box(data.into_par_iter().reduce(|| 0, u64::wrapping_add)),
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("owned_sum/looma", len), |b| {
            b.iter_batched(
                || data.clone(),
                |data| black_box(looma_iter::owned_sum(data)),
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("min_by_key/rayon", len), |b| {
            b.iter(|| {
                black_box(
                    data.par_iter()
                        .min_by_key(|&&x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
            });
        });
        group.bench_function(BenchmarkId::new("min_by_key/looma", len), |b| {
            b.iter(|| black_box(looma_iter::min_by_key(&data)));
        });
        group.bench_function(BenchmarkId::new("sort_unstable/rayon", len), |b| {
            b.iter_batched(
                || data.clone(),
                |mut data| {
                    data.par_sort_unstable();
                    data
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("sort_unstable/looma", len), |b| {
            b.iter_batched(
                || data.clone(),
                |mut data| {
                    looma_iter::sort_unstable(&mut data);
                    data
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("sort/rayon", len), |b| {
            b.iter_batched(
                || data.clone(),
                |mut data| {
                    data.par_sort();
                    data
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_function(BenchmarkId::new("sort/looma", len), |b| {
            b.iter_batched(
                || data.clone(),
                |mut data| {
                    looma_iter::sort(&mut data);
                    data
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

/// `flat_map`, `chain`, `rev` and `par_bridge`.
fn combining_iterators(c: &mut Criterion) {
    let mut group = c.benchmark_group("par_iter_combining");
    for len in [10_000usize, 1_000_000] {
        let data: Vec<u64> = (0..len as u64).collect();
        let (a, b) = data.split_at(len / 3);
        group.bench_function(BenchmarkId::new("flat_map_sum/rayon", len), |bench| {
            bench.iter(|| {
                black_box(&data)
                    .par_iter()
                    .flat_map(|&x| 0..x % 16)
                    .sum::<u64>()
            });
        });
        // What rayon's docs recommend for short inner iterators.
        group.bench_function(BenchmarkId::new("flat_map_sum/rayon_iter", len), |bench| {
            bench.iter(|| {
                black_box(&data)
                    .par_iter()
                    .flat_map_iter(|&x| 0..x % 16)
                    .sum::<u64>()
            });
        });
        group.bench_function(BenchmarkId::new("flat_map_sum/looma", len), |bench| {
            bench.iter(|| looma_iter::flat_map_sum(black_box(&data)));
        });
        group.bench_function(BenchmarkId::new("chain_sum/rayon", len), |bench| {
            bench.iter(|| black_box(a).par_iter().chain(b).sum::<u64>());
        });
        group.bench_function(BenchmarkId::new("chain_sum/looma", len), |bench| {
            bench.iter(|| looma_iter::chain_sum(black_box(a), b));
        });
        group.bench_function(BenchmarkId::new("chain_collect/rayon", len), |bench| {
            bench.iter(|| {
                black_box(a)
                    .par_iter()
                    .chain(b)
                    .map(|&x| x * 3)
                    .collect::<Vec<_>>()
            });
        });
        group.bench_function(BenchmarkId::new("chain_collect/looma", len), |bench| {
            bench.iter(|| looma_iter::chain_collect(black_box(a), b));
        });
        group.bench_function(BenchmarkId::new("rev_collect/rayon", len), |bench| {
            bench.iter(|| {
                black_box(&data)
                    .par_iter()
                    .rev()
                    .map(|&x| x * 3)
                    .collect::<Vec<_>>()
            });
        });
        group.bench_function(BenchmarkId::new("rev_collect/looma", len), |bench| {
            bench.iter(|| looma_iter::rev_collect(black_box(&data)));
        });
    }
    // Cheap items measure the lock, expensive ones the spread of the work.
    let cheap = |i: usize| black_box(i as u64);
    group.bench_function("bridge_cheap/rayon", |bench| {
        bench.iter(|| (0..10_000usize).par_bridge().map(cheap).sum::<u64>());
    });
    group.bench_function("bridge_cheap/looma", |bench| {
        bench.iter(|| looma_iter::bridge_sum(10_000, cheap));
    });
    group.bench_function("bridge_skewed/rayon", |bench| {
        bench.iter(|| (0..1000usize).par_bridge().map(skewed_work).sum::<u64>());
    });
    group.bench_function("bridge_skewed/looma", |bench| {
        bench.iter(|| looma_iter::bridge_sum(1000, skewed_work));
    });
    group.finish();
}

type Sort = fn(&mut [u64]);

/// Sorts of 10M items, too large for the caches: random, and sorted but for
/// 1% of them swapped.
fn large_sorts(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_sort");
    group.sample_size(20);
    let data: Vec<u64> = (0..10_000_000u64)
        .map(|x| x.wrapping_add(1).wrapping_mul(0x2545_F491_4F6C_DD1D))
        .map(|x| (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 7)
        .collect();
    let mut nearly_sorted: Vec<u64> = (0..data.len() as u64).collect();
    for &pair in data[..data.len() / 50].as_chunks::<2>().0 {
        let [a, b] = pair.map(|x| x % data.len() as u64);
        nearly_sorted.swap(usize::try_from(a).unwrap(), usize::try_from(b).unwrap());
    }
    let sorts: [(&str, Sort); 4] = [
        ("sort_unstable/rayon", |data| data.par_sort_unstable()),
        ("sort_unstable/looma", looma_iter::sort_unstable),
        ("sort/rayon", |data| data.par_sort()),
        ("sort/looma", looma_iter::sort),
    ];
    for (input, data) in [("random", &data), ("nearly sorted", &nearly_sorted)] {
        for (name, sort) in sorts {
            group.bench_function(BenchmarkId::new(name, input), |b| {
                b.iter_batched(
                    || data.clone(),
                    |mut data| {
                        sort(&mut data);
                        data
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

/// Several threads each submit their own loop to the same global pool at
/// once. Before 0.3, looma ran these one after another.
fn concurrent_submitters(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent_submitters");
    group.sample_size(20);
    let data: Vec<u64> = (0..2_000_000u64).collect();
    for submitters in [2usize, 4] {
        group.bench_function(BenchmarkId::new("rayon", submitters), |b| {
            b.iter(|| {
                std::thread::scope(|s| {
                    for _ in 0..submitters {
                        s.spawn(|| black_box(data.par_iter().map(|&x| x ^ 3).sum::<u64>()));
                    }
                });
            });
        });
        group.bench_function(BenchmarkId::new("looma", submitters), |b| {
            b.iter(|| {
                std::thread::scope(|s| {
                    for _ in 0..submitters {
                        s.spawn(|| {
                            black_box(looma::fold_reduce(
                                0..data.len(),
                                || 0u64,
                                |acc, piece| acc + data[piece].iter().map(|&x| x ^ 3).sum::<u64>(),
                                |a, b| a + b,
                            ))
                        });
                    }
                });
            });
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
    scopes,
    spawns,
    join,
    nested,
    iterators,
    more_iterators,
    combining_iterators,
    large_sorts,
    concurrent_submitters
);
criterion_main!(benches);
