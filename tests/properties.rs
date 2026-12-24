// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Randomized checks against sequential results: input lengths, thread
//! counts, thread budgets, minimum piece lengths and nesting are drawn from
//! a seeded generator, so every failure is reproducible from the seed it
//! prints.
//!
//! The soak test at the bottom is ignored by default; run it with
//! `cargo test --release --test properties -- --ignored` (the nightly CI
//! job does), optionally with `LOOMA_SOAK_SECS`.

use std::sync::atomic::{AtomicUsize, Ordering};

use looma::ThreadPool;
use looma::prelude::*;

/// xorshift64*, seeded per case.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A value in `0..bound`.
    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % bound as u64).unwrap()
    }

    /// Mostly small lengths, sometimes large ones.
    fn len(&mut self) -> usize {
        match self.below(4) {
            0 => self.below(4),
            1 => self.below(100),
            2 => self.below(5_000),
            _ => self.below(if cfg!(miri) { 500 } else { 60_000 }),
        }
    }
}

const CASES: u64 = if cfg!(miri) { 4 } else { 150 };

fn pools() -> Vec<ThreadPool> {
    [1, 2, 3, 4, 7]
        .into_iter()
        .map(|n| ThreadPool::builder().num_threads(n).build().unwrap())
        .collect()
}

/// Runs `f` with a random thread budget, or none.
fn with_random_budget<R>(rng: &mut Rng, f: impl FnOnce() -> R) -> R {
    match rng.below(3) {
        0 => f(),
        _ => looma::with_max_threads(1 + rng.below(8), f),
    }
}

#[test]
fn loops_and_reductions_match_sequential() {
    let pools = pools();
    for seed in 0..CASES {
        let mut rng = Rng::new(seed);
        let pool = &pools[rng.below(pools.len())];
        let len = rng.len();
        let start = rng.below(1000);
        let range = start..start + len;
        let nested = rng.below(4) == 0;
        let context = format!(
            "seed {seed}: {} threads, {range:?}, nested {nested}",
            pool.num_threads()
        );
        with_random_budget(&mut rng, || {
            let body = || {
                let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                pool.for_each_range(range.clone(), |piece| {
                    for i in piece {
                        hits[i - start].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "{context}"
                );
                let sum = pool.fold_reduce(
                    range.clone(),
                    || 0usize,
                    |acc, p| acc + p.sum::<usize>(),
                    |a, b| a + b,
                );
                assert_eq!(sum, range.clone().sum::<usize>(), "{context}");
                let det = pool.map_reduce_deterministic(
                    range.clone(),
                    1 + len / 7,
                    || 0.0f64,
                    |i| f64::from(u32::try_from(i).unwrap()).sqrt(),
                    |a, b| a + b,
                );
                let det_one = looma::with_max_threads(1, || {
                    pool.map_reduce_deterministic(
                        range.clone(),
                        1 + len / 7,
                        || 0.0f64,
                        |i| f64::from(u32::try_from(i).unwrap()).sqrt(),
                        |a, b| a + b,
                    )
                });
                assert_eq!(det.to_bits(), det_one.to_bits(), "{context}");
            };
            if nested {
                pool.for_each_index(0..3, |_| body());
            } else {
                body();
            }
        });
    }
}

#[test]
fn iterator_chains_match_sequential() {
    let pools = pools();
    for seed in 0..CASES {
        let mut rng = Rng::new(seed + 10_000);
        let pool = &pools[rng.below(pools.len())];
        let len = rng.len();
        let values: Vec<u64> = (0..len as u64)
            .map(|i| i.wrapping_mul(2_654_435_761) % 1000)
            .collect();
        let (skip, take, step, min) = (
            rng.below(50),
            rng.below(len + 10),
            1 + rng.below(5),
            1 + rng.below(3000),
        );
        let modulus = 1 + rng.next() % 7;
        let needle = rng.next() % 1000;
        let context = format!(
            "seed {seed}: {} threads, len {len}, skip {skip}, take {take}, step {step}, min {min}",
            pool.num_threads()
        );
        pool.install(|| {
            with_random_budget(&mut rng, || {
                let got: Vec<u64> = values
                    .par_iter()
                    .copied()
                    .skip(skip)
                    .step_by(step)
                    .take(take)
                    .with_min_len(min)
                    .map(|x| x * 3)
                    .collect();
                let expected: Vec<u64> = values
                    .iter()
                    .copied()
                    .skip(skip)
                    .step_by(step)
                    .take(take)
                    .map(|x| x * 3)
                    .collect();
                assert_eq!(got, expected, "{context}");

                let got: Vec<(usize, u64)> = values
                    .par_iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, x)| x % modulus == 0)
                    .collect();
                let expected: Vec<(usize, u64)> = values
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, x)| x % modulus == 0)
                    .collect();
                assert_eq!(got, expected, "{context}");

                assert_eq!(
                    values.par_iter().position_first(|&x| x == needle),
                    values.iter().position(|&x| x == needle),
                    "{context}"
                );
                assert_eq!(
                    values.par_iter().find_first(|&&x| x > needle).copied(),
                    values.iter().find(|&&x| x > needle).copied(),
                    "{context}"
                );
                assert_eq!(
                    values.par_iter().copied().max(),
                    values.iter().copied().max(),
                    "{context}"
                );
                assert_eq!(
                    values.par_iter().fold(|| 0u64, |a, &x| a + x).sum::<u64>(),
                    values.iter().sum::<u64>(),
                    "{context}"
                );
                let checked: Result<u64, u64> = values
                    .par_iter()
                    .map(|&x| if x == needle { Err(x) } else { Ok(x) })
                    .try_reduce(|| 0, |a, b| Ok(a + b));
                match values.iter().find(|&&x| x == needle) {
                    Some(&bad) => assert_eq!(checked, Err(bad), "{context}"),
                    None => assert_eq!(checked, Ok(values.iter().sum()), "{context}"),
                }
            });
        });
    }
}

#[test]
fn combined_iterators_match_sequential() {
    let pools = pools();
    // How many items an inner iterator keeps.
    let small = |x: u64| usize::try_from(x % 9).unwrap();
    for seed in 0..CASES {
        let mut rng = Rng::new(seed + 20_000);
        let pool = &pools[rng.below(pools.len())];
        let len = rng.len();
        let values: Vec<u64> = (0..len as u64)
            .map(|i| i.wrapping_mul(2_654_435_761) % 1000)
            .collect();
        let (skip, take, step, min) = (
            rng.below(50),
            rng.below(len + 10),
            1 + rng.below(5),
            1 + rng.below(3000),
        );
        let context = format!(
            "seed {seed}: {} threads, len {len}, skip {skip}, take {take}, step {step}, min {min}",
            pool.num_threads()
        );
        pool.install(|| {
            with_random_budget(&mut rng, || {
                let got: Vec<(usize, u64)> = values
                    .par_iter()
                    .copied()
                    .enumerate()
                    .rev()
                    .skip(skip)
                    .chain(values.par_iter().copied().zip(0..take).map(|(x, i)| (i, x)))
                    .step_by(step)
                    .take(take)
                    .rev()
                    .with_min_len(min)
                    .collect();
                let mut expected: Vec<(usize, u64)> = values
                    .iter()
                    .copied()
                    .enumerate()
                    .rev()
                    .skip(skip)
                    .chain(values.iter().copied().take(take).enumerate())
                    .step_by(step)
                    .take(take)
                    .collect();
                expected.reverse();
                assert_eq!(got, expected, "{context}");

                let inner = |&x: &u64| values.par_iter().skip(skip).step_by(step).take(small(x));
                let got: Vec<&u64> = values.par_iter().take(500).flat_map(inner).collect();
                let inner = |&x: &u64| values.iter().skip(skip).step_by(step).take(small(x));
                let expected: Vec<&u64> = values.iter().take(500).flat_map(inner).collect();
                assert_eq!(got, expected, "{context}");

                let mut got: Vec<u64> = values.iter().copied().par_bridge().collect();
                got.sort_unstable();
                let mut expected = values.clone();
                expected.sort_unstable();
                assert_eq!(got, expected, "{context}");
            });
        });
    }
}

/// Hammers the sleep and wake-up paths: pools that never spin, tiny calls,
/// nested joins, concurrent submitters, and pools built and dropped while
/// in use. Fails by hanging or by a wrong result.
#[test]
#[ignore = "long-running; run explicitly or in the nightly CI job"]
fn soak_wake_ups() {
    use std::time::{Duration, Instant};

    fn fib(pool: &ThreadPool, n: u64) -> u64 {
        if n < 2 {
            return n;
        }
        let (a, b) = pool.join(|| fib(pool, n - 1), || fib(pool, n - 2));
        a + b
    }

    let secs = std::env::var("LOOMA_SOAK_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let deadline = Instant::now() + Duration::from_secs(secs);
    let pool = ThreadPool::builder()
        .num_threads(4)
        .spin_duration(Duration::ZERO)
        .yield_iterations(0)
        .build()
        .unwrap();
    let rounds = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for t in 0..3 {
            let (pool, rounds) = (&pool, &rounds);
            scope.spawn(move || {
                let mut rng = Rng::new(t);
                while Instant::now() < deadline {
                    match rng.below(5) {
                        0 => {
                            let n = rng.below(64);
                            assert_eq!(
                                pool.map_reduce(0..n, || 0, |i| i, |a, b| a + b),
                                n * n.saturating_sub(1) / 2
                            );
                        }
                        1 => assert_eq!(fib(pool, 12), 144),
                        2 => {
                            let n = rng.below(2000);
                            let total = pool.map_reduce(
                                0..4,
                                || 0,
                                |_| pool.map_reduce(0..n, || 0, |i| i, |a, b| a + b),
                                |a, b| a + b,
                            );
                            assert_eq!(total, 4 * (n * n.saturating_sub(1) / 2));
                        }
                        3 => {
                            let short = ThreadPool::builder()
                                .num_threads(3)
                                .spin_duration(Duration::ZERO)
                                .build()
                                .unwrap();
                            assert_eq!(short.join(|| 1, || 2), (1, 2));
                        }
                        _ => std::thread::sleep(Duration::from_micros(rng.below(200) as u64)),
                    }
                    rounds.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    println!("soak: {} calls in {secs} s", rounds.into_inner());
}
