// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators: sources, adapters, consumers, early exit and
//! cancellation, checked against their sequential counterparts.

use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use looma::prelude::*;
use looma::{CancelToken, ThreadPool};

fn scaled(n: usize, miri: usize) -> usize {
    if cfg!(miri) { miri } else { n }
}

fn pool() -> ThreadPool {
    ThreadPool::builder().num_threads(4).build().unwrap()
}

/// Counts how many values are alive, to catch leaks and double drops.
#[derive(Debug)]
struct Tracked {
    value: usize,
    live: Arc<AtomicUsize>,
}

impl Tracked {
    fn many(count: usize, live: &Arc<AtomicUsize>) -> Vec<Self> {
        (0..count)
            .map(|value| {
                live.fetch_add(1, Ordering::Relaxed);
                Self {
                    value,
                    live: Arc::clone(live),
                }
            })
            .collect()
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

#[test]
fn slice_sources_match_sequential() {
    let pool = pool();
    let n = scaled(10_000, 200);
    let values: Vec<u64> = (0..n as u64).collect();
    pool.install(|| {
        assert_eq!(values.par_iter().sum::<u64>(), values.iter().sum::<u64>());
        assert_eq!(
            values.par_iter().copied().sum::<u64>(),
            values.iter().sum::<u64>()
        );
        assert_eq!(values.par_iter().count(), n);
        assert_eq!(values.par_iter().max(), values.iter().max());
        assert_eq!(values.par_iter().min(), values.iter().min());
        assert_eq!(
            values.par_iter().map(|&x| x % 7).product::<u64>(),
            values.iter().map(|&x| x % 7).product::<u64>()
        );
        assert_eq!(
            values.par_iter().map(|&x| x * 3).reduce(|| 0, |a, b| a + b),
            values.iter().map(|&x| x * 3).sum::<u64>()
        );
        // Ties may resolve to any of the maxima, so compare the key.
        assert_eq!(
            values
                .par_iter()
                .max_by_key(|&&x| x % 1000)
                .map(|x| x % 1000),
            values.iter().map(|x| x % 1000).max()
        );
        assert_eq!(
            values.par_iter().min_by_key(|&&x| x.abs_diff(77)),
            Some(&77)
        );
        let empty: [u64; 0] = [];
        assert_eq!(empty.par_iter().max(), None);
        assert_eq!(empty.par_iter().sum::<u64>(), 0);
    });
}

#[test]
fn mutable_sources_visit_every_item_once() {
    let pool = pool();
    let n = scaled(5000, 150);
    let mut values = vec![1u32; n];
    pool.install(|| {
        values.par_iter_mut().for_each(|v| *v += 1);
        values
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v += u32::try_from(i).unwrap());
        values
            .par_chunks_mut(7)
            .enumerate()
            .for_each(|(chunk, items)| {
                for item in items {
                    *item += u32::try_from(chunk).unwrap();
                }
            });
        let mut array = [1u8, 2, 3];
        array.par_iter_mut().for_each(|v| *v *= 2);
        assert_eq!(array, [2, 4, 6]);
    });
    for (i, &v) in values.iter().enumerate() {
        assert_eq!(v as usize, 2 + i + i / 7);
    }
}

#[test]
fn chunks_cover_the_slice() {
    let pool = pool();
    let values: Vec<usize> = (0..scaled(1003, 103)).collect();
    pool.install(|| {
        for size in [1, 2, 7, 64, 5000] {
            let lens: Vec<usize> = values.par_chunks(size).map(<[usize]>::len).collect();
            let expected: Vec<usize> = values.chunks(size).map(<[usize]>::len).collect();
            assert_eq!(lens, expected);
            let total: usize = values
                .par_chunks(size)
                .map(|c| c.iter().sum::<usize>())
                .sum();
            assert_eq!(total, values.iter().sum::<usize>());
        }
    });
}

#[test]
fn ranges_of_every_integer_type() {
    let pool = pool();
    pool.install(|| {
        assert_eq!(
            (0..200u8).into_par_iter().map(u64::from).sum::<u64>(),
            19_900
        );
        assert_eq!(
            (-100..100i8).into_par_iter().map(i64::from).sum::<i64>(),
            -100
        );
        assert_eq!((-500..500i32).into_par_iter().count(), 1000);
        assert_eq!(
            (i64::MIN..i64::MIN + 100).into_par_iter().max(),
            Some(i64::MIN + 99)
        );
        assert_eq!(
            (u64::MAX - 50..u64::MAX).into_par_iter().min(),
            Some(u64::MAX - 50)
        );
        assert_eq!((10..10usize).into_par_iter().count(), 0);
        #[allow(clippy::reversed_empty_ranges)]
        let backwards = (10..3isize).into_par_iter().count();
        assert_eq!(backwards, 0);
        let n = scaled(100_000, 500);
        assert_eq!((0..n).into_par_iter().sum::<usize>(), n * (n - 1) / 2);
        assert_eq!((0..n).into_par_iter().len(), n);
    });
}

#[test]
fn collect_preserves_order() {
    let pool = pool();
    let n = scaled(20_000, 300);
    pool.install(|| {
        let squares: Vec<usize> = (0..n).into_par_iter().map(|x| x * x).collect();
        assert_eq!(squares, (0..n).map(|x| x * x).collect::<Vec<_>>());

        let odd: Vec<usize> = (0..n).into_par_iter().filter(|x| x % 2 == 1).collect();
        assert_eq!(odd, (0..n).filter(|x| x % 2 == 1).collect::<Vec<_>>());

        let halves: Vec<String> = (0..n)
            .into_par_iter()
            .filter_map(|x| (x % 3 == 0).then(|| (x / 3).to_string()))
            .collect();
        assert_eq!(halves.len(), n.div_ceil(3));
        assert!(halves.iter().enumerate().all(|(i, s)| *s == i.to_string()));

        let none: Vec<usize> = (0..n).into_par_iter().filter(|_| false).collect();
        assert_eq!(none, [] as [usize; 0]);

        let mut reused = Vec::with_capacity(n);
        let before = reused.as_ptr();
        (0..n)
            .into_par_iter()
            .map(|x| x + 1)
            .collect_into_vec(&mut reused);
        assert_eq!(reused.as_ptr(), before);
        assert_eq!(reused, (1..=n).collect::<Vec<_>>());

        let strings: Vec<String> = vec!["a".to_string(); 50].par_iter().cloned().collect();
        assert_eq!(strings.len(), 50);
    });
}

#[test]
fn zip_and_enumerate() {
    let pool = pool();
    let n = scaled(4000, 120);
    let a: Vec<usize> = (0..n).collect();
    let b: Vec<usize> = (0..n + 500).map(|x| x * 2).collect();
    pool.install(|| {
        let dot: usize = a.par_iter().zip(b.par_iter()).map(|(x, y)| x * y).sum();
        assert_eq!(dot, a.iter().zip(&b).map(|(x, y)| x * y).sum::<usize>());
        assert_eq!(b.par_iter().zip(a.par_iter()).len(), n);
        assert_eq!(a.par_iter().zip(0..5u8).count(), 5);

        let indexed: Vec<(usize, usize)> = a.par_iter().copied().enumerate().collect();
        assert!(indexed.iter().all(|&(i, x)| i == x));

        let mut out = vec![0usize; n];
        out.par_iter_mut()
            .zip(a.par_iter())
            .zip(b.par_iter())
            .for_each(|((o, x), y)| *o = x + y);
        assert!(out.iter().enumerate().all(|(i, &o)| o == 3 * i));
    });
}

#[test]
fn zip_truncates_every_indexed_iterator_to_the_shorter_side() {
    let pool = pool();
    let long: Vec<u32> = (0..1000).collect();
    let short: Vec<u32> = (0..37).collect();
    pool.install(|| {
        // `map`, `copied`, `cloned` and `enumerate` on the longer side.
        let got: Vec<(u32, u32)> = long
            .par_iter()
            .map(|x| x * 2)
            .zip(short.par_iter().copied())
            .collect();
        assert_eq!(got, (0..37).map(|x| (x * 2, x)).collect::<Vec<_>>());
        let got: Vec<(u32, u32)> = long
            .par_iter()
            .copied()
            .zip(&short)
            .map(|(a, b)| (a, *b))
            .collect();
        assert_eq!(got, (0..37).map(|x| (x, x)).collect::<Vec<_>>());
        let got: Vec<(u32, &u32)> = long.par_iter().cloned().zip(&short).collect();
        assert_eq!(got.len(), 37);
        let got: Vec<((usize, &u32), &u32)> = long.par_iter().enumerate().zip(&short).collect();
        assert_eq!(got.last(), Some(&((36, &36), &36)));
        // Chunks: 1000 items in chunks of 7 is 143 chunks; keep 10.
        let got: Vec<(&[u32], u32)> = long.par_chunks(7).zip(0..10u32).collect();
        assert_eq!(got.len(), 10);
        assert_eq!(got[9].0, &long[63..70]);
        let mut target = long.clone();
        target
            .par_chunks_mut(7)
            .zip(0..3u32)
            .for_each(|(chunk, i)| chunk.fill(i + 5000));
        assert!(target[..21].iter().all(|&x| x >= 5000));
        assert_eq!(&target[21..], &long[21..]);
        // Shorter side first, and zip of zips.
        let got: Vec<((u32, u32), u32)> = short
            .par_iter()
            .copied()
            .zip(long.par_iter().copied())
            .zip(0..5u32)
            .collect();
        assert_eq!(got, (0..5).map(|x| ((x, x), x)).collect::<Vec<_>>());
    });
}

#[test]
fn min_and_max_by_key_call_the_key_once_per_item() {
    let pool = pool();
    let values: Vec<u64> = (0..scaled(100_000, 500) as u64).collect();
    let calls = AtomicUsize::new(0);
    let key = |x: &&u64| {
        calls.fetch_add(1, Ordering::Relaxed);
        (**x).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    };
    let expected_min = values.iter().min_by_key(|x| key(x)).copied();
    let expected_max = values.iter().max_by_key(|x| key(x)).copied();
    calls.store(0, Ordering::Relaxed);
    pool.install(|| {
        let key_of = |x: &u64| x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let min = values.par_iter().min_by_key(key).copied();
        assert_eq!(min.map(|x| key_of(&x)), expected_min.map(|x| key_of(&x)));
        assert_eq!(calls.swap(0, Ordering::Relaxed), values.len());
        let max = values.par_iter().max_by_key(key).copied();
        assert_eq!(max.map(|x| key_of(&x)), expected_max.map(|x| key_of(&x)));
        assert_eq!(calls.swap(0, Ordering::Relaxed), values.len());

        let floats: Vec<f64> = values
            .iter()
            .map(|&x| (f64::from(u32::try_from(x).unwrap()) - 300.5).abs())
            .collect();
        assert_eq!(floats.par_iter().min_by(|a, b| a.total_cmp(b)), Some(&0.5));
        let largest = floats.iter().copied().fold(f64::MIN, f64::max);
        assert_eq!(
            floats.par_iter().max_by(|a, b| a.total_cmp(b)),
            Some(&largest)
        );
        let empty: [f64; 0] = [];
        assert_eq!(empty.par_iter().min_by(|a, b| a.total_cmp(b)), None);
    });
}

#[test]
fn with_min_len_keeps_small_inputs_on_the_calling_thread() {
    let pool = pool();
    let values: Vec<u64> = (0..scaled(10_000, 300) as u64).collect();
    let me = std::thread::current().id();
    pool.install(|| {
        // Every item on the calling thread: the whole input is one piece.
        let other_threads = AtomicUsize::new(0);
        let sum: u64 = values
            .par_iter()
            .with_min_len(values.len())
            .map(|&x| {
                if std::thread::current().id() != me {
                    other_threads.fetch_add(1, Ordering::Relaxed);
                }
                x
            })
            .sum();
        assert_eq!(sum, values.iter().sum::<u64>());
        assert_eq!(other_threads.into_inner(), 0);

        // With pieces of at least a third of the input, at most three
        // threads take part.
        let min = values.len().div_ceil(3);
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        for _ in 0..20 {
            values.par_iter().with_min_len(min).for_each(|_| {
                threads.lock().unwrap().insert(std::thread::current().id());
            });
        }
        assert!(threads.into_inner().unwrap().len() <= 3);

        // Results are unchanged through adapters, zip and collect.
        let doubled: Vec<u64> = values.par_iter().with_min_len(97).map(|x| x * 2).collect();
        assert_eq!(doubled, values.iter().map(|x| x * 2).collect::<Vec<_>>());
        let evens = values
            .par_iter()
            .copied()
            .with_min_len(1000)
            .filter(|x| x % 2 == 0)
            .count();
        assert_eq!(evens, values.len().div_ceil(2));
        let dot: u64 = values
            .par_iter()
            .with_min_len(500)
            .zip(&values)
            .map(|(a, b)| a * b)
            .sum();
        assert_eq!(dot, values.iter().map(|x| x * x).sum::<u64>());
        assert_eq!(
            values
                .par_iter()
                .with_min_len(64)
                .position_first(|&x| x == 777),
            values.iter().position(|&x| x == 777)
        );
        // `0` behaves like `1`.
        assert_eq!(values.par_iter().with_min_len(0).count(), values.len());
    });
}

#[test]
fn map_init_for_each_init_and_fold() {
    let pool = pool();
    let values: Vec<u64> = (0..scaled(100_000, 500) as u64).collect();
    pool.install(|| {
        // map_init: per-piece state, results in order, init called at
        // least once and far fewer times than there are items.
        let inits = AtomicUsize::new(0);
        let tagged: Vec<(u64, u64)> = values
            .par_iter()
            .map_init(
                || {
                    inits.fetch_add(1, Ordering::Relaxed);
                    0u64
                },
                |seen, &x| {
                    *seen += 1;
                    (x, *seen)
                },
            )
            .collect();
        assert_eq!(tagged.iter().map(|t| t.0).collect::<Vec<_>>(), values);
        assert!(tagged.iter().all(|t| t.1 >= 1));
        let inits = inits.into_inner();
        assert!(
            inits >= 1 && (cfg!(miri) || inits < values.len() / 10),
            "{inits} inits"
        );

        // for_each_init visits every item once.
        let hits: Vec<AtomicUsize> = values.iter().map(|_| AtomicUsize::new(0)).collect();
        values
            .par_iter()
            .for_each_init(Vec::<u64>::new, |scratch, &x| {
                scratch.push(x);
                hits[usize::try_from(x).unwrap()].fetch_add(1, Ordering::Relaxed);
            });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));

        // fold then reduce, sum and collect.
        let expected: u64 = values.iter().sum();
        let folded = values.par_iter().fold(|| 0u64, |acc, &x| acc + x);
        assert_eq!(folded.reduce(|| 0, |a, b| a + b), expected);
        let sum: u64 = values.par_iter().fold(|| 0u64, |acc, &x| acc + x).sum();
        assert_eq!(sum, expected);
        let partials: Vec<Vec<u64>> = values
            .par_iter()
            .filter(|&&x| x % 7 == 0)
            .fold(Vec::new, |mut acc, &x| {
                acc.push(x);
                acc
            })
            .collect();
        let flat: Vec<u64> = partials.into_iter().flatten().collect();
        assert_eq!(
            flat,
            values
                .iter()
                .copied()
                .filter(|x| x % 7 == 0)
                .collect::<Vec<_>>()
        );
        let empty: [u64; 0] = [];
        assert_eq!(empty.par_iter().fold(|| 1u64, |a, _| a).count(), 0);
    });
}

#[test]
fn fallible_consumers_stop_on_the_first_error() {
    let pool = pool();
    let n = scaled(1_000_000, 2000);
    pool.install(|| {
        // try_for_each: Ok when nothing fails, an error and an early stop
        // when something does.
        let visited = AtomicUsize::new(0);
        let ok = (0..n).into_par_iter().try_for_each(|_| {
            visited.fetch_add(1, Ordering::Relaxed);
            Ok::<(), usize>(())
        });
        assert_eq!(ok, Ok(()));
        assert_eq!(visited.swap(0, Ordering::Relaxed), n);
        let failed = (0..n).into_par_iter().try_for_each(|i| {
            visited.fetch_add(1, Ordering::Relaxed);
            if i % (n / 4) == 7 { Err(i) } else { Ok(()) }
        });
        assert!(matches!(failed, Err(i) if i % (n / 4) == 7));
        if !cfg!(miri) {
            assert!(
                visited.into_inner() < n / 2,
                "try_for_each did not stop early"
            );
        }

        // try_reduce: errors from items and from `op`.
        let sum = (0..n as u64)
            .into_par_iter()
            .map(Ok::<u64, String>)
            .try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(sum, Ok((0..n as u64).sum()));
        let bad = (0..n)
            .into_par_iter()
            .map(|i| if i == n / 3 { Err(i) } else { Ok(i) })
            .try_reduce(|| 0, |a, b| Ok(a.max(b)));
        assert_eq!(bad, Err(n / 3));
        let overflow = (0..n as u64)
            .into_par_iter()
            .map(Ok::<u64, &str>)
            .try_reduce(
                || 0,
                |a, b| {
                    if a + b > 1000 {
                        Err("too big")
                    } else {
                        Ok(a + b)
                    }
                },
            );
        assert_eq!(overflow, Err("too big"));
        let empty: Result<u64, ()> = (0..0u64)
            .into_par_iter()
            .map(Ok)
            .try_reduce(|| 5, |a, b| Ok(a + b));
        assert_eq!(empty, Ok(5));

        // find_map_any / find_map_first.
        let first = (0..n)
            .into_par_iter()
            .find_map_first(|i| (i % 1000 == 999).then_some(i * 2));
        assert_eq!(first, Some(999 * 2));
        let any = (0..n)
            .into_par_iter()
            .find_map_any(|i| (i % 1000 == 999).then_some(i));
        assert!(any.is_some_and(|i| i % 1000 == 999));
        assert_eq!((0..n).into_par_iter().find_map_any(|_| None::<usize>), None);

        // Collecting into Result and Option keeps order.
        let all: Result<Vec<usize>, usize> = (0..n).into_par_iter().map(Ok).collect();
        assert_eq!(all.unwrap(), (0..n).collect::<Vec<_>>());
        let none_failed: Result<Vec<usize>, usize> = (0..n)
            .into_par_iter()
            .map(|i| if i == n - 1 { Err(i) } else { Ok(i) })
            .collect();
        assert_eq!(none_failed, Err(n - 1));
        let some: Option<Vec<usize>> = (0..n).into_par_iter().map(Some).collect();
        assert_eq!(some.map(|v| v.len()), Some(n));
        let none: Option<Vec<usize>> = (0..n)
            .into_par_iter()
            .map(|i| (i != 5).then_some(i))
            .collect();
        assert_eq!(none, None);
    });
}

#[test]
fn fallible_consumers_drop_owned_items_exactly_once() {
    let pool = pool();
    let n = scaled(3000, 130);
    let live = Arc::new(AtomicUsize::new(0));
    pool.install(|| {
        let failed = Tracked::many(n, &live).into_par_iter().try_for_each(|t| {
            if t.value == n / 2 {
                Err(t.value)
            } else {
                Ok(())
            }
        });
        assert_eq!(failed, Err(n / 2));
        assert_eq!(live.load(Ordering::Relaxed), 0);

        let failed = Tracked::many(n, &live)
            .into_par_iter()
            .map(|t| {
                if t.value == n / 3 {
                    Err(t.value)
                } else {
                    Ok(t.value)
                }
            })
            .try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(failed, Err(n / 3));
        assert_eq!(live.load(Ordering::Relaxed), 0);

        let collected: Result<Vec<Tracked>, usize> = Tracked::many(n, &live)
            .into_par_iter()
            .map(|t| {
                if t.value == n / 4 {
                    Err(t.value)
                } else {
                    Ok(t)
                }
            })
            .collect();
        assert_eq!(collected.map(|v| v.len()), Err(n / 4));
        assert_eq!(live.load(Ordering::Relaxed), 0);

        let collected: Result<Vec<Tracked>, usize> =
            Tracked::many(n, &live).into_par_iter().map(Ok).collect();
        assert_eq!(collected.as_ref().map(Vec::len), Ok(n));
        drop(collected);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn take_skip_and_step_by_match_sequential() {
    let pool = pool();
    let n = scaled(10_000, 300);
    let values: Vec<usize> = (0..n).collect();
    pool.install(|| {
        for k in [0, 1, 2, 7, n / 3, n - 1, n, n + 5] {
            let got: Vec<usize> = values.par_iter().copied().take(k).collect();
            assert_eq!(
                got,
                values.iter().copied().take(k).collect::<Vec<_>>(),
                "take {k}"
            );
            let got: Vec<usize> = values.par_iter().copied().skip(k).collect();
            assert_eq!(
                got,
                values.iter().copied().skip(k).collect::<Vec<_>>(),
                "skip {k}"
            );
            let got: Vec<(usize, usize)> = values.par_iter().copied().skip(k).enumerate().collect();
            assert_eq!(
                got,
                values
                    .iter()
                    .copied()
                    .skip(k)
                    .enumerate()
                    .collect::<Vec<_>>()
            );
            let got: Vec<(usize, usize)> = values.par_iter().copied().enumerate().skip(k).collect();
            assert_eq!(
                got,
                values
                    .iter()
                    .copied()
                    .enumerate()
                    .skip(k)
                    .collect::<Vec<_>>()
            );
        }
        for step in [1, 2, 3, 64, n - 1, n, n + 1] {
            let got: Vec<usize> = values.par_iter().copied().step_by(step).collect();
            assert_eq!(
                got,
                values.iter().copied().step_by(step).collect::<Vec<_>>(),
                "step {step}"
            );
            let sum: usize = (0..n).into_par_iter().step_by(step).sum();
            assert_eq!(sum, (0..n).step_by(step).sum::<usize>());
        }
        // Combined, and zipped (which truncates through every adapter).
        let got: Vec<usize> = values
            .par_iter()
            .copied()
            .skip(5)
            .step_by(3)
            .take(40)
            .collect();
        assert_eq!(
            got,
            values
                .iter()
                .copied()
                .skip(5)
                .step_by(3)
                .take(40)
                .collect::<Vec<_>>()
        );
        let got: Vec<(usize, usize)> = values
            .par_iter()
            .copied()
            .step_by(7)
            .zip(values.par_iter().copied().skip(11))
            .zip(0..25usize)
            .map(|(pair, _)| pair)
            .collect();
        let expected: Vec<(usize, usize)> = values
            .iter()
            .copied()
            .step_by(7)
            .zip(values.iter().copied().skip(11))
            .take(25)
            .collect();
        assert_eq!(got, expected);
        assert_eq!(
            values.par_iter().skip(10).position_first(|&x| x == 30),
            Some(20)
        );
    });
}

#[test]
fn index_adapters_drop_owned_items_exactly_once() {
    let pool = pool();
    let n = scaled(3000, 130);
    let live = Arc::new(AtomicUsize::new(0));
    pool.install(|| {
        let kept: Vec<Tracked> = Tracked::many(n, &live)
            .into_par_iter()
            .skip(10)
            .step_by(3)
            .take(30)
            .collect();
        assert_eq!(kept.len(), 30);
        assert_eq!(kept[1].value, 13);
        assert_eq!(live.load(Ordering::Relaxed), 30);
        drop(kept);
        assert_eq!(live.load(Ordering::Relaxed), 0);
        // Never driven.
        drop(Tracked::many(n, &live).into_par_iter().skip(7));
        drop(
            Tracked::many(n, &live)
                .into_par_iter()
                .take(7)
                .map(|t| t.value),
        );
        drop(Tracked::many(n, &live).into_par_iter().step_by(2));
        assert_eq!(live.load(Ordering::Relaxed), 0);
        // Skipping everything, then early exit.
        assert_eq!(
            Tracked::many(n, &live).into_par_iter().skip(n + 1).count(),
            0
        );
        let found = Tracked::many(n, &live)
            .into_par_iter()
            .skip(3)
            .find_first(|t| t.value == 100);
        assert_eq!(found.map(|t| t.value), Some(100));
        assert_eq!(live.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn flat_map_matches_sequential() {
    let pool = pool();
    let n = scaled(2000, 90);
    let words: Vec<String> = (0..n).map(|i| "ab".repeat(i % 5)).collect();
    pool.install(|| {
        // Inner ranges, vectors, slices and adapter chains, some empty.
        let got: Vec<usize> = (0..n).into_par_iter().flat_map(|i| i..i + i % 4).collect();
        let expected: Vec<usize> = (0..n).flat_map(|i| i..i + i % 4).collect();
        assert_eq!(got, expected);
        assert_eq!(
            (0..n).into_par_iter().flat_map(|i| vec![i; i % 3]).count(),
            (0..n).map(|i| i % 3).sum::<usize>()
        );
        let got: Vec<u8> = words
            .par_iter()
            .flat_map(|w| {
                w.as_bytes()
                    .par_iter()
                    .copied()
                    .filter(|&b| b == b'a')
                    .chain(vec![b'.'])
            })
            .collect();
        let expected: Vec<u8> = words
            .iter()
            .flat_map(|w| w.bytes().filter(|&b| b == b'a').chain(*b"."))
            .collect();
        assert_eq!(got, expected);
        // Any sequential iterator.
        let got: String = words.par_iter().flat_map_iter(|w| w.chars()).collect();
        assert_eq!(got, words.concat());
        // Nested, and searched in order.
        let pairs = (0..20u32)
            .into_par_iter()
            .flat_map(|a| (0..a).into_par_iter().flat_map(move |b| b..a));
        assert_eq!(
            pairs.clone().sum::<u32>(),
            (0..20)
                .flat_map(|a| (0..a).flat_map(move |b| b..a))
                .sum::<u32>()
        );
        assert_eq!(pairs.find_first(|&x| x == 7), Some(7));
        assert_eq!(
            (0..n)
                .into_par_iter()
                .flat_map(|i| [(i, 0), (i, 1), (i, 2)].to_vec())
                .find_first(|&(i, k)| i >= 40 && k == 1),
            Some((40, 1))
        );
    });
}

/// Every adapter and source, walked as the inner iterator of `flat_map`.
#[test]
fn flat_map_walks_every_kind_of_inner_iterator() {
    let pool = pool();
    let values: Vec<usize> = (0..23).collect();
    let v = &values;
    let token = CancelToken::new();
    /// Compares one inner chain, repeated three times, with its items.
    macro_rules! inner {
        ($inner:expr, $expected:expr) => {{
            let got: Vec<_> = (0..3u8).into_par_iter().flat_map(|_| $inner).collect();
            let expected: Vec<_> = (0..3).flat_map(|_| $expected).collect();
            assert_eq!(got, expected, stringify!($inner));
        }};
    }
    pool.install(|| {
        inner!(v.par_chunks(4), v.chunks(4));
        inner!(v.par_chunks_exact(4), v.as_chunks::<4>().0);
        inner!(v.par_windows(3), v.windows(3));
        inner!(v.par_iter().cloned(), v.iter().copied());
        inner!(v.par_iter().enumerate(), v.iter().enumerate());
        inner!(v.par_iter().zip(5..12u8), v.iter().zip(5..12u8));
        inner!(v.par_iter().take(5), v.iter().take(5));
        inner!(v.par_iter().skip(5), v.iter().skip(5));
        inner!(
            v.clone().into_par_iter().skip(5).take(9),
            v.clone().into_iter().skip(5).take(9)
        );
        inner!(v.par_iter().step_by(4), v.iter().step_by(4));
        inner!(v.par_iter().with_min_len(9), v.iter());
        inner!(v.par_iter().with_cancel(&token), v.iter());
        inner!(
            v.par_iter().filter_map(|&x| (x % 2 == 0).then_some(x)),
            v.iter().filter_map(|&x| (x % 2 == 0).then_some(x))
        );
        inner!(
            v.par_iter().map_init(|| 1, |one, x| x + *one),
            v.iter().map(|x| x + 1)
        );
        inner!(
            v.par_iter().fold(|| 0, |a, x| a + x),
            [v.iter().sum::<usize>()]
        );
        inner!(v.par_iter().rev(), v.iter().rev());
        inner!(v.par_iter().chain(&v[..3]), v.iter().chain(&v[..3]));
        inner!(v.iter().par_bridge(), v.iter());
        inner!(
            v.par_iter().flat_map_iter(|&x| 0..x),
            v.iter().flat_map(|&x| 0..x)
        );
        inner!(5..=5u8, 5..=5u8);
        inner!(7..7u8, 7..7u8);
    });
    let mut rows = vec![vec![1u32; 9]; 5];
    pool.install(|| {
        rows.par_iter_mut().flat_map(|r| r).for_each(|x| *x += 1);
        rows.par_iter_mut()
            .flat_map(|r| r.par_chunks_mut(2))
            .for_each(|c| c[0] *= 10);
    });
    for row in rows {
        assert_eq!(row, [20, 2, 20, 2, 20, 2, 20, 2, 20]);
    }
}

#[test]
fn chain_matches_sequential() {
    let pool = pool();
    let n = scaled(3000, 130);
    let a: Vec<usize> = (0..n).collect();
    let b: Vec<usize> = (0..n / 3).map(|x| x * 7).collect();
    let empty: Vec<usize> = Vec::new();
    pool.install(|| {
        for (a, b) in [
            (&a, &b),
            (&b, &a),
            (&empty, &a),
            (&a, &empty),
            (&empty, &empty),
        ] {
            let got: Vec<usize> = a.par_iter().chain(b).copied().collect();
            let expected: Vec<usize> = a.iter().chain(b).copied().collect();
            assert_eq!(got, expected);
            assert_eq!(a.par_iter().chain(b).len(), expected.len());
            // The indexed adapters and searches count across the seam.
            for (i, x) in a.par_iter().chain(b).enumerate().collect::<Vec<_>>() {
                assert_eq!(*x, expected[i]);
            }
            let middle = a.len().saturating_sub(5);
            for take in [0, 3, 10, expected.len() + 1] {
                assert_eq!(
                    a.par_iter()
                        .chain(b)
                        .skip(middle)
                        .take(take)
                        .collect::<Vec<_>>(),
                    a.iter()
                        .chain(b)
                        .skip(middle)
                        .take(take)
                        .collect::<Vec<_>>()
                );
            }
            assert_eq!(
                a.par_iter().chain(b).position_first(|&x| x == 14),
                expected.iter().position(|&x| x == 14)
            );
            // One side without indices.
            let got: Vec<&usize> = a.par_iter().filter(|x| *x % 3 == 0).chain(b).collect();
            let expected: Vec<&usize> = a.iter().filter(|x| *x % 3 == 0).chain(b).collect();
            assert_eq!(got, expected);
        }
        assert_eq!(
            (0..3u8)
                .into_par_iter()
                .chain(7..9u8)
                .chain(vec![1])
                .collect::<Vec<_>>(),
            [0, 1, 2, 7, 8, 1]
        );
        // A side without items is never asked for any.
        let inits = AtomicUsize::new(0);
        let sum = (0..0u32)
            .into_par_iter()
            .map_init(|| inits.fetch_add(1, Ordering::Relaxed), |_, x| x)
            .chain(0..100u32)
            .sum::<u32>();
        assert_eq!((sum, inits.into_inner()), (4950, 0));
    });
}

#[test]
#[should_panic(expected = "too long")]
fn chain_checks_the_combined_length() {
    let _ = (0..usize::MAX).into_par_iter().chain(0..2usize).count();
}

#[test]
#[allow(clippy::too_many_lines)] // one line per source and adapter
fn rev_matches_sequential() {
    let pool = pool();
    let n = scaled(3000, 130);
    let values: Vec<usize> = (0..n).map(|x| x * 3).collect();
    let v = &values;
    /// Compares a chain with the same chain on sequential iterators.
    macro_rules! same {
        ($par:expr, $seq:expr) => {
            assert_eq!(
                $par.collect::<Vec<_>>(),
                $seq.collect::<Vec<_>>(),
                stringify!($par)
            );
        };
    }
    pool.install(|| {
        same!(v.par_iter().rev(), v.iter().rev());
        same!(v.par_iter().rev().rev(), v.iter());
        same!(v.clone().into_par_iter().rev(), v.clone().into_iter().rev());
        same!((3..n).into_par_iter().rev(), (3..n).rev());
        same!((0..=255u8).into_par_iter().rev(), (0..=255u8).rev());
        same!((-9..0i128).into_par_iter().rev(), (-9..0i128).rev());
        same!((5..5u8).into_par_iter().rev(), (5..5u8).rev());
        same!(v.par_chunks(7).rev(), v.chunks(7).rev());
        same!(
            v.par_chunks_exact(7).rev(),
            v.as_chunks::<7>().0.iter().rev()
        );
        same!(v.par_windows(4).rev(), v.windows(4).rev());
        same!(
            v.par_iter().map(|x| x + 1).rev(),
            v.iter().map(|x| x + 1).rev()
        );
        same!(v.par_iter().copied().rev(), v.iter().copied().rev());
        same!(v.par_iter().cloned().rev(), v.iter().copied().rev());
        same!(
            v.par_iter().map_init(|| 1, |one, x| x + *one).rev(),
            v.iter().map(|x| x + 1).rev()
        );
        same!(v.par_iter().with_min_len(50).rev(), v.iter().rev());
        same!(v.par_iter().enumerate().rev(), v.iter().enumerate().rev());
        same!(v.par_iter().rev().enumerate(), v.iter().rev().enumerate());
        same!(v.par_iter().zip(3..50).rev(), v.iter().zip(3..50).rev());
        same!(v.par_iter().rev().zip(3..50), v.iter().rev().zip(3..50));
        same!(
            (3..50u8).into_par_iter().zip(v.par_iter().rev()),
            (3..50u8).zip(v.iter().rev())
        );
        same!(
            v.par_iter().chain(&v[..9]).rev(),
            v.iter().chain(&v[..9]).rev()
        );
        same!(
            v.par_iter().rev().chain(&v[..9]),
            v.iter().rev().chain(&v[..9])
        );
        for k in [0, 1, 2, 7, 64, n - 1, n, n + 1] {
            same!(v.par_iter().rev().take(k), v.iter().rev().take(k));
            same!(v.par_iter().rev().skip(k), v.iter().rev().skip(k));
            same!(v.par_iter().take(k).rev(), v.iter().take(k).rev());
            same!(v.par_iter().skip(k).rev(), v.iter().skip(k).rev());
            same!(
                v.par_iter().enumerate().rev().take(k).rev(),
                v.iter().enumerate().skip(n.saturating_sub(k))
            );
            same!(
                v.par_iter().zip(9..n).rev().take(k),
                v.iter().zip(9..n).rev().take(k)
            );
            same!(
                v.par_iter().chain(&v[..9]).rev().take(k),
                v.iter().chain(&v[..9]).rev().take(k)
            );
            same!(
                v.par_iter().map(|x| x + 1).with_min_len(3).rev().take(k),
                v.iter().map(|x| x + 1).rev().take(k)
            );
            same!(v.par_chunks(7).rev().take(k), v.chunks(7).rev().take(k));
            same!(v.par_windows(4).rev().take(k), v.windows(4).rev().take(k));
            same!((9..n).into_par_iter().rev().take(k), (9..n).rev().take(k));
            if k > 0 {
                same!(v.par_iter().rev().step_by(k), v.iter().rev().step_by(k));
                same!(v.par_iter().step_by(k).rev(), v.iter().step_by(k).rev());
                same!(
                    v.par_iter().step_by(k).rev().take(3),
                    v.iter().step_by(k).rev().take(3)
                );
            }
        }
        assert_eq!(v.par_iter().rev().position_first(|&x| x == 9), Some(n - 4));
        assert_eq!(
            v.par_iter().rev().find_first(|&&x| x % 2 == 0),
            v.iter().rev().find(|&&x| x % 2 == 0)
        );
        let mut order = vec![0; n];
        order
            .par_iter_mut()
            .rev()
            .enumerate()
            .for_each(|(i, x)| *x = i);
        order.par_chunks_mut(n).rev().for_each(<[usize]>::reverse);
        assert!(order.iter().enumerate().all(|(i, &x)| i == x));
        order.par_iter_mut().rev().take(3).for_each(|x| *x = 0);
        order.par_chunks_mut(5).rev().take(1).for_each(|c| c[0] = 1);
        assert_eq!(order[n - 5..], [1, n - 4, 0, 0, 0]);
    });
}

#[test]
fn par_bridge_yields_every_item_once() {
    let pool = pool();
    let n = scaled(5000, 150);
    pool.install(|| {
        // The order is unspecified.
        let mut got: Vec<usize> = (0..n).filter(|x| x % 3 == 0).par_bridge().collect();
        got.sort_unstable();
        assert_eq!(got, (0..n).step_by(3).collect::<Vec<_>>());
        assert_eq!(
            (0..n).par_bridge().map(|x| x * 2).sum::<usize>(),
            n * (n - 1)
        );
        assert_eq!(std::iter::empty::<u8>().par_bridge().count(), 0);
        assert_eq!(
            (0..n)
                .par_bridge()
                .chain(0..n)
                .chain((0..n).par_bridge())
                .count(),
            3 * n
        );
        // From inside another parallel call, and with a budget.
        let nested: usize = (0..8usize)
            .into_par_iter()
            .map(|_| (0..100usize).par_bridge().sum::<usize>())
            .sum();
        assert_eq!(nested, 8 * 4950);
        looma::with_max_threads(2, || assert_eq!((0..n).par_bridge().count(), n));
    });
    // Built outside the pool that runs it.
    let bridge = (0..n).par_bridge();
    assert_eq!(pool.install(|| bridge.count()), n);
}

#[test]
fn par_bridge_runs_items_in_parallel() {
    let pool = pool();
    // Each item waits for the other three, so this hangs on fewer threads.
    let barrier = std::sync::Barrier::new(4);
    pool.install(|| {
        (0..4).par_bridge().for_each(|_| {
            barrier.wait();
        });
    });
}

#[test]
fn par_bridge_does_not_read_ahead() {
    let pool = pool();
    let taken = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    pool.install(|| {
        (0..scaled(500, 60))
            .inspect(|_| {
                let ahead = taken.fetch_add(1, Ordering::SeqCst) - done.load(Ordering::SeqCst);
                // One item in each of the other threads at most.
                assert!(ahead <= 3, "{ahead} items were taken early");
            })
            .par_bridge()
            .for_each(|_| {
                done.fetch_add(1, Ordering::SeqCst);
            });
    });
}

#[test]
fn par_bridge_stops_early() {
    let pool = pool();
    pool.install(|| {
        // These never end unless every thread stops.
        assert!((0u64..).par_bridge().find_any(|&x| x == 500).is_some());
        assert!((0u64..).par_bridge().any(|x| x == 500));
        assert_eq!(
            (0u64..)
                .par_bridge()
                .try_for_each(|x| if x == 500 { Err(x) } else { Ok(()) }),
            Err(500)
        );
        let token = CancelToken::new();
        (0u64..).par_bridge().with_cancel(&token).for_each(|x| {
            if x == 500 {
                token.cancel();
            }
        });
        let in_closure = panic::catch_unwind(AssertUnwindSafe(|| {
            (0u64..)
                .par_bridge()
                .for_each(|x| assert!(x != 500, "boom"));
        }));
        assert!(in_closure.is_err());
        let in_iterator = panic::catch_unwind(AssertUnwindSafe(|| {
            (0u64..)
                .inspect(|&x| assert!(x != 500, "boom"))
                .par_bridge()
                .for_each(|_| {});
        }));
        assert!(in_iterator.is_err());
        assert_eq!((0..10).par_bridge().count(), 10);
    });
}

/// `next` runs under the bridge's lock. If it makes a parallel call of its
/// own, the thread may pick up another part of the same bridge meanwhile.
#[test]
fn par_bridge_over_an_iterator_that_runs_in_parallel() {
    let pool = pool();
    let rounds = scaled(40, 2);
    // Uneven pauses, so that threads run out of work and steal.
    let pause = |i: usize| std::thread::sleep(std::time::Duration::from_micros(i as u64 % 3 * 20));
    pool.install(|| {
        for _ in 0..rounds {
            let total: usize = (0..3usize)
                .into_par_iter()
                .map(|_| {
                    (0..12usize)
                        .inspect(|_| (0..6usize).into_par_iter().for_each(pause))
                        .par_bridge()
                        .map(|i| {
                            (0..6usize).into_par_iter().for_each(pause);
                            i
                        })
                        .sum::<usize>()
                })
                .sum();
            assert_eq!(total, 3 * 66);
        }
    });
}

#[test]
fn new_adapters_drop_owned_items_exactly_once() {
    let pool = pool();
    let n = scaled(2000, 130);
    let live = Arc::new(AtomicUsize::new(0));
    let many = |count| Tracked::many(count, &live).into_par_iter();
    let none_left = |what: &str| assert_eq!(live.load(Ordering::Relaxed), 0, "{what}");
    pool.install(|| {
        // Consumed.
        assert_eq!(many(n).rev().map(|t| t.value).max(), Some(n - 1));
        assert_eq!(many(n).chain(many(n)).count(), 2 * n);
        assert_eq!((0..50u8).into_par_iter().flat_map(|_| many(9)).count(), 450);
        assert_eq!(Tracked::many(n, &live).into_iter().par_bridge().count(), n);
        none_left("consumed");
        // Cut short at either end, also inside `flat_map`.
        assert_eq!(many(n).rev().take(5).rev().skip(2).count(), 3);
        assert_eq!(many(n).chain(many(n)).rev().take(n + 5).count(), n + 5);
        assert_eq!(many(n).step_by(7).rev().take(4).count(), 4);
        assert_eq!(many(n).rev().step_by(7).count(), n.div_ceil(7));
        let inner = |_| many(40).skip(3).rev().take(30).step_by(4).chain(many(2));
        assert_eq!((0..9u8).into_par_iter().flat_map(inner).count(), 9 * 10);
        none_left("cut short");
        // Never driven.
        drop(many(n).rev());
        drop(many(n).skip(3).rev().take(4));
        drop(many(n).chain(many(n)));
        drop(Tracked::many(n, &live).into_iter().par_bridge());
        none_left("never driven");
        // Early exits.
        let found = many(n).rev().find_first(|t| t.value == n / 2);
        assert_eq!(found.map(|t| t.value), Some(n / 2));
        assert!(many(n).chain(many(n)).any(|t| t.value == 5));
        assert!(
            (0..50u8)
                .into_par_iter()
                .flat_map(|_| many(9))
                .any(|t| t.value == 5)
        );
        let inner = |_| many(9).skip(1).rev();
        assert!(
            (0..50u8)
                .into_par_iter()
                .flat_map(inner)
                .any(|t| t.value == 5)
        );
        assert!(
            Tracked::many(n, &live)
                .into_iter()
                .par_bridge()
                .any(|t| t.value == 5)
        );
        none_left("early exit");
    });
}

#[test]
fn windows_exact_chunks_and_inclusive_ranges() {
    let pool = pool();
    let n = scaled(5000, 200);
    let values: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
    pool.install(|| {
        for size in [1, 2, 3, 100, n - 1, n, n + 1] {
            let got: Vec<&[u32]> = values.par_windows(size).collect();
            assert_eq!(
                got,
                values.windows(size).collect::<Vec<_>>(),
                "windows {size}"
            );
            let got: Vec<&[u32]> = values.par_windows(size).take(3).collect();
            assert_eq!(got, values.windows(size).take(3).collect::<Vec<_>>());
            let got: Vec<&[u32]> = values.par_chunks_exact(size).collect();
            assert_eq!(
                got,
                values.chunks_exact(size).collect::<Vec<_>>(),
                "chunks_exact {size}"
            );
        }
        let mut target = values.clone();
        target.par_chunks_exact_mut(3).for_each(|c| c.fill(0));
        let rest = values.len() % 3;
        assert!(target[..values.len() - rest].iter().all(|&x| x == 0));
        assert_eq!(
            &target[values.len() - rest..],
            &values[values.len() - rest..]
        );

        assert_eq!((0..=255u8).into_par_iter().count(), 256);
        assert_eq!(
            (-128..=127i8).into_par_iter().map(i32::from).sum::<i32>(),
            -128
        );
        assert_eq!((5..=5u64).into_par_iter().collect::<Vec<_>>(), [5]);
        #[allow(clippy::reversed_empty_ranges)]
        let empty = (6..=5u64).into_par_iter().count();
        assert_eq!(empty, 0);
        let big = u128::MAX - 10;
        assert_eq!((big..=u128::MAX).into_par_iter().count(), 11);
        assert_eq!((big..u128::MAX).into_par_iter().max(), Some(u128::MAX - 1));
        assert_eq!((-3..3i128).into_par_iter().sum::<i128>(), -3);
        assert_eq!(
            (1..=n as u64).into_par_iter().sum::<u64>(),
            (1..=n as u64).sum()
        );
    });
}

#[test]
fn collect_into_other_collections_extend_unzip_and_partition() {
    use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};

    let pool = pool();
    let n = scaled(10_000, 300);
    pool.install(|| {
        let map: HashMap<usize, usize> = (0..n).into_par_iter().map(|i| (i % 100, i)).collect();
        // Later pairs win, as with sequential collect.
        let expected: HashMap<usize, usize> = (0..n).map(|i| (i % 100, i)).collect();
        assert_eq!(map, expected);
        let set: HashSet<usize> = (0..n).into_par_iter().map(|i| i % 7).collect();
        assert_eq!(set.len(), 7);
        let tree: BTreeMap<usize, usize> = (0..n).into_par_iter().map(|i| (i, i * 2)).collect();
        assert_eq!(tree.len(), n);
        let tree_set: BTreeSet<usize> = (0..n).into_par_iter().filter(|i| i % 3 == 0).collect();
        assert_eq!(tree_set.first(), Some(&0));
        let heap: BinaryHeap<usize> = (0..n).into_par_iter().collect();
        assert_eq!(heap.peek(), Some(&(n - 1)));
        let deque: VecDeque<usize> = (0..n).into_par_iter().collect();
        assert!(deque.iter().copied().eq(0..n));
        let boxed: Box<[usize]> = (0..n).into_par_iter().collect();
        assert_eq!(boxed.len(), n);

        let words = ["par", "allel", " ", "strings"];
        let joined: String = words.par_iter().copied().collect();
        assert_eq!(joined, "parallel strings");
        let owned: String = words.par_iter().map(|w| w.to_uppercase()).collect();
        assert_eq!(owned, "PARALLEL STRINGS");
        let chars: String = joined
            .chars()
            .collect::<Vec<_>>()
            .into_par_iter()
            .filter(|c| *c != 'l')
            .collect();
        assert_eq!(chars, "parae strings");

        // par_extend, exact and filtered.
        let mut target = vec![usize::MAX; 3];
        target.par_extend((0..n).into_par_iter());
        target.par_extend((0..n).into_par_iter().filter(|i| i % 2 == 1));
        let mut expected = vec![usize::MAX; 3];
        expected.extend(0..n);
        expected.extend((0..n).filter(|i| i % 2 == 1));
        assert_eq!(target, expected);

        let (left, right): (Vec<usize>, VecDeque<String>) =
            (0..n).into_par_iter().map(|i| (i, i.to_string())).unzip();
        assert_eq!(left, (0..n).collect::<Vec<_>>());
        assert_eq!(
            right.back().map(String::as_str),
            Some((n - 1).to_string().as_str())
        );
        let (even, odd): (Vec<usize>, Vec<usize>) =
            (0..n).into_par_iter().partition(|i| i % 2 == 0);
        assert_eq!(even, (0..n).filter(|i| i % 2 == 0).collect::<Vec<_>>());
        assert_eq!(odd, (0..n).filter(|i| i % 2 == 1).collect::<Vec<_>>());
    });
}

#[test]
fn owned_items_are_moved_or_dropped_exactly_once() {
    let pool = pool();
    let n = scaled(3000, 130);
    let live = Arc::new(AtomicUsize::new(0));
    pool.install(|| {
        // Consumed by value.
        let total: usize = Tracked::many(n, &live)
            .into_par_iter()
            .map(|t| t.value)
            .sum();
        assert_eq!(total, n * (n - 1) / 2);
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Collected: still alive, then dropped with the vector.
        let kept: Vec<Tracked> = Tracked::many(n, &live)
            .into_par_iter()
            .filter(|t| t.value % 2 == 0)
            .collect();
        assert_eq!(live.load(Ordering::Relaxed), kept.len());
        assert_eq!(kept.len(), n.div_ceil(2));
        drop(kept);
        assert_eq!(live.load(Ordering::Relaxed), 0);

        let moved: Vec<Tracked> = Tracked::many(n, &live).into_par_iter().collect();
        assert!(moved.iter().enumerate().all(|(i, t)| t.value == i));
        drop(moved);
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Never driven.
        drop(Tracked::many(n, &live).into_par_iter().map(|t| t.value));
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Early exit drops the rest.
        let found = Tracked::many(n, &live)
            .into_par_iter()
            .find_any(|t| t.value == n / 2);
        assert_eq!(found.map(|t| t.value), Some(n / 2));
        assert_eq!(live.load(Ordering::Relaxed), 0);
        assert!(
            Tracked::many(n, &live)
                .into_par_iter()
                .any(|t| t.value == 3)
        );
        assert_eq!(live.load(Ordering::Relaxed), 0);
        let first = Tracked::many(n, &live)
            .into_par_iter()
            .find_first(|t| t.value % 50 == 49);
        assert_eq!(first.map(|t| t.value), Some(49));
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // The longer side of a zip is cut down.
        let pairs = Tracked::many(n, &live)
            .into_par_iter()
            .zip(Tracked::many(n / 3, &live))
            .count();
        assert_eq!(pairs, n / 3);
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Cancellation drops what it skips.
        let token = CancelToken::new();
        token.cancel();
        assert_eq!(
            Tracked::many(n, &live)
                .into_par_iter()
                .with_cancel(&token)
                .count(),
            0
        );
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Zero-sized items.
        assert_eq!(vec![(); n].into_par_iter().count(), n);
        let units: Vec<()> = vec![(); n].into_par_iter().collect();
        assert_eq!(units.len(), n);
    });
}

#[test]
fn early_exit_consumers_agree_with_sequential() {
    let pool = pool();
    let n = scaled(50_000, 700);
    let values: Vec<usize> = (0..n).collect();
    pool.install(|| {
        for target in [0, 1, 63, 64, 65, n / 3, n / 2, n - 1] {
            assert_eq!(values.par_iter().find_any(|&&x| x == target), Some(&target));
            assert_eq!(
                values.par_iter().position_any(|&x| x == target),
                Some(target)
            );
            assert_eq!(
                values.par_iter().find_first(|&&x| x >= target),
                Some(&target)
            );
            assert_eq!(
                values.par_iter().position_first(|&x| x >= target),
                Some(target)
            );
            assert!(values.par_iter().any(|&x| x == target));
            assert!(!values.par_iter().all(|&x| x != target));
        }
        assert_eq!(values.par_iter().find_any(|&&x| x == n), None);
        assert_eq!(values.par_iter().find_first(|&&x| x == n), None);
        assert_eq!(values.par_iter().position_first(|&x| x == n), None);
        assert!(!values.par_iter().any(|&x| x == n));
        assert!(values.par_iter().all(|&x| x < n));
        assert!((0..0usize).into_par_iter().all(|_| false));
        assert!(!(0..0usize).into_par_iter().any(|_| true));

        // First among many matches, through a filter.
        let first = values
            .par_iter()
            .filter(|&&x| x % 2 == 1)
            .find_first(|&&x| x % 5 == 0);
        assert_eq!(
            first,
            values
                .iter()
                .filter(|&&x| x % 2 == 1)
                .find(|&&x| x % 5 == 0)
        );
        let found = values.par_iter().find_any(|&&x| x % 97 == 13).unwrap();
        assert_eq!(found % 97, 13);
    });
}

#[test]
fn early_exit_skips_most_of_the_work() {
    if cfg!(miri) {
        return;
    }
    let pool = pool();
    let n = 4_000_000usize;
    let calls = AtomicUsize::new(0);
    pool.install(|| {
        let found = (0..n).into_par_iter().find_any(|&x| {
            calls.fetch_add(1, Ordering::Relaxed);
            x % (n / 4) == 5
        });
        assert!(found.is_some());
    });
    assert!(calls.into_inner() < n / 100, "find_any did not stop early");
}

#[test]
fn cancellation_stops_loops_and_iterators() {
    let pool = pool();
    let n = scaled(2_000_000, 5000);

    let token = CancelToken::new();
    let visited = AtomicUsize::new(0);
    let finished = pool.for_each_range_cancellable(0..n, &token, |piece| {
        visited.fetch_add(piece.len(), Ordering::Relaxed);
        token.cancel();
    });
    assert!(!finished);
    assert!(visited.into_inner() < n);

    token.reset();
    assert!(!token.is_cancelled());
    let visited = AtomicUsize::new(0);
    assert!(pool.for_each_range_cancellable(0..n, &token, |piece| {
        visited.fetch_add(piece.len(), Ordering::Relaxed);
    }));
    assert_eq!(visited.into_inner(), n);

    let seen = AtomicUsize::new(0);
    pool.install(|| {
        (0..n).into_par_iter().with_cancel(&token).for_each(|i| {
            seen.fetch_add(1, Ordering::Relaxed);
            if i == n / 2 {
                token.cancel();
            }
        });
    });
    assert!(token.is_cancelled());
    assert!(seen.into_inner() < n);

    // A token cancelled from another thread.
    let token = CancelToken::new();
    std::thread::scope(|scope| {
        scope.spawn(|| token.cancel());
        pool.install(|| {
            while (0..1000usize).into_par_iter().with_cancel(&token).count() == 1000 {
                std::hint::spin_loop();
            }
        });
    });
}

#[test]
fn pool_selection_follows_install_and_nesting() {
    let two = ThreadPool::builder().num_threads(2).build().unwrap();
    let three = ThreadPool::builder().num_threads(3).build().unwrap();
    assert_eq!(two.install(looma::current_num_threads), 2);
    assert_eq!(three.install(|| two.install(looma::current_num_threads)), 2);
    assert_eq!(
        three.install(|| {
            let inner = two.install(looma::current_num_threads);
            (inner, looma::current_num_threads())
        }),
        (2, 3)
    );
    // Inside a parallel closure, the enclosing pool is the current one,
    // even when another pool was installed around the call.
    two.install(|| {
        three.for_each_index(0..6, |_| assert_eq!(looma::current_num_threads(), 3));
        assert_eq!(looma::current_num_threads(), 2);
    });
    // Nested iterators run on the enclosing pool and stay correct.
    let n = scaled(200, 20);
    let total: usize = three.install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| (0..n).into_par_iter().map(|j| i * j).sum::<usize>())
            .sum()
    });
    assert_eq!(total, (n * (n - 1) / 2).pow(2));
    // A panic inside `install` restores the previous pool.
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        two.install(|| three.install(|| panic!("boom")));
    }));
    assert!(result.is_err());
    assert_eq!(two.install(looma::current_num_threads), 2);
}

#[test]
fn panics_propagate_and_the_pool_recovers() {
    let pool = pool();
    let live = Arc::new(AtomicUsize::new(0));
    for _ in 0..scaled(20, 3) {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.install(|| {
                Tracked::many(500, &live).into_par_iter().for_each(|t| {
                    assert!(t.value != 250, "boom");
                });
            });
        }));
        assert!(result.is_err());
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.install(|| {
                (0..500usize)
                    .into_par_iter()
                    .map(|x| 10 / (x % 100))
                    .collect::<Vec<_>>()
            })
        }));
        assert!(result.is_err());
        assert_eq!(
            pool.install(|| (0..100usize).into_par_iter().sum::<usize>()),
            4950
        );
    }
}

#[test]
fn runs_on_the_global_pool_by_default() {
    let n = scaled(10_000, 100);
    assert_eq!((0..n).into_par_iter().filter(|x| x % 2 == 0).count(), n / 2);
    let mut values = vec![0usize; n];
    values.par_iter_mut().enumerate().for_each(|(i, v)| *v = i);
    assert_eq!(
        values.par_iter().position_first(|&v| v == n - 1),
        Some(n - 1)
    );
}

#[test]
fn parallel_sorts_match_sequential() {
    let pool = pool();
    let n = scaled(300_000, 400);
    let scrambled: Vec<(u32, u32)> = (0..n)
        .map(|i| {
            let i = u32::try_from(i).unwrap();
            // Many equal keys, to check stability.
            ((i.wrapping_mul(2_654_435_761) >> 7) % 1000, i)
        })
        .collect();
    pool.install(|| {
        let mut stable = scrambled.clone();
        stable.par_sort_by_key(|&(key, _)| key);
        let mut expected = scrambled.clone();
        expected.sort_by_key(|&(key, _)| key);
        assert_eq!(
            stable, expected,
            "stable sort must keep equal keys in order"
        );

        let mut unstable = scrambled.clone();
        unstable.par_sort_unstable();
        let mut expected = scrambled.clone();
        expected.sort_unstable();
        assert_eq!(unstable, expected);

        let mut by_key = scrambled.clone();
        by_key.par_sort_unstable_by_key(|&(key, _)| std::cmp::Reverse(key));
        assert!(by_key.windows(2).all(|w| w[0].0 >= w[1].0));

        for len in [0u64, 1, 2, 3, 8191, 8192, 8193, 20_001] {
            let mut values: Vec<u64> = (0..len).rev().map(|x| x % 97).collect();
            let mut sorted = values.clone();
            sorted.sort_unstable();
            let mut other = values.clone();
            values.par_sort();
            other.par_sort_unstable();
            assert_eq!(values, sorted, "len {len}");
            assert_eq!(other, sorted, "len {len}");
        }
    });
    // Strings, on a one-thread pool and on the global pool.
    let mut words: Vec<String> = (0..scaled(20_000, 100))
        .map(|i| format!("w{}", i * 7919 % 10_007))
        .collect();
    let mut expected = words.clone();
    expected.sort();
    let one = ThreadPool::builder().num_threads(1).build().unwrap();
    let mut copy = words.clone();
    one.install(|| copy.par_sort());
    assert_eq!(copy, expected);
    words.par_sort();
    assert_eq!(words, expected);
}
