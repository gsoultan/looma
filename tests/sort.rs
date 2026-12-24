// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel sorts of slices long enough to be partitioned and merged by
//! several threads, checked against the standard library's sorts.

use std::cell::Cell;
use std::cmp::Ordering;
use std::panic::{self, AssertUnwindSafe};

use looma::ThreadPool;
use looma::prelude::*;

/// Enough for four threads to share the first partition.
const LEN: usize = 280_000;

/// A deterministic stream of scrambled numbers.
fn random() -> impl FnMut() -> u64 {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

fn on_pools(check: impl Fn() + Sync) {
    for threads in [3, 4] {
        let pool = ThreadPool::builder().num_threads(threads).build().unwrap();
        pool.install(&check);
    }
}

/// Inputs that quicksorts and merges find easy, hard or degenerate.
fn patterns(len: usize) -> Vec<(&'static str, Vec<u64>)> {
    let mut next = random();
    let n = len as u64;
    let mut swapped: Vec<u64> = (0..n).collect();
    for i in (0..len).step_by(100) {
        swapped.swap(i, len - 1 - i / 2);
    }
    let mut late = (0..n).collect::<Vec<_>>();
    late[len - 1] = 0;
    let mut wide = (0..n).map(|_| next() % n).collect::<Vec<_>>();
    // Runs that interleave at one end only.
    for value in &mut wide[..len / 2] {
        *value = *value / 10 + n;
    }
    vec![
        ("random", (0..n).map(|_| next()).collect()),
        ("ascending", (0..n).collect()),
        ("descending", (0..n).rev().collect()),
        ("all equal", vec![7; len]),
        ("two values", (0..n).map(|_| next() % 2).collect()),
        ("16 values", (0..n).map(|_| next() % 16).collect()),
        (
            "mostly equal",
            (0..n)
                .map(|_| if next() % 10 < 8 { 7 } else { next() % 100 })
                .collect(),
        ),
        (
            "one outlier",
            (0..n).map(|i| u64::from(i != n / 2)).collect(),
        ),
        ("nearly sorted", swapped),
        ("last out of place", late),
        ("half shifted", wide),
        ("organ pipe", (0..n).map(|i| i.min(n - i)).collect()),
        ("sawtooth", (0..n).map(|i| i % 1000).collect()),
        ("two runs", (0..n).map(|i| (i * 2) % (n + 1)).collect()),
    ]
}

#[test]
fn every_pattern_and_length() {
    let inputs: Vec<_> = [8_193, 131_072, LEN + 1]
        .into_iter()
        .flat_map(patterns)
        .collect();
    on_pools(|| {
        for (name, input) in &inputs {
            let mut expected = input.clone();
            expected.sort_unstable();
            let mut values = input.clone();
            values.par_sort_unstable();
            assert!(values == expected, "unstable, {name}, {}", input.len());
            let mut values = input.clone();
            values.par_sort();
            assert!(values == expected, "stable, {name}, {}", input.len());
        }
    });
}

/// Sorted input with strays: few and many, scattered and in clusters, too
/// large and too small, at the ends and in the middle.
#[test]
fn nearly_sorted_input() {
    let mut next = random();
    let mut inputs = Vec::new();
    for len in [8_193_u64, 70_001, LEN as u64] {
        let ordered: Vec<u64> = (0..len).map(|i| i / 3).collect();
        let mut swapped = |every: u64| {
            let mut values = ordered.clone();
            for _ in 0..len.div_ceil(every) {
                let a = usize::try_from(next() % len).unwrap();
                let b = usize::try_from(next() % len).unwrap();
                values.swap(a, b);
            }
            values
        };
        for every in [len, 10_000, 1_000, 100, 30, 10, 5, 2] {
            let values = swapped(every);
            inputs.push((format!("1 in {every} swapped"), values.clone()));
            let reversed = values.into_iter().rev().collect();
            inputs.push((format!("1 in {every} swapped, reversed"), reversed));
        }
        for start in [0, len / 4, len / 2, len - 50] {
            for stray in [0, len] {
                let mut values = ordered.clone();
                let start = usize::try_from(start).unwrap();
                values[start..start + 50].fill(stray);
                inputs.push((format!("50 times {stray} at {start}"), values));
            }
            let mut values = ordered.clone();
            let start = usize::try_from(start).unwrap();
            for value in &mut values[start..start + 50] {
                *value = next() % len;
            }
            inputs.push((format!("50 random items at {start}"), values));
        }
    }
    on_pools(|| {
        for (name, input) in &inputs {
            let mut expected = input.clone();
            expected.sort_unstable();
            let mut values = input.clone();
            values.par_sort_unstable();
            assert!(values == expected, "{name}, {}", input.len());
        }
    });
}

/// Input in which every item is close to its place, and input that only
/// looks like that at the pairs the sort may check first.
#[test]
fn locally_shuffled_input() {
    let mut next = random();
    let mut inputs = Vec::new();
    for len in [8_193_u64, 70_001, LEN as u64] {
        for distance in [2, 10, 100, 3_000, len / 2] {
            let mut values: Vec<u64> = (0..len).map(|i| i + next() % distance).collect();
            inputs.push((format!("within {distance}"), values.clone()));
            values.reverse();
            inputs.push((format!("within {distance}, reversed"), values.clone()));
            // One long stretch that has nothing to do with the rest.
            let half = values.len() / 2;
            for value in &mut values[half + 1..half + 2_000] {
                *value = next() % len;
            }
            inputs.push((format!("within {distance}, disturbed"), values));
        }
        // Runs far shorter than the stretches between checked pairs.
        for run in [6, 40, 300] {
            let values = (0..len).map(|i| i % run * len + i / run).collect();
            inputs.push((format!("runs of {run}"), values));
        }
    }
    on_pools(|| {
        for (name, input) in &inputs {
            let mut expected = input.clone();
            expected.sort_unstable();
            let mut values = input.clone();
            values.par_sort_unstable();
            assert!(values == expected, "unstable, {name}, {}", input.len());
            let mut values = input.clone();
            values.par_sort();
            assert!(values == expected, "stable, {name}, {}", input.len());
        }
    });
}

#[test]
fn stable_keeps_the_order_of_equal_items() {
    let mut inputs = patterns(LEN);
    for (_, input) in &mut inputs {
        for value in input {
            *value %= 1000;
        }
    }
    on_pools(|| {
        for (name, input) in &inputs {
            let mut values: Vec<(u64, usize)> = input.iter().copied().zip(0..).collect();
            values.par_sort_by_key(|&(key, _)| key);
            assert!(values.is_sorted(), "{name}");
        }
    });
}

/// Checks both sorts of `input` against the standard library's.
fn check_sorts<T: Ord + Clone + Send + Sync>(input: &[T]) {
    let mut expected = input.to_vec();
    expected.sort();
    on_pools(|| {
        let mut values = input.to_vec();
        values.par_sort_unstable();
        assert!(values == expected);
        let mut values = input.to_vec();
        values.par_sort();
        assert!(values == expected);
    });
}

#[test]
fn items_of_every_size() {
    let mut next = random();
    let large: Vec<[u64; 9]> = (0..LEN).map(|_| [next() % 100_000; 9]).collect();
    let bytes: Vec<u8> = (0..LEN).map(|_| next().to_le_bytes()[0]).collect();
    let words: Vec<String> = (0..LEN / 2).map(|_| format!("{:x}", next())).collect();
    check_sorts(&large);
    check_sorts(&bytes);
    check_sorts(&words);
    check_sorts(&[(); LEN]);
}

/// The comparison may change items that are not `Sync`, so no two threads
/// may look at the same one at once.
#[test]
fn items_need_not_be_sync() {
    let mut next = random();
    let input: Vec<u64> = (0..LEN).map(|_| next()).collect();
    let mut expected = input.clone();
    expected.sort_unstable();
    on_pools(|| {
        let make = || {
            input
                .iter()
                .map(|&v| (v, Cell::new(0u32)))
                .collect::<Vec<_>>()
        };
        let compare = |a: &(u64, Cell<u32>), b: &(u64, Cell<u32>)| {
            a.1.set(a.1.get() + 1);
            b.1.set(b.1.get() + 1);
            a.0.cmp(&b.0)
        };
        let mut unstable = make();
        unstable.par_sort_unstable_by(compare);
        assert!(
            unstable
                .iter()
                .map(|item| item.0)
                .eq(expected.iter().copied())
        );
        let mut stable = make();
        stable.par_sort_by(compare);
        assert!(
            stable
                .iter()
                .map(|item| item.0)
                .eq(expected.iter().copied())
        );
    });
}

/// A comparison that panics or contradicts itself may leave any order, but
/// must not lose or duplicate an item.
#[test]
fn bad_comparisons_keep_every_item() {
    let mut next = random();
    let input: Vec<String> = (0..LEN / 2).map(|_| format!("{:x}", next())).collect();
    let mut expected = input.clone();
    expected.sort_unstable();
    let poison = &expected[expected.len() / 3];
    let panicking = |a: &String, b: &String| {
        assert!(a != poison && b != poison, "poisoned comparison");
        a.cmp(b)
    };
    // Not an order at all, but the same answer every time.
    let inconsistent = |a: &String, b: &String| {
        let mix = |s: &String| s.bytes().fold(0u32, |h, b| h * 31 % 65_521 + u32::from(b));
        match (mix(a) * 7 + mix(b)) % 3 {
            0 => Ordering::Less,
            1 => Ordering::Equal,
            _ => Ordering::Greater,
        }
    };
    on_pools(|| {
        let check = |sort: &dyn Fn(&mut Vec<String>), must_panic: bool| {
            let mut values = input.clone();
            let result = panic::catch_unwind(AssertUnwindSafe(|| sort(&mut values)));
            assert!(result.is_err() || !must_panic);
            values.sort_unstable();
            assert!(values == expected, "items were lost or duplicated");
        };
        check(&|v| v.par_sort_unstable_by(panicking), true);
        check(&|v| v.par_sort_by(panicking), true);
        // The standard sorts may notice the contradiction and panic.
        check(&|v| v.par_sort_unstable_by(inconsistent), false);
        check(&|v| v.par_sort_by(inconsistent), false);
    });
}
