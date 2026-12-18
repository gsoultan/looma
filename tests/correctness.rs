// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Behavioural tests for every public operation.

use std::sync::atomic::{AtomicUsize, Ordering};

use looma::ThreadPool;

/// Shrinks a problem size under Miri, which is orders of magnitude slower.
fn size(n: usize) -> usize {
    if cfg!(miri) { n.min(200) } else { n }
}

fn pools() -> impl Iterator<Item = ThreadPool> {
    [1, 2, 3, 4, 8]
        .into_iter()
        .map(|n| ThreadPool::builder().num_threads(n).build().unwrap())
}

#[test]
fn for_each_index_visits_every_index_exactly_once() {
    for pool in pools() {
        for len in [0, 1, 2, 3, 17, 1000, 100_003].map(size) {
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            pool.for_each_index(0..len, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "threads={} len={len}",
                pool.num_threads()
            );
        }
    }
}

#[test]
fn for_each_index_respects_range_offset() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let total = AtomicUsize::new(0);
    pool.for_each_index(500..1500, |i| {
        total.fetch_add(i, Ordering::Relaxed);
    });
    assert_eq!(total.into_inner(), (500..1500).sum());
}

#[test]
fn for_each_range_pieces_are_disjoint_and_cover() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let len = size(10_000);
    let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
    pool.for_each_range(0..len, |piece| {
        assert!(!piece.is_empty());
        for i in piece {
            hits[i].fetch_add(1, Ordering::Relaxed);
        }
    });
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
}

#[test]
fn for_each_mut_updates_every_element() {
    for pool in pools() {
        let mut values: Vec<usize> = (0..size(50_000)).collect();
        pool.for_each_mut(&mut values, |v| *v = *v * 2 + 1);
        assert!(values.iter().enumerate().all(|(i, &v)| v == i * 2 + 1));
    }
}

#[test]
fn for_each_subslice_mut_reports_offsets() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let mut values = vec![0usize; size(10_000)];
    pool.for_each_subslice_mut(&mut values, |offset, piece| {
        for (k, v) in piece.iter_mut().enumerate() {
            *v = offset + k;
        }
    });
    assert!(values.iter().enumerate().all(|(i, &v)| v == i));
}

#[test]
fn for_each_reads_every_element() {
    let pool = ThreadPool::builder().num_threads(3).build().unwrap();
    let values: Vec<usize> = (0..size(12_345)).collect();
    let total = AtomicUsize::new(0);
    pool.for_each(&values, |&v| {
        total.fetch_add(v, Ordering::Relaxed);
    });
    assert_eq!(total.into_inner(), values.iter().sum());
}

#[test]
fn map_reduce_matches_sequential() {
    for pool in pools() {
        for len in [0usize, 1, 5, 999, 123_457].map(size) {
            let expected: u64 = (0..len as u64).map(|i| i * i % 7).sum();
            let got = pool.map_reduce(0..len, || 0u64, |i| (i as u64).pow(2) % 7, |a, b| a + b);
            assert_eq!(got, expected, "threads={} len={len}", pool.num_threads());
        }
    }
}

#[test]
fn map_reduce_of_empty_range_is_identity() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    assert_eq!(pool.map_reduce(5..5, || 42, |_| 0, |a, b| a + b), 42);
}

#[test]
fn fold_reduce_supports_non_copy_accumulators() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let mut all = pool.fold_reduce(
        0..1000,
        Vec::new,
        |mut acc, piece| {
            acc.extend(piece);
            acc
        },
        |mut a, mut b| {
            a.append(&mut b);
            a
        },
    );
    all.sort_unstable();
    assert_eq!(all, (0..1000).collect::<Vec<_>>());
}

#[test]
fn join_returns_both_results() {
    for pool in pools() {
        let (a, b) = pool.join(|| (0..100).sum::<u32>(), || String::from("done"));
        assert_eq!((a, b.as_str()), (4950, "done"));
    }
}

#[test]
fn join_moves_non_sync_values() {
    let pool = ThreadPool::builder().num_threads(2).build().unwrap();
    let cell = std::cell::Cell::new(5);
    let (a, b) = pool.join(move || cell.get(), || 6);
    assert_eq!(a + b, 11);
}

#[test]
fn run_all_runs_each_task_once() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let mut counts = vec![0u32; 100];
    let mut tasks: Vec<_> = counts.iter_mut().map(|c| move || *c += 1).collect();
    pool.run_all(&mut tasks);
    drop(tasks);
    assert!(counts.iter().all(|&c| c == 1));
}

#[test]
fn broadcast_reaches_every_participant() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let seen: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
    pool.broadcast(|ctx| {
        assert_eq!(ctx.num_participants(), 4);
        seen[ctx.index()].fetch_add(1, Ordering::Relaxed);
    });
    assert!(seen.iter().all(|s| s.load(Ordering::Relaxed) == 1));
}

#[test]
fn nested_calls_of_every_kind_are_correct() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let total = AtomicUsize::new(0);
    pool.for_each_index(0..8, |outer| {
        let inner = pool.map_reduce(0..100, || 0, |i| i, |a, b| a + b);
        pool.broadcast(|ctx| assert_eq!(ctx.num_participants(), 1));
        let (x, y) = pool.join(|| outer, || inner);
        total.fetch_add(x + y, Ordering::Relaxed);
    });
    assert_eq!(total.into_inner(), (0..8).sum::<usize>() + 8 * 4950);
}

#[test]
fn concurrent_submitters_share_one_pool() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..if cfg!(miri) { 5 } else { 200 } {
                    let sum = pool.map_reduce(0..1000, || 0, |i| i, |a, b| a + b);
                    assert_eq!(sum, 499_500);
                }
            });
        }
    });
}

#[test]
fn a_call_from_another_thread_does_not_wait_for_a_busy_pool() {
    use std::sync::atomic::AtomicBool;

    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    let other_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        // Holds the pool until the other thread's calls have finished.
        scope.spawn(|| {
            pool.for_each_index(0..4, |_| {
                while !other_done.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            });
        });
        scope.spawn(|| {
            // Give the first call a moment to start; correctness does not
            // depend on it.
            std::thread::sleep(std::time::Duration::from_millis(10));
            let n = size(100_000);
            for _ in 0..3 {
                let sum = pool.map_reduce(0..n, || 0, |i| i, |a, b| a + b);
                assert_eq!(sum, n * (n - 1) / 2);
                let (a, b) = pool.join(|| 1, || 2);
                assert_eq!((a, b), (1, 2));
                let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                pool.for_each_index(0..n, |i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            }
            other_done.store(true, Ordering::Release);
        });
    });
}

#[test]
fn concurrent_submitters_with_mixed_calls() {
    let pool = ThreadPool::builder().num_threads(4).build().unwrap();
    std::thread::scope(|scope| {
        for t in 0..6 {
            let pool = &pool;
            scope.spawn(move || {
                for round in 0..if cfg!(miri) { 3 } else { 100 } {
                    let n = [10, 1000, size(50_000)][(t + round) % 3];
                    let sum =
                        pool.fold_reduce(0..n, || 0, |acc, r| acc + r.sum::<usize>(), |a, b| a + b);
                    assert_eq!(sum, n * (n - 1) / 2);
                    let nested = pool.map_reduce(
                        0..8,
                        || 0,
                        |r| pool.map_reduce(0..n, || 0, |i| i + r, |a, b| a + b),
                        |a, b| a + b,
                    );
                    assert_eq!(nested, 8 * (n * (n - 1) / 2) + n * 28);
                    let det = pool.map_reduce_deterministic(0..n, 64, || 0, |i| i, |a, b| a + b);
                    assert_eq!(det, n * (n - 1) / 2);
                }
            });
        }
    });
}

#[test]
fn many_back_to_back_rounds() {
    let pool = ThreadPool::builder()
        .num_threads(4)
        .spin_duration(std::time::Duration::ZERO)
        .yield_iterations(0)
        .build()
        .unwrap();
    for round in 0..size(2_000) {
        let sum = pool.map_reduce(0..64, || 0, |i| i + round, |a, b| a + b);
        assert_eq!(sum, 2016 + 64 * round);
    }
}

#[test]
fn global_pool_free_functions() {
    assert!(looma::current_num_threads() >= 1);
    let sum = looma::map_reduce(0..100, || 0, |i| i, |a, b| a + b);
    assert_eq!(sum, 4950);
    let (a, b) = looma::join(|| 1, || 2);
    assert_eq!(a + b, 3);
    let mut v = vec![1; 10];
    looma::for_each_mut(&mut v, |x| *x += 1);
    assert_eq!(v, vec![2; 10]);
}

#[test]
fn build_global_after_use_fails() {
    let _ = looma::current_num_threads();
    let err = ThreadPool::builder()
        .num_threads(2)
        .build_global()
        .unwrap_err();
    assert!(matches!(
        err,
        looma::BuildError::GlobalPoolAlreadyInitialized
    ));
}

#[test]
fn pool_drops_cleanly_while_parked() {
    let pool = ThreadPool::builder()
        .num_threads(4)
        .spin_duration(std::time::Duration::ZERO)
        .build()
        .unwrap();
    pool.for_each_index(0..100, |_| {});
    std::thread::sleep(std::time::Duration::from_millis(20));
    drop(pool);
}

/// Loops longer than `u32::MAX` items run in several rounds. Summing only
/// the piece lengths keeps this fast while every round still runs.
#[cfg(all(target_pointer_width = "64", not(miri)))]
#[test]
fn loops_longer_than_u32_max_run_in_several_rounds() {
    let len = (1usize << 33) + 12_345;
    for pool in pools() {
        let covered = pool.fold_reduce(
            0..len,
            || 0usize,
            |acc, piece| acc + piece.len(),
            |a, b| a + b,
        );
        assert_eq!(covered, len);
        // Pieces must stay inside the range and must not overlap.
        let max_end = AtomicUsize::new(0);
        let pieces = AtomicUsize::new(0);
        pool.for_each_range(5..len, |piece| {
            assert!(piece.start >= 5 && piece.end <= len && !piece.is_empty());
            max_end.fetch_max(piece.end, Ordering::Relaxed);
            pieces.fetch_add(piece.len(), Ordering::Relaxed);
        });
        assert_eq!(pieces.into_inner(), len - 5);
        assert_eq!(max_end.into_inner(), len);
    }
}

#[test]
fn thread_names_and_start_and_exit_handlers() {
    use std::sync::{Arc, Mutex};

    let started = Arc::new(Mutex::new(Vec::new()));
    let exited = Arc::new(AtomicUsize::new(0));
    let pool = {
        let started = Arc::clone(&started);
        let exited = Arc::clone(&exited);
        ThreadPool::builder()
            .num_threads(4)
            .thread_name(|i| format!("worker #{i}"))
            .start_handler(move |i| started.lock().unwrap().push(i))
            .exit_handler(move |_| {
                exited.fetch_add(1, Ordering::Relaxed);
            })
            .build()
            .unwrap()
    };
    let names = Mutex::new(Vec::new());
    pool.broadcast(|ctx| {
        if ctx.index() > 0 {
            let name = std::thread::current().name().map(str::to_owned);
            names.lock().unwrap().push((ctx.index(), name));
        }
    });
    let mut names = names.into_inner().unwrap();
    names.sort();
    assert_eq!(
        names,
        (1..4)
            .map(|i| (i, Some(format!("worker #{i}"))))
            .collect::<Vec<_>>()
    );
    // Every worker ran its start handler before taking part in the call.
    let mut seen = started.lock().unwrap().clone();
    seen.sort_unstable();
    assert_eq!(seen, [1, 2, 3]);
    assert_eq!(exited.load(Ordering::Relaxed), 0);
    drop(pool);
    assert_eq!(exited.load(Ordering::Relaxed), 3);

    // Default names.
    let pool = ThreadPool::builder().num_threads(2).build().unwrap();
    pool.broadcast(|ctx| {
        if ctx.index() == 1 {
            assert_eq!(std::thread::current().name(), Some("looma-1"));
        }
    });
    assert!(
        format!("{:?}", ThreadPool::builder().thread_name(|_| String::new()))
            .contains("thread_name: true")
    );
}
