// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Verifies that parallel calls perform no heap allocation once the pool is
//! running. Uses a counting global allocator, so it runs without the libtest
//! harness to keep the harness's own allocations out of the count.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator and only adds a counter.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded with the caller's guarantees.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn allocations_during(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.load(Ordering::SeqCst);
    f();
    ALLOCATIONS.load(Ordering::SeqCst) - before
}

fn fib(pool: &looma::ThreadPool, n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = pool.join(|| fib(pool, n - 1), || fib(pool, n - 2));
    a + b
}

/// Parallel iterator pipelines: every consumer except an allocating
/// `collect`, plus `collect_into_vec` into a vector that already has room.
#[allow(clippy::too_many_lines)] // one statement per API
fn iterators(pool: &looma::ThreadPool, data: &mut [u64], collected: &mut Vec<u64>) {
    use looma::prelude::*;

    pool.install(|| {
        black_box(data.par_iter().map(|x| x & 0xff).sum::<u64>());
        black_box(
            data.par_iter()
                .copied()
                .filter(|x| x % 3 == 0)
                .map(|x| x >> 1)
                .reduce(|| 0, u64::wrapping_add),
        );
        black_box(
            data.par_iter()
                .filter_map(|&x| (x % 5 == 0).then_some(x))
                .count(),
        );
        black_box(data.par_iter().max());
        black_box(data.par_iter().min_by_key(|&&x| x % 1000));
        data.par_iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x ^= i as u64);
        data.par_chunks_mut(256).for_each(<[u64]>::reverse);
        black_box(data.par_chunks(512).map(<[u64]>::len).sum::<usize>());
        black_box((0..100_000u64).into_par_iter().map(|i| i * 2).sum::<u64>());
        black_box(
            data.par_iter()
                .zip(data.par_iter())
                .map(|(a, b)| a ^ b)
                .sum::<u64>(),
        );
        data.par_iter()
            .map(|x| x.wrapping_add(1))
            .collect_into_vec(collected);
        black_box(collected.par_drain(10..).sum::<u64>());
        black_box(data.par_iter().positions(|x| x % 7 == 0).sum::<usize>());
        black_box(data.par_iter().with_max_len(64).max());
        let needle_ok = data[data.len() / 3];
        data.par_sort_unstable();
        data.par_sort_unstable_by(|a, b| b.cmp(a));
        // Nearly sorted, which is handled on its own.
        for i in (0..data.len() / 2).step_by(1000) {
            data.swap(i, i * 2);
        }
        data.par_sort_unstable();
        // Every item close to its place, also handled on its own.
        for (i, x) in (0u64..).zip(&mut *data) {
            *x = i ^ 0b10_1101;
        }
        data.par_sort_unstable();
        black_box(data.par_iter().min_by(Ord::cmp));
        let _ = black_box(
            data.par_iter()
                .try_for_each(|&x| if x == needle_ok { Err(x) } else { Ok(()) }),
        );
        let _ = black_box(
            data.par_iter()
                .map(|&x| Ok::<u64, ()>(x))
                .try_reduce(|| 0, |a, b| Ok(a.wrapping_add(b))),
        );
        black_box(
            data.par_iter()
                .find_map_first(|&x| (x == needle_ok).then_some(x)),
        );
        black_box(
            data.par_iter()
                .with_min_len(4096)
                .copied()
                .reduce(|| 0, u64::wrapping_add),
        );
        black_box(
            data.par_iter()
                .map_init(
                    || 0u64,
                    |state, &x| {
                        *state += 1;
                        x ^ *state
                    },
                )
                .reduce(|| 0, u64::wrapping_add),
        );
        data.par_iter()
            .for_each_init(|| [0u64; 4], |scratch, &x| scratch[0] = black_box(x));
        black_box(
            data.par_iter()
                .fold(|| 0u64, |acc, &x| acc.wrapping_add(x))
                .reduce(|| 0, u64::wrapping_add),
        );

        // Combining iterators, also with owned adapters inside `flat_map`.
        let (head, tail) = data.split_at(data.len() / 3);
        black_box(
            head.par_iter()
                .chain(tail)
                .rev()
                .map(|x| x & 1)
                .sum::<u64>(),
        );
        black_box(
            (0..500usize)
                .into_par_iter()
                .flat_map(|i| {
                    data[i..]
                        .par_iter()
                        .skip(i)
                        .rev()
                        .take(20)
                        .chain(&data[..i])
                })
                .count(),
        );
        black_box(head.par_iter().flat_map_iter(|&x| [x, x ^ 1]).max());
        // Where std's `Mutex` needs a heap allocation, so does `par_bridge`.
        if !cfg!(target_vendor = "apple") {
            black_box((0..1000u64).par_bridge().map(|x| x * 2).sum::<u64>());
        }

        // Early exits, hit and miss.
        let needle = data[data.len() / 2];
        black_box(data.par_iter().find_any(|&&x| x == needle));
        black_box(data.par_iter().find_first(|&&x| x == needle));
        black_box(data.par_iter().position_first(|&x| x == needle));
        black_box(data.par_iter().position_any(|&x| x == needle));
        black_box(data.par_iter().any(|&x| x == needle));
        black_box(data.par_iter().all(|&x| x != needle));

        let token = looma::CancelToken::new();
        black_box(
            data.par_iter()
                .with_cancel(&token)
                .map(|&x| {
                    if x == needle {
                        token.cancel();
                    }
                    x
                })
                .count(),
        );
    });
}

/// The less common adapters and sources that do not build a collection.
fn more_iterators(pool: &looma::ThreadPool, data: &[u64], deque: &VecDeque<u64>, text: &str) {
    use looma::prelude::*;

    pool.install(|| {
        let folded = data
            .par_iter()
            .inspect(|x| _ = black_box(x))
            .try_fold(|| 0u64, |sum, &x| Ok::<u64, ()>(sum ^ x))
            .try_reduce_with(|a, b| Ok(a ^ b));
        black_box(folded.is_some());
        let options = data.par_iter().map(|&x| (x % 2 == 0).then_some(x));
        black_box(options.flatten_iter().update(|x| *x += 1).max());
        black_box(data.par_iter().find_last(|&&x| x % 1000 == 1));
        black_box(data.par_iter().position_last(|&x| x % 1000 == 1));
        black_box(data.par_iter().zip_eq(data).all(|(a, b)| a == b));
        black_box(data.par_iter().cmp(data));
        black_box(data.par_chunk_by(|a, b| a <= b).count());
        black_box(deque.par_iter().sum::<u64>());
        black_box(text.par_lines().map(str::len).max());
        black_box(text.par_split_whitespace().count());
        black_box(text.par_chars().filter(|c| c.is_uppercase()).count());
        // These clone their state under a lock, which macOS allocates.
        if cfg!(not(target_os = "macos")) {
            black_box(data.par_iter().fold_with(0, |sum, x| sum ^ x).max());
            data.par_iter().for_each_with(0, |sum, x| *sum ^= x);
        }
    });
}

/// Halves of a slice, for both traits that cut their data.
struct Halves<'a>(&'a [u64]);

impl<'a> looma::iter::plumbing::Producer for Halves<'a> {
    type Item = &'a u64;
    type IntoIter = std::slice::Iter<'a, u64>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (a, b) = self.0.split_at(index);
        (Self(a), Self(b))
    }
}

impl<'a> looma::iter::plumbing::UnindexedProducer for Halves<'a> {
    type Item = &'a u64;

    fn split(self) -> (Self, Option<Self>) {
        let (a, b) = self.0.split_at(self.0.len() / 2);
        (Self(a), Some(Self(b)))
    }

    fn into_iter(self) -> impl Iterator<Item = &'a u64> {
        self.0.iter()
    }
}

/// Iterators over types from outside looma that do not allocate.
fn own_iterators(pool: &looma::ThreadPool, data: &[u64]) {
    use looma::iter::plumbing::{MapItem, Source, from_source, map_items};
    use looma::prelude::*;

    struct Shared<'a>(&'a [u64]);
    impl Source for Shared<'_> {
        type Item = u64;
        fn len(&self) -> usize {
            self.0.len()
        }
        fn items(&self, range: std::ops::Range<usize>) -> impl DoubleEndedIterator<Item = u64> {
            self.0[range].iter().copied()
        }
    }
    struct AddOne;
    impl MapItem<u64> for AddOne {
        type Output = u64;
        fn map_item(&self, item: u64) -> u64 {
            item.wrapping_add(1)
        }
    }
    pool.install(|| {
        black_box(from_source(Shared(data)).rev().skip(3).max());
        black_box(map_items(from_source(Shared(data)), AddOne).position_any(|x| x == 77));
    });
}

/// Calls on a `Producer` and an `UnindexedProducer`, which allocate a few
/// times each, however many items there are.
fn cut_iterators(pool: &looma::ThreadPool, data: &[u64]) {
    use looma::iter::plumbing::{from_producer, from_unindexed};
    use looma::prelude::*;

    let threads = pool.num_threads();
    // One per lock where std's `Mutex` needs a heap allocation.
    let locks = if cfg!(target_vendor = "apple") {
        threads * 16 + 1
    } else {
        0
    };
    pool.install(|| {
        let allocations = allocations_during(|| {
            black_box(from_producer(data.len(), Halves(data)).max());
        });
        // One per thread for its parts, which may grow, and two for the list.
        assert!(
            allocations <= 2 * threads + 2 + locks,
            "Producer allocated {allocations} times"
        );
        let allocations = allocations_during(|| {
            black_box(from_unindexed(Halves(data)).max());
        });
        assert!(
            allocations <= 4 + locks,
            "UnindexedProducer allocated {allocations} times"
        );
    });
}

/// Calls made while another thread has the pool, which idle workers join.
/// Returns how often they allocated.
fn beside_another_caller(pool: &looma::ThreadPool, data: &[u64]) -> usize {
    use std::sync::atomic::AtomicBool;

    let (holding, done) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|s| {
        s.spawn(|| {
            let hold = || {
                holding.store(true, Ordering::Release);
                while !done.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
            };
            pool.join(hold, hold);
        });
        while !holding.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let calls = || {
            black_box(pool.map_reduce(0..data.len(), || 0, |i| data[i], u64::wrapping_add));
            pool.for_each_index(0..5, |i| {
                black_box(data[i]);
            });
            black_box(fib(pool, 12));
        };
        // Warm up: the spawned thread allocates as well while it starts.
        calls();
        let allocations = allocations_during(|| (0..200).for_each(|_| calls()));
        done.store(true, Ordering::Release);
        allocations
    })
}

/// Spawns tasks on a pool whose only thread for them is busy, so that all of
/// them wait in the queue, and runs them. Returns how often that allocated.
fn background_tasks(pool: &looma::ThreadPool, tasks: u64) -> usize {
    use std::sync::atomic::AtomicBool;

    static GO: AtomicBool = AtomicBool::new(false);
    static RAN: AtomicU64 = AtomicU64::new(0);
    let wait_until = |done: &dyn Fn() -> bool| {
        while !done() {
            std::thread::yield_now();
        }
    };
    GO.store(false, Ordering::Release);
    RAN.store(0, Ordering::Release);
    allocations_during(|| {
        // Captures nothing, so its box needs no memory.
        pool.spawn(|| {
            while !GO.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
        });
        for i in 1..=tasks {
            pool.spawn(move || {
                RAN.fetch_add(i, Ordering::Release);
            });
        }
        GO.store(true, Ordering::Release);
        wait_until(&|| RAN.load(Ordering::Acquire) == tasks * (tasks + 1) / 2);
    })
}

fn main() {
    let pool = looma::ThreadPool::builder().num_threads(4).build().unwrap();
    let mut data: Vec<u64> = (0..140_000).collect();
    let counter = AtomicU64::new(0);
    let mut tasks: Vec<_> = (0..64u64)
        .map(|i| {
            let counter = &counter;
            move || {
                counter.fetch_add(i, Ordering::Relaxed);
            }
        })
        .collect();

    let mut collected: Vec<u64> = Vec::with_capacity(data.len());
    let token = looma::CancelToken::new();

    let deque: VecDeque<u64> = data.iter().copied().collect();
    let text = "some Words\non two lines\n".repeat(1000);

    let mut workload = || {
        iterators(&pool, &mut data, &mut collected);
        more_iterators(&pool, &data, &deque, &text);
        own_iterators(&pool, &data);
        token.reset();
        black_box(pool.for_each_range_cancellable(0..50_000, &token, |piece| {
            if piece.contains(&20_000) {
                token.cancel();
            }
        }));
        black_box(pool.install(looma::current_num_threads));
        black_box(pool.install(looma::current_thread_index));

        pool.for_each_index(0..10_000, |i| {
            counter.fetch_add(i as u64, Ordering::Relaxed);
        });
        pool.for_each_mut(&mut data, |x| *x = x.wrapping_mul(3));
        black_box(pool.map_reduce(0..100_000, || 0u64, |i| i as u64, |a, b| a + b));
        black_box(pool.fold_reduce(
            0..data.len(),
            || 0u64,
            |acc, piece| data[piece].iter().fold(acc, |a, &x| a.wrapping_add(x)),
            u64::wrapping_add,
        ));
        black_box(pool.join(|| 1, || 2));
        black_box(fib(&pool, 12));
        black_box(pool.map_reduce_deterministic(
            0..50_000,
            1024,
            || 0u64,
            |i| i as u64,
            |a, b| a + b,
        ));
        black_box(looma::with_max_threads(2, || {
            pool.map_reduce(0..10_000, || 0u64, |i| i as u64, |a, b| a + b)
        }));
        pool.for_each_index(0..8, |_| {
            black_box(pool.map_reduce(0..2_000, || 0u64, |i| i as u64, |a, b| a + b));
            pool.for_each_index(0..500, |i| {
                counter.fetch_add(i as u64, Ordering::Relaxed);
            });
        });
        pool.run_all(&mut tasks);
        pool.broadcast(|ctx| {
            black_box(ctx.index());
        });
    };

    // Warm up: lets lazily initialized runtime state settle.
    workload();

    let allocations = allocations_during(|| {
        for _ in 0..200 {
            workload();
        }
    });
    assert_eq!(
        allocations, 0,
        "parallel calls allocated {allocations} times"
    );
    let allocations = beside_another_caller(&pool, &data);
    assert_eq!(
        allocations, 0,
        "calls beside another caller allocated {allocations} times"
    );
    cut_iterators(&pool, &data[..1000]);
    cut_iterators(&pool, &data);
    let single = looma::ThreadPool::builder().num_threads(1).build().unwrap();
    // Starts the thread and lets the queue grow.
    background_tasks(&single, 1000);
    let allocations = background_tasks(&single, 1000);
    assert_eq!(
        allocations, 1000,
        "1000 spawned tasks allocated {allocations} times"
    );
    println!(
        "zero_alloc: ok (0 allocations across 200 rounds of every non-allocating API, also beside another caller, including parallel iterators, sorts, early exits, fallible consumers, cancellation, nested joins, nested loops, deterministic reductions and thread budgets)"
    );
}
