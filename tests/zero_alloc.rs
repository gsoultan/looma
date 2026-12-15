// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Verifies that parallel calls perform no heap allocation once the pool is
//! running. Uses a counting global allocator, so it runs without the libtest
//! harness to keep the harness's own allocations out of the count.

use std::alloc::{GlobalAlloc, Layout, System};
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

fn main() {
    let pool = looma::ThreadPool::builder().num_threads(4).build().unwrap();
    let mut data: Vec<u64> = (0..100_000).collect();
    let counter = AtomicU64::new(0);
    let mut tasks: Vec<_> = (0..64u64)
        .map(|i| {
            let counter = &counter;
            move || {
                counter.fetch_add(i, Ordering::Relaxed);
            }
        })
        .collect();

    let mut workload = || {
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
    println!(
        "zero_alloc: ok (0 allocations across 2200 parallel calls, including nested joins, nested loops, deterministic reductions and thread budgets)"
    );
}
