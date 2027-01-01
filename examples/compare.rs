// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Prints a side-by-side report of looma vs rayon for each workload:
//! wall time, CPU time (all threads) and heap allocations per call, plus the
//! CPU each runtime burns while idle right after a burst of work.
//!
//! Run with `cargo run --release --example compare`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use rayon::prelude::*;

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

/// CPU time consumed by every thread of this process.
#[cfg(unix)]
fn process_cpu_time() -> Duration {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid, writable timespec.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &raw mut ts) };
    assert_eq!(rc, 0, "clock_gettime failed");
    Duration::new(
        ts.tv_sec.try_into().unwrap(),
        ts.tv_nsec.try_into().unwrap(),
    )
}

#[cfg(not(unix))]
fn process_cpu_time() -> Duration {
    Duration::ZERO
}

struct Sample {
    wall: Duration,
    cpu: Duration,
    allocations: usize,
}

fn measure(iterations: u32, mut f: impl FnMut()) -> Sample {
    // Warm up, then let any spinning threads go to sleep.
    for _ in 0..iterations.div_ceil(10) {
        f();
    }
    thread::sleep(Duration::from_millis(50));

    let allocations = ALLOCATIONS.load(Ordering::SeqCst);
    let cpu = process_cpu_time();
    let wall = Instant::now();
    for _ in 0..iterations {
        f();
    }
    Sample {
        wall: wall.elapsed() / iterations,
        cpu: process_cpu_time().saturating_sub(cpu) / iterations,
        allocations: (ALLOCATIONS.load(Ordering::SeqCst) - allocations) / iterations as usize,
    }
}

/// Total CPU for one burst of 100 small calls, including whatever the
/// runtime spends spinning and going back to sleep afterwards.
///
/// Measured from a quiet state to a quiet state: the process CPU clock can
/// lag for threads that are running when it is read, so both readings are
/// taken while every pool thread is asleep.
fn burst_cpu(mut f: impl FnMut()) -> Duration {
    thread::sleep(Duration::from_millis(100));
    let cpu = process_cpu_time();
    for _ in 0..100 {
        f();
    }
    thread::sleep(Duration::from_millis(100));
    process_cpu_time().saturating_sub(cpu)
}

fn skewed_work(i: usize) -> u64 {
    let mut x = i as u64;
    for _ in 0..(i % 2048) {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    }
    x
}

fn looma_sum(data: &[u64]) -> u64 {
    looma::fold_reduce(
        0..data.len(),
        || 0,
        |acc, piece| acc + data[piece].iter().sum::<u64>(),
        |a, b| a + b,
    )
}

fn row(name: &str, iterations: u32, mut rayon_fn: impl FnMut(), mut looma_fn: impl FnMut()) {
    let r = measure(iterations, &mut rayon_fn);
    let s = measure(iterations, &mut looma_fn);
    let speedup = r.wall.as_secs_f64() / s.wall.as_secs_f64();
    println!(
        "| {name} | {:.2?} | {:.2?} | **{speedup:.2}x** | {:.2?} | {:.2?} | {} | {} |",
        r.wall, s.wall, r.cpu, s.cpu, r.allocations, s.allocations
    );
}

/// Batch of 64 independent tasks: rayon `scope` + `spawn` vs `run_all`.
fn batch_row(data: &[u64]) {
    let chunks: Vec<&[u64]> = data.chunks(data.len() / 64).collect();
    let mut out_rayon = [0u64; 64];
    let mut out_looma = [0u64; 64];
    row(
        "batch of 64 tasks",
        5_000,
        || {
            rayon::scope(|s| {
                for (slot, chunk) in out_rayon.iter_mut().zip(&chunks) {
                    s.spawn(move |_| *slot = chunk.iter().sum());
                }
            });
        },
        || {
            let mut jobs = out_looma.iter_mut().zip(&chunks);
            let mut tasks: [_; 64] = std::array::from_fn(|_| {
                let (slot, chunk) = jobs.next().expect("64 chunks");
                move || *slot = chunk.iter().sum()
            });
            looma::run_all(&mut tasks);
        },
    );
}

/// Background tasks of about 1 µs each, and a wait until all have run.
fn run_spawned(tasks: u64, spawn: impl Fn(Box<dyn FnOnce() + Send>)) {
    static LEFT: AtomicU64 = AtomicU64::new(0);
    LEFT.store(tasks, Ordering::Relaxed);
    let caller = thread::current();
    for i in 0..tasks {
        let caller = caller.clone();
        spawn(Box::new(move || {
            black_box((0..2_000).fold(i, |x, y| black_box(x ^ y)));
            if LEFT.fetch_sub(1, Ordering::AcqRel) == 1 {
                caller.unpark();
            }
        }));
    }
    while LEFT.load(Ordering::Acquire) != 0 {
        thread::park();
    }
}

fn spawn_rows() {
    for (name, tasks, iterations) in [
        ("spawn 1 task", 1, 10_000),
        ("spawn 1,000 tasks", 1_000, 200),
    ] {
        row(
            name,
            iterations,
            || run_spawned(tasks, rayon::spawn),
            || run_spawned(tasks, looma::spawn),
        );
    }
    // Far enough apart that the pool falls asleep each time.
    let paced = |spawn: &dyn Fn(Box<dyn FnOnce() + Send>)| {
        burst_cpu(|| {
            run_spawned(1, spawn);
            thread::sleep(Duration::from_millis(1));
        })
    };
    let rayon_cpu = paced(&|task| rayon::spawn(task));
    let looma_cpu = paced(&|task| looma::spawn(task));
    println!(
        "\nCPU for 100 spawned tasks, one per millisecond: \
         rayon {rayon_cpu:.2?}, looma {looma_cpu:.2?}"
    );
}

#[allow(clippy::too_many_lines)] // one block per workload
fn main() {
    // Start both global pools before measuring anything.
    rayon::join(|| (), || ());
    looma::join(|| (), || ());
    println!(
        "threads: rayon {}, looma {}\n",
        rayon::current_num_threads(),
        looma::current_num_threads()
    );
    println!(
        "| workload | rayon wall | looma wall | speedup | rayon CPU | looma CPU | rayon allocs | looma allocs |"
    );
    println!("|---|---|---|---|---|---|---|---|");

    let small: Vec<u64> = (0..1_000).collect();
    row(
        "sum 1k u64",
        20_000,
        || {
            black_box(small.par_iter().sum::<u64>());
        },
        || {
            black_box(looma_sum(&small));
        },
    );

    let medium: Vec<u64> = (0..100_000).collect();
    row(
        "sum 100k u64",
        5_000,
        || {
            black_box(medium.par_iter().sum::<u64>());
        },
        || {
            black_box(looma_sum(&medium));
        },
    );

    let large: Vec<u64> = (0..10_000_000).collect();
    row(
        "sum 10M u64",
        100,
        || {
            black_box(large.par_iter().sum::<u64>());
        },
        || {
            black_box(looma_sum(&large));
        },
    );

    let mut floats = vec![1.0f32; 1_000_000];
    let mut floats2 = floats.clone();
    row(
        "map 1M f32 in place",
        1_000,
        || floats.par_iter_mut().for_each(|x| *x = x.mul_add(0.5, 1.0)),
        || looma::for_each_mut(&mut floats2, |x| *x = x.mul_add(0.5, 1.0)),
    );

    row(
        "skewed 20k items",
        200,
        || {
            black_box(
                (0..20_000)
                    .into_par_iter()
                    .map(skewed_work)
                    .reduce(|| 0, u64::wrapping_add),
            );
        },
        || {
            black_box(looma::map_reduce(
                0..20_000,
                || 0,
                skewed_work,
                u64::wrapping_add,
            ));
        },
    );

    let (left, right) = medium.split_at(medium.len() / 2);
    row(
        "join two 50k sums",
        5_000,
        || {
            black_box(rayon::join(
                || left.iter().sum::<u64>(),
                || right.iter().sum::<u64>(),
            ));
        },
        || {
            black_box(looma::join(
                || left.iter().sum::<u64>(),
                || right.iter().sum::<u64>(),
            ));
        },
    );

    batch_row(&medium);
    spawn_rows();

    let rayon_burst = burst_cpu(|| {
        black_box(small.par_iter().sum::<u64>());
    });
    let looma_burst = burst_cpu(|| {
        black_box(looma_sum(&small));
    });
    println!(
        "\nCPU for a burst of 100 x `sum 1k u64` plus the idle tail after it: \
         rayon {rayon_burst:.2?}, looma {looma_burst:.2?}"
    );
}
