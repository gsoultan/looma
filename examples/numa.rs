// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! NUMA report: times looma on a machine with several memory nodes, once
//! with memory spread over the nodes by the threads that use it and once
//! with all of it on the main thread's node.
//!
//! Run `scripts/numa-bench.sh`, which compares builds with and without NUMA
//! support, or this example directly with thread counts as arguments:
//! `cargo run --release --features affinity --example numa -- 32 64`.
//!
//! * `LOOMA_NUMA_PIN=0` leaves looma's workers unpinned.
//! * `LOOMA_NUMA_MIB` sets the size of each array (default 2048). It should
//!   be several times the last-level cache of all sockets together.
//! * `LOOMA_NUMA_LABEL` is printed in the first column.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

#[cfg(all(feature = "affinity", target_os = "linux"))]
mod report {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    fn env(name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    /// Pins the calling thread, which looma never does itself, so that it
    /// cannot migrate to another node in the middle of a run.
    fn pin_current(cpu: usize) {
        // SAFETY: `cpu_set_t` is plain data for which zero is valid, and
        // `CPU_SET` stays within it because `cpu` came from the kernel.
        let result = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut set);
            libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set)
        };
        assert_eq!(result, 0, "cannot pin the main thread to CPU {cpu}");
    }

    /// The lowest CPU of the lowest node this process may use.
    fn first_cpu() -> usize {
        // SAFETY: as above; the kernel fills in the zeroed set.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let size = size_of::<libc::cpu_set_t>();
            assert_eq!(libc::sched_getaffinity(0, size, &raw mut set), 0);
            (0..libc::CPU_SETSIZE as usize)
                .find(|&cpu| libc::CPU_ISSET(cpu, &set))
                .expect("no usable CPU")
        }
    }

    /// Median time of `f` over at least `min_runs` calls and 500 ms.
    fn median(min_runs: usize, mut f: impl FnMut()) -> Duration {
        for _ in 0..3 {
            f();
        }
        let mut times = Vec::new();
        let start = Instant::now();
        while times.len() < min_runs || start.elapsed() < Duration::from_millis(500) {
            let t = Instant::now();
            f();
            times.push(t.elapsed());
        }
        times.sort_unstable();
        times[times.len() / 2]
    }

    fn fib(n: u32) -> u64 {
        if n < 2 {
            u64::from(n)
        } else {
            fib(n - 1) + fib(n - 2)
        }
    }

    fn fib_join(n: u32) -> u64 {
        if n <= 12 {
            return fib(n);
        }
        let (a, b) = looma::join(|| fib_join(n - 1), || fib_join(n - 2));
        a + b
    }

    /// A zeroed array whose pages are placed by whoever writes them first:
    /// the pool's threads (`spread`) or only the calling thread.
    fn array(pool: &looma::ThreadPool, len: usize, spread: bool) -> Vec<u64> {
        // Large zeroed allocations come straight from the kernel, so no
        // page exists until it is written below.
        let mut data = vec![0u64; len];
        if spread {
            pool.for_each_mut(&mut data, |x| *x = 1);
        } else {
            data.fill(1);
        }
        data
    }

    fn row(label: &str, threads: usize, name: &str, time: Duration, bytes: Option<usize>) {
        let rate = bytes.map_or_else(
            || "–".to_owned(),
            |bytes| format!("{:.1}", bytes as f64 / time.as_secs_f64() / 1e9),
        );
        println!(
            "| {label} | {threads} | {name} | {:.3} | {rate} |",
            time.as_secs_f64() * 1e6
        );
    }

    pub(crate) fn main() {
        let label = env("LOOMA_NUMA_LABEL").unwrap_or_else(|| "looma".to_owned());
        let pin = env("LOOMA_NUMA_PIN").is_none_or(|v| v != "0");
        let mib: usize = env("LOOMA_NUMA_MIB").map_or(2048, |v| v.parse().expect("LOOMA_NUMA_MIB"));
        let len = mib * (1 << 20) / size_of::<u64>();
        let bytes = mib * (1 << 20);
        let mut counts: Vec<usize> = std::env::args()
            .skip(1)
            .map(|a| a.parse().expect("thread count"))
            .collect();
        if counts.is_empty() {
            counts.push(std::thread::available_parallelism().map_or(1, usize::from));
        }
        // Built before the main thread is pinned: workers inherit its CPU
        // set, and pinned pools read it to find the CPUs they may use.
        let pools: Vec<_> = counts
            .iter()
            .map(|&n| {
                looma::ThreadPool::builder()
                    .num_threads(n)
                    .pin_threads(pin)
                    .build()
                    .expect("looma pool")
            })
            .collect();
        if pin {
            pin_current(first_cpu());
        }

        println!("| build | threads | workload | median µs | GB/s |");
        println!("|---|---:|---|---:|---:|");
        for (pool, &n) in pools.iter().zip(&counts) {
            let time = median(1000, || pool.broadcast(|_| {}));
            row(&label, n, "empty round", time, None);
            let time = median(20, || {
                black_box(pool.install(|| fib_join(32)));
            });
            row(&label, n, "fib(32) join", time, None);
            for (spread, place) in [(true, "spread"), (false, "one node")] {
                let source = array(pool, len, spread);
                let time = median(10, || {
                    black_box(pool.fold_reduce(
                        0..len,
                        || 0u64,
                        |acc, r| acc + source[r].iter().sum::<u64>(),
                        |a, b| a + b,
                    ));
                });
                row(&label, n, &format!("sum, {place}"), time, Some(bytes));
                let mut target = array(pool, len, spread);
                let time = median(10, || {
                    pool.for_each_subslice_mut(&mut target, |start, out| {
                        let from = &source[start..start + out.len()];
                        for (out, x) in out.iter_mut().zip(from) {
                            *out = x.wrapping_mul(3);
                        }
                    });
                });
                black_box(&target);
                row(&label, n, &format!("scale, {place}"), time, Some(2 * bytes));
            }
        }
    }
}

#[cfg(all(feature = "affinity", target_os = "linux"))]
fn main() {
    report::main();
}

#[cfg(not(all(feature = "affinity", target_os = "linux")))]
fn main() {
    eprintln!("this report needs Linux and `--features affinity`");
}
