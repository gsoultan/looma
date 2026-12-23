// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! NUMA placement of pinned workers, checked against what the kernel
//! reports. On a machine with one node this only checks that pinning and
//! the pool still work; run it on a multi-node Linux machine (or a VM with
//! several NUMA nodes) to check the placement itself. The check that a pool
//! uses separate physical cores needs a machine with SMT.

#![cfg(all(feature = "affinity", target_os = "linux"))]

use std::collections::HashSet;
use std::sync::Mutex;

/// The NUMA node of `cpu` per sysfs, or `None` if not reported.
fn node_of(cpu: usize) -> Option<usize> {
    std::fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}"))
        .ok()?
        .filter_map(Result::ok)
        .find_map(|entry| {
            entry
                .file_name()
                .to_str()?
                .strip_prefix("node")?
                .parse()
                .ok()
        })
}

fn current_cpu() -> usize {
    // SAFETY: no arguments; returns the CPU this thread is running on.
    let cpu = unsafe { libc::sched_getcpu() };
    usize::try_from(cpu).expect("sched_getcpu failed")
}

fn fib(pool: &looma::ThreadPool, n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let (a, b) = pool.join(|| fib(pool, n - 1), || fib(pool, n - 2));
    a + b
}

#[test]
fn pinned_workers_fill_one_node_before_the_next() {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let pool = looma::ThreadPool::builder()
        .num_threads(threads)
        .pin_threads(true)
        .build()
        .unwrap();
    let placed = Mutex::new(vec![None; threads]);
    pool.broadcast(|ctx| {
        if ctx.index() > 0 {
            placed.lock().unwrap()[ctx.index()] = Some(current_cpu());
        }
    });
    let placed = placed.into_inner().unwrap();
    let nodes: Vec<Option<usize>> = placed[1..]
        .iter()
        .map(|cpu| cpu.and_then(node_of))
        .collect();
    eprintln!("worker CPUs: {:?}", &placed[1..]);
    eprintln!("worker nodes: {nodes:?}");
    // Each node's workers are consecutive: once the node changes, it never
    // comes back.
    let mut seen = Vec::new();
    for node in nodes.iter().flatten() {
        if seen.last() != Some(node) {
            assert!(!seen.contains(node), "node {node} is split: {nodes:?}");
            seen.push(*node);
        }
    }
    eprintln!("nodes in pinning order: {seen:?}");

    // Loops, nested joins and the end-of-round counters still work.
    let sum = pool.map_reduce(0..1_000_000, || 0u64, |i| i as u64, |a, b| a + b);
    assert_eq!(sum, 499_999_500_000);
    assert_eq!(fib(&pool, 22), 17_711);
}

/// CPUs this process may run on.
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: all-zero is a valid `cpu_set_t`, the size matches, and
    // `CPU_ISSET` is called with ids below `CPU_SETSIZE`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        assert_eq!(
            libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &raw mut set),
            0
        );
        (0..usize::try_from(libc::CPU_SETSIZE).unwrap())
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect()
    }
}

/// The hardware threads sharing `cpu`'s physical core, as the kernel
/// writes them, which identifies the core.
fn core_of(cpu: usize) -> Option<String> {
    std::fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    ))
    .ok()
}

#[test]
fn a_thread_per_physical_core_gets_a_core_each() {
    let Some(cores) = allowed_cpus()
        .into_iter()
        .map(core_of)
        .collect::<Option<HashSet<_>>>()
    else {
        eprintln!("the kernel does not report physical cores; nothing to check");
        return;
    };
    let threads = cores.len();
    let pool = looma::ThreadPool::builder()
        .num_threads(threads)
        .pin_threads(true)
        .build()
        .unwrap();
    let placed = Mutex::new(Vec::new());
    pool.broadcast(|ctx| {
        // The calling thread, index 0, is not pinned.
        if ctx.index() > 0 {
            placed.lock().unwrap().push(current_cpu());
        }
    });
    let placed = placed.into_inner().unwrap();
    eprintln!("{threads} physical cores, worker CPUs: {placed:?}");
    let used: HashSet<_> = placed.iter().map(|&cpu| core_of(cpu)).collect();
    assert_eq!(used.len(), threads - 1, "workers share a core: {placed:?}");
}
