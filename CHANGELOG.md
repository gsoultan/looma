# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-15

No dependencies: looma now builds from the standard library alone.

### Changed

- The sleep and wake-up calls are declared in the crate itself instead of
  coming from `atomic-wait`: the `futex` system call on Linux and Android,
  `WaitOnAddress` / `WakeByAddress*` on Windows, and `__ulock_wait` /
  `__ulock_wake` on Apple targets. Other targets fall back to a fixed table
  of `Mutex` + `Condvar` pairs, so they build and stay correct.
- The `affinity` feature pins workers without `core_affinity`:
  `sched_setaffinity` on Linux and Android, `SetThreadAffinityMask` on
  Windows and `thread_policy_set` on macOS. On Linux it now only uses the
  CPUs the process is allowed to run on.
- `loom` is a development dependency only, so it no longer appears in the
  crate's dependency list.

### Added

- CI fails if a dependency is added, checks that the crate builds for
  FreeBSD, Android, iOS, 32-bit Linux and ARM Linux, and runs Miri on
  Windows as well as Linux.

## [0.1.0] - 2026-12-15

First release.

### Added

- `ThreadPool` and `ThreadPoolBuilder` (thread count, spin budget, stack
  size, and core pinning behind the `affinity` feature), plus a lazily
  created global pool behind free functions.
- Parallel loops: `for_each_index`, `for_each_range`, `for_each`,
  `for_each_mut` and `for_each_subslice_mut`.
- Parallel reductions: `map_reduce` and `fold_reduce`.
- Deterministic reductions: `map_reduce_deterministic` and
  `fold_reduce_deterministic` return bit-identical results for any thread
  count, thread budget and schedule.
- `join` with work stealing, so recursive divide-and-conquer is parallel at
  every level.
- Nested parallelism: loops and reductions called from inside a parallel
  closure share the pool's threads through lazy splitting.
- `run_all` for batches of tasks and `broadcast` for per-thread work.
- `with_max_threads` to cap the threads used by a region of code.
- `stats` feature: live per-thread counters through
  `ThreadPool::worker_stats`, `total_stats` and `reset_stats`.
- No heap allocation per parallel call, checked by a counting-allocator
  test; unsafe code checked with Miri, lock-free structures with loom.

[0.2.0]: https://github.com/gsoultan/looma/releases/tag/v0.2.0
[0.1.0]: https://github.com/gsoultan/looma/releases/tag/v0.1.0
