# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] - 2027-01-01

### Added

- Parallel iterators over your own collections, in the new module
  `iter::plumbing`. Implement one of four traits, none of which needs `unsafe`
  code: `MapItem` for items of another iterator in another form, `Source` for
  data that is read through a shared reference, `Producer` for data that can be
  cut at an index, and `UnindexedProducer` for data that can only be cut
  somewhere. The first two neither allocate nor take a lock.
- rayon's `Producer` implementations work unchanged. `MIGRATION.md` shows what
  the others become.

## [0.6.0] - 2027-01-01

### Added

- `spawn` and `ThreadPool::spawn`: tasks in the background, which nobody
  waits for. They run on threads that no parallel call needs, at most as many
  at a time as the pool has threads, and never hold up a call. The first one
  starts an extra thread. Each allocates one box. `ThreadPoolBuilder` has a
  `panic_handler` for them; without one, a panic in a task aborts the process.
- `current_thread_index` and `ThreadPool::current_thread_index`. Unlike in
  rayon, the number is not unique when several threads use one pool at once.
- `par_drain` on `Vec` (which allocates nothing), `VecDeque`, `HashMap`,
  `HashSet` and `BinaryHeap`.
- `with_max_len`, for loops with a few items that take far longer than the
  rest.
- `positions`, and `in_place_scope` for closures that are not `Send`.

## [0.5.1] - 2027-01-01

### Changed

- `for_each` on slices, `for_each_mut` and `collect` into a `Vec` run loops
  that the compiler can vectorize. They used to run item by item, which made
  `map` + `collect` and `par_iter_mut().for_each` of 1M cheap items slower than
  rayon's on machines with two threads per core.
- `chain` + `collect` of 1M items is 1.7 to 4.7 times as fast as in 0.5.0 on
  GitHub's machines, and `flat_map` over short ranges 1.7 to 2.1 times. Both
  were slower than rayon's.

### Fixed

- A loop over fewer items than threads left the other threads idle, even when
  its items made parallel calls of their own: two long rows with a parallel
  loop each ran on two threads, however many the pool had. The other threads
  now help with the inner calls. Thread budgets still hold.

### Internal

- The nightly workflow lists looma's times against rayon's and warns where
  rayon is more than 10% faster (`scripts/vs-rayon.py`).
- The nightly benchmark comparison aligns loops in both builds, so that where
  the compiler happens to place a benchmark's own loop no longer looks like a
  change in looma. This is what made `join/flat` seem slower in 0.5.0.

## [0.5.0] - 2026-12-26

### Added

- Iterator methods that rayon has and looma did not: `map_with`,
  `for_each_with`, `fold_with`, `try_fold`, `try_fold_with`,
  `try_for_each_init`, `try_for_each_with`, `try_reduce_with`, `reduce_with`,
  `inspect`, `update`, `flatten`, `flatten_iter`, `chunks`, `zip_eq`,
  `find_last`, `find_map_last`, `position_last`, `cmp`, `partial_cmp`, `eq`
  and `ne`; `par_chunk_by` and `par_sort_by_cached_key` on slices.
- Parallel iterators over text: `par_lines`, `par_split_whitespace`,
  `par_chars`, `par_char_indices` and `par_bytes`, in the new trait
  `ParallelString`.
- `par_iter`, `par_iter_mut` and `into_par_iter` on `HashMap`, `BTreeMap`,
  `HashSet`, `BTreeSet`, `VecDeque`, `LinkedList`, `BinaryHeap` and `Option`
  (sets and heaps without `par_iter_mut`), and `into_par_iter` on arrays and
  `Result`.
- The environment variable `LOOMA_NUM_THREADS` sets the default number of
  threads. A number set in the program wins.

### Changed

- `scope` is 3 to 6 times as fast with many small tasks, and now faster than
  rayon's in every case measured (it was 2.5 to 4.3 times slower). Tasks go
  to the work-stealing deques instead of one queue with a lock.
- A `scope` inside another parallel call now runs its tasks on several
  threads. It used to run them on the thread that opened it.
- Scope tasks no longer run in the order in which they were spawned: a
  thread starts with its latest task, and thieves take the oldest. No order
  was promised before either.
- `fold` starts folding a piece only when its result is asked for, so a
  consumer that stopped early drops the rest without folding it.

### Internal

- The nightly workflow compares the benchmarks with the last release and
  fails if one became more than 25% slower (`scripts/bench-regression.py`).

## [0.4.1] - 2026-12-24

### Changed

- `par_sort_unstable` is faster on nearly sorted input, the one common case
  where rayon was clearly ahead. On a 4-core VM it is now 1.1 to 1.4 times
  as fast as rayon with up to 5% of 10M sorted `u64` swapped, and 2.4 to 4.8
  times when all items are close to their places. Sorted and reversed input
  is now checked and reversed in parallel, about 3 times as fast.
- `par_sort` is faster on items larger than 24 bytes, strings, large slices
  and descending input. 2M items of 64 bytes take 97 ms (134 ms in 0.4.0,
  rayon 117 ms), 1M strings 88 ms (122 ms in 0.4.0, rayon 117 ms).

### Internal

- The stable sort merges through a buffer with `unsafe` code of its own, in
  `src/iter/sort/stable.rs`. Its tests also run under Miri and let every
  comparison panic in turn. The unstable sort is still safe code.

## [0.4.0] - 2026-12-24

### Added

- A call from a second thread while the pool is busy now uses the threads
  that the first call leaves idle. It used to run on its own thread alone
  until the pool was free. Workers join it through work stealing when they
  run out of work in the first call or sit between two calls. The first
  caller never waits for a worker that is helping another one, except in
  `broadcast`, which runs on every thread. Thread budgets
  (`with_max_threads`) hold for these calls too, and they do not allocate.
  On 4 threads, a 42 ms loop beside a `join` that holds two of them went
  from 44 ms to 23 ms (rayon: 22 ms).
- `examples/contention.rs` compares looma and rayon when several threads
  call into one pool.
- Adapters `flat_map`, `flat_map_iter`, `chain` and `rev`, and
  `par_bridge` (trait `ParallelBridge`, in the prelude), which makes a
  parallel iterator from any sequential one. They work as in rayon, except
  that `flat_map` splits only the outer iterator between threads.

### Changed

- The `Skip` adapter no longer needs `IndexedParallelIterator` in its type's
  bounds.
- Large parallel sorts are faster. On a 4-core VM, 10M random `u64` take
  77 ms with `par_sort_unstable` (138 ms in 0.3.1) and 163 ms with
  `par_sort` (246 ms in 0.3.1). The unstable sort now splits the data with
  every thread instead of one, and the stable sort's merges run in
  parallel, the last one included. Input that is already sorted, reversed
  or full of equal items gains the most, up to 10 times.
- `join` always runs its first closure on the calling thread. The second
  one runs on a worker, or on the calling thread if no worker is free.

### Fixed

- Threads that help with a `scope` started inside another parallel call no
  longer leave it early when they arrive before the first task is spawned.

### Internal

- loom models of rounds that run beside another caller's `join`, and
  `tests/busy_pool.rs`, which CI also runs under Miri.

## [0.3.1] - 2026-12-23

### Changed

- The end of a round no longer waits for the kernel to wake threads that
  ran out of work early and fell asleep. Such a worker is now counted out
  of the round by the submitting thread, and the futex wake-up of the
  sleepers moved off the call's critical path. On a 4-core VM this took
  about 90 µs off a flat `join` of two 1M-item sums (one of the benchmarks
  that tied with rayon), where the two threads with nothing to do used to
  be woken at the end of every call.
- The submitting thread, once its own share is done, spins for up to a
  quarter of the round's elapsed time (at most 1 ms) before it sleeps,
  instead of 20 µs, since the other shares of an even round end soon
  after its own.

### Fixed

- A pinned pool (`affinity` feature) with fewer threads than CPUs could
  leave whole NUMA nodes idle on Linux: since 0.3.0, a pool with one thread
  per physical core on a two-socket machine with SMT put both hardware
  threads of every core of the first socket to work and nothing on the
  second. The CPUs are now picked first, and then ordered by node.
- `pin_threads(true)` on Linux with fewer threads than CPUs now uses
  separate physical cores before the second hardware thread of any core,
  however the kernel numbers them.

### Internal

- loom models of whole rounds, run through the pool's real round and worker
  code, for the new end-of-round hand-off to sleeping workers. CI also runs
  `tests/sleep_release.rs` under Miri.

## [0.3.0] - 2026-12-18

### Added

- Parallel sorts on slices: `par_sort`, `par_sort_by`, `par_sort_by_key`
  (stable, one buffer of the slice's length) and `par_sort_unstable`,
  `par_sort_unstable_by`, `par_sort_unstable_by_key` (no allocation).
- Fallible and searching consumers: `try_for_each`, `try_reduce`,
  `find_map_any`, `find_map_first`, and `collect` into `Result<C, E>` and
  `Option<C>`, which stop at the first error.
- Adapters: `take`, `skip`, `step_by`, `map_init`, `fold` and
  `with_min_len`; consumers `for_each_init`, `min_by`, `max_by`,
  `unzip` and `partition`.
- Sources: `par_chunks_exact`, `par_chunks_exact_mut`, `par_windows`,
  inclusive ranges (`a..=b`, including ranges that end at the type's
  maximum), and `u128` / `i128` ranges.
- `collect` into `String`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`,
  `VecDeque`, `BinaryHeap` and `Box<[T]>`, and a `ParallelExtend` trait
  (`par_extend`) for `Vec`.
- `scope` and `Scope::spawn` for tasks of different types that borrow
  from the caller. This API boxes each task; it is the one part of looma
  that allocates per task.
- `ThreadPoolBuilder::thread_name`, `start_handler` and `exit_handler`.
- Benchmarks for the new operations, tiny inputs and concurrent
  submitters, and a nightly workflow that runs a five-minute wake-up soak
  test on Linux, macOS and Windows and keeps benchmark results.
- loom models of the epoch signal's sleep and wake-up handshake and of
  the completion latch; seeded property tests; panic tests for every
  operation.
- NUMA awareness for pinned pools on Linux (`affinity` feature). The
  topology is read from `/sys/devices/system/node` when the pool is
  built. Workers are pinned node by node, also when the kernel numbers
  CPUs alternately across sockets; a thread that runs out of work steals
  from its own node first, for loop ranges and nested `join`s alike; and
  the end of each round is counted per node, so only one arrival per node
  touches a cache line shared between nodes. Unpinned pools, single-node
  machines and other systems behave as before.
- `examples/scaling.rs`, a thread-count scaling report for looma and
  rayon, and `tests/numa.rs`, which checks worker placement against the
  kernel's NUMA report.

### Changed

- A top-level call made while another thread's call occupies the pool no
  longer waits for it: the caller works through its own range and moves
  the rest onto the pool once it is free. A top-level `join` on a busy
  pool runs both closures on the calling thread. `broadcast` still waits.
- `min_by_key` and `max_by_key` call the key function once per item
  instead of once per comparison, so the key type must now be `Send`.
- `ParallelIterator` and `IndexedParallelIterator` are sealed: they can
  be used but no longer implemented outside looma, so that their
  internals can change without a breaking release.
- `collect` after a `filter` reuses the first thread's buffer for the
  result, saving one copy (about 25% faster on one million items).
- The minimum supported Rust version is now 1.88 (was 1.100). CI runs
  the full test suite on 1.88.

### Fixed

- `ThreadPool::join` (and `scope`, which uses it), `broadcast` and the loop
  APIs such as `map_reduce` and `for_each` now install the pool when they
  run their closures on the calling thread: on a one-thread pool, under a
  budget of one, on a busy pool, or for a range too small to split. Free
  functions such as `looma::join` called inside those closures used the
  global pool instead.
- `current_num_threads` was documented as reporting the global pool; it
  reports the current pool, and now says so.
- A flaky `CancelToken` doctest.
- `scope` could deadlock when its tasks made parallel calls: a thread
  waiting in a task's nested `join` (or running a stolen piece of one)
  could pick up a helper, and that helper, or the other half of its lane
  on another thread, slept until the scope finished, while the task
  waited for it to return. On a 14-core Linux VM this hung about one run
  in five of `tasks_can_use_parallel_calls`. Helpers now sleep only when
  nothing below them, on their own thread or on the thread that started
  their lane, waits for them.

## [0.2.0] - 2026-12-15

No dependencies: looma now builds from the standard library alone.

### Added

- Parallel iterators under the names rayon uses, through
  `looma::prelude`: `par_iter`, `par_iter_mut` and `into_par_iter` on
  slices, `Vec`, arrays and integer ranges, plus `par_chunks` and
  `par_chunks_mut`. Adapters: `map`, `filter`, `filter_map`, `copied`,
  `cloned`, `enumerate`, `zip`. Consumers: `for_each`, `reduce`, `sum`,
  `product`, `count`, `min`, `max`, `min_by_key`, `max_by_key`, `collect`
  and `collect_into_vec`. No consumer allocates except `collect`.
- Early exit: `find_any`, `find_first`, `any`, `all`, `position_any` and
  `position_first` stop every thread once the answer is known.
- Cooperative cancellation: `CancelToken`, the `with_cancel` iterator
  adapter and `for_each_range_cancellable`.
- `ThreadPool::install` makes a pool the current one for free functions
  and iterators called inside it. Calls made inside a parallel closure
  now use the pool that is running them instead of the global pool.
- `ThreadPoolBuilder::pin_to_cores` (`affinity` feature) confines a pool
  to chosen cores.
- `MIGRATION.md`, a guide for moving from rayon.
- CI fails if a dependency is added, checks that the crate builds for
  FreeBSD, Android, iOS, 32-bit Linux and ARM Linux, and runs Miri on
  Windows as well as Linux.

### Changed

- The minimum supported Rust version is now 1.100 (was 1.85).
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

### Notes

- Cache-sized chunking for large memory-bound loops was measured and not
  adopted: no chunk size gave a consistent gain over the existing one.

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

[Unreleased]: https://github.com/gsoultan/looma/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/gsoultan/looma/releases/tag/v0.5.1
[0.5.0]: https://github.com/gsoultan/looma/releases/tag/v0.5.0
[0.4.1]: https://github.com/gsoultan/looma/releases/tag/v0.4.1
[0.4.0]: https://github.com/gsoultan/looma/releases/tag/v0.4.0
[0.3.1]: https://github.com/gsoultan/looma/releases/tag/v0.3.1
[0.3.0]: https://github.com/gsoultan/looma/releases/tag/v0.3.0
[0.2.0]: https://github.com/gsoultan/looma/releases/tag/v0.2.0
[0.1.0]: https://github.com/gsoultan/looma/releases/tag/v0.1.0
