# looma

[![crates.io](https://img.shields.io/crates/v/looma.svg)](https://crates.io/crates/looma)
[![docs.rs](https://docs.rs/looma/badge.svg)](https://docs.rs/looma)
[![CI](https://github.com/gsoultan/looma/actions/workflows/ci.yml/badge.svg)](https://github.com/gsoultan/looma/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A zero-allocation data-parallel runtime for Rust: parallel iterators,
loops, reductions and `join` with lower dispatch latency and less CPU per
call than a general work-stealing scheduler.

* **Zero allocation per call.** Jobs live on the caller's stack. A
  counting-allocator test enforces it across every API.
* **Fast dispatch.** Starting a parallel call is one atomic increment;
  small and medium loops run 6–9x faster than on rayon.
* **Parallel iterators.** `par_iter()`, `map`, `filter`, `sum`, `collect`
  and friends under the same names as rayon; see
  [MIGRATION.md](MIGRATION.md).
* **Early exit and cancellation.** `find_any`, `find_first`, `any`, `all`
  and a `CancelToken` stop every thread as soon as the answer is known.
* **Less CPU.** Idle threads spin briefly, then sleep on a futex.
* **No dependencies.** Only the standard library: the OS sleep, wake-up
  and core-pinning calls are declared in the crate itself.
* **Nested parallelism.** Loops, reductions and `join` can be called from
  inside each other and share the pool through work stealing.
* **Deterministic reductions.** Bit-identical results for any thread
  count, even for floating-point sums.
* **Thread budgets.** Cap the threads a region of code may use, without a
  second pool.
* **Live stats.** Optional per-thread counters for steals, items and idle
  time.

## Benchmarks

looma against rayon 1.12, both on their default global pool of 4 threads
(4-core Intel Xeon @ 2.1 GHz cloud VM, Linux, Rust 1.100, criterion medians):

| Benchmark | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| sum 1k `u64` | 38.5 µs | 4.35 µs | **8.9x faster** |
| sum 100k `u64` | 34.3 µs | 5.67 µs | **6.0x faster** |
| map 1k `f32` in place | 37.1 µs | 6.08 µs | **6.1x faster** |
| batch of 64 tasks | 78.7 µs | 27.2 µs | **2.9x faster** |
| `par_iter().sum()`, 1M `u64` | 145 µs | 51.2 µs | **2.8x faster** |
| `par_iter_mut().for_each`, 1M | 257 µs | 103 µs | **2.5x faster** |
| `par_iter().map().collect()`, 1M | 271 µs | 162 µs | **1.67x faster** |
| `par_iter().find_any()`, 1M | 113 µs | 72.3 µs | **1.56x faster** |
| nested loops, 256 rows x 4,096 | 202 µs | 103 µs | **1.97x faster** |
| nested loops, 2 rows x 1,000,000 | 240 µs | 166 µs | **1.44x faster** |
| `join` of two 1M sums | 503 µs | 466 µs | tie |
| map 1M `f32` in place | 752 µs | 706 µs | tie |
| sum 10M `u64` | 857 µs | 941 µs | tie (memory-bound) |
| skewed work, 20k items | 578 µs | 572 µs | tie |
| recursive `join`, fib(30) | 460 µs | 419 µs | tie |

CPU time per call, summed over all threads, and heap allocations:

| Workload | rayon CPU | looma CPU | rayon allocs | looma allocs |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 94.6 µs | 13.7 µs | 0 | 0 |
| sum 100k `u64` | 119 µs | 19.9 µs | 0 | 0 |
| `join` of two 50k sums | 104 µs | 26.3 µs | 0 | 0 |
| batch of 64 tasks | 153 µs | 20.9 µs | 64 | 0 |

The VM's speed drifts by 10–15% between runs, so treat differences under
about 10% as noise. Tiny loops are still fastest sequentially (summing 1k
integers takes about 85 ns on one core). Full tables, two-core results
and notes are in [`BENCHMARKS.md`](BENCHMARKS.md). Reproduce with:

```sh
cargo bench --bench vs_rayon           # criterion timings
cargo run --release --example compare  # wall time, CPU time and allocations
```

## Install

```sh
cargo add looma
```

or add it to `Cargo.toml`:

```toml
[dependencies]
looma = "0.2"
```

Optional features: `stats` (live per-thread counters) and `affinity` (pin
worker threads to cores, or to cores you choose). Requires Rust 1.100 or
newer.

## Quick start

With parallel iterators (coming from rayon? read
[MIGRATION.md](MIGRATION.md)):

```rust
use looma::prelude::*;

let data: Vec<u64> = (0..1_000_000).collect();

let sum: u64 = data.par_iter().map(|x| x * 2).sum();
let evens: Vec<u64> = data.par_iter().copied().filter(|x| x % 2 == 0).collect();
let first = data.par_iter().position_first(|&x| x > 900_000);
```

Or with index ranges and slices directly:

```rust
let data: Vec<u64> = (0..1_000_000).collect();

// Fold contiguous pieces (vectorizable), then combine per-thread results.
let sum = looma::fold_reduce(
    0..data.len(),
    || 0u64,
    |acc, piece| acc + data[piece].iter().sum::<u64>(),
    |a, b| a + b,
);

let mut values = vec![1.0f32; 1_000_000];
looma::for_each_mut(&mut values, |x| *x = x.mul_add(0.5, 1.0));

let (a, b) = looma::join(|| 1 + 1, || "two");
```

## API

| Operation | What it does |
|---|---|
| `for_each_index(range, f)` | `f(i)` for every index |
| `for_each_range(range, f)` | `f(piece)` on disjoint contiguous sub-ranges |
| `for_each(&[T], f)` / `for_each_mut(&mut [T], f)` | per element |
| `for_each_subslice_mut(&mut [T], f)` | `f(offset, &mut [T])` on disjoint sub-slices |
| `map_reduce(range, identity, map, reduce)` | map each index, combine |
| `fold_reduce(range, identity, fold, reduce)` | fold contiguous pieces, combine |
| `map_reduce_deterministic(range, chunk_len, ..)` / `fold_reduce_deterministic(..)` | same, with bit-identical results for any thread count |
| `join(a, b)` | run two closures in parallel; recursion is parallel at every level |
| `run_all(&mut [F])` | run a batch of tasks with one wake-up |
| `broadcast(f)` | run `f` once on every thread |
| `with_max_threads(n, f)` | cap the threads used by every call made inside `f` |
| `for_each_range_cancellable(range, &token, f)` | like `for_each_range`, stops early once `token` is cancelled |
| `prelude::*` | parallel iterators: `par_iter`, `par_iter_mut`, `into_par_iter`, `par_chunks`, `par_chunks_mut` |

Every free function and iterator uses the current pool: the one whose
`ThreadPool::install` closure you are in, or a lazily created global pool.
The same methods exist on `ThreadPool`, which you configure with
`ThreadPool::builder()` (thread count, spin budget, stack size, and core
pinning with the `affinity` feature).

### Parallel iterators

| | |
|---|---|
| Sources | `par_iter()`, `par_iter_mut()`, `into_par_iter()` on slices, `Vec`, arrays and integer ranges; `par_chunks(n)`, `par_chunks_mut(n)` |
| Adapters | `map`, `filter`, `filter_map`, `copied`, `cloned`, `enumerate`, `zip`, `with_cancel` |
| Consumers | `for_each`, `reduce`, `sum`, `product`, `count`, `min`, `max`, `min_by_key`, `max_by_key`, `collect`, `collect_into_vec` |
| Early exit | `find_any`, `find_first`, `any`, `all`, `position_any`, `position_first` |

Each thread runs its share of the chain as an ordinary sequential
iterator, so the compiler inlines and vectorizes it like a hand-written
loop. No consumer allocates except `collect`, which has to build the
result: once when the length is known, plus one buffer per thread after a
`filter`. `collect_into_vec` reuses a vector you already have.

### Early exit and cancellation

Searches stop every thread shortly after one of them finds a match:

```rust
use looma::prelude::*;

let hit = data.par_iter().find_any(|x| x.is_match());       // any match
let first = data.par_iter().position_first(|x| x.is_match()); // lowest index
```

For anything else, share a `CancelToken`. It is one atomic flag, checked
between blocks of items:

```rust
use looma::{CancelToken, prelude::*};

let token = CancelToken::new();
let finished = looma::for_each_range_cancellable(0..jobs.len(), &token, |piece| {
    for job in &jobs[piece] {
        if job.run().is_err() {
            token.cancel();
        }
    }
});
```

### Choosing cores

With the `affinity` feature, `pin_to_cores` confines a pool to the cores
you list, for example to leave the others to an I/O runtime:

```rust
let pool = looma::ThreadPool::builder().pin_to_cores([4, 5, 6, 7]).build()?;
pool.install(|| heavy_computation());
```

### Nested parallelism

Any of these calls can be made from inside another one. The inner call
shares the pool's threads through work stealing instead of running
sequentially, and still allocates nothing:

```rust
let total = looma::map_reduce(
    0..rows.len(),
    || 0u64,
    |r| looma::map_reduce(0..rows[r].len(), || 0u64, |c| rows[r][c], |a, b| a + b),
    |a, b| a + b,
);
```

### Deterministic reductions

Parallel float sums normally depend on how work happened to be split.
`map_reduce_deterministic` and `fold_reduce_deterministic` cut the range
into fixed chunks and combine them in a fixed binary tree, so the result is
bit-for-bit identical across runs, thread counts and thread budgets. Load
is balanced by stealing whole subtrees, which never changes the tree.

```rust
let total = looma::map_reduce_deterministic(
    0..values.len(), 4096, || 0.0f64, |i| values[i], |a, b| a + b,
);
```

### Per-call thread budgets

`with_max_threads` limits a region of code to part of the pool, with no
second pool and no extra threads. Threads outside the budget skip the round.

```rust
// Leave two cores free for the audio thread.
looma::with_max_threads(2, || looma::for_each_mut(&mut frame, shade));
```

### Live stats

With the `stats` feature, each thread keeps cache-padded counters (items
processed, rounds, range steals, job steals, idle time) updated with relaxed
atomics. Read them at any time with `pool.worker_stats(i)` and
`pool.total_stats()`. Without the feature the hooks compile to nothing.

## Design

| Cost in a general scheduler | What looma does instead |
|---|---|
| Job objects and queues | The closure stays on the caller's stack; workers get one pointer to it. The caller works as participant 0. |
| Deque push/pop per split | Each thread starts with one contiguous block and claims pieces from its front with an uncontended CAS on its own cache line. |
| Recursive adaptive splitting | A thread that runs dry steals the **back half of another thread's remaining range** in a single CAS. State is one packed `AtomicU64` per thread. |
| Per-worker wake-ups | One epoch counter: a wake-up is one atomic increment, plus one `futex_wake` only if a worker actually went to sleep. |
| Idle spinning | Bounded spin (`pause`), a few yields, then the thread parks on a futex. |
| False sharing | All hot atomics are padded to 128 bytes. |

```
src/
├── lib.rs            crate docs and public re-exports
├── stats.rs          live counters (`stats` feature)
├── api/              public operations, one module per family
│   ├── for_each.rs   for_each_index / for_each_range / for_each(_mut) / for_each_subslice_mut
│   ├── reduce.rs     map_reduce / fold_reduce and deterministic variants
│   ├── join.rs       join
│   ├── batch.rs      run_all
│   ├── broadcast.rs  broadcast
│   └── cancel.rs     CancelToken, for_each_range_cancellable
├── iter/             parallel iterators
│   ├── mod.rs        traits, consumers, early-exit search
│   ├── sources.rs    slices, Vec, ranges, chunks
│   ├── adapters.rs   map, filter, zip, enumerate, with_cancel, ...
│   └── collect.rs    collect into Vec
├── pool/             the runtime
│   ├── mod.rs        ThreadPool, the split/fold dispatch core, nested splitting
│   ├── builder.rs    ThreadPoolBuilder, BuildError
│   ├── affinity.rs   core pinning OS calls (`affinity` feature)
│   ├── registry.rs   shared state, worker loop, submission sessions
│   ├── job.rs        type-erased stack job reference
│   ├── stack_job.rs  stealable stack job for nested calls
│   ├── stealing.rs   per-thread deques, help loop, nested join
│   ├── context.rs    current participant, current pool, thread budgets
│   └── global.rs     global pool
├── sched/            scheduling policy
│   ├── mod.rs        static partition + steal loop
│   ├── deque.rs      bounded Chase-Lev deque (loom-checked)
│   └── steal_range.rs  packed lock-free range (loom-checked)
└── sync/             primitives
    ├── cache_padded.rs
    ├── signal.rs     epoch broadcast (spin, then futex)
    ├── latch.rs      completion latch
    ├── merge_slot.rs allocation-free result combining
    ├── spin.rs       spin/yield policy
    └── futex.rs      OS wait-on-address calls (futex, WaitOnAddress, __ulock)
```

## Limitations

* **A focused iterator set.** The common sources, adapters and consumers
  are there, but not all of rayon's: no `flat_map`, `fold`, `chain`,
  `par_bridge`, `try_*` or `par_sort`. [MIGRATION.md](MIGRATION.md) lists
  what to write instead.
* **Compute only.** looma is for CPU-bound work. It has no async support
  and closures should not block on I/O: a blocked thread holds up the
  whole parallel call.
* **One top-level call at a time per pool.** Calls from different external
  threads queue on a lock rather than interleave. Calls nested inside a
  parallel closure do run concurrently, through work stealing.
* **A nested `broadcast`, or a call on a different pool** than the one
  running the enclosing closure, runs on the current thread.
* **`reduce` must be associative and commutative**, because pieces are
  combined in whatever order threads finish. The deterministic variants
  only need associativity.
* **Large memory-bound loops and recursive `join` are on par with rayon**,
  not faster. Once a loop is limited by memory bandwidth, the scheduler
  has nothing left to save: cache-sized chunking was measured for 0.2.0
  and made no consistent difference, so it was not added. The wins are in
  dispatch cost, CPU use, nested loops and early exit.
* **Tiny loops are still fastest sequentially.** Keep a sequential path
  for inputs that take well under a microsecond.
* **Deep recursion is bounded.** More than 1,024 pending nested joins on
  one thread makes the deeper levels run sequentially.

## looma and kinetio

looma handles CPU-bound, data-parallel work. kinetio handles I/O. They
solve different problems and are meant to be used together: do the I/O in
kinetio and hand the heavy computation to looma. To keep the two off each
other's cores, give looma its own with `pin_to_cores` (`affinity`
feature).

## Verification

* `cargo test`: unit and integration tests, including panic propagation,
  nested calls and concurrent submitters.
* `tests/zero_alloc.rs`: a counting global allocator asserts that 6,200
  parallel calls across every API (parallel iterators, early exits,
  cancellation, nested joins, nested loops, deterministic reductions and
  thread budgets included) make **zero** heap
  allocations.
* `tests/nested_loops.rs`: loops and reductions inside other parallel
  calls, including thread spread, budgets and panics.
* `tests/par_iter.rs`: parallel iterators against their sequential
  equivalents, early exit, cancellation, pool selection, and that owned
  items are dropped exactly once on every path.
* `tests/features.rs`: deterministic reductions, budgets, stats and core
  selection, alone and combined.
* `cargo +nightly miri test --all-features --lib --test correctness --test
  panics --test nested_join --test nested_loops --test features --test par_iter`: checks the unsafe code (stack
  jobs, stolen jobs, disjoint sub-slices, `UnsafeCell` protocols). CI also
  runs the library's tests under Miri on Windows, where Miri checks the
  real `WaitOnAddress` calls; on Linux and macOS Miri cannot run the raw
  OS calls, so there the portable fallback is checked instead.
* `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`: exhaustively
  model-checks the lock-free steal range and the job deque.
* `cargo clippy --all-targets --all-features` with `clippy::pedantic` and
  `undocumented_unsafe_blocks` enabled in `Cargo.toml`.

Minimum supported Rust version: 1.100 (edition 2024).

## Releasing

Bump `version` in `Cargo.toml`, add the release to `CHANGELOG.md`, merge to
`main`, then push a matching tag:

```sh
git tag v0.2.0 && git push origin v0.2.0
```

The `Release` workflow checks that the tag matches `Cargo.toml`, runs the
full CI suite and publishes to crates.io through Trusted Publishing, so no
API token is stored in the repository.

## License

Copyright (c) 2026 Gembit Soultan Shirazi. Licensed under the [MIT License](LICENSE).
