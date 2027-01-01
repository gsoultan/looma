# looma

[![crates.io](https://img.shields.io/crates/v/looma.svg)](https://crates.io/crates/looma)
[![docs.rs](https://docs.rs/looma/badge.svg)](https://docs.rs/looma)
[![CI](https://github.com/gsoultan/looma/actions/workflows/ci.yml/badge.svg)](https://github.com/gsoultan/looma/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A zero-allocation data-parallel runtime for Rust: parallel iterators,
loops, reductions and `join` with lower dispatch latency and less CPU per
call than a general work-stealing scheduler.

* **Zero allocation per call.** Jobs live on the caller's stack. A
  counting-allocator test enforces it across every API except the few
  that must build something (`collect`, the stable `par_sort`) and
  `scope` and `spawn`, which box their tasks.
* **Fast dispatch.** Starting a parallel call is one atomic increment;
  small and medium loops run 6–9x faster than on rayon.
* **Parallel iterators.** `par_iter()`, `map`, `filter`, `fold`, `sum`,
  `collect`, `try_for_each`, `par_sort` and friends under the same names
  as rayon; see [MIGRATION.md](MIGRATION.md).
* **Early exit and cancellation.** `find_any`, `find_first`, `any`, `all`
  and a `CancelToken` stop every thread as soon as the answer is known.
* **Less CPU.** Idle threads spin briefly, then sleep on a futex.
* **No dependencies.** Only the standard library: the OS sleep, wake-up
  and core-pinning calls are declared in the crate itself.
* **Nested parallelism.** Loops, reductions and `join` can be called from
  inside each other and share the pool through work stealing.
* **Concurrent callers.** A thread that calls into a busy pool starts on its
  own call at once, helped by the threads the other call leaves idle.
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
| `scope`, 64 small tasks | 60.1 µs | 37.3 µs | **1.6x faster** |
| `scope`, 1,000 small tasks | 599 µs | 460 µs | **1.30x faster** |
| `par_iter().sum()`, 1M `u64` | 145 µs | 51.2 µs | **2.8x faster** |
| `par_iter_mut().for_each`, 1M | 257 µs | 103 µs | **2.5x faster** |
| `par_iter().map().collect()`, 1M | 271 µs | 162 µs | **1.67x faster** |
| `par_iter().find_any()`, 1M | 113 µs | 72.3 µs | **1.56x faster** |
| nested loops, 256 rows x 4,096 | 202 µs | 103 µs | **1.97x faster** |
| nested loops, 2 rows x 1,000,000 | 240 µs | 166 µs | **1.44x faster** |
| `join` of two 1M sums | 518 µs | 397 µs | **1.31x faster** |
| map 1M `f32` in place | 752 µs | 706 µs | tie |
| sum 10M `u64` | 857 µs | 941 µs | tie (memory-bound) |
| skewed work, 20k items | 578 µs | 572 µs | tie |
| recursive `join`, fib(30) | 460 µs | 419 µs | tie |

Three published crates, with rayon replaced by looma in `Cargo.toml` and
nothing else changed:

| Program | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| `fast_image_resize`, 320x240 to 80x60 | 467 µs | 182 µs | **2.6x faster** |
| `fast_image_resize`, 1080p to 480x270 | 2.33 ms | 1.82 ms | **1.28x faster** |
| `blake3`, 128 KiB | 36.1 µs | 10.7 µs | **3.4x faster** |
| `blake3`, 1 MiB | 85.2 µs | 51.2 µs | **1.7x faster** |
| `blake3`, 256 MiB | 14.9 ms | 14.8 ms | tie |
| `tokei`, 18,918 files | 892 ms | 900 ms | tie |

More sizes, and how to repeat this, are in
[BENCHMARKS.md](BENCHMARKS.md#three-published-crates).

CPU time per call, summed over all threads, and heap allocations:

| Workload | rayon CPU | looma CPU | rayon allocs | looma allocs |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 94.6 µs | 13.7 µs | 0 | 0 |
| sum 100k `u64` | 119 µs | 19.9 µs | 0 | 0 |
| `join` of two 50k sums | 104 µs | 26.3 µs | 0 | 0 |
| batch of 64 tasks | 153 µs | 20.9 µs | 64 | 0 |

The VM's speed drifts by 10–15% between runs, so treat differences under
about 10% as noise. The `join` row comes from a later run (see
[BENCHMARKS.md](BENCHMARKS.md#end-of-round-wake-ups-031)). The four
ties are at the hardware limit: each is within noise of a static split
with no scheduling cost at all, or of the sequential time divided by four. Tiny loops are still fastest sequentially (summing 1k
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
looma = "0.7"
```

Optional features: `stats` (live per-thread counters) and `affinity` (pin
worker threads to cores, or to cores you choose). Requires Rust 1.88 or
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

More worked examples (word counts with `fold`, parsing that stops at the
first error, per-thread scratch buffers, sorts, scopes) are in
[`examples/recipes.rs`](examples/recipes.rs).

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
| `scope(\|s\| s.spawn(..))` | spawn tasks of any type that may borrow from the caller; allocates one box per task |
| `spawn(f)` | start a task in the background and go on; allocates one box |
| `broadcast(f)` | run `f` once on every thread |
| `current_thread_index()` | which thread of the pool this is |
| `with_max_threads(n, f)` | cap the threads used by every call made inside `f` |
| `for_each_range_cancellable(range, &token, f)` | like `for_each_range`, stops early once `token` is cancelled |
| `prelude::*` | parallel iterators and sorts: `par_iter`, `par_iter_mut`, `into_par_iter`, `par_chunks`, `par_sort`, ... |

Every free function and iterator uses the current pool: the one whose
`ThreadPool::install` closure you are in, or a lazily created global pool.
The global pool has one thread per available core, or as many as the
environment variable `LOOMA_NUM_THREADS` says.
The same methods exist on `ThreadPool`, which you configure with
`ThreadPool::builder()` (thread count, spin budget, stack size, thread
names, start, exit and panic handlers, and core pinning with the `affinity`
feature).

### Parallel iterators

| | |
|---|---|
| Sources | `par_iter()`, `par_iter_mut()`, `into_par_iter()` on slices, `Vec`, arrays, integer ranges (`a..b` and `a..=b`, up to `u128`/`i128`), `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `VecDeque`, `LinkedList`, `BinaryHeap`, `Option` and `Result`; `par_chunks`, `par_chunks_mut`, `par_chunks_exact`, `par_chunks_exact_mut`, `par_chunk_by`, `par_windows`; `par_lines`, `par_split_whitespace`, `par_chars`, `par_char_indices`, `par_bytes` on strings; `par_drain` on `Vec`, `VecDeque`, `HashMap`, `HashSet` and `BinaryHeap`; `par_bridge()` on any sequential iterator; your own collections, through [`iter::plumbing`](https://docs.rs/looma/latest/looma/iter/plumbing/) |
| Adapters | `map`, `filter`, `filter_map`, `flat_map`, `flat_map_iter`, `flatten`, `flatten_iter`, `copied`, `cloned`, `inspect`, `update`, `enumerate`, `zip`, `zip_eq`, `chain`, `chunks`, `rev`, `take`, `skip`, `step_by`, `map_init`, `map_with`, `fold`, `fold_with`, `try_fold`, `try_fold_with`, `with_min_len`, `with_max_len`, `positions`, `with_cancel` |
| Consumers | `for_each`, `for_each_init`, `for_each_with`, `reduce`, `reduce_with`, `sum`, `product`, `count`, `min`, `max`, `min_by`, `max_by`, `min_by_key`, `max_by_key`, `cmp`, `partial_cmp`, `eq`, `ne`, `collect`, `collect_into_vec`, `par_extend`, `unzip`, `partition` |
| Early exit | `find_any`, `find_first`, `find_last`, `find_map_any`, `find_map_first`, `find_map_last`, `any`, `all`, `position_any`, `position_first`, `position_last`, `try_for_each`, `try_for_each_init`, `try_for_each_with`, `try_reduce`, `try_reduce_with` |
| Sorting | `par_sort`, `par_sort_by`, `par_sort_by_key`, `par_sort_by_cached_key`, `par_sort_unstable`, `par_sort_unstable_by`, `par_sort_unstable_by_key` |

Each thread runs its share of the chain as an ordinary sequential
iterator, so the compiler inlines and vectorizes it like a hand-written
loop. No consumer allocates except the ones that build a result
(`collect`, `par_extend`, `unzip`, `partition`, `chunks`): once when the
length is known, plus one buffer per thread after a `filter` or `flat_map`.
Maps, sets, lists and heaps cannot be split in place, so the calling thread
first gathers references to their items in a `Vec`. (On
macOS, `par_bridge` also makes one small allocation, for its lock.)
`collect` builds a
`Vec`, `String`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`,
`VecDeque`, `BinaryHeap` or `Box<[T]>`, and a `Result` or `Option` of
any of them, which stops at the first error. `collect_into_vec` reuses a
vector you already have.

Items that are too cheap to split finely can be kept together with
`with_min_len(n)`, which also keeps a short input on the calling thread.
`par_sort_unstable` does not allocate; `par_sort` needs a buffer of the
slice's length, as the standard library's stable sort does.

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

### NUMA machines

On Linux, a pinned pool (`pin_threads(true)` or `pin_to_cores`) reads the
NUMA topology from `/sys/devices/system/node` when it is built, and:

* with fewer threads than CPUs, `pin_threads(true)` takes separate physical
  cores before the second hardware thread of any core;
* pins workers node by node, so that consecutive workers share a node even
  when the kernel numbers CPUs alternately across sockets. Each node then
  gets a contiguous share of every loop, as its first block;
* has a thread that runs out of work steal from threads on its own node
  before trying other nodes, for both loop ranges and nested `join`s;
* counts the end of each round per node, so that only one arrival per node
  touches a cache line shared across nodes.

Memory placement is left to the OS: data is local to the node that first
wrote it, so initialize large inputs with a parallel loop on the same pool
to spread them over the nodes the loop will read them from. Without
pinning, or on one node, or off Linux, the pool behaves exactly as before.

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

### Scoped tasks

For a few tasks of different types, or tasks discovered as you go,
`scope` spawns closures that may borrow from the caller. Tasks go to the
deque of the thread that spawns them, where idle threads steal them, so
thousands of small tasks are fine, and so are scopes inside other parallel
calls. Each task is boxed, so this allocates; for
loops and recursive splits, `join` and the iterators stay faster.

```rust
let (mut parsed, mut checked) = (None, false);
looma::scope(|s| {
    s.spawn(|_| parsed = Some(parse(&input)));
    s.spawn(|_| checked = validate(&input));
});
```

### Background tasks

`spawn` starts a task that nobody waits for, which must therefore own what
it uses. Send the result over a channel if you need one.

```rust
let (sender, receiver) = std::sync::mpsc::channel();
looma::spawn(move || sender.send(compress(&file)).unwrap());
```

Tasks start in order, as many at a time as the pool has threads. Parallel
calls never wait for them: a call goes on without the workers that are busy
with a task. The first `spawn` starts one extra thread, in place of the
calling thread, which does not run tasks. Dropping a pool waits for its
tasks. A panic in a task aborts the process, as in rayon, unless the pool
has a `panic_handler`.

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
| NUMA | Pinned workers are placed node by node; thieves try their own node first; round completion is counted per node. |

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
│   ├── scope.rs      scope, in_place_scope, Scope::spawn
│   ├── spawn.rs      spawn
│   └── cancel.rs     CancelToken, for_each_range_cancellable
├── iter/             parallel iterators
│   ├── mod.rs        traits, consumers, early-exit search
│   ├── sources.rs    slices, ranges, chunks, windows
│   ├── moving.rs     Vec by value, par_drain
│   ├── plumbing.rs   iterators over your own collections
│   ├── plumbing/     one module per trait: MapItem, Source, Producer, UnindexedProducer
│   ├── collections.rs  maps, sets, deques, lists, heaps, Option, Result
│   ├── text.rs       lines, words and characters of a string
│   ├── chunk_by.rs   par_chunk_by
│   ├── adapters.rs   map, filter, zip, take, skip, fold, with_min_len, ...
│   ├── adapters/     inspect, flatten, chunks, positions, try_fold, *_with
│   ├── collect.rs    collect into collections, Result and Option; par_extend
│   ├── sort.rs       par_sort_unstable
│   └── sort/stable.rs  par_sort
├── pool/             the runtime
│   ├── mod.rs        ThreadPool, the split/fold dispatch core, nested splitting
│   ├── builder.rs    ThreadPoolBuilder, BuildError
│   ├── affinity.rs   core pinning OS calls (`affinity` feature)
│   ├── numa.rs       NUMA topology from sysfs (`affinity` feature)
│   ├── registry.rs   shared state, worker loop, submission sessions
│   ├── round_end.rs  end of a round: help others, then count down
│   ├── attendance.rs  which workers are asleep or away, so rounds skip them
│   ├── guests.rs     callers that find the pool busy, and their deques
│   ├── guest_call.rs  running such a call, and workers helping with it
│   ├── background.rs  spawned tasks: queue, extra thread, wake-ups
│   ├── piece_len.rs  bounds on how many items go to a thread at a time
│   ├── job.rs        type-erased stack job reference
│   ├── stack_job.rs  stealable stack job for nested calls
│   ├── stealing.rs   per-thread deques, help loop, nested join
│   ├── task_scope.rs  tasks of a scope: spawning, backlog, completion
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
    ├── arrivals.rs   per-node arrival counting for the end of a round
    ├── merge_slot.rs allocation-free result combining
    ├── spin.rs       spin/yield policy
    └── futex.rs      OS wait-on-address calls (futex, WaitOnAddress, __ulock)
```

## Limitations

* **Not all of rayon's iterators.** Most sources, adapters and consumers
  are there, but not, for example, `interleave`, `partition_map` or
  `take_any`. [MIGRATION.md](MIGRATION.md) lists what to write instead.
* **`flat_map` splits the outer iterator only.** What one outer item
  expands to is processed on one thread.
* **Compute only.** looma is for CPU-bound work. It has no async support
  and closures should not block on I/O: a blocked thread holds up the
  whole parallel call.
* **The first caller has priority.** When another thread's call already
  occupies the pool, a new top-level call does not wait: it runs on its own
  thread, and pool threads join it when they run out of work in the first
  call. Two exceptions: `broadcast` waits for the pool and for every
  thread of it, and once a pool has more waiting callers than places for
  them (two per thread, at least 16), the rest run on their own thread
  alone.
* **A nested `broadcast`, or a call on a different pool** than the one
  running the enclosing closure, runs on the current thread.
* **`scope` and `spawn` allocate.** Each spawned task is boxed.
* **`current_thread_index` is not unique** when several threads use one pool
  at once: each caller is number 0.
* **`reduce` must be associative and commutative**, because pieces are
  combined in whatever order threads finish. The deterministic variants
  only need associativity.
* **Large memory-bound loops and recursive `join` are on par with rayon**,
  not faster. Once a loop is limited by memory bandwidth, the scheduler
  has nothing left to save: cache-sized chunking was measured for 0.2.0
  and made no consistent difference, so it was not added. The wins are in
  dispatch cost, CPU use, nested loops and early exit.
* **Tiny loops are still fastest sequentially.** Keep a sequential path
  for inputs that take well under a microsecond, or set
  `with_min_len(n)` so that short inputs stay on the calling thread.
* **Deep recursion is bounded.** More than 1,024 pending nested joins on
  one thread makes the deeper levels run sequentially.

## looma or rayon?

Pick looma when parallel calls are frequent and short (per-frame work,
request handlers, simulation steps), when you need to know that a call
does not allocate, when idle CPU matters, or when you want deterministic
float reductions, thread budgets or cancellation. Pick rayon when you
need its full iterator catalogue, parallel iterators of your own, or a
scheduler that has been in production for years.
Large memory-bound loops and deep recursive `join` perform about the
same on both. The two can live in one program; each keeps its own
threads.

## looma and kinetio

looma handles CPU-bound, data-parallel work.
[kinetio](https://crates.io/crates/kinetio) handles I/O. They
solve different problems and are meant to be used together: do the I/O in
kinetio and hand the heavy computation to looma. To keep the two off each
other's cores, give looma its own with `pin_to_cores` (`affinity`
feature).

## Verification

* `cargo test`: unit and integration tests, including panic propagation
  in every operation, nested calls, concurrent submitters, scopes and background tasks.
* `tests/zero_alloc.rs`: a counting global allocator asserts that 200
  rounds of every non-allocating API (parallel iterators, unstable sorts,
  early exits, fallible consumers, cancellation, nested joins, nested
  loops, deterministic reductions and thread budgets included) make
  **zero** heap allocations.
* `tests/properties.rs`: seeded random loops, reductions and iterator
  chains checked against sequential results, plus an ignored soak test of
  sleep and wake-up (`LOOMA_SOAK_SECS=300 cargo test --release --test
  properties -- --ignored`), which the nightly workflow runs on Linux,
  macOS and Windows.
* `tests/nested_loops.rs`: loops and reductions inside other parallel
  calls, including thread spread, budgets and panics.
* `tests/busy_pool.rs`: calls from several threads at once: that idle
  threads help, that the first caller never waits for that help, budgets,
  panics and lost wake-ups.
* `tests/par_iter.rs`: parallel iterators against their sequential
  equivalents, early exit, cancellation, pool selection, and that owned
  items are dropped exactly once on every path.
* `tests/iter_methods.rs`: the less common iterator methods, strings and
  collections, each against the standard library's sequential version.
* `tests/env.rs`: `LOOMA_NUM_THREADS`, in child processes.
* `tests/sort.rs`: both sorts on random, ordered, nearly ordered, repetitive
  and lopsided inputs, items of many sizes, and comparisons that panic or contradict
  themselves.
* `tests/features.rs`: deterministic reductions, budgets, stats and core
  selection, alone and combined.
* `tests/numa.rs` (`affinity`, Linux): checks against the kernel's own
  report that pinned workers fill one NUMA node before the next, and that
  a pool with a thread per physical core gives each worker its own. The
  first check was run in QEMU guests with two interleaved and four
  round-robin nodes; see [BENCHMARKS.md](BENCHMARKS.md#scaling-and-numa).
* `cargo run --release --example scaling`: speedup over one thread for
  each workload, for looma and rayon, at 1, 2, 4, ... threads.
* `cargo run --release --example contention`: several threads calling into
  one pool, for looma and rayon.
* `cargo +nightly miri test --all-features --lib --test correctness
  --test panics --test nested_join --test nested_loops --test features
  --test par_iter --test iter_methods --test properties --test scope --test sleep_release
  --test busy_pool --test spawn --test drain`: checks the unsafe code (stack jobs, stolen jobs,
  disjoint sub-slices, `UnsafeCell` protocols, stable merges). CI also runs the library's tests under Miri
  on Windows, where Miri checks the real `WaitOnAddress` calls; on Linux
  and macOS Miri cannot run the raw OS calls, so there the portable
  fallback is checked instead.
* `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`: exhaustively
  model-checks the lock-free steal range, the job deque, the sleep and
  wake-up handshake of the epoch signal, and the completion latch, and
  checks whole rounds with two and three threads, with a bounded number of
  preemptions, for workers that fall asleep before the round ends or are
  away helping another caller.
* `scripts/bench-regression.py`: runs the benchmarks of the last release
  and of the working tree in turns on one machine, and fails if one became
  more than 25% slower. The nightly workflow runs it.
* `scripts/vs-rayon.py`: lists every benchmark against rayon's after
  `cargo bench --bench vs_rayon`, the ones that rayon wins first. The nightly
  workflow runs it too.
* `cargo clippy --all-targets --all-features` with `clippy::pedantic` and
  `undocumented_unsafe_blocks` enabled in `Cargo.toml`.

Minimum supported Rust version: 1.88 (edition 2024).

## Releasing

Bump `version` in `Cargo.toml`, add the release to `CHANGELOG.md`, merge to
`main`, then push a matching tag:

```sh
git tag v0.7.0 && git push origin v0.7.0
```

The `Release` workflow checks that the tag matches `Cargo.toml`, runs the
full CI suite and publishes to crates.io through Trusted Publishing, so no
API token is stored in the repository.

## License

Copyright (c) 2026 Gembit Soultan Shirazi. Licensed under the [MIT License](LICENSE).
