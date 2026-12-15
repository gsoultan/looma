# spindle

A zero-allocation data-parallel runtime for Rust, tuned for flat loops:
lower dispatch latency and less CPU per call than a general work-stealing
scheduler.

```rust
let data: Vec<u64> = (0..1_000_000).collect();

// Fold contiguous pieces (vectorizable), then combine per-thread results.
let sum = spindle::fold_reduce(
    0..data.len(),
    || 0u64,
    |acc, piece| acc + data[piece].iter().sum::<u64>(),
    |a, b| a + b,
);

let mut values = vec![1.0f32; 1_000_000];
spindle::for_each_mut(&mut values, |x| *x = x.mul_add(0.5, 1.0));

let (a, b) = spindle::join(|| 1 + 1, || "two");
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
| `join(a, b)` | run two closures in parallel |
| `run_all(&mut [F])` | run a batch of tasks with one wake-up |
| `broadcast(f)` | run `f` once on every thread |

Every free function uses a lazily created global pool. The same methods
exist on `ThreadPool`, which you configure with `ThreadPool::builder()`
(thread count, spin budget, stack size, and core pinning with the
`affinity` feature).

## Design

| Cost in a general scheduler | What spindle does instead |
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
├── api/              public operations, one module per family
│   ├── for_each.rs   for_each_index / for_each_range / for_each(_mut) / for_each_subslice_mut
│   ├── reduce.rs     map_reduce / fold_reduce
│   ├── join.rs       join
│   ├── batch.rs      run_all
│   └── broadcast.rs  broadcast
├── pool/             the runtime
│   ├── mod.rs        ThreadPool and the split/fold dispatch core
│   ├── builder.rs    ThreadPoolBuilder, BuildError, core pinning
│   ├── registry.rs   shared state, worker loop, submission sessions
│   ├── job.rs        type-erased stack job reference
│   ├── stack_job.rs  stealable stack job for nested join
│   ├── stealing.rs   per-thread deques, help loop, nested join
│   ├── context.rs    nested-call detection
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
    └── futex.rs      OS wait-on-address wrapper
```

### Trade-offs

* **Nested `join` uses work stealing; other nested calls run sequentially.**
  A `join` inside a parallel closure pushes its second half onto a bounded,
  preallocated per-thread deque that idle threads steal from, so recursive
  divide-and-conquer scales. A nested loop or reduction runs on the current
  thread, since the outer call already uses every thread.
* **One round at a time per pool.** Calls from different external threads
  queue on a lock rather than interleave.
* **`reduce` must be associative and commutative.** Pieces are combined in
  whatever order threads finish.

## Benchmarks

4-core Intel Xeon @ 2.1 GHz cloud VM (no SMT), Linux, Rust 1.97, rayon
1.12, both runtimes using their default global pool of 4 threads. See
[`BENCHMARKS.md`](BENCHMARKS.md) for the full tables and how to reproduce
them.

```sh
cargo bench --bench vs_rayon           # criterion timings
cargo run --release --example compare  # wall time, CPU time and allocations
```

## Verification

* `cargo test`: unit and integration tests, including panic propagation,
  nested calls and concurrent submitters.
* `tests/zero_alloc.rs`: a counting global allocator asserts that 1,400
  parallel calls across every API make **zero** heap allocations.
* `cargo +nightly miri test --lib --test correctness --test panics`: checks
  the unsafe code (stack jobs, disjoint sub-slices, `UnsafeCell` protocol).
* `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`: exhaustively
  model-checks the lock-free steal range.
* `cargo clippy --all-targets --all-features` with `clippy::pedantic` and
  `undocumented_unsafe_blocks` enabled in `Cargo.toml`.

Minimum supported Rust version: 1.85 (edition 2024).

## License

Copyright (c) 2026 Gembit Soultan Shirazi. Licensed under the [MIT License](LICENSE).
