# Benchmarks

**Machine:** 4-core Intel Xeon @ 2.1 GHz cloud VM (no SMT), Linux.
**Toolchain:** Rust 1.100, `codegen-units = 1`, thin LTO. rayon 1.12.
Both runtimes use their default global pool of 4 threads. This is a shared
VM whose speed drifts by 10–15% between runs, so every table below comes
from a single run, and differences under about 10% are noise.

## Timing (criterion, median)

`cargo bench --bench vs_rayon -- --warm-up-time 1 --measurement-time 3`

| Benchmark | sequential | rayon | looma | looma vs rayon |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 85 ns | 38.5 µs | 4.35 µs | **8.9x faster** |
| sum 100k `u64` | 9.06 µs | 34.3 µs | 5.67 µs | **6.0x faster** |
| sum 10M `u64` | 4.15 ms | 857 µs | 941 µs | tie (memory-bound) |
| map 1k `f32` in place | 2.39 µs | 37.1 µs | 6.08 µs | **6.1x faster** |
| map 1M `f32` in place | 2.43 ms | 752 µs | 706 µs | tie |
| skewed work, 20k items |  | 578 µs | 572 µs | tie |
| batch of 64 tasks |  | 78.7 µs (`scope`) | 27.2 µs (`run_all`) | **2.9x faster** |
| `join` of two 1M sums |  | 503 µs | 466 µs | tie |
| recursive `join`, fib(30), cutoff 20 |  | 460 µs | 419 µs | tie |
| recursive `join`, fib(30), cutoff 10 |  | 517 µs | 493 µs | tie |

The rows marked "tie" are within the VM's run-to-run noise and swap order
between runs. In this run rayon was 9% ahead on `sum 10M` and looma 6 to
10% ahead on `map 1M` and the recursive joins. Because one criterion run
cannot separate them, `sum 10M` was also measured A/B: 60 rounds of 20
calls each, alternating which library goes first. Medians over two such
runs: rayon 1,088 and 937 µs, looma 1,045 and 879 µs (`fold_reduce`) or
1,030 and 866 µs (`par_iter().sum()`), so looma is 4 to 8% ahead, with a
10th-to-90th percentile spread of about 30% on this VM.

### Parallel iterators

The same chain written with each library's `par_iter()` (looma's through
`looma::prelude`). `find_any` and `position_first` look for one item five
eighths of the way through the input.

| Benchmark | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| `sum`, 1k `u64` | 31.6 µs | 4.31 µs | **7.3x faster** |
| `filter_map` + `sum`, 1k | 28.2 µs | 5.13 µs | **5.5x faster** |
| `map` + `collect`, 1k | 45.0 µs | 9.10 µs | **4.9x faster** |
| `par_iter_mut().for_each`, 1k | 36.9 µs | 4.57 µs | **8.1x faster** |
| `find_any`, 1k | 10.8 µs | 5.48 µs | **2.0x faster** |
| `position_first`, 1k | 42.5 µs | 5.20 µs | **8.2x faster** |
| range `sum`, 1k | 31.3 µs | 4.09 µs | **7.7x faster** |
| `sum`, 1M `u64` | 145 µs | 51.2 µs | **2.8x faster** |
| `filter_map` + `sum`, 1M | 193 µs | 147 µs | **1.31x faster** |
| `map` + `collect`, 1M | 271 µs | 162 µs | **1.67x faster** |
| `par_iter_mut().for_each`, 1M | 257 µs | 103 µs | **2.5x faster** |
| `find_any`, 1M | 113 µs | 72.3 µs | **1.56x faster** |
| `position_first`, 1M | 147 µs | 108 µs | **1.37x faster** |
| range `sum`, 1M | 92.6 µs | 46.7 µs | **2.0x faster** |

At 1M items the gap comes from splitting: rayon splits the iterator
recursively down to small leaves, while each looma thread runs one long
sequential iterator over its share and only steals when it runs dry.

### Large loops: what was tried

For 0.2.0 the piece size of large loops was varied from 1 to 2,048 pieces
per thread (16 is the default), including cache-sized pieces, on `sum
10M`, `f64 sum 10M`, `map 1M` and the skewed workload. Nothing beat the
default consistently: one piece per thread hurt `sum 10M` and skewed work,
256 or more hurt medium loops. So the default stayed. Software prefetching
was not added either: these loops scan memory linearly, which hardware
prefetchers already handle, and the runtime cannot insert prefetches into
a closure's loop body.

How close both are to the hardware limit was measured directly by summing
`u64` with a hand-written static split on spinning threads, which has no
scheduling cost at all (best of 40 runs):

| Machine | Size | sequential | rayon | looma | zero-overhead split |
|---|---|---:|---:|---:|---:|
| 4-core Xeon VM | 80 MB | 9.14 ms | 784 µs | 734 µs | 765 µs |
| 4-core Xeon VM | 800 MB | 88.5 ms | 23.6 ms | 23.2 ms | 22.7 ms |
| Apple M5 Pro, 15 cores | 80 MB | 922 µs | 321 µs | 278 µs | 282 µs |
| Apple M5 Pro, 15 cores | 800 MB | 8.57 ms | 3.20 ms | 3.16 ms | 3.23 ms |

looma runs at the zero-overhead limit, so no scheduler can make these
loops meaningfully faster; what remains is the speed of memory. To go
faster, move fewer bytes: smaller element types, one pass instead of
several, or cache blocking.

### Nested loops

Row sums of a matrix: a parallel loop over rows with a parallel reduction
inside each row (`par_iter` inside `par_iter` for rayon, `fold_reduce`
inside `map_reduce` for looma).

| Benchmark | sequential | rayon | looma | looma vs rayon |
|---|---:|---:|---:|---:|
| 256 rows x 4,096 (outer loop fills the cores) | 272 µs | 202 µs | 103 µs | **1.97x faster** |
| 2 rows x 1,000,000 (only inner loops can) | 619 µs | 240 µs | 166 µs | **1.44x faster** |

### Deterministic reductions

Summing `f64` values. `fold_reduce_deterministic` (8192-item chunks) returns
the same bits for any thread count; rayon's `sum` and plain `fold_reduce` do
not guarantee that.

| Benchmark | rayon `sum` | looma `fold_reduce` | looma deterministic |
|---|---:|---:|---:|
| sum 100k `f64` | 49.8 µs | 15.9 µs | 18.2 µs |
| sum 10M `f64` | 1.71 ms | 1.66 ms | 1.56 ms |

Determinism costs about 15% on the small input and nothing measurable on
the large one.

## CPU time and allocations

`cargo run --release --example compare` measures wall time, CPU time summed
over all threads (`CLOCK_PROCESS_CPUTIME_ID`) and heap allocations (counting
global allocator) per call. Its wall times are noisier than criterion's;
use the tables above for timing.

| Workload | rayon CPU / call | looma CPU / call | rayon allocs / call | looma allocs / call |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 94.6 µs | 13.7 µs | 0 | 0 |
| sum 100k `u64` | 119 µs | 19.9 µs | 0 | 0 |
| sum 10M `u64` | 3.72 ms | 3.34 ms | 0 | 0 |
| map 1M `f32` in place | 2.52 ms | 2.49 ms | 0 | 0 |
| skewed work, 20k items | 2.17 ms | 2.08 ms | 0 | 0 |
| `join` of two 50k sums | 104 µs | 26.3 µs | 0 | 0 |
| batch of 64 tasks | 153 µs | 20.9 µs | 64 | 0 |

A burst of 100 `sum 1k` calls from a cold pool, plus the idle tail until
every thread is asleep again: **rayon 7.5 ms CPU, looma 2.0 ms CPU**.

## Two cores

Pinned with `taskset -c 0,1`, both pools at 2 threads
(`compare` example, so wall times are approximate):

| Workload | rayon | looma | rayon CPU | looma CPU |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 20.2 µs | 2.2 µs | 31.5 µs | 4.1 µs |
| sum 100k `u64` | 17.0 µs | 7.9 µs | 32.9 µs | 15.1 µs |
| sum 10M `u64` | 2.16 ms | 2.22 ms | 4.19 ms | 4.29 ms |
| map 1M `f32` in place | 1.23 ms | 1.28 ms | 2.42 ms | 2.53 ms |
| skewed work, 20k items | 1.04 ms | 1.03 ms | 2.02 ms | 2.03 ms |
| `join` of two 50k sums | 15.0 µs | 7.0 µs | 28.4 µs | 13.5 µs |
| batch of 64 tasks | 36.5 µs | 8.9 µs | 70.4 µs | 17.4 µs |

## Apple M5 Pro

MacBook Pro, Apple M5 Pro (5 Super + 10 Performance cores), 24 GB, macOS
27.0.1, Rust 1.100.1, both pools at 15 threads. Criterion medians, one run:

| Benchmark | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| sum 1k `u64` | 47.6 µs | 10.3 µs | **4.6x faster** |
| sum 100k `u64` | 82.6 µs | 10.5 µs | **7.9x faster** |
| sum 10M `u64` | 385 µs | 302 µs | **1.28x faster** |
| map 1k `f32` in place | 44.8 µs | 4.90 µs | **9.1x faster** |
| map 1M `f32` in place | 98.0 µs | 12.1 µs | **8.1x faster** |
| skewed work, 20k items | 1.38 ms | 1.38 ms | tie |
| batch of 64 tasks | 30.2 µs | 6.63 µs | **4.6x faster** |
| `join` of two 1M sums | 102 µs | 140 µs | **rayon 1.37x faster** |
| recursive `join`, fib(30), cutoff 20 | 129 µs | 113 µs | 1.14x faster |
| recursive `join`, fib(30), cutoff 10 | 157 µs | 113 µs | **1.38x faster** |
| nested loops, 256 rows x 4,096 | 107 µs | 19.1 µs | **5.6x faster** |
| nested loops, 2 rows x 1,000,000 | 106 µs | 35.8 µs | **2.9x faster** |
| `par_iter().sum()`, 1M | 119 µs | 15.5 µs | **7.7x faster** |
| `par_iter_mut().for_each`, 1M | 107 µs | 19.6 µs | **5.4x faster** |
| `par_iter().map().collect()`, 1M | 123 µs | 55.9 µs | **2.2x faster** |
| `par_iter().position_first()`, 1M | 108 µs | 27.9 µs | **3.9x faster** |

The 4 MB `map 1M` fits in the M5 Pro's caches, so it measures dispatch
rather than memory, which is where looma's lead is largest. A flat `join`
of two large sums is the one case where rayon is ahead on this machine.

## Reading the results

* **Small and medium loops** are where looma wins big: dispatch is one
  atomic increment, workers are usually still spinning, and nothing is
  split recursively. It also uses 4–8x less CPU per call.
* **Large memory-bound loops** are at the memory-bandwidth limit in both
  libraries; looma measures at the zero-overhead limit and slightly ahead
  of rayon, but nothing can make them much faster.
* **Skewed work** is a tie: range stealing balances about as well as
  rayon's adaptive splitting.
* **Parallel iterators** keep the same advantage as the range functions
  they are built on, and stay ahead at 1M items because pieces are not
  split recursively.
* **Nested loops** are 1.4 to 2x faster than rayon here: the outer loop
  uses range stealing, and inner loops split lazily, only when another
  thread has actually taken the previous offer.
* **Recursive `join`** is on par with rayon. Nested joins use bounded
  per-thread Chase-Lev deques of stack jobs with randomized victim
  selection, and stay allocation-free.
* **Allocations:** rayon's `par_iter` and `join` don't allocate either;
  the difference shows up in task batches, where each `scope.spawn` boxes
  its closure.
* **Tiny loops are still faster sequentially.** Summing 1k integers takes
  about 85 ns on one core. No runtime can beat that, so keep a sequential
  path for very small inputs.
