# Benchmarks

**Machine:** 4-core Intel Xeon @ 2.1 GHz cloud VM (no SMT), Linux.
**Toolchain:** Rust 1.97, `codegen-units = 1`, thin LTO. rayon 1.12.
Both runtimes use their default global pool of 4 threads. This is a shared
VM whose speed drifts by 10–15% between sessions, so every table below comes
from a single run, and differences under ~5% are noise.

## Timing (criterion, median)

`cargo bench --bench vs_rayon -- --warm-up-time 1 --measurement-time 3`

| Benchmark | sequential | rayon | spindle | spindle vs rayon |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 117 ns | 31.5 µs | 3.60 µs | **8.8x faster** |
| sum 100k `u64` | 12.7 µs | 41.5 µs | 7.24 µs | **5.7x faster** |
| sum 10M `u64` | 3.50 ms | 797 µs | 764 µs | 1.04x (memory-bound) |
| map 1k `f32` in place | 3.39 µs | 31.2 µs | 6.16 µs | **5.1x faster** |
| map 1M `f32` in place | 3.35 ms | 920 µs | 913 µs | 1.01x (memory-bound) |
| skewed work, 20k items | | 811 µs | 802 µs | 1.01x |
| batch of 64 tasks | | 86.4 µs (`scope`) | 36.6 µs (`run_all`) | **2.4x faster** |
| `join` of two 1M sums | | 463 µs | 422 µs | 1.10x faster |
| recursive `join`, fib(30), cutoff 20 | | 954 µs | 856 µs | **1.11x faster** |
| recursive `join`, fib(30), cutoff 10 | | 1.06 ms | 960 µs | **1.10x faster** |

### Deterministic reductions

Summing `f64` values. `fold_reduce_deterministic` (8192-item chunks) returns
the same bits for any thread count; rayon's `sum` and plain `fold_reduce` do
not guarantee that.

| Benchmark | rayon `sum` | spindle `fold_reduce` | spindle deterministic |
|---|---:|---:|---:|
| sum 100k `f64` | 51.9 µs | 22.5 µs | 25.5 µs |
| sum 10M `f64` | 2.03 ms | 1.99 ms | 1.93 ms |

Determinism costs about 13% on the small input and nothing measurable on
the large one.

## CPU time and allocations

`cargo run --release --example compare` measures wall time, CPU time summed
over all threads (`CLOCK_PROCESS_CPUTIME_ID`) and heap allocations (counting
global allocator) per call. Its wall times are noisier than criterion's;
use the tables above for timing.

| Workload | rayon CPU / call | spindle CPU / call | rayon allocs / call | spindle allocs / call |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 91 µs | 13.4 µs | 0 | 0 |
| sum 100k `u64` | 129 µs | 29.3 µs | 0 | 0 |
| sum 10M `u64` | 4.06 ms | 3.31 ms | 0 | 0 |
| map 1M `f32` in place | 3.84 ms | 3.51 ms | 0 | 0 |
| skewed work, 20k items | 3.08 ms | 3.25 ms | 0 | 0 |
| `join` of two 50k sums | 166 µs | 52.9 µs | 0 | 0 |
| batch of 64 tasks | 148 µs | 35.0 µs | 64 | 0 |

A burst of 100 `sum 1k` calls from a cold pool, plus the idle tail until
every thread is asleep again: **rayon 8.1 ms CPU, spindle 2.9 ms CPU**.

## Two cores

Pinned with `taskset -c 0,1`, both pools at 2 threads
(`compare` example, so wall times are approximate):

| Workload | rayon | spindle |
|---|---:|---:|
| sum 1k `u64` | 20.2 µs | 1.3 µs |
| sum 100k `u64` | 20.7 µs | 11.3 µs |
| sum 10M `u64` | 2.27 ms | 2.05 ms |
| map 1M `f32` in place | 1.76 ms | 1.75 ms |
| skewed work, 20k items | 1.52 ms | 1.59 ms |
| `join` of two 50k sums | 23.1 µs | 14.7 µs |
| batch of 64 tasks | 40.5 µs | 11.2 µs |

## Reading the results

* **Small and medium loops** are where spindle wins big: dispatch is one
  atomic increment, workers are usually still spinning, and nothing is
  split recursively. It also uses 4–7x less CPU per call.
* **Large memory-bound loops** are a tie: both saturate memory bandwidth.
* **Skewed work** is a tie (within noise in both directions): range
  stealing balances about as well as rayon's adaptive splitting.
* **Allocations:** rayon's `par_iter` and `join` don't allocate either;
  the difference shows up in task batches, where each `scope.spawn` boxes
  its closure.
* **Recursive `join`** is about 10% faster than rayon: nested joins use
  bounded per-thread Chase-Lev deques of stack jobs with randomized victim
  selection, and stay allocation-free.
* **Tiny loops are still faster sequentially.** Summing 1k integers takes
  about 120 ns on one core. No runtime can beat that, so keep a sequential
  path for very small inputs.
