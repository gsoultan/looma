# Benchmarks

**Machine:** 4-core Intel Xeon @ 2.1 GHz cloud VM (no SMT), Linux.
**Toolchain:** Rust 1.97, `codegen-units = 1`, thin LTO. rayon 1.12.
Both runtimes use their default global pool of 4 threads. This is a shared
VM whose speed drifts by 10–15% between runs, so every table below comes
from a single run, and differences under about 10% are noise.

## Timing (criterion, median)

`cargo bench --bench vs_rayon -- --warm-up-time 1 --measurement-time 3`

| Benchmark | sequential | rayon | looma | looma vs rayon |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 124 ns | 40.0 µs | 4.90 µs | **8.2x faster** |
| sum 100k `u64` | 19.4 µs | 47.4 µs | 11.6 µs | **4.1x faster** |
| sum 10M `u64` | 3.35 ms | 944 µs | 1.00 ms | tie (memory-bound) |
| map 1k `f32` in place | 3.81 µs | 35.7 µs | 6.16 µs | **5.8x faster** |
| map 1M `f32` in place | 3.81 ms | 1.07 ms | 915 µs | 1.17x faster |
| skewed work, 20k items | | 850 µs | 820 µs | tie |
| batch of 64 tasks | | 104 µs (`scope`) | 39.5 µs (`run_all`) | **2.6x faster** |
| `join` of two 1M sums | | 486 µs | 413 µs | 1.18x faster |
| recursive `join`, fib(30), cutoff 20 | | 929 µs | 883 µs | tie |
| recursive `join`, fib(30), cutoff 10 | | 982 µs | 1.01 ms | tie |

The rows marked "tie" swap order from run to run. Two repeat runs of
`sum 10M` gave rayon 858 and 860 µs against looma 877 and 798 µs; fib(30)
with cutoff 10 gave rayon 1.00 and 1.13 ms against looma 897 and 953 µs.

### Nested loops

Row sums of a matrix: a parallel loop over rows with a parallel reduction
inside each row (`par_iter` inside `par_iter` for rayon, `fold_reduce`
inside `map_reduce` for looma).

| Benchmark | sequential | rayon | looma | looma vs rayon |
|---|---:|---:|---:|---:|
| 256 rows x 4,096 (outer loop fills the cores) | 344 µs | 200 µs | 141 µs | **1.42x faster** |
| 2 rows x 1,000,000 (only inner loops can) | 576 µs | 245 µs | 169 µs | **1.44x faster** |

### Deterministic reductions

Summing `f64` values. `fold_reduce_deterministic` (8192-item chunks) returns
the same bits for any thread count; rayon's `sum` and plain `fold_reduce` do
not guarantee that.

| Benchmark | rayon `sum` | looma `fold_reduce` | looma deterministic |
|---|---:|---:|---:|
| sum 100k `f64` | 60.5 µs | 23.3 µs | 24.9 µs |
| sum 10M `f64` | 2.20 ms | 2.03 ms | 2.01 ms |

Determinism costs about 7% on the small input and nothing measurable on
the large one.

## CPU time and allocations

`cargo run --release --example compare` measures wall time, CPU time summed
over all threads (`CLOCK_PROCESS_CPUTIME_ID`) and heap allocations (counting
global allocator) per call. Its wall times are noisier than criterion's;
use the tables above for timing.

| Workload | rayon CPU / call | looma CPU / call | rayon allocs / call | looma allocs / call |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 103 µs | 12.7 µs | 0 | 0 |
| sum 100k `u64` | 157 µs | 31.5 µs | 0 | 0 |
| sum 10M `u64` | 4.51 ms | 3.79 ms | 0 | 0 |
| map 1M `f32` in place | 3.89 ms | 3.78 ms | 0 | 0 |
| skewed work, 20k items | 3.39 ms | 3.13 ms | 0 | 0 |
| `join` of two 50k sums | 128 µs | 43.1 µs | 0 | 0 |
| batch of 64 tasks | 138 µs | 30.9 µs | 64 | 0 |

A burst of 100 `sum 1k` calls from a cold pool, plus the idle tail until
every thread is asleep again: **rayon 8.0 ms CPU, looma 1.7 ms CPU**.

## Two cores

Pinned with `taskset -c 0,1`, both pools at 2 threads
(`compare` example, so wall times are approximate):

| Workload | rayon | looma | rayon CPU | looma CPU |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 22.0 µs | 1.7 µs | 36.3 µs | 3.1 µs |
| sum 100k `u64` | 19.2 µs | 10.0 µs | 36.6 µs | 18.3 µs |
| sum 10M `u64` | 1.98 ms | 1.77 ms | 3.81 ms | 3.44 ms |
| map 1M `f32` in place | 1.85 ms | 1.87 ms | 3.61 ms | 3.71 ms |
| skewed work, 20k items | 1.71 ms | 1.55 ms | 3.36 ms | 3.08 ms |
| `join` of two 50k sums | 24.2 µs | 10.9 µs | 42.9 µs | 20.9 µs |
| batch of 64 tasks | 40.2 µs | 10.4 µs | 74.5 µs | 20.3 µs |

## Reading the results

* **Small and medium loops** are where looma wins big: dispatch is one
  atomic increment, workers are usually still spinning, and nothing is
  split recursively. It also uses 4–8x less CPU per call.
* **Large memory-bound loops** are a tie: both saturate memory bandwidth.
* **Skewed work** is a tie: range stealing balances about as well as
  rayon's adaptive splitting.
* **Nested loops** are about 1.4x faster than rayon here: the outer loop
  uses range stealing, and inner loops split lazily, only when another
  thread has actually taken the previous offer.
* **Recursive `join`** is on par with rayon. Nested joins use bounded
  per-thread Chase-Lev deques of stack jobs with randomized victim
  selection, and stay allocation-free.
* **Allocations:** rayon's `par_iter` and `join` don't allocate either;
  the difference shows up in task batches, where each `scope.spawn` boxes
  its closure.
* **Tiny loops are still faster sequentially.** Summing 1k integers takes
  about 120 ns on one core. No runtime can beat that, so keep a sequential
  path for very small inputs.
