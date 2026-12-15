# Benchmarks

**Machine:** 4-core Intel Xeon @ 2.1 GHz cloud VM (no SMT), Linux.
**Toolchain:** Rust 1.97, `codegen-units = 1`, thin LTO. rayon 1.12.
Both runtimes use their default global pool of 4 threads. One shared VM,
so treat differences under ~5% as noise.

## Timing (criterion, median)

`cargo bench --bench vs_rayon -- --warm-up-time 1 --measurement-time 3`

| Benchmark | sequential | rayon | spindle | spindle vs rayon |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 157 ns | 28.4 µs | 2.75 µs | **10.3x faster** |
| sum 100k `u64` | 18.4 µs | 34.2 µs | 6.23 µs | **5.5x faster** |
| sum 10M `u64` | 3.04 ms | 766 µs | 731 µs | 1.05x (memory-bound) |
| map 1k `f32` in place | 3.21 µs | 20.7 µs | 4.58 µs | **4.5x faster** |
| map 1M `f32` in place | 3.16 ms | 931 µs | 889 µs | 1.05x (memory-bound) |
| skewed work, 20k items | | 801 µs | 774 µs | 1.03x |
| batch of 64 tasks | | 76.7 µs (`scope`) | 27.0 µs (`run_all`) | **2.8x faster** |
| `join` of two 1M sums | | 467 µs | 367 µs | **1.27x faster** |
| recursive `join`, fib(30), cutoff 20 | | 732 µs | **692 µs** | 1.06x faster |
| recursive `join`, fib(30), cutoff 10 | | 788 µs | **751 µs** | 1.05x faster |

## CPU time and allocations

`cargo run --release --example compare` measures wall time, CPU time summed
over all threads (`CLOCK_PROCESS_CPUTIME_ID`) and heap allocations (counting
global allocator) per call. Its wall times are noisier than criterion's;
use the table above for timing.

| Workload | rayon CPU / call | spindle CPU / call | rayon allocs / call | spindle allocs / call |
|---|---:|---:|---:|---:|
| sum 1k `u64` | 99 µs | 9.6 µs | 0 | 0 |
| sum 100k `u64` | 143 µs | 30.5 µs | 0 | 0 |
| sum 10M `u64` | 4.95 ms | 3.23 ms | 0 | 0 |
| map 1M `f32` in place | 4.16 ms | 3.55 ms | 0 | 0 |
| skewed work, 20k items | 3.29 ms | 2.93 ms | 0 | 0 |
| `join` of two 50k sums | 132 µs | 41 µs | 0 | 0 |
| batch of 64 tasks | 151 µs | 29 µs | 64 | 0 |

A burst of 100 `sum 1k` calls from a cold pool, plus the idle tail until
every thread is asleep again: **rayon 15.0 ms CPU, spindle 1.5 ms CPU**.

## Reading the results

* **Small and medium loops** are where spindle wins big: dispatch is one
  atomic increment, workers are usually still spinning, and nothing is
  split recursively. It also burns 3–10x less CPU per call.
* **Large memory-bound loops** are a tie: both saturate memory bandwidth.
* **Skewed work** is a small win: range stealing balances as well as
  rayon's adaptive splitting here.
* **Allocations:** rayon's `par_iter` and `join` don't allocate either;
  the difference shows up in task batches, where each `scope.spawn` boxes
  its closure.
* **Recursive `join`** now edges out rayon by about 5%: nested joins use
  bounded per-thread Chase-Lev deques of stack jobs with randomized victim
  selection, and stay allocation-free.
* **Tiny loops are still faster sequentially.** Summing 1k integers takes
  157 ns on one core. No runtime can beat that, so keep a sequential path for
  very small inputs.
