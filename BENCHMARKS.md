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
| `join` of two 1M sums |  | 503 µs | 466 µs | tie (now **1.31x faster**, see below) |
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

### End-of-round wake-ups (0.3.1)

Five rows above tie with rayon. To see how much room each had, every one
was also timed with a zero-overhead reference: a static split over three
threads spinning on a counter plus the caller, which has no scheduling
cost. Three of them (`sum 10M`, `map 1M`, skewed work) were within
noise of that reference already, and so is recursive `join` against the
sequential time divided by four (fib(30): 2.0 ms sequential, 0.51 ms
looma). They are at the hardware limit of this VM, and no scheduler can
win them by more than noise.

The flat `join` was not: a trace of each side's start and end showed that
both sums were done at about 400 µs, but the call returned at about
515 µs. A `join` from outside the pool gives two of the four threads
nothing to do; after 20 µs of spinning they slept, and the end of every
call waited for the kernel to wake them just to count them out. Now the
submitting thread counts sleeping workers out of the round itself, the
last thread to finish wakes the sleepers only after it has counted down,
and the submitter, once its own share is done, spins for up to a quarter
of the round's elapsed time (at most 1 ms) before it sleeps.

Criterion medians, three runs of each build alternating on the same VM
(`cargo bench --bench vs_rayon -- --warm-up-time 1 --measurement-time 3`),
median of the three:

| Benchmark | rayon | looma before | looma after | after vs rayon |
|---|---:|---:|---:|---:|
| `join` of two 1M sums | 518 µs | 482 µs | 397 µs | **1.31x faster** |
| recursive `join`, fib(30), cutoff 20 | 516 µs | 525 µs | 496 µs | tie |
| recursive `join`, fib(30), cutoff 10 | 578 µs | 570 µs | 563 µs | tie |
| sum 10M `u64` | 1.00 ms | 941 µs | 932 µs | tie (memory-bound) |
| map 1M `f32` in place | 792 µs | 741 µs | 758 µs | tie |
| skewed work, 20k items | 633 µs | 645 µs | 594 µs | tie |
| sum 1k `u64` | 39.7 µs | 4.73 µs | 4.84 µs | **8.2x faster** |
| batch of 64 tasks | 120 µs | 28.2 µs | 30.3 µs | **4.0x faster** |

Differences under about 10% are this VM's noise; the small calls did not
change measurably (a second, focused run had sum 1k at 5.65 µs before and
4.41 µs after). `map 1M` is slow sequentially (2.7 ms) because without
`-C target-cpu` the `mul_add` is a call into libm; with FMA enabled it
becomes memory-bound like `sum 10M`.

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

### 1M items on GitHub's machines (0.5.1)

The tables above come from a VM with one thread per core. GitHub's runners
have two cores with two threads each, where the speed of the loop itself
counts for more, and there rayon was ahead of looma 0.5.0 on several loops
over 1M items. Medians of three runs that alternate between the versions,
all built with loops aligned to 64 bytes except 0.5.0:

| Benchmark, 1M items | machine | rayon | looma 0.5.0 | looma 0.5.1 | 0.5.1 vs rayon |
|---|---|---:|---:|---:|---:|
| `map` + `collect` | EPYC 7763 | 129 µs | 250 µs | 109 µs | **1.18x faster** |
| | EPYC 9V74 | 113 µs | 185 µs | 93.7 µs | **1.21x faster** |
| | Xeon 8573C | 289 µs | 281 µs | 284 µs | tie |
| `par_iter_mut().for_each` | EPYC 7763 | 146 µs | 203 µs | 95.2 µs | **1.54x faster** |
| | EPYC 9V74 | 134 µs | 171 µs | 76.1 µs | **1.76x faster** |
| | Xeon 8573C | 174 µs | 195 µs | 153 µs | **1.14x faster** |
| `chain` + `map` + `collect` | EPYC 7763 | 132 µs | 513 µs | 108 µs | **1.23x faster** |
| | EPYC 9V74 | 116 µs | 416 µs | 93.6 µs | **1.24x faster** |
| | Xeon 8573C | 291 µs | 501 µs | 286 µs | tie |
| `rev` + `map` + `collect` | EPYC 7763 | 223 µs | 373 µs | 202 µs | 1.10x faster |
| | EPYC 9V74 | 193 µs | 282 µs | 170 µs | **1.14x faster** |
| | Xeon 8573C | 284 µs | 379 µs | 284 µs | tie |
| `flat_map` + `sum` (rayon: `flat_map_iter`) | EPYC 7763 | 665 µs | 1,111 µs | 595 µs | **1.12x faster** |
| | EPYC 9V74 | 607 µs | 970 µs | 518 µs | **1.17x faster** |
| | Xeon 8573C | 397 µs | 823 µs | 377 µs | tie |
| nested loops, 2 rows x 1,000,000 | EPYC 7763 | 126 µs | 144 µs | 107 µs | **1.17x faster** |
| | EPYC 9V74 | 104 µs | 109 µs | 84.0 µs | **1.24x faster** |
| | Xeon 8573C | 257 µs | 280 µs | 258 µs | tie |
| `filter` + `map` + `sum` | EPYC 7763 | 293 µs | 429 µs | 295 µs | tie |
| | EPYC 9V74 | 234 µs | 324 µs | 266 µs | 1.14x slower |
| | Xeon 8573C | 273 µs | 418 µs | 291 µs | tie |

Alignment alone makes up to 30% difference in some of these loops, in both
libraries, and depends on the program around them. Without it, `rev` +
`collect` took 293 µs instead of 202 µs on the EPYC 7763, and `filter` + `map`
+ `sum` stayed up to 1.3 times slower than rayon's.

What changed: `collect` and `for_each` ran loops that the compiler could not
vectorize, and a loop over two rows used two threads only. The nightly
workflow now lists every benchmark against rayon's
(`scripts/vs-rayon.py`), so cases like these show.

### `flat_map`, `chain`, `rev` and `par_bridge`

From a later run on the same kind of VM with Rust 1.97, with shorter
measurements (`cargo bench --bench vs_rayon -- par_iter_combining
--warm-up-time 0.3 --measurement-time 1 --sample-size 20`). `flat_map`
expands each item to a range of 0 to 15 numbers. `chain` joins one third of
the items with the other two.

| Benchmark | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| `flat_map` + `sum`, 10k | 553 µs | 11.1 µs | **50x faster** |
| the same, rayon with `flat_map_iter` | 39.7 µs | 11.1 µs | **3.6x faster** |
| `chain` + `sum`, 10k | 48.0 µs | 6.49 µs | **7.4x faster** |
| `chain` + `map` + `collect`, 10k | 56.0 µs | 13.8 µs | **4.1x faster** |
| `rev` + `map` + `collect`, 10k | 53.5 µs | 14.3 µs | **3.8x faster** |
| `flat_map` + `sum`, 1M | 38.3 ms | 597 µs | **64x faster** |
| the same, rayon with `flat_map_iter` | 497 µs | 597 µs | 1.2x slower |
| `chain` + `sum`, 1M | 196 µs | 84.8 µs | **2.3x faster** |
| `chain` + `map` + `collect`, 1M | 282 µs | 307 µs | tie |
| `rev` + `map` + `collect`, 1M | 282 µs | 209 µs | **1.35x faster** |
| `par_bridge`, 10k trivial items | 1.74 ms | 2.05 ms | 1.18x slower |
| `par_bridge`, 1k items of uneven work | 386 µs | 382 µs | tie |

rayon's `flat_map` can split the inner iterators too, which costs a lot
when they are short; its docs recommend `flat_map_iter` for those. looma
never splits them. With trivial items, `par_bridge` is slower than a
sequential loop in both libraries, because every item passes through a lock.

### Scopes with many tasks

`rayon::scope` against `looma::scope`, one run each on the 4-core VM. A
small task takes about 1 µs. Before 0.5.0 all tasks of a scope went
through one queue with a lock, and looma was 2.5 to 4.3 times slower than
rayon in every row but the first.

| Benchmark | rayon | looma 0.5.0 | looma vs rayon |
|---|---:|---:|---:|
| 8 large tasks | 133 µs | 57.2 µs | **2.3x faster** |
| 64 small tasks | 60.1 µs | 37.3 µs | **1.6x faster** |
| 1,000 small tasks | 599 µs | 460 µs | **1.30x faster** |
| 10,000 small tasks | 6.16 ms | 5.51 ms | 1.12x faster |
| task tree, 2^10 leaves | 477 µs | 395 µs | **1.21x faster** |
| task tree, 2^13 leaves | 3.20 ms | 2.50 ms | **1.28x faster** |

### Background tasks

`rayon::spawn` against `looma::spawn`, until the last task has run, on the
4-core VM (`cargo run --release --example compare`, two runs). A task takes
about 1 µs.

| Tasks | rayon | looma | looma vs rayon |
|---|---|---|---|
| 1 | 30.1 to 30.9 µs | 12.8 to 13.5 µs | **2.3x faster** |
| 1,000 | 856 to 914 µs | 604 to 822 µs | **1.1 to 1.4x faster** |
| CPU time of 100 tasks, one per millisecond | 9.1 to 10.2 ms | 5.5 to 5.6 ms | **1.7x less** |

A single task on a pool that is asleep wakes one thread, and only one. Each
`spawn` allocates one box in both libraries; rayon also allocates a block for
its queue now and then.

### Three published crates

`fast_image_resize` 6.2.0, `blake3` 1.8.9 and `tokei` 15.0.0, each built
twice: as published, and with rayon replaced by looma in `Cargo.toml`
(`rayon = { package = "looma", .. }`, for `blake3` `rayon-core`). No source
file was changed, and both builds give the same results. Libraries: medians
of 60 rounds that alternate which one goes first, on 4 threads. `tokei`:
whole process, medians of 14 runs over a Cargo registry with 18,918 files
and 60 runs over looma's `src`.

| Work | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| resize RGBA 320x240 to 80x60 | 467 µs | 182 µs | **2.6x faster** |
| resize 640x480 to 160x120 | 751 µs | 412 µs | **1.8x faster** |
| resize 1920x1080 to 480x270 | 2.33 ms | 1.82 ms | **1.28x faster** |
| resize 1920x1080 to 1280x720 | 2.96 ms | 2.64 ms | 1.12x faster |
| resize 3840x2160 to 1920x1080 | 8.52 ms | 7.75 ms | 1.10x faster |
| resize 7680x4320 to 1920x1080 | 23.4 ms | 22.1 ms | tie |
| hash 128 KiB (`update_rayon`) | 36.1 µs | 10.7 µs | **3.4x faster** |
| hash 1 MiB | 85.2 µs | 51.2 µs | **1.7x faster** |
| hash 16 MiB | 743 µs | 680 µs | 1.09x faster |
| hash 256 MiB | 14.9 ms | 14.8 ms | tie |
| `tokei`, 18,918 files | 892 ms | 900 ms | tie |
| `tokei`, looma's `src` | 5.9 ms | 5.2 ms | 1.13x faster |

A second run gave the same picture: 2.6x, 1.8x and 1.25x for the first
three rows, 3.2x and 1.65x for the small hashes. The smaller the work, the
more of rayon's time is starting it, and that is what looma saves. Large
inputs are limited by the cores and the memory, and `tokei` over many files
by reading them.

### Sorts

`cargo bench --bench vs_rayon -- large_sort`, 10M random `u64`, median:

| Benchmark | rayon | looma | looma vs rayon |
|---|---:|---:|---:|
| `par_sort_unstable` | 127 ms | 83.2 ms | **1.52x faster** |
| `par_sort` | 305 ms | 186 ms | **1.64x faster** |

Other inputs and sizes, from a separate program that alternated between
looma 0.3.1, looma 0.4.0 and rayon (medians of 3 to 151 rounds):

| Input | sort | looma 0.3.1 | rayon | looma 0.4.0 | 0.4.0 vs rayon |
|---|---|---:|---:|---:|---:|
| random `u64`, 100k | unstable | 1.03 ms | 1.37 ms | 0.80 ms | **1.71x faster** |
| | stable | 1.91 ms | 2.34 ms | 1.41 ms | **1.66x faster** |
| random `u64`, 1M | unstable | 10.1 ms | 10.9 ms | 6.99 ms | **1.57x faster** |
| | stable | 20.2 ms | 24.3 ms | 14.3 ms | **1.70x faster** |
| ascending `u64`, 10M | unstable | 122 ms | 13.4 ms | 12.1 ms | tie |
| | stable | 32.4 ms | 4.65 ms | 4.44 ms | tie |
| descending `u64`, 10M | unstable | 139 ms | 21.6 ms | 21.9 ms | tie |
| | stable | 103 ms | 11.6 ms | 12.2 ms | tie |
| sorted, then 1% swapped, 10M | unstable | 138 ms | 54.4 ms | 74.7 ms | 1.37x slower (see below) |
| | stable | 199 ms | 156 ms | 134 ms | **1.16x faster** |
| 16 distinct `u64`, 10M | unstable | 90.3 ms | 46.1 ms | 34.0 ms | **1.35x faster** |
| | stable | 187 ms | 212 ms | 84.6 ms | **2.5x faster** |
| 64-byte items, 2M | unstable | 127 ms | 72.3 ms | 62.2 ms | **1.16x faster** |
| | stable | 190 ms | 114 ms | 121 ms | 6% slower (up to 26% in other runs) |
| `String`, 1M | unstable | 75.1 ms | 53.4 ms | 40.9 ms | **1.31x faster** |
| | stable | 155 ms | 109 ms | 103 ms | tie |

In 0.4.1 both sorts are faster on the inputs where rayon 1.12 was still
level or ahead. A later run on the same kind of VM, medians of 9 to 301
rounds that alternated between the three:

| Input, stable sort | looma 0.4.0 | rayon | looma 0.4.1 | looma vs rayon |
|---|---:|---:|---:|---:|
| random `u64`, 10M | 138 ms | 208 ms | 118 ms | **1.76x faster** |
| 32-byte items, 2M | 63.5 ms | 67.5 ms | 58.6 ms | **1.15x faster** |
| 64-byte items, 2M | 134 ms | 117 ms | 97.2 ms | **1.21x faster** |
| `String`, 1M | 122 ms | 117 ms | 87.9 ms | **1.34x faster** |
| ascending `u64`, 10M | 3.7 ms | 3.9 ms | 3.9 ms | tie |
| descending `u64`, 10M | 11.5 ms | 11.1 ms | 6.5 ms | **1.70x faster** |
| sorted, then 1% swapped, 10M | 118 ms | 137 ms | 119 ms | **1.16x faster** |

The stable sort now merges back and forth between the slice and its buffer,
which moves each item once per round instead of twice, and sorts large items
by reference first.

| Input, unstable sort | rayon | looma 0.4.1 | looma vs rayon |
|---|---:|---:|---:|
| 10M sorted `u64`, 0.01% of pairs swapped | 39.0 ms | 30.4 ms | **1.28x faster** |
| the same, 0.1% | 37.4 ms | 27.1 ms | **1.38x faster** |
| the same, 1% | 56.1 ms | 41.2 ms | **1.36x faster** |
| the same, 3% | 66.1 ms | 51.9 ms | **1.27x faster** |
| the same, 5% | 70.7 ms | 62.7 ms | **1.13x faster** |
| the same, 7% | 74.7 ms | 86.3 ms | 1.16x slower |
| the same, 10% | 71.2 ms | 77.0 ms | 1.08x slower |
| the same, 20% | 88.3 ms | 93.7 ms | 1.06x slower |
| 10M `u64`, each within 8 places of its own | 81.7 ms | 17.0 ms | **4.80x faster** |
| the same, reversed | 89.7 ms | 20.9 ms | **4.30x faster** |
| 10M `u64`, each within 1,000 places | 102 ms | 42.1 ms | **2.43x faster** |
| 10M sorted `u64`, 1% random ones at the end | 141 ms | 67.0 ms | **2.10x faster** |
| 32-byte items, 2M | 49.6 ms | 42.0 ms | **1.18x faster** |
| 64-byte items, 2M | 69.0 ms | 69.0 ms | tie |
| 64-byte items, 200k | 3.90 ms | 4.32 ms | 1.11x slower |

looma recognizes two kinds of input from a few pairs of items: sorted except
for some items out of place, which are taken out, sorted and merged back, and
all items close to their places, where sorting short blocks is almost enough.
From about 6% of swapped pairs on it treats the input as random. There rayon
is still ahead: its quicksort branches on each comparison, which the
processor predicts fairly well on such input, while looma's avoids the
branch, which pays off on random input.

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

## Several callers

Threads that call into one pool of 4 threads at the same time
(`cargo run --release --example contention`, medians of five runs that
alternate between the versions; Rust 1.97). The long loop takes 42 ms on one
thread.

| Case | rayon | looma 0.3.1 | looma 0.4.0 |
|---|---:|---:|---:|
| long loop beside a `join` that holds two threads | 22.4 ms | 43.8 ms | 23.2 ms |
| two long loops at once | 22.4 ms | 24.0 ms | 24.9 ms |
| 2 callers, 500 sums of 1k each | 32.3 ms | 2.5 ms | 2.9 ms |
| 4 callers, 500 sums of 1k each | 20.8 ms | 4.8 ms | 5.2 ms |
| 2 callers, 500 sums of 100k each | 48.7 ms | 17.6 ms | 16.8 ms |
| 4 callers, 500 sums of 100k each | 93.1 ms | 20.1 ms | 18.4 ms |
| 100-item loop beside long loops | 0.46 ms | 0.21 ms | 0.22 ms |

The first row is the case the change is for: 0.3.1 left two threads idle
while the second caller worked alone. The other rows differ from 0.3.1 by
about as much as the runs differ from each other.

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
| `join` of two 1M sums | 102 µs | 140 µs | **rayon 1.37x faster** (now 1.05 to 1.09x, see below) |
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

It still is, but by less: the table is from 0.2.0, and the end of a round
got cheaper in 0.3.1. Measured again with 0.4.1, three runs per version, on
battery power:

| Benchmark | rayon | looma 0.2.0 | looma 0.4.1 |
|---|---:|---:|---:|
| `join` of two 1M sums | 99 to 103 µs | 140 to 141 µs | 107 to 109 µs |
| recursive `join`, fib(30), cutoff 20 | 180 to 204 µs | | 140 to 151 µs |
| recursive `join`, fib(30), cutoff 10 | 194 to 213 µs | | 158 to 221 µs |

The recursive rows are slower for both libraries than in the table above,
most likely because of the battery, so compare only within a row.

## Scaling and NUMA

**Machine:** Apple M5 Pro (5 performance and 10 efficiency cores, 24 GB),
running a Linux VM through Apple's `container` tool with 14 CPUs. One NUMA
node. **Toolchain:** Rust 1.100.1, release profile. rayon 1.12.

`cargo run --release --example scaling -- 1 2 4 8 12 14`, three runs of
the main branch and three of this change, alternating; each cell is the
median of the three. The Mac had a load average of 8 to 9 from other work
during these runs, so differences under about 15%, and most results at 12
and 14 threads, are noise. "speedup" is this change against itself at one
thread. The cores are not all alike: ten of the fourteen are efficiency
cores, so a perfect result is below 14x.

### empty round (broadcast)

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 ns | 0 ns | – | 4.7 µs | 1.00x |
| 2 | 292 ns | 292 ns | – | 20.5 µs | 0.23x |
| 4 | 458 ns | 458 ns | – | 30.9 µs | 0.15x |
| 8 | 1.1 µs | 1.1 µs | – | 105.4 µs | 0.04x |
| 12 | 1.4 µs | 1.3 µs | – | 210.5 µs | 0.02x |
| 14 | 1.6 µs | 1.5 µs | – | 286.1 µs | 0.02x |

### spin work, 100k items

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.21 ms | 5.38 ms | 1.00x | 5.51 ms | 1.00x |
| 2 | 2.75 ms | 2.65 ms | 2.03x | 2.70 ms | 2.04x |
| 4 | 1.39 ms | 1.38 ms | 3.90x | 1.38 ms | 4.01x |
| 8 | 840.1 µs | 852.0 µs | 6.31x | 899.3 µs | 6.13x |
| 12 | 613.0 µs | 640.8 µs | 8.40x | 796.2 µs | 6.92x |
| 14 | 662.0 µs | 551.4 µs | 9.76x | 770.2 µs | 7.15x |

### skewed work, 20k items

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 54.45 ms | 34.96 ms | 1.00x | 35.27 ms | 1.00x |
| 2 | 17.82 ms | 17.85 ms | 1.96x | 17.60 ms | 2.00x |
| 4 | 9.46 ms | 9.47 ms | 3.69x | 9.20 ms | 3.83x |
| 8 | 4.80 ms | 4.82 ms | 7.25x | 4.75 ms | 7.42x |
| 12 | 3.48 ms | 3.36 ms | 10.40x | 3.96 ms | 8.89x |
| 14 | 3.46 ms | 2.95 ms | 11.85x | 3.42 ms | 10.33x |

### sum 10M u64 (memory-bound)

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.25 ms | 976.0 µs | 1.00x | 1.15 ms | 1.00x |
| 2 | 639.9 µs | 521.7 µs | 1.87x | 622.8 µs | 1.85x |
| 4 | 417.2 µs | 369.2 µs | 2.64x | 555.5 µs | 2.07x |
| 8 | 317.2 µs | 303.7 µs | 3.21x | 1.05 ms | 1.10x |
| 12 | 1.41 ms | 304.9 µs | 3.20x | 5.26 ms | 0.22x |
| 14 | 1.46 ms | 447.5 µs | 2.18x | 5.59 ms | 0.21x |

### fib(32) join, cutoff 18

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.46 ms | 3.37 ms | 1.00x | 5.33 ms | 1.00x |
| 2 | 3.20 ms | 1.70 ms | 1.98x | 2.31 ms | 2.30x |
| 4 | 1.32 ms | 859.0 µs | 3.92x | 930.4 µs | 5.73x |
| 8 | 442.6 µs | 442.1 µs | 7.62x | 572.4 µs | 9.32x |
| 12 | 300.1 µs | 298.3 µs | 11.30x | 853.6 µs | 6.25x |
| 14 | 398.2 µs | 258.8 µs | 13.02x | 1.27 ms | 4.20x |

### fib(32) join, cutoff 10

| threads | looma (main) | looma (this branch) | speedup | rayon | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.23 ms | 3.22 ms | 1.00x | 3.41 ms | 1.00x |
| 2 | 1.68 ms | 1.67 ms | 1.93x | 1.74 ms | 1.97x |
| 4 | 853.2 µs | 848.8 µs | 3.79x | 896.5 µs | 3.80x |
| 8 | 447.2 µs | 451.4 µs | 7.13x | 572.6 µs | 5.96x |
| 12 | 304.4 µs | 307.0 µs | 10.49x | 1.14 ms | 2.98x |
| 14 | 267.5 µs | 267.5 µs | 12.04x | 1.82 ms | 1.87x |

What this shows:

* **Compute-bound work scales.** At 14 threads looma reaches 9.8x on even
  work, 11.9x on skewed work and 12 to 13x on recursive `join`.
* **No lock is in the way.** The only locks are taken once per call (to
  serialize submitters) and on a panic. The cost that does grow with the
  thread count is the end of a round, where every thread counts down once:
  an empty round takes 0.3 µs with 2 threads and 1.5 µs with 14 (rayon's
  `broadcast`: 20 µs and 290 µs).
* **Memory-bound loops stop at memory bandwidth**, about 3.2x from 8
  threads on.
* **No change on one node.** This change makes no measurable difference on
  a single-node machine; the NUMA work only takes effect on pinned pools
  on several nodes.

Splitting the end-of-round counter into groups of about `sqrt(n)` threads
was tried for this machine and rejected: it added about 80 ns per round at
2 threads and saved nothing at 14. The counters are split only per NUMA
node, where each arrival would otherwise move a cache line between
sockets.

### What was and was not tested for NUMA

A Mac is one NUMA node, and Apple's VMs neither show several nodes nor
allow nested virtualization. The NUMA code was therefore checked in QEMU
(software emulation, inside a Linux container) on two made-up topologies:
8 CPUs in 2 nodes numbered alternately (`0-1,4-5` and `2-3,6-7`), and 12
CPUs in 4 nodes numbered round-robin (`0,4,8`, `1,5,9`, ...). In both, the
kernel reported the nodes, the whole test suite passed, 100 runs of the
scope tests passed, and `tests/numa.rs` confirmed that pinned workers fill
one node before the next:

```
node0: cpus 0,4,8   node1: cpus 1,5,9   node2: cpus 2,6,10   node3: cpus 3,7,11
worker CPUs:  [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
worker nodes: [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
```

These guests have the same memory speed on every node, so they show that
the placement, stealing order and per-node counting are correct, not how
much faster they are. That needs a real multi-socket machine. On one,
`scripts/numa-bench.sh` compares this code with a build that cannot see the
nodes, with memory spread over the nodes and all on one, and writes a table.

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
* **Flat `join`** from outside the pool is 1.3x faster than rayon since
  the end of a call stopped waiting for idle threads to wake up.
* **Recursive `join`** is on par with rayon. Nested joins use bounded
  per-thread Chase-Lev deques of stack jobs with randomized victim
  selection, and stay allocation-free.
* **Scopes** use the same deques as `join`, so many small tasks cost about
  as much as with rayon or less.
* **Allocations:** rayon's `par_iter` and `join` don't allocate either;
  the difference shows up in task batches, where each `scope.spawn` boxes
  its closure.
* **Tiny loops are still faster sequentially.** Summing 1k integers takes
  about 85 ns on one core. No runtime can beat that, so keep a sequential
  path for very small inputs.
