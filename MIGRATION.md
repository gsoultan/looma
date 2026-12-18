# Migrating from rayon to looma

looma's parallel iterators use the same names as rayon's for the common
cases, so most code moves over by changing one import.

## 1. Swap the prelude

```rust
// before
use rayon::prelude::*;
// after
use looma::prelude::*;
```

```rust
use looma::prelude::*;

let data: Vec<u64> = (0..1_000_000).collect();
let total: u64 = data.par_iter().map(|x| x * 2).sum();
let evens: Vec<u64> = data.par_iter().copied().filter(|x| x % 2 == 0).collect();
let first_big = data.par_iter().position_first(|&x| x > 900_000);
```

## 2. What carries over unchanged

| | Supported |
|---|---|
| Sources | `par_iter()` and `par_iter_mut()` on slices, `Vec` and arrays; `into_par_iter()` on `Vec<T>`, on `&`/`&mut` slices, vectors and arrays, and on integer ranges (`a..b` and `a..=b`, `u8` to `u128`, `i8` to `i128`, `usize`, `isize`); `par_chunks`, `par_chunks_mut`, `par_chunks_exact`, `par_chunks_exact_mut`, `par_windows` |
| Adapters | `map`, `filter`, `filter_map`, `copied`, `cloned`, `enumerate`, `zip`, `take`, `skip`, `step_by`, `map_init`, `fold`, `with_min_len` |
| Consumers | `for_each`, `for_each_init`, `reduce(identity, op)`, `sum`, `product`, `count`, `min`, `max`, `min_by`, `max_by`, `min_by_key`, `max_by_key`, `collect`, `collect_into_vec`, `par_extend`, `unzip`, `partition` |
| Fallible | `try_for_each`, `try_reduce`, `collect::<Result<_, _>>()`, `collect::<Option<_>>()` |
| Early exit | `find_any`, `find_first`, `find_map_any`, `find_map_first`, `any`, `all`, `position_any`, `position_first` |
| Collect targets | `Vec`, `String`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `VecDeque`, `BinaryHeap`, `Box<[T]>` |
| Sorting | `par_sort`, `par_sort_by`, `par_sort_by_key`, `par_sort_unstable`, `par_sort_unstable_by`, `par_sort_unstable_by_key` |
| Other | `join`, `scope` / `Scope::spawn`, `current_num_threads`, `ThreadPool::install`, `ThreadPoolBuilder::num_threads` / `stack_size` / `thread_name` / `start_handler` / `exit_handler` / `build` / `build_global` |

`enumerate`, `zip`, `collect_into_vec` and the `position_*` searches need
an iterator that knows the index of every item, exactly as in rayon: use
them before `filter` or `filter_map`, not after.

## 3. What is different

* **Only the calls that build something allocate.** `collect`,
  `par_extend`, `unzip`, `partition`, the stable `par_sort` and `scope`
  allocate; every other consumer makes no heap allocation. `collect::<Vec<_>>()` allocates the result once when
  the length is known up front (no `filter` or `filter_map` in the chain);
  after a filter it also allocates one temporary buffer per thread. To
  reuse a buffer, call `collect_into_vec(&mut vec)`.
* **`reduce` and `sum` combine pieces in the order threads finish.** The
  operation must be associative and commutative. Integer results are
  always the same; floating-point sums can differ in the last bits from
  run to run, as they can in rayon. When you need bit-identical results,
  use `looma::fold_reduce_deterministic` or `map_reduce_deterministic`.
* **`min_by_key` and `max_by_key` on ties** may return any of the tied
  items. The key function runs once per item, as in rayon, so the key
  type must be `Send`.
* **`skip(n)` drops the first `n` items when it is called**, not when the
  chain runs, because their pieces are handed out up front.
* **One round at a time per pool.** A call from another thread while the
  pool is busy works through its own range on its own thread and moves
  the rest onto the pool once it is free, instead of interleaving with the
  running call. Calls made from inside a parallel closure run in parallel
  through work stealing.
* **The iterator traits are sealed.** You can use every adapter and
  consumer, but not implement `ParallelIterator` for your own type.
  Expose your data as a slice or an index range instead.
* **No blocking.** looma is for CPU-bound work. Do not block on I/O or
  locks held across parallel calls inside a closure.

## 4. What is not there, and what to write instead

| rayon | looma |
|---|---|
| `flat_map`, `flatten` | Nest a loop: `outer.par_iter().for_each(\|x\| for y in inner(x) { .. })`, or reduce per outer item with `map(..).sum()` |
| `chain` | Two calls, or `looma::join` over the two halves |
| `rev` | Index from the end: `(0..n).into_par_iter().map(\|i\| data[n - 1 - i])` |
| `par_bridge` | Collect the sequential iterator into a `Vec` first |
| `par_iter` on `HashMap`, `BTreeMap`, `VecDeque`, `Option` | Collect keys or references into a `Vec` first |
| `with_max_len` | `par_chunks(n)` caps the size of each piece |
| `rayon::spawn` (detached) | `scope` and spawn inside it; looma has no fire-and-forget tasks |
| `ThreadPoolBuilder::panic_handler` | Panics propagate to the caller; catch them there |
| Implementing `ParallelIterator` | Not possible (the traits are sealed); build on slices or index ranges |

## 5. Choosing the pool

Like rayon, iterators run on the pool that is current where they are
called: the pool whose `install` closure you are in, or the pool already
running the enclosing parallel closure, or otherwise the global pool.

```rust
use looma::prelude::*;

let pool = looma::ThreadPool::builder().num_threads(4).build()?;
let sum: u64 = pool.install(|| (0..1_000u64).into_par_iter().sum());
# Ok::<(), looma::BuildError>(())
```

One difference: `install` runs the closure on the calling thread, which
then takes part in the parallel work, instead of moving it onto a pool
thread.

To keep looma away from cores that something else needs (an I/O runtime,
an audio thread), enable the `affinity` feature and list the cores it may
use:

```rust
let pool = looma::ThreadPool::builder().pin_to_cores([4, 5, 6, 7]).build()?;
```

## Cancellation

rayon has no cancellation; looma adds a cooperative one. A `CancelToken`
is a flag that parallel work checks between blocks of items:

```rust
use looma::{CancelToken, prelude::*};

let token = CancelToken::new();
let processed = data
    .par_iter()
    .with_cancel(&token)
    .map(|item| {
        if is_bad(item) {
            token.cancel(); // every thread stops within a few dozen items
        }
        item
    })
    .count();
```

`looma::for_each_range_cancellable(range, &token, f)` does the same for
index ranges and returns `false` if it was cut short. Cancelling from
another thread (a timeout, a UI button) works the same way.

## Beyond rayon's API

Code that does not need iterator chains can use looma's range functions
directly: `for_each_index`, `for_each_mut`, `map_reduce`, `fold_reduce`,
deterministic reductions, `run_all`, `broadcast` and `with_max_threads`.
See the [README](README.md#api).
