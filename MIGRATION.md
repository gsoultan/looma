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
| Sources | `par_iter()` and `par_iter_mut()` on slices, `Vec` and arrays; `into_par_iter()` on `Vec<T>`, on `&`/`&mut` slices, vectors and arrays, and on integer ranges (`u8` to `u64`, `i8` to `i64`, `usize`, `isize`); `par_chunks(n)` and `par_chunks_mut(n)` |
| Adapters | `map`, `filter`, `filter_map`, `copied`, `cloned`, `enumerate`, `zip` |
| Consumers | `for_each`, `reduce(identity, op)`, `sum`, `product`, `count`, `min`, `max`, `min_by_key`, `max_by_key`, `collect::<Vec<_>>()`, `collect_into_vec` |
| Early exit | `find_any`, `find_first`, `any`, `all`, `position_any`, `position_first` |
| Other | `join`, `current_num_threads`, `ThreadPool::install`, `ThreadPoolBuilder::num_threads` / `stack_size` / `build` / `build_global` |

`enumerate`, `zip`, `collect_into_vec` and the `position_*` searches need
an iterator that knows the index of every item, exactly as in rayon: use
them before `filter` or `filter_map`, not after.

## 3. What is different

* **`collect` is the one call that allocates.** Every other consumer makes
  no heap allocation. `collect::<Vec<_>>()` allocates the result once when
  the length is known up front (no `filter` or `filter_map` in the chain);
  after a filter it also allocates one temporary buffer per thread. To
  reuse a buffer, call `collect_into_vec(&mut vec)`.
* **`reduce` and `sum` combine pieces in the order threads finish.** The
  operation must be associative and commutative. Integer results are
  always the same; floating-point sums can differ in the last bits from
  run to run, as they can in rayon. When you need bit-identical results,
  use `looma::fold_reduce_deterministic` or `map_reduce_deterministic`.
* **`collect` only builds a `Vec`.** Collect into a `Vec` first, then
  convert (`HashMap::from_iter(vec)`, `vec.into_iter().collect::<String>()`).
* **`min_by_key` and `max_by_key` on ties** may return any of the tied
  items.
* **One top-level call at a time per pool.** Calls from several external
  threads queue instead of interleaving. Calls made from inside a parallel
  closure run in parallel through work stealing.
* **No blocking.** looma is for CPU-bound work. Do not block on I/O or
  locks held across parallel calls inside a closure.

## 4. What is not there, and what to write instead

| rayon | looma |
|---|---|
| `flat_map`, `flatten` | Nest a loop: `outer.par_iter().for_each(\|x\| for y in inner(x) { .. })`, or reduce per outer item with `map(..).sum()` |
| `fold(..).reduce(..)` | `looma::fold_reduce(0..len, identity, \|acc, piece\| .., reduce)` |
| `try_for_each`, `try_reduce`, `find_map_any` | `find_any` / `any` for a search; otherwise a [`CancelToken`](#cancellation) plus a `Mutex<Option<E>>` for the first error |
| `chain` | Two calls, or `looma::join` over the two halves |
| `par_bridge` | Collect the sequential iterator into a `Vec` first |
| `par_sort`, `par_sort_unstable` | Not provided; sort sequentially, or split with `join` and merge |
| `par_windows`, `par_chunks_exact`, `rev`, `skip`, `take`, `step_by` | Use an index range: `(0..n).into_par_iter().map(\|i\| ..)` |
| `par_iter` on `HashMap`, `BTreeMap`, `VecDeque`, `Option` | Collect keys or references into a `Vec` first |
| `par_extend`, `collect` into maps, sets or `String` | Collect into a `Vec`, then convert |
| `rayon::scope`, `spawn` | `looma::join` for two tasks, `looma::run_all(&mut tasks)` for a batch |
| `with_min_len`, `with_max_len` | Not needed for most loops; for coarse items use `par_chunks(n)` |
| `ThreadPoolBuilder::thread_name`, `start_handler` | Not provided |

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
