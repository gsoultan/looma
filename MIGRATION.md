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

Or change no code at all, and let Cargo hand looma to the crate under
rayon's name:

```toml
[dependencies]
rayon = { package = "looma", version = "0.7" }
```

This is how three published crates (`tokei`, `fast_image_resize` and
`blake3`) were built for the comparison in
[BENCHMARKS.md](BENCHMARKS.md#three-published-crates); none needed another
change.

## 2. What carries over unchanged

| | Supported |
|---|---|
| Sources | `par_iter()`, `par_iter_mut()`, `into_par_iter()` on slices, `Vec`, arrays, integer ranges (`a..b` and `a..=b`, up to `u128`/`i128`), `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `VecDeque`, `LinkedList`, `BinaryHeap`, `Option` and `Result`; `par_chunks`, `par_chunks_mut`, `par_chunks_exact`, `par_chunks_exact_mut`, `par_chunk_by`, `par_windows`; `par_lines`, `par_split_whitespace`, `par_chars`, `par_char_indices`, `par_bytes` on strings; `par_drain` on `Vec`, `VecDeque`, `HashMap`, `HashSet` and `BinaryHeap`; `par_bridge()` on any sequential iterator |
| Adapters | `map`, `filter`, `filter_map`, `flat_map`, `flat_map_iter`, `flatten`, `flatten_iter`, `copied`, `cloned`, `inspect`, `update`, `enumerate`, `zip`, `zip_eq`, `chain`, `chunks`, `rev`, `take`, `skip`, `step_by`, `map_init`, `map_with`, `fold`, `fold_with`, `try_fold`, `try_fold_with`, `with_min_len`, `with_max_len`, `positions` |
| Consumers | `for_each`, `for_each_init`, `for_each_with`, `reduce`, `reduce_with`, `sum`, `product`, `count`, `min`, `max`, `min_by`, `max_by`, `min_by_key`, `max_by_key`, `cmp`, `partial_cmp`, `eq`, `ne`, `collect`, `collect_into_vec`, `par_extend`, `unzip`, `partition` |
| Fallible | `try_for_each`, `try_for_each_init`, `try_for_each_with`, `try_reduce`, `try_reduce_with`, `collect::<Result<_, _>>()`, `collect::<Option<_>>()` |
| Early exit | `find_any`, `find_first`, `find_last`, `find_map_any`, `find_map_first`, `find_map_last`, `any`, `all`, `position_any`, `position_first`, `position_last` |
| Collect targets | `Vec`, `String`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `VecDeque`, `BinaryHeap`, `Box<[T]>` |
| Sorting | `par_sort`, `par_sort_by`, `par_sort_by_key`, `par_sort_by_cached_key`, `par_sort_unstable`, `par_sort_unstable_by`, `par_sort_unstable_by_key` |
| Other | `join`, `scope` / `in_place_scope` / `Scope::spawn`, `spawn`, `current_num_threads`, `current_thread_index`, `ThreadPool::install` / `spawn`, `ThreadPoolBuilder::num_threads` / `stack_size` / `thread_name` / `start_handler` / `exit_handler` / `panic_handler` / `build` / `build_global` |

`enumerate`, `zip`, `rev`, `collect_into_vec` and the `position_*` searches
need an iterator that knows the index of every item, exactly as in rayon:
use them before `filter`, `filter_map` or `flat_map`, not after.

## 3. What is different

* **Only the calls that build something allocate.** `collect`,
  `par_extend`, `unzip`, `partition`, `chunks`, the stable sorts, `scope`,
  `spawn`, `from_producer`, `from_unindexed`, and `par_iter()` and `par_drain()` on maps, sets, lists and heaps
  allocate; everything else
  makes no heap allocation. `collect::<Vec<_>>()` allocates the result once when
  the length is known up front (no `filter`, `filter_map` or `flat_map` in
  the chain); after one of those it also allocates one temporary buffer per thread. To
  reuse a buffer, call `collect_into_vec(&mut vec)`.
* **`reduce` and `sum` combine pieces in the order threads finish.** The
  operation must be associative and commutative. Integer results are
  always the same; floating-point sums can differ in the last bits from
  run to run, as they can in rayon. When you need bit-identical results,
  use `looma::fold_reduce_deterministic` or `map_reduce_deterministic`.
* **Maps, sets, lists and heaps are gathered first.** `par_iter()` on them
  collects references to the items into a `Vec` on the calling thread, as
  rayon does.
* **`min_by_key` and `max_by_key` on ties** may return any of the tied
  items. The key function runs once per item, as in rayon, so the key
  type must be `Send`.
* **`skip(n)` drops the first `n` items when it is called**, not when the
  chain runs, because their pieces are handed out up front.
* **`flat_map` splits the outer iterator only.** Everything one outer item
  expands to is processed on one thread, where rayon can split the inner
  iterators too. For a few outer items that expand to very many, make the
  parallel call inside the closure: `outer.map(|x| inner(x).sum::<u64>()).sum()`.
* **`par_bridge` hands out one ticket per thread.** As in rayon, threads
  take turns pulling one item at a time and the order is lost. When it is
  chained with a much longer iterator, one thread may get all of its items.
* **The first caller has priority.** A call from another thread while the
  pool is busy runs on that thread, and pool threads join it only when they
  run out of work in the first call. rayon mixes the work of all callers.
* **`current_thread_index` is not unique with several callers.** In looma the
  calling thread does its part of the work, as number 0, so two threads that
  use one pool at the same time are both 0. So is the thread that `spawn`
  starts. If your code indexes per-thread data with it, put each entry in a
  lock, or use `fold` or `map_init`; **never use it to justify `unsafe`
  access**.
* **Spawned tasks run in the order they were spawned** (rayon's `spawn_fifo`),
  and only on threads that no parallel call needs at the moment. Dropping a
  `ThreadPool` waits for its tasks, where rayon lets them finish by
  themselves.
* **You do not implement `ParallelIterator` yourself.** For a collection of
  your own, implement one of the small traits in `looma::iter::plumbing`; see
  [section 5](#5-iterators-over-your-own-collections).
* **No blocking.** looma is for CPU-bound work. Do not block on I/O or
  locks held across parallel calls inside a closure.

## 4. What is not there, and what to write instead

| rayon | looma |
|---|---|
| `interleave`, `intersperse` | Compute the item from its index: `(0..n).into_par_iter().map(..)` |
| `partition_map` | `map` to a pair of `Option`s and `unzip`, or two passes with `filter_map` |
| `fold_chunks(n, ..)` | `chunks(n).map(\|chunk\| chunk.into_iter().fold(..))`, or `par_chunks(n)` on a slice |
| `take_any`, `skip_any`, `*_any_while`, `while_some` | `take`, `skip`, or a `CancelToken` with `with_cancel` |
| `par_rchunks`, `par_split`, `par_chunk_by_mut` | `par_chunks`, `par_chunk_by`, or `split_at_mut` and `join` |
| `par_drain` on a `String` | `drain(range).collect::<Vec<_>>().into_par_iter()` |
| `try_*` with a closure that returns an `Option` | Return a `Result`, for example with `ok_or(())` |
| `spawn_fifo`, `scope_fifo` | `spawn` already is first in, first out; `scope` promises no order |
| `yield_now`, `yield_local` | Nothing: do not wait for other tasks inside a task |
| Implementing `ParallelIterator` | One of the traits in `looma::iter::plumbing`, see the next section |
| Implementing `Consumer` and `Folder` | A chain of adapters; `inspect` sees every item that passes |

## 5. Iterators over your own collections

In rayon you implement `ParallelIterator`, and often `Producer` as well. In
looma you implement one trait, and a function turns it into an iterator:

| With rayon you ... | With looma |
|---|---|
| forward `drive_unindexed` to an iterator after a `map` | `MapItem` for the function, and `map_items(iterator, function)` |
| forward to a slice, or split shared data by index | `Source`, and `from_source(source)`. No lock, no allocation |
| implement `Producer` and call `bridge` | Keep the `Producer` as it is, and call `from_producer(len, producer)` |
| implement `UnindexedProducer` and call `bridge_unindexed` | Turn `fold_with` into `into_iter`, and call `from_unindexed(producer)` |
| write a function that returns `impl ParallelIterator` | The same |

Your `ParIter` struct becomes an alias. This is all there is to the mutable
iterator of a vector whose `VecProducer` already implements `Producer`:

```rust
use looma::iter::plumbing::{FromProducer, from_producer};

pub type ParIterMut<'a, T> = FromProducer<VecProducer<'a, T>>;

impl<'a, T: Send> IntoParallelIterator for &'a mut MyVec<T> {
    type Iter = ParIterMut<'a, T>;
    type Item = &'a mut T;

    fn into_par_iter(self) -> Self::Iter {
        from_producer(self.len(), VecProducer::new(self))
    }
}
```

None of the traits needs `unsafe` code. A wrong length makes a `collect` panic,
not write out of bounds. The parallel iterators of `im`, `rpds`, `dashmap` and
`id-arena` were ported this way to try out the traits, and pass the tests that
those crates have for them.

## 6. Choosing the pool

`LOOMA_NUM_THREADS` does what `RAYON_NUM_THREADS` does for rayon: it sets
the default number of threads, unless the program sets one.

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
