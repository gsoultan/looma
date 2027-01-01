// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! # looma
//!
//! A data-parallel runtime built for throughput: parallel iterators, loops,
//! reductions, sorts and `join` with no heap allocation per call, low
//! dispatch latency, and idle threads that go to sleep instead of burning
//! CPU. The exceptions are the calls that must build something
//! (`collect`, `unzip`, `partition`, the stable `par_sort`) and [`scope`]
//! and [`spawn`], which box each task.
//!
//! ## Quick start
//!
//! Parallel iterators use the same names as rayon's (see [`iter`]):
//!
//! ```
//! use looma::prelude::*;
//!
//! let data: Vec<u64> = (0..1_000_000).collect();
//! let sum: u64 = data.par_iter().map(|x| x * 2).sum();
//! assert_eq!(sum, 999_999_000_000);
//!
//! let evens: Vec<u64> = data.par_iter().copied().filter(|x| x % 2 == 0).collect();
//! assert_eq!(evens.len(), 500_000);
//!
//! assert_eq!(data.par_iter().position_first(|&x| x > 900_000), Some(900_001));
//! ```
//!
//! Underneath are free functions over index ranges and slices. Everything
//! runs on a lazily created global pool, sized to the number of available
//! cores, unless you pick another one:
//!
//! ```
//! let data: Vec<u64> = (0..1_000_000).collect();
//! let sum = looma::fold_reduce(
//!     0..data.len(),
//!     || 0u64,
//!     |acc, piece| acc + data[piece].iter().sum::<u64>(),
//!     |a, b| a + b,
//! );
//! assert_eq!(sum, 499_999_500_000);
//! ```
//!
//! Mutate a slice in place, or run two things at once:
//!
//! ```
//! let mut values = vec![1.0f32; 10_000];
//! looma::for_each_mut(&mut values, |x| *x = x.mul_add(0.5, 1.0));
//! assert!(values.iter().all(|&x| x == 1.5));
//!
//! let (evens, odds) = looma::join(
//!     || (0..1000u32).filter(|n| n % 2 == 0).count(),
//!     || (0..1000u32).filter(|n| n % 2 == 1).count(),
//! );
//! assert_eq!((evens, odds), (500, 500));
//! ```
//!
//! Recursive divide-and-conquer is parallel at every level:
//!
//! ```
//! fn sum(values: &[u64]) -> u64 {
//!     if values.len() <= 1024 {
//!         return values.iter().sum();
//!     }
//!     let (left, right) = values.split_at(values.len() / 2);
//!     let (a, b) = looma::join(|| sum(left), || sum(right));
//!     a + b
//! }
//! let values: Vec<u64> = (0..100_000).collect();
//! assert_eq!(sum(&values), 4_999_950_000);
//! ```
//!
//! For a dedicated pool, build a [`ThreadPool`]; it has the same
//! operations as methods, and [`ThreadPool::install`] makes it the pool
//! that iterators and free functions use:
//!
//! ```
//! let pool = looma::ThreadPool::builder().num_threads(2).build()?;
//! let max = pool.map_reduce(0..1000, || 0usize, |i| i % 37, |a, b| a.max(b));
//! assert_eq!(max, 36);
//!
//! use looma::prelude::*;
//! let sum: u32 = pool.install(|| (0..100u32).into_par_iter().sum());
//! assert_eq!(sum, 4950);
//! # Ok::<(), looma::BuildError>(())
//! ```
//!
//! Without a builder, the number of threads is the number of cores the
//! process may use. Set the environment variable `LOOMA_NUM_THREADS` to
//! change it for one run: `LOOMA_NUM_THREADS=4 cargo run`. A program that
//! calls [`ThreadPoolBuilder::num_threads`] keeps its own number.
//!
//! ## Choosing an operation
//!
//! | Goal | Use |
//! |---|---|
//! | Run a side effect per index or element | [`for_each_index`], [`for_each`], [`for_each_mut`] |
//! | Process contiguous blocks (vectorizable) | [`for_each_range`], [`for_each_subslice_mut`] |
//! | Combine a value per index | [`map_reduce`] |
//! | Combine a value per contiguous block | [`fold_reduce`] |
//! | Same result bits on every run and thread count | [`map_reduce_deterministic`], [`fold_reduce_deterministic`] |
//! | Two tasks, or recursive divide-and-conquer | [`join`] |
//! | A batch of unrelated tasks | [`run_all`] |
//! | Tasks of different types, spawned as you go | [`scope`] (allocates per task) |
//! | A task in the background, which nobody waits for | [`spawn`] (allocates per task) |
//! | Once on every thread | [`broadcast`] |
//! | Cap the threads a region may use | [`with_max_threads`] |
//! | Iterator chains (`map`, `filter`, `sum`, `collect`, ...) | [`prelude`] |
//! | Iterator chains over your own collection | [`iter::plumbing`] |
//! | Sort a slice | `par_sort`, `par_sort_unstable` on [`iter::ParallelSliceMut`] |
//! | Stop at the first error | `try_for_each`, `try_reduce`, or `collect` into `Result` |
//! | Stop at the first match | `find_any`, `find_first`, `any`, `all`, `position_first` on [`iter::ParallelIterator`] |
//! | Stop on demand | [`CancelToken`] with [`for_each_range_cancellable`] or `with_cancel` |
//!
//! Reductions require `reduce` to be associative and commutative (the
//! deterministic variants only need associativity), and `identity()` to be
//! its identity element.
//!
//! ## Cargo features
//!
//! * `stats`: live per-thread counters through `ThreadPool::worker_stats`,
//!   `ThreadPool::total_stats` and `ThreadPool::reset_stats`. Off by
//!   default; without it the counters compile to nothing.
//! * `affinity`: `ThreadPoolBuilder::pin_threads` pins each worker to a
//!   core, and `ThreadPoolBuilder::pin_to_cores` confines the pool to the
//!   cores you choose (Linux, Android, Windows and macOS; a no-op
//!   elsewhere).
//!
//! looma has no dependencies: the OS calls it needs are declared in the
//! crate itself.
//!
//! ## How it works
//!
//! * **Stack jobs.** A parallel call publishes a pointer to its closure,
//!   which stays on the caller's stack, and the caller takes part in the work.
//!   Nothing is boxed or reference-counted per call.
//! * **Static chunks, then range stealing.** Each thread starts with one
//!   contiguous block of the range and claims small pieces from its front
//!   with an uncontended CAS. A thread that runs dry steals the back half of
//!   another thread's remaining block. All of this state is one padded
//!   `AtomicU64` per thread.
//! * **Spin, then park.** Idle workers spin briefly, then sleep on a futex.
//!   Waking them is one atomic increment, plus one `futex_wake` only if any
//!   worker actually fell asleep.
//! * **Monomorphized APIs.** Every entry point is generic over the closure,
//!   so the inner loop is inlined and can be vectorized.
//!
//! ## Nested parallelism
//!
//! [`join`] called from inside a parallel closure pushes its second closure
//! onto the current thread's bounded work-stealing deque, and idle threads
//! steal it, so recursive divide-and-conquer is parallel at every level.
//! The job stays on the caller's stack: nested joins do not allocate.
//!
//! Loops and reductions called from inside a parallel closure are parallel
//! too. They are built on the same deques with *lazy splitting*: a nested
//! loop offers the back half of its range to other threads and only splits
//! again once that offer has been taken. When every thread is busy a nested
//! loop therefore costs a handful of joins; when threads are idle (say the
//! outer loop has two items on an eight-core machine) the inner loops spread
//! over all of them.
//!
//! ```
//! let rows: Vec<Vec<u64>> = (0..8).map(|r| (0..1000).map(|c| r * c).collect()).collect();
//! let total = looma::map_reduce(
//!     0..rows.len(),
//!     || 0u64,
//!     // The inner reduction is parallel as well.
//!     |r| looma::map_reduce(0..rows[r].len(), || 0u64, |c| rows[r][c], |a, b| a + b),
//!     |a, b| a + b,
//! );
//! assert_eq!(total, (0..8).map(|r| r * 499_500).sum::<u64>());
//! ```
//!
//! Two cases stay sequential on the calling thread: a nested [`broadcast`],
//! and a call on a *different* pool than the one running the enclosing
//! closure.
//!
//! ## Several callers
//!
//! Any number of threads may call into the same pool. The first one gets
//! the pool. A thread that calls while the pool is busy does not wait: it
//! runs its call on its own thread, and pool threads that run out of work in
//! the first call, or sit between two calls, join it through work stealing.
//! The first caller has priority: its call never waits for a thread that is
//! helping somebody else. Only [`broadcast`] waits, because it must run on
//! every thread.
//!
//! ## More than rayon offers
//!
//! * [`map_reduce_deterministic`] and [`fold_reduce_deterministic`] give
//!   bit-identical results for any thread count, even for floats.
//! * [`with_max_threads`] caps the threads a region of code may use without
//!   creating another pool.
//! * The `stats` feature exposes live per-thread counters (steals, items,
//!   idle time) through `ThreadPool::worker_stats`.
//! * [`CancelToken`] stops any parallel call cooperatively, from inside or
//!   from another thread.
//!
//! ## Panics
//!
//! If a closure panics on any thread, the call waits for every thread to
//! finish its share and then resumes the first panic on the calling thread.
//!
//! ## Crate layout
//!
//! * `api`: the public parallel operations (re-exported at the crate root).
//! * `pool`: thread pool, worker loop, builder and global pool.
//! * `sched`: static partitioning, range stealing and the job deque.
//! * `sync`: cache padding, epoch signal and latch built on futexes.
//! * `stats`: live counters, compiled out unless the `stats` feature is on.

#![cfg_attr(docsrs, feature(doc_cfg))]

mod api;
pub mod iter;
mod pool;
mod sched;
mod stats;
mod sync;

pub use api::{
    BroadcastContext, CancelToken, Scope, broadcast, fold_reduce, fold_reduce_deterministic,
    for_each, for_each_index, for_each_mut, for_each_range, for_each_range_cancellable,
    for_each_subslice_mut, in_place_scope, join, map_reduce, map_reduce_deterministic, run_all,
    scope, spawn,
};

/// The traits needed to use parallel iterators: `use looma::prelude::*;`.
pub mod prelude {
    pub use crate::iter::{
        FromParallelIterator, IndexedParallelIterator, IntoParallelIterator,
        IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelBridge, ParallelDrainFull,
        ParallelDrainRange, ParallelExtend, ParallelIterator, ParallelSlice, ParallelSliceMut,
        ParallelString,
    };
}
pub use pool::{BuildError, ThreadPool, ThreadPoolBuilder, with_max_threads};
#[cfg(feature = "stats")]
pub use stats::WorkerStats;

/// Which thread of the current pool this is, in `0..`[`current_num_threads()`],
/// or `None` outside of parallel closures, spawned tasks and
/// [`ThreadPool::install`].
///
/// The pool's own threads are `1` and up, and each has a number of its own.
/// A thread that calls the pool takes part in its call as number `0`, and so
/// does the thread that [`spawn`] starts in the caller's place.
///
/// So the number is **not unique** when several threads call one pool at the
/// same time, or call it while spawned tasks run: all of them are `0`. Use it
/// for statistics, or to pick one of several locked buffers, but never rely
/// on it for memory safety. (In rayon, which moves each call to a thread of
/// the pool, it is unique.) For a state per thread,
/// [`fold`](iter::ParallelIterator::fold) and
/// [`map_init`](iter::ParallelIterator::map_init) are simpler and faster.
///
/// ```
/// use looma::prelude::*;
///
/// assert_eq!(looma::current_thread_index(), None);
/// (0..1000u32).into_par_iter().for_each(|_| {
///     let index = looma::current_thread_index().unwrap();
///     assert!(index < looma::current_num_threads());
/// });
/// ```
#[must_use]
pub fn current_thread_index() -> Option<usize> {
    pool::with_enclosing(|pool| pool?.current_thread_index())
}

/// Number of threads in the current pool: the pool of the innermost
/// enclosing [`ThreadPool::install`] or parallel closure, otherwise the
/// global pool (created if necessary).
#[must_use]
pub fn current_num_threads() -> usize {
    pool::with_current(ThreadPool::num_threads)
}
