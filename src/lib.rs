// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! # spindle
//!
//! A data-parallel runtime built for throughput on flat loops: no heap
//! allocation per call, no work-stealing deques, and idle threads that go
//! to sleep instead of burning CPU.
//!
//! ```
//! let data: Vec<u64> = (0..1_000_000).collect();
//! let sum = spindle::fold_reduce(
//!     0..data.len(),
//!     || 0u64,
//!     |acc, piece| acc + data[piece].iter().sum::<u64>(),
//!     |a, b| a + b,
//! );
//! assert_eq!(sum, 499_999_500_000);
//! ```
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
//! Other parallel calls made from inside a parallel closure (loops,
//! reductions, broadcasts) run sequentially on the current thread. The
//! outer call already occupies every thread, and this keeps the runtime
//! simple and deadlock-free.
//!
//! ## More than rayon offers
//!
//! * [`map_reduce_deterministic`] and [`fold_reduce_deterministic`] give
//!   bit-identical results for any thread count, even for floats.
//! * [`with_max_threads`] caps the threads a region of code may use without
//!   creating another pool.
//! * The `stats` feature exposes live per-thread counters (steals, items,
//!   idle time) through `ThreadPool::worker_stats`.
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
//! * `sched`: static partitioning and range stealing.
//! * `sync`: cache padding, epoch signal and latch built on futexes.
//! * `stats`: live counters, compiled out unless the `stats` feature is on.

mod api;
mod pool;
mod sched;
mod stats;
mod sync;

pub use api::{
    BroadcastContext, broadcast, fold_reduce, fold_reduce_deterministic, for_each, for_each_index,
    for_each_mut, for_each_range, for_each_subslice_mut, join, map_reduce,
    map_reduce_deterministic, run_all,
};
pub use pool::{BuildError, ThreadPool, ThreadPoolBuilder, with_max_threads};
#[cfg(feature = "stats")]
pub use stats::WorkerStats;

/// Number of threads in the global pool, creating it if necessary.
#[must_use]
pub fn current_num_threads() -> usize {
    pool::global::get().num_threads()
}
