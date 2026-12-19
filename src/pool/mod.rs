// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The thread pool: construction, shutdown and the round-dispatch core.

#[cfg(feature = "affinity")]
mod affinity;
mod builder;
mod context;
pub(crate) use context::with_current;
pub use context::with_max_threads;
pub(crate) use stealing::stolen_jobs_running;
pub(crate) mod global;
mod job;
#[cfg(feature = "affinity")]
mod numa;
mod registry;
mod stack_job;
mod stealing;

use core::fmt;
use core::ops::Range;
use std::sync::Arc;
use std::thread::JoinHandle;

pub use builder::{BuildError, ThreadPoolBuilder};
use registry::Registry;

use crate::sched;

/// How many pieces per thread a nested loop is cut into at most. More
/// pieces balance uneven work better; fewer cost less bookkeeping.
const NESTED_LEAVES_PER_THREAD: usize = 8;

/// How many pieces per pool thread a loop is cut into while it runs on
/// its calling thread because the pool is busy with another call. Between
/// two pieces, the caller checks whether the pool has become free.
const BUSY_PIECES_PER_THREAD: usize = 16;

/// A fixed set of worker threads that run data-parallel loops.
///
/// The thread that calls a parallel method takes part in the work as
/// participant 0, so a pool built with `n` threads spawns `n - 1` workers.
///
/// Calls made from inside a parallel closure of the same pool are parallel
/// too: they share the threads of the enclosing call through work stealing.
/// See the [crate docs](crate#nested-parallelism).
///
/// Dropping the pool stops and joins its workers.
pub struct ThreadPool {
    registry: Arc<Registry>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    /// Returns a builder for configuring a new pool.
    pub fn builder() -> ThreadPoolBuilder {
        ThreadPoolBuilder::new()
    }

    /// Number of threads that take part in a parallel call, including the
    /// calling thread.
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.registry.participants()
    }

    /// Number of participants a call made right now would use: 1 when
    /// called from inside a parallel closure, otherwise `num_threads()`
    /// capped by the thread budget set with [`with_max_threads`](crate::with_max_threads).
    pub(crate) fn parallelism(&self) -> usize {
        if context::is_nested() {
            1
        } else {
            context::max_threads().map_or(self.num_threads(), |max| max.min(self.num_threads()))
        }
    }

    /// The participant index of the current thread if it is running inside
    /// a round of this pool.
    pub(crate) fn current_participant(&self) -> Option<usize> {
        context::current()
            .filter(|participant| participant.is_in(&self.registry))
            .map(|participant| participant.index)
    }

    pub(crate) fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Core of every loop API: folds `range` in pieces across participants.
    ///
    /// Each participant starts from `init()`, folds the pieces it claims with
    /// `fold`, and hands its final state to `finish`. Every index of `range`
    /// is passed to `fold` exactly once.
    ///
    /// Pieces hold at least `min_len` items (except possibly the last one),
    /// so ranges of up to `min_len` items run on the calling thread.
    pub(crate) fn split_min<S, I, F, D>(
        &self,
        range: Range<usize>,
        min_len: usize,
        init: &I,
        fold: &F,
        finish: &D,
    ) where
        I: Fn() -> S + Sync,
        F: Fn(S, Range<usize>) -> S + Sync,
        D: Fn(S) + Sync,
    {
        let len = range.len();
        if len == 0 {
            return;
        }
        let min_len = min_len.max(1);
        if len > min_len
            && context::max_threads() != Some(1)
            && let Some(me) = self.current_participant()
        {
            // Nested call: the pool is already running a round, so share
            // its threads through the work-stealing deques instead.
            let leaf = (len / (self.num_threads() * NESTED_LEAVES_PER_THREAD)).max(min_len);
            self.split_nested(me, range, leaf, init, fold, finish);
            return;
        }
        // No point waking more threads than there are pieces.
        let active = self.parallelism().min(len.div_ceil(min_len));
        // Work done on this thread outside a round runs with the pool
        // installed, so calls made inside `fold` use this pool, not the
        // global one.
        if len <= min_len || active == 1 {
            self.install(|| finish(fold(init(), range)));
            return;
        }

        let Some((session, range)) =
            self.install(|| self.begin_or_work_here(range, min_len, active, init, fold, finish))
        else {
            return;
        };
        let active = active.min(range.len().div_ceil(min_len));
        let mut base = range.start;
        while base < range.end {
            // A no-op on 32-bit targets, where `MAX_ROUND == usize::MAX`.
            #[allow(clippy::unnecessary_min_or_max)]
            let round = (range.end - base).min(sched::MAX_ROUND);
            let slots = session.slots(active);
            let grain =
                sched::partition(slots, round).max(u32::try_from(min_len).unwrap_or(u32::MAX));
            session.run(active, &|me| {
                let counters = self.registry.stats().of(me);
                let near = self.registry.node_peers(me);
                finish(sched::fold(
                    slots,
                    me,
                    near,
                    base,
                    grain,
                    counters,
                    init(),
                    fold,
                ));
            });
            base += round;
        }
    }
}

impl ThreadPool {
    /// Starts a session for a top-level loop over `range`.
    ///
    /// If another thread is running a call on this pool, waiting for it
    /// would leave this thread idle while every core is busy anyway. So
    /// this thread folds the range itself, piece by piece, and retries
    /// after each piece; once the pool is free, the rest of the range goes
    /// to the pool. Returns the session and the part of `range` left for
    /// it, or `None` if this thread did the whole range (and called
    /// `finish` on its state).
    fn begin_or_work_here<'p, S, I, F, D>(
        &'p self,
        mut range: Range<usize>,
        min_len: usize,
        active: usize,
        init: &I,
        fold: &F,
        finish: &D,
    ) -> Option<(registry::Session<'p>, Range<usize>)>
    where
        I: Fn() -> S + Sync,
        F: Fn(S, Range<usize>) -> S + Sync,
        D: Fn(S) + Sync,
    {
        if let Some(session) = self.registry.try_begin(self) {
            return Some((session, range));
        }
        // About the grain each participant would have claimed.
        let chunk = (range.len() / (active * BUSY_PIECES_PER_THREAD)).max(min_len);
        let mut state = init();
        loop {
            let piece = range.start..range.end.min(range.start.saturating_add(chunk));
            range.start = piece.end;
            state = fold(state, piece);
            if range.len() <= min_len {
                // Not worth a round any more.
                if !range.is_empty() {
                    state = fold(state, range);
                }
                finish(state);
                return None;
            }
            if let Some(session) = self.registry.try_begin(self) {
                finish(state);
                return Some((session, range));
            }
        }
    }

    /// [`split`](Self::split) for a call made by participant `me` from
    /// inside a round: lazy binary splitting on top of nested `join`.
    ///
    /// The range is folded front to back in `leaf`-sized pieces. Before each
    /// piece, if every job this thread offered earlier has been stolen (a
    /// sign that other threads are hungry), the rest of the range is cut in
    /// half and the back half is offered too. When all threads are busy the
    /// offered half just sits in the deque, so the loop pays for only a
    /// logarithmic number of joins instead of one per piece.
    fn split_nested<S, I, F, D>(
        &self,
        me: usize,
        mut range: Range<usize>,
        leaf: usize,
        init: &I,
        fold: &F,
        finish: &D,
    ) where
        I: Fn() -> S + Sync,
        F: Fn(S, Range<usize>) -> S + Sync,
        D: Fn(S) + Sync,
    {
        let counters = self.registry.stats().of(me);
        let stealing = self.registry.stealing();
        let mut state = init();
        while !range.is_empty() {
            if range.len() > leaf && !stealing.has_unstolen_jobs(me) {
                let mid = range.start + range.len() / 2;
                let back = mid..range.end;
                // Whichever thread runs `back` looks up its own index.
                self.join(
                    || self.split_nested(me, range.start..mid, leaf, init, fold, finish),
                    || self.split_nested_here(back, leaf, init, fold, finish),
                );
                break;
            }
            let piece = range.start..range.end.min(range.start + leaf);
            range.start = piece.end;
            counters.items(piece.len());
            state = fold(state, piece);
        }
        finish(state);
    }

    /// [`split_nested`](Self::split_nested) as whichever participant the
    /// current thread is.
    fn split_nested_here<S, I, F, D>(
        &self,
        range: Range<usize>,
        leaf: usize,
        init: &I,
        fold: &F,
        finish: &D,
    ) where
        I: Fn() -> S + Sync,
        F: Fn(S, Range<usize>) -> S + Sync,
        D: Fn(S) + Sync,
    {
        let me = self
            .current_participant()
            .expect("nested jobs only run on threads of their own pool");
        self.split_nested(me, range, leaf, init, fold, finish);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.registry.terminate();
        for worker in self.workers.drain(..) {
            // Workers catch panics from user code, so a join error would mean
            // a bug in the runtime; there is nothing useful to do with it here.
            let _ = worker.join();
        }
    }
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "stats")]
impl ThreadPool {
    /// Counters of participant `index` (0 is whichever thread submits
    /// calls), or `None` if `index >= num_threads()`.
    ///
    /// Requires the `stats` feature. Reading is cheap and allocation-free.
    #[must_use]
    pub fn worker_stats(&self, index: usize) -> Option<crate::WorkerStats> {
        self.registry.stats().snapshot(index)
    }

    /// Counters summed over all participants. Requires the `stats` feature.
    #[must_use]
    pub fn total_stats(&self) -> crate::WorkerStats {
        self.registry.stats().total()
    }

    /// Resets every counter to zero. Requires the `stats` feature.
    pub fn reset_stats(&self) {
        self.registry.stats().reset();
    }
}
