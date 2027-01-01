// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The thread pool: construction, shutdown and the round-dispatch core.

#[cfg(feature = "affinity")]
mod affinity;
mod attendance;
mod background;
mod builder;
mod context;
pub use context::with_max_threads;
pub(crate) use context::{with_current, with_enclosing};
pub(crate) use stealing::stolen_jobs_running;
pub(crate) mod global;
mod guest_call;
mod guests;
mod job;
#[cfg(feature = "affinity")]
mod numa;
mod piece_len;
mod registry;
mod round_end;
mod stack_job;
mod stealing;
pub(crate) mod task_scope;

use core::fmt;
use core::ops::Range;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub use builder::{BuildError, ThreadPoolBuilder};
pub(crate) use piece_len::PieceLen;
use registry::{Registry, Session};

use crate::sched;

/// How many pieces per thread a nested loop is cut into at most. More
/// pieces balance uneven work better; fewer cost less bookkeeping.
const NESTED_LEAVES_PER_THREAD: usize = 8;

/// How long a loop that finds the pool busy runs on its calling thread
/// alone, ready to take the pool when it is free, before it offers work to
/// idle workers. Sharing a shorter loop costs more than it gains: the caller
/// pays several microseconds to wake a worker, and a worker that is away
/// misses the other caller's next round.
const GUEST_WORKS_ALONE: Duration = if cfg!(miri) {
    Duration::ZERO
} else {
    Duration::from_micros(60)
};

/// A guest's loop with fewer pieces than this offers all of them at once: its
/// items may be long, and even one of them would be a large part of the loop.
const FEW_PIECES: usize = 16;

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

    /// The index of the current thread in this pool, or `None` if it is not
    /// running anything for this pool. See
    /// [`current_thread_index`](crate::current_thread_index).
    #[must_use]
    pub fn current_thread_index(&self) -> Option<usize> {
        match self.current_participant() {
            Some(me) => Some(self.registry.thread_index(me)),
            None => context::is_installed(self).then_some(0),
        }
    }

    /// The index of the current thread if it is running inside a round or a
    /// guest's call of this pool, as [`Registry::join`] takes it.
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
    /// Pieces hold at least `piece_len.min` items (except possibly the last
    /// one), so ranges of up to that many items run on the calling thread.
    /// The pieces that are shared out hold at most `piece_len.max` items.
    pub(crate) fn split<S, I, F, D>(
        &self,
        range: Range<usize>,
        piece_len: PieceLen,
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
        let min_len = piece_len.min;
        if len > min_len
            && context::max_threads() != Some(1)
            && let Some(me) = self.current_participant()
        {
            // Nested call: the pool is already running a round, so share
            // its threads through the work-stealing deques instead.
            let leaf = piece_len.clamp(len / (self.num_threads() * NESTED_LEAVES_PER_THREAD));
            self.split_nested(me, range, leaf, init, fold, finish);
            return;
        }
        let threads = self.parallelism();
        // No point giving work to more threads than there are pieces.
        let active = threads.min(len.div_ceil(min_len));
        // But a few items may be long and make parallel calls of their own,
        // so without a minimum length the other threads stand by to help.
        let helping = if min_len == 1 { threads } else { active };
        // Work done on this thread outside a round runs with the pool
        // installed, so calls made inside `fold` use this pool, not the
        // global one.
        if len <= min_len || active == 1 {
            self.install(|| finish(fold(init(), range)));
            return;
        }

        let mut range = range;
        let leaf = piece_len.clamp(len / (active * NESTED_LEAVES_PER_THREAD));
        let session = self.registry.try_begin().or_else(|| {
            // Another thread is running a call on this pool. Waiting for it
            // would leave this thread idle, so it starts on the work itself.
            (len / leaf >= FEW_PIECES).then(|| {
                // Larger pieces than a worker would take: each one ends
                // with a look at the lock that all callers share.
                let piece = piece_len.clamp(2 * leaf);
                self.begin_or_start_alone(&mut range, piece, init, fold, finish)
            })?
        });
        let Some(session) = session else {
            self.split_as_guest(range, leaf, helping, init, fold, finish);
            return;
        };
        let active = active.min(range.len().div_ceil(min_len));
        let mut base = range.start;
        while base < range.end {
            // A no-op on 32-bit targets, where `MAX_ROUND == usize::MAX`.
            #[allow(clippy::unnecessary_min_or_max)]
            let round = (range.end - base).min(sched::MAX_ROUND);
            let slots = session.slots(active);
            let grain = piece_len.clamp(sched::partition(slots, round));
            let grain = u32::try_from(grain).unwrap_or(u32::MAX);
            session.run(helping.max(active), &|me| {
                if me >= active {
                    return;
                }
                let counters = self.registry.counters(me);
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
    /// Folds `range` in `leaf`-sized pieces and offers every one of them to
    /// other threads, for a guest's loop with few pieces.
    fn split_all<S, I, F, D>(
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
        if range.len() <= leaf {
            let me = self
                .current_participant()
                .expect("called in a guest's call");
            self.registry.counters(me).items(range.len());
            finish(fold(init(), range));
            return;
        }
        let mid = middle(&range, leaf);
        self.join(
            || self.split_all(range.start..mid, leaf, init, fold, finish),
            || self.split_all(mid..range.end, leaf, init, fold, finish),
        );
    }

    /// Folds the start of `range` on this thread while another caller has
    /// the pool. Returns a session as soon as the pool is free, or `None` if
    /// it still is not after [`GUEST_WORKS_ALONE`] or once `range` is empty.
    /// Either way `range` is what is left.
    fn begin_or_start_alone<S>(
        &self,
        range: &mut Range<usize>,
        piece: usize,
        init: &impl Fn() -> S,
        fold: &impl Fn(S, Range<usize>) -> S,
        finish: &impl Fn(S),
    ) -> Option<Session<'_>> {
        self.install(|| {
            let started = Instant::now();
            let mut state = init();
            let session = loop {
                let piece = range.start..range.end.min(range.start + piece);
                range.start = piece.end;
                self.registry.counters(0).items(piece.len());
                state = fold(state, piece);
                if range.start == range.end {
                    break None;
                }
                let session = self.registry.try_begin();
                if session.is_some() || started.elapsed() >= GUEST_WORKS_ALONE {
                    break session;
                }
            };
            finish(state);
            session
        })
    }

    /// Folds `range` as a guest: on this thread, shared with workers that
    /// the call which has the pool leaves idle. At most `active` threads
    /// take part.
    fn split_as_guest<S, I, F, D>(
        &self,
        range: Range<usize>,
        leaf: usize,
        active: usize,
        init: &I,
        fold: &F,
        finish: &D,
    ) where
        I: Fn() -> S + Sync,
        F: Fn(S, Range<usize>) -> S + Sync,
        D: Fn(S) + Sync,
    {
        if range.is_empty() {
            return;
        }
        match self.registry.guest(active) {
            Some(guest) => guest.run(|me| {
                if range.len() / leaf < FEW_PIECES {
                    self.split_all(range, leaf, init, fold, finish);
                } else {
                    self.split_nested(me, range, leaf, init, fold, finish);
                }
            }),
            // More callers than the pool has room for: no thread is idle.
            None => self.install(|| finish(fold(init(), range))),
        }
    }

    /// [`split`](Self::split) for a call made by the thread with
    /// index `me` from inside a round or a guest's call: lazy binary
    /// splitting on top of nested `join`.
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
        let counters = self.registry.counters(me);
        let mut state = init();
        while !range.is_empty() {
            if range.len() > leaf && !self.registry.has_unstolen_jobs(me) {
                let mid = middle(&range, leaf);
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

/// Where to cut `range`, which is longer than `leaf`, in two: about in the
/// middle, and a multiple of `leaf` from its start, so that no piece but the
/// last ends up shorter than `leaf`.
fn middle(range: &Range<usize>, leaf: usize) -> usize {
    range.start + range.len().div_ceil(leaf) / 2 * leaf
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.registry.terminate();
        if self.current_thread_index().is_some() {
            // A task had the last handle. This thread would wait for itself,
            // or for one that waits for it, so let them all go: they still
            // finish the tasks that are left.
            return;
        }
        for worker in self.workers.drain(..).chain(self.registry.stand_in()) {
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
