// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Work stealing for nested parallel calls.
//!
//! Every participant owns a bounded [`JobDeque`] of pointers to jobs that
//! live on the stacks of in-progress `join` calls. A participant that has
//! finished its share of a round keeps stealing from the others until every
//! participant has finished, so recursive `join` trees, and the nested
//! loops built on them, spread across all threads. Nothing here allocates
//! after the pool is built.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

use core::ops::Range;

use super::stack_job::{JobHeader, StackJob};
use crate::sched::{JobDeque, Steal};
use crate::stats::{IdleTimer, Stats};
use crate::sync::{Arrivals, CachePadded, EpochSignal, Groups, SpinPolicy};

/// Deque capacity per participant. Each pending entry is one level of
/// `join` nesting on that thread, so this is far more than real recursion
/// depths need; a full deque only makes a `join` run sequentially.
const DEQUE_CAPACITY: usize = 1024;

thread_local! {
    static RNG: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    /// Stolen jobs running on this thread: each has an owner blocked in
    /// `join` until it returns.
    static STOLEN_RUNNING: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Stolen jobs that are running on this thread, nested in one another.
/// Each one's owner waits for it, so code running here must not block on
/// anything those owners have yet to do.
pub(crate) fn stolen_jobs_running() -> usize {
    STOLEN_RUNNING.get()
}

/// `range` cut off at `count`.
fn clip(range: Range<usize>, count: usize) -> Range<usize> {
    range.start.min(count)..range.end.min(count)
}

/// A per-thread xorshift generator, seeded from the thread's stack address.
fn next_random() -> usize {
    RNG.with(|state| {
        let mut x = state.get();
        if x == 0 {
            x = (&raw const x as u64) | 1;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state.set(x);
        // Only the low bits are used, as a starting offset.
        #[allow(clippy::cast_possible_truncation)]
        let value = x as usize;
        value
    })
}

pub(crate) struct Stealing {
    deques: Box<[CachePadded<JobDeque<JobHeader>>]>,
    /// Participants that finished their share of the current round.
    finished: Arrivals,
    /// Participants on the same NUMA node, which thieves try first.
    nodes: Groups,
    /// Participants taking part in the current round: `0..active`.
    active: AtomicUsize,
    /// Wakes idle participants when work is pushed or the round completes.
    activity: EpochSignal,
}

impl Stealing {
    /// `nodes` groups participants by NUMA node.
    pub(crate) fn new(nodes: Groups) -> Self {
        let participants = nodes.participants();
        Self {
            deques: (0..participants)
                .map(|_| CachePadded::new(JobDeque::with_capacity(DEQUE_CAPACITY)))
                .collect(),
            finished: Arrivals::new(nodes.clone()),
            nodes,
            active: AtomicUsize::new(participants),
            activity: EpochSignal::default(),
        }
    }

    /// Participants taking part in the current round.
    fn participants(&self) -> usize {
        // Relaxed: set before the round is published by the epoch signal.
        self.active.load(Ordering::Relaxed)
    }

    /// Prepares for a round with participants `0..active`. Must not race
    /// with `finish_and_help`.
    pub(crate) fn reset_round(&self, active: usize) {
        self.finished.reset(0..active);
        self.active.store(active, Ordering::Relaxed);
    }

    /// Whether participant `me` has offered jobs that nobody has taken yet.
    /// A cheap sign that the other threads are busy, used by nested loops
    /// to decide whether splitting further is worth it.
    pub(crate) fn has_unstolen_jobs(&self, me: usize) -> bool {
        self.deques[me].has_entries()
    }

    fn all_finished(&self) -> bool {
        self.finished.all_arrived()
    }

    fn work_available(&self, me: usize) -> bool {
        self.others(me)
            .any(|victim| self.deques[victim].has_entries())
    }

    /// Participant indices other than `me`: first those on `me`'s NUMA
    /// node, then the rest, each part starting at a pseudo-random index so
    /// that thieves spread out instead of all hitting one victim.
    fn others(&self, me: usize) -> impl Iterator<Item = usize> {
        let count = self.participants();
        let near = clip(self.nodes.peers(me), count);
        let random = next_random();
        let rotate = move |range: Range<usize>| {
            let len = range.len();
            let start = if len > 1 { random % len } else { 0 };
            (0..len).map(move |offset| range.start + (start + offset) % len)
        };
        let far_before = 0..near.start;
        let far_after = near.end..count;
        rotate(near)
            .filter(move |&victim| victim != me)
            .chain(rotate(far_after).chain(rotate(far_before)))
    }

    /// Tries to take one job from another participant.
    fn steal(&self, me: usize) -> Option<*const JobHeader> {
        loop {
            let mut contended = false;
            for victim in self.others(me) {
                match self.deques[victim].steal() {
                    Steal::Success(job) => return Some(job),
                    Steal::Retry => contended = true,
                    Steal::Empty => {}
                }
            }
            if !contended {
                return None;
            }
        }
    }

    /// Steals and runs one job. Returns `false` if there was none.
    fn run_one_stolen(&self, me: usize, stats: &Stats) -> bool {
        match self.steal(me) {
            Some(job) => {
                stats.of(me).job_steal();
                STOLEN_RUNNING.set(STOLEN_RUNNING.get() + 1);
                // SAFETY: a deque entry points to a live, unexecuted
                // `StackJob` whose owner is blocked in `join` until the job
                // is done or popped back, and the successful steal makes us
                // its only executor. Never unwinds: stolen jobs catch their
                // own panics.
                unsafe { JobHeader::execute(job) };
                STOLEN_RUNNING.set(STOLEN_RUNNING.get() - 1);
                // The job's owner may be asleep waiting for it.
                self.activity.notify_sleepers();
                true
            }
            None => false,
        }
    }

    /// Called by each participant once its share of the round is done.
    /// Helps run other participants' nested jobs until every participant
    /// has finished, so no stolen job can still be running afterwards.
    pub(crate) fn finish_and_help(&self, me: usize, spin: SpinPolicy, stats: &Stats) {
        self.finished.arrive(me);
        // Helpers sleeping on `all_finished` re-check it after this wake-up.
        // Costs one atomic load when nobody sleeps, the common case. Every
        // arrival notifies, not just the last: a helper woken early is
        // spinning again by the time the last one arrives, which keeps a
        // futex wake-up off the end of the round when some participant ran
        // late (measured: 120 µs instead of 2 µs per round at 12 threads).
        self.activity.notify_sleepers();
        loop {
            if self.run_one_stolen(me, stats) {
                continue;
            }
            if self.all_finished() {
                return;
            }
            let idle = IdleTimer::start();
            let ready = || self.all_finished() || self.work_available(me);
            if !spin.spin_until(ready) {
                self.activity.wait_unless(ready);
            }
            stats.of(me).idle(idle);
        }
    }

    /// Runs `a` and `b` as participant `me`, offering `b` to idle threads.
    pub(crate) fn join<A, B, RA, RB>(
        &self,
        me: usize,
        spin: SpinPolicy,
        stats: &Stats,
        a: A,
        b: B,
    ) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        let job_b = StackJob::new(b);
        let deque = &self.deques[me];
        if !deque.push(job_b.header()) {
            // Deque full: no parallelism left to gain at this depth.
            return (a(), job_b.run_inline());
        }
        self.activity.notify_sleepers();

        // `job_b` may be running on another thread from here on, so this
        // frame must not unwind before it is popped back or done.
        let result_a = panic::catch_unwind(AssertUnwindSafe(a));

        let job_b_stolen = match deque.pop() {
            Some(job) => {
                // Every push made while `a` ran was popped (or waited for) by
                // the nested `join` that made it, so the top is `job_b`.
                assert!(
                    core::ptr::eq(job, job_b.header()),
                    "join deque out of order"
                );
                false
            }
            None => true,
        };
        if job_b_stolen {
            self.wait_until_done(me, &job_b, spin, stats);
        }

        let result_a = match result_a {
            Ok(value) => value,
            // `job_b` is no longer shared (popped or finished): safe to unwind.
            Err(payload) => panic::resume_unwind(payload),
        };
        let result_b = if job_b_stolen {
            job_b.into_result()
        } else {
            job_b.run_inline()
        };
        (result_a, result_b)
    }

    /// Runs other jobs until the thief of `job` has finished it.
    fn wait_until_done<F, R>(
        &self,
        me: usize,
        job: &StackJob<F, R>,
        spin: SpinPolicy,
        stats: &Stats,
    ) where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        while !job.is_done() {
            if self.run_one_stolen(me, stats) {
                continue;
            }
            let idle = IdleTimer::start();
            let ready = || job.is_done() || self.work_available(me);
            if !spin.spin_until(ready) {
                // The thief notifies after finishing any stolen job.
                self.activity.wait_unless(ready);
            }
            stats.of(me).idle(idle);
        }
    }
}
