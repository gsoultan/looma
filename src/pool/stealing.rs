// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Work stealing for nested `join` calls.
//!
//! Every participant owns a bounded [`JobDeque`] of pointers to jobs that
//! live on the stacks of in-progress `join` calls. A participant that has
//! finished its share of a round keeps stealing from the others until every
//! participant has finished, so recursive `join` trees spread across all
//! threads. Nothing here allocates after the pool is built.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::stack_job::{JobHeader, StackJob};
use crate::sched::{JobDeque, Steal};
use crate::stats::{IdleTimer, Stats};
use crate::sync::{CachePadded, EpochSignal, SpinPolicy};

/// Deque capacity per participant. Each pending entry is one level of
/// `join` nesting on that thread, so this is far more than real recursion
/// depths need; a full deque only makes a `join` run sequentially.
const DEQUE_CAPACITY: usize = 1024;

thread_local! {
    static RNG: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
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
    finished: CachePadded<AtomicUsize>,
    /// Participants taking part in the current round: `0..active`.
    active: AtomicUsize,
    /// Whether the current round has used (or is expected to use) nested
    /// joins. While it is `false`, finished participants skip the helping
    /// phase entirely, so plain loops pay almost nothing for stealing.
    nested: AtomicBool,
    /// Wakes idle participants when work is pushed or the round completes.
    activity: EpochSignal,
}

impl Stealing {
    pub(crate) fn new(participants: usize) -> Self {
        Self {
            deques: (0..participants)
                .map(|_| CachePadded::new(JobDeque::with_capacity(DEQUE_CAPACITY)))
                .collect(),
            finished: CachePadded::new(AtomicUsize::new(0)),
            active: AtomicUsize::new(participants),
            nested: AtomicBool::new(false),
            activity: EpochSignal::default(),
        }
    }

    /// Participants taking part in the current round.
    fn participants(&self) -> usize {
        // Relaxed: set before the round is published by the epoch signal.
        self.active.load(Ordering::Relaxed)
    }

    /// Prepares for a round with participants `0..active`. Must not race
    /// with `finish_and_help`. `expect_nested` should be `true` when the
    /// round is itself a `join`, so that idle participants stay to help.
    pub(crate) fn reset_round(&self, active: usize, expect_nested: bool) {
        self.finished.store(0, Ordering::Relaxed);
        self.active.store(active, Ordering::Relaxed);
        self.nested.store(expect_nested, Ordering::Relaxed);
    }

    fn all_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire) == self.participants()
    }

    fn work_available(&self, me: usize) -> bool {
        self.others(me)
            .any(|victim| self.deques[victim].has_entries())
    }

    /// Participant indices other than `me`, starting at a pseudo-random
    /// one so that thieves spread out instead of all hitting one victim.
    fn others(&self, me: usize) -> impl Iterator<Item = usize> {
        let count = self.participants();
        let start = if count > 2 {
            next_random() % (count - 1)
        } else {
            0
        };
        (0..count - 1).map(move |offset| (me + 1 + (start + offset) % (count - 1)) % count)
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
                // SAFETY: a deque entry points to a live, unexecuted
                // `StackJob` whose owner is blocked in `join` until the job
                // is done or popped back, and the successful steal makes us
                // its only executor.
                unsafe { JobHeader::execute(job) };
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
        self.finished.fetch_add(1, Ordering::SeqCst);
        // SeqCst orders this load against the store in `join`: a helper can
        // only exist after that store, hence after this load and after the
        // increment above, which it re-checks before sleeping. So skipping
        // the notification below cannot strand a sleeping helper.
        if !self.nested.load(Ordering::SeqCst) {
            // No nested jobs exist. A participant that pushes one later just
            // runs it itself if nobody is left to steal it.
            return;
        }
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
        if !self.nested.load(Ordering::Relaxed) {
            self.nested.store(true, Ordering::SeqCst);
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
