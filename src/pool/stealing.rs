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
//!
//! The tasks of a scope (see [`TaskScope`](super::task_scope::TaskScope))
//! are on the same deques. Unlike a job of `join`, which its own thread takes
//! back before `join` returns, a task may stay on the deque of the thread
//! that spawned it when that thread moves on. So a thread must run the tasks
//! on its deque ([`JobDeque::pop_since`]) before it looks for other work.

use std::panic::{self, AssertUnwindSafe};

use core::ops::Range;

use super::stack_job::{JobHeader, ROUND, StackJob};
use crate::sched::{JobDeque, Steal};
use crate::stats::{Counters, IdleTimer, Stats};
use crate::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use crate::sync::{Arrivals, CachePadded, EpochSignal, Groups, SpinPolicy};

/// Deque capacity per participant. Each pending entry is one level of
/// `join` nesting on that thread, so this is far more than real recursion
/// depths need; a full deque only makes a `join` run sequentially.
const DEQUE_CAPACITY: usize = if cfg!(all(test, loom)) { 2 } else { 1024 };

thread_local! {
    static RNG: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
    /// Stolen jobs and scope tasks running on this thread: each has an owner
    /// blocked in `join` or `scope` until it returns.
    static STOLEN_RUNNING: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Stolen jobs and scope tasks that are running on this thread, nested in one another.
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
    if cfg!(all(test, loom)) {
        // loom replays executions, so they must not depend on addresses.
        return 0;
    }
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
    /// Workers asleep on `activity` that would also run a guest's job.
    idle_sleepers: CachePadded<AtomicU32>,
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
            idle_sleepers: CachePadded::new(AtomicU32::new(0)),
        }
    }

    /// Participants taking part in the current round.
    fn participants(&self) -> usize {
        // Relaxed: set before the round is published by the epoch signal.
        self.active.load(Ordering::Relaxed)
    }

    /// Prepares for a round with participants `0..active`. Must not race
    /// with participants of the previous round.
    pub(crate) fn reset_round(&self, active: usize) {
        self.finished.reset(0..active);
        self.active.store(active, Ordering::Relaxed);
    }

    /// Records that participant `me` has finished its share of the round.
    /// Returns `true` if it was the last one.
    pub(crate) fn arrive(&self, me: usize) -> bool {
        self.finished.arrive(me)
    }

    pub(crate) fn deque(&self, me: usize) -> &JobDeque<JobHeader> {
        &self.deques[me]
    }

    pub(crate) fn all_finished(&self) -> bool {
        self.finished.all_arrived()
    }

    pub(crate) fn work_available(&self, me: usize) -> bool {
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
    pub(crate) fn run_one_stolen(&self, me: usize, stats: &Stats) -> bool {
        match self.steal(me) {
            Some(job) => {
                stats.of(me).job_steal();
                // SAFETY: a deque entry points to a live, unexecuted job
                // whose owner is blocked in `join` or `scope` until it is
                // done or popped back, and the successful steal makes us its
                // only executor.
                unsafe { run_stolen(job) };
                // The job's owner may be asleep waiting for it.
                self.activity.notify_sleepers();
                true
            }
            None => false,
        }
    }

    /// Sleeps until a job is pushed, the round completes or `ready()` holds.
    /// May return early. With `takes_guests`, `ready` includes guests' jobs.
    pub(crate) fn sleep(&self, takes_guests: bool, ready: impl FnOnce() -> bool) {
        // Counted before the fence in `wait_unless`; see `wake_idle`.
        if takes_guests {
            self.idle_sleepers.fetch_add(1, Ordering::Relaxed);
        }
        self.activity.wait_unless(ready);
        if takes_guests {
            self.idle_sleepers.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Wakes the workers asleep in the round if any of them has nothing
    /// better to do than a guest's job. The caller has offered one and then
    /// issued a `SeqCst` fence, so either this sees such a worker, or that
    /// worker sees the job before it sleeps.
    pub(crate) fn wake_idle(&self) {
        if self.idle_sleepers.load(Ordering::Relaxed) != 0 {
            self.activity.notify_sleepers_after_fence();
        }
    }

    /// Wakes every participant asleep in this module.
    pub(crate) fn wake_sleepers(&self) {
        self.activity.notify_sleepers();
    }
}

/// Runs a stolen job or a scope task. Never unwinds: both catch their
/// own panics.
///
/// # Safety
///
/// As for [`JobHeader::execute`].
pub(crate) unsafe fn run_stolen(job: *const JobHeader) {
    STOLEN_RUNNING.set(STOLEN_RUNNING.get() + 1);
    // SAFETY: forwarded to the caller.
    unsafe { JobHeader::execute(job) };
    STOLEN_RUNNING.set(STOLEN_RUNNING.get() - 1);
}

/// A thread that takes part in a round or in a guest's call, as seen by
/// [`join`]: where it offers jobs and whom it helps while it waits.
pub(crate) trait Member {
    /// This thread's own deque.
    fn deque(&self) -> &JobDeque<JobHeader>;
    /// What to put in the header of its jobs.
    fn party(&self) -> usize;
    /// Tells threads that may be asleep about a job just pushed.
    fn announce_job(&self);
    /// Steals and runs one job. Returns `false` if there was none.
    fn run_one_stolen(&self) -> bool;
    /// Whether [`run_one_stolen`](Self::run_one_stolen) may find a job.
    fn work_available(&self) -> bool;
    /// Sleeps until a job is pushed or finished, unless `ready()`.
    fn sleep(&self, ready: impl FnOnce() -> bool);
    fn counters(&self) -> &Counters;
}

/// Participant `me` of the current round.
pub(crate) struct RoundMember<'a> {
    pub(crate) stealing: &'a Stealing,
    pub(crate) me: usize,
    pub(crate) stats: &'a Stats,
}

impl Member for RoundMember<'_> {
    fn deque(&self) -> &JobDeque<JobHeader> {
        &self.stealing.deques[self.me]
    }

    fn party(&self) -> usize {
        ROUND
    }

    fn announce_job(&self) {
        self.stealing.wake_sleepers();
    }

    fn run_one_stolen(&self) -> bool {
        self.stealing.run_one_stolen(self.me, self.stats)
    }

    fn work_available(&self) -> bool {
        self.stealing.work_available(self.me)
    }

    fn sleep(&self, ready: impl FnOnce() -> bool) {
        self.stealing.sleep(false, ready);
    }

    fn counters(&self) -> &Counters {
        self.stats.of(self.me)
    }
}

/// Runs `a` and `b` as `member`, offering `b` to idle threads.
pub(crate) fn join<A, B, RA, RB>(member: &impl Member, spin: SpinPolicy, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    let job_b = StackJob::new(b, member.party());
    let deque = member.deque();
    if !deque.push(job_b.header()) {
        // Deque full: no parallelism left to gain at this depth.
        return (a(), job_b.run_inline());
    }
    member.announce_job();

    // `job_b` may be running on another thread from here on, so this
    // frame must not unwind before it is popped back or done.
    let result_a = panic::catch_unwind(AssertUnwindSafe(a));

    let job_b_stolen = loop {
        match deque.pop() {
            // Every job that a `join` inside `a` pushed was taken back by it,
            // so all that can be above `job_b` are tasks that `a` spawned on
            // a scope around this call.
            Some(job) if core::ptr::eq(job, job_b.header()) => break false,
            // SAFETY: a task just popped is live and ours alone to run.
            Some(task) => unsafe { run_stolen(task) },
            // Thieves take the oldest job first, so `job_b` went before any
            // job below it: it cannot be one of those that is popped above.
            None => break true,
        }
    };
    if job_b_stolen {
        // Runs other jobs until the thief of `job_b` has finished it.
        help_until(member, spin, deque.mark(), || job_b.is_done(), &NoMore);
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

/// Where a waiting thread can get tasks that are not on any deque yet.
pub(crate) trait Backlog {
    /// Moves some of them to this thread's deque. Returns `false` if there
    /// were none.
    fn refill(&self) -> bool;
    /// Whether [`refill`](Self::refill) may find a task.
    fn has_tasks(&self) -> bool;
}

/// No backlog.
struct NoMore;

impl Backlog for NoMore {
    fn refill(&self) -> bool {
        false
    }

    fn has_tasks(&self) -> bool {
        false
    }
}

/// Runs jobs until `done()`: first the tasks pushed on `member`'s own deque
/// since `mark`, then those of `backlog`, then other threads'. Whoever makes
/// `done()` true must then wake the threads that sleep on the member's side.
pub(crate) fn help_until(
    member: &impl Member,
    spin: SpinPolicy,
    mark: isize,
    done: impl Fn() -> bool,
    backlog: &impl Backlog,
) {
    while !done() {
        if let Some(task) = member.deque().pop_since(mark) {
            // SAFETY: what is above `mark` are tasks (a `join` takes its own
            // job back before it returns), and this one is ours alone.
            unsafe { run_stolen(task) };
            continue;
        }
        if backlog.refill() || member.run_one_stolen() {
            continue;
        }
        let idle = IdleTimer::start();
        let ready = || done() || backlog.has_tasks() || member.work_available();
        if !spin.spin_until(ready) {
            // A thief notifies after finishing any stolen job.
            member.sleep(ready);
        }
        member.counters().idle(idle);
    }
}
