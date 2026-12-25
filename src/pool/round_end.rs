// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The end of a round: helping others until every participant has finished.

use std::time::{Duration, Instant};

use super::attendance::Place;
use super::registry::Registry;
use super::stealing;
use crate::stats::IdleTimer;
use crate::sync::SpinPolicy;

/// Upper bound on the extra spinning of a submitter waiting for the end of
/// a round; see [`Registry::finish_as_submitter`]. None under loom, which
/// cannot replay executions that depend on the clock.
const MAX_SUBMITTER_SPIN: Duration = if cfg!(all(test, loom)) {
    Duration::ZERO
} else {
    Duration::from_millis(1)
};

/// What a participant must do once every participant has finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Finish {
    /// Count down the round's latch.
    Done,
    /// This participant finished last: count down, then wake the sleepers
    /// (the submitter may do that at its next round instead).
    Last,
    /// The submitter already counted this worker out, of every round up to
    /// the given one, while it slept or helped a guest: do nothing more.
    CountedOut(u32),
}

/// Each participant calls one of these once its share of the round is done.
/// They help run other participants' nested jobs until every participant has
/// finished, so no stolen job of the round can still be running afterwards.
impl Registry {
    /// Runs a scope task left on participant `me`'s own deque, or else a job
    /// of another participant. Returns `false` if there was none.
    fn run_one(&self, me: usize) -> bool {
        // Once its share is done, only tasks are left on its deque. Looking
        // first is cheaper than a `pop`, and nearly always enough.
        let own = self.stealing.deque(me);
        if own.has_entries()
            && let Some(task) = own.pop()
        {
            // SAFETY: a task just popped is live (its scope waits for it)
            // and ours alone to run.
            unsafe { stealing::run_stolen(task) };
            return true;
        }
        self.stealing.run_one_stolen(me, &self.stats)
    }

    pub(super) fn finish_as_worker(&self, me: usize, round: u32) -> Finish {
        if self.arrive(me) {
            return Finish::Last;
        }
        loop {
            if self.run_one(me) {
                continue;
            }
            if self.stealing.all_finished() {
                return Finish::Done;
            }
            if self.guests.want_help() {
                match self.help_guest(me, Place::Inside(round)) {
                    Place::Inside(_) => continue,
                    Place::Between(last) => return Finish::CountedOut(last),
                }
            }
            let idle = IdleTimer::start();
            let mut counted_out = false;
            let work_available = || self.stealing.work_available(me) || self.guests.want_help();
            if !self
                .spin
                .spin_until(|| self.stealing.all_finished() || work_available())
            {
                self.attendance.fall_asleep(me);
                // Once counted out, never sleep here again: the next round
                // may already have begun, and nothing would wake this worker
                // for it. (Checked after `all_finished`, which orders it; see
                // `Attendance::begin_round`.)
                self.stealing.sleep(true, || {
                    self.stealing.all_finished()
                        || !self.attendance.is_asleep(me)
                        || work_available()
                });
                counted_out = !self.attendance.wake_up(me);
            }
            self.stats.of(me).idle(idle);
            if counted_out {
                return Finish::CountedOut(round);
            }
        }
    }

    /// `started` is when the submitter began the round. Once its own share
    /// is done, the submitter is blocked until the round ends, so before it
    /// sleeps it spins on for a quarter of the time the round has taken so
    /// far (at most [`MAX_SUBMITTER_SPIN`]): the other shares of an even
    /// round end soon after its own, and the kernel would take 50 to 100 µs
    /// to wake it on a VM. The extra CPU is bounded by a quarter of the
    /// submitter's own share.
    ///
    /// It never helps guests, which would delay its own call.
    pub(super) fn finish_as_submitter(&self, started: Instant) -> Finish {
        if self.arrive(0) {
            return Finish::Last;
        }
        loop {
            if self.run_one(0) {
                continue;
            }
            if self.stealing.all_finished() {
                return Finish::Done;
            }
            let idle = IdleTimer::start();
            let ready = || self.stealing.all_finished() || self.stealing.work_available(0);
            if !self.spin.spin_until(ready) {
                let patient = SpinPolicy {
                    spin: (started.elapsed() / 4).min(MAX_SUBMITTER_SPIN),
                    yields: 0,
                };
                if !patient.spin_until(ready) {
                    self.stealing.sleep(false, ready);
                }
            }
            self.stats.of(0).idle(idle);
        }
    }

    /// Records that participant `me` finished its share. Returns `true` for
    /// the last one: no job is left to steal then. Waking the sleepers (a
    /// futex call, tens of µs on a VM) waits until that thread has counted
    /// down, so the submitter does not wait for it.
    fn arrive(&self, me: usize) -> bool {
        if self.stealing.arrive(me) {
            return true;
        }
        // Helpers sleeping on `all_finished` re-check it after this wake-up.
        // Costs one atomic load when nobody sleeps, the common case. Every
        // arrival notifies, not just the last: a helper woken early is
        // spinning again by the time the last one arrives, which keeps a
        // futex wake-up off the end of the round when some participant ran
        // late (measured: 120 µs instead of 2 µs per round at 12 threads).
        self.stealing.wake_sleepers();
        false
    }
}
