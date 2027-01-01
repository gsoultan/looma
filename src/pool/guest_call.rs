// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Running a guest's call (see [`Guests`](super::guests::Guests)): the
//! caller's side, and the side of the workers that help it.

use super::attendance::Place;
use super::context::NestedGuard;
use super::registry::Registry;
use super::stack_job::JobHeader;
use super::stealing::{self, Member};
use super::task_scope;
use crate::sched::JobDeque;
use crate::stats::Counters;
use crate::sync::atomic::{Ordering, fence};

/// A call that runs beside another caller's round. Its thread is a member of
/// the party until this is dropped.
pub(crate) struct Guest<'r> {
    registry: &'r Registry,
    lane: usize,
}

impl Registry {
    /// Starts a call while another caller has the pool. At most `active`
    /// threads run it, including the caller. Returns `None` if there are too
    /// many guests.
    pub(crate) fn guest(&self, active: usize) -> Option<Guest<'_>> {
        debug_assert!(active > 1);
        let lane = self.guests.enter(active - 1)?;
        Some(Guest {
            registry: self,
            lane,
        })
    }

    /// Runs one job of some guest on worker `index`, or if there is none the
    /// tasks that wait in the queue, until the pool needs the worker. `from`
    /// is where the worker is; returns where it is afterwards.
    pub(super) fn help_guest(&self, index: usize, from: Place) -> Place {
        self.attendance.leave(index, from);
        // The epoch first: a submitter that did not see this worker away has
        // advanced it, and then the new round is visible as well.
        self.signal.epoch();
        // Also when leaving from inside a round: the submitter may have
        // counted this worker out of that one and begun the next already.
        let needed = || match from {
            Place::Inside(round) => self.round() != round || self.stealing.all_finished(),
            Place::Between(round) => self.round() != round,
        };
        if !needed() {
            let helped = self.guests.help(index, |job| {
                self.pass_on_tasks();
                // Inside the job this thread is a member of the party.
                let _nested = NestedGuard::enter(self, self.participants() + index);
                self.stats.of(index).job_steal();
                // SAFETY: `job` was just stolen, see `run_guest_job`.
                unsafe { self.run_guest_job(job) };
                // Scope tasks that the job spawned and did not wait for.
                // They must not stay on this lane when the worker leaves.
                while let Some(task) = self.guests.deque(index).pop() {
                    if needed() {
                        // SAFETY: only tasks are left on the lane once the
                        // job is over; this one was just popped and has not
                        // run.
                        unsafe { task_scope::hand_back(task) };
                    } else {
                        // SAFETY: as above, so it is live and ours alone.
                        unsafe { stealing::run_stolen(task) };
                    }
                }
            });
            if !helped {
                self.run_tasks(index, needed);
            }
        }
        self.attendance.come_back(index)
    }

    /// # Safety
    ///
    /// `job` must have been stolen by this thread from a lane of
    /// [`Guests`](super::guests::Guests) and not have been run. Such a job
    /// is live: its owner is blocked in `join` until it is done.
    unsafe fn run_guest_job(&self, job: *const JobHeader) {
        // SAFETY: per the caller's contract, and the job has not run yet.
        let party = unsafe { JobHeader::party(job) };
        // SAFETY: per the caller's contract.
        unsafe { stealing::run_stolen(job) };
        // The job's owner may be asleep waiting for it.
        self.guests.activity(party).notify_sleepers();
    }
}

impl Guest<'_> {
    /// Runs `call` with this thread's index, so that parallel calls made
    /// inside it are nested ones that idle workers can help with.
    pub(crate) fn run<R>(&self, call: impl FnOnce(usize) -> R) -> R {
        let index = self.registry.participants() + self.lane;
        let _nested = NestedGuard::enter(self.registry, index);
        self.registry.counters(index).round();
        call(index)
    }
}

impl Drop for Guest<'_> {
    fn drop(&mut self) {
        self.registry.guests.leave(self.lane);
    }
}

/// The thread on `lane` as a member of the party it is in.
pub(super) struct GuestMember<'r> {
    registry: &'r Registry,
    lane: usize,
    party: usize,
}

impl<'r> GuestMember<'r> {
    pub(super) fn new(registry: &'r Registry, lane: usize) -> Self {
        Self {
            registry,
            lane,
            party: registry.guests.party_of(lane),
        }
    }
}

impl Member for GuestMember<'_> {
    fn deque(&self) -> &JobDeque<JobHeader> {
        self.registry.guests.deque(self.lane)
    }

    fn party(&self) -> usize {
        self.party
    }

    fn announce_job(&self) {
        let registry = self.registry;
        // Pairs with the fence before any thread sleeps: it sees the job, or
        // the loads below see it.
        fence(Ordering::SeqCst);
        registry
            .guests
            .activity(self.party)
            .notify_sleepers_after_fence();
        if registry.guests.has_room(self.party) {
            registry.signal.notify_sleepers_after_fence();
            registry.stealing.wake_idle();
        }
    }

    fn run_one_stolen(&self) -> bool {
        let Some(job) = self.registry.guests.steal(self.party, self.lane) else {
            return false;
        };
        self.counters().job_steal();
        // SAFETY: `job` was just stolen, see `run_guest_job`.
        unsafe { self.registry.run_guest_job(job) };
        true
    }

    fn work_available(&self) -> bool {
        self.registry.guests.has_jobs(self.party)
    }

    fn sleep(&self, ready: impl FnOnce() -> bool) {
        self.registry.guests.activity(self.party).wait_unless(ready);
    }

    fn counters(&self) -> &Counters {
        self.registry
            .counters(self.registry.participants() + self.lane)
    }
}
