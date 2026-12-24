// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Where each worker is: in the current round, asleep in it, or away
//! helping a guest (see [`Guests`](super::guests::Guests)).
//!
//! The submitter of a round must know when no worker uses the round any
//! more, but it should not wait for a worker that has nothing to do with it:
//! one that fell asleep after it ran out of work, or one that went to help
//! another caller. So each worker announces both in its own state word, and
//! the submitter can count such a worker out of the round with one CAS. The
//! worker finds out when it comes back.

use crate::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence, seq_cst_fence_for_loom};
use crate::sync::{CachePadded, Groups};

/// In the round it saw last, or waiting for the next one. It will count
/// itself out of that round, and will notice and join the next.
const PRESENT: u32 = 0;
/// Asleep in a round, waiting for work or for the end of the round.
const ASLEEP: u32 = 1;
/// Counted out by the submitter while asleep: the round is over for it.
const RELEASED: u32 = 2;
/// Running a guest's job, and still to be counted out of the round in the
/// word, in which it has finished its share.
const AWAY: u32 = 3;
/// Running a guest's job, and counted out (by itself or by the submitter)
/// of every round up to the one in the word.
const EXCUSED: u32 = 4;

/// A state word: what the worker does, and the round number that `AWAY`
/// and `EXCUSED` come with. One word, so that a single CAS settles whether the
/// submitter counts a worker out of a round or the worker is back in time.
fn word(state: u32, round: u32) -> u64 {
    u64::from(state) | (u64::from(round) << 32)
}

fn unpack(word: u64) -> (u32, u32) {
    // Truncation is the point: the two halves are the two fields.
    #[allow(clippy::cast_possible_truncation)]
    let fields = (word as u32, (word >> 32) as u32);
    fields
}

pub(crate) struct Attendance {
    /// Per participant; index 0, the submitter, is unused.
    states: Box<[CachePadded<AtomicU64>]>,
    /// Workers that are away, so that rounds without guests check one word.
    away: CachePadded<AtomicU32>,
}

impl Attendance {
    pub(crate) fn new(nodes: &Groups) -> Self {
        Self {
            states: (0..nodes.participants())
                .map(|_| CachePadded::new(AtomicU64::new(word(PRESENT, 0))))
                .collect(),
            away: CachePadded::new(AtomicU32::new(0)),
        }
    }
}

/// Called by worker `index` about itself.
impl Attendance {
    /// Announces that the worker is about to sleep in the current round.
    /// The caller must check that the round is still running after a
    /// `SeqCst` fence, and call [`wake_up`](Self::wake_up) afterwards.
    pub(crate) fn fall_asleep(&self, index: usize) {
        // Release: publishes this worker's part of the round to a submitter
        // that counts it out.
        self.states[index].store(word(ASLEEP, 0), Ordering::Release);
    }

    /// Whether the worker is still in the round it fell asleep in.
    pub(crate) fn is_asleep(&self, index: usize) -> bool {
        self.states[index].load(Ordering::Relaxed) == word(ASLEEP, 0)
    }

    /// Ends [`fall_asleep`](Self::fall_asleep). Returns `false` if the
    /// submitter counted the worker out of the round meanwhile.
    pub(crate) fn wake_up(&self, index: usize) -> bool {
        // Acquire: pairs with the store that reset the state for the next
        // round, when that is what fails this.
        self.states[index]
            .compare_exchange(
                word(ASLEEP, 0),
                word(PRESENT, 0),
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    /// Announces that the worker is about to run a guest's job. The caller
    /// must then check that no new round has begun and that it is not needed
    /// in the current one, and call [`come_back`](Self::come_back)
    /// afterwards in any case.
    pub(crate) fn leave(&self, index: usize, from: Place) {
        let state = match from {
            Place::Inside(round) => word(AWAY, round),
            Place::Between(round) => word(EXCUSED, round),
        };
        // Release: as in `fall_asleep`.
        self.states[index].store(state, Ordering::Release);
        // Dekker-style with `excuse_absent` (this update, then a `SeqCst`
        // load of the round signal) and with `release_idle` (the fence,
        // then a load of the arrivals): either the submitter sees the
        // worker away, or the worker sees what the submitter did.
        self.away.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    /// Ends [`leave`](Self::leave) and returns where the worker is now:
    /// where it left from, or after a later round if it was counted out.
    pub(crate) fn come_back(&self, index: usize) -> Place {
        let (state, round) = unpack(self.states[index].swap(word(PRESENT, 0), Ordering::AcqRel));
        self.away.fetch_sub(1, Ordering::Release);
        if state == AWAY {
            Place::Inside(round)
        } else {
            debug_assert_eq!(state, EXCUSED);
            Place::Between(round)
        }
    }
}

/// Where a worker is when it leaves to help a guest, or comes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    /// In this round, having finished its share.
    Inside(u32),
    /// Done with every round up to this one.
    Between(u32),
}

/// Called by the submitter, under the submit lock.
impl Attendance {
    /// Prepares for a new round. The caller then resets the round's arrivals.
    pub(crate) fn begin_round(&self) {
        for state in &self.states[1..] {
            // Checking first spares the locked instruction (and the cache
            // line) in the common case. A CAS, because a released worker
            // that is already awake may be leaving to help a guest.
            if state.load(Ordering::Relaxed) == word(RELEASED, 0) {
                // On failure the worker left, and is handled as such.
                let _ = state.compare_exchange(
                    word(RELEASED, 0),
                    word(PRESENT, 0),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        }
        // A worker released from the previous round that sees the arrivals
        // reset after this (unfinished again) must also see these stores,
        // or it could fall asleep in a round it no longer belongs to: it
        // loads the arrivals with `Acquire` before it checks `is_asleep`.
        fence(Ordering::Release);
    }

    /// Counts every worker from `first` on that is away, and has not joined
    /// `round`, out of that round through `excused`. Such a worker did
    /// nothing in the round and never will.
    ///
    /// Call it after the round was announced with
    /// [`EpochSignal::advance`](crate::sync::EpochSignal::advance). A worker
    /// it does not find away has seen the round, or will before it runs a
    /// guest's job.
    pub(crate) fn excuse_absent(&self, first: usize, round: u32, mut excused: impl FnMut(usize)) {
        seq_cst_fence_for_loom();
        if self.away.load(Ordering::SeqCst) == 0 {
            return;
        }
        for (index, state) in self.states.iter().enumerate().skip(first) {
            let mut current = state.load(Ordering::Relaxed);
            loop {
                // `AWAY` is always from this round here.
                let (what, done) = unpack(current);
                if what != EXCUSED || done == round {
                    break;
                }
                match state.compare_exchange(
                    current,
                    word(EXCUSED, round),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        excused(index);
                        break;
                    }
                    Err(actual) => current = actual,
                }
            }
        }
    }

    /// Called once every participant has finished its share of `round`.
    /// Counts each worker that is asleep in the round, or away since it
    /// finished its share, out of it through `count_down`, so that the
    /// submitter need not wait for it. For a sleeper that saves the wait for
    /// the kernel to wake it: on a VM that takes 50 to 100 µs, which a call
    /// would otherwise pay whenever some thread ran out of work early (for
    /// example, the two threads left idle by a `join`). A worker counted out
    /// touches nothing of the round afterwards.
    pub(crate) fn release_idle(&self, round: u32, mut count_down: impl FnMut(usize)) {
        // Dekker-style with a worker going to sleep or away: it stores its
        // state, then, after a `SeqCst` fence, checks whether every
        // participant has finished. Every participant has, so either that
        // worker sees it and stays, or this pass sees the state and counts
        // the worker out. Without this fence the loads below could see an
        // old `PRESENT`, and when the submitter finished last (it does not
        // wake sleepers itself) a sleeping worker would sleep forever.
        fence(Ordering::SeqCst);
        for (index, state) in self.states.iter().enumerate().skip(1) {
            // The plain load first keeps the common case (nobody asleep)
            // free of locked instructions.
            let current = state.load(Ordering::Relaxed);
            let next = if current == word(ASLEEP, 0) {
                word(RELEASED, 0)
            } else if current == word(AWAY, round) {
                word(EXCUSED, round)
            } else {
                continue;
            };
            // Acquire: everything the worker did in the round happened
            // before it announced this state. If the CAS fails, the worker
            // is back and counts itself out.
            if state
                .compare_exchange(current, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                count_down(index);
            }
        }
    }
}
