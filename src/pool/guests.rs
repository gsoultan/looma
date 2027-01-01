// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Calls that arrive while the pool runs another caller's round.
//!
//! Such a caller does not get a round of its own. It becomes a *guest*: it
//! runs its call on its own thread as nested work, offering pieces on a
//! [`JobDeque`], and pool workers that have nothing to do in the current
//! round (or sit between two rounds) steal them. While a worker runs a
//! guest's job it is away from the pool's rounds, which do not wait for it
//! (see [`Attendance`](super::attendance::Attendance)).
//!
//! A guest's jobs and everything nested in them form the guest's *party*.
//! They live on deques of their own, separate from those of the round, so
//! nobody in a round ever runs a guest's job on the round's time, and a
//! thread waiting for a job of a party only ever helps that party.

use crate::sched::{JobDeque, Steal};
use crate::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use crate::sync::{CachePadded, EpochSignal};

use super::stack_job::JobHeader;

/// Pending nested joins per thread in a guest's call. Beyond it they run
/// sequentially.
const DEQUE_CAPACITY: usize = if cfg!(all(test, loom)) { 2 } else { 256 };

/// The fewest guests a pool can have at a time; a pool with more threads
/// takes two per thread. Calls beyond that run on their own thread alone.
const MIN_GUESTS: usize = if cfg!(all(test, loom)) { 1 } else { 16 };

/// [`Guests::serving`] of a worker that helps nobody.
const NOBODY: u32 = u32::MAX;

/// One guest's call.
struct Party {
    taken: AtomicBool,
    /// Workers in the party right now, and how many it may have, which is
    /// how a guest's thread budget is kept.
    helpers: AtomicU32,
    max_helpers: AtomicU32,
    /// Wakes members of the party that wait for a job.
    activity: EpochSignal,
}

/// All guests of a pool.
///
/// Every thread that can run a guest's jobs has a *lane*, its deque: lane
/// `i` belongs to worker `i` while it is in a party, and lane
/// `participants + p` to the guest of party `p`.
pub(crate) struct Guests {
    lanes: Box<[CachePadded<JobDeque<JobHeader>>]>,
    /// The party each worker is in.
    serving: Box<[CachePadded<AtomicU32>]>,
    /// First those that guests take, then one for every thread of the pool,
    /// for the tasks it runs (see [`Background`](super::background::Background)).
    parties: Box<[CachePadded<Party>]>,
    /// How many of them are for guests.
    unowned: usize,
    /// Parties in use, so that idle workers of a pool without guests check
    /// one word that nobody writes.
    present: CachePadded<AtomicU32>,
}

impl Guests {
    pub(crate) fn new(participants: usize) -> Self {
        // A pool without workers never has guests.
        let unowned = if participants > 1 && !cfg!(all(test, loom)) {
            MIN_GUESTS.max(2 * participants)
        } else {
            MIN_GUESTS * usize::from(participants > 1)
        };
        let parties = if participants > 1 {
            unowned + participants
        } else {
            0
        };
        let lanes = if parties > 0 {
            participants + parties
        } else {
            0
        };
        Self {
            lanes: (0..lanes)
                .map(|_| CachePadded::new(JobDeque::with_capacity(DEQUE_CAPACITY)))
                .collect(),
            serving: (0..participants)
                .map(|_| CachePadded::new(AtomicU32::new(NOBODY)))
                .collect(),
            parties: (0..parties)
                .map(|_| {
                    CachePadded::new(Party {
                        taken: AtomicBool::new(false),
                        helpers: AtomicU32::new(0),
                        max_helpers: AtomicU32::new(0),
                        activity: EpochSignal::default(),
                    })
                })
                .collect(),
            unowned,
            present: CachePadded::new(AtomicU32::new(0)),
        }
    }

    fn workers(&self) -> usize {
        self.serving.len()
    }

    /// Takes a free party that up to `max_helpers` workers may join, and
    /// returns its guest's lane, or `None` if there are too many guests.
    pub(crate) fn enter(&self, max_helpers: usize) -> Option<usize> {
        let party = self.parties[..self.unowned].iter().position(|party| {
            !party.taken.load(Ordering::Relaxed)
                && party
                    .taken
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
        })?;
        Some(self.open(party, max_helpers))
    }

    /// Takes the party of the pool's thread `index`, whose tasks all workers
    /// may help with, and returns its lane. `None` in a pool without workers.
    pub(crate) fn enter_own(&self, index: usize) -> Option<usize> {
        if self.parties.is_empty() {
            return None;
        }
        let party = self.unowned + index;
        // Only this thread ever takes or leaves it.
        self.parties[party].taken.store(true, Ordering::Relaxed);
        Some(self.open(party, self.workers() - 1))
    }

    fn open(&self, party: usize, max_helpers: usize) -> usize {
        let max_helpers = u32::try_from(max_helpers).unwrap_or(u32::MAX);
        self.parties[party]
            .max_helpers
            .store(max_helpers, Ordering::Relaxed);
        // Release: a worker that sees the guest sees its budget.
        self.present.fetch_add(1, Ordering::Release);
        self.workers() + party
    }

    /// The pool's thread that `lane` belongs to, or 0 for a guest's lane.
    pub(crate) fn thread_of(&self, lane: usize) -> usize {
        match lane.checked_sub(self.workers()) {
            None => lane,
            Some(party) => party.saturating_sub(self.unowned),
        }
    }

    /// Ends the call of the guest on `lane`. All its jobs have finished.
    pub(crate) fn leave(&self, lane: usize) {
        debug_assert!(!self.lanes[lane].has_entries());
        self.present.fetch_sub(1, Ordering::Relaxed);
        self.parties[lane - self.workers()]
            .taken
            .store(false, Ordering::Release);
    }

    pub(crate) fn deque(&self, lane: usize) -> &JobDeque<JobHeader> {
        &self.lanes[lane]
    }

    /// The party the thread on `lane` is in. Only that thread may ask, and
    /// only while it is in one.
    pub(crate) fn party_of(&self, lane: usize) -> usize {
        match lane.checked_sub(self.workers()) {
            Some(party) => party,
            None => self.serving[lane].load(Ordering::Relaxed) as usize,
        }
    }

    /// Wakes the members of `party` that wait for a job.
    pub(crate) fn activity(&self, party: usize) -> &EpochSignal {
        &self.parties[party].activity
    }

    /// The lanes that may hold jobs of `party`: its guest's, where the
    /// largest ones are, then those of its helpers.
    fn lanes_of(&self, party: usize) -> impl Iterator<Item = usize> {
        core::iter::once(self.workers() + party).chain(
            self.serving
                .iter()
                .enumerate()
                .filter(move |(_, serving)| serving.load(Ordering::Relaxed) as usize == party)
                .map(|(lane, _)| lane),
        )
    }

    /// Whether a member of `party` could steal a job of it.
    pub(crate) fn has_jobs(&self, party: usize) -> bool {
        self.lanes_of(party)
            .any(|lane| self.lanes[lane].has_entries())
    }

    /// Takes a job of `party` from a lane other than `me`.
    ///
    /// A helper may move on to another party just before its lane is looked
    /// at, so the job can turn out to belong to that party instead. That is
    /// harmless, but whoever runs the job must tell the party named in its
    /// header, not `party`, when it is done.
    pub(crate) fn steal(&self, party: usize, me: usize) -> Option<*const JobHeader> {
        loop {
            let mut contended = false;
            for lane in self.lanes_of(party).filter(|&lane| lane != me) {
                match self.lanes[lane].steal() {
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

    /// Whether `party` may have more helpers than it has.
    pub(crate) fn has_room(&self, party: usize) -> bool {
        let party = &self.parties[party];
        party.helpers.load(Ordering::Relaxed) < party.max_helpers.load(Ordering::Relaxed)
    }

    fn wants_help(&self, party: usize) -> bool {
        self.parties[party].taken.load(Ordering::Relaxed)
            && self.has_room(party)
            && self.has_jobs(party)
    }

    /// Whether some guest has a job for an idle worker.
    #[inline]
    pub(crate) fn want_help(&self) -> bool {
        self.present.load(Ordering::Acquire) != 0
            && (0..self.parties.len()).any(|party| self.wants_help(party))
    }

    /// Makes worker `index` a helper of a guest that wants one and calls
    /// `run` with a job of that guest. Returns `false` if there was none.
    pub(crate) fn help(&self, index: usize, mut run: impl FnMut(*const JobHeader)) -> bool {
        let count = self.parties.len();
        for offset in 0..count {
            // Workers start at different parties, to spread over them.
            let id = (index + offset) % count;
            if !self.wants_help(id) {
                continue;
            }
            let party = &self.parties[id];
            let max_helpers = party.max_helpers.load(Ordering::Relaxed);
            let mut job = None;
            // SeqCst: a guest that offers a job and sees the party full
            // wakes nobody, so a helper that leaves must look for jobs
            // again afterwards. Its fence before it sleeps orders that.
            if party.helpers.fetch_add(1, Ordering::SeqCst) < max_helpers {
                // Before any job is pushed onto this worker's lane. `id` is
                // far below `NOBODY`.
                #[allow(clippy::cast_possible_truncation)]
                self.serving[index].store(id as u32, Ordering::Relaxed);
                job = self.steal(id, index);
                if let Some(job) = job {
                    run(job);
                }
                self.serving[index].store(NOBODY, Ordering::Relaxed);
            }
            party.helpers.fetch_sub(1, Ordering::SeqCst);
            if job.is_some() {
                return true;
            }
        }
        false
    }
}
