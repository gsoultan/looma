// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! A count-down split into groups of participants.
//!
//! At the end of every round each participant counts down once. With one
//! shared counter, every one of those read-modify-writes moves the counter's
//! cache line to another core, and on a NUMA machine to another node. Here
//! each group of participants (a NUMA node) has its own counter, and only
//! the last arrival of a group touches the shared root, so the root is the
//! only line that crosses between nodes, once per node and round.
//!
//! With a single group this is one counter, exactly as before: on one node
//! the extra level costs more than it saves (measured on a 14-core Apple
//! M5 Pro: about 80 ns more per round at 2 threads, no gain at 14).

use core::ops::Range;

use super::CachePadded;
use super::atomic::{AtomicU32, Ordering};

/// How participants `0..n` are split into groups of consecutive indices.
#[derive(Debug, Clone)]
pub(crate) struct Groups {
    /// Start of every group, ascending, followed by `n`.
    bounds: Box<[u32]>,
    /// The group of every participant.
    group_of: Box<[u32]>,
}

impl Groups {
    /// One group holding all `participants`.
    pub(crate) fn single(participants: usize) -> Self {
        Self::from_runs(&vec![0; participants], participants.max(1))
    }

    /// Groups that never mix two values of `key` (such as the NUMA node of
    /// each participant): every run of equal keys becomes its own groups,
    /// split into pieces of at most `max_size`.
    pub(crate) fn from_runs<K: PartialEq>(key: &[K], max_size: usize) -> Self {
        let n = key.len();
        let to_u32 = |value: usize| u32::try_from(value).expect("too many participants");
        let mut bounds = Vec::new();
        let mut group_of = Vec::with_capacity(n);
        let mut run_start = 0;
        for index in 0..n {
            if index == 0 || key[index] != key[index - 1] || index - run_start == max_size {
                run_start = index;
                bounds.push(to_u32(index));
            }
            group_of.push(to_u32(bounds.len() - 1));
        }
        bounds.push(to_u32(n));
        Self {
            bounds: bounds.into(),
            group_of: group_of.into(),
        }
    }

    pub(crate) fn participants(&self) -> usize {
        self.group_of.len()
    }

    pub(crate) fn len(&self) -> usize {
        self.bounds.len() - 1
    }

    /// The group participant `index` belongs to.
    #[inline]
    pub(crate) fn group_of(&self, index: usize) -> usize {
        self.group_of[index] as usize
    }

    /// The participants of group `group`.
    #[inline]
    pub(crate) fn members(&self, group: usize) -> Range<usize> {
        self.bounds[group] as usize..self.bounds[group + 1] as usize
    }

    /// The participants in the same group as `index`.
    #[inline]
    pub(crate) fn peers(&self, index: usize) -> Range<usize> {
        self.members(self.group_of(index))
    }
}

/// Counts down one arrival from each participant in a range, telling the
/// last one that it was last.
#[derive(Debug)]
pub(crate) struct Arrivals {
    groups: Groups,
    /// Arrivals still expected from each group; empty with one group.
    pending: Box<[CachePadded<AtomicU32>]>,
    /// Groups that still have arrivals pending, or with one group the
    /// arrivals still pending. Reaches zero once every expected participant
    /// has arrived.
    root: CachePadded<AtomicU32>,
}

impl Arrivals {
    pub(crate) fn new(groups: Groups) -> Self {
        let counters = if groups.len() > 1 { groups.len() } else { 0 };
        Self {
            pending: (0..counters)
                .map(|_| CachePadded::new(AtomicU32::new(0)))
                .collect(),
            groups,
            root: CachePadded::new(AtomicU32::new(0)),
        }
    }

    /// Expects one arrival from each participant in `expected`. Must not
    /// race with [`arrive`](Self::arrive); the caller publishes the reset
    /// to the arriving threads (relaxed stores here).
    pub(crate) fn reset(&self, expected: Range<usize>) {
        if self.pending.is_empty() {
            let count = u32::try_from(expected.len()).unwrap_or(u32::MAX);
            self.root.store(count, Ordering::Relaxed);
            return;
        }
        let mut open = 0;
        for (group, pending) in self.pending.iter().enumerate() {
            let members = self.groups.members(group);
            let count = members
                .end
                .min(expected.end)
                .saturating_sub(members.start.max(expected.start));
            pending.store(u32::try_from(count).unwrap_or(u32::MAX), Ordering::Relaxed);
            open += u32::from(count > 0);
        }
        self.root.store(open, Ordering::Relaxed);
    }

    /// Records the arrival of participant `index`. Returns `true` for the
    /// last expected arrival, whose `SeqCst` update of [`root`](Self::root)
    /// takes part in the callers' sleep and wake-up handshakes.
    ///
    /// Everything a participant did before arriving happens-before an
    /// acquire load of `root` that reads zero: each group's updates form
    /// one release sequence, read by the group's last arrival, which then
    /// releases them to the root.
    #[inline]
    pub(crate) fn arrive(&self, index: usize) -> bool {
        if self.pending.is_empty() {
            return self.root.fetch_sub(1, Ordering::SeqCst) == 1;
        }
        let group = self.groups.group_of(index);
        if self.pending[group].fetch_sub(1, Ordering::AcqRel) != 1 {
            return false;
        }
        self.root.fetch_sub(1, Ordering::SeqCst) == 1
    }

    /// Reaches zero once every expected participant has arrived.
    #[inline]
    pub(crate) fn root(&self) -> &AtomicU32 {
        &self.root
    }

    #[inline]
    pub(crate) fn all_arrived(&self) -> bool {
        self.root.load(Ordering::Acquire) == 0
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{Arrivals, Groups};

    #[test]
    fn runs_cover_everyone_once() {
        let keys = [3, 3, 1, 1, 1, 0, 2, 2, 2, 2, 5];
        for max_size in 1..12 {
            let groups = Groups::from_runs(&keys, max_size);
            let mut next = 0;
            for group in 0..groups.len() {
                let members = groups.members(group);
                assert_eq!(members.start, next);
                assert!(!members.is_empty() && members.len() <= max_size);
                assert!(members.clone().all(|index| groups.group_of(index) == group));
                assert!(
                    members
                        .clone()
                        .all(|index| keys[index] == keys[members.start])
                );
                next = members.end;
            }
            assert_eq!(next, keys.len());
        }
    }

    #[test]
    fn runs_split_on_key_changes_and_size() {
        let groups = Groups::from_runs(&[0, 0, 0, 1, 1, 0, 2, 2, 2, 2, 2], 3);
        let all: Vec<_> = (0..groups.len()).map(|g| groups.members(g)).collect();
        assert_eq!(all, vec![0..3, 3..5, 5..6, 6..9, 9..11]);
        assert_eq!(groups.peers(4), 3..5);
        assert_eq!(Groups::single(5).peers(3), 0..5);
    }

    #[test]
    fn last_arrival_is_reported_once_for_any_subrange() {
        for groups in [Groups::from_runs(&[0; 10], 3), Groups::single(10)] {
            last_arrival_is_reported_once(&Arrivals::new(groups));
        }
    }

    fn last_arrival_is_reported_once(arrivals: &Arrivals) {
        for expected in [0..10, 1..10, 0..4, 2..3, 3..7] {
            arrivals.reset(expected.clone());
            let mut lasts = 0;
            for index in expected.clone() {
                assert!(!arrivals.all_arrived());
                lasts += usize::from(arrivals.arrive(index));
            }
            assert_eq!(lasts, 1);
            assert!(arrivals.all_arrived());
        }
    }

    #[test]
    fn concurrent_arrivals_report_one_last() {
        let n = 16;
        let nodes: Vec<usize> = (0..n).map(|index| index / 5).collect();
        for groups in [Groups::from_runs(&nodes, n), Groups::single(n)] {
            concurrent_arrivals(n, &Arc::new(Arrivals::new(groups)));
        }
    }

    fn concurrent_arrivals(n: usize, arrivals: &Arc<Arrivals>) {
        for _ in 0..200 {
            arrivals.reset(0..n);
            let lasts: usize = (0..n)
                .map(|index| {
                    let arrivals = Arc::clone(arrivals);
                    thread::spawn(move || usize::from(arrivals.arrive(index)))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .sum();
            assert_eq!(lasts, 1);
            assert!(arrivals.all_arrived());
        }
    }
}
