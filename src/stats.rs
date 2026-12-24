// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Live per-thread statistics, enabled by the `stats` feature.
//!
//! Each participant updates only its own cache-padded counters with relaxed
//! atomic adds, so recording costs a few cycles and never contends. Without
//! the feature every hook compiles to nothing.

#[cfg(feature = "stats")]
use core::time::Duration;

use crate::sync::CachePadded;

/// A snapshot of one participant's counters, or a sum over participants.
#[cfg(feature = "stats")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WorkerStats {
    /// Parallel calls this participant did work in. Calls made while another
    /// thread had the pool count for participant 0.
    pub rounds: u64,
    /// Loop items (indices) this participant processed.
    pub items: u64,
    /// Ranges this participant stole from other participants' loop blocks.
    pub range_steals: u64,
    /// Nested `join` jobs this participant stole and ran.
    pub job_steals: u64,
    /// Time spent waiting for work: spinning, yielding or asleep.
    pub idle: Duration,
}

#[cfg(feature = "stats")]
impl WorkerStats {
    fn merge(self, other: Self) -> Self {
        Self {
            rounds: self.rounds + other.rounds,
            items: self.items + other.items,
            range_steals: self.range_steals + other.range_steals,
            job_steals: self.job_steals + other.job_steals,
            idle: self.idle + other.idle,
        }
    }
}

/// Per-participant counters.
pub(crate) struct Stats {
    counters: Box<[CachePadded<Counters>]>,
}

impl Stats {
    pub(crate) fn new(participants: usize) -> Self {
        Self {
            counters: (0..participants)
                .map(|_| CachePadded::new(Counters::default()))
                .collect(),
        }
    }

    #[inline]
    pub(crate) fn of(&self, participant: usize) -> &Counters {
        &self.counters[participant]
    }

    #[cfg(feature = "stats")]
    pub(crate) fn snapshot(&self, participant: usize) -> Option<WorkerStats> {
        self.counters.get(participant).map(|c| c.snapshot())
    }

    #[cfg(feature = "stats")]
    pub(crate) fn total(&self) -> WorkerStats {
        self.counters
            .iter()
            .map(|c| c.snapshot())
            .fold(WorkerStats::default(), WorkerStats::merge)
    }

    #[cfg(feature = "stats")]
    pub(crate) fn reset(&self) {
        self.counters.iter().for_each(|c| c.reset());
    }
}

pub(crate) use imp::{Counters, IdleTimer};

#[cfg(feature = "stats")]
mod imp {
    use core::time::Duration;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    use super::WorkerStats;

    #[derive(Default)]
    pub(crate) struct Counters {
        rounds: AtomicU64,
        items: AtomicU64,
        range_steals: AtomicU64,
        job_steals: AtomicU64,
        idle_nanos: AtomicU64,
    }

    fn add(counter: &AtomicU64, value: u64) {
        counter.fetch_add(value, Ordering::Relaxed);
    }

    impl Counters {
        #[inline]
        pub(crate) fn round(&self) {
            add(&self.rounds, 1);
        }

        #[inline]
        pub(crate) fn items(&self, count: usize) {
            add(&self.items, count as u64);
        }

        #[inline]
        pub(crate) fn range_steal(&self) {
            add(&self.range_steals, 1);
        }

        #[inline]
        pub(crate) fn job_steal(&self) {
            add(&self.job_steals, 1);
        }

        #[inline]
        pub(crate) fn idle(&self, timer: IdleTimer) {
            let nanos = u64::try_from(timer.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            add(&self.idle_nanos, nanos);
        }

        pub(crate) fn snapshot(&self) -> WorkerStats {
            let get = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
            WorkerStats {
                rounds: get(&self.rounds),
                items: get(&self.items),
                range_steals: get(&self.range_steals),
                job_steals: get(&self.job_steals),
                idle: Duration::from_nanos(get(&self.idle_nanos)),
            }
        }

        pub(crate) fn reset(&self) {
            for counter in [
                &self.rounds,
                &self.items,
                &self.range_steals,
                &self.job_steals,
                &self.idle_nanos,
            ] {
                counter.store(0, Ordering::Relaxed);
            }
        }
    }

    /// Measures one idle period.
    #[derive(Clone, Copy)]
    pub(crate) struct IdleTimer(Instant);

    impl IdleTimer {
        #[inline]
        pub(crate) fn start() -> Self {
            Self(Instant::now())
        }
    }
}

#[cfg(not(feature = "stats"))]
mod imp {
    /// Zero-sized: every hook is a no-op the compiler removes.
    #[derive(Default)]
    pub(crate) struct Counters(());

    #[allow(clippy::unused_self)]
    impl Counters {
        #[inline]
        pub(crate) fn round(&self) {}
        #[inline]
        pub(crate) fn items(&self, _count: usize) {}
        #[inline]
        pub(crate) fn range_steal(&self) {}
        #[inline]
        pub(crate) fn job_steal(&self) {}
        #[inline]
        pub(crate) fn idle(&self, _timer: IdleTimer) {}
    }

    #[derive(Clone, Copy)]
    pub(crate) struct IdleTimer;

    impl IdleTimer {
        #[inline]
        pub(crate) fn start() -> Self {
            Self
        }
    }
}

#[cfg(all(test, feature = "stats"))]
mod tests {
    use super::Stats;

    #[test]
    fn totals_sum_participants() {
        let stats = Stats::new(3);
        stats.of(0).items(5);
        stats.of(2).items(7);
        stats.of(1).job_steal();
        let total = stats.total();
        assert_eq!(total.items, 12);
        assert_eq!(total.job_steals, 1);
        stats.reset();
        assert_eq!(stats.total(), super::WorkerStats::default());
        assert!(stats.snapshot(3).is_none());
    }
}
