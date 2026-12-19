// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use super::atomic::{AtomicU32, Ordering, seq_cst_fence_for_loom};

use super::arrivals::{Arrivals, Groups};
use super::{SpinPolicy, futex};

/// A reusable countdown latch: the submitter waits until every worker
/// has called [`count_down`](Self::count_down).
///
/// Arrivals are counted per group of workers (see [`Arrivals`]), so the
/// end of a round does not funnel every thread through one cache line.
#[derive(Debug)]
pub(crate) struct CountLatch {
    arrivals: Arrivals,
    waiter_parked: AtomicU32,
}

impl CountLatch {
    /// A latch for participants grouped by `groups`.
    pub(crate) fn new(groups: Groups) -> Self {
        Self {
            arrivals: Arrivals::new(groups),
            waiter_parked: AtomicU32::new(0),
        }
    }

    /// Arms the latch for one arrival from each participant in `expected`.
    ///
    /// Must not race with [`count_down`](Self::count_down); the pool only
    /// re-arms after the previous round finished, and publishes the new
    /// count through [`EpochSignal::advance`](super::EpochSignal::advance).
    pub(crate) fn reset(&self, expected: core::ops::Range<usize>) {
        self.arrivals.reset(expected);
    }

    /// Records the arrival of participant `index`, waking the waiter if
    /// this was the last one.
    pub(crate) fn count_down(&self, index: usize) {
        // The last arrival's SeqCst update of the root pairs with the
        // waiter's `waiter_parked` store below, so that either it sees the
        // count reach zero or we see that it is parked.
        if self.arrivals.arrive(index) {
            seq_cst_fence_for_loom();
            if self.waiter_parked.load(Ordering::SeqCst) != 0 {
                futex::wake_one(self.arrivals.root());
            }
        }
    }

    /// Blocks until every expected participant has counted down.
    ///
    /// Every write made before a `count_down` happens-before this returns.
    pub(crate) fn wait(&self, spin: SpinPolicy) {
        if spin.spin_until(|| self.arrivals.all_arrived()) {
            return;
        }
        let root = self.arrivals.root();
        loop {
            self.waiter_parked.store(1, Ordering::SeqCst);
            seq_cst_fence_for_loom();
            let left = root.load(Ordering::SeqCst);
            if left != 0 {
                futex::wait(root, left);
            }
            self.waiter_parked.store(0, Ordering::Relaxed);
            if self.arrivals.all_arrived() {
                return;
            }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{CountLatch, Groups, SpinPolicy};

    #[test]
    fn waits_for_every_arrival() {
        let latch = Arc::new(CountLatch::new(Groups::from_runs(&[0; 3], 2)));
        latch.reset(0..3);
        let handles: Vec<_> = (0..3)
            .map(|index| {
                let latch = Arc::clone(&latch);
                thread::spawn(move || {
                    thread::sleep(std::time::Duration::from_millis(10));
                    latch.count_down(index);
                })
            })
            .collect();
        latch.wait(SpinPolicy {
            spin: std::time::Duration::ZERO,
            yields: 0,
        });
        for handle in handles {
            handle.join().unwrap();
        }
    }
}

/// Exhaustive interleaving checks with loom:
/// `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicU32, Ordering};
    use loom::thread;

    use super::{CountLatch, Groups, SpinPolicy};

    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    /// The submitter wakes once both workers counted down, and sees what
    /// they wrote before counting down.
    fn wait_sees_every_count_down(groups: &'static [u8], max_size: usize) {
        loom::model(move || {
            let latch = Arc::new(CountLatch::new(Groups::from_runs(groups, max_size)));
            let written = Arc::new(AtomicU32::new(0));
            latch.reset(0..2);
            let workers: Vec<_> = (0..2)
                .map(|index| {
                    let (latch, written) = (Arc::clone(&latch), Arc::clone(&written));
                    thread::spawn(move || {
                        written.fetch_add(1, Ordering::Relaxed);
                        latch.count_down(index);
                    })
                })
                .collect();
            latch.wait(NO_SPIN);
            assert_eq!(written.load(Ordering::Relaxed), 2);
            for worker in workers {
                worker.join().unwrap();
            }
        });
    }

    #[test]
    fn wait_returns_after_every_count_down_in_one_group() {
        wait_sees_every_count_down(&[0, 0], 2);
    }

    #[test]
    fn wait_returns_after_every_count_down_across_groups() {
        wait_sees_every_count_down(&[0, 1], 2);
    }
}
