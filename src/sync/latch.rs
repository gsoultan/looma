// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use super::atomic::{AtomicU32, Ordering, seq_cst_fence_for_loom};

use super::{CachePadded, SpinPolicy, futex};

/// A reusable countdown latch: the submitter waits until every worker
/// has called [`count_down`](Self::count_down).
#[derive(Debug, Default)]
pub(crate) struct CountLatch {
    remaining: CachePadded<AtomicU32>,
    waiter_parked: AtomicU32,
}

impl CountLatch {
    /// Arms the latch for `count` arrivals.
    ///
    /// Must not race with [`count_down`](Self::count_down); the pool only
    /// re-arms after the previous round finished, and publishes the new
    /// count through [`EpochSignal::advance`](super::EpochSignal::advance).
    pub(crate) fn reset(&self, count: u32) {
        self.remaining.store(count, Ordering::Relaxed);
    }

    /// Records one arrival, waking the waiter if this was the last one.
    pub(crate) fn count_down(&self) {
        // Release publishes this worker's writes to the waiter; SeqCst
        // pairs with the waiter's `waiter_parked` store below, so that
        // either it sees the count reach zero or we see that it is parked.
        if self.remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
            seq_cst_fence_for_loom();
            if self.waiter_parked.load(Ordering::SeqCst) != 0 {
                futex::wake_one(&self.remaining);
            }
        }
    }

    /// Blocks until the count reaches zero.
    ///
    /// Every write made before a `count_down` happens-before this returns.
    pub(crate) fn wait(&self, spin: SpinPolicy) {
        if spin.spin_until(|| self.remaining.load(Ordering::Acquire) == 0) {
            return;
        }
        loop {
            self.waiter_parked.store(1, Ordering::SeqCst);
            seq_cst_fence_for_loom();
            let left = self.remaining.load(Ordering::SeqCst);
            if left != 0 {
                futex::wait(&self.remaining, left);
            }
            self.waiter_parked.store(0, Ordering::Relaxed);
            if self.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{CountLatch, SpinPolicy};

    #[test]
    fn waits_for_every_arrival() {
        let latch = Arc::new(CountLatch::default());
        latch.reset(3);
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let latch = Arc::clone(&latch);
                thread::spawn(move || {
                    thread::sleep(std::time::Duration::from_millis(10));
                    latch.count_down();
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

    use super::{CountLatch, SpinPolicy};

    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    /// The submitter wakes once both workers counted down, and sees what
    /// they wrote before counting down.
    #[test]
    fn wait_returns_after_every_count_down_and_sees_its_writes() {
        loom::model(|| {
            let latch = Arc::new(CountLatch::default());
            let written = Arc::new(AtomicU32::new(0));
            latch.reset(2);
            let workers: Vec<_> = (0..2)
                .map(|_| {
                    let (latch, written) = (Arc::clone(&latch), Arc::clone(&written));
                    thread::spawn(move || {
                        written.fetch_add(1, Ordering::Relaxed);
                        latch.count_down();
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
}
