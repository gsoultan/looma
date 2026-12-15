// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU32, Ordering};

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
        // Release publishes this worker's writes to the waiter; SeqCst pairs
        // with the waiter's `waiter_parked` store below.
        if self.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && self.waiter_parked.load(Ordering::SeqCst) != 0
        {
            futex::wake_one(&self.remaining);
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
