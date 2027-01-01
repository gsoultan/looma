// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use super::atomic::{AtomicU32, Ordering, fence, seq_cst_fence_for_loom};

use super::{CachePadded, SpinPolicy, futex};

/// A broadcast "something new happened" signal for the worker threads.
///
/// The producer bumps a 32-bit epoch. Waiters remember the last epoch they
/// handled and wait for it to change: first by spinning, then on a futex.
/// A `sleepers` count lets the producer skip the wake syscall entirely
/// whenever every worker is still spinning, which is the common case for
/// back-to-back parallel loops.
#[derive(Debug, Default)]
pub(crate) struct EpochSignal {
    epoch: CachePadded<AtomicU32>,
    sleepers: CachePadded<AtomicU32>,
}

impl EpochSignal {
    /// Publishes a new epoch and wakes every waiter.
    ///
    /// Everything written before this call happens-before the return of a
    /// [`wait_for_change`](Self::wait_for_change) that observes the new epoch.
    pub(crate) fn advance(&self) {
        // SeqCst on both sides forms a Dekker-style handshake with the
        // waiter: either it sees the new epoch before sleeping, or we see
        // its `sleepers` increment and wake it.
        self.epoch.fetch_add(1, Ordering::SeqCst);
        seq_cst_fence_for_loom();
        if self.sleepers.load(Ordering::SeqCst) != 0 {
            futex::wake_all(&self.epoch);
        }
    }

    /// Wakes sleepers registered through [`wait_unless`](Self::wait_unless),
    /// if there are any. Costs one fence and one load when nobody sleeps.
    ///
    /// Call it after making the state that `wait_unless` checks visible.
    pub(crate) fn notify_sleepers(&self) {
        // Pairs with the fence in `wait_unless`: either the sleeper sees our
        // state change, or we see its registration and bump the epoch.
        fence(Ordering::SeqCst);
        self.notify_sleepers_after_fence();
    }

    /// [`notify_sleepers`](Self::notify_sleepers) for a caller that issued
    /// a `SeqCst` fence itself after its state change, to notify several
    /// signals with one fence.
    pub(crate) fn notify_sleepers_after_fence(&self) {
        if self.sleepers.load(Ordering::SeqCst) != 0 {
            self.epoch.fetch_add(1, Ordering::SeqCst);
            futex::wake_all(&self.epoch);
        }
    }

    /// Like [`notify_sleepers_after_fence`](Self::notify_sleepers_after_fence),
    /// but wakes one sleeper only. Returns `false` if there was none.
    ///
    /// A sleeper that is on its way out already counts too. It has not
    /// checked its condition since, so it is as good as woken.
    pub(crate) fn notify_one_after_fence(&self) -> bool {
        let sleeping = self.sleepers.load(Ordering::SeqCst) != 0;
        if sleeping {
            self.epoch.fetch_add(1, Ordering::SeqCst);
            futex::wake_one(&self.epoch);
        }
        sleeping
    }

    /// Sleeps until [`notify_sleepers`](Self::notify_sleepers) is called,
    /// unless `ready()` already holds. May return spuriously.
    pub(crate) fn wait_unless(&self, ready: impl FnOnce() -> bool) {
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let seen = self.epoch.load(Ordering::SeqCst);
        if !ready() {
            futex::wait(&self.epoch, seen);
        }
        self.sleepers.fetch_sub(1, Ordering::Release);
    }

    /// The current epoch. Part of the handshake with [`advance`](Self::advance)
    /// for a thread that announces itself with a `SeqCst` update before this
    /// load, to a producer that looks for it with a `SeqCst` load afterwards.
    pub(crate) fn epoch(&self) -> u32 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Blocks until the epoch differs from `seen` or `ready()` holds, and
    /// returns the current epoch.
    ///
    /// Whoever makes `ready()` true must then call
    /// [`notify_sleepers`](Self::notify_sleepers).
    pub(crate) fn wait_for_change(
        &self,
        seen: u32,
        spin: SpinPolicy,
        ready: impl Fn() -> bool,
    ) -> u32 {
        let changed = || self.epoch.load(Ordering::Acquire) != seen || ready();
        if spin.spin_until(changed) {
            return self.epoch.load(Ordering::Acquire);
        }
        loop {
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            // Pairs with the fence in `notify_sleepers`, for `ready`.
            fence(Ordering::SeqCst);
            if self.epoch.load(Ordering::SeqCst) == seen && !ready() {
                // Returns at once if the epoch moved after the check above;
                // the kernel compares the value atomically with going to sleep.
                futex::wait(&self.epoch, seen);
            }
            self.sleepers.fetch_sub(1, Ordering::Relaxed);
            if changed() {
                return self.epoch.load(Ordering::Acquire);
            }
            // Spurious wake-up: go back to sleep.
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{EpochSignal, SpinPolicy};

    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    #[test]
    fn wakes_a_parked_waiter() {
        let signal = Arc::new(EpochSignal::default());
        let waiter = {
            let signal = Arc::clone(&signal);
            thread::spawn(move || signal.wait_for_change(0, NO_SPIN, || false))
        };
        thread::sleep(std::time::Duration::from_millis(20));
        signal.advance();
        assert_eq!(waiter.join().unwrap(), 1);
    }

    #[test]
    fn returns_immediately_when_already_changed() {
        let signal = EpochSignal::default();
        signal.advance();
        assert_eq!(signal.wait_for_change(0, NO_SPIN, || false), 1);
    }
}

/// Exhaustive interleaving checks of the sleep and wake-up handshakes with
/// loom: `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`. A lost
/// wake-up shows up as a deadlock.
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicBool, Ordering};
    use loom::thread;

    use super::{EpochSignal, SpinPolicy};

    /// Skip spinning so the waiters go straight to the futex path.
    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    /// A worker waiting for a new round always sees `advance`.
    #[test]
    fn advance_wakes_a_waiting_worker() {
        loom::model(|| {
            let signal = Arc::new(EpochSignal::default());
            let worker = {
                let signal = Arc::clone(&signal);
                thread::spawn(move || signal.wait_for_change(0, NO_SPIN, || false))
            };
            signal.advance();
            assert_eq!(worker.join().unwrap(), 1);
        });
    }

    /// Two workers waiting for the same round both wake.
    #[test]
    fn advance_wakes_every_waiting_worker() {
        loom::model(|| {
            let signal = Arc::new(EpochSignal::default());
            let spawn = || {
                let signal = Arc::clone(&signal);
                thread::spawn(move || signal.wait_for_change(0, NO_SPIN, || false))
            };
            let (a, b) = (spawn(), spawn());
            signal.advance();
            assert_eq!(a.join().unwrap(), 1);
            assert_eq!(b.join().unwrap(), 1);
        });
    }

    /// A helper sleeping until work appears (`wait_unless`) always sees
    /// the state change announced by `notify_sleepers`.
    #[test]
    fn notify_sleepers_wakes_a_helper() {
        loom::model(|| {
            let signal = Arc::new(EpochSignal::default());
            let ready = Arc::new(AtomicBool::new(false));
            let helper = {
                let (signal, ready) = (Arc::clone(&signal), Arc::clone(&ready));
                thread::spawn(move || {
                    while !ready.load(Ordering::Acquire) {
                        signal.wait_unless(|| ready.load(Ordering::Acquire));
                    }
                })
            };
            ready.store(true, Ordering::Release);
            signal.notify_sleepers();
            helper.join().unwrap();
        });
    }
}
