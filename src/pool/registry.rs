// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::context::{self, NestedGuard};
use super::job::JobRef;
use super::stealing::Stealing;
use crate::sched::StealRange;
use crate::stats::{IdleTimer, Stats};
use crate::sync::{CachePadded, CountLatch, EpochSignal, SpinPolicy};

type PanicPayload = Box<dyn Any + Send + 'static>;

/// State shared between a pool handle and its worker threads.
///
/// Everything is allocated once when the pool is built; running a parallel
/// call touches only this preallocated state and the caller's stack.
pub(crate) struct Registry {
    signal: EpochSignal,
    latch: CountLatch,
    /// The closure of the current round. Written only by the submitter while
    /// holding `submit` and while no worker is running a round; read by
    /// workers only between observing a new epoch and counting down.
    job: UnsafeCell<Option<JobRef>>,
    /// Participants that take part in the current round (a prefix of all
    /// participants, for per-call thread budgets). Published like `job`.
    active: AtomicUsize,
    terminate: AtomicBool,
    /// First panic raised by a worker in the current round.
    panic: Mutex<Option<PanicPayload>>,
    /// Serializes rounds submitted from different external threads.
    submit: Mutex<()>,
    /// One steal range per participant (index 0 is the submitting thread).
    slots: Box<[CachePadded<StealRange>]>,
    /// Work stealing for nested `join` calls.
    stealing: Stealing,
    stats: Stats,
    spin: SpinPolicy,
}

// SAFETY: every field except `job` is `Sync`. Access to `job` is serialized
// by the protocol documented on the field: the submitter writes it under the
// `submit` lock before `signal.advance()` (a release), workers read it after
// observing that epoch (an acquire) and finish reading before
// `latch.count_down()`, and the submitter writes again only after
// `latch.wait()` observed every count-down.
unsafe impl Sync for Registry {}
// SAFETY: as above; `JobRef` is `Send` and the rest is `Send`.
unsafe impl Send for Registry {}

impl Registry {
    pub(crate) fn new(participants: usize, spin: SpinPolicy) -> Self {
        assert!(participants > 0, "a pool needs at least one participant");
        assert!(
            u32::try_from(participants).is_ok(),
            "too many threads for one pool"
        );
        Self {
            signal: EpochSignal::default(),
            latch: CountLatch::default(),
            job: UnsafeCell::new(None),
            active: AtomicUsize::new(participants),
            terminate: AtomicBool::new(false),
            panic: Mutex::new(None),
            submit: Mutex::new(()),
            slots: (0..participants)
                .map(|_| CachePadded::new(StealRange::default()))
                .collect(),
            stealing: Stealing::new(participants),
            stats: Stats::new(participants),
            spin,
        }
    }

    /// Number of threads that take part in a round, including the submitter.
    pub(crate) fn participants(&self) -> usize {
        self.slots.len()
    }

    /// Starts a submission. Rounds from other threads wait until the
    /// returned session is dropped.
    pub(crate) fn begin(&self) -> Session<'_> {
        Session {
            registry: self,
            _guard: lock(&self.submit),
        }
    }

    pub(crate) fn stats(&self) -> &Stats {
        &self.stats
    }

    pub(crate) fn stealing(&self) -> &Stealing {
        &self.stealing
    }

    pub(crate) fn spin(&self) -> SpinPolicy {
        self.spin
    }

    /// Asks the workers to exit. They do so once they observe the signal.
    pub(crate) fn terminate(&self) {
        self.terminate.store(true, Ordering::Release);
        self.signal.advance();
    }

    /// Main loop of worker thread `index` (1-based; 0 is the submitter).
    pub(crate) fn worker_main(&self, index: usize) {
        context::mark_worker_thread(self, index);
        let mut seen = 0;
        loop {
            let idle = IdleTimer::start();
            seen = self.signal.wait_for_change(seen, self.spin);
            self.stats.of(index).idle(idle);
            if self.terminate.load(Ordering::Acquire) {
                return;
            }
            // SAFETY: we observed the new epoch with acquire ordering, so the
            // submitter's write of `job` is visible and, per the protocol on
            // `Registry::job`, not concurrent with this read.
            let job = unsafe { *self.job.get() };
            // Relaxed: published together with `job` by the epoch.
            let active = self.active.load(Ordering::Relaxed);
            if index >= active {
                // Outside this call's thread budget: sit the round out.
                self.latch.count_down();
                continue;
            }
            self.stats.of(index).round();
            if let Some(job) = job {
                // SAFETY: the submitter keeps the closure alive until every
                // worker has counted down, which we do only after this call.
                let result = panic::catch_unwind(AssertUnwindSafe(|| unsafe {
                    job.execute(index);
                }));
                if let Err(payload) = result {
                    self.record_panic(payload);
                }
            }
            // Never unwinds: stolen jobs catch their own panics.
            self.stealing.finish_and_help(index, self.spin, &self.stats);
            self.latch.count_down();
        }
    }

    fn record_panic(&self, payload: PanicPayload) {
        lock(&self.panic).get_or_insert(payload);
    }

    fn take_panic(&self) -> Option<PanicPayload> {
        lock(&self.panic).take()
    }
}

/// Exclusive right to run rounds on a [`Registry`].
pub(crate) struct Session<'r> {
    registry: &'r Registry,
    _guard: MutexGuard<'r, ()>,
}

impl Session<'_> {
    /// The steal ranges of the first `active` participants, free to be
    /// reset for the next round.
    pub(crate) fn slots(&self, active: usize) -> &[CachePadded<StealRange>] {
        &self.registry.slots[..active]
    }

    /// Runs `job(i)` once for every participant `i` in `0..active`, with
    /// `i == 0` on the calling thread, and returns when all of them have
    /// finished. Participants at or above `active` do no work this round.
    ///
    /// If any participant panics, the first panic is resumed here after all
    /// participants have finished.
    ///
    /// `expect_nested` says whether `job` is expected to call `join`; it
    /// keeps participants that finish early around to steal nested jobs.
    pub(crate) fn run<F: Fn(usize) + Sync>(&self, active: usize, expect_nested: bool, job: &F) {
        let registry = self.registry;
        debug_assert!((1..=registry.participants()).contains(&active));
        let workers = u32::try_from(registry.participants() - 1)
            .expect("participant count is checked in Registry::new");

        // SAFETY: we hold the submit lock, and the previous round ended with
        // `latch.wait()`, so no worker is reading `job` (see `Registry::job`).
        unsafe { *registry.job.get() = Some(JobRef::new(job)) };
        registry.latch.reset(workers);
        registry.active.store(active, Ordering::Relaxed);
        registry.stealing.reset_round(active, expect_nested);
        registry.signal.advance();

        let own = {
            let _nested = NestedGuard::enter(registry);
            registry.stats.of(0).round();
            let own = panic::catch_unwind(AssertUnwindSafe(|| job(0)));
            registry
                .stealing
                .finish_and_help(0, registry.spin, &registry.stats);
            own
        };

        // Must wait even if our own share panicked: workers still borrow `job`.
        registry.latch.wait(registry.spin);
        // SAFETY: every worker has counted down, so none is reading `job`.
        unsafe { *registry.job.get() = None };

        let worker_panic = registry.take_panic();
        if let Err(payload) = own {
            panic::resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            panic::resume_unwind(payload);
        }
    }
}

/// Locks `mutex`, ignoring poisoning: the guarded data stays consistent
/// because panics are caught before they can leave it half-updated.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
