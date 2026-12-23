// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::Instant;

use super::ThreadPool;
use super::context::{self, NestedGuard};
use super::job::JobRef;
use super::stealing::{Finish, Stealing};
use crate::sched::StealRange;
use crate::stats::{IdleTimer, Stats};
use crate::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use crate::sync::{CachePadded, CountLatch, EpochSignal, Groups, SpinPolicy};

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
    /// Set when the submitter finished a round last, so that waking the
    /// workers asleep in it was left for the next round (see `Finish::Last`).
    /// Only the submitter touches it, under the submit lock.
    deferred_wake: AtomicBool,
    /// The pool handle whose call is running the current round, so that
    /// nested calls can find their pool. Written by the submitter under the
    /// `submit` lock; only meaningful while a round is running, when that
    /// handle is borrowed by the call and therefore cannot move or drop.
    owner: AtomicPtr<ThreadPool>,
    /// First panic raised by a worker in the current round.
    panic: Mutex<Option<PanicPayload>>,
    /// Serializes rounds submitted from different external threads.
    submit: Mutex<()>,
    /// One steal range per participant (index 0 is the submitting thread).
    slots: Box<[CachePadded<StealRange>]>,
    /// Work stealing for nested parallel calls.
    stealing: Stealing,
    /// Participants that share a NUMA node, as consecutive indices (one
    /// group when the topology is unknown). Thieves look here first.
    nodes: Groups,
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
    /// `nodes` groups the participants that share a NUMA node (use
    /// [`Groups::single`] when unknown).
    pub(crate) fn new(participants: usize, spin: SpinPolicy, nodes: Groups) -> Self {
        assert!(participants > 0, "a pool needs at least one participant");
        assert!(
            u32::try_from(participants).is_ok(),
            "too many threads for one pool"
        );
        assert_eq!(nodes.participants(), participants);
        Self {
            signal: EpochSignal::default(),
            // Arrivals are counted per NUMA node, so that only the last
            // arrival on each node touches a line shared across nodes.
            latch: CountLatch::new(nodes.clone()),
            job: UnsafeCell::new(None),
            active: AtomicUsize::new(participants),
            terminate: AtomicBool::new(false),
            deferred_wake: AtomicBool::new(false),
            owner: AtomicPtr::new(core::ptr::null_mut()),
            panic: Mutex::new(None),
            submit: Mutex::new(()),
            slots: (0..participants)
                .map(|_| CachePadded::new(StealRange::default()))
                .collect(),
            stealing: Stealing::new(nodes.clone()),
            nodes,
            stats: Stats::new(participants),
            spin,
        }
    }

    /// Number of threads that take part in a round, including the submitter.
    pub(crate) fn participants(&self) -> usize {
        self.slots.len()
    }

    /// Starts a submission made through `pool`, which must be a handle to
    /// this registry. Rounds from other threads wait until the returned
    /// session is dropped.
    pub(crate) fn begin<'r>(&'r self, pool: &'r ThreadPool) -> Session<'r> {
        debug_assert!(core::ptr::eq(pool.registry(), self));
        let guard = lock(&self.submit);
        // Release: read by participants of the rounds this session runs,
        // which start after the epoch is advanced.
        self.owner
            .store(core::ptr::from_ref(pool).cast_mut(), Ordering::Release);
        Session {
            registry: self,
            _guard: guard,
        }
    }

    /// Like [`begin`](Self::begin), but returns `None` instead of waiting
    /// if another thread is running rounds on this registry.
    pub(crate) fn try_begin<'r>(&'r self, pool: &'r ThreadPool) -> Option<Session<'r>> {
        debug_assert!(core::ptr::eq(pool.registry(), self));
        let guard = match self.submit.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        self.owner
            .store(core::ptr::from_ref(pool).cast_mut(), Ordering::Release);
        Some(Session {
            registry: self,
            _guard: guard,
        })
    }

    /// The pool handle that started the round this thread is taking part in.
    ///
    /// # Safety
    ///
    /// Must be called from user code running inside a round of this
    /// registry, and the reference must not outlive that round.
    pub(crate) unsafe fn owner(&self) -> &ThreadPool {
        let owner = self.owner.load(Ordering::Acquire);
        debug_assert!(!owner.is_null());
        // SAFETY: `begin` stored a pointer to the handle borrowed by the
        // call that runs the current round. That borrow lasts until the
        // round is over, and per the caller's contract so does this use.
        unsafe { &*owner }
    }

    pub(crate) fn stats(&self) -> &Stats {
        &self.stats
    }

    pub(crate) fn stealing(&self) -> &Stealing {
        &self.stealing
    }

    /// The participants on the same NUMA node as `index`.
    pub(crate) fn node_peers(&self, index: usize) -> core::ops::Range<usize> {
        self.nodes.peers(index)
    }

    pub(crate) fn spin(&self) -> SpinPolicy {
        self.spin
    }

    /// Asks the workers to exit. They do so once they observe the signal.
    pub(crate) fn terminate(&self) {
        self.terminate.store(true, Ordering::Release);
        self.signal.advance();
        // Workers released from the last round may still sleep there.
        self.stealing.wake_sleepers();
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
                self.latch.count_down(index);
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
            match self
                .stealing
                .finish_and_help(index, self.spin, &self.stats, None)
            {
                Finish::Done => self.latch.count_down(index),
                Finish::Last => {
                    self.latch.count_down(index);
                    // Touches only the registry, so it is fine if the
                    // submitter has returned or started another round.
                    self.stealing.wake_sleepers();
                }
                Finish::Released => {}
            }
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
    pub(crate) fn run<F: Fn(usize) + Sync>(&self, active: usize, job: &F) {
        let registry = self.registry;
        debug_assert!((1..=registry.participants()).contains(&active));
        // SAFETY: we hold the submit lock, and the previous round ended with
        // `latch.wait()`, so no worker is reading `job` (see `Registry::job`).
        unsafe { *registry.job.get() = Some(JobRef::new(job)) };
        registry.latch.reset(1..registry.participants());
        registry.active.store(active, Ordering::Relaxed);
        registry.stealing.reset_round(active);
        if registry.deferred_wake.swap(false, Ordering::Relaxed) {
            registry.stealing.wake_sleepers();
        }
        registry.signal.advance();

        let own = {
            let _nested = NestedGuard::enter(registry);
            registry.stats.of(0).round();
            let started = Instant::now();
            let own = panic::catch_unwind(AssertUnwindSafe(|| job(0)));
            let finish =
                registry
                    .stealing
                    .finish_and_help(0, registry.spin, &registry.stats, Some(started));
            if finish == Finish::Last {
                // Sleepers are released below and woken at the next round
                // or on shutdown, off this call's critical path.
                registry.deferred_wake.store(true, Ordering::Relaxed);
            }
            own
        };
        // Workers asleep until the end of the round need not be waited for.
        registry
            .stealing
            .release_sleepers(|index| registry.latch.count_down(index));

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

/// Interleaving checks of whole rounds with loom, through the
/// same `Session::run` and `worker_main` as the real pool, for the hand-off
/// at the end of a round: workers that fall asleep are counted out by the
/// submitter ([`Stealing::release_sleepers`]) and may be woken only by the
/// next round or by shutdown. A lost wake-up shows up as a deadlock.
/// `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use std::sync::Arc;

    use loom::sync::atomic::{AtomicUsize, Ordering};
    use loom::thread;

    use super::{Registry, ThreadPool};
    use crate::sync::{Groups, SpinPolicy};

    /// Threads go straight to sleep whenever they have nothing to do.
    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    /// Runs one round per entry of `rounds`, with that many of the
    /// `threads` participants, then shuts the pool down. Every participant
    /// must run in every round it belongs to. `preemptions` bounds how often
    /// loom may interrupt a thread that could go on, which keeps each model
    /// to seconds.
    fn check_rounds(threads: usize, rounds: &'static [usize], preemptions: usize) {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(preemptions);
        model.check(move || {
            let registry = Arc::new(Registry::new(threads, NO_SPIN, Groups::single(threads)));
            let pool = ThreadPool {
                registry: Arc::clone(&registry),
                workers: Vec::new(),
            };
            let workers: Vec<_> = (1..threads)
                .map(|index| {
                    let registry = Arc::clone(&registry);
                    thread::spawn(move || registry.worker_main(index))
                })
                .collect();
            for &active in rounds {
                let ran = AtomicUsize::new(0);
                pool.registry().begin(&pool).run(active, &|_| {
                    ran.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(ran.load(Ordering::Relaxed), active);
            }
            // Asks the workers to exit.
            drop(pool);
            for worker in workers {
                worker.join().unwrap();
            }
        });
    }

    #[test]
    fn a_released_worker_joins_the_next_round() {
        check_rounds(2, &[2, 2], 4);
    }

    #[test]
    fn a_released_worker_sees_shutdown() {
        check_rounds(2, &[2], 5);
    }

    #[test]
    fn a_released_worker_sits_out_a_smaller_round() {
        check_rounds(2, &[2, 1, 2], 3);
    }

    #[test]
    fn either_of_two_workers_may_be_released() {
        check_rounds(3, &[3, 3], 1);
    }
}
