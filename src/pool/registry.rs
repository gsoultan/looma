// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::any::Any;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::mem::ManuallyDrop;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::thread::JoinHandle;
use std::time::Instant;

use super::ThreadPool;
use super::attendance::{Attendance, Place};
use super::background::Background;
use super::context::{self, NestedGuard};
use super::guest_call::GuestMember;
use super::guests::Guests;
use super::job::JobRef;
use super::round_end::Finish;
use super::stack_job::{JobHeader, ROUND};
use super::stealing::{self, Backlog, Member, RoundMember, Stealing};
use crate::sched::{JobDeque, StealRange};
use crate::stats::{Counters, IdleTimer, Stats};
use crate::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use crate::sync::{CachePadded, CountLatch, EpochSignal, Groups, SpinPolicy};

type PanicPayload = Box<dyn Any + Send + 'static>;

/// State shared between a pool handle and its worker threads.
///
/// Everything is allocated once when the pool is built; running a parallel
/// call touches only this preallocated state and the caller's stack.
pub(crate) struct Registry {
    /// Wakes workers between rounds: for a new round, for a guest's job, or
    /// to exit.
    pub(super) signal: EpochSignal,
    pub(super) latch: CountLatch,
    round: CachePadded<Round>,
    terminate: AtomicBool,
    /// A pool handle for code that runs on this registry's threads, so that
    /// nested calls can find their pool. The user's handle will not do: it
    /// may move, or even be dropped, while spawned tasks run.
    handle: OnceLock<ManuallyDrop<ThreadPool>>,
    /// Set when the submitter finished a round last, so that waking the
    /// workers asleep in it was left for the next round (see `Finish::Last`).
    /// Only the submitter touches it, under the submit lock.
    deferred_wake: AtomicBool,
    /// First panic raised by a worker in the current round.
    panic: Mutex<Option<PanicPayload>>,
    /// Serializes rounds submitted from different external threads.
    submit: Mutex<()>,
    /// One steal range per participant (index 0 is the submitting thread).
    slots: Box<[CachePadded<StealRange>]>,
    /// Work stealing for nested parallel calls.
    pub(super) stealing: Stealing,
    /// Calls that arrived while another caller had the pool.
    pub(super) guests: Guests,
    /// Tasks that nobody waits for.
    pub(super) background: Background,
    pub(super) attendance: Attendance,
    /// Participants that share a NUMA node, as consecutive indices (one
    /// group when the topology is unknown). Thieves look here first.
    nodes: Groups,
    pub(super) stats: Stats,
    pub(super) spin: SpinPolicy,
}

/// The current round, as the workers see it.
struct Round {
    /// Counts rounds. Stored last, with `Release`: a worker that sees a new
    /// number here sees everything else about that round.
    number: AtomicU32,
    /// The closure of the round. Written only by the submitter while holding
    /// `submit` and while no worker takes part in a round; read by workers
    /// only between observing a new round and counting down.
    job: UnsafeCell<Option<JobRef>>,
    /// Participants that take part in the round (a prefix of all
    /// participants, for per-call thread budgets).
    active: AtomicUsize,
}

// SAFETY: every field except `Round::job` is `Sync`. Access to `job` is
// serialized by the protocol documented on the field: the submitter writes it
// under the `submit` lock before it stores the round's number (a release),
// workers read it after observing that number (an acquire) and finish reading
// before `latch.count_down()`, and the submitter writes again only after
// `latch.wait()` observed every count-down. The submitter counts down for
// some workers itself, but only for those that have finished with the round
// or never will take part in it (see `Attendance`).
unsafe impl Sync for Registry {}
// SAFETY: as above; `JobRef` is `Send` and the rest is `Send`.
unsafe impl Send for Registry {}

impl Registry {
    /// `nodes` groups the participants that share a NUMA node (use
    /// [`Groups::single`] when unknown).
    pub(crate) fn new(
        participants: usize,
        spin: SpinPolicy,
        nodes: Groups,
        background: Background,
    ) -> Arc<Self> {
        assert!(participants > 0, "a pool needs at least one participant");
        assert!(
            u32::try_from(participants).is_ok(),
            "too many threads for one pool"
        );
        assert_eq!(nodes.participants(), participants);
        let registry = Arc::new(Self {
            signal: EpochSignal::default(),
            // Arrivals are counted per NUMA node, so that only the last
            // arrival on each node touches a line shared across nodes.
            latch: CountLatch::new(nodes.clone()),
            round: CachePadded::new(Round {
                number: AtomicU32::new(0),
                job: UnsafeCell::new(None),
                active: AtomicUsize::new(participants),
            }),
            terminate: AtomicBool::new(false),
            deferred_wake: AtomicBool::new(false),
            handle: OnceLock::new(),
            panic: Mutex::new(None),
            submit: Mutex::new(()),
            slots: (0..participants)
                .map(|_| CachePadded::new(StealRange::default()))
                .collect(),
            stealing: Stealing::new(nodes.clone()),
            guests: Guests::new(participants),
            background,
            attendance: Attendance::new(&nodes),
            nodes,
            stats: Stats::new(participants),
            spin,
        });
        // SAFETY: the pointer comes from a live `Arc`. This second one is not
        // counted, or the registry would keep itself alive, and so it must
        // never be dropped, hence the `ManuallyDrop`. It is only reached
        // through the registry, so it is not used once that is gone.
        let uncounted = unsafe { Arc::from_raw(Arc::as_ptr(&registry)) };
        let handle = ThreadPool {
            registry: uncounted,
            workers: Vec::new(),
        };
        // It was not set before.
        let _ = registry.handle.set(ManuallyDrop::new(handle));
        registry
    }

    /// A handle to this pool that is valid as long as the registry is.
    pub(crate) fn handle(&self) -> &ThreadPool {
        self.handle.get().expect("set by `new`")
    }

    /// Another owner of this registry.
    pub(super) fn share(&self) -> Arc<Self> {
        Arc::clone(&self.handle().registry)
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

    /// Like [`begin`](Self::begin), but returns `None` instead of waiting
    /// if another thread is running rounds on this registry.
    pub(crate) fn try_begin(&self) -> Option<Session<'_>> {
        let guard = match self.submit.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(Session {
            registry: self,
            _guard: guard,
        })
    }

    /// The counters shared with users.
    #[cfg(feature = "stats")]
    pub(crate) fn stats(&self) -> &Stats {
        &self.stats
    }

    /// The counters of the thread with index `me`, which may be in a guest's
    /// call.
    pub(crate) fn counters(&self, me: usize) -> &Counters {
        self.stats.of(self.thread_index(me))
    }

    /// Which of the pool's threads the one with index `me` is: itself in a
    /// round, its worker in a guest's call or a task. A guest counts as
    /// participant 0, like any other caller, and so does the stand-in.
    pub(crate) fn thread_index(&self, me: usize) -> usize {
        match me.checked_sub(self.participants()) {
            None => me,
            Some(lane) => self.guests.thread_of(lane),
        }
    }

    /// The deque on which the thread with index `me` offers nested jobs.
    fn deque(&self, me: usize) -> &JobDeque<JobHeader> {
        match me.checked_sub(self.participants()) {
            None => self.stealing.deque(me),
            Some(lane) => self.guests.deque(lane),
        }
    }

    /// Whether the thread with index `me` has offered jobs that nobody has
    /// taken yet. A cheap sign that the other threads are busy, used by
    /// nested loops to decide whether splitting further is worth it.
    pub(crate) fn has_unstolen_jobs(&self, me: usize) -> bool {
        self.deque(me).has_entries()
    }

    /// Runs `a` and `b` as the thread with index `me`, offering `b` to idle
    /// threads. Indices below `participants()` are those of the current
    /// round; the rest are lanes of [`Guests`], in a guest's call.
    pub(crate) fn join<A, B, RA, RB>(&self, me: usize, a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        match me.checked_sub(self.participants()) {
            None => stealing::join(&self.round_member(me), self.spin, a, b),
            Some(lane) => stealing::join(&GuestMember::new(self, lane), self.spin, a, b),
        }
    }

    fn round_member(&self, me: usize) -> RoundMember<'_> {
        RoundMember {
            stealing: &self.stealing,
            me,
            stats: &self.stats,
        }
    }

    /// The party whose jobs the thread with index `me` may offer: that of
    /// the guest's call it takes part in, or [`ROUND`].
    pub(super) fn party_of(&self, me: usize) -> usize {
        match me.checked_sub(self.participants()) {
            None => ROUND,
            Some(lane) => self.guests.party_of(lane),
        }
    }

    /// The index of the current thread if it may offer jobs of `party`.
    fn index_in(&self, party: usize) -> Option<usize> {
        context::current()
            .filter(|participant| participant.is_in(self))
            .map(|participant| participant.index)
            .filter(|&me| self.party_of(me) == party)
    }

    /// Offers `task`, which belongs to `party`, on the deque of the current
    /// thread. Returns `false` if the deque is full or the thread does not
    /// take part in `party`.
    pub(super) fn offer_task(&self, party: usize, task: *const JobHeader) -> bool {
        let Some(me) = self.index_in(party) else {
            return false;
        };
        let offered = self.deque(me).push(task);
        if offered {
            self.announce_tasks(me);
        }
        offered
    }

    /// Like [`offer_task`](Self::offer_task) for up to `limit` tasks from
    /// the front of `tasks`, as far as there is room. Returns `false` if it
    /// took none.
    pub(super) fn offer_tasks(
        &self,
        party: usize,
        tasks: &mut VecDeque<*const JobHeader>,
        limit: usize,
    ) -> bool {
        let Some(me) = self.index_in(party) else {
            return false;
        };
        let deque = self.deque(me);
        let offered = tasks
            .iter()
            .take(limit)
            .take_while(|&&task| deque.push(task))
            .count();
        tasks.drain(..offered);
        if offered > 0 {
            self.announce_tasks(me);
        }
        offered > 0
    }

    fn announce_tasks(&self, me: usize) {
        match me.checked_sub(self.participants()) {
            None => self.round_member(me).announce_job(),
            Some(lane) => GuestMember::new(self, lane).announce_job(),
        }
    }

    /// Whether the current thread takes part in `party` and has nothing left
    /// on its deque.
    pub(super) fn needs_tasks(&self, party: usize) -> bool {
        self.index_in(party)
            .is_some_and(|me| !self.deque(me).has_entries())
    }

    /// Wakes the threads of `party` that wait for a job, after something
    /// they wait for has changed.
    pub(super) fn notify(&self, party: usize) {
        if party == ROUND {
            self.stealing.wake_sleepers();
        } else {
            self.guests.activity(party).notify_sleepers();
        }
    }

    /// Position of the deque of the thread with index `me`, for
    /// [`help_until`](Self::help_until).
    pub(super) fn mark(&self, me: usize) -> isize {
        self.deque(me).mark()
    }

    /// Runs jobs as the thread with index `me` until `done()`; see
    /// [`stealing::help_until`].
    pub(super) fn help_until(
        &self,
        me: usize,
        mark: isize,
        done: impl Fn() -> bool,
        backlog: &impl Backlog,
    ) {
        match me.checked_sub(self.participants()) {
            None => stealing::help_until(&self.round_member(me), self.spin, mark, done, backlog),
            Some(lane) => {
                let member = GuestMember::new(self, lane);
                stealing::help_until(&member, self.spin, mark, done, backlog);
            }
        }
    }

    /// The participants on the same NUMA node as `index`.
    pub(crate) fn node_peers(&self, index: usize) -> core::ops::Range<usize> {
        self.nodes.peers(index)
    }

    /// Asks the workers to exit. They do so once they observe the signal.
    pub(crate) fn terminate(&self) {
        self.terminate.store(true, Ordering::Release);
        self.signal.advance();
        self.background.terminate();
        // Workers released from the last round may still sleep there.
        self.stealing.wake_sleepers();
    }

    pub(super) fn is_terminated(&self) -> bool {
        self.terminate.load(Ordering::Acquire)
    }

    /// The thread that stands in for the caller, once it was needed.
    pub(super) fn stand_in(&self) -> Option<JoinHandle<()>> {
        self.background.take_stand_in()
    }

    /// The number of the last round published.
    pub(super) fn round(&self) -> u32 {
        self.round.number.load(Ordering::Acquire)
    }

    /// Main loop of worker thread `index` (1-based; 0 is the submitter).
    pub(crate) fn worker_main(&self, index: usize) {
        context::mark_worker_thread(self, index);
        // The last round this worker is done with.
        let mut seen = 0;
        let mut epoch = 0;
        loop {
            let round = self.round();
            if round != seen {
                seen = self.attend(index, round);
                continue;
            }
            // Tasks spawned before the pool was dropped still run. The flag
            // first: whoever set it had spawned its tasks before.
            if self.is_terminated() && !self.background.has_tasks() {
                return;
            }
            if self.want_help() {
                match self.help_guest(index, Place::Between(seen)) {
                    Place::Between(round) => seen = round,
                    Place::Inside(_) => unreachable!("joined a round while away"),
                }
                continue;
            }
            let idle = IdleTimer::start();
            epoch = self.signal.wait_for_change(epoch, self.spin, || {
                // The wake-up for the shutdown may be behind this worker
                // already, if it stayed on for a task that another
                // thread then took.
                self.want_help() || self.is_terminated()
            });
            self.stats.of(index).idle(idle);
        }
    }

    /// Takes part in `round`, which worker `index` has just seen. Returns
    /// the last round it is done with.
    fn attend(&self, index: usize, round: u32) -> u32 {
        // SAFETY: we observed the new round with acquire ordering, so the
        // submitter's write of `job` is visible and, per the protocol on
        // `Round::job`, not concurrent with this read.
        let job = unsafe { *self.round.job.get() };
        // Relaxed: published together with `job` by the round's number.
        let active = self.round.active.load(Ordering::Relaxed);
        if index >= active {
            // Outside this call's thread budget: sit the round out.
            self.latch.count_down(index);
            return round;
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
        match self.finish_as_worker(index, round) {
            Finish::Done => self.latch.count_down(index),
            Finish::Last => {
                self.latch.count_down(index);
                // Touches only the registry, so it is fine if the
                // submitter has returned or started another round.
                self.stealing.wake_sleepers();
            }
            Finish::CountedOut(last) => return last,
        }
        round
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

    /// Runs `job(i)` on the participants `i` in `0..active`, at most once
    /// each, with `i == 0` on the calling thread, and returns when all calls
    /// have finished. Participants at or above `active` do no work this
    /// round.
    ///
    /// A participant that is busy with a guest's job until the caller has
    /// finished `job(0)` is left out, so `job` must share out its work
    /// dynamically: when `job(0)` returns, all of it must be done or claimed
    /// by a participant that has started.
    ///
    /// If any participant panics, the first panic is resumed here after all
    /// participants have finished.
    pub(crate) fn run<F: Fn(usize) + Sync>(&self, active: usize, job: &F) {
        self.run_round(active, 1, job);
    }

    /// Like [`run`](Self::run), but runs `job(i)` exactly once for every `i`
    /// in `0..active`, waiting for participants that are busy with a guest's
    /// job.
    pub(crate) fn run_on_all<F: Fn(usize) + Sync>(&self, active: usize, job: &F) {
        self.run_round(active, active, job);
    }

    /// Runs a round that participants from `optional` on may miss.
    fn run_round<F: Fn(usize) + Sync>(&self, active: usize, optional: usize, job: &F) {
        let registry = self.registry;
        debug_assert!((1..=registry.participants()).contains(&active));
        // SAFETY: we hold the submit lock, and the previous round ended with
        // `latch.wait()`, so no worker is reading `job` (see `Round::job`).
        unsafe { *registry.round.job.get() = Some(JobRef::new(job)) };
        registry.latch.reset(1..registry.participants());
        registry.round.active.store(active, Ordering::Relaxed);
        registry.attendance.begin_round();
        registry.stealing.reset_round(active);
        // Only submitters write it, under the submit lock.
        let round = registry
            .round
            .number
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        registry.round.number.store(round, Ordering::Release);
        if registry.deferred_wake.swap(false, Ordering::Relaxed) {
            registry.stealing.wake_sleepers();
        }
        registry.signal.advance();

        let own = {
            let _nested = NestedGuard::enter(registry, 0);
            registry.stats.of(0).round();
            let started = Instant::now();
            let own = panic::catch_unwind(AssertUnwindSafe(|| job(0)));
            registry
                .attendance
                .excuse_absent(optional.max(1), round, |index| {
                    if index < active {
                        // Never the last arrival: our own is still to come.
                        registry.stealing.arrive(index);
                    }
                    registry.latch.count_down(index);
                });
            if registry.finish_as_submitter(started) == Finish::Last {
                // Sleepers are released below and woken at the next round
                // or on shutdown, off this call's critical path.
                registry.deferred_wake.store(true, Ordering::Relaxed);
            }
            own
        };
        // Workers with nothing left to do in the round need not be waited for.
        registry
            .attendance
            .release_idle(round, |index| registry.latch.count_down(index));

        // Must wait even if our own share panicked: workers still borrow `job`.
        registry.latch.wait(registry.spin);
        // SAFETY: every worker has counted down, so none is reading `job`.
        unsafe { *registry.round.job.get() = None };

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
/// submitter ([`Attendance::release_idle`]) and may be woken only by the
/// next round or by shutdown. The models with a guest check the two promises
/// made to callers that share a pool: the first never waits for the other's
/// jobs, and a worker with nothing to do always finds them. A lost wake-up
/// shows up as a deadlock.
/// `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use std::sync::Arc;

    use loom::sync::Notify;
    use loom::sync::atomic::{AtomicUsize, Ordering};
    use loom::thread;

    use super::{Background, Registry, ThreadPool};
    use crate::sync::{Groups, SpinPolicy};

    /// Threads go straight to sleep whenever they have nothing to do.
    const NO_SPIN: SpinPolicy = SpinPolicy {
        spin: std::time::Duration::ZERO,
        yields: 0,
    };

    /// Without a stand-in, unless the model runs one.
    fn new_registry(threads: usize) -> Arc<Registry> {
        Registry::new(
            threads,
            NO_SPIN,
            Groups::single(threads),
            Background::default(),
        )
    }

    /// Runs one round per entry of `rounds`, with that many of the
    /// `threads` participants, then shuts the pool down. Every participant
    /// must run in every round it belongs to. `preemptions` bounds how often
    /// loom may interrupt a thread that could go on, which keeps each model
    /// to seconds.
    fn check_rounds(threads: usize, rounds: &'static [usize], preemptions: usize) {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(preemptions);
        model.check(move || {
            let registry = new_registry(threads);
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
                pool.registry().begin().run(active, &|_| {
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

    /// Runs `call` as a guest's call on a pool with one worker, then shuts
    /// the pool down. `call` gets the pool and its thread's index.
    ///
    /// One thread is the guest and, if `call` runs rounds, their submitter.
    /// That leaves far fewer interleavings than two callers, and the worker
    /// still meets the guest's jobs before, during and after the rounds.
    fn check_guest(preemptions: usize, call: impl Fn(&ThreadPool, usize) + Sync + Send + 'static) {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(preemptions);
        model.max_branches = 10_000;
        model.check(move || {
            let registry = new_registry(2);
            let pool = ThreadPool {
                registry: Arc::clone(&registry),
                workers: Vec::new(),
            };
            let worker = {
                let registry = Arc::clone(&registry);
                thread::spawn(move || registry.worker_main(1))
            };
            let guest = registry.guest(2).unwrap();
            guest.run(|me| call(&pool, me));
            drop(guest);
            // Asks the worker to exit.
            drop(pool);
            worker.join().unwrap();
        });
    }

    /// Runs one round on up to two participants and checks who took part:
    /// the caller, and the worker if it is within `active`, which only a
    /// round `on_all` may insist on.
    fn run_round_that_workers_may_miss(pool: &ThreadPool, active: usize, on_all: bool) {
        let calls = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let count = |index: usize| {
            calls[index].fetch_add(1, Ordering::Relaxed);
        };
        let session = pool.registry().begin();
        if on_all {
            session.run_on_all(active, &count);
        } else {
            session.run(active, &count);
        }
        let [caller, worker] = calls.map(|calls| calls.load(Ordering::Relaxed));
        assert_eq!(caller, 1);
        assert!(worker < active && (worker == active - 1 || !on_all));
    }

    /// Runs `rounds` (see [`check_rounds`]) while a guest offers a job that
    /// cannot finish before they are over: if a round ever waited for a
    /// worker that runs it, that would be a deadlock.
    fn check_rounds_never_wait_for_a_guests_job(rounds: &'static [usize], preemptions: usize) {
        check_guest(preemptions, move |pool, me| {
            let rounds_over = Notify::new();
            let run_rounds = || {
                for &active in rounds {
                    run_round_that_workers_may_miss(pool, active, false);
                }
                rounds_over.notify();
            };
            pool.registry().join(me, run_rounds, || rounds_over.wait());
        });
    }

    #[test]
    fn a_round_never_waits_for_a_guests_job() {
        check_rounds_never_wait_for_a_guests_job(&[2], 2);
    }

    #[test]
    fn a_worker_may_miss_rounds_while_it_helps_a_guest() {
        check_rounds_never_wait_for_a_guests_job(&[2, 2], 2);
    }

    #[test]
    fn a_worker_beyond_the_budget_may_help_a_guest() {
        check_rounds_never_wait_for_a_guests_job(&[1, 2], 2);
    }

    #[test]
    fn a_round_for_all_waits_for_a_worker_that_helps_a_guest() {
        check_guest(2, |pool, me| {
            let run_rounds = || {
                run_round_that_workers_may_miss(pool, 2, true);
                run_round_that_workers_may_miss(pool, 2, true);
            };
            let ((), helped) = pool.registry().join(me, run_rounds, || 7);
            assert_eq!(helped, 7);
        });
    }

    /// The guest is stuck until the worker takes its job, so a worker that
    /// slept through the offer would be a deadlock.
    #[test]
    fn a_worker_between_rounds_joins_a_guest() {
        check_guest(2, |pool, me| {
            let taken = Notify::new();
            pool.registry().join(me, || taken.wait(), || taken.notify());
        });
    }

    /// As above, while the submitter's share of a round goes on.
    #[test]
    fn a_worker_done_with_its_share_joins_a_guest() {
        check_guest(2, |pool, me| {
            let taken = Notify::new();
            let run_round = || {
                pool.registry().begin().run(2, &|index| {
                    if index == 0 {
                        taken.wait();
                    }
                });
            };
            pool.registry().join(me, run_round, || taken.notify());
        });
    }

    /// The guest comes while the round goes on, when the worker may already
    /// be asleep in it.
    #[test]
    fn a_worker_asleep_in_a_round_joins_a_guest() {
        check_guest(2, |pool, me| {
            let taken = Notify::new();
            pool.registry().begin().run(2, &|index| {
                if index == 0 {
                    pool.registry().join(me, || taken.wait(), || taken.notify());
                }
            });
        });
    }

    /// Spawns `tasks` that spawn one task each, then calls `op`, and checks
    /// that all of them have run at the end.
    fn check_scope(pool: &ThreadPool, tasks: usize, op: impl FnOnce() + Send) {
        let ran = AtomicUsize::new(0);
        pool.scope(|s| {
            for _ in 0..tasks {
                s.spawn(|s| {
                    ran.fetch_add(1, Ordering::Relaxed);
                    s.spawn(|_| {
                        ran.fetch_add(1, Ordering::Relaxed);
                    });
                });
            }
            op();
        });
        assert_eq!(ran.load(Ordering::Relaxed), 2 * tasks);
    }

    /// The scope's thread and the worker sleep as soon as they find nothing,
    /// so a task that nobody hears of would be a deadlock, and so would the
    /// end of the last one.
    #[test]
    fn a_scope_in_a_round_runs_every_task() {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(2);
        model.max_branches = 10_000;
        model.check(|| {
            let registry = new_registry(2);
            let pool = ThreadPool {
                registry: Arc::clone(&registry),
                workers: Vec::new(),
            };
            let worker = {
                let registry = Arc::clone(&registry);
                thread::spawn(move || registry.worker_main(1))
            };
            check_scope(&pool, 2, || ());
            // Asks the worker to exit.
            drop(pool);
            worker.join().unwrap();
        });
    }

    #[test]
    fn a_guests_scope_runs_every_task() {
        check_guest(1, |pool, _| check_scope(pool, 2, || ()));
    }

    /// The deque holds two tasks, so the third goes through the backlog.
    #[test]
    fn a_scope_runs_the_tasks_in_its_backlog() {
        check_guest(0, |pool, _| check_scope(pool, 3, || ()));
    }

    /// The pool wants the worker back while it runs the guest's tasks, so it
    /// may have to return one to the scope.
    #[test]
    fn a_worker_may_hand_back_a_guests_task() {
        check_guest(1, |pool, _| {
            check_scope(pool, 1, || run_round_that_workers_may_miss(pool, 2, false));
        });
    }

    /// Two callers on two threads: one gets the pool, one is a guest.
    #[test]
    fn a_round_and_a_guests_join_run_side_by_side() {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(1);
        model.max_branches = 10_000;
        model.check(|| {
            let registry = new_registry(2);
            let pool = Arc::new(ThreadPool {
                registry: Arc::clone(&registry),
                workers: Vec::new(),
            });
            let worker = {
                let registry = Arc::clone(&registry);
                thread::spawn(move || registry.worker_main(1))
            };
            let guest = {
                let pool = Arc::clone(&pool);
                thread::spawn(move || {
                    let guest = pool.registry().guest(2).unwrap();
                    let results = guest.run(|me| pool.registry().join(me, || 1, || 2));
                    assert_eq!(results, (1, 2));
                })
            };
            run_round_that_workers_may_miss(&pool, 2, false);
            guest.join().unwrap();
            // Asks the worker to exit.
            drop(pool);
            worker.join().unwrap();
        });
    }

    /// Runs `call` on a pool with one worker and, if there is to be one, a
    /// stand-in, then shuts the pool down.
    fn check_tasks(
        preemptions: usize,
        stand_in: bool,
        call: impl Fn(&ThreadPool) + Sync + Send + 'static,
    ) {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(preemptions);
        model.max_branches = 10_000;
        model.check(move || {
            let registry = new_registry(2);
            let pool = ThreadPool {
                registry: Arc::clone(&registry),
                workers: Vec::new(),
            };
            let worker = {
                let registry = Arc::clone(&registry);
                thread::spawn(move || registry.worker_main(1))
            };
            let stand_in = stand_in.then(|| {
                let registry = Arc::clone(&registry);
                thread::spawn(move || registry.stand_in_main())
            });
            call(&pool);
            // Asks the threads to exit.
            drop(pool);
            worker.join().unwrap();
            if let Some(stand_in) = stand_in {
                stand_in.join().unwrap();
            }
        });
    }

    /// The caller is stuck until the task has run, so a worker that slept
    /// through it would be a deadlock.
    #[test]
    fn a_worker_between_rounds_runs_a_task() {
        check_tasks(3, false, |pool| {
            for _ in 0..2 {
                let ran = Arc::new(Notify::new());
                let notify = Arc::clone(&ran);
                pool.spawn(move || notify.notify());
                ran.wait();
            }
        });
    }

    /// As above, when the worker may already be asleep in a round.
    #[test]
    fn a_worker_asleep_in_a_round_runs_a_task() {
        check_tasks(2, false, |pool| {
            pool.registry().begin().run(2, &|index| {
                if index == 0 {
                    let ran = Arc::new(Notify::new());
                    let notify = Arc::clone(&ran);
                    pool.spawn(move || notify.notify());
                    ran.wait();
                }
            });
        });
    }

    /// The task cannot finish before the rounds are over.
    #[test]
    fn a_round_never_waits_for_a_task() {
        check_tasks(2, false, |pool| {
            let rounds_over = Arc::new(Notify::new());
            let wait = Arc::clone(&rounds_over);
            pool.spawn(move || wait.wait());
            run_round_that_workers_may_miss(pool, 2, false);
            run_round_that_workers_may_miss(pool, 2, false);
            rounds_over.notify();
        });
    }

    #[test]
    fn tasks_run_before_the_pool_is_gone() {
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        check_tasks(1, true, move |pool| {
            let before = ran.swap(0, std::sync::atomic::Ordering::Relaxed);
            assert!(before == 0 || before == 2);
            for _ in 0..2 {
                let ran = Arc::clone(&ran);
                pool.spawn(move || {
                    ran.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                });
            }
        });
    }

    /// The first task is stuck until the second has run, so both threads
    /// must wake up although the second `spawn` may leave that to others.
    #[test]
    fn two_tasks_wake_two_threads() {
        check_tasks(1, true, |pool| {
            let second = Arc::new(Notify::new());
            let notify = Arc::clone(&second);
            pool.spawn(move || second.wait());
            pool.spawn(move || notify.notify());
        });
    }

    /// The worker may be woken for the task and find the guest's job, which
    /// is stuck until the task has run.
    #[test]
    fn a_worker_that_helps_a_guest_passes_the_task_on() {
        check_tasks(0, true, |pool| {
            let ran = Arc::new(Notify::new());
            let notify = Arc::clone(&ran);
            let guest = pool.registry().guest(2).unwrap();
            guest.run(|me| {
                pool.spawn(move || notify.notify());
                pool.registry().join(me, || (), || ran.wait());
            });
        });
    }
}
