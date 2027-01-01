// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Tasks that nobody waits for, started with [`ThreadPool::spawn`](super::ThreadPool::spawn).
//!
//! They wait in one queue, first in, first out. Two kinds of threads take
//! them from there:
//!
//! * Workers that the current round leaves idle, or that sit between two
//!   rounds. While a worker runs tasks it is away from the rounds, just as
//!   when it helps a guest (see [`Attendance`](super::attendance::Attendance)),
//!   so no parallel call ever waits for a task.
//! * The *stand-in*, an extra thread started by the first `spawn`. A caller
//!   of the pool counts as one of its threads, but it does not run tasks.
//!   The stand-in does in its place, so that a pool runs as many tasks at a
//!   time as it has threads, even a pool of one thread, which has no workers.
//!
//! A thread runs a task as if it were a guest of the pool: parallel calls
//! inside the task are nested ones that idle workers help with.
//!
//! Waking a thread is expensive, so `spawn` wakes one only if no other is on
//! its way already, and a thread that takes a task while more are queued
//! wakes the next.

use std::any::Any;
use std::collections::VecDeque;
use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, PoisonError};
use std::thread::JoinHandle;

use super::context::NestedGuard;
use super::registry::Registry;
use crate::sync::atomic::{AtomicBool, Ordering, fence};
use crate::sync::{CachePadded, EpochSignal, Mutex, MutexGuard};

/// The box is the only allocation of a `spawn`, once the queue has grown to
/// the number of tasks that wait at a time.
pub(crate) type Task = Box<dyn FnOnce() + Send>;

/// Starts a thread that runs [`Registry::stand_in_main`].
pub(crate) type StartStandIn =
    Box<dyn Fn(Arc<Registry>) -> io::Result<JoinHandle<()>> + Send + Sync>;

/// Called with the payload of a task's panic.
pub(crate) type PanicHandler = dyn Fn(Box<dyn Any + Send>) + Send + Sync;

#[derive(Default)]
struct Queue {
    tasks: VecDeque<Task>,
    /// A thread was woken, or is about to be, since a task was taken last,
    /// and has not taken one yet. Only while `tasks` is not empty.
    waking: bool,
}

#[derive(Default)]
pub(crate) struct Background {
    queue: CachePadded<Mutex<Queue>>,
    /// Whether the queue holds a task, so that looking takes no lock.
    has_tasks: CachePadded<AtomicBool>,
    /// Wakes the stand-in.
    signal: EpochSignal,
    start_stand_in: Option<StartStandIn>,
    started: AtomicBool,
    stand_in: Mutex<Option<JoinHandle<()>>>,
    panic_handler: Option<Arc<PanicHandler>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // No user code runs under these locks.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Background {
    pub(super) fn new(
        start_stand_in: StartStandIn,
        panic_handler: Option<Arc<PanicHandler>>,
    ) -> Self {
        Self {
            start_stand_in: Some(start_stand_in),
            panic_handler,
            ..Self::default()
        }
    }

    #[inline]
    pub(super) fn has_tasks(&self) -> bool {
        self.has_tasks.load(Ordering::Relaxed)
    }

    /// Returns `true` if the caller must wake a thread.
    fn push(&self, task: Task) -> bool {
        let mut queue = lock(&self.queue);
        queue.tasks.push_back(task);
        self.has_tasks.store(true, Ordering::Relaxed);
        !core::mem::replace(&mut queue.waking, true)
    }

    /// Takes the oldest task. Also returns `true` if the caller must wake a
    /// thread for the next one.
    fn pop(&self) -> Option<(Task, bool)> {
        if !self.has_tasks() {
            return None;
        }
        let mut queue = lock(&self.queue);
        let task = queue.tasks.pop_front()?;
        let more = !queue.tasks.is_empty();
        queue.waking = more;
        self.has_tasks.store(more, Ordering::Relaxed);
        Some((task, more))
    }

    /// Runs one task, and deals with its panic.
    fn run(&self, task: Task) {
        let Err(payload) = panic::catch_unwind(AssertUnwindSafe(task)) else {
            return;
        };
        let handled = self.panic_handler.as_ref().is_some_and(|handler| {
            panic::catch_unwind(AssertUnwindSafe(|| handler(payload))).is_ok()
        });
        if !handled {
            eprintln!(
                "looma: a spawned task panicked and no panic handler dealt with it; aborting"
            );
            std::process::abort();
        }
    }

    /// Tells the stand-in that the pool was shut down.
    pub(super) fn terminate(&self) {
        self.signal.advance();
    }

    /// The stand-in's handle, if it was started.
    pub(super) fn take_stand_in(&self) -> Option<JoinHandle<()>> {
        lock(&self.stand_in).take()
    }
}

impl Registry {
    /// Queues `task` for whichever thread is free first.
    pub(crate) fn spawn_task(&self, task: Task) {
        if !self.background.started.load(Ordering::Acquire) {
            self.start_stand_in();
        }
        if self.background.push(task) {
            self.wake_for_task();
        }
    }

    fn start_stand_in(&self) {
        let background = &self.background;
        let Some(start) = &background.start_stand_in else {
            return;
        };
        let mut stand_in = lock(&background.stand_in);
        if background.started.load(Ordering::Relaxed) {
            return;
        }
        match start(self.share()) {
            Ok(thread) => {
                *stand_in = Some(thread);
                background.started.store(true, Ordering::Release);
            }
            // The workers run the tasks. The next `spawn` tries again.
            Err(_) if self.participants() > 1 => {}
            Err(error) => {
                drop(stand_in);
                panic!("looma: failed to start a thread for spawned tasks: {error}");
            }
        }
    }

    /// Wakes one thread that would run a task, if any is asleep. Call it
    /// after queueing a task.
    ///
    /// The woken thread, or one that was just waking up by itself, looks at
    /// the queue before it sleeps again. It may find a guest's job first, and
    /// then it must wake another (see `help_guest`). It may also find a new
    /// round, but the start of a round wakes every thread anyway.
    fn wake_for_task(&self) {
        // Pairs with the fence before any thread sleeps: it sees the task,
        // or the loads below see it.
        fence(Ordering::SeqCst);
        if !self.background.signal.notify_one_after_fence() && !self.signal.notify_one_after_fence()
        {
            self.stealing.wake_idle();
        }
    }

    /// For a thread that saw queued tasks or was woken for one, but has
    /// other work to do.
    pub(super) fn pass_on_tasks(&self) {
        if self.background.has_tasks() {
            self.wake_for_task();
        }
    }

    /// Whether a guest's job or a task waits for an idle worker.
    #[inline]
    pub(super) fn want_help(&self) -> bool {
        self.background.has_tasks() || self.guests.want_help()
    }

    /// Runs queued tasks as the thread with index `index`, a worker that is
    /// away from the rounds or the stand-in (0), until `needed()` or none is
    /// left. Returns `false` if there was none to begin with.
    pub(super) fn run_tasks(&self, index: usize, needed: impl Fn() -> bool) -> bool {
        let Some(mut next) = self.background.pop() else {
            return false;
        };
        let lane = self.guests.enter_own(index);
        loop {
            let (task, more) = next;
            if more {
                self.wake_for_task();
            }
            match lane {
                Some(lane) => {
                    let _nested = NestedGuard::enter(self, self.participants() + lane);
                    self.background.run(task);
                }
                // A pool of one thread, where nested calls run inline.
                None => self.handle().install(|| self.background.run(task)),
            }
            if needed() {
                // If tasks are left, a thread is on its way to them.
                break;
            }
            match self.background.pop() {
                Some(task) => next = task,
                None => break,
            }
        }
        if let Some(lane) = lane {
            self.guests.leave(lane);
        }
        true
    }

    /// Main loop of the stand-in.
    pub(super) fn stand_in_main(&self) {
        let mut epoch = 0;
        loop {
            if self.run_tasks(0, || false) {
                continue;
            }
            // In this order: whoever shut the pool down had spawned its
            // tasks before.
            if self.is_terminated() && !self.background.has_tasks() {
                return;
            }
            epoch = self
                .background
                .signal
                .wait_for_change(epoch, self.spin, || {
                    // The second for the same reason as in `worker_main`.
                    self.background.has_tasks() || self.is_terminated()
                });
        }
    }
}
