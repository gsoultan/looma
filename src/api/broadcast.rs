// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use crate::pool::{self, ThreadPool};

/// Identifies the participant running a [`broadcast`](ThreadPool::broadcast)
/// closure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BroadcastContext {
    index: usize,
    num_participants: usize,
}

impl BroadcastContext {
    /// Index of this participant, in `0..num_participants()`. The calling
    /// thread is always index 0.
    #[must_use]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Number of participants running the closure.
    #[must_use]
    pub fn num_participants(&self) -> usize {
        self.num_participants
    }
}

impl ThreadPool {
    /// Runs `f` once on every participating thread and waits for all of them.
    ///
    /// Useful for per-thread setup or for hand-rolled SPMD kernels. Called
    /// from inside a parallel closure, `f` runs once, on the current thread,
    /// with `num_participants() == 1`.
    pub fn broadcast<F>(&self, f: F)
    where
        F: Fn(BroadcastContext) + Sync,
    {
        let num_participants = self.parallelism();
        if num_participants == 1 {
            // Installed so calls made inside `f` use this pool.
            self.install(|| {
                f(BroadcastContext {
                    index: 0,
                    num_participants,
                });
            });
            return;
        }
        self.registry()
            .begin(self)
            .run_on_all(num_participants, &|index| {
                f(BroadcastContext {
                    index,
                    num_participants,
                });
            });
    }
}

/// Runs `f` once on every thread of the current pool.
///
/// See [`ThreadPool::broadcast`].
pub fn broadcast<F>(f: F)
where
    F: Fn(BroadcastContext) + Sync,
{
    pool::with_current(|pool| pool.broadcast(f));
}
