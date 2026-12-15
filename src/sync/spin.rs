// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::hint;
use std::thread;
use std::time::{Duration, Instant};

/// How long a thread busy-waits before it falls asleep in the kernel.
///
/// Spinning keeps back-to-back parallel calls cheap (no syscall on either
/// side), while the bounded budget keeps idle pools from burning CPU.
///
/// The budget is wall-clock time rather than an iteration count because the
/// cost of one `pause` instruction varies by more than 10x across CPUs, and
/// even more under hypervisors that trap spin loops.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpinPolicy {
    /// Maximum time spent in the `spin_loop` phase.
    pub(crate) spin: Duration,
    /// Calls to `thread::yield_now` after spinning, before parking.
    pub(crate) yields: u32,
}

/// `spin_loop` iterations between two clock reads.
const SPINS_PER_CLOCK_CHECK: u32 = 32;

impl SpinPolicy {
    /// Busy-waits until `done` returns `true` or the budget runs out.
    ///
    /// Returns `true` if the condition was met.
    #[inline]
    pub(crate) fn spin_until(self, mut done: impl FnMut() -> bool) -> bool {
        if done() {
            return true;
        }
        if !self.spin.is_zero() {
            let start = Instant::now();
            loop {
                for _ in 0..SPINS_PER_CLOCK_CHECK {
                    hint::spin_loop();
                    if done() {
                        return true;
                    }
                }
                if start.elapsed() >= self.spin {
                    break;
                }
            }
        }
        for _ in 0..self.yields {
            thread::yield_now();
            if done() {
                return true;
            }
        }
        false
    }
}
