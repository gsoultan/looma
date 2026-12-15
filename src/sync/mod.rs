// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Low-level synchronization building blocks.
//!
//! Everything here is allocation-free once constructed:
//!
//! * [`CachePadded`] keeps hot atomics on their own cache lines.
//! * [`EpochSignal`] wakes every worker with one store plus, only when
//!   somebody is actually asleep, one `futex_wake`.
//! * [`CountLatch`] lets the submitting thread wait for the workers to finish.
//! * [`MergeSlot`] combines per-thread results without `std::sync::Mutex`,
//!   which allocates on some platforms.

mod cache_padded;
mod futex;
mod latch;
mod merge_slot;
mod signal;
mod spin;

pub(crate) use cache_padded::CachePadded;
pub(crate) use latch::CountLatch;
pub(crate) use merge_slot::MergeSlot;
pub(crate) use signal::EpochSignal;
pub(crate) use spin::SpinPolicy;

/// Atomics used by code that is model-checked with [loom](https://docs.rs/loom).
///
/// Only the lock-free scheduler structures go through this shim: the parking
/// primitives rely on `futex`, which loom cannot model.
pub(crate) mod atomic {
    #[cfg(all(test, loom))]
    pub(crate) use loom::sync::atomic::{AtomicIsize, AtomicPtr, AtomicU64, Ordering, fence};
    #[cfg(not(all(test, loom)))]
    pub(crate) use std::sync::atomic::{AtomicIsize, AtomicPtr, AtomicU64, Ordering, fence};
}
