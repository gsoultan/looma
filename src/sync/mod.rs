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

mod arrivals;
mod cache_padded;
mod futex;
mod latch;
mod merge_slot;
mod signal;
mod spin;

pub(crate) use arrivals::{Arrivals, Groups};
pub(crate) use cache_padded::CachePadded;
pub(crate) use latch::CountLatch;
pub(crate) use merge_slot::MergeSlot;
pub(crate) use signal::EpochSignal;
pub(crate) use spin::SpinPolicy;

/// Loom's under loom, which has to know about every lock that threads may
/// be switched under.
#[cfg(all(test, loom))]
pub(crate) use loom::sync::{Mutex, MutexGuard};
#[cfg(not(all(test, loom)))]
pub(crate) use std::sync::{Mutex, MutexGuard};

/// Atomics used by code that is model-checked with [loom](https://docs.rs/loom).
///
/// The lock-free scheduler structures and the sleep and wake-up primitives
/// ([`EpochSignal`], [`CountLatch`]) go through this shim. Under loom,
/// `futex` is replaced by a model built on loom's mutex and condition
/// variable.
pub(crate) mod atomic {
    /// A `SeqCst` fence under loom only.
    ///
    /// The sleep and wake-up handshakes are Dekker-style: `SeqCst`
    /// read-modify-writes and loads on two different atomics, which the
    /// memory model puts in one total order. loom treats `SeqCst` accesses as
    /// acquire/release and would report false deadlocks, so the loom build
    /// adds the fence that `SeqCst` accesses already imply. A real fence here
    /// costs about 20% on back-to-back small calls, so release builds skip it.
    #[inline(always)]
    pub(crate) fn seq_cst_fence_for_loom() {
        #[cfg(all(test, loom))]
        fence(Ordering::SeqCst);
    }

    #[cfg(all(test, loom))]
    pub(crate) use loom::sync::atomic::{
        AtomicBool, AtomicIsize, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
    };
    #[cfg(not(all(test, loom)))]
    pub(crate) use std::sync::atomic::{
        AtomicBool, AtomicIsize, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
    };
}
