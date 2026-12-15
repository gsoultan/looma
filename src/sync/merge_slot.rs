// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::cell::UnsafeCell;
use core::hint;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

/// A tiny spin-locked `Option<T>` used to combine per-participant results.
///
/// `std::sync::Mutex` lazily heap-allocates on platforms without futexes
/// (such as macOS), which would make every reduction allocate. The critical
/// sections here are a single `take` or `insert` and never run user code, so
/// a spin lock with a yield fallback is both cheap and safe from deadlock.
pub(crate) struct MergeSlot<T> {
    locked: AtomicBool,
    value: UnsafeCell<Option<T>>,
}

// SAFETY: `value` is only accessed while `locked` is held (or through
// `into_inner`, which owns the slot), so at most one thread touches it at a
// time; values only move between threads, which `T: Send` allows.
unsafe impl<T: Send> Sync for MergeSlot<T> {}

impl<T> MergeSlot<T> {
    pub(crate) const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(None),
        }
    }

    /// Stores `value` if the slot is empty; otherwise takes out the stored
    /// value and returns it alongside `value` so the caller can combine them
    /// outside the lock and try again.
    pub(crate) fn put_or_take(&self, value: T) -> Result<(), (T, T)> {
        self.lock();
        // SAFETY: we hold the lock, so no other thread accesses `value`.
        let slot = unsafe { &mut *self.value.get() };
        let result = match slot.take() {
            None => {
                *slot = Some(value);
                Ok(())
            }
            Some(stored) => Err((stored, value)),
        };
        self.locked.store(false, Ordering::Release);
        result
    }

    pub(crate) fn into_inner(self) -> Option<T> {
        self.value.into_inner()
    }

    fn lock(&self) {
        let mut spins = 0u32;
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            if spins < 64 {
                spins += 1;
                hint::spin_loop();
            } else {
                // The holder may have been preempted; let it run.
                thread::yield_now();
            }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::MergeSlot;

    #[test]
    fn combines_all_values() {
        let slot = MergeSlot::new();
        std::thread::scope(|scope| {
            for i in 1..=8u64 {
                let slot = &slot;
                scope.spawn(move || {
                    let mut value = i;
                    while let Err((stored, mine)) = slot.put_or_take(value) {
                        value = stored + mine;
                    }
                });
            }
        });
        assert_eq!(slot.into_inner(), Some(36));
    }
}
