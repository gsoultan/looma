// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Wait-on-address: sleep until a 32-bit atomic changes, with no crates.
//!
//! The kernel primitive is declared by hand on each platform:
//!
//! * Linux and Android: the `futex` system call (`FUTEX_WAIT_PRIVATE` /
//!   `FUTEX_WAKE_PRIVATE`), made through the C library's `syscall`.
//! * Windows: `WaitOnAddress`, `WakeByAddressSingle` and `WakeByAddressAll`
//!   from `synchronization.lib` (Windows 8 and later).
//! * macOS, iOS and the other Apple targets: `__ulock_wait` and
//!   `__ulock_wake` from `libSystem`, the calls the standard library itself
//!   falls back to.
//!
//! Every other target uses a small fixed table of `Mutex` + `Condvar` pairs
//! hashed by address, so the crate still builds and stays correct there.
//!
//! Under Miri, Linux and Apple targets use the fallback too: Miri only
//! accepts the `libc` crate's own `timespec` type in a `futex` call and
//! does not implement `__ulock_*`. On Windows Miri runs the real calls.
//!
//! `wait` may return spuriously; every caller re-checks its condition.
//! None of these functions allocates or panics.

// Under loom the platform calls are compiled but unused.
#![cfg_attr(all(test, loom), allow(dead_code, unused_imports))]

use std::sync::atomic::AtomicU32;

#[cfg(not(all(test, loom)))]
pub(crate) use imp::{wait, wake_all, wake_one};
#[cfg(all(test, loom))]
pub(crate) use loom_model::{wait, wake_all, wake_one};

/// A model of wait-on-address for loom: one mutex and condition variable
/// for every address. `wait` checks the value under the mutex, and `wake`
/// takes the mutex after the caller changed the value, which gives the
/// same "compare and sleep atomically" guarantee as the kernel. A missing
/// wake-up leaves the waiter blocked, which loom reports as a deadlock.
#[cfg(all(test, loom))]
mod loom_model {
    use loom::sync::atomic::{AtomicU32, Ordering};
    use loom::sync::{Condvar, Mutex};

    loom::lazy_static! {
        static ref LOCK: Mutex<()> = Mutex::new(());
        static ref WOKEN: Condvar = Condvar::new();
    }

    pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
        let guard = LOCK.lock().unwrap();
        if atomic.load(Ordering::SeqCst) == expected {
            drop(WOKEN.wait(guard).unwrap());
        }
    }

    pub(crate) fn wake_one(_atomic: &AtomicU32) {
        // Waking everyone is a legal (spurious) superset of waking one.
        wake_all(_atomic);
    }

    pub(crate) fn wake_all(_atomic: &AtomicU32) {
        let _guard = LOCK.lock().unwrap();
        WOKEN.notify_all();
    }
}

#[cfg(not(any(
    windows,
    all(target_vendor = "apple", not(miri)),
    all(
        any(target_os = "linux", target_os = "android"),
        not(miri),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "loongarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x",
        )
    )
)))]
use fallback as imp;

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(miri),
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x",
    )
))]
mod imp {
    use super::AtomicU32;
    use std::ffi::{c_int, c_long, c_void};
    use std::ptr;

    const FUTEX_WAIT_PRIVATE: c_int = 128;
    const FUTEX_WAKE_PRIVATE: c_int = 1 | 128;

    unsafe extern "C" {
        // `long syscall(long number, ...)` from the C library std links.
        fn syscall(number: c_long, ...) -> c_long;
    }

    // `SYS_futex` for each architecture this module is compiled for; the
    // others use the portable fallback below.
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: c_long = 202;
    #[cfg(any(target_arch = "x86", target_arch = "arm"))]
    const SYS_FUTEX: c_long = 240;
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64"
    ))]
    const SYS_FUTEX: c_long = 98;
    #[cfg(any(target_arch = "powerpc", target_arch = "powerpc64"))]
    const SYS_FUTEX: c_long = 221;
    #[cfg(target_arch = "s390x")]
    const SYS_FUTEX: c_long = 238;

    /// Sleeps while `*atomic == expected`, or returns spuriously.
    #[inline]
    pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
        // `const struct timespec *`; null means "no timeout".
        let timeout: *mut c_void = ptr::null_mut();
        // SAFETY: `atomic` is a live, aligned 32-bit word for the whole call,
        // which is all FUTEX_WAIT reads; a null timeout means "no timeout".
        // The kernel only compares and sleeps; every error (EAGAIN when the
        // value already changed, EINTR) is a legal spurious return.
        unsafe {
            syscall(
                SYS_FUTEX,
                atomic.as_ptr(),
                FUTEX_WAIT_PRIVATE,
                expected,
                timeout,
            );
        }
    }

    /// Wakes one thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_one(atomic: &AtomicU32) {
        // SAFETY: as in `wait`; FUTEX_WAKE only uses the address as a key.
        unsafe {
            syscall(SYS_FUTEX, atomic.as_ptr(), FUTEX_WAKE_PRIVATE, 1 as c_int);
        }
    }

    /// Wakes every thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_all(atomic: &AtomicU32) {
        // SAFETY: as in `wake_one`.
        unsafe {
            syscall(SYS_FUTEX, atomic.as_ptr(), FUTEX_WAKE_PRIVATE, c_int::MAX);
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::AtomicU32;
    use std::ffi::c_void;

    const INFINITE: u32 = u32::MAX;

    #[link(name = "synchronization")]
    unsafe extern "system" {
        fn WaitOnAddress(
            address: *const c_void,
            compare: *const c_void,
            size: usize,
            milliseconds: u32,
        ) -> i32;
        fn WakeByAddressSingle(address: *const c_void);
        fn WakeByAddressAll(address: *const c_void);
    }

    /// Sleeps while `*atomic == expected`, or returns spuriously.
    #[inline]
    pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
        // SAFETY: both pointers name live, aligned 4-byte values for the
        // whole call; the OS only reads them. A FALSE return is a legal
        // spurious wake-up.
        unsafe {
            WaitOnAddress(
                atomic.as_ptr().cast(),
                (&raw const expected).cast(),
                4,
                INFINITE,
            );
        }
    }

    /// Wakes one thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_one(atomic: &AtomicU32) {
        // SAFETY: the address is only used as a key.
        unsafe { WakeByAddressSingle(atomic.as_ptr().cast()) }
    }

    /// Wakes every thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_all(atomic: &AtomicU32) {
        // SAFETY: the address is only used as a key.
        unsafe { WakeByAddressAll(atomic.as_ptr().cast()) }
    }
}

#[cfg(all(target_vendor = "apple", not(miri)))]
mod imp {
    use super::AtomicU32;
    use std::ffi::{c_int, c_void};

    const UL_COMPARE_AND_WAIT: u32 = 1;
    const ULF_WAKE_ALL: u32 = 0x0000_0100;
    const ULF_NO_ERRNO: u32 = 0x0100_0000;

    unsafe extern "C" {
        // libSystem, available since macOS 10.12 / iOS 10 (both older than
        // Rust's minimum supported Apple OS versions).
        fn __ulock_wait(operation: u32, address: *mut c_void, value: u64, timeout_us: u32)
        -> c_int;
        fn __ulock_wake(operation: u32, address: *mut c_void, wake_value: u64) -> c_int;
    }

    /// Sleeps while `*atomic == expected`, or returns spuriously.
    #[inline]
    pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
        // SAFETY: `atomic` is a live, aligned 32-bit word for the whole
        // call; a zero timeout means "no timeout". Errors are spurious
        // returns.
        unsafe {
            __ulock_wait(
                UL_COMPARE_AND_WAIT | ULF_NO_ERRNO,
                atomic.as_ptr().cast(),
                u64::from(expected),
                0,
            );
        }
    }

    /// Wakes one thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_one(atomic: &AtomicU32) {
        // SAFETY: the address is only used as a key.
        unsafe {
            __ulock_wake(
                UL_COMPARE_AND_WAIT | ULF_NO_ERRNO,
                atomic.as_ptr().cast(),
                0,
            );
        }
    }

    /// Wakes every thread sleeping in [`wait`] on `atomic`.
    #[inline]
    pub(crate) fn wake_all(atomic: &AtomicU32) {
        // SAFETY: the address is only used as a key.
        unsafe {
            __ulock_wake(
                UL_COMPARE_AND_WAIT | ULF_WAKE_ALL | ULF_NO_ERRNO,
                atomic.as_ptr().cast(),
                0,
            );
        }
    }
}

#[cfg(any(
    test,
    not(any(
        windows,
        all(target_vendor = "apple", not(miri)),
        all(
            any(target_os = "linux", target_os = "android"),
            not(miri),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "riscv64",
                target_arch = "loongarch64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "s390x",
            )
        )
    ))
))]
mod fallback {
    //! Portable fallback: a fixed table of `Mutex` + `Condvar` buckets.
    //!
    //! A waiter checks the value with its bucket locked and sleeps on the
    //! condition variable, which releases the lock atomically. A waker locks
    //! the same bucket after the value changed, so it cannot slip in between
    //! the check and the sleep: no wake-up is lost.

    use super::AtomicU32;
    use std::sync::atomic::Ordering;
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

    const BUCKETS: usize = 64;

    struct Bucket {
        lock: Mutex<()>,
        sleepers: Condvar,
    }

    static TABLE: [Bucket; BUCKETS] = [const {
        Bucket {
            lock: Mutex::new(()),
            sleepers: Condvar::new(),
        }
    }; BUCKETS];

    fn bucket(atomic: &AtomicU32) -> &'static Bucket {
        // Fibonacci hashing of the word address.
        let address = atomic.as_ptr() as usize >> 2;
        #[allow(clippy::cast_possible_truncation)]
        let hash = address.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize);
        &TABLE[hash >> (usize::BITS - BUCKETS.trailing_zeros())]
    }

    fn lock(bucket: &Bucket) -> MutexGuard<'_, ()> {
        // The lock guards no data, so a poisoned lock is still usable.
        bucket.lock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sleeps while `*atomic == expected`, or returns spuriously.
    pub(crate) fn wait(atomic: &AtomicU32, expected: u32) {
        let bucket = bucket(atomic);
        let guard = lock(bucket);
        if atomic.load(Ordering::SeqCst) == expected {
            drop(
                bucket
                    .sleepers
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }
    }

    /// Wakes one thread sleeping in [`wait`] on `atomic`.
    ///
    /// Buckets are shared between addresses, so this wakes every sleeper
    /// in the bucket; the others see a spurious wake-up.
    pub(crate) fn wake_one(atomic: &AtomicU32) {
        wake_all(atomic);
    }

    /// Wakes every thread sleeping in [`wait`] on `atomic`.
    pub(crate) fn wake_all(atomic: &AtomicU32) {
        let bucket = bucket(atomic);
        drop(lock(bucket));
        bucket.sleepers.notify_all();
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::AtomicU32;
    use std::sync::atomic::Ordering;
    use std::thread;

    /// Two threads hand a token back and forth, each sleeping until the
    /// other's store. A lost wake-up hangs the test.
    fn ping_pong(wait: fn(&AtomicU32, u32), wake_one: fn(&AtomicU32), wake_all: fn(&AtomicU32)) {
        const ROUNDS: u32 = if cfg!(miri) { 20 } else { 2_000 };
        let turn = AtomicU32::new(0);
        thread::scope(|scope| {
            scope.spawn(|| {
                for round in 0..ROUNDS {
                    while turn.load(Ordering::Acquire) != 2 * round + 1 {
                        wait(&turn, 2 * round);
                    }
                    turn.store(2 * round + 2, Ordering::Release);
                    wake_all(&turn);
                }
            });
            for round in 0..ROUNDS {
                turn.store(2 * round + 1, Ordering::Release);
                wake_one(&turn);
                while turn.load(Ordering::Acquire) != 2 * round + 2 {
                    wait(&turn, 2 * round + 1);
                }
            }
        });
    }

    #[test]
    fn os_wait_and_wake() {
        ping_pong(super::wait, super::wake_one, super::wake_all);
    }

    #[test]
    fn fallback_wait_and_wake() {
        ping_pong(
            super::fallback::wait,
            super::fallback::wake_one,
            super::fallback::wake_all,
        );
    }

    #[test]
    fn wait_returns_when_value_differs() {
        let word = AtomicU32::new(7);
        super::wait(&word, 3);
        super::fallback::wait(&word, 3);
    }
}
