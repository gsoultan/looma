// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Core pinning for the `affinity` feature, with the OS calls declared by
//! hand instead of pulled in from a crate.
//!
//! * Linux and Android: `sched_getaffinity` / `sched_setaffinity`, so only
//!   the CPUs this process may run on are used.
//! * Windows: `GetProcessAffinityMask` / `SetThreadAffinityMask` (the
//!   first 64 logical processors of the process's processor group).
//! * macOS: `thread_policy_set` with `THREAD_AFFINITY_POLICY`, a scheduling
//!   hint that Apple silicon ignores.
//!
//! Elsewhere, and whenever a call fails, pinning is silently skipped: an
//! unpinned worker is still correct. Nothing here allocates or panics.

/// Up to 1024 CPUs, the size of glibc's `cpu_set_t`.
const WORDS: usize = 16;

/// The CPUs workers may be pinned to, as a bit set.
pub(super) struct Cores {
    set: [u64; WORDS],
    count: usize,
}

impl Cores {
    /// No CPUs: pinning is off.
    pub(super) const fn none() -> Self {
        Self {
            set: [0; WORDS],
            count: 0,
        }
    }

    /// The CPUs the current process may run on; empty if unknown.
    pub(super) fn detect() -> Self {
        let mut cores = Self::none();
        if sys::allowed(&mut cores.set) {
            cores.count = cores
                .set
                .iter()
                .map(|word| word.count_ones() as usize)
                .sum();
        } else {
            cores.set = [0; WORDS];
        }
        cores
    }

    /// Exactly the listed CPUs (duplicates count once, ids past the last
    /// supported CPU are ignored).
    pub(super) fn from_list(cpus: &[usize]) -> Self {
        let mut cores = Self::none();
        for &cpu in cpus {
            if cpu < WORDS * 64 {
                cores.set[cpu / 64] |= 1 << (cpu % 64);
            }
        }
        cores.count = cores
            .set
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum();
        cores
    }

    /// The CPUs in the set, in ascending order.
    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.count).filter_map(|index| self.get(index))
    }

    /// The CPU for worker `index` (wrapping), or `None` when pinning is off.
    pub(super) fn get(&self, index: usize) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let mut skip = index % self.count;
        for (word_index, &word) in self.set.iter().enumerate() {
            let ones = word.count_ones() as usize;
            if skip < ones {
                let mut bits = word;
                for _ in 0..skip {
                    bits &= bits - 1;
                }
                return Some(word_index * 64 + bits.trailing_zeros() as usize);
            }
            skip -= ones;
        }
        None
    }
}

/// Pins the calling thread to `cpu`. Best effort.
pub(super) fn pin_current(cpu: usize) {
    sys::pin(cpu);
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod sys {
    use super::WORDS;
    use std::ffi::c_int;

    unsafe extern "C" {
        fn sched_getaffinity(pid: c_int, size: usize, mask: *mut u64) -> c_int;
        fn sched_setaffinity(pid: c_int, size: usize, mask: *const u64) -> c_int;
    }

    const BYTES: usize = WORDS * 8;

    pub(super) fn allowed(set: &mut [u64; WORDS]) -> bool {
        // SAFETY: `set` is `BYTES` writable bytes; pid 0 is this thread.
        unsafe { sched_getaffinity(0, BYTES, set.as_mut_ptr()) == 0 }
    }

    pub(super) fn pin(cpu: usize) {
        if cpu >= WORDS * 64 {
            return;
        }
        let mut set = [0u64; WORDS];
        set[cpu / 64] = 1 << (cpu % 64);
        // SAFETY: `set` is `BYTES` readable bytes; pid 0 is this thread.
        unsafe {
            sched_setaffinity(0, BYTES, set.as_ptr());
        }
    }
}

#[cfg(all(windows, not(miri)))]
mod sys {
    use super::WORDS;
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
    }

    pub(super) fn allowed(set: &mut [u64; WORDS]) -> bool {
        let mut process = 0usize;
        let mut system = 0usize;
        // SAFETY: both out-pointers name live `usize`s; the pseudo-handle
        // from `GetCurrentProcess` needs no closing.
        let ok = unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &raw mut process, &raw mut system)
        };
        set[0] = process as u64;
        ok != 0
    }

    pub(super) fn pin(cpu: usize) {
        if cpu >= usize::BITS as usize {
            return;
        }
        // SAFETY: the pseudo-handle from `GetCurrentThread` needs no
        // closing; a mask the process may not use makes the call fail.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1 << cpu);
        }
    }
}

#[cfg(all(target_os = "macos", not(miri)))]
mod sys {
    use super::WORDS;
    use std::ffi::{c_int, c_void};

    const THREAD_AFFINITY_POLICY: c_int = 4;
    const THREAD_AFFINITY_POLICY_COUNT: u32 = 1;

    unsafe extern "C" {
        fn pthread_self() -> *mut c_void;
        fn pthread_mach_thread_np(thread: *mut c_void) -> u32;
        fn thread_policy_set(thread: u32, flavor: c_int, info: *mut c_int, count: u32) -> c_int;
    }

    pub(super) fn allowed(set: &mut [u64; WORDS]) -> bool {
        let Ok(cpus) = std::thread::available_parallelism() else {
            return false;
        };
        for cpu in 0..cpus.get().min(WORDS * 64) {
            set[cpu / 64] |= 1 << (cpu % 64);
        }
        true
    }

    pub(super) fn pin(cpu: usize) {
        // Tag 0 means "no affinity", so CPU n gets tag n + 1. Threads with
        // the same tag are kept together, different tags apart.
        let Ok(mut tag) = c_int::try_from(cpu + 1) else {
            return;
        };
        // SAFETY: `pthread_mach_thread_np` borrows this thread's port (no
        // reference to release); `tag` is one live `integer_t`.
        unsafe {
            thread_policy_set(
                pthread_mach_thread_np(pthread_self()),
                THREAD_AFFINITY_POLICY,
                &raw mut tag,
                THREAD_AFFINITY_POLICY_COUNT,
            );
        }
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    all(windows, not(miri)),
    all(target_os = "macos", not(miri)),
)))]
mod sys {
    use super::WORDS;

    pub(super) fn allowed(_set: &mut [u64; WORDS]) -> bool {
        false
    }

    pub(super) fn pin(_cpu: usize) {}
}

#[cfg(test)]
mod tests {
    use super::{Cores, WORDS};

    #[test]
    fn picks_set_bits_in_order_and_wraps() {
        let mut cores = Cores::none();
        cores.set[0] = 0b1010;
        cores.set[WORDS - 1] = 1 << 63;
        cores.count = 3;
        assert_eq!(cores.get(0), Some(1));
        assert_eq!(cores.get(1), Some(3));
        assert_eq!(cores.get(2), Some(WORDS * 64 - 1));
        assert_eq!(cores.get(3), Some(1));
    }

    #[test]
    fn from_list_dedupes_sorts_and_ignores_out_of_range() {
        let cores = Cores::from_list(&[5, 1, 5, 70, WORDS * 64]);
        assert_eq!(cores.count, 3);
        assert_eq!(cores.get(0), Some(1));
        assert_eq!(cores.get(1), Some(5));
        assert_eq!(cores.get(2), Some(70));
        assert_eq!(cores.get(3), Some(1));
        assert_eq!(Cores::from_list(&[]).get(0), None);
    }

    #[test]
    fn empty_set_disables_pinning() {
        assert_eq!(Cores::none().get(5), None);
    }

    #[test]
    fn detect_and_pin_do_not_fail() {
        let cores = Cores::detect();
        if let Some(cpu) = cores.get(0) {
            std::thread::spawn(move || super::pin_current(cpu))
                .join()
                .unwrap();
        }
    }
}
