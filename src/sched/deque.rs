// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ptr;

use crate::sync::CachePadded;
use crate::sync::atomic::{AtomicIsize, AtomicPtr, Ordering, fence};

/// Result of a [`JobDeque::steal`] attempt.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Steal<T> {
    /// The deque was empty.
    Empty,
    /// Lost a race with the owner or another thief; worth trying again.
    Retry,
    /// Took the oldest entry.
    Success(*const T),
}

/// A fixed-capacity Chase-Lev work-stealing deque of raw pointers.
///
/// The owning thread pushes and pops at the bottom (LIFO); other threads
/// steal from the top (FIFO). The buffer is allocated once and never grows,
/// so pushing never allocates: when it is full, [`push`](Self::push) returns
/// `false` and the caller runs the job itself.
///
/// Memory orderings follow Lê, Pop, Cohen and Zappa Nardelli, *Correct and
/// Efficient Work-Stealing for Weak Memory Models* (`PPoPP` 2013). Slots are
/// atomics, so a thief that reads a slot the owner is overwriting gets a
/// stale value whose CAS on `top` then fails; it never reads torn memory.
pub(crate) struct JobDeque<T> {
    /// Next free slot; only the owner writes it.
    bottom: CachePadded<AtomicIsize>,
    /// Oldest entry; thieves (and the owner, for the last entry) CAS it.
    top: CachePadded<AtomicIsize>,
    slots: Box<[AtomicPtr<T>]>,
}

impl<T> JobDeque<T> {
    /// Creates a deque holding up to `capacity` entries (rounded up to a
    /// power of two).
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.next_power_of_two();
        Self {
            bottom: CachePadded::new(AtomicIsize::new(0)),
            top: CachePadded::new(AtomicIsize::new(0)),
            slots: (0..capacity)
                .map(|_| AtomicPtr::new(ptr::null_mut()))
                .collect(),
        }
    }

    #[inline]
    fn slot(&self, index: isize) -> &AtomicPtr<T> {
        // Indices are never negative, and the mask keeps them in bounds.
        #[allow(clippy::cast_sign_loss)]
        let index = index as usize & (self.slots.len() - 1);
        &self.slots[index]
    }

    /// Pushes `job` at the bottom. Owner only. Returns `false` if full.
    #[inline]
    pub(crate) fn push(&self, job: *const T) -> bool {
        let bottom = self.bottom.load(Ordering::Relaxed);
        let top = self.top.load(Ordering::Acquire);
        // A stale `top` is smaller than the real one, so this errs on "full".
        #[allow(clippy::cast_sign_loss)]
        if (bottom - top) as usize >= self.slots.len() {
            return false;
        }
        self.slot(bottom).store(job.cast_mut(), Ordering::Relaxed);
        fence(Ordering::Release);
        self.bottom.store(bottom + 1, Ordering::Relaxed);
        true
    }

    /// Pops the most recently pushed entry. Owner only.
    #[inline]
    pub(crate) fn pop(&self) -> Option<*const T> {
        let bottom = self.bottom.load(Ordering::Relaxed) - 1;
        self.bottom.store(bottom, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let top = self.top.load(Ordering::Relaxed);
        if top > bottom {
            // Empty: undo the reservation.
            self.bottom.store(bottom + 1, Ordering::Relaxed);
            return None;
        }
        let job = self.slot(bottom).load(Ordering::Relaxed).cast_const();
        if top < bottom {
            return Some(job);
        }
        // Last entry: race the thieves for it.
        let won = self
            .top
            .compare_exchange(top, top + 1, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        self.bottom.store(bottom + 1, Ordering::Relaxed);
        won.then_some(job)
    }

    /// The position of the next [`push`](Self::push). Owner only.
    #[inline]
    pub(crate) fn mark(&self) -> isize {
        self.bottom.load(Ordering::Relaxed)
    }

    /// [`pop`](Self::pop), but only takes entries pushed since `mark` was
    /// [taken](Self::mark). Owner only.
    #[inline]
    pub(crate) fn pop_since(&self, mark: isize) -> Option<*const T> {
        if self.mark() > mark { self.pop() } else { None }
    }

    /// Steals the oldest entry. Any thread.
    #[inline]
    pub(crate) fn steal(&self) -> Steal<T> {
        let top = self.top.load(Ordering::Acquire);
        fence(Ordering::SeqCst);
        let bottom = self.bottom.load(Ordering::Acquire);
        if top >= bottom {
            return Steal::Empty;
        }
        let job = self.slot(top).load(Ordering::Relaxed).cast_const();
        match self
            .top
            .compare_exchange(top, top + 1, Ordering::SeqCst, Ordering::Relaxed)
        {
            Ok(_) => Steal::Success(job),
            Err(_) => Steal::Retry,
        }
    }

    /// Returns `true` if the deque looks non-empty. A hint for idle threads.
    #[inline]
    pub(crate) fn has_entries(&self) -> bool {
        let top = self.top.load(Ordering::Acquire);
        let bottom = self.bottom.load(Ordering::Acquire);
        top < bottom
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::{JobDeque, Steal};

    fn p(n: usize) -> *const u8 {
        n as *const u8
    }

    #[test]
    fn owner_is_lifo_thief_is_fifo() {
        let deque = JobDeque::with_capacity(4);
        assert!(deque.push(p(1)));
        assert!(deque.push(p(2)));
        assert!(deque.push(p(3)));
        assert_eq!(deque.steal(), Steal::Success(p(1)));
        assert_eq!(deque.pop(), Some(p(3)));
        assert_eq!(deque.pop(), Some(p(2)));
        assert_eq!(deque.pop(), None);
        assert_eq!(deque.steal(), Steal::Empty);
    }

    #[test]
    fn push_fails_when_full_and_recovers() {
        let deque = JobDeque::with_capacity(2);
        assert!(deque.push(p(1)));
        assert!(deque.push(p(2)));
        assert!(!deque.push(p(3)));
        assert_eq!(deque.steal(), Steal::Success(p(1)));
        assert!(deque.push(p(3)));
        assert_eq!(deque.pop(), Some(p(3)));
        assert_eq!(deque.pop(), Some(p(2)));
        assert!(!deque.has_entries());
    }

    #[test]
    fn pop_since_leaves_older_entries() {
        let deque = JobDeque::with_capacity(4);
        assert!(deque.push(p(1)));
        let mark = deque.mark();
        assert_eq!(deque.pop_since(mark), None);
        assert!(deque.push(p(2)));
        assert_eq!(deque.pop_since(mark), Some(p(2)));
        assert_eq!(deque.pop_since(mark), None);
        // A thief that takes everything does not move the mark.
        assert!(deque.push(p(3)));
        assert_eq!(deque.steal(), Steal::Success(p(1)));
        assert_eq!(deque.steal(), Steal::Success(p(3)));
        assert_eq!(deque.pop_since(mark), None);
        assert!(deque.push(p(4)));
        assert_eq!(deque.pop_since(mark), Some(p(4)));
    }

    #[test]
    fn concurrent_steals_take_each_item_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let deque = JobDeque::with_capacity(1024);
        let taken = AtomicUsize::new(0);
        let total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    while taken.load(Ordering::Relaxed) < 10_000 {
                        if let Steal::Success(job) = deque.steal() {
                            total.fetch_add(job as usize, Ordering::Relaxed);
                            taken.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            let mut next = 1;
            while next <= 10_000 {
                if deque.push(p(next)) {
                    next += 1;
                }
                if next % 3 == 0
                    && let Some(job) = deque.pop()
                {
                    total.fetch_add(job as usize, Ordering::Relaxed);
                    taken.fetch_add(1, Ordering::Relaxed);
                }
            }
            while let Some(job) = deque.pop() {
                total.fetch_add(job as usize, Ordering::Relaxed);
                taken.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert_eq!(total.into_inner(), (1..=10_000).sum());
    }
}

/// `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::thread;

    use super::{JobDeque, Steal};

    fn p(n: usize) -> *const u8 {
        n as *const u8
    }

    fn steal_one(deque: &JobDeque<u8>) -> Option<usize> {
        loop {
            match deque.steal() {
                Steal::Success(job) => return Some(job as usize),
                Steal::Empty => return None,
                Steal::Retry => thread::yield_now(),
            }
        }
    }

    /// The owner pops while a thief steals: every entry is taken exactly once.
    #[test]
    fn pop_and_steal_race_on_last_items() {
        loom::model(|| {
            let deque = Arc::new(JobDeque::with_capacity(2));
            assert!(deque.push(p(1)));
            assert!(deque.push(p(2)));
            let thief = {
                let deque = Arc::clone(&deque);
                thread::spawn(move || steal_one(&deque))
            };
            let mut taken: Vec<usize> = Vec::new();
            while let Some(job) = deque.pop() {
                taken.push(job as usize);
            }
            taken.extend(thief.join().unwrap());
            taken.sort_unstable();
            assert_eq!(taken, vec![1, 2]);
        });
    }

    /// A push racing a steal is never lost or duplicated.
    #[test]
    fn push_while_stealing() {
        loom::model(|| {
            let deque = Arc::new(JobDeque::with_capacity(2));
            let thief = {
                let deque = Arc::clone(&deque);
                thread::spawn(move || steal_one(&deque))
            };
            assert!(deque.push(p(7)));
            let mine = deque.pop().map(|job| job as usize);
            let stolen = thief.join().unwrap();
            assert_eq!(mine.into_iter().chain(stolen).collect::<Vec<_>>(), vec![7]);
        });
    }
}
