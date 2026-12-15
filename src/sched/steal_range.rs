// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::ops::Range;

use crate::sync::atomic::{AtomicU64, Ordering};

/// A half-open range of `u32` indices that its owner consumes from the front
/// while thieves split off the back, packed into one `AtomicU64`.
///
/// Layout: low 32 bits are `start`, high 32 bits are `end`; the range is
/// empty when `start >= end`. Both operations are single CAS loops.
///
/// The packed value cannot suffer from ABA: `start` only grows, `end` only
/// shrinks, and a fresh range is only stored by the owner into an empty slot,
/// always covering items no other range holds. A stale non-empty value can
/// therefore never reappear.
#[derive(Debug, Default)]
pub(crate) struct StealRange(AtomicU64);

impl StealRange {
    #[inline]
    fn pack(range: Range<u32>) -> u64 {
        u64::from(range.start) | (u64::from(range.end) << 32)
    }

    #[inline]
    fn unpack(bits: u64) -> Range<u32> {
        // Truncation is the point: the two halves are the two bounds.
        #[allow(clippy::cast_possible_truncation)]
        let range = (bits as u32)..((bits >> 32) as u32);
        range
    }

    /// Replaces the range. Only the owner may call this, and only while the
    /// slot is empty or before the slot is shared.
    #[inline]
    pub(crate) fn set(&self, range: Range<u32>) {
        self.0.store(Self::pack(range), Ordering::Release);
    }

    /// Takes up to `max` items from the front.
    #[inline]
    pub(crate) fn claim_front(&self, max: u32) -> Option<Range<u32>> {
        let mut current = self.0.load(Ordering::Acquire);
        loop {
            let Range { start, end } = Self::unpack(current);
            if start >= end {
                return None;
            }
            let split = start + max.min(end - start);
            match self.0.compare_exchange_weak(
                current,
                Self::pack(split..end),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(start..split),
                Err(actual) => current = actual,
            }
        }
    }

    /// Removes and returns the back half of the remaining items (rounded up,
    /// so a single remaining item can be stolen too).
    #[inline]
    pub(crate) fn steal_back_half(&self) -> Option<Range<u32>> {
        let mut current = self.0.load(Ordering::Acquire);
        loop {
            let Range { start, end } = Self::unpack(current);
            if start >= end {
                return None;
            }
            let split = start + (end - start) / 2;
            match self.0.compare_exchange_weak(
                current,
                Self::pack(start..split),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(split..end),
                Err(actual) => current = actual,
            }
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::StealRange;

    #[test]
    fn claims_in_grains_then_empties() {
        let range = StealRange::default();
        range.set(0..10);
        assert_eq!(range.claim_front(4), Some(0..4));
        assert_eq!(range.claim_front(4), Some(4..8));
        assert_eq!(range.claim_front(4), Some(8..10));
        assert_eq!(range.claim_front(4), None);
    }

    #[test]
    fn steals_the_back_half() {
        let range = StealRange::default();
        range.set(0..10);
        assert_eq!(range.steal_back_half(), Some(5..10));
        assert_eq!(range.steal_back_half(), Some(2..5));
        assert_eq!(range.claim_front(100), Some(0..2));
        assert_eq!(range.steal_back_half(), None);
    }

    #[test]
    fn single_item_can_be_stolen() {
        let range = StealRange::default();
        range.set(7..8);
        assert_eq!(range.steal_back_half(), Some(7..8));
        assert_eq!(range.claim_front(1), None);
    }

    #[test]
    fn handles_full_u32_bounds() {
        let range = StealRange::default();
        range.set(u32::MAX - 2..u32::MAX);
        assert_eq!(range.claim_front(5), Some(u32::MAX - 2..u32::MAX));
    }
}

/// Exhaustive interleaving checks with loom:
/// `RUSTFLAGS="--cfg loom" cargo test --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::thread;

    use super::StealRange;

    /// Owner claims from the front while a thief steals: every item must be
    /// handed out exactly once.
    #[test]
    fn owner_and_thief_partition_items_exactly_once() {
        loom::model(|| {
            let range = Arc::new(StealRange::default());
            range.set(0..4);

            let thief = {
                let range = Arc::clone(&range);
                thread::spawn(move || range.steal_back_half().unwrap_or(0..0))
            };
            let mut owned = Vec::new();
            while let Some(claimed) = range.claim_front(1) {
                owned.extend(claimed);
            }
            let stolen = thief.join().unwrap();

            let mut all: Vec<u32> = owned.into_iter().chain(stolen).collect();
            all.sort_unstable();
            assert_eq!(all, vec![0, 1, 2, 3]);
        });
    }

    /// Two thieves racing on one victim never receive overlapping ranges.
    #[test]
    fn concurrent_thieves_get_disjoint_ranges() {
        loom::model(|| {
            let range = Arc::new(StealRange::default());
            range.set(0..3);

            let spawn_thief = || {
                let range = Arc::clone(&range);
                thread::spawn(move || range.steal_back_half().unwrap_or(0..0))
            };
            let (a, b) = (spawn_thief(), spawn_thief());
            let (a, b) = (a.join().unwrap(), b.join().unwrap());
            let rest = range.claim_front(u32::MAX).unwrap_or(0..0);

            let mut all: Vec<u32> = a.chain(b).chain(rest).collect();
            all.sort_unstable();
            assert_eq!(all, vec![0, 1, 2]);
        });
    }
}
