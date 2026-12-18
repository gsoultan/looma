// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Static partitioning with range stealing.
//!
//! A parallel loop over `n` items starts by giving each of the `p`
//! participants one contiguous block of `n / p` items, so for uniform work
//! nobody ever touches another thread's cache line. Each participant then
//! claims small pieces ("grains") from the front of its own block with one
//! uncontended compare-and-swap. A participant that runs out steals the back
//! half of the first non-empty block it finds and keeps going. There are no
//! deques and no per-task allocations: the only shared state is one packed
//! `AtomicU64` per participant.
//!
//! Nested `join` calls use a second mechanism, [`JobDeque`]: a bounded
//! Chase-Lev deque per participant holding pointers to stack-allocated jobs.

mod deque;
mod steal_range;

use core::ops::Range;

use crate::stats::Counters;
use crate::sync::CachePadded;
pub(crate) use deque::{JobDeque, Steal};
pub(crate) use steal_range::StealRange;

/// The largest number of items one round can schedule.
///
/// Ranges are packed into `u32` halves of an `AtomicU64`; longer loops are
/// processed in several rounds of this size.
pub(crate) const MAX_ROUND: usize = u32::MAX as usize;

/// How many grains each participant's initial block is cut into.
///
/// More grains make stealing finer-grained (better balance for skewed work)
/// at the cost of one extra uncontended CAS per grain.
const GRAINS_PER_PARTICIPANT: usize = 16;

/// Splits `len` items into `slots.len()` contiguous blocks and stores them.
///
/// Returns the grain size the participants should claim at a time.
// The length check is always true on 32-bit targets, where `MAX_ROUND` is
// `usize::MAX`.
#[cfg_attr(target_pointer_width = "32", allow(clippy::absurd_extreme_comparisons))]
pub(crate) fn partition(slots: &[CachePadded<StealRange>], len: usize) -> u32 {
    debug_assert!(len <= MAX_ROUND);
    let parts = slots.len();
    for (index, slot) in slots.iter().enumerate() {
        slot.set(block_bounds(len, parts, index));
    }
    let grain = (len / (parts * GRAINS_PER_PARTICIPANT)).max(1);
    // `grain <= len <= u32::MAX`, so this never saturates.
    u32::try_from(grain).unwrap_or(u32::MAX)
}

/// Bounds of block `index` when `len` items are cut into `parts` blocks
/// whose sizes differ by at most one.
fn block_bounds(len: usize, parts: usize, index: usize) -> Range<u32> {
    let bound = |i: usize| {
        // u128 so `len * i` cannot overflow; the result is at most `len`.
        let value = len as u128 * i as u128 / parts as u128;
        u32::try_from(value).expect("round length exceeds u32::MAX")
    };
    bound(index)..bound(index + 1)
}

/// Runs participant `me`'s share of the loop as a fold: drain its own block,
/// then steal from others until every block is empty. Thieves try the
/// participants in `near` (those on `me`'s NUMA node) before the rest.
///
/// `body` receives absolute item ranges (offset by `base`). Across all
/// participants, each item is passed to exactly one `body` call.
#[inline]
#[allow(clippy::too_many_arguments)] // a hot internal helper, called once
pub(crate) fn fold<S>(
    slots: &[CachePadded<StealRange>],
    me: usize,
    near: Range<usize>,
    base: usize,
    grain: u32,
    counters: &Counters,
    mut acc: S,
    body: impl Fn(S, Range<usize>) -> S,
) -> S {
    let own = &slots[me];
    loop {
        while let Some(range) = own.claim_front(grain) {
            counters.items(range.len());
            acc = body(acc, base + range.start as usize..base + range.end as usize);
        }
        match steal(slots, me, near.clone()) {
            // Only the owner ever stores into its own slot, and it is empty
            // now, so a plain store cannot lose a concurrent thief's update.
            Some(stolen) => {
                counters.range_steal();
                own.set(stolen);
            }
            None => return acc,
        }
    }
}

/// Steals half of the first non-empty block after `me`, wrapping around.
fn steal(slots: &[CachePadded<StealRange>], me: usize, near: Range<usize>) -> Option<Range<u32>> {
    let count = slots.len();
    let near = near.start.min(count)..near.end.min(count);
    victims(count, me, near).find_map(|victim| slots[victim].steal_back_half())
}

/// The order in which `me` tries the other participants' ranges: the
/// participants in `near` (its NUMA node) first, then the rest, each in
/// ring order after `me`. With `near == 0..count` this is plain ring order.
fn victims(count: usize, me: usize, near: Range<usize>) -> impl Iterator<Item = usize> {
    let len = near.len();
    let offset = me.wrapping_sub(near.start);
    let local = (1..len).map(move |step| near.start + (offset + step) % len);
    let far = (1..count)
        .map(move |step| (me + step) % count)
        .filter(move |victim| !near.contains(victim));
    local.chain(far)
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    fn slots(count: usize) -> Vec<CachePadded<StealRange>> {
        (0..count)
            .map(|_| CachePadded::new(StealRange::default()))
            .collect()
    }

    #[test]
    fn blocks_cover_the_range_exactly() {
        for len in [0, 1, 7, 100, 1_000_003] {
            for parts in 1..=9 {
                let mut next = 0;
                for index in 0..parts {
                    let block = block_bounds(len, parts, index);
                    assert_eq!(block.start as usize, next);
                    next = block.end as usize;
                }
                assert_eq!(next, len);
            }
        }
    }

    #[test]
    fn single_participant_visits_everything_once() {
        let slots = slots(4);
        let grain = partition(&slots, 1000);
        let seen = fold(
            &slots,
            2,
            0..4,
            0,
            grain,
            &Counters::default(),
            vec![0u8; 1000],
            |mut seen, range| {
                for i in range {
                    seen[i] += 1;
                }
                seen
            },
        );
        assert!(seen.iter().all(|&count| count == 1));
    }

    #[test]
    fn victims_try_the_own_node_first() {
        let order: Vec<_> = victims(8, 5, 4..8).collect();
        assert_eq!(order, vec![6, 7, 4, 0, 1, 2, 3]);
        let order: Vec<_> = victims(5, 1, 0..5).collect();
        assert_eq!(order, vec![2, 3, 4, 0]);
        // A node cut short by a smaller round.
        let order: Vec<_> = victims(6, 4, 4..6).collect();
        assert_eq!(order, vec![5, 0, 1, 2, 3]);
        assert_eq!(victims(1, 0, 0..1).count(), 0);
    }

    #[test]
    fn applies_base_offset() {
        let slots = slots(1);
        let grain = partition(&slots, 10);
        let total = fold(
            &slots,
            0,
            0..1,
            100,
            grain,
            &Counters::default(),
            0,
            |acc, range| acc + range.sum::<usize>(),
        );
        assert_eq!(total, (100..110).sum::<usize>());
    }
}
