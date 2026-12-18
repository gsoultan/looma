// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel sorting of slices, in safe code on top of the standard
//! library's sorts.
//!
//! * Unstable: split the slice at its median with
//!   [`select_nth_unstable_by`](slice::select_nth_unstable_by) (linear
//!   time, worst case included), then sort both halves with `join`. Nothing
//!   is allocated.
//! * Stable: sort contiguous blocks in parallel with the standard stable
//!   sort, then merge neighbouring blocks pairwise, also in parallel, by
//!   stable-sorting each pair again: the standard sort detects the two
//!   sorted runs and merges them in linear time. Like `slice::sort`, this
//!   allocates a buffer.

use core::cmp::Ordering;

/// Below this many items, sorting runs sequentially.
const SEQUENTIAL: usize = 1 << 13;

/// Sorts `slice` with `compare`, not preserving the order of equal items.
pub(super) fn unstable<T, F>(slice: &mut [T], compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    if slice.len() <= SEQUENTIAL || crate::current_num_threads() == 1 {
        slice.sort_unstable_by(compare);
        return;
    }
    let mid = slice.len() / 2;
    let (left, _, right) = slice.select_nth_unstable_by(mid, compare);
    crate::join(|| unstable(left, compare), || unstable(right, compare));
}

/// Sorts `slice` with `compare`, keeping equal items in their order.
pub(super) fn stable<T, F>(slice: &mut [T], compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let threads = crate::current_num_threads();
    if slice.len() <= SEQUENTIAL || threads == 1 {
        slice.sort_by(compare);
        return;
    }
    // A power of two of blocks, about two per thread, none tiny.
    let blocks = (threads * 2)
        .next_power_of_two()
        .min((slice.len() / SEQUENTIAL).next_power_of_two().max(2));
    let block = slice.len().div_ceil(blocks);
    merge_sort(slice, block, compare);
}

/// Stable-sorts `slice` by sorting blocks of `block` items, then merging.
fn merge_sort<T, F>(slice: &mut [T], block: usize, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    if slice.len() <= block {
        slice.sort_by(compare);
        return;
    }
    // Split on a block boundary so both halves are whole blocks.
    let mid = slice.len().div_ceil(block).div_ceil(2) * block;
    let (left, right) = slice.split_at_mut(mid);
    crate::join(
        || merge_sort(left, block, compare),
        || merge_sort(right, block, compare),
    );
    // Two sorted runs: the standard stable sort finds and merges them.
    slice.sort_by(compare);
}
