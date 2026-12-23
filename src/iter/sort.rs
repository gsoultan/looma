// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel sorting of slices, in safe code on top of the standard
//! library's sorts.
//!
//! * Unstable: a parallel quicksort. Every level partitions the slice around
//!   the median of a sample, in parallel while there are threads to spare,
//!   then sorts both sides with `join`; small pieces go to the standard
//!   unstable sort. For short slices, or if the sample keeps misjudging the
//!   data, the exact median from
//!   [`select_nth_unstable_by`](slice::select_nth_unstable_by) takes over,
//!   which bounds the worst case. Nothing is allocated.
//! * Stable: sort contiguous blocks in parallel with the standard stable
//!   sort, then merge neighbouring blocks pairwise. A merge is itself split
//!   into independent merges (see [`merge`]); the smallest are done by
//!   stable-sorting the pair again: the standard sort detects the two sorted
//!   runs and merges them in linear time. Like `slice::sort`, this allocates
//!   buffers.
//!
//! Items are `Send` but not necessarily `Sync`, so two threads must never
//! compare against the same item at the same time. This shapes the parallel
//! partition: see [`partition`].

use core::cmp::Ordering;

/// Below this many items, sorting runs sequentially.
const SEQUENTIAL: usize = 1 << 13;

/// Fewest items worth giving a thread of its own in a parallel partition.
const PARTITION_GRAIN: usize = 1 << 16;

/// Most items two threads exchange as one piece of work.
const SWAP_GRAIN: usize = 1 << 15;

/// Lopsided partitions tolerated on the way down before the exact median
/// is used instead of a sampled one.
const LOPSIDED_LIMIT: u32 = 4;

/// Sorts `slice` with `compare`, not preserving the order of equal items.
pub(super) fn unstable<T, F>(slice: &mut [T], compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let threads = crate::current_num_threads();
    if slice.len() <= SEQUENTIAL || threads == 1 {
        slice.sort_unstable_by(compare);
        return;
    }
    // Enough pieces that uneven ones still spread over the threads.
    let leaf = (slice.len() / (threads * 8)).max(SEQUENTIAL);
    quicksort(slice, leaf, threads, LOPSIDED_LIMIT, compare);
}

/// Sorts `slice`, partitioning with up to `threads` threads until pieces
/// have at most `leaf` items. `limit` counts down on lopsided partitions.
fn quicksort<T, F>(slice: &mut [T], leaf: usize, threads: usize, limit: u32, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    if slice.len() <= leaf {
        slice.sort_unstable_by(compare);
        return;
    }
    if finish_if_ordered(slice, compare) {
        return;
    }
    let below = threads.div_ceil(2);
    // Two even halves also suit a slice that is split only once or twice.
    if limit == 0 || slice.len() <= SEQUENTIAL * 4 {
        let mid = slice.len() / 2;
        let (left, _, right) = slice.select_nth_unstable_by(mid, compare);
        crate::join(
            || quicksort(left, leaf, below, 0, compare),
            || quicksort(right, leaf, below, 0, compare),
        );
        return;
    }

    let small = slice.len() / 8;
    let mut mid = partition(slice, threads, compare, &|item, pivot| {
        compare(item, pivot) == Ordering::Less
    });
    if mid < small {
        // Few items are below the pivot, most likely because many equal it.
        // Move those to the left side too: a piece of nothing but equal
        // items is recognized as sorted right away.
        mid += partition(&mut slice[mid..], threads, compare, &|item, pivot| {
            compare(pivot, item) != Ordering::Less
        });
    }
    let lopsided = mid.min(slice.len() - mid) < small;
    let limit = limit - u32::from(lopsided);
    let (left, right) = slice.split_at_mut(mid);
    crate::join(
        || quicksort(left, leaf, below, limit, compare),
        || quicksort(right, leaf, below, limit, compare),
    );

    // The threads of a parallel partition used slightly different pivots,
    // so the end of `left` and the start of `right` may overlap: sort that
    // short stretch again. The exact median needs no such repair, so this
    // recurses once at most.
    if let (Some(last), Some(first)) = (left.last(), right.first())
        && compare(first, last) == Ordering::Less
    {
        let start = left.partition_point(|item| compare(first, item) != Ordering::Less);
        let end = mid + right.partition_point(|item| compare(item, last) == Ordering::Less);
        quicksort(&mut slice[start..end], leaf, threads, 0, compare);
    }
}

/// Returns true if `slice` was sorted, or strictly descending, in which case
/// it has been reversed. Gives up at the first item out of order.
fn finish_if_ordered<T, F>(slice: &mut [T], compare: &F) -> bool
where
    F: Fn(&T, &T) -> Ordering,
{
    if slice.is_sorted_by(|a, b| compare(b, a) != Ordering::Less) {
        return true;
    }
    let descending = slice.is_sorted_by(|a, b| compare(b, a) == Ordering::Less);
    if descending {
        slice.reverse();
    }
    descending
}

/// Moves the items for which `goes_left(item, pivot)` holds to the front
/// and returns how many there are, using up to `threads` threads.
///
/// With one thread, the pivot is the median of a sample. With more, each
/// thread partitions a chunk of its own around a pivot of its own, as
/// sharing one would need `T: Sync`. The pivots are neighbours in the sorted
/// sample, so only the few items between the lowest and the highest of them
/// can end up on the wrong side.
fn partition<T, F, P>(slice: &mut [T], threads: usize, compare: &F, goes_left: &P) -> usize
where
    T: Send,
    F: Fn(&T, &T) -> Ordering,
    P: Fn(&T, &T) -> bool + Sync,
{
    let len = slice.len();
    let chunks = threads.min(len / PARTITION_GRAIN).max(1);
    let chunk = len.div_ceil(chunks);

    // Gather a sample at the front, one item from each stretch of `stride`.
    let sample = (len / 1024).clamp(32, 4096).max(chunks * 4).min(len);
    let stride = len / sample;
    let mut random = len as u64;
    for i in 0..sample {
        // An LCG is random enough to break up patterns in the data.
        random = random
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);

        let offset = (random >> 33) as usize % stride;
        slice.swap(i, i * stride + offset);
    }
    slice[..sample].sort_unstable_by(compare);
    // Hand the middle `chunks` items to the chunks, as their first items.
    let lowest = (sample - chunks) / 2;
    for i in 0..chunks {
        slice.swap(lowest + i, i * chunk);
    }
    partition_chunks(slice, chunk, goes_left)
}

/// Partitions each `chunk` items of `slice` around the first of them, in
/// parallel, and gathers the left sides at the front.
fn partition_chunks<T, P>(slice: &mut [T], chunk: usize, goes_left: &P) -> usize
where
    T: Send,
    P: Fn(&T, &T) -> bool + Sync,
{
    if slice.len() <= chunk {
        return partition_around_first(slice, goes_left);
    }
    let mid = half_of_blocks(slice.len(), chunk);
    let (front, back) = slice.split_at_mut(mid);
    let (left_front, left_back) = crate::join(
        || partition_chunks(front, chunk, goes_left),
        || partition_chunks(back, chunk, goes_left),
    );
    // Now: left, right | left, right. Exchange the two inner parts, or as
    // much of them as it takes.
    let front = &mut front[left_front..];
    let back = &mut back[..left_back];
    let misplaced = front.len().min(back.len());
    let back_start = back.len() - misplaced;
    swap(&mut front[..misplaced], &mut back[back_start..]);
    left_front + left_back
}

/// Partitions `slice` around its first item on the current thread.
fn partition_around_first<T, P>(slice: &mut [T], goes_left: &P) -> usize
where
    P: Fn(&T, &T) -> bool,
{
    let Some((pivot, items)) = slice.split_first_mut() else {
        return 0;
    };
    let left = if size_of::<T>() <= 24 {
        partition_small(items, |item| goes_left(item, pivot))
    } else {
        partition_large(items, |item| goes_left(item, pivot))
    };
    // The pivot itself stays between the sides, and counts as right.
    slice.swap(0, left);
    left
}

/// Partitions with one swap per item and no branch on the comparison, the
/// fastest way for items of up to three registers.
fn partition_small<T>(items: &mut [T], goes_left: impl Fn(&T) -> bool) -> usize {
    let mut left = 0;
    for i in 0..items.len() {
        // `items[..left]` go left and `items[left..i]` go right.
        let is_left = goes_left(&items[i]);
        items.swap(left, i);
        left += usize::from(is_left);
    }
    left
}

/// Partitions with few swaps, for items that are costly to move: finds the
/// misplaced items of a block at either end, without branching on the
/// comparison, then swaps them pairwise (`BlockQuicksort`).
fn partition_large<T>(items: &mut [T], goes_left: impl Fn(&T) -> bool) -> usize {
    const BLOCK: usize = 128;
    /// Offsets of the misplaced items of a block, `next..end` still to swap.
    struct Misplaced {
        offsets: [u8; BLOCK],
        next: usize,
        end: usize,
    }
    impl Misplaced {
        const NONE: Self = Self {
            offsets: [0; BLOCK],
            next: 0,
            end: 0,
        };
        fn find<'a, T: 'a>(
            &mut self,
            block: impl Iterator<Item = &'a T>,
            is_misplaced: impl Fn(&T) -> bool,
        ) {
            self.next = 0;
            self.end = 0;
            for (offset, item) in (0u8..).zip(block) {
                self.offsets[self.end % BLOCK] = offset;
                self.end += usize::from(is_misplaced(item));
            }
        }
        fn is_empty(&self) -> bool {
            self.next == self.end
        }
    }

    // `items[..start]` go left and `items[end..]` go right.
    let (mut start, mut end) = (0, items.len());
    let (mut front, mut back) = (Misplaced::NONE, Misplaced::NONE);
    while end - start >= 2 * BLOCK {
        if front.is_empty() {
            front.find(items[start..start + BLOCK].iter(), |item| !goes_left(item));
        }
        if back.is_empty() {
            back.find(items[end - BLOCK..end].iter().rev(), &goes_left);
        }
        let pairs = (front.end - front.next).min(back.end - back.next);
        for i in 0..pairs {
            let a = start + usize::from(front.offsets[front.next + i]);
            let b = end - 1 - usize::from(back.offsets[back.next + i]);
            items.swap(a, b);
        }
        front.next += pairs;
        back.next += pairs;
        if front.is_empty() {
            start += BLOCK;
        }
        if back.is_empty() {
            end -= BLOCK;
        }
    }
    // Finish the last two blocks one item at a time.
    loop {
        while start < end && goes_left(&items[start]) {
            start += 1;
        }
        while start < end && !goes_left(&items[end - 1]) {
            end -= 1;
        }
        if start == end {
            return start;
        }
        items.swap(start, end - 1);
        start += 1;
        end -= 1;
    }
}

/// Exchanges the contents of two slices of the same length, in parallel.
fn swap<T: Send>(a: &mut [T], b: &mut [T]) {
    if a.len() <= SWAP_GRAIN {
        a.swap_with_slice(b);
        return;
    }
    let mid = a.len() / 2;
    let (a_front, a_back) = a.split_at_mut(mid);
    let (b_front, b_back) = b.split_at_mut(mid);
    crate::join(|| swap(a_front, b_front), || swap(a_back, b_back));
}

/// Where to split `len` items to get two halves of whole blocks.
fn half_of_blocks(len: usize, block: usize) -> usize {
    len.div_ceil(block).div_ceil(2) * block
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
    let mid = half_of_blocks(slice.len(), block);
    let (left, right) = slice.split_at_mut(mid);
    crate::join(
        || merge_sort(left, block, compare),
        || merge_sort(right, block, compare),
    );
    merge(slice, mid, block, compare);
}

/// Merges the sorted runs `slice[..mid]` and `slice[mid..]`, keeping equal
/// items in their order, in parallel pieces of at most `grain` items.
///
/// Exchanges the end of the first run with the start of the second such that
/// everything before some point belongs before everything after it, which
/// leaves two independent merges, one on each side.
fn merge<T, F>(slice: &mut [T], mid: usize, grain: usize, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let len = slice.len();
    let (left, right) = slice.split_at_mut(mid);
    let (Some(last), Some(first)) = (left.last(), right.first()) else {
        return;
    };
    if compare(first, last) != Ordering::Less {
        return;
    }
    if len <= grain {
        // Two sorted runs: the standard stable sort finds and merges them.
        slice.sort_by(compare);
        return;
    }

    // How many items of `left` stay, and how many of `right` move before
    // the others.
    let (keep, moved);
    if left.len().min(right.len()) >= len / 5 {
        // Split at `mid`: as many items move to the front as leave it, so
        // they can trade places in parallel.
        keep = count_kept(left, right, compare);
        moved = mid - keep;
        swap(&mut left[keep..], &mut right[..moved]);
    } else {
        // Splitting at `mid` would be too lopsided. Halve the longer run.
        if left.len() > right.len() {
            keep = left.len() / 2;
            moved = right.partition_point(|item| compare(item, &left[keep]) == Ordering::Less);
        } else {
            moved = right.len() / 2;
            keep = left.partition_point(|item| compare(&right[moved], item) != Ordering::Less);
        }
        slice[keep..mid + moved].rotate_left(mid - keep);
    }
    let (front, back) = slice.split_at_mut(keep + moved);
    crate::join(
        || merge(front, keep, grain, compare),
        || merge(back, mid - keep, grain, compare),
    );
}

/// How many items of the sorted run `left` are among the first `left.len()`
/// items of both runs merged, with ties going to `left`.
fn count_kept<T, F>(left: &[T], right: &[T], compare: &F) -> usize
where
    F: Fn(&T, &T) -> Ordering,
{
    let mid = left.len();
    let (mut low, mut high) = (mid.saturating_sub(right.len()), mid);
    while low < high {
        let keep = low.midpoint(high);
        // Keeping `keep` items takes `mid - keep` from `right`. That is too
        // many if the last of them belongs after the next one of `left`.
        if compare(&right[mid - keep - 1], &left[keep]) == Ordering::Less {
            high = keep;
        } else {
            low = keep + 1;
        }
    }
    low
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    fn scrambled(len: u64) -> Vec<u64> {
        (0..len)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20)
            .collect()
    }

    #[test]
    fn exact_medians_sort_when_samples_keep_failing() {
        // Shorter under Miri, which is slow.
        let len = if cfg!(miri) { 4_000 } else { 100_000 };
        let mut values = scrambled(len);
        let mut expected = values.clone();
        expected.sort_unstable();
        quicksort(&mut values, 1_000, 4, 0, &u64::cmp);
        assert_eq!(values, expected);
    }

    #[test]
    fn both_partitions_split_around_the_pivot() {
        for len in [0, 1, 2, 255, 256, 257, 1000, 5000] {
            for pivot in [0, 1 << 42, 1 << 43, u64::MAX] {
                let input = scrambled(len);
                let expected = input.iter().filter(|&&x| x < pivot).count();
                for partition in [
                    partition_small::<u64> as fn(&mut [u64], _) -> usize,
                    partition_large::<u64>,
                ] {
                    let mut values = input.clone();
                    let left = partition(&mut values, |&x: &u64| x < pivot);
                    assert_eq!(left, expected);
                    assert!(values[..left].iter().all(|&x| x < pivot));
                    assert!(values[left..].iter().all(|&x| x >= pivot));
                    values.sort_unstable();
                    let mut sorted = input.clone();
                    sorted.sort_unstable();
                    assert_eq!(values, sorted);
                }
            }
        }
    }
}
