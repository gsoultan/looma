// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel sorting of slices, on top of the standard library's sorts.
//!
//! * Unstable: a parallel quicksort in safe code. Every level partitions the
//!   slice around the median of a sample, in parallel while there are threads
//!   to spare, then sorts both sides with `join`; small pieces go to the
//!   standard unstable sort. For short slices, or if the sample keeps
//!   misjudging the data, the exact median from
//!   [`select_nth_unstable_by`](slice::select_nth_unstable_by) takes over,
//!   which bounds the worst case. Two kinds of input are recognized from a
//!   few pairs of items and handled on their own: sorted except for some
//!   strays, which are taken out, sorted and merged back (see
//!   [`sort_nearly_sorted`]), and all items close to their places, where
//!   sorting short blocks is almost enough (see [`sort_blocks`]). Nothing is
//!   allocated.
//! * Stable: a parallel merge sort with a buffer as long as the slice, in
//!   the module [`stable`](mod@stable), which has the only `unsafe` code.
//!
//! Items are `Send` but not necessarily `Sync`, so two threads must never
//! compare against the same item at the same time. This shapes the parallel
//! partition: see [`partition`].

mod stable;

use core::cmp::Ordering;
use core::ops::Range;

pub(super) use stable::stable;

use super::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};

/// Below this many items, sorting runs sequentially.
const SEQUENTIAL: usize = 1 << 13;

/// Fewest items worth giving a thread of its own in a parallel partition.
const PARTITION_GRAIN: usize = 1 << 16;

/// Most items two threads exchange as one piece of work.
const SWAP_GRAIN: usize = 1 << 15;

/// Nearly sorted data has at most one stray in this many items.
const STRAY_RATE: usize = 4;

/// Items larger than this are costly to move, so they are sorted in ways that
/// move them less. Up to three registers, like a string, are cheap.
const LARGE_ITEM: usize = 24;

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
    let leaf = if size_of::<T>() > LARGE_ITEM {
        // Our partition moves large items less than the standard sort does.
        SEQUENTIAL / 4
    } else {
        // Enough pieces that uneven ones still spread over the threads.
        (slice.len() / (threads * 8)).max(SEQUENTIAL)
    };
    let order = probe_order(slice, compare);
    let (Order::Ascending(distance) | Order::Descending(distance)) = order else {
        quicksort(slice, leaf, threads, LOPSIDED_LIMIT, compare);
        return;
    };
    if matches!(order, Order::Descending(_)) {
        reverse(slice);
    }
    if distance > 1 {
        // Blocks a few times longer than the way items have to go overlap
        // with their neighbours only.
        if !sort_blocks(slice, (distance * 4).max(32), compare) {
            quicksort(slice, leaf, threads, LOPSIDED_LIMIT, compare);
        }
    } else if !is_sorted(slice, &|a, b| compare(b, a) != Ordering::Less) {
        let goal = stray_goal::<T>().min(leaf * 4);
        sort_nearly_sorted(slice, goal, leaf, threads, compare);
    }
}

/// Sorts `slice` by `key`, which is called once per item, preserving the
/// order of equal items.
pub(super) fn by_cached_key<T, K>(slice: &mut [T], key: &(impl Fn(&T) -> K + Sync))
where
    T: Send,
    K: Ord + Send,
{
    // Mutable access to the items, because `T` may not be `Sync`.
    let mut order: Vec<(K, usize)> = slice
        .par_iter_mut()
        .enumerate()
        .map(|(index, item)| (key(item), index))
        .collect();
    // The indices are all different, so this keeps equal items in order.
    unstable(&mut order, &Ord::cmp);
    for place in 0..slice.len() {
        // Items were swapped out of the places before this one. Follow them
        // to where the one that belongs here is now.
        let mut from = order[place].1;
        while from < place {
            from = order[from].1;
        }
        order[place].1 = from;
        slice.swap(place, from);
    }
}

/// What a glance at a slice suggests about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    /// Items this far apart are in order, except for a few if it is 1.
    Ascending(usize),
    /// Items this far apart are in reverse order, except for a few if it is 1.
    Descending(usize),
    None,
}

/// Compares some pairs of items, spread over `slice`: first neighbours, then
/// items further and further apart.
fn probe_order<T, F>(slice: &[T], compare: &F) -> Order
where
    F: Fn(&T, &T) -> Ordering,
{
    const PAIRS: usize = 128;
    let stretch = (slice.len() / PAIRS).max(2);
    let compare_at = |distance: usize| {
        slice
            .chunks_exact(stretch)
            .take(PAIRS)
            .map(move |items| compare(&items[distance], &items[0]) == Ordering::Less)
    };

    let descents = compare_at(1).filter(|&descends| descends).count();
    if descents <= PAIRS / 8 {
        return Order::Ascending(1);
    }
    if descents >= PAIRS - PAIRS / 8 {
        return Order::Descending(1);
    }
    let mut distance = 4;
    while distance < stretch {
        if !compare_at(distance).any(|descends| descends) {
            return Order::Ascending(distance);
        }
        if compare_at(distance).all(|descends| descends) {
            return Order::Descending(distance);
        }
        distance *= 2;
    }
    Order::None
}

/// Sorts `slice`, in which items are close to their places, by sorting
/// blocks of `block` items and then the short stretches where neighbouring
/// blocks overlap. Returns false if it gave up as they overlap too much.
fn sort_blocks<T, F>(slice: &mut [T], block: usize, compare: &F) -> bool
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let len = slice.len();
    if len <= block {
        slice.sort_unstable_by(compare);
        return true;
    }
    let mid = half_of_blocks(len, block);
    let (left, right) = slice.split_at_mut(mid);
    let (left_sorted, right_sorted) = if len <= SEQUENTIAL {
        (
            sort_blocks(left, block, compare),
            sort_blocks(right, block, compare),
        )
    } else {
        crate::join(
            || sort_blocks(left, block, compare),
            || sort_blocks(right, block, compare),
        )
    };
    if !left_sorted || !right_sorted {
        return false;
    }
    let overlap = overlap(slice, mid, compare);
    if overlap.len() > block * 2 {
        return false;
    }
    slice[overlap].sort_unstable_by(compare);
    true
}

/// Whether `in_order` holds for all neighbours, checked in parallel.
fn is_sorted<T, P>(slice: &mut [T], in_order: &P) -> bool
where
    T: Send,
    P: Fn(&T, &T) -> bool + Sync,
{
    if slice.len() <= PARTITION_GRAIN {
        return slice.is_sorted_by(in_order);
    }
    let (front, back) = slice.split_at_mut(slice.len() / 2);
    let (front_sorted, back_sorted) =
        crate::join(|| is_sorted(front, in_order), || is_sorted(back, in_order));
    // Neither thread may look at an item of the other, so the pair in the
    // middle is left for now.
    let joint = front.last().zip(back.first());
    front_sorted && back_sorted && joint.is_none_or(|(last, first)| in_order(last, first))
}

/// Reverses `slice` in parallel.
fn reverse<T: Send>(slice: &mut [T]) {
    let len = slice.len();
    if len <= SWAP_GRAIN {
        slice.reverse();
        return;
    }
    // Trade the outer quarters, reversing both, and leave the inner half.
    let (front, rest) = slice.split_at_mut(len / 4);
    let (inner, back) = rest.split_at_mut(len - len / 4 * 2);
    crate::join(|| swap_reversed(front, back), || reverse(inner));
}

/// Exchanges two slices of the same length and reverses both, in parallel.
fn swap_reversed<T: Send>(a: &mut [T], b: &mut [T]) {
    if a.len() <= SWAP_GRAIN {
        for (a, b) in a.iter_mut().zip(b.iter_mut().rev()) {
            core::mem::swap(a, b);
        }
        return;
    }
    let mid = a.len() / 2;
    let (a_front, a_back) = a.split_at_mut(mid);
    let (b_front, b_back) = b.split_at_mut(b.len() - mid);
    crate::join(
        || swap_reversed(a_front, b_back),
        || swap_reversed(a_back, b_front),
    );
}

/// Sorts `slice`, which looks sorted but for some strays.
///
/// Splits it around its middle until a piece has few enough strays to put
/// them back one by one (see [`return_strays`]), trying from pieces of
/// `goal` items on. Every step gives up on data that turns out to be
/// different, which goes to [`quicksort`] or the standard sort.
fn sort_nearly_sorted<T, F>(slice: &mut [T], goal: usize, leaf: usize, threads: usize, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let sort_any = |slice: &mut [T]| {
        quicksort(slice, leaf, threads, LOPSIDED_LIMIT, compare);
    };
    let len = slice.len();
    if len <= 32 {
        slice.sort_unstable_by(compare);
        return;
    }
    if len <= goal {
        if !return_strays(slice, compare) {
            sort_any(slice);
        }
        return;
    }

    // The items in the middle are close to the median, and to each other.
    // Take some a little before it: chunks of this partition and of earlier
    // ones start or end right at the middle, and strays pile up there.
    let chunks = threads.min(len / PARTITION_GRAIN).max(1);
    let margin = len / 64;
    let candidates = chunks * 2 + 1 + margin.min(8) * 2;
    let first = len / 2 - margin - candidates;
    slice[first..first + candidates].sort_unstable_by(compare);
    let mid = partition_with_pivots(
        slice,
        chunks,
        first + (candidates - chunks) / 2,
        true,
        &|item, pivot| compare(item, pivot) == Ordering::Less,
    );
    let below = threads.div_ceil(2);
    let (left, right) = slice.split_at_mut(mid);
    if left.len().min(right.len()) < len / 8 {
        crate::join(|| sort_any(left), || sort_any(right));
    } else if len <= SEQUENTIAL {
        sort_nearly_sorted(left, goal, leaf, below, compare);
        sort_nearly_sorted(right, goal, leaf, below, compare);
    } else {
        crate::join(
            || sort_nearly_sorted(left, goal, leaf, below, compare),
            || sort_nearly_sorted(right, goal, leaf, below, compare),
        );
    }
    repair_overlap(slice, mid, leaf, threads, compare);
}

/// How long pieces of nearly sorted data should be to put strays back.
///
/// That moves every item a few times, while splitting further compares every
/// item but moves few. So the best length falls with the size of the items,
/// about with its square: these were the fastest for 8, 24 and 64 bytes.
const fn stray_goal<T>() -> usize {
    let size = if size_of::<T>() < 8 {
        8
    } else {
        size_of::<T>()
    };
    let goal = (1 << 24) / (size * size);
    if goal < 64 { 64 } else { goal }
}

/// Sorts `slice` if few enough items are out of place, or returns false.
///
/// Gathers the strays at the end, keeping the others in order, sorts them,
/// and puts them back.
fn return_strays<T, F>(slice: &mut [T], compare: &F) -> bool
where
    F: Fn(&T, &T) -> Ordering,
{
    let less = |a: &T, b: &T| compare(a, b) == Ordering::Less;
    let limit = slice.len() / STRAY_RATE;

    // `slice[..kept]` is sorted and `slice[kept..i]` are strays, the last
    // `in_a_row` of them found one after the other.
    let (mut kept, mut in_a_row) = (0, 0_usize);
    for i in 0..slice.len() {
        if kept == 0 || !less(&slice[i], &slice[kept - 1]) {
            slice.swap(kept, i);
            kept += 1;
            in_a_row = 0;
            continue;
        }
        in_a_row += 1;
        if kept == 1 || !less(&slice[i], &slice[kept - 2]) {
            // The last item kept was too large, rather than this too small.
            slice.swap(kept - 1, i);
            in_a_row = 0;
        } else if in_a_row >= 8 && in_a_row.is_power_of_two() {
            // That many in a row are suspicious: perhaps this holds for the
            // last few items kept.
            let recent = &slice[kept.saturating_sub(in_a_row)..kept];
            let too_large = recent.len() - recent.partition_point(|item| !less(&slice[i], item));
            if too_large < in_a_row {
                kept -= too_large;
                slice.swap(kept, i);
                kept += 1;
                in_a_row = 0;
            }
        }
        let strays = i + 1 - kept;
        // Give up early if there will clearly be too many.
        if strays > limit || (strays >= 1024 && strays * (STRAY_RATE / 2) > i) {
            return false;
        }
    }

    slice[kept..].sort_unstable_by(compare);
    merge_strays(slice, kept, compare);
    true
}

/// Merges the sorted run `slice[..kept]` and the sorted strays after it, in
/// place.
fn merge_strays<T, F>(slice: &mut [T], kept: usize, compare: &F)
where
    F: Fn(&T, &T) -> Ordering,
{
    let strays = slice.len() - kept;
    if strays > 32 {
        // Move the larger half of the strays and the items above them to
        // the end, which leaves two merges with half as many strays.
        let half = strays / 2;
        let middle = &slice[kept + half];
        let place = slice[..kept].partition_point(|item| compare(middle, item) != Ordering::Less);
        slice[place..kept + half].rotate_right(half);
        let (left, right) = slice.split_at_mut(place + half);
        merge_strays(left, place, compare);
        merge_strays(right, kept - place, compare);
        return;
    }
    // Put them back from the last one to the first. Each step moves all
    // items above one stray, past the strays still left.
    let mut end = slice.len();
    for strays in (1..=strays).rev() {
        // `slice[..end]` is a sorted run, then `strays` sorted strays.
        let (run, last) = (&slice[..end - strays], &slice[end - 1]);
        let place = run.partition_point(|item| compare(last, item) != Ordering::Less);
        slice[place..end].rotate_right(strays);
        end = place + strays - 1;
    }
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
    // Two even halves also suit a slice that is split only once or twice,
    // unless moving the items costs more than what that saves.
    let short = slice.len() <= SEQUENTIAL * 4 && size_of::<T>() <= LARGE_ITEM;
    if limit == 0 || short {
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

    repair_overlap(slice, mid, leaf, threads, compare);
}

/// Completes a sort after both sides of a parallel partition are sorted.
///
/// The threads used slightly different pivots, so the end of `slice[..mid]`
/// and the start of `slice[mid..]` may overlap: sort that short stretch
/// again. This uses exact medians, which need no such repair.
fn repair_overlap<T, F>(slice: &mut [T], mid: usize, leaf: usize, threads: usize, compare: &F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let overlap = overlap(slice, mid, compare);
    if !overlap.is_empty() {
        quicksort(&mut slice[overlap], leaf, threads, 0, compare);
    }
}

/// The items of the sorted runs `slice[..mid]` and `slice[mid..]` that are
/// not in their places yet.
fn overlap<T, F>(slice: &[T], mid: usize, compare: &F) -> Range<usize>
where
    F: Fn(&T, &T) -> Ordering,
{
    let (left, right) = slice.split_at(mid);
    if let (Some(last), Some(first)) = (left.last(), right.first())
        && compare(first, last) == Ordering::Less
    {
        let start = left.partition_point(|item| compare(first, item) != Ordering::Less);
        let end = mid + right.partition_point(|item| compare(item, last) == Ordering::Less);
        // A comparison that contradicts itself may get these wrong.
        return start..end.max(start);
    }
    mid..mid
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
/// has its own (see [`partition_with_pivots`]), and they are neighbours in
/// the sorted sample, so only the few items between the lowest and the
/// highest of them can end up on the wrong side.
fn partition<T, F, P>(slice: &mut [T], threads: usize, compare: &F, goes_left: &P) -> usize
where
    T: Send,
    F: Fn(&T, &T) -> Ordering,
    P: Fn(&T, &T) -> bool + Sync,
{
    let len = slice.len();
    let chunks = threads.min(len / PARTITION_GRAIN).max(1);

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
    partition_with_pivots(slice, chunks, (sample - chunks) / 2, false, goes_left)
}

/// Partitions `slice` with `chunks` threads, each around one of the pivots
/// `slice[pivots..pivots + chunks]`.
///
/// Every thread partitions a chunk of its own around a pivot of its own, as
/// sharing one would need `T: Sync`. `ordered` tells that most items are
/// already on the right side.
fn partition_with_pivots<T, P>(
    slice: &mut [T],
    chunks: usize,
    pivots: usize,
    ordered: bool,
    goes_left: &P,
) -> usize
where
    T: Send,
    P: Fn(&T, &T) -> bool + Sync,
{
    // Hand the pivots to the chunks, as their first items.
    let chunk = slice.len().div_ceil(chunks);
    debug_assert!(
        (1..chunks).all(|i| !(pivots..pivots + chunks).contains(&(i * chunk))),
        "a chunk must not start with the pivot of another"
    );
    for i in 0..chunks {
        slice.swap(pivots + i, i * chunk);
    }
    partition_chunks(slice, chunk, ordered, goes_left)
}

/// Partitions each `chunk` items of `slice` around the first of them, in
/// parallel, and gathers the left sides at the front.
fn partition_chunks<T, P>(slice: &mut [T], chunk: usize, ordered: bool, goes_left: &P) -> usize
where
    T: Send,
    P: Fn(&T, &T) -> bool + Sync,
{
    if slice.len() <= chunk {
        return partition_around_first(slice, ordered, goes_left);
    }
    let mid = half_of_blocks(slice.len(), chunk);
    let (front, back) = slice.split_at_mut(mid);
    let (left_front, left_back) = crate::join(
        || partition_chunks(front, chunk, ordered, goes_left),
        || partition_chunks(back, chunk, ordered, goes_left),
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
fn partition_around_first<T, P>(slice: &mut [T], ordered: bool, goes_left: &P) -> usize
where
    P: Fn(&T, &T) -> bool,
{
    let Some((pivot, items)) = slice.split_first_mut() else {
        return 0;
    };
    let left = if ordered {
        partition_ordered(items, |item| goes_left(item, pivot))
    } else if size_of::<T>() <= LARGE_ITEM {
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
    start + partition_ordered(&mut items[start..end], goes_left)
}

/// Partitions with a branch on every comparison, which the processor
/// predicts well if most items are on the right side already.
fn partition_ordered<T>(items: &mut [T], goes_left: impl Fn(&T) -> bool) -> usize {
    // `items[..start]` go left and `items[end..]` go right.
    let (mut start, mut end) = (0, items.len());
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
    fn strays_return_to_their_places() {
        let sorted: Vec<u64> = (0..1000).collect();
        // (position, value) of the strays, and whether they are few enough.
        let few: [&[(usize, u64)]; 6] = [
            &[],
            &[(0, 2000)],
            &[(999, 0)],
            &[(0, 2000), (1, 2001), (2, 2002), (3, 5)],
            &[(500, 1), (501, 900), (502, 2), (503, 901), (504, 902)],
            &[(10, 700), (400, 20), (600, 20), (998, 0), (999, 0)],
        ];
        for strays in few {
            let mut values = sorted.clone();
            for &(i, value) in strays {
                values[i] = value;
            }
            let mut expected = values.clone();
            expected.sort_unstable();
            assert!(return_strays(&mut values, &u64::cmp));
            assert_eq!(values, expected, "{strays:?}");
        }
        let mut values = scrambled(1000);
        assert!(!return_strays(&mut values, &u64::cmp));
        let mut expected = scrambled(1000);
        expected.sort_unstable();
        values.sort_unstable();
        assert_eq!(values, expected, "giving up must not lose items");
    }

    #[test]
    fn reverses_in_parallel() {
        for len in [0, 1, 2, 3, 40_000, 200_003] {
            let mut values: Vec<u32> = (0..len).collect();
            reverse(&mut values);
            assert!(values.into_iter().eq((0..len).rev()), "len {len}");
        }
    }

    #[test]
    fn all_partitions_split_around_the_pivot() {
        for len in [0, 1, 2, 255, 256, 257, 1000, 5000] {
            for pivot in [0, 1 << 42, 1 << 43, u64::MAX] {
                let input = scrambled(len);
                let expected = input.iter().filter(|&&x| x < pivot).count();
                for partition in [
                    partition_small::<u64> as fn(&mut [u64], _) -> usize,
                    partition_large::<u64>,
                    partition_ordered::<u64>,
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
