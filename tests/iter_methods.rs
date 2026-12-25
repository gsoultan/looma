// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! The less common iterator methods and sources, each compared with its
//! sequential counterpart in the standard library.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use looma::ThreadPool;
use looma::prelude::*;

/// Lengths around the sizes where the work is split differently.
const LENGTHS: &[usize] = if cfg!(miri) {
    &[0, 1, 5, 70, 150]
} else {
    &[0, 1, 2, 63, 64, 65, 1000, 20_000]
};

/// Runs `test` on pools of different sizes.
fn on_pools(test: impl Fn()) {
    for threads in if cfg!(miri) {
        vec![2]
    } else {
        vec![1, 2, 4, 7]
    } {
        let pool = ThreadPool::builder().num_threads(threads).build().unwrap();
        pool.install(&test);
    }
}

/// Numbers with many repetitions, in no particular order.
fn numbers(len: usize) -> Vec<u32> {
    (0..u32::MAX)
        .map(|i| i.wrapping_mul(0x9e37_79b9) >> 25)
        .take(len)
        .collect()
}

#[test]
fn state_from_a_clone_is_private_to_a_piece() {
    on_pools(|| {
        for &len in LENGTHS {
            let mapped: Vec<(bool, usize)> = (0..len)
                .into_par_iter()
                .map_with(Vec::new(), |seen, i| {
                    // Pieces are contiguous, so a state sees neighbours.
                    let follows = seen.last().is_none_or(|&last| last + 1 == i);
                    seen.push(i);
                    (follows, i)
                })
                .collect();
            assert!(mapped.iter().all(|(follows, _)| *follows));
            assert!(mapped.iter().map(|(_, i)| *i).eq(0..len));
            let back: Vec<usize> = (0..len)
                .into_par_iter()
                .map_with((), |(), i| i)
                .rev()
                .collect();
            assert!(back.into_iter().eq((0..len).rev()));
        }
    });
}

#[test]
fn a_state_that_is_not_sync_can_be_cloned() {
    let (sender, receiver) = mpsc::channel();
    (0..500u32)
        .into_par_iter()
        .for_each_with((sender, Cell::new(0)), |(sender, count), x| {
            count.set(count.get() + 1);
            sender.send(x).unwrap();
        });
    // Every clone of the sender is gone, or this would not end.
    assert_eq!(receiver.iter().sum::<u32>(), (0..500).sum());
}

#[test]
fn folds_match_the_sequential_sum() {
    on_pools(|| {
        for &len in LENGTHS {
            let values = numbers(len);
            let sum: u32 = values.iter().sum();
            let add = |sum: u32, x: &u32| sum + x;
            assert_eq!(values.par_iter().fold_with(0, add).sum::<u32>(), sum);
            let add = |sum: u32, x: &u32| sum.checked_add(*x).ok_or("overflow");
            let folded = values.par_iter().try_fold(|| 0, add);
            assert_eq!(folded.try_reduce(|| 0, |a, b| add(a, &b)), Ok(sum));
            let folded = values.par_iter().try_fold_with(0, add);
            assert_eq!(
                folded.try_reduce_with(|a, b| add(a, &b)).unwrap_or(Ok(0)),
                Ok(sum)
            );
        }
    });
}

#[test]
fn an_error_ends_a_fold() {
    on_pools(|| {
        for &len in LENGTHS {
            let calls = AtomicUsize::new(0);
            let folded = (0..len)
                .into_par_iter()
                .try_fold(
                    || (),
                    |(), i| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        if i == len / 2 { Err(i) } else { Ok(()) }
                    },
                )
                .try_reduce(|| (), |(), ()| Ok(()));
            assert_eq!(folded, if len == 0 { Ok(()) } else { Err(len / 2) });
            assert!(calls.into_inner() <= len);

            let failed = (0..len)
                .into_par_iter()
                .try_for_each_init(|| 0, |_, i| if i == len / 2 { Err(i) } else { Ok(()) });
            assert_eq!(failed, folded);
            let failed = (0..len)
                .into_par_iter()
                .try_for_each_with(0, |_, i| if i == len / 2 { Err(i) } else { Ok(()) });
            assert_eq!(failed, folded);
        }
    });
}

#[test]
fn every_item_is_dropped_after_an_error() {
    on_pools(|| {
        let token = Arc::new(());
        let items: Vec<Arc<()>> = vec![Arc::clone(&token); if cfg!(miri) { 100 } else { 5000 }];
        let failed = items
            .into_par_iter()
            .try_fold(|| (), |(), _| Err::<(), _>("no"))
            .try_reduce(|| (), |(), ()| Ok(()));
        assert_eq!(failed, Err("no"));
        assert_eq!(Arc::strong_count(&token), 1);
    });
}

#[test]
fn inspect_and_update_pass_items_on() {
    on_pools(|| {
        for &len in LENGTHS {
            let seen = AtomicUsize::new(0);
            let items: Vec<usize> = (0..len)
                .into_par_iter()
                .inspect(|&i| {
                    seen.fetch_add(i, Ordering::Relaxed);
                })
                .update(|i| *i *= 2)
                .rev()
                .collect();
            assert!(items.into_iter().eq((0..len).rev().map(|i| i * 2)));
            assert_eq!(seen.into_inner(), (0..len).sum());
        }
    });
}

#[test]
fn flatten_keeps_the_order() {
    on_pools(|| {
        for &len in LENGTHS {
            let rows: Vec<Vec<usize>> = (0..len).map(|i| vec![i; i % 4]).collect();
            let expected: Vec<usize> = rows.iter().flatten().copied().collect();
            let flat: Vec<usize> = rows.par_iter().flatten().copied().collect();
            assert_eq!(flat, expected);
            let flat: Vec<usize> = rows.par_iter().flatten_iter().copied().collect();
            assert_eq!(flat, expected);
            let nested: Vec<usize> = [rows].into_par_iter().flatten().flatten().collect();
            assert_eq!(nested, expected);
        }
    });
}

#[test]
fn reduce_with_has_no_value_for_no_items() {
    on_pools(|| {
        for &len in LENGTHS {
            let values = numbers(len);
            let sum = values.par_iter().copied().reduce_with(|a, b| a + b);
            assert_eq!(sum, values.iter().copied().reduce(|a, b| a + b));
        }
    });
}

#[test]
fn the_last_match_is_found() {
    on_pools(|| {
        for &len in LENGTHS {
            let values = numbers(len);
            for wanted in [0, 1, 50, 1000] {
                let place = values.iter().rposition(|&x| x == wanted);
                assert_eq!(values.par_iter().position_last(|&x| x == wanted), place);
                // By address, to tell equal items apart.
                let found = values.par_iter().find_last(|&&x| x == wanted);
                assert!(match (found, place) {
                    (Some(found), Some(place)) => std::ptr::eq(found, &raw const values[place]),
                    (None, None) => true,
                    _ => false,
                });
                let mapped = (0..len)
                    .into_par_iter()
                    .filter(|i| i % 2 == 0)
                    .find_map_last(|i| (values[i] == wanted).then_some(i));
                let expected = (0..len).rev().find(|i| i % 2 == 0 && values[*i] == wanted);
                assert_eq!(mapped, expected);
            }
        }
    });
}

#[test]
fn a_search_from_the_back_drops_owned_items() {
    on_pools(|| {
        let token = Arc::new(());
        let items: Vec<(usize, Arc<()>)> = (0..300).map(|i| (i, Arc::clone(&token))).collect();
        let found = items.into_par_iter().find_last(|(i, _)| *i < 280);
        assert_eq!(found.map(|(i, _)| i), Some(279));
        assert_eq!(Arc::strong_count(&token), 1);
    });
}

#[test]
fn chunks_match_the_chunks_of_a_slice() {
    on_pools(|| {
        for &len in LENGTHS {
            let values = numbers(len);
            for size in [1, 2, 7, 64, 1001, usize::MAX] {
                let expected: Vec<Vec<u32>> = values.chunks(size).map(<[u32]>::to_vec).collect();
                let chunks: Vec<Vec<u32>> = values.par_iter().copied().chunks(size).collect();
                assert_eq!(chunks, expected);
                let mut back: Vec<Vec<u32>> =
                    values.par_iter().copied().chunks(size).rev().collect();
                back.reverse();
                assert_eq!(back, expected);
                let middle: Vec<Vec<u32>> = values
                    .par_iter()
                    .copied()
                    .chunks(size)
                    .skip(1)
                    .take(2)
                    .collect();
                assert!(middle.iter().eq(expected.iter().skip(1).take(2)));
                let nested: Vec<Vec<u32>> = [()]
                    .par_iter()
                    .flat_map(|()| values.par_iter().copied().chunks(size))
                    .collect();
                assert_eq!(nested, expected);
            }
        }
    });
}

#[test]
fn chunks_drop_what_is_not_reached() {
    on_pools(|| {
        for reverse in [false, true] {
            let token = Arc::new(());
            let items: Vec<(usize, Arc<()>)> = (0..200).map(|i| (i, Arc::clone(&token))).collect();
            let chunks = items.into_par_iter().chunks(3);
            let hit = |chunk: &Vec<(usize, Arc<()>)>| chunk.iter().any(|(i, _)| *i == 100);
            let found = if reverse {
                chunks.rev().find_any(hit)
            } else {
                chunks.find_any(hit)
            };
            assert_eq!(found.unwrap()[1].0, 100);
            assert_eq!(Arc::strong_count(&token), 1);
        }
    });
}

#[test]
#[should_panic(expected = "same length")]
fn zip_eq_refuses_different_lengths() {
    let _ = [1, 2].par_iter().zip_eq(&[1]);
}

#[test]
fn comparisons_match_the_sequential_ones() {
    on_pools(|| {
        for &len in LENGTHS {
            let a = numbers(len);
            let mut others = vec![a.clone(), Vec::new(), vec![5]];
            for place in [0, len / 2, len.saturating_sub(1)] {
                if place < len {
                    let mut changed = a.clone();
                    changed[place] ^= 1;
                    others.push(changed);
                    others.push(a[..place].to_vec());
                }
            }
            for b in &others {
                assert_eq!(a.par_iter().cmp(b), a.iter().cmp(b));
                assert_eq!(a.par_iter().partial_cmp(b), a.iter().partial_cmp(b));
                assert_eq!(a.par_iter().eq(b), a == *b);
                assert_eq!(a.par_iter().ne(b), a != *b);
            }
        }
        let (a, b) = ([1.0, f64::NAN, 3.0], [1.0, 2.0, 4.0]);
        assert_eq!(a.par_iter().partial_cmp(&b), None);
        assert!(!a.par_iter().eq(&a));
    });
}

#[test]
fn runs_match_the_sequential_ones() {
    on_pools(|| {
        for &len in LENGTHS {
            for run in [1, 3, 100, len + 1] {
                let values: Vec<usize> = (0..len).map(|i| i / run).collect();
                let runs: Vec<&[usize]> = values.par_chunk_by(|a, b| a == b).collect();
                assert!(runs.into_iter().eq(values.chunk_by(|a, b| a == b)));
            }
            let values = numbers(len);
            let rising: Vec<&[u32]> = values.par_chunk_by(|a, b| a <= b).collect();
            assert!(rising.into_iter().eq(values.chunk_by(|a, b| a <= b)));
            // Searches take small blocks, which cut long runs often.
            let long = values.par_chunk_by(|_, _| true).find_first(|_| true);
            assert_eq!(long, values.chunk_by(|_, _| true).next());
        }
    });
}

#[test]
fn cached_keys_sort_stably_and_once_per_item() {
    on_pools(|| {
        for &len in LENGTHS {
            let mut items: Vec<(u32, usize)> = numbers(len).into_iter().zip(0..).collect();
            let mut expected = items.clone();
            expected.sort_by_cached_key(|item| item.0);
            let calls = AtomicUsize::new(0);
            items.par_sort_by_cached_key(|item| {
                calls.fetch_add(1, Ordering::Relaxed);
                item.0
            });
            assert_eq!(items, expected);
            assert_eq!(calls.into_inner(), len);
        }
        // Neither the items nor the keys have to be `Sync`.
        let mut cells: Vec<Cell<u32>> = numbers(100).into_iter().map(Cell::new).collect();
        cells.par_sort_by_cached_key(Clone::clone);
        assert!(cells.is_sorted());
    });
}

/// Texts that are awkward to cut: long and empty lines, characters of every
/// width, whitespace of several bytes, no line break at the end.
fn texts() -> Vec<String> {
    let mut texts: Vec<String> = [
        "",
        "\n",
        "\r\n",
        "\n\n",
        "a",
        "a\n",
        "a\r\nb",
        "ä\u{2003}ö",
        "\u{2003}",
        " x ",
    ]
    .map(String::from)
    .to_vec();
    let repeat = if cfg!(miri) { 6 } else { 400 };
    texts.push("the quick\u{2003}brown 🦀 fox\r\n\n  jümps över\n".repeat(repeat));
    texts.push("🦀".repeat(repeat));
    texts.push("word ".repeat(repeat) + &"long".repeat(repeat) + "\n" + &"\u{2003}".repeat(repeat));
    texts.push("\n".repeat(repeat) + "end");
    texts
}

#[test]
fn text_is_cut_like_the_sequential_iterators_do() {
    let texts = texts();
    on_pools(|| {
        for text in &texts {
            let text = text.as_str();
            assert!(
                text.par_lines()
                    .collect::<Vec<_>>()
                    .into_iter()
                    .eq(text.lines())
            );
            let words: Vec<&str> = text.par_split_whitespace().collect();
            assert!(words.into_iter().eq(text.split_whitespace()));
            assert_eq!(text.par_chars().collect::<String>(), text);
            let indices: Vec<(usize, char)> = text.par_char_indices().collect();
            assert!(indices.into_iter().eq(text.char_indices()));
            assert!(text.par_bytes().eq(text.as_bytes().par_iter().copied()));
            // In small blocks.
            let lines = text.par_lines().map(str::len).find_first(|&len| len > 3);
            assert_eq!(lines, text.lines().map(str::len).find(|&len| len > 3));
            let word = text.par_split_whitespace().find_last(|word| word.len() > 3);
            assert_eq!(word, text.split_whitespace().rfind(|word| word.len() > 3));
        }
    });
}

#[test]
fn collections_yield_every_item() {
    on_pools(|| {
        for &len in LENGTHS {
            let pairs = || (0..len).map(|i| (i, i * 3));
            let sum: usize = (0..len).map(|i| i * 4).sum();

            let mut map: HashMap<usize, usize> = pairs().collect();
            map.par_iter_mut().for_each(|(k, v)| *v += k);
            assert_eq!(map.par_iter().map(|(_, v)| v).sum::<usize>(), sum);
            assert_eq!(map.into_par_iter().map(|(_, v)| v).sum::<usize>(), sum);

            let mut map: BTreeMap<usize, usize> = pairs().collect();
            map.par_iter_mut().for_each(|(k, v)| *v += k);
            let keys: Vec<&usize> = map.par_iter().map(|(k, _)| k).collect();
            assert!(keys.into_iter().eq(map.keys()));
            assert_eq!(map.into_par_iter().map(|(_, v)| v).sum::<usize>(), sum);

            let set: HashSet<usize> = (0..len).collect();
            assert_eq!(set.par_iter().count(), len);
            assert_eq!(set.into_par_iter().collect::<HashSet<_>>().len(), len);
            let set: BTreeSet<usize> = (0..len).collect();
            assert!(set.par_iter().copied().eq(0..len));
            assert!(set.into_par_iter().eq(0..len));
            let heap: BinaryHeap<usize> = (0..len).collect();
            assert_eq!(heap.par_iter().max(), heap.peek());
            assert_eq!(heap.into_par_iter().max(), len.checked_sub(1));

            let mut list: LinkedList<usize> = (0..len).collect();
            list.par_iter_mut().for_each(|x| *x += 1);
            assert!(list.par_iter().copied().eq(1..len + 1));
            assert!(list.into_par_iter().eq(1..len + 1));

            // Wrapped around the end of its buffer.
            let mut deque: VecDeque<usize> = (len / 2..len).collect();
            (0..len / 2).rev().for_each(|i| deque.push_front(i));
            deque.par_iter_mut().for_each(|x| *x += 1);
            assert!(deque.par_iter().copied().eq(1..len + 1));
            assert!(deque.into_par_iter().eq(1..len + 1));
        }
        assert_eq!(Some(3).par_iter().sum::<i32>(), 3);
        assert_eq!(None::<i32>.into_par_iter().count(), 0);
        assert_eq!(Err::<i32, _>("no").into_par_iter().count(), 0);
        let rows: Vec<i32> = [1, 2].into_par_iter().flat_map(|x| [x, x * 10]).collect();
        assert_eq!(rows, [1, 10, 2, 20]);
    });
}
