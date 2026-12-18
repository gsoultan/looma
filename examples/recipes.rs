// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Short recipes for common jobs. Run with
//! `cargo run --release --example recipes`.

use std::collections::HashMap;

use looma::prelude::*;

/// Word counts: one map per thread with `fold`, merged with `reduce`.
fn word_counts(lines: &[&str]) -> HashMap<String, usize> {
    lines
        .par_iter()
        .fold(HashMap::new, |mut counts: HashMap<String, usize>, line| {
            for word in line.split_whitespace() {
                *counts.entry(word.to_lowercase()).or_default() += 1;
            }
            counts
        })
        .reduce(HashMap::new, |mut a, b| {
            for (word, n) in b {
                *a.entry(word).or_default() += n;
            }
            a
        })
}

/// Parsing that stops at the first bad record.
fn parse_all(records: &[&str]) -> Result<Vec<u32>, std::num::ParseIntError> {
    records
        .par_iter()
        .map(|r| r.trim().parse::<u32>())
        .collect()
}

/// A per-thread scratch buffer, created once per thread instead of per item.
fn checksums(blocks: &[Vec<u8>]) -> Vec<u64> {
    blocks
        .par_iter()
        .map_init(Vec::new, |scratch: &mut Vec<u8>, block| {
            scratch.clear();
            scratch.extend(block.iter().map(|b| b.rotate_left(3)));
            scratch.iter().map(|&b| u64::from(b)).sum()
        })
        .collect()
}

/// Bit-identical float sums, whatever the thread count.
#[allow(clippy::cast_precision_loss)] // lengths here are far below 2^52
fn stable_mean(values: &[f64]) -> f64 {
    let sum =
        looma::map_reduce_deterministic(0..values.len(), 4096, || 0.0, |i| values[i], |a, b| a + b);
    sum / values.len() as f64
}

/// Sort records by a key, then find the first one above a threshold.
fn sort_and_search(mut scores: Vec<(u32, &str)>) -> Option<&str> {
    scores.par_sort_unstable_by_key(|&(score, _)| std::cmp::Reverse(score));
    scores
        .par_iter()
        .find_first(|&&(score, _)| score < 50)
        .map(|&(_, name)| name)
}

/// Unrelated tasks that borrow local data.
fn load_and_index(text: &str) -> (usize, Vec<usize>) {
    let mut words = 0;
    let mut line_starts = Vec::new();
    looma::scope(|s| {
        s.spawn(|_| words = text.split_whitespace().count());
        s.spawn(|_| {
            line_starts = std::iter::once(0)
                .chain(text.match_indices('\n').map(|(i, _)| i + 1))
                .collect();
        });
    });
    (words, line_starts)
}

fn main() {
    let lines = ["the quick brown fox", "The lazy dog", "the end"];
    let counts = word_counts(&lines);
    println!("'the' appears {} times", counts["the"]);

    println!("{:?}", parse_all(&["1", " 2", "3 "]));
    println!("{}", parse_all(&["1", "two", "3"]).is_err());

    let blocks: Vec<Vec<u8>> = (0..8u8).map(|i| vec![i; 1000]).collect();
    println!("{:?}", &checksums(&blocks)[..3]);

    let values: Vec<f64> = (0..100_000).map(|i| f64::from(i) * 0.1).collect();
    println!("mean = {}", stable_mean(&values));

    let scores = vec![(70, "ada"), (40, "bob"), (90, "cy"), (45, "dee")];
    println!("first below 50: {:?}", sort_and_search(scores));

    println!("{:?}", load_and_index("one two\nthree\nfour five six"));
}
