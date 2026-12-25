// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators over text.
//!
//! The base indices of these sources are the bytes of the text. An item
//! belongs to the piece in which it begins, so a piece first looks for the
//! first beginning within its own bytes, and then finishes its last item
//! beyond them. Each byte is therefore looked at no more than twice.

use core::ops::Range;

use super::{Copied, Internal, IntoParallelIterator, Iter, ParallelIterator};

/// Parallel methods on strings.
///
/// Bytes are what is split between the threads. The iterators, except for
/// [`par_bytes`](Self::par_bytes), are not indexed, because the position of
/// an item is not known before everything in front of it was read.
pub trait ParallelString {
    /// Returns a parallel iterator over the lines, like [`str::lines`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let log = "ok\nerror: disk\r\nok\n\nerror: net\n";
    /// let errors: Vec<&str> = log.par_lines().filter(|line| line.starts_with("error")).collect();
    /// assert_eq!(errors, ["error: disk", "error: net"]);
    /// assert_eq!(log.par_lines().count(), 5);
    /// ```
    fn par_lines(&self) -> Lines<'_>;

    /// Returns a parallel iterator over the words, like
    /// [`str::split_whitespace`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let words: Vec<&str> = "  in  parallel\n".par_split_whitespace().collect();
    /// assert_eq!(words, ["in", "parallel"]);
    /// ```
    fn par_split_whitespace(&self) -> SplitWhitespace<'_>;

    /// Returns a parallel iterator over the characters, like
    /// [`str::chars`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let vowels = "parallel".par_chars().filter(|c| "aeiou".contains(*c)).count();
    /// assert_eq!(vowels, 3);
    /// ```
    fn par_chars(&self) -> Chars<'_>;

    /// Returns a parallel iterator over the characters and the position of
    /// their first bytes, like [`str::char_indices`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// let found: Vec<(usize, char)> = "aéb".par_char_indices().collect();
    /// assert_eq!(found, [(0, 'a'), (1, 'é'), (3, 'b')]);
    /// ```
    fn par_char_indices(&self) -> CharIndices<'_>;

    /// Returns a parallel iterator over the bytes, like [`str::bytes`].
    ///
    /// ```
    /// use looma::prelude::*;
    ///
    /// assert_eq!("a b c".par_bytes().position_first(|b| b == b' '), Some(1));
    /// ```
    fn par_bytes(&self) -> Copied<Iter<'_, u8>>;
}

impl ParallelString for str {
    fn par_lines(&self) -> Lines<'_> {
        Lines { text: self }
    }

    fn par_split_whitespace(&self) -> SplitWhitespace<'_> {
        SplitWhitespace { text: self }
    }

    fn par_chars(&self) -> Chars<'_> {
        Chars { text: self }
    }

    fn par_char_indices(&self) -> CharIndices<'_> {
        CharIndices { text: self }
    }

    fn par_bytes(&self) -> Copied<Iter<'_, u8>> {
        self.as_bytes().into_par_iter().copied()
    }
}

/// Parallel iterator over the lines of a string. See
/// [`ParallelString::par_lines`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Lines<'a> {
    text: &'a str,
}

impl<'a> Lines<'a> {
    /// The lines that begin at one of the bytes in `range`.
    fn region(&self, range: Range<usize>) -> &'a str {
        if range.is_empty() {
            return "";
        }
        // A line begins after a line break. Neither break nor beginning can
        // be inside a character: UTF-8 uses this byte for nothing else.
        let after_break = |within: Range<usize>| {
            let offset = within.start;
            self.text.as_bytes()[within]
                .iter()
                .position(|&byte| byte == b'\n')
                .map(|found| offset + found + 1)
        };
        let start = if range.start == 0 {
            Some(0)
        } else {
            after_break(range.start - 1..range.end - 1)
        };
        let Some(start) = start else {
            return "";
        };
        let end = after_break(range.end - 1..self.text.len()).unwrap_or(self.text.len());
        &self.text[start..end]
    }
}

impl<'a> ParallelIterator for Lines<'a> {
    type Item = &'a str;

    fn base_len(&self, _: Internal) -> usize {
        self.text.len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a str> {
        self.region(range).lines()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a str> {
        self.text.lines()
    }
}

/// Parallel iterator over the words of a string. See
/// [`ParallelString::par_split_whitespace`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct SplitWhitespace<'a> {
    text: &'a str,
}

impl<'a> SplitWhitespace<'a> {
    /// The words that the piece `range` is responsible for: those between
    /// the first whitespace in it and the first whitespace after it. Words
    /// in front of the former belong to an earlier piece.
    fn region(&self, range: Range<usize>) -> &'a str {
        if range.is_empty() {
            return "";
        }
        let first_space = |within: Range<usize>| {
            let offset = within.start;
            self.text[within]
                .find(char::is_whitespace)
                .map(|found| offset + found)
        };
        let from = align(self.text, range.start);
        let to = align(self.text, range.end);
        let start = if from == 0 {
            Some(0)
        } else {
            first_space(from..to)
        };
        let Some(start) = start else {
            return "";
        };
        let end = first_space(to..self.text.len()).unwrap_or(self.text.len());
        &self.text[start..end]
    }
}

impl<'a> ParallelIterator for SplitWhitespace<'a> {
    type Item = &'a str;

    fn base_len(&self, _: Internal) -> usize {
        self.text.len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = &'a str> {
        self.region(range).split_whitespace()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = &'a str> {
        self.text.split_whitespace()
    }
}

/// Parallel iterator over the characters of a string. See
/// [`ParallelString::par_chars`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct Chars<'a> {
    text: &'a str,
}

impl ParallelIterator for Chars<'_> {
    type Item = char;

    fn base_len(&self, _: Internal) -> usize {
        self.text.len()
    }

    unsafe fn piece(&self, _: Internal, range: Range<usize>) -> impl Iterator<Item = char> {
        self.text[align(self.text, range.start)..align(self.text, range.end)].chars()
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = char> {
        self.text.chars()
    }
}

/// Parallel iterator over the characters of a string and their positions.
/// See [`ParallelString::par_char_indices`].
#[derive(Clone, Debug)]
#[must_use = "parallel iterators do nothing until a consumer is called"]
pub struct CharIndices<'a> {
    text: &'a str,
}

impl ParallelIterator for CharIndices<'_> {
    type Item = (usize, char);

    fn base_len(&self, _: Internal) -> usize {
        self.text.len()
    }

    unsafe fn piece(
        &self,
        _: Internal,
        range: Range<usize>,
    ) -> impl Iterator<Item = (usize, char)> {
        let start = align(self.text, range.start);
        self.text[start..align(self.text, range.end)]
            .char_indices()
            .map(move |(index, char)| (start + index, char))
    }

    fn into_seq(self, _: Internal) -> impl Iterator<Item = (usize, char)> {
        self.text.char_indices()
    }
}

/// The first position from `index` on where a character begins or the text
/// ends.
fn align(text: &str, mut index: usize) -> usize {
    while !text.is_char_boundary(index) {
        index += 1;
    }
    index
}
