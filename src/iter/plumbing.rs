// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Parallel iterators over your own collections.
//!
//! [`ParallelIterator`] itself cannot be implemented outside looma.
//! Instead, describe your items with one of four small traits, none of which
//! needs `unsafe` code, and turn that into a parallel iterator:
//!
//! | Your data | Trait | Turned into an iterator by |
//! |---|---|---|
//! | Is in a collection that has a parallel iterator, as items of another type | [`MapItem`] | [`map_items`] |
//! | Any range of items can be read through a shared reference | [`Source`] | [`from_source`] |
//! | Can be cut in two at an index: `&mut` or owned items | [`Producer`] | [`from_producer`] |
//! | Can be cut in two somewhere: trees, hash tables | [`UnindexedProducer`] | [`from_unindexed`] |
//!
//! Take the first one that fits. The first two allocate nothing and take no
//! lock. The other two keep the parts that no thread has taken yet in a
//! small allocated list, behind a lock that is taken once per piece of
//! work.
//!
//! Then implement [`IntoParallelIterator`](super::IntoParallelIterator) for
//! a reference to the collection, which also gives it `par_iter` or
//! `par_iter_mut`:
//!
//! ```
//! use looma::iter::plumbing::{FromSource, Source, from_source};
//! use looma::prelude::*;
//! use std::ops::Range;
//!
//! /// A map that keeps its entries in insertion order.
//! struct OrderedMap {
//!     entries: Vec<(String, u32)>,
//! }
//!
//! /// Names the items of the iterator and how to get at some of them.
//! struct Entries<'a>(&'a [(String, u32)]);
//!
//! impl<'a> Source for Entries<'a> {
//!     type Item = (&'a str, u32);
//!
//!     fn len(&self) -> usize {
//!         self.0.len()
//!     }
//!
//!     fn items(&self, range: Range<usize>) -> impl DoubleEndedIterator<Item = Self::Item> {
//!         self.0[range].iter().map(|(name, count)| (name.as_str(), *count))
//!     }
//! }
//!
//! impl<'a> IntoParallelIterator for &'a OrderedMap {
//!     type Iter = FromSource<Entries<'a>>;
//!     type Item = (&'a str, u32);
//!
//!     fn into_par_iter(self) -> Self::Iter {
//!         from_source(Entries(&self.entries))
//!     }
//! }
//!
//! let stock = OrderedMap { entries: vec![("bolts".into(), 40), ("nuts".into(), 7)] };
//! assert_eq!(stock.par_iter().map(|(_, count)| count).sum::<u32>(), 47);
//! // An indexed iterator, with everything that this brings.
//! assert_eq!(stock.par_iter().rev().position_first(|(name, _)| name == "nuts"), Some(0));
//! ```
//!
//! ## Without any of these traits
//!
//! A function can return a chain of looma's iterators without naming its
//! type. This is also how to write an adapter of your own:
//!
//! ```
//! use looma::prelude::*;
//! use std::sync::atomic::{AtomicUsize, Ordering};
//!
//! trait Counted: ParallelIterator {
//!     /// Counts the items that pass.
//!     fn counted(self, count: &AtomicUsize) -> impl ParallelIterator<Item = Self::Item> {
//!         self.inspect(|_| {
//!             count.fetch_add(1, Ordering::Relaxed);
//!         })
//!     }
//! }
//! impl<I: ParallelIterator> Counted for I {}
//!
//! let seen = AtomicUsize::new(0);
//! (0..100u32).into_par_iter().counted(&seen).for_each(|_| {});
//! assert_eq!(seen.into_inner(), 100);
//! ```
//!
//! ## Coming from rayon
//!
//! An implementation of rayon's `Producer` also is one of this
//! [`Producer`]. Where you implement `ParallelIterator` by forwarding to an
//! iterator after a `map`, use [`MapItem`]. [`UnindexedProducer`] has `into_iter` in place of
//! `fold_with`. Consumers and folders do not exist here: looma pulls items
//! out of iterators instead of pushing them into folders.

mod map_item;
mod producer;
mod source;
mod unindexed;

pub use map_item::{MapItem, MapItems, map_items};
pub use producer::{FromProducer, Producer, from_producer};
pub use source::{FromSource, Source, from_source};
pub use unindexed::{FromUnindexed, UnindexedProducer, from_unindexed};

#[allow(unused_imports)] // for the docs
use super::ParallelIterator;
use crate::pool::PieceLen;

/// The bounds that a user asked for, which may be nonsense.
fn piece_len(min: usize, max: usize) -> PieceLen {
    PieceLen {
        min: min.max(1),
        max: max.max(1),
    }
}
