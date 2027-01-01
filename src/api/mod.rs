// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

//! Public parallel operations.
//!
//! Each operation is a method on [`ThreadPool`](crate::ThreadPool) plus a
//! free function of the same name that uses the current pool (the global
//! one unless a pool was installed).

mod batch;
mod broadcast;
mod cancel;
mod for_each;
mod join;
mod reduce;
mod scope;
mod spawn;

pub use batch::run_all;
pub use broadcast::{BroadcastContext, broadcast};
pub use cancel::{CancelToken, for_each_range_cancellable};
pub use for_each::{for_each, for_each_index, for_each_mut, for_each_range, for_each_subslice_mut};
pub use join::join;
pub use reduce::{fold_reduce, fold_reduce_deterministic, map_reduce, map_reduce_deterministic};
pub use scope::{Scope, in_place_scope, scope};
pub use spawn::spawn;
