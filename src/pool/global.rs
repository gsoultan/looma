// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use std::sync::OnceLock;

use super::{BuildError, ThreadPool, ThreadPoolBuilder};

static GLOBAL: OnceLock<ThreadPool> = OnceLock::new();

/// Returns the global pool, creating it with default settings on first use.
///
/// # Panics
///
/// Panics if the global pool has to be created and a thread cannot be
/// spawned.
pub(crate) fn get() -> &'static ThreadPool {
    GLOBAL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .build()
            .expect("spindle: failed to start the global thread pool")
    })
}

pub(crate) fn install(pool: ThreadPool) -> Result<(), BuildError> {
    GLOBAL
        .set(pool)
        .map_err(|_| BuildError::GlobalPoolAlreadyInitialized)
}
