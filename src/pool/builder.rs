// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::fmt;
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use super::registry::Registry;
use super::{ThreadPool, global};
use crate::sync::SpinPolicy;

/// Default busy-wait budget before a thread yields, then parks: long enough
/// that back-to-back parallel loops never pay for a syscall, short enough
/// that an idle pool goes quiet almost immediately.
const DEFAULT_SPIN: Duration = Duration::from_micros(20);
const DEFAULT_YIELDS: u32 = 4;

/// Configures and builds a [`ThreadPool`].
///
/// ```
/// let pool = spindle::ThreadPool::builder().num_threads(4).build()?;
/// assert_eq!(pool.num_threads(), 4);
/// # Ok::<(), spindle::BuildError>(())
/// ```
#[derive(Clone, Debug)]
#[must_use]
pub struct ThreadPoolBuilder {
    num_threads: Option<NonZeroUsize>,
    spin: SpinPolicy,
    stack_size: Option<usize>,
    pin_threads: bool,
}

impl Default for ThreadPoolBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadPoolBuilder {
    /// Creates a builder with default settings.
    pub fn new() -> Self {
        Self {
            num_threads: None,
            spin: SpinPolicy {
                spin: DEFAULT_SPIN,
                yields: DEFAULT_YIELDS,
            },
            stack_size: None,
            pin_threads: false,
        }
    }

    /// Sets the number of participating threads, including the caller.
    ///
    /// `0` (the default) means [`std::thread::available_parallelism`].
    pub fn num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = NonZeroUsize::new(num_threads);
        self
    }

    /// Sets how long an idle thread busy-waits for new work before it
    /// starts yielding and then sleeps. Defaults to 20 µs.
    ///
    /// Longer budgets lower latency for bursts of small parallel calls;
    /// shorter ones save CPU when calls are rare. Zero skips spinning.
    pub fn spin_duration(mut self, spin: Duration) -> Self {
        self.spin.spin = spin;
        self
    }

    /// Sets how many times an idle thread calls [`std::thread::yield_now`]
    /// after spinning and before it sleeps.
    pub fn yield_iterations(mut self, yields: u32) -> Self {
        self.spin.yields = yields;
        self
    }

    /// Sets the stack size of the worker threads, in bytes.
    pub fn stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = Some(bytes);
        self
    }

    /// Pins worker `i` to core `i` (wrapping), so workers do not migrate.
    ///
    /// Requires the `affinity` feature; ignored on platforms where pinning
    /// is not supported. The calling thread is never pinned.
    #[cfg(feature = "affinity")]
    pub fn pin_threads(mut self, pin: bool) -> Self {
        self.pin_threads = pin;
        self
    }

    /// Spawns the worker threads and returns the pool.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::Spawn`] if the OS refuses to create a thread.
    pub fn build(self) -> Result<ThreadPool, BuildError> {
        let participants = self
            .num_threads
            .or_else(|| thread::available_parallelism().ok())
            .map_or(1, NonZeroUsize::get);
        let registry = Arc::new(Registry::new(participants, self.spin));
        let cores = CoreIds::detect(self.pin_threads);

        let mut pool = ThreadPool {
            registry,
            workers: Vec::with_capacity(participants - 1),
        };
        for index in 1..participants {
            let registry = Arc::clone(&pool.registry);
            let core = cores.get(index);
            let mut thread = thread::Builder::new().name(format!("spindle-{index}"));
            if let Some(bytes) = self.stack_size {
                thread = thread.stack_size(bytes);
            }
            let spawned = thread.spawn(move || {
                CoreIds::pin(core);
                registry.worker_main(index);
            });
            match spawned {
                Ok(handle) => pool.workers.push(handle),
                // Dropping `pool` stops and joins the workers spawned so far.
                Err(error) => return Err(BuildError::Spawn(error)),
            }
        }
        Ok(pool)
    }

    /// Builds the pool and installs it as the global pool used by the free
    /// functions such as [`for_each_index`](crate::for_each_index).
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::GlobalPoolAlreadyInitialized`] if the global
    /// pool already exists (it is created lazily on first use), or
    /// [`BuildError::Spawn`] if a thread could not be created.
    pub fn build_global(self) -> Result<(), BuildError> {
        global::install(self.build()?)
    }
}

/// Error returned when a pool cannot be built.
#[derive(Debug)]
#[non_exhaustive]
pub enum BuildError {
    /// The OS failed to spawn a worker thread.
    Spawn(io::Error),
    /// [`ThreadPoolBuilder::build_global`] was called after the global pool
    /// had already been created.
    GlobalPoolAlreadyInitialized,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(_) => f.write_str("failed to spawn a worker thread"),
            Self::GlobalPoolAlreadyInitialized => {
                f.write_str("the global thread pool has already been initialized")
            }
        }
    }
}

impl Error for BuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Spawn(error) => Some(error),
            Self::GlobalPoolAlreadyInitialized => None,
        }
    }
}

/// Core ids to pin workers to; empty when pinning is off or unsupported.
struct CoreIds {
    #[cfg(feature = "affinity")]
    ids: Vec<core_affinity::CoreId>,
}

#[cfg(feature = "affinity")]
type Core = Option<core_affinity::CoreId>;
#[cfg(not(feature = "affinity"))]
type Core = Option<()>;

impl CoreIds {
    #[cfg(feature = "affinity")]
    fn detect(enabled: bool) -> Self {
        let ids = if enabled {
            core_affinity::get_core_ids().unwrap_or_default()
        } else {
            Vec::new()
        };
        Self { ids }
    }

    #[cfg(not(feature = "affinity"))]
    fn detect(_enabled: bool) -> Self {
        Self {}
    }

    #[cfg(feature = "affinity")]
    fn get(&self, index: usize) -> Core {
        (!self.ids.is_empty()).then(|| self.ids[index % self.ids.len()])
    }

    #[cfg(not(feature = "affinity"))]
    #[allow(clippy::unused_self)]
    fn get(&self, _index: usize) -> Core {
        None
    }

    #[cfg(feature = "affinity")]
    fn pin(core: Core) {
        if let Some(core) = core {
            // Best effort: an unpinned worker is still correct.
            let _ = core_affinity::set_for_current(core);
        }
    }

    #[cfg(not(feature = "affinity"))]
    fn pin(_core: Core) {}
}
