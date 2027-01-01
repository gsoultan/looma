// Copyright (c) 2026 Gembit Soultan Shirazi <gembit.soultan@gmail.com>
// SPDX-License-Identifier: MIT

use core::fmt;
use std::any::Any;
use std::env;
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::background::{Background, PanicHandler};
use super::context;
use super::registry::Registry;
use super::{ThreadPool, global};
use crate::sync::{Groups, SpinPolicy};

/// Default busy-wait budget before a thread yields, then parks: long enough
/// that back-to-back parallel loops never pay for a syscall, short enough
/// that an idle pool goes quiet almost immediately.
const DEFAULT_SPIN: Duration = Duration::from_micros(20);
const DEFAULT_YIELDS: u32 = 4;

/// Environment variable with the default number of threads, so that the
/// person who runs a program can set it without changing the program.
const NUM_THREADS_VARIABLE: &str = "LOOMA_NUM_THREADS";

/// Configures and builds a [`ThreadPool`].
///
/// ```
/// let pool = looma::ThreadPool::builder().num_threads(4).build()?;
/// assert_eq!(pool.num_threads(), 4);
/// # Ok::<(), looma::BuildError>(())
/// ```
#[derive(Clone)]
#[must_use]
pub struct ThreadPoolBuilder {
    num_threads: Option<NonZeroUsize>,
    spin: SpinPolicy,
    stack_size: Option<usize>,
    pin_threads: bool,
    /// Cores the workers are confined to; empty means every core.
    cores: Vec<usize>,
    thread_name: Option<Arc<NameFn>>,
    start_handler: Option<Arc<HandlerFn>>,
    exit_handler: Option<Arc<HandlerFn>>,
    panic_handler: Option<Arc<PanicHandler>>,
}

type NameFn = dyn Fn(usize) -> String + Send + Sync;
type HandlerFn = dyn Fn(usize) + Send + Sync;

impl fmt::Debug for ThreadPoolBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPoolBuilder")
            .field("num_threads", &self.num_threads)
            .field("spin", &self.spin)
            .field("stack_size", &self.stack_size)
            .field("pin_threads", &self.pin_threads)
            .field("cores", &self.cores)
            .field("thread_name", &self.thread_name.is_some())
            .field("start_handler", &self.start_handler.is_some())
            .field("exit_handler", &self.exit_handler.is_some())
            .field("panic_handler", &self.panic_handler.is_some())
            .finish()
    }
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
            cores: Vec::new(),
            thread_name: None,
            start_handler: None,
            exit_handler: None,
            panic_handler: None,
        }
    }

    /// Names worker threads: worker `i` (from 1; participant 0 is the
    /// calling thread) is named `name(i)`. Defaults to `looma-{i}`.
    ///
    /// Names show up in debuggers, profilers and panic messages. They are
    /// made once, when the thread is started. Number 0 is the thread that
    /// [`ThreadPool::spawn`] starts in the caller's place.
    ///
    /// ```
    /// let pool = looma::ThreadPool::builder()
    ///     .num_threads(2)
    ///     .thread_name(|i| format!("render-{i}"))
    ///     .build()?;
    /// pool.broadcast(|ctx| {
    ///     if ctx.index() == 1 {
    ///         assert_eq!(std::thread::current().name(), Some("render-1"));
    ///     }
    /// });
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn thread_name(mut self, name: impl Fn(usize) -> String + Send + Sync + 'static) -> Self {
        self.thread_name = Some(Arc::new(name));
        self
    }

    /// Runs `handler(i)` on worker `i` when it starts, before it takes
    /// part in any parallel call. Use it to set up thread-local state,
    /// register the thread with a profiler, or set its priority. It also
    /// runs, with 0, on the thread that [`ThreadPool::spawn`] starts.
    ///
    /// The handler must not panic: a panic aborts the process, since the
    /// pool cannot run without the worker.
    pub fn start_handler(mut self, handler: impl Fn(usize) + Send + Sync + 'static) -> Self {
        self.start_handler = Some(Arc::new(handler));
        self
    }

    /// Runs `handler(i)` on worker `i` when it exits, after the pool was
    /// dropped. Dropping the pool waits for every exit handler.
    ///
    /// The handler must not panic: a panic aborts the process.
    pub fn exit_handler(mut self, handler: impl Fn(usize) + Send + Sync + 'static) -> Self {
        self.exit_handler = Some(Arc::new(handler));
        self
    }

    /// Calls `handler` with the payload of every panic in a task started
    /// with [`ThreadPool::spawn`], on the thread that ran the task.
    ///
    /// Without a handler, such a panic aborts the process, because nobody
    /// waits for the task and could be told. So does a panic in the handler.
    /// All other parallel calls pass panics on to their caller instead.
    ///
    /// ```
    /// use std::sync::mpsc;
    ///
    /// let (sender, receiver) = mpsc::channel();
    /// let pool = looma::ThreadPool::builder()
    ///     .num_threads(2)
    ///     .panic_handler(move |_| sender.send("a task failed").unwrap())
    ///     .build()?;
    /// pool.spawn(|| panic!("this message goes to the panic hook as usual"));
    /// assert_eq!(receiver.recv(), Ok("a task failed"));
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    pub fn panic_handler(
        mut self,
        handler: impl Fn(Box<dyn Any + Send>) + Send + Sync + 'static,
    ) -> Self {
        self.panic_handler = Some(Arc::new(handler));
        self
    }

    /// Sets the number of participating threads, including the caller.
    ///
    /// `0` (the default) means, in this order:
    ///
    /// 1. one thread per core chosen with `pin_to_cores` (`affinity`
    ///    feature), if any;
    /// 2. the number in the environment variable `LOOMA_NUM_THREADS`, if it
    ///    is set to a positive number;
    /// 3. [`std::thread::available_parallelism`].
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

    /// Pins every worker to a CPU of its own, so workers do not migrate.
    ///
    /// On Linux, a pool with fewer threads than there are CPUs uses separate
    /// physical cores before it uses the second hardware thread of any core.
    /// A pool with more threads than CPUs starts over from the first CPU.
    ///
    /// To choose which cores, use [`pin_to_cores`](Self::pin_to_cores)
    /// instead.
    ///
    /// Requires the `affinity` feature; ignored on platforms where pinning
    /// is not supported. The calling thread is never pinned.
    #[cfg(feature = "affinity")]
    pub fn pin_threads(mut self, pin: bool) -> Self {
        self.pin_threads = pin;
        self
    }

    /// Confines the pool to the given cores: every worker is pinned to one
    /// of them, and the default thread count becomes `cores.len()`. A pool
    /// with fewer threads uses the lowest-numbered cores of the list; one
    /// with more threads puts several on a core.
    ///
    /// Use this to keep the pool off cores reserved for something else,
    /// such as an I/O runtime or a latency-sensitive thread. Core ids are
    /// the operating system's logical CPU numbers. An empty list removes
    /// the restriction.
    ///
    /// The calling thread takes part in every parallel call as participant
    /// 0 and is never pinned, since it belongs to the caller; pin it
    /// yourself if it must stay on these cores too.
    ///
    /// Requires the `affinity` feature; ignored on platforms where pinning
    /// is not supported.
    ///
    /// ```
    /// // Four threads on cores 4 to 7, leaving cores 0 to 3 alone.
    /// let pool = looma::ThreadPool::builder().pin_to_cores([4, 5, 6, 7]).build()?;
    /// assert_eq!(pool.num_threads(), 4);
    /// # Ok::<(), looma::BuildError>(())
    /// ```
    #[cfg(feature = "affinity")]
    pub fn pin_to_cores(mut self, cores: impl IntoIterator<Item = usize>) -> Self {
        self.cores = cores.into_iter().collect();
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
            .or_else(|| NonZeroUsize::new(self.cores.len()))
            .or_else(|| threads_from(&env::var(NUM_THREADS_VARIABLE).ok()?))
            .or_else(|| thread::available_parallelism().ok())
            .map_or(1, NonZeroUsize::get);
        let cores = CoreIds::detect(self.pin_threads, &self.cores, participants);
        let background = {
            let builder = self.clone();
            Background::new(
                // Not pinned, like the calling threads it stands in for.
                Box::new(move |registry| builder.start_thread(registry, 0, None)),
                self.panic_handler.clone(),
            )
        };
        let registry = Registry::new(
            participants,
            self.spin,
            cores.nodes(participants),
            background,
        );

        let mut pool = ThreadPool {
            registry,
            workers: Vec::with_capacity(participants - 1),
        };
        for index in 1..participants {
            match self.start_thread(Arc::clone(&pool.registry), index, cores.get(index)) {
                Ok(handle) => pool.workers.push(handle),
                // Dropping `pool` stops and joins the workers spawned so far.
                Err(error) => return Err(BuildError::Spawn(error)),
            }
        }
        Ok(pool)
    }

    /// Starts worker `index`, or the thread that stands in for the caller
    /// if that is 0.
    fn start_thread(
        &self,
        registry: Arc<Registry>,
        index: usize,
        core: Option<usize>,
    ) -> io::Result<JoinHandle<()>> {
        let name = match &self.thread_name {
            Some(name) => name(index),
            None => format!("looma-{index}"),
        };
        let mut thread = thread::Builder::new().name(name);
        if let Some(bytes) = self.stack_size {
            thread = thread.stack_size(bytes);
        }
        let start = self.start_handler.clone();
        let exit = self.exit_handler.clone();
        thread.spawn(move || {
            CoreIds::pin(core);
            if let Some(start) = start {
                run_handler(&*start, index);
            }
            if index == 0 {
                registry.stand_in_main();
            } else {
                registry.worker_main(index);
            }
            if let Some(exit) = exit {
                run_handler(&*exit, index);
            }
            // Destructors of thread-local variables run after this, when the
            // registry may be gone.
            context::unmark_worker_thread();
        })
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

/// The thread count in `value`. Anything but a positive number is ignored: a
/// typing error in the environment should not stop a program.
fn threads_from(value: &str) -> Option<NonZeroUsize> {
    value.trim().parse().ok()
}

/// Runs a start or exit handler, aborting the process if it panics: a
/// worker that died would leave every later parallel call waiting for it.
fn run_handler(handler: &HandlerFn, index: usize) {
    if panic::catch_unwind(AssertUnwindSafe(|| handler(index))).is_err() {
        eprintln!("looma: a thread start or exit handler panicked; aborting");
        std::process::abort();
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

/// CPUs to pin workers to, in pinning order and no more than there are
/// participants; empty when pinning is off or unsupported. On a NUMA machine
/// they are ordered node by node, so that consecutive participants share a
/// node.
#[cfg(feature = "affinity")]
struct CoreIds {
    cpus: Vec<usize>,
    topology: super::numa::Topology,
}
#[cfg(not(feature = "affinity"))]
struct CoreIds;

impl CoreIds {
    /// `chosen` wins over `pin_all`, which pins to every available core.
    #[cfg(feature = "affinity")]
    fn detect(pin_all: bool, chosen: &[usize], participants: usize) -> Self {
        let cores = if !chosen.is_empty() {
            super::affinity::Cores::from_list(chosen)
        } else if pin_all {
            super::affinity::Cores::detect()
        } else {
            return Self {
                cpus: Vec::new(),
                topology: super::numa::Topology::default(),
            };
        };
        let mut cpus: Vec<usize> = cores.iter().collect();
        if participants < cpus.len() && chosen.is_empty() {
            super::numa::separate_cores_first(&mut cpus);
        }
        Self::placed(cpus, super::numa::Topology::detect(), participants)
    }

    /// Uses the first `participants` of `cpus`. They are picked before
    /// ordering them by node: the other way round, a pool with a thread per
    /// physical core would fill both hardware threads of every core on the
    /// first node and leave the other nodes idle.
    #[cfg(feature = "affinity")]
    fn placed(mut cpus: Vec<usize>, topology: super::numa::Topology, participants: usize) -> Self {
        cpus.truncate(participants);
        topology.order_by_node(&mut cpus);
        Self { cpus, topology }
    }

    #[cfg(not(feature = "affinity"))]
    fn detect(_pin_all: bool, _chosen: &[usize], _participants: usize) -> Self {
        Self
    }

    #[cfg(feature = "affinity")]
    fn get(&self, index: usize) -> Option<usize> {
        (!self.cpus.is_empty()).then(|| self.cpus[index % self.cpus.len()])
    }

    #[cfg(not(feature = "affinity"))]
    #[allow(clippy::unused_self)]
    fn get(&self, _index: usize) -> Option<usize> {
        None
    }

    /// Which participants share a NUMA node. Participant `i` counts as
    /// being on the node of the CPU worker `i` is pinned to (the caller,
    /// participant 0, is not pinned and counts as being on the first one).
    /// One group unless the pool is pinned on a machine with several nodes.
    #[cfg(feature = "affinity")]
    fn nodes(&self, participants: usize) -> Groups {
        if self.cpus.is_empty() || self.topology.nodes() < 2 {
            return Groups::single(participants);
        }
        let node: Vec<u32> = (0..participants)
            .map(|index| self.topology.node_of(self.cpus[index % self.cpus.len()]))
            .collect();
        Groups::from_runs(&node, participants)
    }

    #[cfg(not(feature = "affinity"))]
    #[allow(clippy::unused_self)]
    fn nodes(&self, participants: usize) -> Groups {
        Groups::single(participants)
    }

    #[cfg(feature = "affinity")]
    fn pin(core: Option<usize>) {
        if let Some(cpu) = core {
            // Best effort: an unpinned worker is still correct.
            super::affinity::pin_current(cpu);
        }
    }

    #[cfg(not(feature = "affinity"))]
    fn pin(_core: Option<usize>) {}
}

#[cfg(all(test, feature = "affinity", not(loom)))]
mod tests {
    use super::CoreIds;
    use crate::pool::numa::Topology;

    /// Two sockets of four cores; hardware threads `n` and `n + 8` share a
    /// core, so CPUs 0-3 and 8-11 are on node 0.
    fn placed(participants: usize) -> CoreIds {
        let topology =
            Topology::from_nodes(&[&[0, 1, 2, 3, 8, 9, 10, 11], &[4, 5, 6, 7, 12, 13, 14, 15]]);
        CoreIds::placed((0..16).collect(), topology, participants)
    }

    #[test]
    fn a_thread_per_physical_core_uses_every_core_of_both_nodes() {
        let cores = placed(8);
        assert_eq!(cores.cpus, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        let nodes = cores.nodes(8);
        assert_eq!(
            (nodes.len(), nodes.peers(0), nodes.peers(7)),
            (2, 0..4, 4..8)
        );
    }

    #[test]
    fn hardware_threads_are_added_after_every_core_is_used() {
        assert_eq!(placed(10).cpus, vec![0, 1, 2, 3, 8, 9, 4, 5, 6, 7]);
        assert_eq!(
            placed(16).cpus,
            vec![0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15]
        );
    }

    #[test]
    fn more_threads_than_cpus_wrap_around() {
        let cores = placed(20);
        assert_eq!(cores.cpus.len(), 16);
        assert_eq!(cores.get(17), Some(1));
        assert_eq!(cores.nodes(20).participants(), 20);
    }
}
