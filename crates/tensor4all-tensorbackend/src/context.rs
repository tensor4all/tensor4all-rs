//! Explicit and optional process-global tenferro CPU execution contexts.

use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Weak;
use std::sync::{Arc, Mutex, OnceLock};

use tenferro::{CompiledGraph, ExecutionEngine, GraphCompiler, Tensor, TensorRead, TracedGraph};
use tenferro_ad::ContextId;
use tenferro_ad::{AdContext, EagerRuntime};
use tenferro_cpu::{BufferPoolStats, CpuEngine, Pool, PoolBuilder};

/// Linux CPU-affinity FFI, kept in one place so every `unsafe` block has one
/// auditable owner.
///
/// The mask is a growable word buffer in the kernel's `sched_*affinity` layout.
/// No fixed `cpu_set_t` is used: a mask larger than glibc's 1024-CPU set is
/// retried with a larger buffer instead of failing, and CPU ids are validated
/// before they index the buffer.
#[cfg(target_os = "linux")]
mod affinity {
    use std::io;

    use super::CpuThreadError;

    const BITS_PER_WORD: usize = libc::c_ulong::BITS as usize;
    const INITIAL_WORDS: usize = 1;
    /// 512 KiB of mask on a 64-bit host, far beyond any current CPU count.
    const MAX_WORDS: usize = 1 << 16;

    /// One CPU set in the layout `sched_getaffinity` and `sched_setaffinity`
    /// expect. The words are owned by the `Vec`, so the buffer is word-aligned.
    #[derive(Clone, Debug)]
    pub(super) struct CpuMask {
        words: Vec<libc::c_ulong>,
    }

    impl CpuMask {
        /// The mask holding exactly `cpu`, with at least `min_words` words.
        ///
        /// Callers validate `cpu` against the allowed set first, so the small
        /// allocation is bounded by the current kernel mask. `min_words` keeps
        /// the buffer at the kernel's mask size on hosts where the highest
        /// allowed CPU is in a low word.
        pub(super) fn single(cpu: usize, min_words: usize) -> Self {
            let word = cpu / BITS_PER_WORD;
            let bit = cpu % BITS_PER_WORD;
            let mut words = vec![0; (word + 1).max(min_words)];
            words[word] |= 1 << bit;
            Self { words }
        }

        /// The number of words in this mask's kernel buffer.
        pub(super) fn words_len(&self) -> usize {
            self.words.len()
        }

        /// The CPU ids in this mask, in ascending order.
        pub(super) fn cpus(&self) -> Vec<usize> {
            let mut cpus = Vec::new();
            for (index, &word) in self.words.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    cpus.push(index * BITS_PER_WORD + bit);
                    bits &= bits - 1;
                }
            }
            cpus
        }

        /// Whether this mask holds exactly the same CPUs as `other`.
        pub(super) fn equals(&self, other: &Self) -> bool {
            let len = self.words.len().max(other.words.len());
            (0..len).all(|index| self.word(index) == other.word(index))
        }

        fn word(&self, index: usize) -> libc::c_ulong {
            self.words.get(index).copied().unwrap_or(0)
        }

        fn as_bytes(&self) -> usize {
            std::mem::size_of_val(self.words.as_slice())
        }

        fn as_ptr(&self) -> *const libc::c_void {
            self.words.as_ptr().cast()
        }
    }

    /// Read the mask of the thread identified by `pid` (`0` is the calling
    /// thread).
    fn get_mask(pid: libc::pid_t) -> io::Result<CpuMask> {
        let mut words = vec![0 as libc::c_ulong; INITIAL_WORDS];
        loop {
            let bytes = std::mem::size_of_val(words.as_slice());
            // SAFETY: `words` is an owned, word-aligned buffer and `bytes` is
            // its exact byte length; the kernel writes at most that many bytes.
            let result = unsafe { libc::sched_getaffinity(pid, bytes, words.as_mut_ptr().cast()) };
            if result == 0 {
                // Keep the successful kernel buffer size: `sched_setaffinity`
                // requires at least that many bytes even when the high words
                // are empty.
                return Ok(CpuMask { words });
            }
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EINVAL) {
                return Err(error);
            }
            let next = words.len().checked_mul(2).filter(|&len| len <= MAX_WORDS);
            let Some(next) = next else {
                return Err(io::Error::other(
                    "CPU affinity mask is larger than the supported buffer",
                ));
            };
            words.resize(next, 0);
        }
    }

    /// Replace the mask of the thread identified by `pid` (`0` is the calling
    /// thread) with `mask`.
    fn set_mask(pid: libc::pid_t, mask: &CpuMask) -> io::Result<()> {
        // SAFETY: `mask` owns a word-aligned buffer and `as_bytes` is its exact
        // byte length; the kernel reads at most that many bytes.
        let result = unsafe { libc::sched_setaffinity(pid, mask.as_bytes(), mask.as_ptr().cast()) };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// The main thread's mask at construction, a snapshot taken with
    /// `sched_getaffinity(getpid())`.
    ///
    /// The process id names the thread-group leader, so a pool built lazily
    /// from a worker of an already-pinned pool does not inherit that worker's
    /// single CPU.
    pub(super) fn main_thread_mask() -> Result<CpuMask, CpuThreadError> {
        get_mask(std::process::id() as libc::pid_t).map_err(|source| CpuThreadError::Affinity {
            operation: "sched_getaffinity",
            source,
        })
    }

    /// Set the calling thread's mask and verify the kernel kept all of it.
    fn set_and_verify_current_thread(mask: &CpuMask) -> io::Result<()> {
        set_mask(0, mask)?;
        let actual = get_mask(0)?;
        if actual.equals(mask) {
            Ok(())
        } else {
            Err(io::Error::other(
                "the effective CPU mask differs from the requested mask",
            ))
        }
    }

    /// Set the calling thread's mask to `mask`.
    ///
    /// A threaded cgroup may silently intersect the request with a narrower
    /// cpuset, so the read-back is what turns a partially applied mask into a
    /// typed failure before Rayon builds any worker.
    pub(super) fn set_current_thread_to(mask: &CpuMask) -> Result<(), CpuThreadError> {
        set_and_verify_current_thread(mask).map_err(|source| CpuThreadError::Affinity {
            operation: "sched_setaffinity",
            source,
        })
    }

    /// Pin the calling thread to exactly `cpu` and verify the effective mask.
    pub(super) fn pin_current_thread(cpu: usize) -> io::Result<()> {
        let min_words = get_mask(0)?.words_len();
        let expected = CpuMask::single(cpu, min_words);
        set_and_verify_current_thread(&expected)
    }

    /// The calling thread's effective CPU ids.
    pub(super) fn current_thread_cpus() -> Result<Vec<usize>, CpuThreadError> {
        get_mask(0)
            .map(|mask| mask.cpus())
            .map_err(|source| CpuThreadError::Affinity {
                operation: "sched_getaffinity",
                source,
            })
    }
}

/// Failure reported when building a [`CpuBackend`] pool or applying its
/// affinity policy.
///
/// A pool build and, on Linux, the affinity snapshot are the fallible steps of a
/// [`CpuBackend`]: tenferro itself never builds threads, so the caller's thread
/// policy is the caller's error to
/// carry.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::CpuThreadError;
///
/// let error = CpuThreadError::ZeroThreads;
/// assert!(error.to_string().contains("at least one"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum CpuThreadError {
    /// A [`CpuBackend`] was asked for zero workers.
    #[error("a CPU backend needs at least one worker thread")]
    ZeroThreads,
    /// The worker pool for the requested worker count could not be built.
    #[error("failed to build the CPU worker pool: {source}")]
    Pool {
        /// Original pool diagnostic.
        #[source]
        source: Box<tenferro_cpu::threadteam::Error>,
    },
    /// [`CpuBackend::pinned`] was given an empty CPU list.
    #[error("a pinned CPU backend needs at least one CPU")]
    EmptyCpuList,
    /// [`CpuBackend::pinned`] was given the same CPU twice.
    #[error("the pinned CPU list repeats CPU {cpu}")]
    DuplicateCpu {
        /// The repeated CPU id.
        cpu: usize,
    },
    /// [`CpuBackend::pinned`] named a CPU outside the main thread's mask.
    #[error("CPU {cpu} is outside the main thread's allowed CPU set")]
    CpuNotAllowed {
        /// The rejected CPU id.
        cpu: usize,
    },
    /// CPU affinity is only implemented on Linux.
    #[error("CPU affinity is not supported on this platform")]
    UnsupportedPlatform,
    /// An affinity system call failed.
    #[error("{operation} failed: {source}")]
    Affinity {
        /// The system call that failed.
        operation: &'static str,
        /// Original operating-system diagnostic.
        #[source]
        source: std::io::Error,
    },
    /// The short-lived thread that builds a pool could not be started.
    #[error("failed to start the CPU pool construction thread: {source}")]
    ConstructionThread {
        /// Original thread-spawn diagnostic.
        #[source]
        source: std::io::Error,
    },
    /// The CPU pool construction thread panicked before returning the pool.
    #[error("the CPU pool construction thread panicked")]
    ConstructionThreadPanic,
    /// A pinned worker could not be confined to its CPU, or its startup
    /// handshake failed.
    #[error("CPU worker {worker} failed its affinity handshake: {source}")]
    WorkerAffinity {
        /// Rayon worker index, or zero for a closed startup channel.
        worker: usize,
        /// Original operating-system or verification diagnostic.
        #[source]
        source: std::io::Error,
    },
}

/// Failure reported by [`set_default_cpu_threads`] when the default is fixed.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::AlreadyInitialized;
///
/// let error = AlreadyInitialized;
/// assert_eq!(
///     error.to_string(),
///     "the process-wide default CPU thread count is already initialized"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the process-wide default CPU thread count is already initialized")]
pub struct AlreadyInitialized;

static DEFAULT_CPU_THREADS: OnceLock<usize> = OnceLock::new();

/// Fix the worker count [`CpuBackend::new`] uses for the rest of the process.
///
/// Without a call and without the Rayon environment, [`CpuBackend::new`] is
/// serial and starts no worker threads; this setter is the explicit opt-in to a
/// process-wide default pool. The value is read once, by the first
/// [`CpuBackend::new`] call that resolves a count; a backend built later keeps
/// whatever policy it was built with. A first [`CpuBackend::new`] that cannot
/// build its pool falls back to serial for that backend only and does not fix the
/// default, so a later call tries again. Call this before any other thread can
/// construct a default backend.
///
/// # Errors
///
/// Returns [`AlreadyInitialized`] when the default thread configuration was
/// already fixed successfully, so a change is unsupported: either an earlier
/// call or a [`CpuBackend::new`] that resolved a count fixed it. A failed first
/// construction does not fix it.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
/// use tensor4all_tensorbackend::{set_default_cpu_threads, AlreadyInitialized};
///
/// // Whichever call sets the default first wins, and every later one is
/// // rejected typed instead of panicking.
/// let _ = set_default_cpu_threads(NonZeroUsize::new(3).unwrap());
/// assert_eq!(
///     set_default_cpu_threads(NonZeroUsize::MAX),
///     Err(AlreadyInitialized)
/// );
/// ```
pub fn set_default_cpu_threads(threads: NonZeroUsize) -> Result<(), AlreadyInitialized> {
    DEFAULT_CPU_THREADS
        .set(threads.get())
        .map_err(|_| AlreadyInitialized)
}

/// How the idle workers of a CPU pool wait for the next parallel section.
///
/// A worker that has nothing to do polls for a while before it sleeps. With the
/// default budget it keeps polling through a serial phase of the caller that is
/// shorter than that budget, so a pool of `N` workers can use `N` times the wall
/// time in CPU time. A smaller budget trades that CPU time for a longer wake-up
/// of the next parallel section. The names follow OpenMP's `OMP_WAIT_POLICY`.
///
/// The budget is threadteam's `PoolBuilder::spin_polls`, a count of polls and
/// not a duration, so how long it lasts depends on the CPU.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::CpuWaitPolicy;
///
/// assert_eq!(CpuWaitPolicy::default(), CpuWaitPolicy::Active);
/// assert_eq!(CpuWaitPolicy::Passive.spin_polls(), Some(0));
/// assert_eq!(CpuWaitPolicy::SpinPolls(4096).spin_polls(), Some(4096));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuWaitPolicy {
    /// Keep the pool's default spin budget (the behaviour before this type
    /// existed).
    #[default]
    Active,
    /// Do not spin: a waiting worker yields a few times and then sleeps, for a
    /// shared machine or parallel test processes.
    Passive,
    /// Spin for this many polls before the yields and the sleep.
    SpinPolls(u32),
}

impl CpuWaitPolicy {
    /// The spin budget this policy sets on the pool, or `None` for the pool's
    /// default.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuWaitPolicy;
    ///
    /// assert_eq!(CpuWaitPolicy::Active.spin_polls(), None);
    /// assert_eq!(CpuWaitPolicy::SpinPolls(7).spin_polls(), Some(7));
    /// ```
    pub fn spin_polls(self) -> Option<u32> {
        match self {
            Self::Active => None,
            Self::Passive => Some(0),
            Self::SpinPolls(polls) => Some(polls),
        }
    }
}

/// Failure reported by [`set_default_cpu_wait_policy`] when the default is fixed.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::WaitPolicyAlreadyInitialized;
///
/// assert_eq!(
///     WaitPolicyAlreadyInitialized.to_string(),
///     "the process-wide default CPU wait policy is already initialized"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the process-wide default CPU wait policy is already initialized")]
pub struct WaitPolicyAlreadyInitialized;

static DEFAULT_CPU_WAIT_POLICY: OnceLock<CpuWaitPolicy> = OnceLock::new();

/// Fix the [`CpuWaitPolicy`] of the pools that [`CpuBackend::new`] and
/// [`CpuBackend::with_threads`] build for the rest of the process.
///
/// Only pools built after the call use it; a backend that already exists keeps
/// the policy it was built with. Call it before any other thread can construct a
/// backend. Without a call the policy is [`CpuWaitPolicy::Active`].
///
/// # Errors
///
/// Returns [`WaitPolicyAlreadyInitialized`] when the process-wide wait-policy
/// configuration was already fixed by an earlier call, so a change is
/// unsupported and the first value stays. Build a backend with
/// [`CpuBackend::with_threads_and_wait_policy`] to use another policy for one
/// backend.
///
/// # Examples
///
/// The example sets the process-wide default, so it runs in its own process
/// (`standalone_crate`) instead of sharing one with the other doctests.
///
/// ```standalone_crate
/// use tensor4all_tensorbackend::{
///     default_cpu_wait_policy, set_default_cpu_wait_policy, CpuWaitPolicy,
///     WaitPolicyAlreadyInitialized,
/// };
///
/// // Whichever call sets the default first wins; a later one is rejected typed.
/// let _ = set_default_cpu_wait_policy(CpuWaitPolicy::Passive);
/// assert_eq!(
///     set_default_cpu_wait_policy(CpuWaitPolicy::SpinPolls(1)),
///     Err(WaitPolicyAlreadyInitialized)
/// );
/// assert_eq!(default_cpu_wait_policy(), CpuWaitPolicy::Passive);
/// ```
pub fn set_default_cpu_wait_policy(
    policy: CpuWaitPolicy,
) -> Result<(), WaitPolicyAlreadyInitialized> {
    DEFAULT_CPU_WAIT_POLICY
        .set(policy)
        .map_err(|_| WaitPolicyAlreadyInitialized)
}

/// The [`CpuWaitPolicy`] new default pools use: the one
/// [`set_default_cpu_wait_policy`] fixed, else [`CpuWaitPolicy::Active`].
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{default_cpu_wait_policy, CpuWaitPolicy};
///
/// // A process that never set it keeps today's behaviour.
/// assert_eq!(default_cpu_wait_policy(), CpuWaitPolicy::Active);
/// ```
pub fn default_cpu_wait_policy() -> CpuWaitPolicy {
    DEFAULT_CPU_WAIT_POLICY.get().copied().unwrap_or_default()
}

/// The CPU set each worker of a pool reported when it started, by worker index.
type WorkerCpus = Vec<Vec<usize>>;

/// The calling thread's CPU set, empty off Linux.
#[cfg(target_os = "linux")]
fn current_worker_cpus() -> Vec<usize> {
    affinity::current_thread_cpus().unwrap_or_default()
}

/// The calling thread's CPU set, empty off Linux.
#[cfg(not(target_os = "linux"))]
fn current_worker_cpus() -> Vec<usize> {
    Vec::new()
}

/// Build one pool of `threads` workers, recording the CPU set each worker
/// starts on.
///
/// On Linux the build runs on a short-lived construction thread whose mask is
/// first set to the main thread's mask snapshot, so a pool built from a singly
/// pinned worker still spans the main thread's CPUs. The workers inherit the
/// construction thread's mask.
///
/// Off Linux the pool is built on the calling thread and no affinity call is
/// made.
fn build_pool(threads: usize, wait: CpuWaitPolicy) -> Result<(Pool, WorkerCpus), CpuThreadError> {
    #[cfg(target_os = "linux")]
    {
        let mask = affinity::main_thread_mask()?;
        std::thread::Builder::new()
            .name("tensor4all-cpu-pool".to_owned())
            .spawn(move || {
                affinity::set_current_thread_to(&mask)?;
                build_pool_here(threads, wait)
            })
            .map_err(|source| CpuThreadError::ConstructionThread { source })?
            .join()
            .map_err(|_| CpuThreadError::ConstructionThreadPanic)?
    }
    #[cfg(not(target_os = "linux"))]
    {
        build_pool_here(threads, wait)
    }
}

/// The worker count [`CpuBackend::new`] resolves from the environment, in
/// Rayon's order: `RAYON_NUM_THREADS`, the deprecated `RAYON_RS_NUM_CPUS`, then
/// one. One is the serial default: an implicit backend starts no pool because
/// the caller owns the threads. An explicit `RAYON_NUM_THREADS` (or the
/// deprecated variable) is the caller's opt-in to a pool. `RAYON_NUM_THREADS=0`
/// or a malformed value means "use the platform default", as in Rayon, and the
/// platform default here is one.
///
/// The pool builder this type uses does not read the environment, so the
/// precedence of [`set_default_cpu_threads`] → `RAYON_NUM_THREADS` → serial is
/// resolved here (R-performance-61).
fn rayon_env_worker_count() -> usize {
    match std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        Some(count) if count >= 1 => return count,
        Some(_) => return 1,
        None => {}
    }
    match std::env::var("RAYON_RS_NUM_CPUS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    {
        Some(count) if count >= 1 => count,
        _ => 1,
    }
}

/// `builder` with the spin budget of `wait`; the pool's default for [`CpuWaitPolicy::Active`].
fn with_wait_policy(builder: PoolBuilder, wait: CpuWaitPolicy) -> PoolBuilder {
    match wait.spin_polls() {
        Some(polls) => builder.spin_polls(polls),
        None => builder,
    }
}

/// Build one worker pool on the calling thread.
fn build_pool_here(
    threads: usize,
    wait: CpuWaitPolicy,
) -> Result<(Pool, WorkerCpus), CpuThreadError> {
    let (sender, receiver) = std::sync::mpsc::channel();
    let builder = Pool::builder().threads(threads).on_start(move |worker| {
        let _ = sender.send((worker, current_worker_cpus()));
    });
    let pool = with_wait_policy(builder, wait)
        .build()
        .map_err(|source| CpuThreadError::Pool {
            source: Box::new(source),
        })?;
    // A worker runs its start hook in its own thread, so the reports arrive
    // while and after the pool is built; collect one per worker before the
    // backend exposes them.
    let mut worker_cpus: WorkerCpus = vec![Vec::new(); pool.width().get()];
    for _ in 0..worker_cpus.len() {
        match receiver.recv_timeout(std::time::Duration::from_secs(1)) {
            Ok((worker, cpus)) => {
                if let Some(slot) = worker_cpus.get_mut(worker) {
                    *slot = cpus;
                }
            }
            // A worker that never reports leaves its entry empty rather than
            // blocking the pool build.
            Err(_) => break,
        }
    }
    Ok((pool, worker_cpus))
}

/// tensor4all's owned CPU execution handle: one [`CpuEngine`].
///
/// tenferro no longer has a backend session or a `CpuContext`; a caller builds
/// a Rayon pool, hands it to [`CpuEngine::new`], and keeps the engine for as
/// long as it wants the thread policy, the buffer pool, the prepared-plan cache
/// and the contraction scratch to stay warm. This type is that caller-held
/// owner for tensor4all: the implicit frontend's resource owner during the
/// transition to engine-explicit APIs, which will replace it later.
///
/// It is **not** [`Clone`]. Cloning an execution domain was how the previous
/// session API shared one engine between callers; with a caller-held engine the
/// caller owns it outright, and a second execution domain needs a second
/// backend.
///
/// [`CpuBackend::new`] is serial by default: it resolves one worker, uses
/// [`CpuEngine::serial`], and starts no pool, so the caller keeps ownership of
/// the threads. A caller opts in to a pool with [`set_default_cpu_threads`], the
/// Rayon environment (`RAYON_NUM_THREADS`, then the deprecated
/// `RAYON_RS_NUM_CPUS`), or [`CpuBackend::with_threads`] for one backend. The
/// count is fixed by the first successful [`CpuBackend::new`] of the process, or
/// by the setter. If the pool or the Linux mask snapshot cannot be used,
/// [`CpuBackend::new`] falls back to [`CpuEngine::serial`] for that backend only
/// instead of panicking, and a later call retries.
///
/// Every pool this type builds on Linux confines its workers to the main
/// thread's allowed CPU set, captured as a snapshot when the pool is built.
/// This applies to the pool's workers only: operations that run inline on the
/// caller (small operations, Rayon-worker entries that use the serial inline
/// engine, and hataori lane threads) are not moved. A cpuset or CPU-hotplug
/// change needs a new backend, not a continuous watcher.
///
/// [`CpuBackend::pinned`] is an opt-in per-worker pinning mode whose benefit is
/// unmeasured. Disjoint pinned backends confine their *pools'* workers; they do
/// not isolate all execution of their engines, because an entry from any Rayon
/// worker runs inline on that worker. A provider team created from a pinned
/// worker inherits that worker's one CPU.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::CpuBackend;
/// use tenferro_cpu::CpuEngine;
///
/// // A serial backend runs every operation on the caller's thread.
/// let backend = CpuBackend::with_threads(1)?;
/// assert_eq!(backend.num_threads(), 1);
///
/// // A caller that already owns an engine can hand it in unchanged.
/// let backend = CpuBackend::from(CpuEngine::serial());
/// assert_eq!(backend.num_threads(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CpuBackend {
    engine: CpuEngine,
    /// The CPU set each pool worker reported at start, by worker index; empty
    /// for a serial engine or a caller-supplied engine.
    worker_cpus: WorkerCpus,
}

impl std::fmt::Debug for CpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuBackend")
            .field("engine", &self.engine)
            .field("worker_cpus", &self.worker_cpus())
            .finish()
    }
}

impl CpuBackend {
    /// Build a backend with the default thread policy.
    ///
    /// The default is serial: no pool is built and no worker thread starts, so
    /// the caller keeps ownership of the threads. The worker count is
    /// [`set_default_cpu_threads`] if it was called; else `RAYON_NUM_THREADS`
    /// (then the deprecated `RAYON_RS_NUM_CPUS`); else one. A count above one
    /// builds a pool of that many workers with the default 16 MiB worker stack,
    /// which the CPU providers need. The count is fixed by the first successful
    /// call, or by the setter; [`CpuBackend::with_threads`] is the per-backend
    /// opt-in that does not change the process default.
    ///
    /// On Linux a pool is built on a short-lived construction thread whose
    /// mask is first set to the main thread's mask snapshot, so building from a
    /// worker of a pinned pool does not inherit that worker's single CPU. The
    /// pool's workers inherit the snapshot; inline operations of the caller are
    /// not moved.
    ///
    /// A pool build and the Linux affinity snapshot are the fallible steps, and
    /// this constructor does not report them: if either cannot be used, this
    /// backend is [`CpuEngine::serial`] instead, which is correct but uses no
    /// worker threads, and the failure is not stored as the default. A later
    /// call retries the construction. Use [`CpuBackend::with_threads`] or
    /// [`CpuBackend::pinned`] when that difference matters.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// // The implicit default starts no worker threads; the caller owns them.
    /// let backend = CpuBackend::new();
    /// assert_eq!(backend.num_threads(), 1);
    /// assert!(backend.worker_cpus().is_empty());
    /// ```
    pub fn new() -> Self {
        if let Some(&threads) = DEFAULT_CPU_THREADS.get() {
            return Self::with_threads_or_serial(threads);
        }
        let resolved = rayon_env_worker_count();
        if resolved == 1 {
            // Serial: no pool is built, so no worker thread starts. The
            // resolved count still fixes the process-wide default.
            let fixed = match DEFAULT_CPU_THREADS.set(1) {
                Ok(()) => 1,
                Err(_) => *DEFAULT_CPU_THREADS.get().unwrap_or(&1),
            };
            return Self::with_threads_or_serial(fixed);
        }
        match build_pool(resolved, default_cpu_wait_policy()) {
            Ok((pool, worker_cpus)) => {
                let built = pool.width().get();
                let fixed = match DEFAULT_CPU_THREADS.set(built) {
                    Ok(()) => built,
                    Err(_) => *DEFAULT_CPU_THREADS.get().unwrap_or(&built),
                };
                if fixed != built {
                    return Self::with_threads_or_serial(fixed);
                }
                Self {
                    engine: CpuEngine::new(pool),
                    worker_cpus,
                }
            }
            Err(_) => Self {
                engine: CpuEngine::serial(),
                worker_cpus: WorkerCpus::default(),
            },
        }
    }

    /// Build a backend with `threads` workers, or serial for one.
    fn with_threads_or_serial(threads: usize) -> Self {
        Self::with_threads(threads).unwrap_or_else(|_| Self {
            engine: CpuEngine::serial(),
            worker_cpus: WorkerCpus::default(),
        })
    }

    /// Build a backend that may use `threads` workers.
    ///
    /// One worker builds a [`CpuEngine::serial`] engine, which owns no pool, so
    /// it stays usable from inside another pool. Larger counts build a Rayon
    /// pool with [`tenferro_cpu::Pool::builder`], so provider code gets the
    /// worker stack it needs; the pool's workers are confined to the main
    /// thread's allowed CPU set snapshot on Linux.
    ///
    /// # Errors
    ///
    /// Returns [`CpuThreadError::ZeroThreads`] for zero,
    /// [`CpuThreadError::Affinity`] when the mask snapshot or its application
    /// fails, [`CpuThreadError::ConstructionThread`] when the construction
    /// thread cannot start, and [`CpuThreadError::Pool`] when the pool cannot be
    /// built.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{CpuBackend, CpuThreadError};
    ///
    /// assert!(matches!(
    ///     CpuBackend::with_threads(0),
    ///     Err(CpuThreadError::ZeroThreads)
    /// ));
    /// let backend = CpuBackend::with_threads(2)?;
    /// assert_eq!(backend.num_threads(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_threads(threads: usize) -> Result<Self, CpuThreadError> {
        Self::with_threads_and_wait_policy(threads, default_cpu_wait_policy())
    }

    /// Build a backend that may use `threads` workers, whose idle workers wait
    /// as `wait` says.
    ///
    /// [`CpuBackend::with_threads`] is this with [`default_cpu_wait_policy`].
    /// One worker builds a [`CpuEngine::serial`] engine, which owns no pool and
    /// so has nothing to wait for; `wait` is then unused.
    ///
    /// # Errors
    ///
    /// The same errors as [`CpuBackend::with_threads`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{CpuBackend, CpuWaitPolicy};
    ///
    /// let backend = CpuBackend::with_threads_and_wait_policy(2, CpuWaitPolicy::Passive)?;
    /// assert_eq!(backend.num_threads(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_threads_and_wait_policy(
        threads: usize,
        wait: CpuWaitPolicy,
    ) -> Result<Self, CpuThreadError> {
        if threads == 0 {
            return Err(CpuThreadError::ZeroThreads);
        }
        if threads == 1 {
            return Ok(Self {
                engine: CpuEngine::serial(),
                worker_cpus: WorkerCpus::default(),
            });
        }
        let (pool, worker_cpus) = build_pool(threads, wait)?;
        Ok(Self {
            engine: CpuEngine::new(pool),
            worker_cpus,
        })
    }

    /// Build a backend whose worker `i` is pinned to `cpus[i]`.
    ///
    /// This is opt-in per-worker pinning on Linux; its performance benefit is
    /// unmeasured. Every listed CPU must be in the main thread's allowed set
    /// ([`Self::allowed_cpus`]), which lets a caller split that set into
    /// disjoint lists, one per engine. Each worker gets exactly its one CPU,
    /// so a provider team created from a pinned worker inherits that one CPU.
    /// A one-element list still builds a one-worker pool rather than a serial
    /// engine; inline operations of a one-worker engine still run on the
    /// caller.
    ///
    /// The mask is a snapshot: a cpuset or CPU-hotplug change needs a new
    /// backend. Only the pool's workers are pinned; lane threads and inline
    /// operations are not moved.
    ///
    /// # Errors
    ///
    /// Returns [`CpuThreadError::EmptyCpuList`] for an empty list,
    /// [`CpuThreadError::DuplicateCpu`] for a repeated CPU,
    /// [`CpuThreadError::CpuNotAllowed`] for a CPU outside the allowed set,
    /// [`CpuThreadError::UnsupportedPlatform`] off Linux,
    /// [`CpuThreadError::Affinity`] when the snapshot or a worker's mask fails,
    /// [`CpuThreadError::WorkerAffinity`] when a worker cannot be pinned to
    /// exactly its CPU, and [`CpuThreadError::Pool`] when the pool cannot be
    /// built.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{CpuBackend, CpuThreadError};
    ///
    /// assert!(matches!(
    ///     CpuBackend::pinned(&[]),
    ///     Err(CpuThreadError::EmptyCpuList)
    /// ));
    /// # #[cfg(target_os = "linux")]
    /// # {
    /// let allowed = CpuBackend::allowed_cpus()?;
    /// let backend = CpuBackend::pinned(&allowed[..1])?;
    /// assert_eq!(backend.num_threads(), 1);
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn pinned(cpus: &[usize]) -> Result<Self, CpuThreadError> {
        if cpus.is_empty() {
            return Err(CpuThreadError::EmptyCpuList);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cpus;
            Err(CpuThreadError::UnsupportedPlatform)
        }
        #[cfg(target_os = "linux")]
        {
            let allowed = affinity::main_thread_mask()?.cpus();
            let mut seen = std::collections::HashSet::with_capacity(cpus.len());
            for &cpu in cpus {
                if !seen.insert(cpu) {
                    return Err(CpuThreadError::DuplicateCpu { cpu });
                }
                if allowed.binary_search(&cpu).is_err() {
                    return Err(CpuThreadError::CpuNotAllowed { cpu });
                }
            }

            let workers = cpus.to_vec();
            let (sender, receiver) = std::sync::mpsc::channel();
            let builder = Pool::builder()
                .threads(workers.len())
                .on_start(move |worker| {
                    let outcome = workers
                        .get(worker)
                        .copied()
                        .ok_or_else(|| {
                            std::io::Error::other("worker index outside the pinned CPU list")
                        })
                        .and_then(affinity::pin_current_thread);
                    let _ = sender.send((worker, outcome, current_worker_cpus()));
                });
            let pool = with_wait_policy(builder, default_cpu_wait_policy())
                .build()
                .map_err(|source| CpuThreadError::Pool {
                    source: Box::new(source),
                })?;

            // Every worker of a successfully built pool runs the start handler,
            // which sends exactly one report, and the registry keeps its sender
            // alive while the pool is alive. The loop therefore receives one
            // report per worker. A closed channel is not expected, but it is
            // still a worker affinity-handshake failure rather than a separate
            // unreachable error case.
            let mut worker_cpus: WorkerCpus = vec![Vec::new(); cpus.len()];
            for _ in 0..cpus.len() {
                let (worker, outcome, own_cpus) =
                    receiver
                        .recv()
                        .map_err(|source| CpuThreadError::WorkerAffinity {
                            worker: 0,
                            source: std::io::Error::other(source),
                        })?;
                if let Some(slot) = worker_cpus.get_mut(worker) {
                    *slot = own_cpus;
                }
                if let Err(source) = outcome {
                    return Err(CpuThreadError::WorkerAffinity { worker, source });
                }
            }
            Ok(Self {
                engine: CpuEngine::new(pool),
                worker_cpus,
            })
        }
    }

    /// The CPUs the main thread is allowed to run on right now, in ascending
    /// order.
    ///
    /// This is a snapshot, read with `sched_getaffinity(getpid())` on Linux. A
    /// caller can split it into disjoint lists and pass one list to each
    /// [`CpuBackend::pinned`] engine. Off Linux this reports
    /// [`CpuThreadError::UnsupportedPlatform`].
    ///
    /// # Errors
    ///
    /// Returns [`CpuThreadError::UnsupportedPlatform`] off Linux and
    /// [`CpuThreadError::Affinity`] when the affinity query fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// # #[cfg(target_os = "linux")]
    /// # {
    /// let allowed = CpuBackend::allowed_cpus()?;
    /// assert!(!allowed.is_empty());
    /// assert!(allowed.windows(2).all(|pair| pair[0] < pair[1]));
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn allowed_cpus() -> Result<Vec<usize>, CpuThreadError> {
        #[cfg(not(target_os = "linux"))]
        {
            Err(CpuThreadError::UnsupportedPlatform)
        }
        #[cfg(target_os = "linux")]
        {
            Ok(affinity::main_thread_mask()?.cpus())
        }
    }

    /// The number of workers operations on this backend may use.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// assert_eq!(CpuBackend::with_threads(1)?.num_threads(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn num_threads(&self) -> usize {
        self.engine.num_threads()
    }

    /// The CPU set each worker of this backend's pool reported when it started,
    /// by worker index.
    ///
    /// Empty for a serial engine, for a caller-supplied engine
    /// ([`CpuBackend::from`]) and off Linux. It is a snapshot taken at pool
    /// build time, so it shows what the workers actually inherited — the main
    /// thread's allowed set for [`CpuBackend::new`] and
    /// [`CpuBackend::with_threads`], and its one CPU for
    /// [`CpuBackend::pinned`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let backend = CpuBackend::with_threads(1)?;
    /// assert!(backend.worker_cpus().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn worker_cpus(&self) -> Vec<Vec<usize>> {
        self.worker_cpus.clone()
    }

    /// Borrow the engine this backend owns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let backend = CpuBackend::with_threads(1)?;
    /// assert_eq!(backend.engine().buffer_pool_len(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn engine(&self) -> &CpuEngine {
        &self.engine
    }

    /// Borrow the engine mutably, for one operation or one session.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// backend.engine_mut().reset_buffer_pool();
    /// assert_eq!(backend.engine().buffer_pool_len(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn engine_mut(&mut self) -> &mut CpuEngine {
        &mut self.engine
    }

    /// Consume the backend and return the engine it owns.
    ///
    /// A caller that hands engines to another owner, such as a lane executor,
    /// uses this instead of borrowing and cloning: [`CpuBackend`] deliberately
    /// does not clone an execution domain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// let engine = CpuBackend::with_threads(1)?.into_engine();
    /// assert_eq!(engine.num_threads(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn into_engine(self) -> CpuEngine {
        self.engine
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for CpuBackend {
    type Target = CpuEngine;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl DerefMut for CpuBackend {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.engine
    }
}

impl From<CpuEngine> for CpuBackend {
    fn from(engine: CpuEngine) -> Self {
        Self {
            engine,
            worker_cpus: WorkerCpus::default(),
        }
    }
}

/// Caller-owned execution domain used by context-aware tensor algorithms.
///
/// Values are validated against the exact runtime represented by the selected
/// context; no implicit host/device transfer is performed by this enum.
#[derive(Clone, Debug)]
pub enum ExecutionContext {
    /// Host execution through one caller-owned CPU context.
    Cpu(Arc<CpuExecutionContext>),
    /// CUDA execution through one caller-owned CUDA context.
    #[cfg(feature = "tenferro-cuda")]
    Cuda(Arc<crate::cuda::CudaExecutionContext>),
}

impl ExecutionContext {
    /// Check whether this is the process-global CPU context.
    ///
    /// Compatibility boundary: legacy CPU-global callers route through the
    /// historical host code paths (bitwise-identical numerics) while explicit
    /// contexts use the scoped primitives. Without the global-defaults
    /// feature there is no global context, so this always reports false.
    pub fn is_global_default_cpu(&self) -> bool {
        #[cfg(feature = "global-defaults")]
        {
            match self {
                ExecutionContext::Cpu(context) => {
                    let own = context.eager_runtime().map(|runtime| runtime.id());
                    let global = defaults::default_eager_ctx().map(|runtime| runtime.id());
                    matches!((own, global), (Ok(a), Ok(b)) if a == b)
                }
                #[cfg(feature = "tenferro-cuda")]
                ExecutionContext::Cuda(_) => false,
            }
        }
        #[cfg(not(feature = "global-defaults"))]
        {
            let _ = self;
            false
        }
    }
}

/// Error returned by explicit CPU context graph or eager-runtime operations.
///
/// The original tenferro diagnostic is retained as the error source.
///
/// # Examples
///
/// ```
/// use std::error::Error;
/// use std::sync::Arc;
/// use tensor4all_tensorbackend::CpuExecutionContextError;
///
/// let error = CpuExecutionContextError::Initialization {
///     component: "graph runtime",
///     source: Arc::new(std::io::Error::other("registration failed")),
/// };
/// assert!(error.source().is_some());
/// ```
#[derive(Debug, Clone, thiserror::Error)]
pub enum CpuExecutionContextError {
    /// A context-owned graph or eager runtime could not be initialized.
    #[error("failed to initialize {component}: {source}")]
    Initialization {
        /// Context component being initialized.
        component: &'static str,
        /// Original tenferro diagnostic.
        #[source]
        source: Arc<dyn std::error::Error + Send + Sync + 'static>,
    },
    /// The calling thread is already inside a session of this context.
    ///
    /// One context owns one engine and lends it to one caller at a time. A
    /// session entered from inside another session on the same thread would
    /// wait for a lock that thread already holds, so it is reported as this
    /// typed error before any lock is taken.
    #[error("recursive CPU execution-context session entry on one thread")]
    Reentered,
    /// Graph compilation or execution failed.
    #[error("CPU graph {operation} failed: {source}")]
    Graph {
        /// Graph operation that failed.
        operation: &'static str,
        /// Original tenferro diagnostic.
        #[source]
        source: Arc<dyn std::error::Error + Send + Sync + 'static>,
    },
}

thread_local! {
    /// Identities of the execution contexts whose engines this thread holds.
    ///
    /// Re-entry is per context: holding one context's engine must not block an
    /// implicit entry that uses another context's engine.
    static ACTIVE_CONTEXTS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_context_id() -> u64 {
    NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(crate) struct CanonicalSessionGuard {
    context_id: u64,
}

impl CanonicalSessionGuard {
    /// Whether this context's engine is already held on this thread.
    pub(crate) fn is_active(context_id: u64) -> bool {
        ACTIVE_CONTEXTS.with(|active| active.borrow().contains(&context_id))
    }

    pub(crate) fn enter(context_id: u64) -> Self {
        ACTIVE_CONTEXTS.with(|active| active.borrow_mut().push(context_id));
        Self { context_id }
    }
}

impl Drop for CanonicalSessionGuard {
    fn drop(&mut self) {
        ACTIVE_CONTEXTS.with(|active| {
            let mut active = active.borrow_mut();
            if active.last() == Some(&self.context_id) {
                active.pop();
            } else {
                active.retain(|context_id| *context_id != self.context_id);
            }
        });
    }
}

impl From<crate::RuntimeError> for CpuExecutionContextError {
    /// Keep the component or stage name, so a context reports the same message
    /// it reported before it was built on a [`Runtime`](crate::Runtime).
    fn from(error: crate::RuntimeError) -> Self {
        match error {
            crate::RuntimeError::Initialization { component, source } => {
                Self::Initialization { component, source }
            }
            crate::RuntimeError::Graph { stage, source } => Self::Graph {
                operation: stage,
                source,
            },
            unsupported @ crate::RuntimeError::UnsupportedEngine { .. } => Self::Graph {
                operation: "engine check",
                source: Arc::new(unsupported),
            },
        }
    }
}

/// Failure entering the engine of the context that owns an eager runtime.
///
/// The implicit frontend resolves the engine from the runtime of the operand it
/// acts on; the owner may be a CPU or a CUDA execution context, so this error
/// keeps the owning context's typed diagnostic instead of flattening both into
/// one string.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     CpuExecutionContextError, ExecutionContextEntryError,
/// };
///
/// let error = ExecutionContextEntryError::from(CpuExecutionContextError::Reentered);
/// assert!(matches!(
///     error,
///     ExecutionContextEntryError::Cpu(CpuExecutionContextError::Reentered)
/// ));
/// ```
#[derive(Debug, Clone, thiserror::Error)]
pub enum ExecutionContextEntryError {
    /// The owning CPU context rejected the session entry.
    #[error(transparent)]
    Cpu(#[from] CpuExecutionContextError),
    /// The operation was called without an execution context, no live context
    /// owns its operand, and this build has no process-global context to fall
    /// back to.
    ///
    /// Only an explicit-only build (`explicit-context` without
    /// `global-defaults`) reports this: the value was never published in a
    /// caller-owned context, or that context has been dropped. Pass an
    /// [`ExecutionContext`] to the operation's context-taking form instead, or
    /// enable `global-defaults` to keep the legacy process-global route.
    #[error(
        "no execution context: the operation was called without one and no live context owns \
         its operand; pass an explicit execution context or enable the `global-defaults` feature"
    )]
    NoContext,
    /// No live context owns the operand's eager runtime, and the caller asked
    /// for the owning engine only.
    ///
    /// [`with_runtime_engine`] reports this in every build instead of
    /// substituting the process-global context (tensor4all-rs#1378): the context
    /// that published the value has been dropped, or the value was never
    /// published in one. Pass an [`ExecutionContext`] to the operation's
    /// context-taking form. Code that has no engine yet and must keep the legacy
    /// process-global route calls the explicitly named, doc-hidden bridge
    /// `with_runtime_engine_or_global` instead. Transitional: it is removed
    /// with the owner-resolving route in stage D2 of tensor4all-rs#1376.
    #[error(
        "no live owner: no live execution context owns the operand's eager runtime; pass an \
         explicit execution context"
    )]
    NoLiveOwner,
    /// The owning CUDA context rejected the session entry.
    #[cfg(feature = "tenferro-cuda")]
    #[error(transparent)]
    Cuda(#[from] crate::cuda::CudaExecutionContextError),
}

/// The engine a context owns.
///
/// The graph and eager runtimes are not here: they live in the context's
/// engine-free [`Runtime`](crate::Runtime), which never needs the engine lock.
struct EngineState {
    backend: CpuBackend,
}

impl EngineState {
    fn new(backend: CpuBackend) -> Self {
        Self { backend }
    }
}

/// The engine state one context owns, behind a handle that can also be reached
/// through the eager-runtime owner table.
///
/// A [`CpuExecutionContext`] holds this in an [`Arc`]; the process-wide owner
/// table holds only a [`Weak`](std::sync::Weak), so the entry dangles as soon as the context is
/// dropped instead of keeping the engine alive.
pub(crate) struct EngineOwner {
    id: u64,
    /// The engine's prepared-plan cache, captured once at construction.
    ///
    /// A session entered from a Rayon worker runs inline on a fresh serial
    /// engine that shares this cache (tensor4all-rs#830). Holding the handle
    /// here keeps that entry off the engine lock: the worker never waits for an
    /// engine its own pool may be holding.
    plans: tenferro_cpu::CpuPlanCache,
    /// The engine's runtime id and allocation domain, captured once at
    /// construction so the context's runtime is built without the engine lock.
    cpu_target: crate::runtime::CpuTarget,
    #[cfg(feature = "global-defaults")]
    is_process_global: bool,
    engine: Mutex<EngineState>,
}

impl EngineOwner {
    fn new(backend: CpuBackend) -> Self {
        Self {
            id: next_context_id(),
            plans: backend.engine().plan_cache().clone(),
            cpu_target: crate::runtime::CpuTarget::of(backend.engine()),
            #[cfg(feature = "global-defaults")]
            is_process_global: false,
            engine: Mutex::new(EngineState::new(backend)),
        }
    }

    #[cfg(feature = "global-defaults")]
    fn new_process_global(backend: CpuBackend) -> Self {
        Self {
            is_process_global: true,
            ..Self::new(backend)
        }
    }

    /// Lock the engine state, recovering a lock poisoned by a panic.
    ///
    /// A panic while the engine was borrowed leaves tenferro's engine marked
    /// broken, and the lock poisoned. The engine is kept: it carries the
    /// caller's pool, allocation domain, batch policy and runtime engine id, so
    /// replacing it with a default engine would silently change the caller's
    /// execution policy. Recovering the poison only makes the lock usable again;
    /// operations on the broken engine are refused with tenferro's typed
    /// `CpuEngineError::Broken`, and the caller builds a new context for a new
    /// engine.
    fn lock_engine(&self) -> std::sync::MutexGuard<'_, EngineState> {
        match self.engine.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                let guard = poisoned.into_inner();
                self.engine.clear_poison();
                guard
            }
        }
    }

    /// Check the per-context re-entry guard and install it for one entry.
    ///
    /// Every fallible entry checks before it locks: a nested entry would wait
    /// for an engine lock this thread already holds, so it is reported as
    /// [`CpuExecutionContextError::Reentered`] instead.
    fn enter_session(&self) -> Result<CanonicalSessionGuard, CpuExecutionContextError> {
        if CanonicalSessionGuard::is_active(self.id) {
            return Err(CpuExecutionContextError::Reentered);
        }
        Ok(CanonicalSessionGuard::enter(self.id))
    }

    /// The single guarded entry that locks this owner's engine.
    ///
    /// This is the only way to lock the engine from a fallible entry: the
    /// re-entry guard is checked and installed here, so no caller can hold the
    /// lock without holding the guard too. [`CpuExecutionContext::with_backend`]
    /// is the one remaining locking entry, and it installs the same guard
    /// without being able to report the rejection.
    #[track_caller]
    fn begin_session(&self) -> Result<EngineEntry<'_>, CpuExecutionContextError> {
        #[cfg(feature = "global-defaults")]
        if self.is_process_global {
            crate::lane_scope::assert_not_in_lane_scope("default_context().begin_session");
        }
        let guard = self.enter_session()?;
        Ok(EngineEntry {
            state: self.lock_engine(),
            _guard: guard,
        })
    }

    /// Run `f` in one session of this owner's engine.
    ///
    /// This is the single session-entry implementation shared by the owning
    /// context and the eager-runtime route: the same per-context re-entry guard
    /// and the same inline-serial rule for Rayon workers apply either way.
    #[track_caller]
    fn with_session<R>(
        &self,
        f: impl FnOnce(&mut CpuEngine) -> R,
    ) -> Result<R, CpuExecutionContextError> {
        #[cfg(feature = "global-defaults")]
        if self.is_process_global {
            crate::lane_scope::assert_not_in_lane_scope("default_context().with_session");
        }
        // A worker runs inline on its own serial engine instead of waiting for a
        // pool it belongs to (tensor4all-rs#830). The fresh engine shares the
        // plan cache, whose entries are immutable prepared plans, so a stage
        // entered per item does not re-plan. It does **not** share the context
        // engine's buffer pool, extension caches, batch policy or allocation
        // domain: an entry from a worker therefore allocates and batches
        // independently, and only while it runs.
        if rayon::current_thread_index().is_some() {
            let _guard = self.enter_session()?;
            let mut engine = CpuEngine::serial().with_plan_cache(self.plans.clone());
            return Ok(f(&mut engine));
        }
        let mut entry = self.begin_session()?;
        Ok(f(entry.backend.engine_mut()))
    }
}

/// One held engine session: the re-entry guard and the locked engine state.
///
/// The guard lives exactly as long as the lock it makes safe, so dropping the
/// entry releases the engine before the thread is allowed to enter again.
struct EngineEntry<'a> {
    state: std::sync::MutexGuard<'a, EngineState>,
    _guard: CanonicalSessionGuard,
}

impl Deref for EngineEntry<'_> {
    type Target = EngineState;

    fn deref(&self) -> &EngineState {
        &self.state
    }
}

impl DerefMut for EngineEntry<'_> {
    fn deref_mut(&mut self) -> &mut EngineState {
        &mut self.state
    }
}

/// Caller-owned CPU execution domain for plain, graph, and eager-AD work.
///
/// The context owns one [`CpuBackend`] and lends its engine to one caller at a
/// time. A session entered from a Rayon worker runs inline on a fresh serial
/// engine that shares the context engine's prepared-plan cache instead of
/// waiting for the context engine: a worker that waits for a pool install is
/// handed more of the enclosing pool's work, and that work may enter a session
/// itself (tensor4all-rs#830). Graph preparation caches, the engine's buffer
/// pool and the eager runtime are owned by this context and are released when
/// it is dropped.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let threads = context.with_backend(|backend| backend.num_threads());
/// assert_eq!(threads, 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct CpuExecutionContext {
    owner: Arc<EngineOwner>,
    /// This context's private engine-free runtime, built on first use.
    runtime: OnceLock<Result<crate::Runtime, CpuExecutionContextError>>,
}

impl std::fmt::Debug for CpuExecutionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let initialized = self.runtime.get().is_some();
        f.debug_struct("CpuExecutionContext")
            .field("graph_initialized", &initialized)
            .field("eager_initialized", &initialized)
            .finish_non_exhaustive()
    }
}

impl CpuExecutionContext {
    /// Create an execution context from a caller-selected CPU backend.
    ///
    /// Runtime construction is lazy, so creating a context cannot fail and does
    /// not allocate another executor or consult environment configuration.
    pub fn from_backend(backend: CpuBackend) -> Self {
        Self {
            owner: Arc::new(EngineOwner::new(backend)),
            runtime: OnceLock::new(),
        }
    }

    #[cfg(feature = "global-defaults")]
    pub(crate) fn from_process_global_backend(backend: CpuBackend) -> Self {
        Self {
            owner: Arc::new(EngineOwner::new_process_global(backend)),
            runtime: OnceLock::new(),
        }
    }

    /// This context's private runtime, built on first use.
    ///
    /// The runtime is built for the context engine's own runtime id and
    /// registers its eager runtime with the eager-runtime owner table once, when
    /// it is built.
    pub(crate) fn runtime(&self) -> Result<&crate::Runtime, CpuExecutionContextError> {
        self.runtime
            .get_or_init(|| {
                let runtime = crate::Runtime::for_cpu_engine(&self.owner.cpu_target)?;
                register_eager_runtime_owner(
                    runtime.eager_runtime(),
                    RuntimeOwner::Cpu(Arc::downgrade(&self.owner)),
                );
                Ok(runtime)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Lock this context's graph compiler.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Initialization`] when the context's
    /// runtime cannot be built.
    pub(crate) fn lock_compiler(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, GraphCompiler>, CpuExecutionContextError> {
        Ok(self.runtime()?.lock_compiler())
    }

    /// Run a plain tensor operation with this context's engine.
    ///
    /// The closure runs while the context-local engine lock is held. A lock
    /// poisoned by a panic is recovered, and the engine is kept: it carries the
    /// caller's pool, allocation domain, batch policy and runtime engine id, so
    /// a broken engine keeps refusing operations with tenferro's typed
    /// `CpuEngineError::Broken` instead of being silently replaced by a default
    /// one. The caller builds a new context when it needs a new engine. The
    /// session entries recover the same way.
    ///
    /// This borrows the engine for the whole closure, so a session entry from
    /// inside `f` on this thread is rejected with
    /// [`CpuExecutionContextError::Reentered`] instead of waiting for the engine.
    /// Calling `with_backend` from inside a session of this context is the
    /// caller's obligation not to do: this entry cannot report an error, so it
    /// would wait for the engine the session already holds.
    #[track_caller]
    pub fn with_backend<R>(&self, f: impl FnOnce(&mut CpuBackend) -> R) -> R {
        #[cfg(feature = "global-defaults")]
        if self.owner.is_process_global {
            crate::lane_scope::assert_not_in_lane_scope("default_context().with_backend");
        }
        // The guard makes a nested session entry of this context a typed error,
        // not a wait; another context's engine stays independently enterable.
        let _guard = CanonicalSessionGuard::enter(self.owner.id);
        f(&mut self.owner.lock_engine().backend)
    }

    /// Run `f` in one session of this context's engine.
    ///
    /// This is the engine-borrow entry for callers that need the concrete
    /// engine (for example to hand it to an eager AD session). The context lends
    /// its engine to one caller at a time for the whole of `f`.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
    ///
    /// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    /// let threads = context.with_session(|engine| engine.num_threads())?;
    /// assert_eq!(threads, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_session<R>(
        &self,
        f: impl FnOnce(&mut CpuEngine) -> R,
    ) -> Result<R, CpuExecutionContextError> {
        self.owner.with_session(f)
    }

    /// Compile a backend-neutral traced graph using this context's compiler cache.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Graph`] when graph compilation fails.
    pub fn compile_graph(
        &self,
        graph: &TracedGraph,
    ) -> Result<CompiledGraph, CpuExecutionContextError> {
        Ok(self.runtime()?.compile_graph(graph)?)
    }

    /// Execute a compiled graph in this context's runtime and prepared-plan cache.
    ///
    /// `CompiledGraph` is backend-neutral. Backend-prepared executables and
    /// workspaces never leave this context-owned runtime.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context, and
    /// [`CpuExecutionContextError::Initialization`], [`CpuExecutionContextError::Graph`]
    /// when runtime initialization, preparation, or execution fails.
    pub fn run_graph(
        &self,
        graph: &CompiledGraph,
        inputs: &[&Tensor],
    ) -> Result<Vec<Tensor>, CpuExecutionContextError> {
        let reads = inputs
            .iter()
            .map(|input| TensorRead::from_tensor(input))
            .collect::<Vec<_>>();
        self.run_graph_reads(graph, &reads)
    }

    /// Execute a compiled graph on borrowed tensor views.
    ///
    /// The read form is what the bridge uses: an operand that is already a
    /// borrowed view stays borrowed instead of being copied into an owner first.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context, and
    /// [`CpuExecutionContextError::Initialization`], [`CpuExecutionContextError::Graph`]
    /// when runtime initialization, preparation, or execution fails.
    pub(crate) fn run_graph_reads(
        &self,
        graph: &CompiledGraph,
        inputs: &[TensorRead<'_>],
    ) -> Result<Vec<Tensor>, CpuExecutionContextError> {
        let mut state = self.owner.begin_session()?;
        let runtime = self.runtime()?;
        Ok(runtime.run_graph_reads(graph, inputs, state.backend.engine_mut())?)
    }

    /// Return this context's eager reverse-AD runtime.
    ///
    /// The runtime is engine-independent: it is built once from an
    /// [`AdContext`] with the linalg AD rules and the einsum/linalg extension
    /// modules installed under this context engine's runtime id, and every call
    /// takes the caller's engine ([`EagerRuntime::with_eager_session`]). Repeated
    /// calls return the same runtime and therefore the same eager compilation
    /// cache. The runtime registers itself with the eager-runtime owner table once,
    /// when it is built.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError`] when linalg AD-rule or eager-runtime
    /// registration fails.
    pub fn eager_runtime(&self) -> Result<Arc<EagerRuntime>, CpuExecutionContextError> {
        self.runtime()
            .map(|runtime| Arc::clone(runtime.eager_runtime()))
    }

    /// Return statistics for this context's runtime-owned graph caches.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context, and
    /// [`CpuExecutionContextError`] when graph initialization or the cache
    /// statistics query fails.
    pub fn graph_cache_stats(
        &self,
    ) -> Result<tenferro::RuntimeCacheStats, CpuExecutionContextError> {
        // The statistics do not need the engine; the entry stays a session
        // entry so a call from inside a session keeps reporting `Reentered`.
        let _state = self.owner.begin_session()?;
        Ok(self.runtime()?.graph_cache_stats()?)
    }

    /// Return retained-buffer statistics for this context's engine.
    ///
    /// `buffers` counts the retained allocations and `capacity_bytes` their
    /// total element capacity. A context whose pool has just been released by
    /// [`Self::reset_graph_buffer_pool`] reports zero.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuExecutionContext;
    /// use tenferro::program::{CoreSemanticOp, ProgramInputSpec};
    /// use tenferro::{DType, Tensor, TraceContext};
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    ///
    /// let trace = TraceContext::new();
    /// let input = trace.input(ProgramInputSpec::new(DType::F64, [2_usize.into()]))?;
    /// let output = trace.add_op(CoreSemanticOp::Neg, &[input])?[0];
    /// let graph = trace.finish(&[output])?;
    /// let compiled = context.compile_graph(&graph)?;
    /// let values = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -2.0])?;
    /// let output = context.run_graph(&compiled, &[&values])?;
    /// assert_eq!(output[0].as_slice::<f64>()?, &[-1.0, 2.0]);
    ///
    /// // Releasing the pool empties it.
    /// context.reset_graph_buffer_pool()?;
    /// let after = context.graph_buffer_pool_stats()?;
    /// assert_eq!(after.buffers, 0);
    /// assert_eq!(after.capacity_bytes, 0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn graph_buffer_pool_stats(&self) -> Result<BufferPoolStats, CpuExecutionContextError> {
        Ok(self
            .owner
            .begin_session()?
            .backend
            .engine()
            .buffer_pool_stats())
    }

    /// Release retained buffers owned by this context's engine.
    ///
    /// The graph runtime, its compiled plans and its prepared-plan cache are
    /// kept, so callers can keep running previously compiled graphs afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::CpuExecutionContext;
    /// use tensor4all_tensorbackend::CpuBackend;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
    /// context.reset_graph_buffer_pool()?;
    ///
    /// // The pool retains nothing afterwards, and the runtime stays usable.
    /// let stats = context.graph_buffer_pool_stats()?;
    /// assert_eq!(stats.buffers, 0);
    /// assert_eq!(stats.capacity_bytes, 0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn reset_graph_buffer_pool(&self) -> Result<(), CpuExecutionContextError> {
        self.owner
            .begin_session()?
            .backend
            .engine_mut()
            .reset_buffer_pool();
        Ok(())
    }

    /// Recreate this context's graph runtime and release its prepared caches.
    ///
    /// # Errors
    ///
    /// Returns [`CpuExecutionContextError::Reentered`] when this thread is
    /// already inside a session of this context.
    pub fn reset_graph_runtime(&self) -> Result<(), CpuExecutionContextError> {
        let mut state = self.owner.begin_session()?;
        state.backend.engine_mut().reset_buffer_pool();
        if let Some(runtime) = self.runtime.get() {
            runtime.as_ref().map_err(Clone::clone)?.reset_graph()?;
        }
        Ok(())
    }
}

/// Build an AD context with the built-in linalg semantic rules installed.
///
/// The context is backend-neutral: CPU and CUDA eager runtimes share the same
/// rule set and differ only in the execution extension modules installed on the
/// runtime.
pub(crate) fn build_ad_context(
) -> Result<AdContext, tenferro_ad::semantic_extension::SemanticExtensionRegistryError> {
    let rules = tenferro_linalg::semantic_ad_rules()?;
    let builder = AdContext::builder().with_semantic_extension_rules(rules)?;
    Ok(match builder.build() {
        Ok(context) => context,
        Err(never) => match never {},
    })
}

/// A context that owns an eager runtime, held weakly by the process-wide table.
pub(crate) enum RuntimeOwner {
    Cpu(Weak<EngineOwner>),
    #[cfg(feature = "tenferro-cuda")]
    Cuda(Weak<crate::cuda::CudaEngineOwner>),
}

impl RuntimeOwner {
    fn upgrade(&self) -> Option<LiveRuntimeOwner> {
        match self {
            Self::Cpu(owner) => owner.upgrade().map(LiveRuntimeOwner::Cpu),
            #[cfg(feature = "tenferro-cuda")]
            Self::Cuda(owner) => owner.upgrade().map(LiveRuntimeOwner::Cuda),
        }
    }

    fn is_live(&self) -> bool {
        match self {
            Self::Cpu(owner) => owner.strong_count() > 0,
            #[cfg(feature = "tenferro-cuda")]
            Self::Cuda(owner) => owner.strong_count() > 0,
        }
    }
}

/// An upgraded [`RuntimeOwner`] that keeps its context alive for one session.
enum LiveRuntimeOwner {
    Cpu(Arc<EngineOwner>),
    #[cfg(feature = "tenferro-cuda")]
    Cuda(Arc<crate::cuda::CudaEngineOwner>),
}

/// Process-wide map from an eager runtime's id to the context engine that owns it.
///
/// The entry holds a [`Weak`] handle: a context registers its runtime when it
/// builds it, and the entry dangles when the context (the only strong owner) is
/// dropped. Lookups prune the dead entry, so no background cleanup is needed.
/// A runtime without a live owner has no engine: [`with_runtime_engine`] refuses
/// it, and only the explicitly named bridge [`with_runtime_engine_or_global`]
/// falls back to the process-global context (`global-defaults` builds only).
static EAGER_RUNTIME_OWNERS: OnceLock<Mutex<HashMap<ContextId, RuntimeOwner>>> = OnceLock::new();

fn eager_runtime_owners() -> std::sync::MutexGuard<'static, HashMap<ContextId, RuntimeOwner>> {
    EAGER_RUNTIME_OWNERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn register_eager_runtime_owner(runtime: &EagerRuntime, owner: RuntimeOwner) {
    let mut owners = eager_runtime_owners();
    owners.retain(|_, owner| owner.is_live());
    owners.insert(runtime.id(), owner);
}

/// Run `f` on the engine of the context that owns `runtime`'s eager runtime.
///
/// This is the transitional implicit route: an implicit (context-free) eager
/// operation has no context argument, so it resolves the engine from the
/// runtime of the tensor it acts on instead of always taking the
/// process-global default context's engine. That keeps a caller-owned context's
/// thread policy, device domain, and engine serialization intact for
/// context-free readouts and intermediate operations, including on a context
/// that is not the global one.
///
/// The closure receives the owning engine as [`ExecutionEngine`]: the owner may
/// be a CPU context ([`CpuEngine`]) or, with the `tenferro-cuda` feature, a CUDA
/// context (`tenferro_gpu::cuda::CudaEngine`). The closure runs through the
/// owning context's normal session entry, so a nested entry on the same thread
/// is reported as [`ExecutionContextEntryError`]'s typed CPU or CUDA re-entry
/// variant instead of waiting for the engine. An entry from a Rayon worker runs
/// inline on a serial CPU engine that shares the context's prepared-plan cache;
/// a CUDA context keeps its single engine and never opens a second one.
///
/// This function never chooses an engine on the caller's behalf: when no live
/// context owns `runtime` (for example after the context was dropped) it
/// refuses with [`ExecutionContextEntryError::NoLiveOwner`] in every build,
/// including `global-defaults` (tensor4all-rs#1378). Code that has no engine yet
/// and must keep the legacy process-global route calls the doc-hidden bridge
/// `with_runtime_engine_or_global`, whose name makes that choice visible.
///
/// # Errors
///
/// Returns [`ExecutionContextEntryError`] when the owning context's session
/// entry is rejected, and [`ExecutionContextEntryError::NoLiveOwner`] when no
/// live context owns `runtime`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     with_runtime_engine, CpuBackend, CpuExecutionContext, ExecutionContextEntryError,
/// };
/// use tenferro_cpu::CpuEngine;
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let runtime = context.eager_runtime()?;
/// let threads = with_runtime_engine(&runtime, |engine| {
///     engine
///         .as_any_mut()
///         .downcast_mut::<CpuEngine>()
///         .map(|engine| engine.num_threads())
/// })?;
/// assert_eq!(threads, Some(1));
///
/// // Once the owning context is gone there is no engine to run on.
/// drop(context);
/// let refused = with_runtime_engine(&runtime, |_engine| ());
/// assert!(matches!(refused, Err(ExecutionContextEntryError::NoLiveOwner)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn with_runtime_engine<R>(
    runtime: &EagerRuntime,
    f: impl FnOnce(&mut dyn ExecutionEngine) -> R,
) -> Result<R, ExecutionContextEntryError> {
    match live_runtime_owner(runtime) {
        Some(owner) => enter_runtime_owner(owner, f),
        None => Err(ExecutionContextEntryError::NoLiveOwner),
    }
}

/// Run `f` on the engine owning `runtime`, or on the process-global CPU context
/// when no live context owns it.
///
/// Migration bridge for tensor4all-rs#1376 (design doc section 7.0), not API:
/// this is the legacy fallback [`with_runtime_engine`] used to apply silently
/// (tensor4all-rs#1378). It is a separate, explicitly named entry so that every
/// caller that still depends on the process-global context says so in its code,
/// where review and `grep with_runtime_engine_or_global` see it. It is deleted
/// with the implicit route in stage D2.
///
/// With `global-defaults` an owner-less runtime runs on the process-global CPU
/// context's engine, as before #1378. Without it there is no process-global
/// context and the entry refuses with [`ExecutionContextEntryError::NoContext`].
///
/// # Errors
///
/// Returns [`ExecutionContextEntryError`] when the selected context's session
/// entry is rejected, and [`ExecutionContextEntryError::NoContext`] when no live
/// context owns `runtime` in a build without `global-defaults`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     with_runtime_engine_or_global, CpuBackend, CpuExecutionContext,
/// };
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let runtime = context.eager_runtime()?;
/// drop(context);
/// // Unlike `with_runtime_engine`, the bridge may pick the process-global
/// // context; a build without `global-defaults` refuses instead.
/// let entered = with_runtime_engine_or_global(&runtime, |_engine| ());
/// if let Err(error) = entered {
///     assert!(error.to_string().contains("no execution context"));
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[doc(hidden)]
pub fn with_runtime_engine_or_global<R>(
    runtime: &EagerRuntime,
    f: impl FnOnce(&mut dyn ExecutionEngine) -> R,
) -> Result<R, ExecutionContextEntryError> {
    match live_runtime_owner(runtime) {
        Some(owner) => enter_runtime_owner(owner, f),
        #[cfg(feature = "global-defaults")]
        None => enter_runtime_owner(
            LiveRuntimeOwner::Cpu(Arc::clone(&defaults::default_context().owner)),
            f,
        ),
        #[cfg(not(feature = "global-defaults"))]
        None => Err(ExecutionContextEntryError::NoContext),
    }
}

/// The live context that owns `runtime`, pruning a dead registry entry.
fn live_runtime_owner(runtime: &EagerRuntime) -> Option<LiveRuntimeOwner> {
    let mut owners = eager_runtime_owners();
    let owner = owners.get(&runtime.id()).and_then(RuntimeOwner::upgrade);
    if owner.is_none() {
        owners.remove(&runtime.id());
    }
    owner
}

/// Run `f` through `owner`'s normal session entry.
fn enter_runtime_owner<R>(
    owner: LiveRuntimeOwner,
    f: impl FnOnce(&mut dyn ExecutionEngine) -> R,
) -> Result<R, ExecutionContextEntryError> {
    match owner {
        LiveRuntimeOwner::Cpu(owner) => owner
            .with_session(|engine| f(engine))
            .map_err(ExecutionContextEntryError::Cpu),
        #[cfg(feature = "tenferro-cuda")]
        LiveRuntimeOwner::Cuda(owner) => owner
            .with_execution_engine(f)
            .map_err(ExecutionContextEntryError::Cuda),
    }
}

#[cfg(feature = "global-defaults")]
mod defaults {
    use super::*;

    static DEFAULT_CONTEXT: OnceLock<Arc<CpuExecutionContext>> = OnceLock::new();

    #[cfg(test)]
    thread_local! {
        static FORCE_EAGER_CONTEXT_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Borrow the process-global CPU execution context.
    ///
    /// New code must take a caller-owned context; this accessor exists for the
    /// process-global convenience path and for callers that map the session-entry
    /// rejection into their own error type.
    pub(crate) fn default_context() -> &'static Arc<CpuExecutionContext> {
        DEFAULT_CONTEXT.get_or_init(|| {
            Arc::new(CpuExecutionContext::from_process_global_backend(
                CpuBackend::new(),
            ))
        })
    }

    /// Error returned when the process-global eager AD runtime cannot be initialized.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::error::Error;
    /// use std::sync::Arc;
    /// use tensor4all_tensorbackend::EagerContextError;
    ///
    /// let error = EagerContextError::Registration {
    ///     source: Arc::new(std::io::Error::other("registration failed")),
    /// };
    /// assert!(error.source().is_some());
    /// ```
    #[derive(Debug, Clone, thiserror::Error)]
    pub enum EagerContextError {
        /// The tenferro linalg AD extension rule could not be registered.
        #[error("failed to register tenferro linalg AD rule: {source}")]
        Registration {
            /// Original diagnostic returned by tenferro.
            #[source]
            source: Arc<dyn std::error::Error + Send + Sync + 'static>,
        },
    }

    /// Run a closure against the optional process-global CPU backend.
    #[track_caller]
    pub fn with_default_backend<R>(f: impl FnOnce(&mut CpuBackend) -> R) -> R {
        crate::lane_scope::assert_not_in_lane_scope("with_default_backend");
        default_context().with_backend(f)
    }

    /// Run `f` in one session of the process-global context's engine.
    ///
    /// The entry rejection stays inside tenferro's error type: it is reported as
    /// a `tenferro_tensor::Error` classified as runtime state, so callers keep
    /// one error type for session work.
    ///
    /// # Errors
    ///
    /// Returns the tenferro diagnostic when the entry is rejected or when `f`
    /// fails.
    #[track_caller]
    pub(crate) fn with_default_session<T: Send>(
        f: impl FnOnce(&mut CpuEngine) -> Result<T, tenferro_tensor::Error> + Send,
    ) -> Result<T, tenferro_tensor::Error> {
        crate::lane_scope::assert_not_in_lane_scope("with_default_session");
        default_context()
            .with_session(f)
            .map_err(|source| {
                tenferro_tensor::Error::runtime_state_source("canonical session entry", source)
            })
            .and_then(std::convert::identity)
    }

    /// Return the optional process-global eager context used by convenience APIs.
    ///
    /// # Errors
    ///
    /// Returns [`EagerContextError::Registration`] when eager runtime
    /// initialization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tensor4all_tensorbackend::default_eager_ctx;
    ///
    /// let first = default_eager_ctx().unwrap();
    /// let second = default_eager_ctx().unwrap();
    /// assert!(Arc::ptr_eq(&first, &second));
    /// ```
    pub fn default_eager_ctx() -> Result<Arc<EagerRuntime>, EagerContextError> {
        #[cfg(test)]
        if FORCE_EAGER_CONTEXT_FAILURE.with(std::cell::Cell::get) {
            return Err(EagerContextError::Registration {
                source: Arc::new(std::io::Error::other(
                    "forced default eager context registration failure",
                )),
            });
        }
        default_context()
            .eager_runtime()
            .map_err(|source| EagerContextError::Registration {
                source: Arc::new(source),
            })
    }

    /// Borrow the process-global CPU execution context.
    ///
    /// Compatibility entry for CPU-global convenience APIs (e.g. the legacy
    /// context-free SRC entry): host tensors constructed through the global
    /// default belong to this exact context, so they validate against it.
    /// New code must take a caller-owned context instead of consulting this.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{default_cpu_execution_context, ExecutionContext};
    ///
    /// let context = ExecutionContext::Cpu(default_cpu_execution_context());
    /// assert!(matches!(context, ExecutionContext::Cpu(_)));
    /// ```
    pub fn default_cpu_execution_context() -> Arc<CpuExecutionContext> {
        Arc::clone(default_context())
    }

    #[cfg(test)]
    pub(crate) fn with_forced_eager_context_failure<T>(f: impl FnOnce() -> T) -> T {
        let previous = FORCE_EAGER_CONTEXT_FAILURE.with(|failure| failure.replace(true));
        let result = f();
        FORCE_EAGER_CONTEXT_FAILURE.with(|failure| failure.set(previous));
        result
    }
}

#[cfg(feature = "global-defaults")]
pub(crate) use defaults::default_context;
#[cfg(feature = "global-defaults")]
pub(crate) use defaults::with_default_session;
#[cfg(all(test, feature = "global-defaults"))]
pub(crate) use defaults::with_forced_eager_context_failure;
#[cfg(feature = "global-defaults")]
pub use defaults::{
    default_cpu_execution_context, default_eager_ctx, with_default_backend, EagerContextError,
};

#[cfg(test)]
mod tests;
