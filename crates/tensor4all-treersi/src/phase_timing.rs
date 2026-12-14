//! Opt-in wall-clock attribution of one tree RSI run to its phases
//! (tensor4all-rs#1753, the measurement that decides #1158 step 2).
//!
//! With the `phase-timing` feature, every phase of the run (see [`Phase`])
//! adds its elapsed host wall time and call count to one thread-local
//! registry. A caller resets the registry before a run with [`reset`] and
//! reads it after the run with [`snapshot`]. The registry is per thread: a
//! run records into the thread that called the entry point, and runs on
//! other threads never mix in.
//!
//! [`Phase::ToProbe`] and [`Phase::DiagProbe`] are nested inside
//! [`Phase::Sketch`]; every other phase is disjoint from the others, so the
//! disjoint phases sum to at most the run's wall time. The timers add a few
//! `Instant::now` calls per contraction; measure production wall time with the
//! feature disabled and report the observed overhead separately. On the CUDA
//! route the phases are host wall times of calls that synchronize through
//! their explicit transfers.
//!
//! Without the feature the hooks compile to a direct call and no public item
//! of this module exists.

/// One phase of a tree RSI run.
///
/// `Setup`, `Sketch`, `Exact`, `Candidate`, `LocalMatMul`, `Hadamard`,
/// `RowId`, `Gather` and `Publish` are disjoint. `ToProbe` and `DiagProbe`
/// are the two sketch contractions, nested inside `Sketch`.
///
/// # Examples
/// ```
/// # #[cfg(feature = "phase-timing")]
/// # {
/// use tensor4all_treersi::phase_timing::Phase;
/// assert_eq!(Phase::RowId.name(), "row_id");
/// assert_eq!(Phase::ALL.len(), 11);
/// assert!(Phase::ToProbe.is_nested());
/// assert!(!Phase::Sketch.is_nested());
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Rooted plan, input-core readback and probe sampling.
    Setup,
    /// Every sketch-environment message (`sketch_environments`), including
    /// normalization and the rank-one shortcut.
    Sketch,
    /// `contract_axis_to_probe` GEMM calls (nested in `Sketch`).
    ToProbe,
    /// Whole `contract_axis_diag_probe` calls (nested in `Sketch`): the
    /// permutation, the representability check, and the einsum with its
    /// view construction and readback.
    DiagProbe,
    /// Exact complement messages and exact environments.
    Exact,
    /// Candidate cores: each node contracted with its child frames.
    Candidate,
    /// Local matrix: a candidate times its environment.
    LocalMatMul,
    /// Elementwise product of the per-input local matrices.
    Hadamard,
    /// Row interpolation (rank decision) of each local product matrix.
    RowId,
    /// Gathering the selected rows into the next frames.
    Gather,
    /// Publishing the output cores as tensors of the caller's context.
    Publish,
}

#[cfg_attr(not(feature = "phase-timing"), allow(dead_code))]
impl Phase {
    /// Every phase, in the order of the [`PhaseTimings`] arrays.
    pub const ALL: [Phase; 11] = [
        Phase::Setup,
        Phase::Sketch,
        Phase::ToProbe,
        Phase::DiagProbe,
        Phase::Exact,
        Phase::Candidate,
        Phase::LocalMatMul,
        Phase::Hadamard,
        Phase::RowId,
        Phase::Gather,
        Phase::Publish,
    ];

    /// Number of phases.
    pub const COUNT: usize = Self::ALL.len();

    /// Position of this phase in [`Phase::ALL`].
    ///
    /// # Examples
    /// ```
    /// # #[cfg(feature = "phase-timing")]
    /// # {
    /// use tensor4all_treersi::phase_timing::Phase;
    /// assert_eq!(Phase::ALL[Phase::RowId.index()], Phase::RowId);
    /// # }
    /// ```
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Stable snake-case name used in benchmark records.
    ///
    /// # Examples
    /// ```
    /// # #[cfg(feature = "phase-timing")]
    /// # {
    /// use tensor4all_treersi::phase_timing::Phase;
    /// assert_eq!(Phase::LocalMatMul.name(), "local_matmul");
    /// # }
    /// ```
    pub const fn name(self) -> &'static str {
        match self {
            Phase::Setup => "setup",
            Phase::Sketch => "sketch",
            Phase::ToProbe => "to_probe",
            Phase::DiagProbe => "diag_probe",
            Phase::Exact => "exact",
            Phase::Candidate => "candidate",
            Phase::LocalMatMul => "local_matmul",
            Phase::Hadamard => "hadamard",
            Phase::RowId => "row_id",
            Phase::Gather => "gather",
            Phase::Publish => "publish",
        }
    }

    /// Whether this phase is nested inside another phase (`ToProbe` and
    /// `DiagProbe` inside `Sketch`), so it must not be added to the others.
    ///
    /// # Examples
    /// ```
    /// # #[cfg(feature = "phase-timing")]
    /// # {
    /// use tensor4all_treersi::phase_timing::Phase;
    /// assert!(Phase::DiagProbe.is_nested());
    /// assert!(!Phase::RowId.is_nested());
    /// # }
    /// ```
    pub const fn is_nested(self) -> bool {
        matches!(self, Phase::ToProbe | Phase::DiagProbe)
    }
}

/// Runs `f`, attributing its wall time to `phase` when `phase-timing` is on.
#[inline]
pub(crate) fn timed<R>(phase: Phase, f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "phase-timing")]
    {
        let started = std::time::Instant::now();
        let out = f();
        record(phase, started.elapsed());
        out
    }
    #[cfg(not(feature = "phase-timing"))]
    {
        let _ = phase;
        f()
    }
}

#[cfg(feature = "phase-timing")]
use registry::record;
#[cfg(feature = "phase-timing")]
pub use registry::{reset, snapshot, PhaseTimings};

#[cfg(feature = "phase-timing")]
mod registry {
    use super::Phase;
    use std::cell::RefCell;
    use std::time::Duration;

    /// Accumulated wall time and call count per [`Phase`] on this thread.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treersi::phase_timing::{Phase, PhaseTimings};
    /// let t = PhaseTimings::default();
    /// assert_eq!(t.calls(Phase::RowId), 0);
    /// assert_eq!(t.seconds(Phase::Sketch), 0.0);
    /// assert_eq!(t.disjoint_seconds(), 0.0);
    /// ```
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct PhaseTimings {
        /// Nanoseconds per phase, indexed by [`Phase::index`].
        pub nanos: [u64; Phase::COUNT],
        /// Calls per phase, indexed by [`Phase::index`].
        pub calls: [u64; Phase::COUNT],
    }

    impl PhaseTimings {
        /// Accumulated wall time of `phase` in seconds.
        ///
        /// # Examples
        /// ```
        /// use tensor4all_treersi::phase_timing::{Phase, PhaseTimings};
        /// let mut t = PhaseTimings::default();
        /// t.nanos[Phase::Exact.index()] = 1_500_000_000;
        /// assert_eq!(t.seconds(Phase::Exact), 1.5);
        /// ```
        pub fn seconds(&self, phase: Phase) -> f64 {
            self.nanos[phase.index()] as f64 * 1e-9
        }

        /// Number of timed calls of `phase`.
        ///
        /// # Examples
        /// ```
        /// use tensor4all_treersi::phase_timing::{Phase, PhaseTimings};
        /// let mut t = PhaseTimings::default();
        /// t.calls[Phase::RowId.index()] = 3;
        /// assert_eq!(t.calls(Phase::RowId), 3);
        /// ```
        pub fn calls(&self, phase: Phase) -> u64 {
            self.calls[phase.index()]
        }

        /// Sum of the disjoint (non-nested) phases in seconds; at most the
        /// wall time of the runs recorded since the last [`reset`].
        ///
        /// # Examples
        /// ```
        /// use tensor4all_treersi::phase_timing::{Phase, PhaseTimings};
        /// let mut t = PhaseTimings::default();
        /// t.nanos[Phase::Sketch.index()] = 2_000_000_000;
        /// t.nanos[Phase::ToProbe.index()] = 1_000_000_000; // nested, not added
        /// t.nanos[Phase::RowId.index()] = 1_000_000_000;
        /// assert_eq!(t.disjoint_seconds(), 3.0);
        /// ```
        pub fn disjoint_seconds(&self) -> f64 {
            Phase::ALL
                .iter()
                .filter(|phase| !phase.is_nested())
                .map(|&phase| self.seconds(phase))
                .sum()
        }
    }

    thread_local! {
        static REGISTRY: RefCell<PhaseTimings> = RefCell::new(PhaseTimings::default());
    }

    /// Clears this thread's registry; call it right before a measured run.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_treersi::phase_timing::{reset, snapshot, PhaseTimings};
    /// reset();
    /// assert_eq!(snapshot(), PhaseTimings::default());
    /// ```
    pub fn reset() {
        REGISTRY.with(|registry| *registry.borrow_mut() = PhaseTimings::default());
    }

    /// Reads this thread's accumulated timings since the last [`reset`].
    ///
    /// # Examples
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext, ExecutionContext};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_treersi::{hadamard_many_in, TreeRsiOptions};
    /// use tensor4all_treersi::phase_timing::{reset, snapshot, Phase};
    /// let context = ExecutionContext::Cpu(CpuExecutionContext::from_backend(CpuBackend::new()).into());
    /// let i = DynIndex::new_dyn(2);
    /// let j = DynIndex::new_dyn(2);
    /// let b = DynIndex::new_dyn(2);
    /// let t = TreeTN::from_tensors(vec![
    ///     IdxTensor::from_dense_in(&context, vec![i, b.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?,
    ///     IdxTensor::from_dense_in(&context, vec![b, j], vec![1.0_f64, 0.5, -1.0, 2.0])?,
    /// ], vec![0usize, 1])?;
    /// let options = TreeRsiOptions { max_bond_dim: Some(4), ..Default::default() };
    /// reset();
    /// let _ = hadamard_many_in::<f64, _>(&[t.clone(), t], &options, &context)?;
    /// let timings = snapshot();
    /// // One non-root edge: one rank decision, one publish of the output tree.
    /// assert_eq!(timings.calls(Phase::RowId), 1);
    /// assert_eq!(timings.calls(Phase::Publish), 1);
    /// assert_eq!(timings.calls(Phase::Setup), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn snapshot() -> PhaseTimings {
        REGISTRY.with(|registry| *registry.borrow())
    }

    pub(super) fn record(phase: Phase, elapsed: Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        REGISTRY.with(|registry| {
            let mut registry = registry.borrow_mut();
            let slot = phase.index();
            registry.nanos[slot] = registry.nanos[slot].saturating_add(nanos);
            registry.calls[slot] = registry.calls[slot].saturating_add(1);
        });
    }
}

#[cfg(test)]
mod tests;
