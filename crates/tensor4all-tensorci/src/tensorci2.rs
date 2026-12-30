//! TensorCI2 - Two-site Tensor Cross Interpolation algorithm
//!
//! This implements the TCI2 algorithm which uses two-site updates for
//! more efficient convergence. It supports batch evaluation of function
//! values through an explicit batch function parameter.

use crate::error::{
    callback_length_mismatch, validate_nonnegative_finite, validate_positive, Result, TCIError,
};
use crate::globalpivot::{DefaultGlobalPivotFinder, GlobalPivotFinder, GlobalPivotSearchInput};
use rand::SeedableRng;
use rustc_hash::FxHasher;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use tensor4all_core::legacy::solve_matrix;
use tensor4all_core::{
    matrix_luci_factors_from_blocks_seeded, matrix_luci_factors_from_matrix_owned,
    matrix_luci_factors_from_matrix_owned_on_session, DenseBudgetError, DenseElementBudget,
    MatrixLuciFactors, MatrixLuciScalar, MultiIndex, RrLUOptions, Scalar,
};
use tensor4all_simplett::{tensor3_zeros, SimpleTensorTrain, TTScalar, Tensor3, Tensor3Ops};
use tensor4all_tensorbackend::invariant_violated;
use tensor4all_tensorbackend::{
    explicit::Session, transpose, BackendLinalgError, Matrix, MatrixSolveScalar,
};

/// Configuration for the TCI2 algorithm ([`crossinterpolate2`]).
///
/// Controls convergence criteria, bond dimension limits, pivot search
/// strategy, and global pivot search parameters.
///
/// # Recommended starting point
///
/// For most problems the defaults work well. The fields you will most
/// commonly adjust are:
///
/// | Field | Typical range | Purpose |
/// |---|---|---|
/// | `tolerance` | `1e-6` -- `1e-12` | Relative convergence threshold |
/// | `max_bond_dim` | `50` -- `500` | Hard cap on bond dimension |
/// | `max_iter` | `20` -- `100` | Maximum number of half-sweeps |
/// | `seed` | `Some(42)` | Fix seed for reproducibility |
///
/// # Convergence criterion
///
/// The algorithm stops when **all** of the following hold for
/// `ncheck_history` consecutive iterations:
///
/// 1. The normalized bond error is below `tolerance`.
/// 2. No global pivots were added.
/// 3. The rank is stable.
///
/// Alternatively, it stops when the rank reaches `max_bond_dim`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::TCI2Options;
///
/// // Default options
/// let opts = TCI2Options::default();
/// assert!((opts.tolerance - 1e-8).abs() < 1e-15);
/// assert_eq!(opts.max_iter, 20);
/// assert_eq!(opts.max_bond_dim, None);
/// assert_eq!(opts.verbosity, 0);
///
/// // Custom options via struct update syntax
/// let custom = TCI2Options {
///     tolerance: 1e-12,
///     max_bond_dim: Some(100),
///     seed: Some(42),
///     ..TCI2Options::default()
/// };
/// assert!((custom.tolerance - 1e-12).abs() < 1e-20);
/// assert_eq!(custom.max_bond_dim, Some(100));
/// assert_eq!(custom.seed, Some(42));
/// ```
#[derive(Debug, Clone)]
pub struct TCI2Options {
    /// Convergence tolerance (default: `1e-8`).
    ///
    /// When `normalize_error` is enabled (the default), this is the
    /// *relative* threshold: the recorded error (the larger of the bond error
    /// and the residual measured by the global search) is divided by the
    /// maximum absolute function value seen so far. Typical choices are `1e-8` for
    /// moderate accuracy and `1e-12` for high accuracy.
    /// With `normalize_error = false`, this is an absolute threshold.
    /// Each half-sweep fixes its absolute threshold before updating any bond;
    /// local LU updates retain their separate numerical relative cutoff.
    ///
    /// The local LU updates and the final one-site sweep truncate at half of
    /// this threshold, while the global search and the stop test use it as is.
    /// If they shared one threshold, a bond whose residual sits just above
    /// `tolerance` would be accepted by the search and cut again by the LU, so
    /// the recorded error would alternate around `tolerance` and the run would
    /// end in `MaxIterations` with the true error just above it (#1482).
    pub tolerance: f64,
    /// Maximum number of half-sweep iterations (default: `20`).
    ///
    /// Each iteration performs one forward or backward two-site sweep
    /// followed by a global pivot search. Increase if the function is
    /// difficult to converge.
    pub max_iter: usize,
    /// Hard upper bound on bond dimension (default: `None`, i.e. no limit).
    ///
    /// The algorithm stops early once the rank reaches this value. For
    /// expensive functions, setting this to `50`--`500` avoids runaway
    /// computation.
    pub max_bond_dim: Option<usize>,
    /// Pivot search strategy (default: [`PivotSearchStrategy::Full`]).
    ///
    /// `Full` is recommended. It materializes the entire candidate matrix,
    /// picks each pivot as the exact residual maximum, and its bond error is
    /// the maximum remaining residual over the candidate matrix, a certified
    /// bound.
    ///
    /// `Rook` trades that guarantee for fewer evaluations: it finds each pivot
    /// with an O(d) rook walk and stops a bond update when the current rook
    /// pivot, and two more walks started from other columns, find nothing
    /// above tolerance. Its bond errors are the last rook pivots, not
    /// bounds, so [`TCI2Termination::Converged`] under `Rook` does not prove
    /// the tolerance. See [`PivotSearchStrategy::Rook`].
    pub pivot_search: PivotSearchStrategy,
    /// Whether to normalize the bond error by the maximum observed sample
    /// value (default: `true`).
    ///
    /// When enabled, `tolerance` acts as a *relative* threshold. Disable
    /// to use `tolerance` as an *absolute* threshold.
    pub normalize_error: bool,
    /// Verbosity level (default: `0` = silent).
    ///
    /// `1` prints per-iteration summaries, `2` adds per-bond details.
    pub verbosity: usize,
    /// Maximum number of global pivots to add per iteration (default: `5`).
    pub max_nglobal_pivot: usize,
    /// Number of random starting points for global pivot search (default: `5`).
    ///
    /// Each starting point undergoes local optimization to find regions of
    /// high interpolation error. When none finds an error above the absolute
    /// tolerance, the default finder also walks once from the latest retained
    /// pivot pair of every bond (see [`DefaultGlobalPivotFinder`]). Zero
    /// disables the search, including those walks.
    pub nsearch: usize,
    /// Sweep strategy for 2-site sweeps (default: [`Sweep2Strategy::BackAndForth`]).
    pub sweep_strategy: Sweep2Strategy,
    /// Number of recent iterations checked for convergence (default: `3`).
    ///
    /// The algorithm requires `ncheck_history` consecutive converged
    /// iterations before declaring convergence.
    pub ncheck_history: usize,
    /// Whether to use strictly nested index sets (default: `false`).
    ///
    /// When `false`, the algorithm keeps a history of previous index sets
    /// and merges them during sweeps, which generally improves convergence.
    pub strictly_nested: bool,
    /// Tolerance margin for global pivot search (default: `10.0`).
    ///
    /// Global pivots found above `abs_tolerance * tol_margin_global_search`
    /// take priority. When the search finds none, walked residuals above
    /// `abs_tolerance` are added instead. Residuals below the margin still
    /// enter the recorded error.
    pub tol_margin_global_search: f64,
    /// Random seed for reproducibility (default: `None` = OS entropy).
    ///
    /// Set to `Some(seed)` for deterministic results.
    pub seed: Option<u64>,
    /// Whether to measure the error of the returned tensor after the final
    /// one-site cleanup sweep (default: `true`).
    ///
    /// The per-sweep history in [`TCI2OptimizationResult::errors`] is recorded
    /// before that sweep, so on its own it can describe a tensor the caller
    /// never receives. When enabled, the [global pivot
    /// search](GlobalPivotFinder::find_global_pivots) runs once more, on the
    /// returned state, and its largest sampled residual is folded into
    /// [`TCI2OptimizationResult::cleanup_error`] together with the bond errors
    /// the cleanup sweep measured.
    ///
    /// This costs one extra search: the pivots it finds are discarded, the
    /// sweeps are not repeated, and it consumes `nsearch` draws from the
    /// random stream. Disable it to keep a run's evaluation count and random
    /// draw count unchanged; `cleanup_error` is then `None`, not zero.
    pub report_cleanup_error: bool,
    /// Element-count budget for the dense `|I| × |J|` candidate matrix built by
    /// [`PivotSearchStrategy::Full`] (default: [`DenseElementBudget::default`]).
    ///
    /// Checked before allocating the candidate index lists or evaluating the
    /// matrix; an oversized bond fails with [`TCIError::DenseBudget`]. Units
    /// are candidate entries (`|I| × |J|`). [`PivotSearchStrategy::Rook`] does
    /// not materialize the full matrix and is not bounded by this budget. Keep
    /// the default unless you need a tighter bound or intentionally allow a
    /// larger full-search matrix.
    pub dense_budget: DenseElementBudget,
}

impl TCI2Options {
    pub(crate) fn validate(&self) -> Result<()> {
        validate_nonnegative_finite("tolerance", self.tolerance)?;
        validate_nonnegative_finite("tol_margin_global_search", self.tol_margin_global_search)?;
        validate_positive("max_iter", self.max_iter)?;
        validate_positive("ncheck_history", self.ncheck_history)?;
        if let Some(max_bond_dim) = self.max_bond_dim {
            validate_positive("max_bond_dim", max_bond_dim)?;
        }
        Ok(())
    }

    // Both optimizer and public sweep must give LU the same absolute threshold.
    // This follows TensorCrossInterpolation.jl's optimize!/updatepivots!
    // separation of the requested tolerance from LU's numerical relative floor.
    fn sweep_tolerance(&self, max_sample_value: f64) -> Result<(f64, f64)> {
        let normalization = if self.normalize_error && max_sample_value > 0.0 {
            max_sample_value
        } else {
            1.0
        };
        let abs_tol = self.tolerance * normalization;
        validate_nonnegative_finite("absolute sweep tolerance", abs_tol)?;
        Ok((normalization, abs_tol))
    }
}

impl Default for TCI2Options {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iter: 20,
            max_bond_dim: None,
            pivot_search: PivotSearchStrategy::Full,
            normalize_error: true,
            verbosity: 0,
            max_nglobal_pivot: 5,
            nsearch: 5,
            sweep_strategy: Sweep2Strategy::BackAndForth,
            ncheck_history: 3,
            strictly_nested: false,
            tol_margin_global_search: 10.0,
            seed: None,
            report_cleanup_error: true,
            dense_budget: DenseElementBudget::default(),
        }
    }
}

/// Reason why a TCI2 optimization stopped.
///
/// Only [`Self::Converged`] means that the complete history-based convergence
/// criterion was satisfied. Reaching a configured limit is reported separately
/// so adaptive callers can choose whether to accept or refine the result.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::{crossinterpolate2, TCI2Options, TCI2Termination};
///
/// let result = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
///     |_| 1.0,
///     None,
///     vec![2, 2],
///     vec![vec![0, 0]],
///     TCI2Options {
///         ncheck_history: 1,
///         nsearch: 0,
///         max_nglobal_pivot: 0,
///         ..TCI2Options::default()
///     },
/// ).unwrap();
/// assert_eq!(result.termination, TCI2Termination::Converged);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TCI2Termination {
    /// The recorded error (bond errors and residuals measured by the global
    /// search), global-pivot history, and rank stability all converged.
    ///
    /// Under [`PivotSearchStrategy::Full`] the bond errors are residual
    /// maxima over the sampled candidate rows and columns, not over the full
    /// tensor. Under [`PivotSearchStrategy::Rook`] they are the last rook
    /// pivots. Either way this variant is a sampled criterion and does not
    /// prove the tolerance on unsampled entries.
    Converged,
    /// The recent rank history reached the configured maximum bond dimension.
    MaxBondDimension,
    /// The iteration limit was exhausted before another stopping condition held.
    MaxIterations,
}

/// Result of a complete TCI2 optimization.
///
/// This groups the optimized state with its sweep histories and termination
/// reason. Use [`TCI2Termination`] rather than the last error alone when deciding
/// whether the optimization converged.
///
/// # Examples
///
/// ```
/// use tensor4all_simplett::AbstractTensorTrain;
/// use tensor4all_tensorci::{crossinterpolate2, TCI2Options, TCI2Termination};
///
/// let result = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
///     |idx| ((idx[0] + 1) * (idx[1] + 1)) as f64,
///     None,
///     vec![2, 2],
///     vec![vec![1, 1]],
///     TCI2Options {
///         ncheck_history: 1,
///         nsearch: 0,
///         max_nglobal_pivot: 0,
///         ..TCI2Options::default()
///     },
/// ).unwrap();
/// assert_eq!(result.termination, TCI2Termination::Converged);
/// let tt = result.tci.to_tensor_train().unwrap();
/// assert!((tt.evaluate(&[1, 0]).unwrap() - 2.0).abs() < 1.0e-12);
/// ```
#[derive(Debug, Clone)]
pub struct TCI2OptimizationResult<T: Scalar + TTScalar> {
    /// Optimized interpolation state after the final one-site cleanup sweep.
    pub tci: TensorCI2<T>,
    /// Bond dimension recorded after each half-sweep.
    pub ranks: Vec<usize>,
    /// Normalized or absolute error estimate recorded after each half-sweep.
    ///
    /// Each value is the larger of the maximum local bond error and the
    /// largest residual the global pivot search measured on the swept
    /// approximation. Both are sampled, so these are diagnostics, not bounds
    /// on the full-tensor error.
    ///
    /// The last entry is recorded before the final one-site cleanup sweep, so
    /// it describes the state the last two-site sweep produced, not
    /// necessarily [`Self::tci`]: the cleanup resets the index sets, and the
    /// error of the returned tensor can be smaller or larger than the last
    /// entry. [`Self::cleanup_error`] measures the returned tensor.
    pub errors: Vec<f64>,
    /// Reason why optimization stopped.
    pub termination: TCI2Termination,
    /// Error estimate of [`Self::tci`], measured after the final one-site
    /// cleanup sweep and reported in the same normalization as
    /// [`Self::errors`] (`None` when it was not measured).
    ///
    /// It answers the question [`Self::errors`] cannot: how large is the
    /// error of the tensor that is actually returned? `Some(error)` is the
    /// largest of the last entry of [`Self::errors`], the bond errors the
    /// cleanup sweep left on the returned state, and the largest residual one
    /// more [global pivot search](GlobalPivotFinder::find_global_pivots)
    /// measured on it, divided by the maximum sample value. A search samples
    /// `nsearch` walks and can miss a residual an earlier search found, so the
    /// field keeps the largest measurement of the run rather than the last
    /// sample. It is a sampled diagnostic, not a bound, and it can exceed the
    /// true error of the returned tensor when the cleanup improves it.
    ///
    /// It is `None` when [`TCI2Options::report_cleanup_error`] is `false`,
    /// because the measurement costs one extra global pivot search. A missing
    /// measurement is not a zero error.
    pub cleanup_error: Option<f64>,
}

#[derive(Clone, Copy)]
struct Sweep1SiteBondConfig {
    rel_tol: f64,
    abs_tol: f64,
    max_bond_dim: usize,
    update_tensors: bool,
}

struct PivotUpdateContext<'a, B> {
    batched_f: &'a Option<B>,
    left_orthogonal: bool,
    options: &'a TCI2Options,
    abs_tol: f64,
    extra_i_set: &'a [MultiIndex],
    extra_j_set: &'a [MultiIndex],
}

/// Strategy for finding new pivots during a two-site update.
///
/// Controls how much of the candidate matrix is evaluated when searching
/// for the next pivot at each bond.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::PivotSearchStrategy;
///
/// // Full is the default
/// let strategy = PivotSearchStrategy::default();
/// assert_eq!(strategy, PivotSearchStrategy::Full);
///
/// // Both variants can be compared
/// assert_ne!(PivotSearchStrategy::Full, PivotSearchStrategy::Rook);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PivotSearchStrategy {
    /// Evaluate the entire candidate matrix and pick the best pivot.
    ///
    /// Exact and certified: each pivot is the maximum of the remaining
    /// residual, and the bond error is the maximum residual left over the
    /// candidate matrix, an upper bound. Costs O(D_left * d * d * D_right)
    /// evaluations per bond, where d is the local dimension. This is the
    /// default and recommended for most problems; use it whenever a certified
    /// bound is required.
    #[default]
    Full,
    /// Heuristic lazy block-rook pivoting over partial matrix blocks.
    ///
    /// `Rook` is a fast, inexact option by design: the final interpolation
    /// error may exceed `tolerance` even when the run reports
    /// [`TCI2Termination::Converged`]. It is not certified, and no
    /// certification is planned, since that would cost the evaluation savings
    /// that are the reason to choose it. Use [`Full`](Self::Full) when the
    /// tolerance must hold.
    ///
    /// Each pivot is found by an O(d)-sized rook walk that alternates residual
    /// column and row maxima until they agree, so the full candidate matrix is
    /// never materialized. A rook pivot is the largest entry of its own
    /// residual row and column only.
    ///
    /// The stop is heuristic: when the current rook pivot is below tolerance,
    /// two more walks start from columns spread over the remaining block, and
    /// the bond update stops only if neither finds a pivot above tolerance.
    /// This catches a walk that stopped on one small local maximum, but it
    /// does **not** certify that the remaining residual is below tolerance.
    /// The bond error recorded in `pivot_errors` and the sweep `errors` is that last rook pivot, not an upper bound, and
    /// [`TCI2Termination::Converged`] under `Rook` is not a proof that the
    /// tolerance holds. Use [`Full`](Self::Full) when a certified bound is
    /// required.
    ///
    /// Exactly zero starting residual columns are skipped; an all-zero residual
    /// can require all remaining entries to be inspected, one column at a time.
    /// Error normalization uses the maximum sample value observed through lazy
    /// requests rather than a full-grid scan. The per-edge evaluator memoizes
    /// sampled entries, so this strategy is not a cache-memory cap: exhaustive
    /// zero certification can retain the complete candidate grid even though
    /// requests remain partial batches.
    Rook,
}

/// Direction of two-site sweeps.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::Sweep2Strategy;
///
/// // BackAndForth is the default
/// let strategy = Sweep2Strategy::default();
/// assert_eq!(strategy, Sweep2Strategy::BackAndForth);
///
/// // All three variants
/// let fwd = Sweep2Strategy::Forward;
/// let bwd = Sweep2Strategy::Backward;
/// assert_ne!(fwd, bwd);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sweep2Strategy {
    /// Sweep left-to-right only.
    Forward,
    /// Sweep right-to-left only.
    Backward,
    /// Alternate between forward and backward sweeps (default).
    ///
    /// This is the most robust choice: forward sweeps improve
    /// right-canonical form while backward sweeps improve left-canonical
    /// form, and alternating achieves better overall convergence.
    #[default]
    BackAndForth,
}

/// State object for the two-site Tensor Cross Interpolation algorithm.
///
/// Holds the current index sets (I, J), site tensors, and error statistics
/// produced by [`crossinterpolate2`]. After interpolation, call
/// [`to_tensor_train`](Self::to_tensor_train) to extract the resulting
/// [`SimpleTensorTrain`].
///
/// # Key methods
///
/// | Method | Purpose |
/// |---|---|
/// | [`rank`](Self::rank) | Maximum bond dimension |
/// | [`link_dims`](Self::link_dims) | Bond dimensions at each bond |
/// | [`to_tensor_train`](Self::to_tensor_train) | Extract the tensor train |
/// | [`max_bond_error`](Self::max_bond_error) | Largest bond error from last sweep |
/// | [`pivot_errors`](Self::pivot_errors) | Per-bond pivot errors from back-truncation |
///
/// You normally do not construct `TensorCI2` directly; use
/// [`crossinterpolate2`] instead.
#[derive(Debug, Clone)]

pub struct TensorCI2<T: Scalar + TTScalar> {
    /// Index sets I for each site
    i_set: Vec<Vec<MultiIndex>>,
    /// Index sets J for each site
    j_set: Vec<Vec<MultiIndex>>,
    /// Local dimensions
    local_dims: Vec<usize>,
    /// Site tensors (3-leg tensors)
    site_tensors: Vec<Tensor3<T>>,
    /// Pivot errors during back-truncation
    pivot_errors: Vec<f64>,
    /// Bond errors from 2-site sweep
    bond_errors: Vec<f64>,
    /// Maximum observed sample value found during function evaluation
    max_sample_value: f64,
    /// History of I-sets for non-strictly-nested mode
    i_set_history: Vec<Vec<Vec<MultiIndex>>>,
    /// History of J-sets for non-strictly-nested mode
    j_set_history: Vec<Vec<Vec<MultiIndex>>>,
}

/// Where this pipeline's matrix products and solves run.
///
/// `Global` keeps every compatibility route unchanged; `Session` runs the assembly on a session the caller has
/// already entered - a worker lane's session, for example - instead of opening one.
pub(crate) enum TciLinalg<'a, 'session> {
    Global,
    Session(&'a mut Session<'session>),
}

impl TciLinalg<'_, '_> {
    /// Factorize a dense pivot matrix, consuming its storage.
    fn luci_factors_owned<T>(
        &mut self,
        a: Matrix<T>,
        options: Option<RrLUOptions>,
    ) -> tensor4all_core::Result<MatrixLuciFactors<T>>
    where
        T: Scalar + MatrixLuciScalar,
    {
        match self {
            Self::Global => matrix_luci_factors_from_matrix_owned(a, options),
            Self::Session(session) => {
                matrix_luci_factors_from_matrix_owned_on_session(a, options, session)
            }
        }
    }

    /// Solve `a * x = b` for one site's interpolation.
    fn solve<T>(
        &mut self,
        a: &Matrix<T>,
        b: &Matrix<T>,
    ) -> std::result::Result<Matrix<T>, BackendLinalgError>
    where
        T: MatrixSolveScalar,
    {
        match self {
            Self::Global => solve_matrix(a, b),
            Self::Session(session) => {
                T::solve_matrix_in_impl(session.engine(), a, b).map_err(BackendLinalgError::from)
            }
        }
    }
}

impl<T> TensorCI2<T>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
{
    /// Create a new empty TensorCI2
    /// # Errors
    ///
    /// Returns [`TCIError::DimensionMismatch`] when `local_dims` has fewer than
    /// two entries, and [`TCIError::InvalidConfiguration`] when an entry is zero.
    ///
    pub fn new(local_dims: Vec<usize>) -> Result<Self> {
        if local_dims.len() < 2 {
            return Err(TCIError::DimensionMismatch {
                message: "local_dims should have at least 2 elements".to_string(),
            });
        }
        if let Some((site, _)) = local_dims.iter().enumerate().find(|&(_, &dim)| dim == 0) {
            return Err(TCIError::InvalidConfiguration {
                message: format!("local dimension at site {site} must be positive"),
            });
        }

        let n = local_dims.len();
        Ok(Self {
            i_set: (0..n).map(|_| Vec::new()).collect(),
            j_set: (0..n).map(|_| Vec::new()).collect(),
            local_dims: local_dims.clone(),
            site_tensors: local_dims
                .iter()
                .map(|&d| tensor3_zeros(0, d, 0))
                .collect::<std::result::Result<_, _>>()?,
            pivot_errors: Vec::new(),
            bond_errors: vec![0.0; n.saturating_sub(1)],
            max_sample_value: 0.0,
            i_set_history: Vec::new(),
            j_set_history: Vec::new(),
        })
    }

    pub(crate) fn from_parts_for_conversion(
        local_dims: Vec<usize>,
        i_set: Vec<Vec<MultiIndex>>,
        j_set: Vec<Vec<MultiIndex>>,
        site_tensors: Vec<Tensor3<T>>,
        pivot_errors: Vec<f64>,
        bond_errors: Vec<f64>,
        max_sample_value: f64,
    ) -> Result<Self> {
        if local_dims.len() < 2 {
            return Err(TCIError::DimensionMismatch {
                message: "local_dims should have at least 2 elements".to_string(),
            });
        }
        if let Some((site, _)) = local_dims.iter().enumerate().find(|&(_, &dim)| dim == 0) {
            return Err(TCIError::InvalidConfiguration {
                message: format!("local dimension at site {site} must be positive"),
            });
        }
        let n = local_dims.len();
        if i_set.len() != n || j_set.len() != n || site_tensors.len() != n {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "conversion parts should have length {n}; got I={}, J={}, tensors={}",
                    i_set.len(),
                    j_set.len(),
                    site_tensors.len()
                ),
            });
        }
        Ok(Self {
            i_set,
            j_set,
            local_dims,
            site_tensors,
            pivot_errors,
            bond_errors,
            max_sample_value,
            i_set_history: Vec::new(),
            j_set_history: Vec::new(),
        })
    }

    /// Construct a [`TensorCI2`] from an existing tensor train, consuming the train.
    ///
    /// # Arguments
    ///
    /// * `tt` -- Tensor train whose site tensors are consumed by the
    ///
    ///   resulting `TensorCI2`.
    /// * `options` -- One-site index extraction tolerance, rank cap, and
    ///
    ///   sweep count.
    ///
    /// # Returns
    ///
    /// A `TensorCI2` with site tensors and index sets extracted from `tt`.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError`] if the tensor train has fewer than two sites, if
    /// options are invalid, or if one-site LU index extraction fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain};
    /// use tensor4all_tensorci::{TensorCI2, TensorCI2FromTensorTrainOptions};
    ///
    /// let tt = SimpleTensorTrain::<f64>::constant(&[2, 3], 2.5);
    /// let tci = TensorCI2::from_tensor_train(
    ///     tt,
    ///     TensorCI2FromTensorTrainOptions::default(),
    /// )
    /// .unwrap();
    ///
    /// let roundtrip = tci.to_tensor_train().unwrap();
    /// assert!((roundtrip.evaluate(&[1, 2]).unwrap() - 2.5).abs() < 1e-12);
    /// assert_eq!(tci.link_dims(), vec![1]);
    /// ```
    pub fn from_tensor_train(
        tt: SimpleTensorTrain<T>,
        options: crate::conversion::TensorCI2FromTensorTrainOptions,
    ) -> Result<Self>
    where
        T: tensor4all_tensorbackend::BlasMul,
    {
        crate::conversion::tensorci2_from_tensor_train(tt, options)
    }

    /// Construct a [`TensorCI2`] from explicit pivot index sets.
    ///
    /// This constructor is the strict Rust boundary for index-set based
    /// conversion code. The index sets are represented as
    /// `Vec<Vec<MultiIndex>>`: one outer entry per site, and one multi-index
    /// per pivot key at that site.
    ///
    /// # Arguments
    ///
    /// * `local_dims` -- Number of values at each site. Every dimension must
    ///
    ///   be nonzero and at least two sites are required.
    /// * `i_set` -- Left index sets. `i_set[p]` contains prefixes of length
    ///
    ///   `p`, and `i_set[0]` must be `[[]]`.
    /// * `j_set` -- Right index sets. `j_set[p]` contains suffixes of length
    ///
    ///   `n - p - 1`, and `j_set[n - 1]` must be `[[]]`.
    /// * `f` -- Function used to populate site tensors from the explicit
    ///
    ///   pivot sets.
    ///
    /// # Returns
    ///
    /// A `TensorCI2` with validated index sets and freshly populated site
    /// tensors.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError`] if dimensions are invalid, index-set lengths do
    /// not match the number of sites, indices are out of range, boundary
    /// conventions are violated, adjacent bond ranks are inconsistent, all
    /// sampled values are zero, duplicate pivot keys are present, or the
    /// one-site interpolation solve fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_simplett::AbstractTensorTrain;
    /// use tensor4all_tensorci::TensorCI2;
    /// use tensor4all_core::MultiIndex;
    ///
    /// let f = |idx: &MultiIndex| (idx[0] + idx[1] + 1) as f64;
    /// let tci = TensorCI2::from_index_sets(
    ///     vec![4, 4],
    ///     vec![vec![vec![]], vec![vec![0], vec![1]]],
    ///     vec![vec![vec![0], vec![1]], vec![vec![]]],
    ///     &f,
    /// )
    /// .unwrap();
    ///
    /// let tt = tci.to_tensor_train().unwrap();
    /// assert!((tt.evaluate(&[2, 3]).unwrap() - 6.0).abs() < 1e-10);
    /// assert_eq!(tci.link_dims(), vec![2]);
    /// ```
    pub fn from_index_sets<F>(
        local_dims: Vec<usize>,
        i_set: Vec<Vec<MultiIndex>>,
        j_set: Vec<Vec<MultiIndex>>,
        f: &F,
    ) -> Result<Self>
    where
        F: Fn(&MultiIndex) -> T,
    {
        validate_explicit_index_sets(&local_dims, &i_set, &j_set)?;
        let max_sample_value = max_sample_over_index_sets(&local_dims, &i_set, &j_set, f);
        if max_sample_value == 0.0 {
            return Err(TCIError::InvalidPivot {
                message: "explicit TensorCI2 index sets only sample zero values".to_string(),
            });
        }

        let n = local_dims.len();
        let mut tci = Self {
            i_set,
            j_set,
            local_dims: local_dims.clone(),
            site_tensors: local_dims
                .iter()
                .map(|&d| tensor3_zeros(0, d, 0))
                .collect::<std::result::Result<_, _>>()?,
            pivot_errors: Vec::new(),
            bond_errors: vec![0.0; n - 1],
            max_sample_value,
            i_set_history: Vec::new(),
            j_set_history: Vec::new(),
        };
        tci.fill_site_tensors(f)?;
        Ok(tci)
    }

    /// Number of sites
    pub fn len(&self) -> usize {
        self.local_dims.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.local_dims.is_empty()
    }

    /// Get local dimensions
    pub fn local_dims(&self) -> &[usize] {
        &self.local_dims
    }

    /// Get current rank (maximum bond dimension)
    pub fn rank(&self) -> usize {
        if self.len() <= 1 {
            return if self.i_set.is_empty() || self.i_set[0].is_empty() {
                0
            } else {
                1
            };
        }
        self.i_set
            .iter()
            .skip(1)
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
    }

    /// Get bond dimensions
    pub fn link_dims(&self) -> Vec<usize> {
        if self.len() <= 1 {
            return Vec::new();
        }
        self.i_set.iter().skip(1).map(|s| s.len()).collect()
    }

    /// Get the maximum observed sample value seen so far
    pub fn max_sample_value(&self) -> f64 {
        self.max_sample_value
    }

    /// Get maximum bond error
    pub fn max_bond_error(&self) -> f64 {
        self.bond_errors.iter().cloned().fold(0.0, f64::max)
    }

    /// Get pivot errors from back-truncation
    pub fn pivot_errors(&self) -> &[f64] {
        &self.pivot_errors
    }

    /// Check if site tensors are available
    pub fn is_site_tensors_available(&self) -> bool {
        self.site_tensors
            .iter()
            .all(|t| t.left_dim() > 0 || t.right_dim() > 0)
    }

    /// Get site tensor at position p
    ///
    /// # Panics
    ///
    /// Panics when `p >= self.site_tensors.len()` (the number of sites).
    pub fn site_tensor(&self, p: usize) -> &Tensor3<T> {
        &self.site_tensors[p]
    }

    /// Convert to SimpleTensorTrain
    /// # Errors
    ///
    /// Returns [`TCIError::SimpleTensorTrain`] when the site tensors do not
    /// form a valid tensor train.
    ///
    pub fn to_tensor_train(&self) -> Result<SimpleTensorTrain<T>> {
        let tensors = self.site_tensors.clone();
        SimpleTensorTrain::new(tensors).map_err(TCIError::SimpleTensorTrain)
    }

    /// Add global pivots to the TCI
    /// # Errors
    ///
    /// Returns [`TCIError::DimensionMismatch`] when a pivot's length differs
    /// from the number of sites, and [`TCIError::IndexOutOfBounds`] when a
    /// pivot value is out of range for its site.
    ///
    pub fn add_global_pivots(&mut self, pivots: &[MultiIndex]) -> Result<()> {
        // Validate the complete batch before mutating any index set.
        for pivot in pivots {
            if pivot.len() != self.len() {
                return Err(TCIError::DimensionMismatch {
                    message: format!(
                        "Pivot length ({}) must match number of sites ({})",
                        pivot.len(),
                        self.len()
                    ),
                });
            }
            for (site, &value) in pivot.iter().enumerate() {
                if value >= self.local_dims[site] {
                    return Err(TCIError::IndexOutOfBounds {
                        message: format!(
                            "pivot value {value} is out of bounds at site {site} with dimension {}",
                            self.local_dims[site]
                        ),
                    });
                }
            }
        }

        for pivot in pivots {
            // Add to I and J sets
            for p in 0..self.len() {
                let i_indices: MultiIndex = pivot[0..p].to_vec();
                let j_indices: MultiIndex = pivot[p + 1..].to_vec();

                if !self.i_set[p].contains(&i_indices) {
                    self.i_set[p].push(i_indices);
                }
                if !self.j_set[p].contains(&j_indices) {
                    self.j_set[p].push(j_indices);
                }
            }
        }

        // Invalidate site tensors after adding pivots
        self.invalidate_site_tensors();

        Ok(())
    }

    /// Get I-set at site p
    pub fn i_set(&self, p: usize) -> &[MultiIndex] {
        &self.i_set[p]
    }

    /// Get J-set at site p
    pub fn j_set(&self, p: usize) -> &[MultiIndex] {
        &self.j_set[p]
    }

    /// Invalidate all site tensors
    pub fn invalidate_site_tensors(&mut self) {
        for p in 0..self.len() {
            self.site_tensors[p] =
                tensor3_zeros(0, self.local_dims[p], 0).unwrap_or_else(|error| {
                    invariant_violated(
                        "a zero-size site tensor allocates nothing and cannot fail",
                        error,
                    )
                });
        }
    }

    /// Flush pivot errors (reset to empty)
    pub fn flush_pivot_errors(&mut self) {
        self.pivot_errors.clear();
    }

    /// Two-site sweep on the compatibility routes.
    ///
    /// Same sweep as the session-taking form this entry delegates to; the factor assembly and the site solves
    /// run through the process-global routes.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for invalid tolerances, iteration/history limits, or an
    /// invalid optional bond dimension, [`TCIError::DenseBudget`] when a [`PivotSearchStrategy::Full`]
    /// candidate matrix exceeds [`TCI2Options::dense_budget`], and [`TCIError::InvalidOperation`],
    /// [`TCIError::MatrixCIError`], or [`TCIError::SimpleTensorTrain`] when a candidate matrix, site
    /// layout, factorization, or solve fails.
    pub fn sweep2site<F, B>(
        &mut self,
        f: &F,
        batched_f: &Option<B>,
        forward: bool,
        options: &TCI2Options,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        self.sweep2site_on_session(f, batched_f, forward, options, &mut TciLinalg::Global)
    }

    /// Perform one 2-site sweep.
    ///
    /// This is a public wrapper around the internal `update_pivots` logic,
    /// suitable for calling from C-API.
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for invalid tolerances,
    /// iteration/history limits, or an invalid optional bond dimension, and
    /// [`TCIError::InvalidOperation`], [`TCIError::MatrixCIError`], or
    /// [`TCIError::SimpleTensorTrain`] when a candidate matrix, site layout,
    /// factorization, or solve fails.
    ///
    fn sweep2site_on_session<F, B>(
        &mut self,
        f: &F,
        batched_f: &Option<B>,
        forward: bool,
        options: &TCI2Options,
        linalg: &mut TciLinalg<'_, '_>,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        options.validate()?;
        let (_, abs_tol) = options.sweep_tolerance(self.max_sample_value)?;
        let n = self.len();
        self.invalidate_site_tensors();
        self.flush_pivot_errors();

        let empty: Vec<MultiIndex> = Vec::new();
        if forward {
            for b in 0..n - 1 {
                update_pivots(
                    self,
                    b,
                    f,
                    PivotUpdateContext {
                        batched_f,
                        left_orthogonal: true,
                        options,
                        abs_tol,
                        extra_i_set: &empty,
                        extra_j_set: &empty,
                    },
                    linalg,
                )?;
            }
        } else {
            for b in (0..n - 1).rev() {
                update_pivots(
                    self,
                    b,
                    f,
                    PivotUpdateContext {
                        batched_f,
                        left_orthogonal: false,
                        options,
                        abs_tol,
                        extra_i_set: &empty,
                        extra_j_set: &empty,
                    },
                    linalg,
                )?;
            }
        }

        // Fill site tensors after sweep
        self.fill_site_tensors_on_session(f, linalg)?;
        Ok(())
    }

    /// Update pivot errors with element-wise max
    fn update_pivot_errors(&mut self, errors: &[f64]) {
        if self.pivot_errors.len() < errors.len() {
            self.pivot_errors.resize(errors.len(), 0.0);
        }
        for (i, &e) in errors.iter().enumerate() {
            self.pivot_errors[i] = self.pivot_errors[i].max(e);
        }
    }

    /// Evaluate function at all combinations of left indices × local index × right indices.
    ///
    /// Returns a 3D array of shape (len(i_indices), local_dim, len(j_indices)).
    fn fill_tensor<F>(
        &self,
        f: &F,
        i_indices: &[MultiIndex],
        j_indices: &[MultiIndex],
        local_dim: usize,
        site: usize,
    ) -> Result<Tensor3<T>>
    where
        F: Fn(&MultiIndex) -> T,
    {
        let ni = i_indices.len();
        let nj = j_indices.len();
        let mut tensor =
            tensor3_zeros(ni, local_dim, nj).map_err(|error| TCIError::InvalidOperation {
                message: format!("TensorCI2 site tensor construction failed: {error}"),
            })?;
        for (ii, i_multi) in i_indices.iter().enumerate() {
            for s in 0..local_dim {
                for (jj, j_multi) in j_indices.iter().enumerate() {
                    let mut full_idx = i_multi.clone();
                    full_idx.push(s);
                    full_idx.extend(j_multi.iter().cloned());
                    debug_assert_eq!(
                        full_idx.len(),
                        self.local_dims.len(),
                        "fill_tensor: full_idx length {} != n_sites {} at site {}",
                        full_idx.len(),
                        self.local_dims.len(),
                        site
                    );
                    let val = f(&full_idx);
                    tensor.set3(ii, s, jj, val);
                }
            }
        }
        Ok(tensor)
    }

    /// One-site sweep on the compatibility routes.
    ///
    /// Same sweep as the session-taking form this entry delegates to; the factor assembly and the site solves
    /// run through the process-global routes.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for negative or non-finite tolerances or a zero bond
    /// dimension, and [`TCIError::InvalidOperation`], [`TCIError::MatrixCIError`], or
    /// [`TCIError::SimpleTensorTrain`] when a candidate matrix, site layout, factorization, or solve fails.
    pub fn sweep1site<F>(
        &mut self,
        f: &F,
        forward: bool,
        rel_tol: f64,
        abs_tol: f64,
        max_bond_dim: usize,
        update_tensors: bool,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        self.sweep1site_on_session(
            f,
            forward,
            rel_tol,
            abs_tol,
            max_bond_dim,
            update_tensors,
            &mut TciLinalg::Global,
        )
    }

    /// Perform a 1-site sweep, updating I/J sets and optionally site tensors.
    ///
    /// This is used for cleanup after adding global pivots, and for computing
    /// canonical site tensors.
    ///
    /// Port of Julia's `sweep1site!` from `tensorci2.jl`.
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for negative or non-finite
    /// tolerances or a zero bond dimension, and [`TCIError::InvalidOperation`],
    /// [`TCIError::MatrixCIError`], or [`TCIError::SimpleTensorTrain`] when a
    /// candidate matrix, site layout, factorization, or solve fails.
    ///
    // INVARIANT: the parameter list is the sweep's boundary (evaluator, direction, tolerance pair, bond cap,
    // tensor-update flag) plus the optional execution route; grouping them would only add a layer.
    #[allow(clippy::too_many_arguments)]
    fn sweep1site_on_session<F>(
        &mut self,
        f: &F,
        forward: bool,
        rel_tol: f64,
        abs_tol: f64,
        max_bond_dim: usize,
        update_tensors: bool,
        linalg: &mut TciLinalg<'_, '_>,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        validate_nonnegative_finite("rel_tol", rel_tol)?;
        validate_nonnegative_finite("abs_tol", abs_tol)?;
        validate_positive("max_bond_dim", max_bond_dim)?;
        self.flush_pivot_errors();
        self.invalidate_site_tensors();

        let n = self.len();
        let bond_config = Sweep1SiteBondConfig {
            rel_tol,
            abs_tol,
            max_bond_dim,
            update_tensors,
        };

        if forward {
            for b in 0..n - 1 {
                self.sweep1site_at_bond(f, b, true, bond_config, linalg)?;
            }
        } else {
            for b in (1..n).rev() {
                self.sweep1site_at_bond(f, b, false, bond_config, linalg)?;
            }
        }

        // Update last tensor according to last index set
        if update_tensors {
            let last_idx = if forward { n - 1 } else { 0 };
            let tensor = self.fill_tensor(
                f,
                &self.i_set[last_idx].clone(),
                &self.j_set[last_idx].clone(),
                self.local_dims[last_idx],
                last_idx,
            )?;
            self.site_tensors[last_idx] = tensor;
        }

        Ok(())
    }

    /// Process one bond during 1-site sweep.
    fn sweep1site_at_bond<F>(
        &mut self,
        f: &F,
        b: usize,
        forward: bool,
        config: Sweep1SiteBondConfig,
        linalg: &mut TciLinalg<'_, '_>,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        // Build combined indices: for forward, Kronecker(I_b, local_b) × J_b
        //                         for backward, I_b × Kronecker(local_b, J_b)
        let (is, js) = if forward {
            (self.kronecker_i(b), self.j_set[b].clone())
        } else {
            (self.i_set[b].clone(), self.kronecker_j(b))
        };

        if is.is_empty() || js.is_empty() {
            return Ok(());
        }

        // Build Pi matrix by evaluating function at all (I, J) combinations
        let ni = is.len();
        let nj = js.len();
        let mut pi = Matrix::try_zeros(ni, nj).map_err(|error| TCIError::InvalidOperation {
            message: format!("two-site candidate matrix construction failed: {error}"),
        })?;
        let mut full_idx = Vec::new();
        for (i, i_multi) in is.iter().enumerate() {
            for (j, j_multi) in js.iter().enumerate() {
                full_idx.clear();
                full_idx.extend_from_slice(i_multi);
                full_idx.extend_from_slice(j_multi);
                let val = f(&full_idx);
                pi[[i, j]] = val;
                let abs_val = val.abs_val_from_sq(Scalar::abs_sq(val));
                if abs_val > self.max_sample_value {
                    self.max_sample_value = abs_val;
                }
            }
        }

        // LU-based cross interpolation
        let lu_options = RrLUOptions {
            max_bond_dim: config.max_bond_dim,
            rel_tol: config.rel_tol,
            abs_tol: config.abs_tol,
            left_orthogonal: forward,
        };
        let factors = linalg.luci_factors_owned(pi, Some(lu_options))?;

        // The LU can select zero pivots when the submatrix is numerically
        // zero (e.g. the function underflows in a subdomain). Keep at least
        // one index so the I/J sets never empty out and the tensor train
        // stays valid (rank-1 zero core).
        let row_indices = non_empty_or_first(&factors.row_indices);
        let col_indices = non_empty_or_first(&factors.col_indices);

        // Update I/J sets
        if forward {
            self.i_set[b + 1] = row_indices.iter().map(|&i| is[i].clone()).collect();
            self.j_set[b] = col_indices.iter().map(|&j| js[j].clone()).collect();
        } else {
            self.i_set[b] = row_indices.iter().map(|&i| is[i].clone()).collect();
            self.j_set[b - 1] = col_indices.iter().map(|&j| js[j].clone()).collect();
        }

        // Update site tensor
        if config.update_tensors {
            let mat = if forward {
                factors.left.clone()
            } else {
                factors.right.clone()
            };
            let local_dim = self.local_dims[b];
            if forward {
                let left_dim = if b == 0 { 1 } else { self.i_set[b].len() };
                let right_dim = factors.rank.max(1);
                let mut tensor = tensor3_zeros(left_dim, local_dim, right_dim)?;
                for l in 0..left_dim {
                    for s in 0..local_dim {
                        for r in 0..right_dim {
                            let row = l
                                .checked_mul(local_dim)
                                .and_then(|row| row.checked_add(s))
                                .ok_or_else(|| TCIError::InvalidOperation {
                                    message: "TensorCI2 site row offset overflowed usize"
                                        .to_string(),
                                })?;
                            if row < mat.nrows() && r < mat.ncols() {
                                tensor.set3(l, s, r, mat[[row, r]]);
                            }
                        }
                    }
                }
                self.site_tensors[b] = tensor;
            } else {
                let left_dim = factors.rank.max(1);
                let right_dim = if b == self.len() - 1 {
                    1
                } else {
                    self.j_set[b].len()
                };
                let mut tensor = tensor3_zeros(left_dim, local_dim, right_dim)?;
                for l in 0..left_dim {
                    for s in 0..local_dim {
                        for r in 0..right_dim {
                            let col = s
                                .checked_mul(right_dim)
                                .and_then(|col| col.checked_add(r))
                                .ok_or_else(|| TCIError::InvalidOperation {
                                    message: "TensorCI2 site column offset overflowed usize"
                                        .to_string(),
                                })?;
                            if l < mat.nrows() && col < mat.ncols() {
                                tensor.set3(l, s, r, mat[[l, col]]);
                            }
                        }
                    }
                }
                self.site_tensors[b] = tensor;
            }
        }

        // Update errors
        let errors = &factors.pivot_errors;
        if !errors.is_empty() {
            let bond_idx = if forward { b } else { b - 1 };
            self.bond_errors[bond_idx] = *errors.last().unwrap_or(&0.0);
        }
        self.update_pivot_errors(errors);

        Ok(())
    }

    /// Fill this state's site tensors on the compatibility routes.
    ///
    /// Same one-site LU decomposition per bond as the session-taking form this entry delegates to; the factor
    /// solves run through the process-global routes.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidOperation`] when a candidate or pivot matrix
    /// cannot be built, a site-layout offset overflows, or the one-site solve
    /// fails, and [`TCIError::SimpleTensorTrain`] when a site core cannot be
    /// constructed.
    pub fn fill_site_tensors<F>(&mut self, f: &F) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        self.fill_site_tensors_on_session(f, &mut TciLinalg::Global)
    }

    /// Fill all site tensors using 1-site LU decomposition at each bond.
    ///
    /// For each site b (except the last), computes the Pi matrix
    /// (Kronecker(I_b, d_b) × J_b) and the pivot matrix P (I_{b+1} × J_b),
    /// then solves P^T \ Pi^T to get the site tensor T_b = Pi * P^{-1}.
    /// The last site tensor is set by direct evaluation.
    ///
    /// Port of Julia's `fillsitetensors!` / `setsitetensor!`.
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidOperation`] when a candidate or pivot matrix
    /// cannot be built, a site-layout offset overflows, or the one-site solve
    /// fails, and [`TCIError::SimpleTensorTrain`] when a site core cannot be
    /// constructed.
    ///
    fn fill_site_tensors_on_session<F>(
        &mut self,
        f: &F,
        linalg: &mut TciLinalg<'_, '_>,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        let n = self.len();
        for b in 0..n {
            let i_kron = self.kronecker_i(b);
            let j_set_b = self.j_set[b].clone();

            if i_kron.is_empty() || j_set_b.is_empty() {
                // The pivot sets at this site are empty (a numerically zero
                // subdomain, or a hand-built state). Emit a zero core with a
                // unit bond instead of skipping: a skipped site leaves a
                // stale or zero-sized tensor behind and `to_tensor_train`
                // fails with an opaque shape error.
                let left_dim = if b == 0 {
                    1
                } else {
                    self.i_set[b].len().max(1)
                };
                let right_dim = if b == n - 1 {
                    1
                } else {
                    self.i_set[b + 1].len().max(1)
                };
                self.site_tensors[b] = tensor3_zeros(left_dim, self.local_dims[b], right_dim)?;
                continue;
            }

            // Pi1: evaluate f at (Kronecker(I_b, d_b), J_b)
            let ni = i_kron.len();
            let nj = j_set_b.len();
            let mut pi1 =
                Matrix::try_zeros(ni, nj).map_err(|error| TCIError::InvalidOperation {
                    message: format!("one-site candidate matrix construction failed: {error}"),
                })?;
            let mut full_idx = Vec::new();
            for (i, i_multi) in i_kron.iter().enumerate() {
                for (j, j_multi) in j_set_b.iter().enumerate() {
                    full_idx.clear();
                    full_idx.extend_from_slice(i_multi);
                    full_idx.extend_from_slice(j_multi);
                    pi1[[i, j]] = f(&full_idx);
                }
            }

            if b == n - 1 {
                // Last site: store Pi1 directly
                let left_dim = if b == 0 { 1 } else { self.i_set[b].len() };
                let site_dim = self.local_dims[b];
                let right_dim = 1; // last site
                let mut tensor = tensor3_zeros(left_dim, site_dim, right_dim)?;
                for l in 0..left_dim {
                    for s in 0..site_dim {
                        let row = l
                            .checked_mul(site_dim)
                            .and_then(|row| row.checked_add(s))
                            .ok_or_else(|| TCIError::InvalidOperation {
                                message: "TensorCI2 site row offset overflowed usize".to_string(),
                            })?;
                        if row < ni {
                            tensor.set3(l, s, 0, pi1[[row, 0]]);
                        }
                    }
                }
                self.site_tensors[b] = tensor;
            } else {
                // Non-last site: solve P^T \ Pi1^T to get Tmat = Pi1 * P^{-1}
                // P = pivot matrix (I_{b+1} × J_b)
                let i_set_bp1 = self.i_set[b + 1].clone();
                let np = i_set_bp1.len();

                let mut p_mat =
                    Matrix::try_zeros(np, nj).map_err(|error| TCIError::InvalidOperation {
                        message: format!("one-site pivot matrix construction failed: {error}"),
                    })?;
                let mut full_idx = Vec::new();
                for (i, i_multi) in i_set_bp1.iter().enumerate() {
                    for (j, j_multi) in j_set_b.iter().enumerate() {
                        full_idx.clear();
                        full_idx.extend_from_slice(i_multi);
                        full_idx.extend_from_slice(j_multi);
                        p_mat[[i, j]] = f(&full_idx);
                    }
                }

                let left_dim = if b == 0 { 1 } else { self.i_set[b].len() };
                let site_dim = self.local_dims[b];
                let right_dim = np; // = |I_{b+1}|

                // An exactly zero pivot matrix cannot be solved; emit a zero
                // core with the same bond shape. Small nonzero values must
                // still be interpolated, regardless of their absolute scale.
                if (0..np).all(|i| (0..nj).all(|j| p_mat[[i, j]].is_zero())) {
                    self.site_tensors[b] = tensor3_zeros(left_dim, site_dim, right_dim)?;
                    continue;
                }

                // Solve P^T * X_t = Pi1^T through the configured tensor backend.
                let p_t = transpose(&p_mat);
                let pi1_t = transpose(&pi1);
                let x_t = linalg
                    .solve(&p_t, &pi1_t)
                    .map_err(|err| TCIError::InvalidOperation {
                        message: format!("one-site interpolation solve failed: {err}"),
                    })?;

                // X = X_t^T → shape (ni, np) = (|I_b|*d_b, |I_{b+1}|)
                let mut tensor = tensor3_zeros(left_dim, site_dim, right_dim)?;
                for l in 0..left_dim {
                    for s in 0..site_dim {
                        for r in 0..right_dim {
                            let row = l
                                .checked_mul(site_dim)
                                .and_then(|row| row.checked_add(s))
                                .ok_or_else(|| TCIError::InvalidOperation {
                                    message: "TensorCI2 site row offset overflowed usize"
                                        .to_string(),
                                })?;
                            tensor.set3(l, s, r, x_t[[r, row]]);
                        }
                    }
                }
                self.site_tensors[b] = tensor;
            }
        }
        Ok(())
    }

    /// Canonicalize this state on the compatibility routes.
    ///
    /// Same three one-site sweeps as the session-taking form this entry delegates to; the factor assembly runs
    /// through the process-global routes.
    ///
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for negative or non-finite tolerances or a zero bond
    /// dimension, and [`TCIError::InvalidOperation`], [`TCIError::MatrixCIError`], or
    /// [`TCIError::SimpleTensorTrain`] when a canonicalization sweep fails.
    pub fn make_canonical<F>(
        &mut self,
        f: &F,
        rel_tol: f64,
        abs_tol: f64,
        max_bond_dim: usize,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        self.make_canonical_on_session(f, rel_tol, abs_tol, max_bond_dim, &mut TciLinalg::Global)
    }

    /// Make the TCI canonical by performing 3 one-site sweeps.
    ///
    /// 1. Forward sweep (exact, no truncation)
    /// 2. Backward sweep (with truncation)
    /// 3. Forward sweep (with truncation + update tensors)
    ///
    /// Port of Julia's `makecanonical!`.
    /// # Errors
    ///
    /// Returns [`TCIError::InvalidConfiguration`] for negative or non-finite
    /// tolerances or a zero bond dimension, and [`TCIError::InvalidOperation`],
    /// [`TCIError::MatrixCIError`], or [`TCIError::SimpleTensorTrain`] when a
    /// canonicalization sweep fails.
    ///
    fn make_canonical_on_session<F>(
        &mut self,
        f: &F,
        rel_tol: f64,
        abs_tol: f64,
        max_bond_dim: usize,
        linalg: &mut TciLinalg<'_, '_>,
    ) -> Result<()>
    where
        F: Fn(&MultiIndex) -> T,
    {
        validate_nonnegative_finite("rel_tol", rel_tol)?;
        validate_nonnegative_finite("abs_tol", abs_tol)?;
        validate_positive("max_bond_dim", max_bond_dim)?;
        // First half-sweep: exact, no truncation
        self.sweep1site_on_session(f, true, 0.0, 0.0, usize::MAX, false, linalg)?;
        // Second half-sweep: backward with truncation
        self.sweep1site_on_session(f, false, rel_tol, abs_tol, max_bond_dim, false, linalg)?;
        // Third half-sweep: forward with truncation and tensor updates
        self.sweep1site_on_session(f, true, rel_tol, abs_tol, max_bond_dim, true, linalg)?;
        Ok(())
    }

    /// Expand indices by Kronecker product with local dimension
    fn kronecker_i(&self, p: usize) -> Vec<MultiIndex> {
        let mut result = Vec::new();
        for i_multi in &self.i_set[p] {
            for local_idx in 0..self.local_dims[p] {
                let mut new_idx = i_multi.clone();
                new_idx.push(local_idx);
                result.push(new_idx);
            }
        }
        result
    }

    fn kronecker_j(&self, p: usize) -> Vec<MultiIndex> {
        let mut result = Vec::new();
        for local_idx in 0..self.local_dims[p] {
            for j_multi in &self.j_set[p] {
                let mut new_idx = vec![local_idx];
                new_idx.extend(j_multi.iter().cloned());
                result.push(new_idx);
            }
        }
        result
    }
}

fn validate_explicit_index_sets(
    local_dims: &[usize],
    i_set: &[Vec<MultiIndex>],
    j_set: &[Vec<MultiIndex>],
) -> Result<()> {
    if local_dims.len() < 2 {
        return Err(TCIError::DimensionMismatch {
            message: "local_dims should have at least 2 elements".to_string(),
        });
    }
    if let Some((site, _)) = local_dims.iter().enumerate().find(|&(_, &dim)| dim == 0) {
        return Err(TCIError::DimensionMismatch {
            message: format!("local_dims[{site}] must be nonzero"),
        });
    }
    let n = local_dims.len();
    if i_set.len() != n || j_set.len() != n {
        return Err(TCIError::DimensionMismatch {
            message: format!(
                "I/J set length must match number of sites {n}; got I={}, J={}",
                i_set.len(),
                j_set.len()
            ),
        });
    }
    if i_set[0] != [Vec::<usize>::new()] {
        return Err(TCIError::DimensionMismatch {
            message: "I set at site 0 must be exactly [[]]".to_string(),
        });
    }
    if j_set[n - 1] != [Vec::<usize>::new()] {
        return Err(TCIError::DimensionMismatch {
            message: "J set at the last site must be exactly [[]]".to_string(),
        });
    }

    for site in 0..n {
        if i_set[site].is_empty() || j_set[site].is_empty() {
            return Err(TCIError::DimensionMismatch {
                message: format!("I/J set at site {site} must be nonempty"),
            });
        }
        validate_left_index_set(local_dims, site, &i_set[site])?;
        validate_right_index_set(local_dims, site, &j_set[site])?;
        validate_unique_index_set("I", site, &i_set[site])?;
        validate_unique_index_set("J", site, &j_set[site])?;
    }

    for bond in 0..n - 1 {
        if i_set[bond + 1].len() != j_set[bond].len() {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "I/J set rank mismatch at bond {bond}: I[{}] has {}, J[{bond}] has {}",
                    bond + 1,
                    i_set[bond + 1].len(),
                    j_set[bond].len()
                ),
            });
        }
    }
    Ok(())
}

fn validate_unique_index_set(name: &str, site: usize, values: &[MultiIndex]) -> Result<()> {
    let mut seen = HashSet::with_capacity(values.len());
    for value in values {
        if !seen.insert(value.as_slice()) {
            return Err(TCIError::DimensionMismatch {
                message: format!("{name}[{site}] contains duplicate index {value:?}"),
            });
        }
    }
    Ok(())
}

fn validate_left_index_set(local_dims: &[usize], site: usize, values: &[MultiIndex]) -> Result<()> {
    for value in values {
        if value.len() != site {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "I[{site}] contains index {value:?} with length {}, expected {site}",
                    value.len()
                ),
            });
        }
        for (axis, &index) in value.iter().enumerate() {
            let dim = local_dims[axis];
            if index >= dim {
                return Err(TCIError::IndexOutOfBounds {
                    message: format!(
                        "I[{site}] contains coordinate {index} at axis {axis}, outside 0..{dim}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_right_index_set(
    local_dims: &[usize],
    site: usize,
    values: &[MultiIndex],
) -> Result<()> {
    let expected_len = local_dims.len() - site - 1;
    for value in values {
        if value.len() != expected_len {
            return Err(TCIError::DimensionMismatch {
                message: format!(
                    "J[{site}] contains index {value:?} with length {}, expected {expected_len}",
                    value.len()
                ),
            });
        }
        for (offset, &index) in value.iter().enumerate() {
            let axis = site + 1 + offset;
            let dim = local_dims[axis];
            if index >= dim {
                return Err(TCIError::IndexOutOfBounds {
                    message: format!(
                        "J[{site}] contains coordinate {index} at axis {axis}, outside 0..{dim}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn max_sample_over_index_sets<T, F>(
    local_dims: &[usize],
    i_set: &[Vec<MultiIndex>],
    j_set: &[Vec<MultiIndex>],
    f: &F,
) -> f64
where
    T: Scalar + TTScalar,
    F: Fn(&MultiIndex) -> T,
{
    let mut max_sample = 0.0_f64;
    for site in 0..local_dims.len() {
        for i_multi in &i_set[site] {
            for local in 0..local_dims[site] {
                for j_multi in &j_set[site] {
                    let mut full_idx = i_multi.clone();
                    full_idx.push(local);
                    full_idx.extend(j_multi.iter().copied());
                    let value = f(&full_idx);
                    max_sample = max_sample.max(value.abs_val_from_sq(Scalar::abs_sq(value)));
                }
            }
        }
    }
    max_sample
}

/// Fraction of the tolerance used as the LU truncation threshold of the local
/// two-site updates and the final one-site sweep.
///
/// This must stay strictly below 1. The global search and the stop test judge
/// a residual against `tolerance`; if the LU truncated at the same value, a
/// direction accepted as a global pivot (residual just above `tolerance`)
/// would be cut again by the next LU, and the run would discard and re-acquire
/// it forever. That alternation ends in `MaxIterations`, or in a `Converged`
/// verdict whose sampled error is below `tolerance` while the true error is
/// above it (#1482). Do not "simplify" this back to `tolerance`.
const LOCAL_TOLERANCE_FRACTION: f64 = 0.5;

/// Check convergence based on history of ranks, errors, and global pivots.
///
/// Port of Julia's `convergencecriterion`.
fn convergence_criterion(
    ranks: &[usize],
    errors: &[f64],
    nglobal_pivots: &[usize],
    tolerance: f64,
    max_bond_dim: usize,
    ncheck_history: usize,
) -> Option<TCI2Termination> {
    if errors.len() < ncheck_history {
        return None;
    }

    let n = errors.len();
    let last_errors = &errors[n - ncheck_history..];
    let last_ranks = &ranks[n - ncheck_history..];
    let last_ngp = &nglobal_pivots[n - ncheck_history..];

    let errors_converged = last_errors.iter().all(|&e| e < tolerance);
    let no_global_pivots = last_ngp.iter().all(|&n| n == 0);
    let rank_stable =
        last_ranks.iter().min().copied().unwrap_or(0) == last_ranks.last().copied().unwrap_or(0);
    let at_max_bond = last_ranks.iter().all(|&r| r >= max_bond_dim);

    if at_max_bond {
        Some(TCI2Termination::MaxBondDimension)
    } else if errors_converged && no_global_pivots && rank_stable {
        Some(TCI2Termination::Converged)
    } else {
        None
    }
}

/// Approximate a function as a tensor train using the TCI2 algorithm.
///
/// This is the main entry point for tensor cross interpolation. It
/// performs alternating two-site sweeps with global pivot search until
/// convergence, then cleans up with a final one-site sweep.
///
/// # Arguments
///
/// * `f` -- Function to interpolate. Takes a multi-index `&Vec<usize>` where
///
///   each element is in `0..local_dims[i]` (0-indexed) and returns a scalar.
/// * `batched_f` -- Optional batch evaluation function for efficiency.
///
///   Takes `&[Vec<usize>]` and returns `Vec<T>`. Pass `None` to use
///   element-wise evaluation only. When supplied, it also receives the global
///   pivot search's batches, as defined on
///   [`GlobalPivotFinder::find_global_pivots_batched`]. It must return `f`'s
///   values bit for bit for the results to be identical, and the caller may
///   evaluate batches on any number of threads. This changes how the target
///   is called, not how fast the search is; through
///   [`crossinterpolate2_matrix`], the `MatrixSamplingStats` counters
///   `source_points`, `entry_requests` and `cache_hits` may differ from the
///   point path only when the cache is at its byte limit.
/// * `local_dims` -- Number of values each index can take. Must have at
///
///   least 2 elements (TCI requires at least 2 sites).
/// * `initial_pivots` -- Starting multi-indices for the algorithm. At least
///
///   one pivot must have a non-zero function value. Choose pivots where
///   `|f|` is large for best convergence. If empty, defaults to the
///   all-zeros index.
/// * `options` -- Algorithm configuration; see [`TCI2Options`].
///
/// # Returns
///
/// A [`TCI2OptimizationResult`] containing the interpolation state, sweep
/// histories, and the reason optimization stopped. Check
/// [`TCI2OptimizationResult::termination`] rather than inferring convergence
/// from the final error alone.
///
/// # Errors
///
/// Returns [`TCIError::InvalidConfiguration`] for invalid algorithm options,
/// [`TCIError::DimensionMismatch`] if `local_dims` has fewer than 2 elements,
/// [`TCIError::InvalidPivot`] if all initial pivots evaluate to zero, or
/// [`TCIError::DenseBudget`] when a [`PivotSearchStrategy::Full`] candidate
/// matrix exceeds [`TCI2Options::dense_budget`].
///
/// # Examples
///
/// Basic usage: interpolate `f(i, j) = i + j + 1` on a 4x4 grid.
///
/// ```
/// use tensor4all_tensorci::{crossinterpolate2, TCI2Options};
/// use tensor4all_simplett::AbstractTensorTrain;
///
/// let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
/// let local_dims = vec![4, 4];
/// let initial_pivots = vec![vec![3, 3]]; // pick where |f| is large
///
/// let result = crossinterpolate2::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>>(
///     f,
///     None,
///     local_dims,
///     initial_pivots,
///     TCI2Options {
///         tolerance: 1e-10,
///         seed: Some(42),
///         ..TCI2Options::default()
///     },
/// )
/// .unwrap();
///
/// // Verify convergence
/// assert_eq!(result.termination, tensor4all_tensorci::TCI2Termination::Converged);
///
/// // Evaluate through the tensor train
/// let tt = result.tci.to_tensor_train().unwrap();
/// let val = tt.evaluate(&[2, 3]).unwrap();
/// assert!((val - 6.0).abs() < 1e-10); // f(2,3) = 2+3+1 = 6
///
/// // Bond dimensions are available
/// assert!(!tt.link_dims().is_empty());
/// ```
pub fn crossinterpolate2<T, F, B>(
    f: F,
    batched_f: Option<B>,
    local_dims: Vec<usize>,
    initial_pivots: Vec<MultiIndex>,
    options: TCI2Options,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
{
    // The seeded high-level path uses an explicitly named RNG and delegates to
    // the caller-owned-stream entry point.
    let mut rng = seeded_rng(options.seed);
    crossinterpolate2_with_rng(f, batched_f, local_dims, initial_pivots, options, &mut rng)
}

/// Interpolate on a caller-owned random stream.
///
/// Same as [`crossinterpolate2`], but consumes `rng` directly for the global
/// pivot search instead of deriving a seed for a hidden generator. Use this
/// when the caller needs to control or reproduce the pivot trajectory, for
/// example by passing a `ChaCha8Rng` with a fixed seed.
///
/// # Batch callback
///
/// When `batched_f` is supplied, it also receives the global pivot search's
/// batches, as defined on [`GlobalPivotFinder::find_global_pivots_batched`].
/// For identical results it must return `f`'s values bit for bit, in input
/// order; the caller may evaluate each batch on any number of threads. When a
/// search step meets a non-finite residual, the callback has already received
/// that whole step; the error is the same as without a batch callback. This
/// changes how the target is called, not how fast the search is. Through
/// [`crossinterpolate2_matrix`], the counters `source_points`,
/// `entry_requests` and `cache_hits` of [`MatrixSamplingStats`] may differ
/// from the point path only when the cache is at its byte limit.
///
/// # Errors
/// Returns [`TCIError::InvalidConfiguration`] for invalid algorithm options,
/// [`TCIError::DimensionMismatch`] if `local_dims` has fewer than 2 elements,
/// [`TCIError::InvalidPivot`] if all initial pivots evaluate to zero, or
/// [`TCIError::DenseBudget`] when a [`PivotSearchStrategy::Full`] candidate
/// matrix exceeds [`TCI2Options::dense_budget`].
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_tensorci::{crossinterpolate2_with_rng, TCI2Options};
///
/// let f = |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64;
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// let result = crossinterpolate2_with_rng::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>, _>(
///     f,
///     None,
///     vec![4, 4],
///     vec![vec![0, 0]],
///     TCI2Options { max_iter: 2, ..TCI2Options::default() },
///     &mut rng,
/// )
/// .unwrap();
/// assert!(!result.ranks.is_empty());
/// ```
pub fn crossinterpolate2_with_rng<T, F, B, R>(
    f: F,
    batched_f: Option<B>,
    local_dims: Vec<usize>,
    initial_pivots: Vec<MultiIndex>,
    options: TCI2Options,
    rng: &mut R,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    R: rand::Rng + ?Sized,
{
    crossinterpolate2_with_rng_linalg(
        f,
        batched_f,
        local_dims,
        initial_pivots,
        options,
        rng,
        &mut TciLinalg::Global,
    )
}

/// Cross interpolate on a session the caller has already entered.
///
/// The session-taking counterpart of [`crossinterpolate2_with_rng`]: the same algorithm, options and stopping
/// rule, but every dense pivot factorization and every site solve runs on `session` instead of the process-global
/// routes. This is the entry a worker owns: the phase that owns the worker enters the session, so this function
/// neither enters one itself nor consults another backend.
///
/// The lazy-block pivot path (`matrix_luci_factors_from_blocks`) still uses the compatibility route; a caller
/// that must keep it off the global session can avoid it, or wait for its session-taking form.
///
/// # Batch callback
///
/// When `batched_f` is supplied, it also receives the global pivot search's
/// batches, as defined on [`GlobalPivotFinder::find_global_pivots_batched`].
/// For identical results it must return `f`'s values bit for bit, in input
/// order; the caller may evaluate each batch on any number of threads. When a
/// search step meets a non-finite residual, the callback has already received
/// that whole step; the error is the same as without a batch callback. This
/// changes how the target is called, not how fast the search is. Through
/// [`crossinterpolate2_matrix`], the counters `source_points`,
/// `entry_requests` and `cache_hits` of [`MatrixSamplingStats`] may differ
/// from the point path only when the cache is at its byte limit.
///
/// # Errors
///
/// Returns [`TCIError::InvalidConfiguration`] for invalid tolerances, history limits or search parameters,
/// [`TCIError::DimensionMismatch`] for fewer than two local dimensions or a malformed candidate array,
/// [`TCIError::InvalidPivot`] when the initial pivots all evaluate to zero, and an operation error when the
/// supplied session rejects an operation, a factor solve fails, a sweep fails, or the finder's search fails.
pub fn crossinterpolate2_with_rng_on_session<T, F, B, R>(
    f: F,
    batched_f: Option<B>,
    local_dims: Vec<usize>,
    initial_pivots: Vec<MultiIndex>,
    options: TCI2Options,
    rng: &mut R,
    session: &mut Session<'_>,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    R: rand::Rng + ?Sized,
{
    crossinterpolate2_with_rng_linalg(
        f,
        batched_f,
        local_dims,
        initial_pivots,
        options,
        rng,
        &mut TciLinalg::Session(session),
    )
}

fn crossinterpolate2_with_rng_linalg<T, F, B, R>(
    f: F,
    batched_f: Option<B>,
    local_dims: Vec<usize>,
    initial_pivots: Vec<MultiIndex>,
    options: TCI2Options,
    rng: &mut R,
    linalg: &mut TciLinalg<'_, '_>,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    R: rand::Rng + ?Sized,
{
    let finder = DefaultGlobalPivotFinder::new(
        options.nsearch,
        options.max_nglobal_pivot,
        options.tol_margin_global_search,
    );
    crossinterpolate2_with_finder_linalg(
        f,
        batched_f,
        local_dims,
        initial_pivots,
        options,
        finder,
        rng,
        linalg,
    )
}

/// [`crossinterpolate2_with_rng_linalg`] with the global pivot finder supplied.
#[allow(clippy::too_many_arguments)]
fn crossinterpolate2_with_finder_linalg<T, F, B, G, R>(
    f: F,
    batched_f: Option<B>,
    local_dims: Vec<usize>,
    initial_pivots: Vec<MultiIndex>,
    options: TCI2Options,
    finder: G,
    rng: &mut R,
    linalg: &mut TciLinalg<'_, '_>,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    G: GlobalPivotFinder,
    R: rand::Rng + ?Sized,
{
    options.validate()?;
    if local_dims.len() < 2 {
        return Err(TCIError::DimensionMismatch {
            message: "local_dims should have at least 2 elements".to_string(),
        });
    }

    let pivots = if initial_pivots.is_empty() {
        vec![vec![0; local_dims.len()]]
    } else {
        initial_pivots
    };

    let mut tci = TensorCI2::new(local_dims)?;
    tci.add_global_pivots(&pivots)?;

    // Initialize max_sample_value
    for pivot in &pivots {
        let value = f(pivot);
        let abs_val = value.abs_val_from_sq(Scalar::abs_sq(value));
        if abs_val > tci.max_sample_value {
            tci.max_sample_value = abs_val;
        }
    }

    if tci.max_sample_value == 0.0 {
        return Err(TCIError::InvalidPivot {
            message: "Initial pivots have zero function values".to_string(),
        });
    }

    optimize_with_finder_with_rng_on_session(tci, f, batched_f, options, finder, rng, linalg)
}

/// Builds the explicitly named RNG for the seeded production paths.
pub(crate) fn seeded_rng(seed: Option<u64>) -> rand_chacha::ChaCha8Rng {
    match seed {
        Some(seed) => rand_chacha::ChaCha8Rng::seed_from_u64(seed),
        None => rand_chacha::ChaCha8Rng::from_os_rng(),
    }
}

/// Optimize with a default finder and a caller-owned random stream.
///
/// The compatibility entry: every factor assembly and solve runs through the process-global routes.
///
/// # Batch callback
///
/// When `batched_f` is supplied, it also receives the global pivot search's
/// batches, as defined on [`GlobalPivotFinder::find_global_pivots_batched`].
/// For identical results it must return `f`'s values bit for bit, in input
/// order; the caller may evaluate each batch on any number of threads. When a
/// search step meets a non-finite residual, the callback has already received
/// that whole step; the error is the same as without a batch callback. This
/// changes how the target is called, not how fast the search is. Through
/// [`crossinterpolate2_matrix`], the counters `source_points`,
/// `entry_requests` and `cache_hits` of [`MatrixSamplingStats`] may differ
/// from the point path only when the cache is at its byte limit.
///
/// # Errors
///
/// Returns [`TCIError::InvalidConfiguration`] for invalid tolerances, history limits or search parameters,
/// [`TCIError::InvalidPivot`] when the initial pivots all evaluate to zero, [`TCIError::DimensionMismatch`] for
/// a malformed grid or candidate array, and an operation error when a sweep, a pivot update or the finder's
/// search fails.
pub fn optimize_with_finder_with_rng<T, F, B, G, R>(
    tci: TensorCI2<T>,
    f: F,
    batched_f: Option<B>,
    options: TCI2Options,
    finder: G,
    rng: &mut R,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    G: GlobalPivotFinder,
    R: rand::Rng + ?Sized,
{
    optimize_with_finder_with_rng_on_session(
        tci,
        f,
        batched_f,
        options,
        finder,
        rng,
        &mut TciLinalg::Global,
    )
}

/// Optimize with a default finder on the compatibility routes.
///
/// The compatibility entry: every factor assembly and solve runs through the process-global routes.
///
/// # Batch callback
///
/// When `batched_f` is supplied, it also receives the global pivot search's
/// batches, as defined on [`GlobalPivotFinder::find_global_pivots_batched`].
/// For identical results it must return `f`'s values bit for bit, in input
/// order; the caller may evaluate each batch on any number of threads. When a
/// search step meets a non-finite residual, the callback has already received
/// that whole step; the error is the same as without a batch callback. This
/// changes how the target is called, not how fast the search is. Through
/// [`crossinterpolate2_matrix`], the counters `source_points`,
/// `entry_requests` and `cache_hits` of [`MatrixSamplingStats`] may differ
/// from the point path only when the cache is at its byte limit.
///
/// # Errors
///
/// Returns [`TCIError::InvalidConfiguration`] for invalid tolerances, history limits or search parameters,
/// [`TCIError::InvalidPivot`] when the initial pivots all evaluate to zero, [`TCIError::DimensionMismatch`] for
/// a malformed grid or candidate array, and an operation error when a sweep, a pivot update or the finder's
/// search fails.
pub fn optimize_with_finder<T, F, B, G>(
    tci: TensorCI2<T>,
    f: F,
    batched_f: Option<B>,
    options: TCI2Options,
    finder: G,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    G: GlobalPivotFinder,
{
    let mut rng = seeded_rng(options.seed);
    optimize_with_finder_with_rng_on_session(
        tci,
        f,
        batched_f,
        options,
        finder,
        &mut rng,
        &mut TciLinalg::Global,
    )
}

/// Optimize with a caller-owned random stream.
///
/// Same as [`optimize_with_finder`], but consumes `rng` directly for the global
/// pivot search instead of deriving a seed for a hidden generator, so a caller
/// can pin or advance the stream itself.
///
/// # Batch callback
///
/// When `batched_f` is supplied, it also receives the global pivot search's
/// batches, as defined on [`GlobalPivotFinder::find_global_pivots_batched`].
/// For identical results it must return `f`'s values bit for bit, in input
/// order; the caller may evaluate each batch on any number of threads. When a
/// search step meets a non-finite residual, the callback has already received
/// that whole step; the error is the same as without a batch callback. This
/// changes how the target is called, not how fast the search is. Through
/// [`crossinterpolate2_matrix`], the counters `source_points`,
/// `entry_requests` and `cache_hits` of [`MatrixSamplingStats`] may differ
/// from the point path only when the cache is at its byte limit.
///
/// # Errors
/// Returns [`TCIError::InvalidConfiguration`] for invalid algorithm options or
/// [`TCIError::InvalidPivot`] when the input state has no pivots. It also
/// forwards errors from two-site sweeps, tensor-train conversion, callback
/// length validation, global pivot search, and final one-site cleanup.
/// # Examples
///
/// ```
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
/// use tensor4all_tensorci::{
///     optimize_with_finder_with_rng, DefaultGlobalPivotFinder, TCI2Options, TensorCI2,
/// };
///
/// let mut tci = TensorCI2::<f64>::new(vec![4, 4]).unwrap();
/// tci.add_global_pivots(&[vec![0, 0]]).unwrap();
/// let mut rng = ChaCha8Rng::seed_from_u64(7);
/// let result = optimize_with_finder_with_rng::<f64, _, fn(&[Vec<usize>]) -> Vec<f64>, _, _>(
///     tci,
///     |idx: &Vec<usize>| (idx[0] + idx[1] + 1) as f64,
///     None,
///     TCI2Options { max_iter: 1, ..TCI2Options::default() },
///     DefaultGlobalPivotFinder::default(),
///     &mut rng,
/// )
/// .unwrap();
/// assert!(result.ranks.last().copied().unwrap() >= 1);
/// ```
fn optimize_with_finder_with_rng_on_session<T, F, B, G, R>(
    mut tci: TensorCI2<T>,
    f: F,
    batched_f: Option<B>,
    options: TCI2Options,
    finder: G,
    rng: &mut R,
    linalg: &mut TciLinalg<'_, '_>,
) -> Result<TCI2OptimizationResult<T>>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
    G: GlobalPivotFinder,
    R: rand::Rng + ?Sized,
{
    options.validate()?;
    if tci.rank() == 0 {
        return Err(TCIError::InvalidPivot {
            message: "TensorCI2 state must contain at least one pivot before optimization"
                .to_string(),
        });
    }

    let n = tci.len();
    let mut errors = Vec::new();
    let mut ranks = Vec::new();
    let mut nglobal_pivots_history: Vec<usize> = Vec::new();
    let mut termination = TCI2Termination::MaxIterations;

    for iter in 0..options.max_iter {
        let (error_normalization, abs_tol) = options.sweep_tolerance(tci.max_sample_value)?;
        let lu_abs_tol = abs_tol * LOCAL_TOLERANCE_FRACTION;

        // Determine sweep direction
        let is_forward = match options.sweep_strategy {
            Sweep2Strategy::Forward => true,
            Sweep2Strategy::Backward => false,
            Sweep2Strategy::BackAndForth => iter % 2 == 0,
        };

        // Get extra index sets from history for non-strictly-nested mode
        let (extra_i_set, extra_j_set) =
            if !options.strictly_nested && !tci.i_set_history.is_empty() {
                let last = tci.i_set_history.len() - 1;
                (
                    tci.i_set_history[last].clone(),
                    tci.j_set_history[last].clone(),
                )
            } else {
                let empty: Vec<Vec<MultiIndex>> = (0..n).map(|_| Vec::new()).collect();
                (empty.clone(), empty)
            };

        // Save current sets to history
        tci.i_set_history.push(tci.i_set.clone());
        tci.j_set_history.push(tci.j_set.clone());

        // 2-site sweep
        tci.invalidate_site_tensors();
        tci.flush_pivot_errors();

        if is_forward {
            for b in 0..n - 1 {
                update_pivots(
                    &mut tci,
                    b,
                    &f,
                    PivotUpdateContext {
                        batched_f: &batched_f,
                        left_orthogonal: true,
                        options: &options,
                        abs_tol: lu_abs_tol,
                        extra_i_set: &extra_i_set[b + 1],
                        extra_j_set: &extra_j_set[b],
                    },
                    linalg,
                )?;
            }
        } else {
            for b in (0..n - 1).rev() {
                update_pivots(
                    &mut tci,
                    b,
                    &f,
                    PivotUpdateContext {
                        batched_f: &batched_f,
                        left_orthogonal: false,
                        options: &options,
                        abs_tol: lu_abs_tol,
                        extra_i_set: &extra_i_set[b + 1],
                        extra_j_set: &extra_j_set[b],
                    },
                    linalg,
                )?;
            }
        }

        // Fill site tensors after sweep
        tci.fill_site_tensors_on_session(&f, linalg)?;

        // Global pivot search
        let tt = tci.to_tensor_train()?;
        let input = GlobalPivotSearchInput {
            local_dims: tci.local_dims.clone(),
            current_tt: tt,
            max_sample_value: tci.max_sample_value,
            i_set: tci.i_set.clone(),
            j_set: tci.j_set.clone(),
        };

        // Erase the caller's RNG type once, so the generic pipeline below the
        // public boundary is instantiated a single time.
        let mut stream: &mut R = &mut *rng;
        let search = match &batched_f {
            Some(batched) => {
                finder.find_global_pivots_batched(&input, &f, batched, abs_tol, &mut stream)?
            }
            None => finder.find_global_pivots(&input, &f, abs_tol, &mut stream)?,
        };
        validate_nonnegative_finite("max_sampled_error", search.max_sampled_error)?;

        // Record the larger of the local bond errors and the residual the
        // global search actually measured on the swept approximation. Both
        // are sampled, so this is a diagnostic, not a bound (#1358).
        let error = tci.max_bond_error().max(search.max_sampled_error);
        let error_normalized = error / error_normalization;
        errors.push(error_normalized);

        let n_global = search.pivots.len();
        tci.add_global_pivots(&search.pivots)?;
        nglobal_pivots_history.push(n_global);

        ranks.push(tci.rank());

        if options.verbosity > 0 {
            println!(
                "iteration = {}, rank = {}, error = {:.2e}, maxsamplevalue = {:.2e}, nglobalpivot = {}",
                iter + 1,
                tci.rank(),
                error_normalized,
                tci.max_sample_value,
                n_global
            );
        }

        // `errors` is already divided by `error_normalization`, so compare it
        // with the configured relative tolerance rather than `abs_tol`.
        if let Some(reason) = convergence_criterion(
            &ranks,
            &errors,
            &nglobal_pivots_history,
            options.tolerance,
            options.max_bond_dim.unwrap_or(usize::MAX),
            options.ncheck_history,
        ) {
            termination = reason;
            break;
        }
    }

    // Final 1-site sweep to:
    // 1. Remove unnecessary pivots added by global pivots
    // 2. Compute site tensors
    let (_, abs_tol) = options.sweep_tolerance(tci.max_sample_value)?;
    tci.sweep1site_on_session(
        &f,
        true,
        1e-14,
        abs_tol * LOCAL_TOLERANCE_FRACTION,
        options.max_bond_dim.unwrap_or(usize::MAX),
        true,
        linalg,
    )?;

    // The sweep history stops before that cleanup, so its last entry can
    // describe a state that no longer exists. Measure the returned state
    // itself; the extra search costs one search, not one sweep, and its
    // pivots are discarded (#1259).
    let cleanup_error = if options.report_cleanup_error {
        let (normalization, abs_tol) = options.sweep_tolerance(tci.max_sample_value)?;
        let input = GlobalPivotSearchInput {
            local_dims: tci.local_dims.clone(),
            current_tt: tci.to_tensor_train()?,
            max_sample_value: tci.max_sample_value,
            i_set: tci.i_set.clone(),
            j_set: tci.j_set.clone(),
        };
        let mut stream: &mut R = &mut *rng;
        let search = match &batched_f {
            Some(batched) => {
                finder.find_global_pivots_batched(&input, &f, batched, abs_tol, &mut stream)?
            }
            None => finder.find_global_pivots(&input, &f, abs_tol, &mut stream)?,
        };
        validate_nonnegative_finite("max_sampled_error", search.max_sampled_error)?;
        let measured = errors
            .last()
            .copied()
            .unwrap_or(0.0)
            .max(tci.max_bond_error() / normalization)
            .max(search.max_sampled_error / normalization);
        Some(measured)
    } else {
        None
    };

    Ok(TCI2OptimizationResult {
        tci,
        ranks,
        errors,
        termination,
        cleanup_error,
    })
}

/// Update pivots at bond b using LU-based cross interpolation
/// Map LU-selected pivot indices to I/J sets, substituting the first index
/// when the LU selected no pivots.
///
/// A zero-pivot result means the sampled submatrix is numerically zero (for
/// example the function underflows in a subdomain). Writing empty I/J sets
/// there makes `fill_site_tensors` skip the site and leaves an invalid
/// tensor train; keeping one pivot yields a valid rank-1 zero core. Callers
/// guarantee the combined index lists are non-empty.
fn non_empty_or_first(indices: &[usize]) -> Vec<usize> {
    if indices.is_empty() {
        vec![0]
    } else {
        indices.to_vec()
    }
}

const FULL_CANDIDATE_MATRIX_LABEL: &str = "TCI2 Full pivot search candidate matrix (|I| x |J|)";

fn full_candidate_axis_len(
    base_set: &[MultiIndex],
    local_dim: usize,
    extra_set: &[MultiIndex],
    is_left: bool,
) -> Option<usize> {
    let mut len = base_set.len().checked_mul(local_dim)?;
    for (idx, extra) in extra_set.iter().enumerate() {
        if extra_set[..idx].iter().any(|prev| prev == extra) {
            continue;
        }
        let in_kron = if is_left {
            extra.split_last().is_some_and(|(&last, prefix)| {
                last < local_dim && base_set.iter().any(|base| base.as_slice() == prefix)
            })
        } else {
            extra.split_first().is_some_and(|(&first, suffix)| {
                first < local_dim && base_set.iter().any(|base| base.as_slice() == suffix)
            })
        };
        if !in_kron {
            len = len.checked_add(1)?;
        }
    }
    Some(len)
}

fn check_full_candidate_budget<T: Scalar + TTScalar, B>(
    tci: &TensorCI2<T>,
    b: usize,
    context: &PivotUpdateContext<'_, B>,
) -> Result<bool> {
    let i_len =
        full_candidate_axis_len(&tci.i_set[b], tci.local_dims[b], context.extra_i_set, true);
    let j_len = full_candidate_axis_len(
        &tci.j_set[b + 1],
        tci.local_dims[b + 1],
        context.extra_j_set,
        false,
    );
    match (i_len, j_len) {
        (Some(0), _) | (_, Some(0)) => Ok(true),
        (Some(rows), Some(cols)) => {
            context
                .options
                .dense_budget
                .check_dims(FULL_CANDIDATE_MATRIX_LABEL, &[rows, cols])?;
            Ok(false)
        }
        (None, _) | (_, None) => Err(DenseBudgetError::Overflow {
            what: FULL_CANDIDATE_MATRIX_LABEL,
        }
        .into()),
    }
}

fn update_pivots<T, F, B>(
    tci: &mut TensorCI2<T>,
    b: usize,
    f: &F,
    context: PivotUpdateContext<'_, B>,
    linalg: &mut TciLinalg<'_, '_>,
) -> Result<()>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
{
    if context.options.pivot_search == PivotSearchStrategy::Full
        && check_full_candidate_budget(tci, b, &context)?
    {
        return Ok(());
    }

    // Build combined index sets, including extra sets from history
    let mut i_combined = tci.kronecker_i(b);
    let mut j_combined = tci.kronecker_j(b + 1);

    // Union with extra sets (for non-strictly-nested mode)
    for extra in context.extra_i_set {
        if !i_combined.contains(extra) {
            i_combined.push(extra.clone());
        }
    }
    for extra in context.extra_j_set {
        if !j_combined.contains(extra) {
            j_combined.push(extra.clone());
        }
    }

    if i_combined.is_empty() || j_combined.is_empty() {
        return Ok(());
    }

    let factors = if context.options.pivot_search == PivotSearchStrategy::Full {
        let matrix_len = context.options.dense_budget.check_dims(
            FULL_CANDIDATE_MATRIX_LABEL,
            &[i_combined.len(), j_combined.len()],
        )?;
        let mut pi = Matrix::try_zeros(i_combined.len(), j_combined.len()).map_err(|error| {
            TCIError::InvalidOperation {
                message: format!("two-site candidate matrix construction failed: {error}"),
            }
        })?;

        if let Some(batch_fn) = context.batched_f {
            let mut all_indices: Vec<MultiIndex> = Vec::with_capacity(matrix_len);
            for i_multi in &i_combined {
                for j_multi in &j_combined {
                    let mut full_idx = Vec::with_capacity(i_multi.len() + j_multi.len());
                    full_idx.extend_from_slice(i_multi);
                    full_idx.extend_from_slice(j_multi);
                    all_indices.push(full_idx);
                }
            }

            let values = batch_fn(&all_indices);
            if values.len() != all_indices.len() {
                return Err(callback_length_mismatch(values.len(), all_indices.len()));
            }
            let mut idx = 0;
            for i in 0..i_combined.len() {
                for j in 0..j_combined.len() {
                    pi[[i, j]] = values[idx];
                    update_max_sample_value(tci, values[idx]);
                    idx += 1;
                }
            }
        } else {
            let mut full_idx = Vec::new();
            for (i, i_multi) in i_combined.iter().enumerate() {
                for (j, j_multi) in j_combined.iter().enumerate() {
                    full_idx.clear();
                    full_idx.extend_from_slice(i_multi);
                    full_idx.extend_from_slice(j_multi);
                    let value = f(&full_idx);
                    pi[[i, j]] = value;
                    update_max_sample_value(tci, value);
                }
            }
        }

        linalg.luci_factors_owned(
            pi,
            Some(RrLUOptions {
                max_bond_dim: context.options.max_bond_dim.unwrap_or(usize::MAX),
                abs_tol: context.abs_tol,
                left_orthogonal: context.left_orthogonal,
                ..RrLUOptions::default()
            }),
        )?
    } else {
        let evaluator = LazyPiEvaluator::new(
            &i_combined,
            &j_combined,
            f,
            context.batched_f,
            tci.max_sample_value,
        );
        // Start each rook walk on the pivot this bond had at the end of the
        // previous sweep, as `arrlu` starts from its `I0`/`J0`, instead of
        // rediscovering it from the first remaining column.
        let seed_pivots =
            seed_positions(&tci.i_set[b + 1], &tci.j_set[b], &i_combined, &j_combined);
        let factors_result = matrix_luci_factors_from_blocks_seeded(
            i_combined.len(),
            j_combined.len(),
            |rows, cols, out: &mut [T]| {
                evaluator.fill_block(rows, cols, out);
            },
            &seed_pivots,
            RrLUOptions {
                max_bond_dim: context.options.max_bond_dim.unwrap_or(usize::MAX),
                abs_tol: context.abs_tol,
                left_orthogonal: context.left_orthogonal,
                ..RrLUOptions::default()
            },
        );
        if let Some(err) = evaluator.take_error() {
            return Err(err);
        }
        tci.max_sample_value = evaluator.sampled_max();
        factors_result?
    };

    // Update I and J sets. See `non_empty_or_first`: a numerically zero
    // submatrix must not empty the sets.
    let row_indices = non_empty_or_first(&factors.row_indices);
    let col_indices = non_empty_or_first(&factors.col_indices);

    tci.i_set[b + 1] = row_indices.iter().map(|&i| i_combined[i].clone()).collect();
    tci.j_set[b] = col_indices.iter().map(|&j| j_combined[j].clone()).collect();

    // Skip site tensor update if extra sets were used (tensors will be
    // filled separately by fill_site_tensors after the sweep).
    if !context.extra_i_set.is_empty() || !context.extra_j_set.is_empty() {
        // Update bond error only
        let errors = &factors.pivot_errors;
        if !errors.is_empty() {
            tci.bond_errors[b] = *errors.last().unwrap_or(&0.0);
        }
        return Ok(());
    }

    // Update site tensors
    // Convert left matrix to tensor at site b
    let left_dim = if b == 0 { 1 } else { tci.i_set[b].len() };
    let site_dim_b = tci.local_dims[b];
    let new_bond_dim = factors.rank.max(1);

    let mut tensor_b = tensor3_zeros(left_dim, site_dim_b, new_bond_dim)?;
    for l in 0..left_dim {
        for s in 0..site_dim_b {
            for r in 0..new_bond_dim {
                let row = l
                    .checked_mul(site_dim_b)
                    .and_then(|row| row.checked_add(s))
                    .ok_or_else(|| TCIError::InvalidOperation {
                        message: "TensorCI2 site row offset overflowed usize".to_string(),
                    })?;
                if row < factors.left.nrows() && r < factors.left.ncols() {
                    tensor_b.set3(l, s, r, factors.left[[row, r]]);
                }
            }
        }
    }
    tci.site_tensors[b] = tensor_b;

    // Convert right matrix to tensor at site b+1
    let site_dim_bp1 = tci.local_dims[b + 1];
    let right_dim = if b + 1 == tci.len() - 1 {
        1
    } else {
        tci.j_set[b + 1].len()
    };

    let mut tensor_bp1 = tensor3_zeros(new_bond_dim, site_dim_bp1, right_dim)?;
    for l in 0..new_bond_dim {
        for s in 0..site_dim_bp1 {
            for r in 0..right_dim {
                let col = s
                    .checked_mul(right_dim)
                    .and_then(|col| col.checked_add(r))
                    .ok_or_else(|| TCIError::InvalidOperation {
                        message: "TensorCI2 site column offset overflowed usize".to_string(),
                    })?;
                if l < factors.right.nrows() && col < factors.right.ncols() {
                    tensor_bp1.set3(l, s, r, factors.right[[l, col]]);
                }
            }
        }
    }
    tci.site_tensors[b + 1] = tensor_bp1;

    // Update bond error
    if !factors.pivot_errors.is_empty() {
        tci.bond_errors[b] = *factors.pivot_errors.last().unwrap_or(&0.0);
    }

    Ok(())
}

/// Positions in `combined_rows` / `combined_cols` of the pivot pairs a bond had
/// at the end of the previous sweep.
///
/// These are `arrlu`'s `I0`/`J0`: the k-th pair is the k-th pivot the bond's
/// last update accepted. A pair is dropped when either index is missing from the
/// combined candidates, which a bond update on a neighbouring bond can cause by
/// replacing the Kronecker list; dropping both halves keeps the pairs aligned.
///
/// Each combined list is indexed once, so a bond costs O(k + m) hash lookups
/// for k previous pivots and m candidates rather than O(k * m) `MultiIndex`
/// comparisons. If a candidate occurs more than once, its first position is
/// used.
fn seed_positions(
    previous_rows: &[MultiIndex],
    previous_cols: &[MultiIndex],
    combined_rows: &[MultiIndex],
    combined_cols: &[MultiIndex],
) -> Vec<(usize, usize)> {
    if previous_rows.is_empty() || previous_cols.is_empty() {
        return Vec::new();
    }
    fn first_positions(list: &[MultiIndex]) -> HashMap<&MultiIndex, usize> {
        let mut positions = HashMap::with_capacity(list.len());
        for (pos, index) in list.iter().enumerate() {
            positions.entry(index).or_insert(pos);
        }
        positions
    }
    let row_positions = first_positions(combined_rows);
    let col_positions = first_positions(combined_cols);
    previous_rows
        .iter()
        .zip(previous_cols)
        .filter_map(|(row_index, col_index)| {
            let row = *row_positions.get(row_index)?;
            let col = *col_positions.get(col_index)?;
            Some((row, col))
        })
        .collect()
}

fn update_max_sample_value<T: Scalar + TTScalar>(tci: &mut TensorCI2<T>, value: T) {
    let abs_val = value.abs_val_from_sq(Scalar::abs_sq(value));
    if abs_val > tci.max_sample_value {
        tci.max_sample_value = abs_val;
    }
}

fn build_full_index(
    i_combined: &[MultiIndex],
    j_combined: &[MultiIndex],
    row: usize,
    col: usize,
) -> MultiIndex {
    let mut full_idx = i_combined[row].clone();
    full_idx.extend(j_combined[col].iter().cloned());
    full_idx
}

type PanelCache<T> = HashMap<(usize, usize), T, BuildHasherDefault<FxHasher>>;

struct LazyPiEvaluator<'a, T, F, B>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
{
    i_combined: &'a [MultiIndex],
    j_combined: &'a [MultiIndex],
    f: &'a F,
    batched_f: &'a Option<B>,
    // Keys are internal panel positions. The cache is only used for lookup and insertion.
    // Block traversal and sampled maxima follow request order, independent of hash order.
    cache: RefCell<PanelCache<T>>,
    pending_error: RefCell<Option<TCIError>>,
    sampled_max: Cell<f64>,
}

impl<'a, T, F, B> LazyPiEvaluator<'a, T, F, B>
where
    T: Scalar + TTScalar + Default + MatrixLuciScalar,
    F: Fn(&MultiIndex) -> T,
    B: Fn(&[MultiIndex]) -> Vec<T>,
{
    fn new(
        i_combined: &'a [MultiIndex],
        j_combined: &'a [MultiIndex],
        f: &'a F,
        batched_f: &'a Option<B>,
        initial_max: f64,
    ) -> Self {
        Self {
            i_combined,
            j_combined,
            f,
            batched_f,
            cache: RefCell::new(HashMap::default()),
            pending_error: RefCell::new(None),
            sampled_max: Cell::new(initial_max),
        }
    }

    fn fill_block(&self, rows: &[usize], cols: &[usize], out: &mut [T]) {
        if self.pending_error.borrow().is_some() {
            out.fill(T::zero());
            return;
        }

        let mut missing_entries = Vec::new();
        let mut missing_indices = Vec::new();

        {
            let cache_ref = self.cache.borrow();
            for (j_pos, &col) in cols.iter().enumerate() {
                for (i_pos, &row) in rows.iter().enumerate() {
                    let out_idx = i_pos + rows.len() * j_pos;
                    if let Some(&value) = cache_ref.get(&(row, col)) {
                        out[out_idx] = value;
                    } else {
                        missing_entries.push((out_idx, row, col));
                        missing_indices.push(build_full_index(
                            self.i_combined,
                            self.j_combined,
                            row,
                            col,
                        ));
                    }
                }
            }
        }

        if missing_entries.is_empty() {
            return;
        }

        let values = if let Some(batch_fn) = self.batched_f {
            batch_fn(&missing_indices)
        } else {
            missing_indices.iter().map(self.f).collect()
        };
        if values.len() != missing_entries.len() {
            *self.pending_error.borrow_mut() = Some(callback_length_mismatch(
                values.len(),
                missing_entries.len(),
            ));
            for (out_idx, _, _) in missing_entries {
                out[out_idx] = T::zero();
            }
            return;
        }

        let mut cache_ref = self.cache.borrow_mut();
        for ((out_idx, row, col), value) in missing_entries.into_iter().zip(values) {
            out[out_idx] = value;
            cache_ref.insert((row, col), value);

            let abs_val = value.abs_val_from_sq(Scalar::abs_sq(value));
            if abs_val > self.sampled_max.get() {
                self.sampled_max.set(abs_val);
            }
        }
    }

    fn sampled_max(&self) -> f64 {
        self.sampled_max.get()
    }

    fn take_error(&self) -> Option<TCIError> {
        self.pending_error.borrow_mut().take()
    }
}

mod matrix;
pub use matrix::{
    crossinterpolate2_matrix, crossinterpolate2_matrix_with_rng, FoldedMatrixTT,
    MatrixSamplingStats, MatrixShape, MatrixTCI2Result,
};

#[cfg(test)]
mod tests;
