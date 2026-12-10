//! Global pivot finder for the TCI2 algorithm.
//!
//! After each two-site sweep, the TCI2 algorithm calls a
//! [`GlobalPivotFinder`] to locate regions of high interpolation error
//! that the local sweeps may have missed. The default implementation
//! ([`DefaultGlobalPivotFinder`]) uses random starting points with local
//! optimization.

use rand::{Rng, RngCore};
use tensor4all_core::{floating_zone_walk, MultiIndex, Scalar};
use tensor4all_simplett::{AbstractTensorTrain, SimpleTensorTrain, TTCache, TTScalar, Tensor3Ops};

use crate::error::{
    callback_length_mismatch, floating_zone_error, validate_nonnegative_finite, Result, TCIError,
};

/// Snapshot of the current TCI state, passed to [`GlobalPivotFinder`].
pub struct GlobalPivotSearchInput<T: Scalar + TTScalar> {
    /// Local dimensions of each tensor index.
    pub local_dims: Vec<usize>,
    /// Current tensor train approximation.
    pub current_tt: SimpleTensorTrain<T>,
    /// Maximum absolute function value encountered so far.
    pub max_sample_value: f64,
    /// Left index sets (I) for each site.
    pub i_set: Vec<Vec<MultiIndex>>,
    /// Right index sets (J) for each site.
    pub j_set: Vec<Vec<MultiIndex>>,
}

/// Outcome of one global pivot search: the pivots to add and the largest
/// residual the search actually measured.
///
/// `max_sampled_error` is the largest `|f(idx) - tt(idx)|` over every point the
/// search evaluated, in absolute units, whether or not that point became a
/// pivot. The optimizer folds it into the recorded iteration error and the
/// stopping rule, so a residual the search saw cannot be reported as
/// converged. It is a sampled diagnostic, not a bound on the full error. A
/// finder that measures nothing reports `0.0`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::GlobalPivotSearchResult;
///
/// let result = GlobalPivotSearchResult {
///     pivots: vec![vec![1, 0]],
///     max_sampled_error: 0.25,
/// };
/// assert_eq!(result.pivots.len(), 1);
/// assert_eq!(GlobalPivotSearchResult::default().max_sampled_error, 0.0);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlobalPivotSearchResult {
    /// Multi-indices to add as global pivots, at most the finder's maximum.
    pub pivots: Vec<MultiIndex>,
    /// Largest absolute residual measured by the search; `0.0` if none.
    pub max_sampled_error: f64,
}

/// Trait for global pivot finders.
///
/// Implementors search for multi-indices where the interpolation error
/// `|f(idx) - tt(idx)|` is large. Found pivots are added to the TCI state
/// to improve the approximation in the next sweep.
///
/// The default implementation is [`DefaultGlobalPivotFinder`]. Implement
/// this trait to supply domain-specific search strategies.
///
/// # Examples
///
/// Using the default implementation via [`DefaultGlobalPivotFinder`]:
///
/// ```
/// use rand::SeedableRng;
/// use tensor4all_tensorci::{DefaultGlobalPivotFinder, GlobalPivotFinder,
///     GlobalPivotSearchInput};
/// use tensor4all_simplett::SimpleTensorTrain;
///
/// // Constant-zero TT on a 4×4 grid
/// let tt = SimpleTensorTrain::<f64>::constant(&[4, 4], 0.0);
///
/// let input = GlobalPivotSearchInput {
///     local_dims: vec![4, 4],
///     current_tt: tt,
///     max_sample_value: 9.0,
///     i_set: vec![vec![vec![]], vec![vec![0]]],
///     j_set: vec![vec![vec![0]], vec![vec![]]],
/// };
///
/// let finder = DefaultGlobalPivotFinder::default();
/// let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
///
/// // Every coordinate walk on f(i,j) = i+j reaches (3,3), where the
/// // residual against the zero TT is 6.
/// let search = finder.find_global_pivots(
///     &input,
///     &|idx: &Vec<usize>| (idx[0] + idx[1]) as f64,
///     0.5,
///     &mut rng,
/// )?;
///
/// assert_eq!(search.pivots, vec![vec![3, 3]; 5]);
/// assert_eq!(search.max_sampled_error, 6.0);
/// # Ok::<(), tensor4all_tensorci::TCIError>(())
/// ```
pub trait GlobalPivotFinder {
    /// Find multi-indices with high interpolation error.
    ///
    /// # Arguments
    ///
    /// * `input` -- current TCI state (tensor train, index sets, etc.)
    /// * `f` -- the function being interpolated
    /// * `abs_tol` -- absolute tolerance; pivots with error above this
    ///
    ///   threshold (times `tol_margin`) are interesting
    /// * `rng` -- random number generator for stochastic search
    ///
    /// # Returns
    ///
    /// A [`GlobalPivotSearchResult`]: multi-indices where the interpolation
    /// error is large, up to the implementation's maximum count, and the
    /// largest residual the search measured (`0.0` if it measured none). The
    /// optimizer records that residual, so report every residual the search
    /// evaluated, not only the accepted ones.
    ///
    /// # Errors
    ///
    /// The default finder returns [`TCIError::InvalidConfiguration`] for empty
    /// or zero dimensions, or non-finite/negative tolerances or thresholds;
    /// [`TCIError::DimensionMismatch`] if the grid and TT shapes differ;
    /// [`TCIError::InvalidOperation`] for non-finite residuals; and
    /// [`TCIError::SimpleTensorTrain`] for failed TT evaluation. Configuration
    /// is validated even when search is disabled. Custom finders may return
    /// other [`TCIError`] variants; the optimizer propagates them unchanged.
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T;

    /// Find multi-indices with high interpolation error, with the target also
    /// available as a batch callback.
    ///
    /// `batched` receives the candidate points of one evaluation step, exactly
    /// as [`Self::find_global_pivots`] would evaluate them with `f`, in the
    /// same order, with no lookahead and no reordering. A walk's start point
    /// is a one-point batch, and each later batch is one coordinate scan.
    ///
    /// The caller may evaluate a batch on any number of threads, and must
    /// return one value per point, in input order. The finder consumes the
    /// values in point order and does not touch the RNG during evaluation.
    ///
    /// The result (pivots, `max_sampled_error`, and the RNG stream position) is
    /// bit-identical to the one of [`Self::find_global_pivots`] if and only if
    /// `batched(points)[k] == f(&points[k])` bit for bit for every `k`. Without
    /// that equality, nothing is promised about the two results.
    ///
    /// This method changes how the target is called, not how fast the search
    /// is.
    ///
    /// The default implementation ignores `batched` and calls
    /// [`Self::find_global_pivots`], so existing finders compile and behave as
    /// before. [`DefaultGlobalPivotFinder`] overrides it. The optimizer calls
    /// it, instead of [`Self::find_global_pivots`], whenever the caller
    /// supplied a batch callback.
    ///
    /// # Arguments
    ///
    /// Same as [`Self::find_global_pivots`], with `batched` the batch form of
    /// `f`.
    ///
    /// # Returns
    ///
    /// A [`GlobalPivotSearchResult`], as for [`Self::find_global_pivots`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::find_global_pivots`]. In addition, the default finder
    /// returns [`TCIError::InvalidOperation`] (the batch callback length
    /// message) when `batched` returns a number of values different from the
    /// number of points. For a non-finite residual the error variant and
    /// message are the same as on the point path, which stops at the first
    /// non-finite residual of a scan; here the callback has already received
    /// the whole scan before the search aborts.
    ///
    /// With [`crate::crossinterpolate2_matrix`], which always supplies a batch
    /// callback, the values, pivots, error history and ranks are identical to
    /// the point path. The counters `source_points`, `entry_requests` and
    /// `cache_hits` of [`crate::MatrixSamplingStats`] may differ only when the
    /// cache is at its byte limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use rand::SeedableRng;
    /// use tensor4all_tensorci::{DefaultGlobalPivotFinder, GlobalPivotFinder,
    ///     GlobalPivotSearchInput};
    /// use tensor4all_simplett::SimpleTensorTrain;
    ///
    /// let input = GlobalPivotSearchInput {
    ///     local_dims: vec![4, 4],
    ///     current_tt: SimpleTensorTrain::<f64>::constant(&[4, 4], 0.0),
    ///     max_sample_value: 9.0,
    ///     i_set: vec![vec![vec![]], vec![vec![0]]],
    ///     j_set: vec![vec![vec![0]], vec![vec![]]],
    /// };
    /// let finder = DefaultGlobalPivotFinder::default();
    /// let f = |idx: &Vec<usize>| (idx[0] + idx[1]) as f64;
    /// let batched = |points: &[Vec<usize>]| -> Vec<f64> {
    ///     points.iter().map(|idx| (idx[0] + idx[1]) as f64).collect()
    /// };
    ///
    /// let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    /// let search = finder.find_global_pivots_batched(&input, &f, &batched, 0.5, &mut rng)?;
    /// assert_eq!(search.pivots, vec![vec![3, 3]; 5]);
    /// assert_eq!(search.max_sampled_error, 6.0);
    ///
    /// // The point path gives the same result.
    /// let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0);
    /// let point = finder.find_global_pivots(&input, &f, 0.5, &mut rng)?;
    /// assert_eq!(search, point);
    /// # Ok::<(), tensor4all_tensorci::TCIError>(())
    /// ```
    fn find_global_pivots_batched<T, F, B>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        batched: &B,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        let _ = batched;
        self.find_global_pivots(input, f, abs_tol, rng)
    }
}

/// Default global pivot finder using random search with local optimization.
///
/// Algorithm:
///
/// 1. Generate `nsearch` random initial points.
/// 2. For each point, retain each maximizing coordinate while sweeping the
///    dimensions. Repeat until a full sweep no longer improves the error,
///    the error exceeds `10 * abs_tol * tol_margin`, or 100 sweeps complete.
/// 3. Keep points where the error exceeds `abs_tol * tol_margin`. If none
///    do, keep the measured errors above `abs_tol` instead, so a residual
///    that violates the tolerance is not dropped.
/// 4. If no walk exceeds `abs_tol`, also walk once from the most recent
///    retained pivot pair of every bond, using `abs_tol` as the threshold.
///    Random starts on a sparse target can all fall on exactly zero entries,
///    which coordinate walks cannot leave; retained pivots lie on observed
///    support. This adds at most `n - 1` walks for `n` sites and draws no
///    random numbers. It needs the index sets in the input; without them it
///    adds nothing.
/// 5. Return at most `max_nglobal_pivot` results, together with the largest
///    residual measured over all walks.
///
/// [`GlobalPivotFinder::find_global_pivots_batched`] runs the same search and
/// hands each evaluation step to the batch callback as one call instead of
/// evaluating the points one at a time.
///
/// The walk and stopping thresholds follow TensorCrossInterpolation.jl's
/// default floating-zone search; step 4 and the `abs_tol` fallback in step 3
/// are additions (#1358). Starts use the supplied RNG, `nsearch` draws of one
/// starting point each. Repeated pivots are retained in search order. This
/// does not guarantee identical Julia results, which also depend on RNGs,
/// deduplication, and outer sweeps.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorci::DefaultGlobalPivotFinder;
///
/// // Default configuration
/// let finder = DefaultGlobalPivotFinder::default();
/// assert_eq!(finder.nsearch, 5);
/// assert_eq!(finder.max_nglobal_pivot, 5);
/// assert!((finder.tol_margin - 10.0).abs() < 1e-15);
///
/// // Custom configuration
/// let custom = DefaultGlobalPivotFinder::new(20, 10, 5.0);
/// assert_eq!(custom.nsearch, 20);
/// assert_eq!(custom.max_nglobal_pivot, 10);
/// assert!((custom.tol_margin - 5.0).abs() < 1e-15);
/// ```
#[derive(Debug, Clone)]
pub struct DefaultGlobalPivotFinder {
    /// Number of random initial points to search from
    pub nsearch: usize,
    /// Maximum number of pivots to add per iteration
    pub max_nglobal_pivot: usize,
    /// Discovery margin: pivots with error > abs_tol × tol_margin take
    /// priority. When none cross it, errors above abs_tol are kept instead.
    /// Must be finite and nonnegative; the default is 10.
    pub tol_margin: f64,
}

impl Default for DefaultGlobalPivotFinder {
    fn default() -> Self {
        Self {
            nsearch: 5,
            max_nglobal_pivot: 5,
            tol_margin: 10.0,
        }
    }
}

impl DefaultGlobalPivotFinder {
    /// Create a new DefaultGlobalPivotFinder with the given parameters.
    pub fn new(nsearch: usize, max_nglobal_pivot: usize, tol_margin: f64) -> Self {
        Self {
            nsearch,
            max_nglobal_pivot,
            tol_margin,
        }
    }
}

impl GlobalPivotFinder for DefaultGlobalPivotFinder {
    fn find_global_pivots<T, F>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        f: &F,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
    {
        // Point by point, stopping at the first non-finite residual.
        self.search(input, abs_tol, rng, |points, tt_values| {
            points
                .iter()
                .zip(tt_values)
                .map(|(point, tt_value)| residual(point, f(point), tt_value))
                .collect()
        })
    }

    fn find_global_pivots_batched<T, F, B>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        _f: &F,
        batched: &B,
        abs_tol: f64,
        rng: &mut dyn RngCore,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        F: Fn(&MultiIndex) -> T,
        B: Fn(&[MultiIndex]) -> Vec<T>,
    {
        // One call per evaluation step; the train values were computed before
        // it, and residuals are folded in point order.
        self.search(input, abs_tol, rng, |points, tt_values| {
            let values = batched(points);
            if values.len() != points.len() {
                return Err(callback_length_mismatch(values.len(), points.len()));
            }
            points
                .iter()
                .zip(values)
                .zip(tt_values)
                .map(|((point, value), tt_value)| residual(point, value, tt_value))
                .collect()
        })
    }
}

/// Residual magnitude `|value - tt_value|` at `point`, rejecting a non-finite one.
fn residual<T: Scalar>(point: &MultiIndex, value: T, tt_value: T) -> Result<f64> {
    let error = Scalar::abs_val(value - tt_value);
    if !error.is_finite() {
        return Err(TCIError::InvalidOperation {
            message: format!("non-finite global pivot residual at {point:?}"),
        });
    }
    Ok(error)
}

impl DefaultGlobalPivotFinder {
    /// The search shared by both trait entries. `residuals` maps one
    /// evaluation step (its points and the train's values there) to the
    /// residual magnitudes, in point order.
    fn search<T, R>(
        &self,
        input: &GlobalPivotSearchInput<T>,
        abs_tol: f64,
        rng: &mut dyn RngCore,
        mut residuals: R,
    ) -> Result<GlobalPivotSearchResult>
    where
        T: Scalar + TTScalar,
        R: FnMut(&[MultiIndex], Vec<T>) -> Result<Vec<f64>>,
    {
        validate_nonnegative_finite("abs_tol", abs_tol)?;
        validate_nonnegative_finite("tol_margin", self.tol_margin)?;
        let threshold = abs_tol * self.tol_margin;
        validate_nonnegative_finite("abs_tol * tol_margin", threshold)?;
        if input.local_dims.is_empty() || input.local_dims.contains(&0) {
            return Err(TCIError::InvalidConfiguration {
                message: "local_dims must contain positive dimensions".to_string(),
            });
        }
        if input.local_dims.len() != input.current_tt.len()
            || input
                .local_dims
                .iter()
                .enumerate()
                .any(|(site, &dim)| dim != input.current_tt.site_tensor(site).site_dim())
        {
            return Err(TCIError::DimensionMismatch {
                message: "local_dims must match the tensor train's site dimensions".to_string(),
            });
        }
        if self.nsearch == 0 || self.max_nglobal_pivot == 0 {
            return Ok(GlobalPivotSearchResult::default());
        }

        // Generate random initial points
        let initial_points: Vec<MultiIndex> = (0..self.nsearch)
            .map(|_| {
                input
                    .local_dims
                    .iter()
                    .map(|&dim| rng.random_range(0..dim))
                    .collect()
            })
            .collect();

        // Reuse contractions across coordinate batches and random starts.
        let mut tt_cache = TTCache::new(&input.current_tt);
        let mut found: Vec<(MultiIndex, f64)> = Vec::new();
        let mut max_sampled_error = 0.0_f64;
        let acceptance_floor = abs_tol.min(threshold);

        // One floating-zone walk from `start`; returns the best point and its
        // residual.
        let mut walk = |start: &MultiIndex| -> Result<(MultiIndex, f64)> {
            // Match searchglobalpivots -> floatingzone in
            // TensorCrossInterpolation.jl v0.9.14, src/tensorci2.jl:
            // at most 100 sweeps, with early stopping at 10 * threshold.
            // Overflow in this *early-stop* bound means no early stop;
            // the acceptance threshold itself was validated above.
            floating_zone_walk(
                &input.local_dims,
                start,
                100,
                10.0 * threshold,
                |_site, points| {
                    let tt_values = tt_cache.evaluate_many(points, None)?;
                    residuals(points, tt_values)
                },
            )
            .map_err(floating_zone_error)
        };

        for point in &initial_points {
            let (best_point, best_error) = walk(point)?;
            max_sampled_error = max_sampled_error.max(best_error);
            if best_error > acceptance_floor {
                found.push((best_point, best_error));
            }
        }

        // Random starts can all land where the target is exactly zero (a
        // sparse factor), and a coordinate walk cannot leave such a region.
        // Retained pivots lie on observed support. When the ordinary search
        // found nothing above the tolerance, walk once from the most recent
        // pivot pair of every bond, with `abs_tol` as the threshold. This adds
        // at most `n - 1` walks and draws no random numbers (#1358).
        if found.iter().all(|(_, error)| *error <= abs_tol) {
            for start in retained_pivot_pairs(input) {
                let (best_point, best_error) = walk(&start)?;
                max_sampled_error = max_sampled_error.max(best_error);
                if best_error > abs_tol {
                    found.push((best_point, best_error));
                }
            }
        }

        // Prefer discoveries above the margin. If there are none, keep the
        // observed tolerance violations rather than dropping them.
        if found.iter().any(|(_, error)| *error > threshold) {
            found.retain(|(_, error)| *error > threshold);
        }
        let mut pivots: Vec<MultiIndex> = found.into_iter().map(|(point, _)| point).collect();
        pivots.truncate(self.max_nglobal_pivot);

        Ok(GlobalPivotSearchResult {
            pivots,
            max_sampled_error,
        })
    }
}

/// The most recent retained pivot pair of every bond, as full multi-indices.
///
/// The pair at bond `p` joins the last left index of `i_set[p + 1]` with the
/// last right index of `j_set[p]` (the two sets have the bond's rank). Bonds
/// whose sets are absent, empty, of different lengths, or inconsistent with
/// `local_dims` are skipped, so custom inputs without index sets yield none.
fn retained_pivot_pairs<T: Scalar + TTScalar>(
    input: &GlobalPivotSearchInput<T>,
) -> Vec<MultiIndex> {
    let n = input.local_dims.len();
    let mut pairs = Vec::new();
    for bond in 0..n.saturating_sub(1) {
        let (Some(lefts), Some(rights)) = (input.i_set.get(bond + 1), input.j_set.get(bond)) else {
            continue;
        };
        if lefts.len() != rights.len() {
            continue;
        }
        let (Some(left), Some(right)) = (lefts.last(), rights.last()) else {
            continue;
        };
        if left.len() != bond + 1 || right.len() != n - bond - 1 {
            continue;
        }
        let point: MultiIndex = left.iter().chain(right).copied().collect();
        if point
            .iter()
            .zip(&input.local_dims)
            .all(|(&index, &dim)| index < dim)
        {
            pairs.push(point);
        }
    }
    pairs
}

#[cfg(test)]
mod tests;
