//! Deterministic breadth-first construction of independently compressed boxes.

use std::error::Error;
use std::sync::OnceLock;
use tensor4all_core::{ColMajorArray, ColMajorArrayRef, DynIndex, IdxTensor};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine, CpuExecutionContext, Exec, Matrix};
use tensor4all_treetn::{CachedEvaluatorOptions, EvaluationHint, TreeTN, TreeTNCachedEvaluator};

use crate::error::{invalid_argument, InterpolativeQttError, Result};
#[cfg(test)]
use crate::interpolation::{build_refined_cores, SampleBatch};
use crate::interpolation::{dense_test_points, interval_points, unfuse_external_index};
use crate::interval::NInterval;
use crate::{get_chebyshev_grid, InterpolativeQtt, InterpolativeScalar, LagrangePolynomials};

mod tail;
use tail::ConstantTail;

/// One accepted dyadic box and its local QTT, unlike a full-domain multiscale QTT.
///
/// Every axis fixes the same number of leading bits. The remaining sites fuse
/// one bit per axis, with axis zero the least significant bit of each site.
/// See [`interpolate_patched_nd`] for a runnable construction example.
///
/// # Examples
/// ```
/// use tensor4all_core::ColMajorArray;
/// use tensor4all_interpolativeqtt::InterpolativePatch;
/// use tensor4all_treetn::TreeTN;
///
/// let (tree, site_indices) = TreeTN::from_chain_cores(vec![
///     ColMajorArray::new(vec![2.0, 3.0], vec![1, 2, 1]).unwrap(),
/// ]).unwrap();
/// let patch = InterpolativePatch {
///     prefix: vec![vec![1]],
///     tree,
///     site_indices,
///     external_index: None,
///     error_estimate: 0.0,
/// };
/// assert_eq!(patch.prefix, vec![vec![1]]);
/// assert_eq!(patch.tree.evaluate_point(&patch.site_indices, &[1]).unwrap().real(), 3.0);
/// ```
#[derive(Debug, Clone)]
pub struct InterpolativePatch {
    /// Fixed most-significant-first bits of each axis; an empty prefix is the root.
    pub prefix: Vec<Vec<usize>>,
    /// QTT on the remaining bits, with fused site dimension `2^D`.
    pub tree: TreeTN<IdxTensor, usize>,
    /// Physical indices of the local tree in most-significant-first order.
    pub site_indices: Vec<DynIndex>,
    /// External component index of dimension `M` on the most significant core
    /// (node `0`) for vector-valued construction; `None` for scalar construction.
    pub external_index: Option<DynIndex>,
    /// Per-value error estimate of the returned train, compared with
    /// [`PatchedInterpolativeOptions::tolerance`] for acceptance: the maximum
    /// absolute interpolation residual at the Chebyshev validation points plus
    /// the maximum change that SVD compression made at sampled grid points
    /// (every grid point on short trains; otherwise points spread over both
    /// halves of each axis, including the patch midpoint). It is an estimate,
    /// not a certificate for arbitrary unsampled functions.
    pub error_estimate: f64,
}

/// Accuracy and resource limits for patched construction.
///
/// Unlike [`crate::InterpolativeQttOptions`], the bond cap decides whether a
/// box must split, rather than forcing a rank truncation. When in doubt, use
/// the default and choose `tolerance` for the absolute accuracy of the function.
///
/// # Examples
/// ```
/// use tensor4all_interpolativeqtt::PatchedInterpolativeOptions;
/// let options = PatchedInterpolativeOptions { tolerance: 1e-8, ..Default::default() };
/// assert_eq!(options.tolerance, 1e-8);
/// assert_eq!(options.max_bond_dim, None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchedInterpolativeOptions {
    /// Absolute per-value error target, finite and nonnegative; default `1e-8`.
    /// A box is accepted when [`InterpolativePatch::error_estimate`], which
    /// includes the compression change, is at most this value.
    pub tolerance: f64,
    /// Relative SVD cutoff for each candidate train; default `1e-12`. The
    /// change it causes is measured per value at sampled grid points and counts
    /// against `tolerance`, so a cutoff that visibly degrades the train leads
    /// to splitting rather than acceptance. On long trains the check is
    /// sampled, so keep the cutoff well below `tolerance / max|f|`; use zero
    /// to retain every singular value.
    pub compression_tolerance: f64,
    /// Accept only bonds at most this positive size; `None` imposes no cap.
    pub max_bond_dim: Option<usize>,
    /// Maximum fixed prefix length. `None` permits `num_bits - 1` splits.
    /// The last remaining site is sampled exactly, so no zero-site TT is needed.
    pub max_depth: Option<usize>,
    /// Maximum number of accepted plus pending boxes; default 4096.
    pub max_patches: usize,
}

impl Default for PatchedInterpolativeOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            compression_tolerance: 1e-12,
            max_bond_dim: None,
            max_depth: None,
            max_patches: 4096,
        }
    }
}

/// Construct real or complex interpolative QTT patches on a dyadic box.
///
/// `context` is the caller's configured CPU execution context, for example
/// `CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?)`. The whole
/// construction runs in one session of its engine: the evaluator receives that
/// engine's [`Exec`] token, and the validation GEMM and SVD compression use it.
/// No backend is created internally. Calling this from inside a session of the
/// same context fails with [`InterpolativeQttError::Execution`]; an evaluator
/// that enters a session of `context` receives the context's re-entry error.
/// `lower` and `upper` are finite, strictly increasing bounds for each axis;
/// `num_bits` (at least one) is the bit depth per axis and `polynomial_degree`
/// (at least one) sets the Chebyshev order. The fallible evaluator receives
/// column-major points of shape `[D, n_points]` and the engine's token.
/// It must return one value per point in the same order. Errors retain their
/// original source type. See [`PatchedInterpolativeOptions`] for limits.
///
/// Each box uses the multiscale Chebyshev construction with its remaining
/// bits and compresses the result. Only its first core depends on the box, so
/// the later cores are built and orthogonalized once and shared by all boxes.
/// The returned trains have their orthogonality center on the last site; read
/// it from [`TreeTN::canonical_region`]. Boxes whose per-value error estimate
/// (interpolation residual plus compression change) or compressed rank exceeds
/// the limit split along every axis. The last site is sampled exactly. The
/// returned vector is sorted lexicographically by per-axis prefix and
/// partitions the full grid. This sampling algorithm cannot detect arbitrary
/// features missed by its validation points; the error field is an estimate.
///
/// # Errors
/// Returns [`InterpolativeQttError::InvalidArgument`] for invalid bounds,
/// configuration, unrepresentable dyadic boundaries or overflowing sizes;
/// [`InterpolativeQttError::Evaluation`], [`InterpolativeQttError::BatchLength`]
/// or [`InterpolativeQttError::NonFinite`] for invalid evaluator results;
/// [`InterpolativeQttError::NotConverged`] or [`InterpolativeQttError::PatchLimit`]
/// when refinement hits a limit; and execution, multiplication or TreeTN
/// errors when the backend fails.
///
/// # Examples
/// ```
/// use std::convert::Infallible;
/// use tensor4all_tensorbackend::{CpuBackend, CpuExecutionContext};
/// use tensor4all_interpolativeqtt::{interpolate_patched_nd, PatchedInterpolativeOptions};
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let patches = interpolate_patched_nd(
///     &context,
///     |points, _exec| Ok::<_, Infallible>(points.data().chunks(2)
///         .map(|p| 1.0 + p[0] + 2.0 * p[1]).collect()),
///     &[0.0, 0.0], &[1.0, 1.0], 5, 3, &PatchedInterpolativeOptions::default(),
/// )?;
/// assert_eq!(patches.len(), 1);
/// assert_eq!(patches[0].prefix, vec![Vec::<usize>::new(); 2]);
/// assert!((patches[0].tree.evaluate_point(&patches[0].site_indices, &[0; 5])?.real() - 1.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn interpolate_patched_nd<T, F, E>(
    context: &CpuExecutionContext,
    evaluate: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<Vec<InterpolativePatch>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let plan =
        Plan::new_with_components(lower, upper, num_bits, polynomial_degree, options, 1, false)?;
    context
        .with_session(|engine| {
            run_waves(&plan, |wave| {
                wave.into_iter()
                    .map(|patch| patch_body(&plan, &evaluate, patch, engine))
                    .collect()
            })
        })
        .map_err(|e| InterpolativeQttError::Execution {
            source: Box::new(e),
        })?
}

/// Construct real or complex vector-valued interpolative QTT patches on a dyadic box.
///
/// This is the vector-valued counterpart of [`interpolate_patched_nd`], taking
/// a caller-owned [`CpuEngine`] directly (for example from
/// `CpuBackend::with_threads(1)?.into_engine()` or inside a session).
/// `evaluate` receives column-major points of shape `[D, n_points]` and the
/// engine's [`Exec`] token, and must return `num_components * n_points` values
/// in column-major `[num_components, n_points]` order (component index fastest).
///
/// Every returned [`InterpolativePatch`] carries `external_index: Some(ext)`
/// pointing to a shared external [`DynIndex`] of dimension `num_components`
/// placed in the most significant core (node `0`) with index order
/// `(external_index, site_indices[0], right_bond)` (or
/// `(external_index, site_indices[0])` on a single-site patch). Acceptance,
/// splitting, SVD compression, and `error_estimate` treat all components
/// jointly: `error_estimate` is a per-value maximum over all components.
///
/// For `num_components == 1`, every patch's prefix, `error_estimate`, link
/// dimensions, and core payloads reproduce [`interpolate_patched_nd`] bitwise.
///
/// # Errors
/// Returns the same errors as [`interpolate_patched_nd`], plus
/// [`InterpolativeQttError::InvalidArgument`] when `num_components == 0`.
///
/// # Examples
/// ```
/// use std::convert::Infallible;
/// use tensor4all_tensorbackend::CpuBackend;
/// use tensor4all_interpolativeqtt::{interpolate_patched_nd_vector, PatchedInterpolativeOptions};
///
/// let mut backend = CpuBackend::with_threads(1)?;
/// let patches = interpolate_patched_nd_vector(
///     backend.engine_mut(),
///     |points, _exec| {
///         Ok::<_, Infallible>(
///             points
///                 .data()
///                 .chunks_exact(2)
///                 .flat_map(|p| [1.0 + p[0] + 2.0 * p[1], 3.0 - p[0]])
///                 .collect(),
///         )
///     },
///     2,
///     &[0.0, 0.0],
///     &[1.0, 1.0],
///     4,
///     3,
///     &PatchedInterpolativeOptions::default(),
/// )?;
/// assert_eq!(patches.len(), 1);
/// let ext = patches[0].external_index.clone().unwrap();
/// let mut all_indices = vec![ext];
/// all_indices.extend(patches[0].site_indices.iter().cloned());
/// assert!((patches[0].tree.evaluate_point(&all_indices, &[0, 0, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// assert!((patches[0].tree.evaluate_point(&all_indices, &[1, 0, 0, 0, 0])?.real() - 3.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn interpolate_patched_nd_vector<T, F, E>(
    engine: &mut CpuEngine,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<Vec<InterpolativePatch>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let plan = Plan::new_with_components(
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        num_components,
        true,
    )?;
    run_waves(&plan, |wave| {
        wave.into_iter()
            .map(|patch| patch_body(&plan, &evaluate, patch, engine))
            .collect()
    })
}

/// Construct patches on caller-owned lanes, sharing each lane's engine with the evaluator.
///
/// This has the same acceptance rules as [`interpolate_patched_nd`], with
/// `lanes` in place of the single execution context. The caller builds `P` engines with
/// `B` threads each and passes them through `lanes`. Both evaluation and compression use the engine of the lane that
/// pulls the box. No global backend is entered. A wave with fewer than `P`
/// boxes leaves lanes idle; the driver does not rebalance their thread budgets.
///
/// The evaluator may ignore its token, use `exec.for_ranges`/`exec.fork`, or
/// enter an external library through `exec.external`. It must be pure and
/// return the same values independent of scheduling and token width. Results
/// are merged in input order and sorted by prefix, independently of lane count.
/// Floating-point backend roundoff can matter for a decision exactly on a
/// threshold; choose tolerances with a margin above roundoff.
///
/// The `parallel` feature adds only the lane executor. Each lane's linear
/// algebra runs on tenferro's faer-backed CPU stack and stays within its `B`
/// threads, and results are bit-identical across lane layouts.
///
/// # Errors
/// Returns the same errors as [`interpolate_patched_nd`], plus
/// [`InterpolativeQttError::LaneExecution`] if the lane executor fails. In a wave with
/// several evaluator failures, the first box in canonical wave order wins.
///
/// # Examples
/// ```
/// use std::convert::Infallible;
/// use hataori_tenferro::TenferroLanes;
/// use tensor4all_tensorbackend::CpuBackend;
/// use tensor4all_interpolativeqtt::{interpolate_patched_nd_on_lanes,
///     PatchedInterpolativeOptions};
/// let engines = (0..2).map(|_| CpuBackend::with_threads(2).map(|b| b.into_engine()))
///     .collect::<Result<Vec<_>, _>>()?;
/// let mut lanes = TenferroLanes::new(engines)?;
/// let patches = interpolate_patched_nd_on_lanes(&mut lanes,
///     |p, _exec| Ok::<_, Infallible>(p.data().iter().map(|x| 1.0 + x).collect()),
///     &[0.0], &[1.0], 4, 3, &PatchedInterpolativeOptions::default())?;
/// assert_eq!(patches.len(), 1);
/// assert!((patches[0].tree.evaluate_point(&patches[0].site_indices, &[0; 4])?.real() - 1.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "parallel")]
pub fn interpolate_patched_nd_on_lanes<T, F, E>(
    lanes: &mut hataori_tenferro::TenferroLanes,
    evaluate: F,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<Vec<InterpolativePatch>>
where
    T: InterpolativeScalar + Send + Sync,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E> + Sync,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    interpolate_patched_nd_on_lanes_impl(
        lanes,
        evaluate,
        1,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        false,
    )
}

/// Construct vector-valued patches on caller-owned lanes, sharing each lane's
/// engine with the evaluator.
///
/// This is the lane-parallel counterpart of [`interpolate_patched_nd_vector`],
/// with the same lane execution contract as [`interpolate_patched_nd_on_lanes`].
/// Every returned patch carries the same shared `external_index: Some(ext)` of
/// dimension `num_components` in its most significant core (node `0`).
///
/// # Errors
/// Returns the same errors as [`interpolate_patched_nd_vector`], plus
/// [`InterpolativeQttError::LaneExecution`] if the lane executor fails.
///
/// # Examples
/// ```
/// use std::convert::Infallible;
/// use hataori_tenferro::TenferroLanes;
/// use tensor4all_tensorbackend::CpuBackend;
/// use tensor4all_interpolativeqtt::{
///     interpolate_patched_nd_vector_on_lanes, PatchedInterpolativeOptions,
/// };
///
/// let engines = (0..2)
///     .map(|_| CpuBackend::with_threads(2).map(|b| b.into_engine()))
///     .collect::<Result<Vec<_>, _>>()?;
/// let mut lanes = TenferroLanes::new(engines)?;
/// let patches = interpolate_patched_nd_vector_on_lanes(
///     &mut lanes,
///     |p, _exec| Ok::<_, Infallible>(p.data().iter().flat_map(|&x| [1.0 + x, 2.0 - x]).collect()),
///     2,
///     &[0.0],
///     &[1.0],
///     4,
///     3,
///     &PatchedInterpolativeOptions::default(),
/// )?;
/// assert_eq!(patches.len(), 1);
/// let mut all_indices = vec![patches[0].external_index.clone().unwrap()];
/// all_indices.extend(patches[0].site_indices.iter().cloned());
/// assert!((patches[0].tree.evaluate_point(&all_indices, &[0, 0, 0, 0, 0])?.real() - 1.0).abs() < 1e-10);
/// assert!((patches[0].tree.evaluate_point(&all_indices, &[1, 0, 0, 0, 0])?.real() - 2.0).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
pub fn interpolate_patched_nd_vector_on_lanes<T, F, E>(
    lanes: &mut hataori_tenferro::TenferroLanes,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<Vec<InterpolativePatch>>
where
    T: InterpolativeScalar + Send + Sync,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E> + Sync,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    interpolate_patched_nd_on_lanes_impl(
        lanes,
        evaluate,
        num_components,
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        true,
    )
}

#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn interpolate_patched_nd_on_lanes_impl<T, F, E>(
    lanes: &mut hataori_tenferro::TenferroLanes,
    evaluate: F,
    num_components: usize,
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    polynomial_degree: usize,
    options: &PatchedInterpolativeOptions,
    attach_external: bool,
) -> Result<Vec<InterpolativePatch>>
where
    T: InterpolativeScalar + Send + Sync,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E> + Sync,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let plan = Plan::new_with_components(
        lower,
        upper,
        num_bits,
        polynomial_degree,
        options,
        num_components,
        attach_external,
    )?;
    run_waves(&plan, |wave| {
        // Keep typed errors as ordered output values, so no source is erased by
        // the scheduler and failure selection is independent of completion order.
        hataori::map_in_lanes(lanes, wave, |patch, engine| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                Ok::<_, std::convert::Infallible>(patch_body(&plan, &evaluate, patch, engine))
            })
        })
        .map_err(InterpolativeQttError::LaneExecution)?
        .into_iter()
        .collect()
    })
}

struct Plan<'a, T: InterpolativeScalar> {
    domain: NInterval,
    num_bits: usize,
    max_depth: usize,
    site_dim: usize,
    num_components: usize,
    external_index: Option<DynIndex>,
    basis: LagrangePolynomials,
    /// Per-axis validation coordinates in `[0, 1]`, increasing.
    test_points_1d: Vec<f64>,
    num_test_points: usize,
    /// Chebyshev nodes of one interval, `(degree + 1)^D`.
    num_nodes: usize,
    /// One axis of the tensor-product stencil, shape `[2 * order, order]`.
    weights: Matrix<T>,
    /// Built by the first box that is compressed, then shared by all boxes.
    tail: OnceLock<ConstantTail>,
    options: &'a PatchedInterpolativeOptions,
}

#[derive(Debug)]
struct BoxSpec {
    domain: NInterval,
    prefix: Vec<Vec<usize>>,
    depth: usize,
}

#[derive(Debug)]
struct PatchOutcome {
    spec: BoxSpec,
    /// `None` if the interpolation error alone forces a split. Only a box below
    /// the depth limit may report it.
    patch: Option<InterpolativePatch>,
}

impl<T: InterpolativeScalar> Plan<'_, T> {
    #[cfg_attr(
        not(any(test, feature = "hataori-mpi", feature = "hataori-mpi-rsmpi-rt")),
        allow(dead_code)
    )]
    fn new<'a>(
        lower: &[f64],
        upper: &[f64],
        num_bits: usize,
        degree: usize,
        options: &'a PatchedInterpolativeOptions,
    ) -> Result<Plan<'a, T>> {
        Self::new_with_components(lower, upper, num_bits, degree, options, 1, false)
    }

    fn new_with_components<'a>(
        lower: &[f64],
        upper: &[f64],
        num_bits: usize,
        degree: usize,
        options: &'a PatchedInterpolativeOptions,
        num_components: usize,
        attach_external: bool,
    ) -> Result<Plan<'a, T>> {
        validate(lower, upper, num_bits, degree, options)?;
        if num_components == 0 {
            return Err(invalid_argument("num_components must be at least 1"));
        }
        let ndims = lower.len();
        let site_dim = 1usize
            .checked_shl(ndims as u32)
            .ok_or_else(|| invalid_argument("too many dimensions for a fused site"))?;
        let fused_site_dim = checked_product(num_components, site_dim)?;
        let order = degree
            .checked_add(1)
            .ok_or_else(|| invalid_argument("degree overflows"))?;
        let tests = order
            .checked_mul(2)
            .ok_or_else(|| invalid_argument("validation order overflows"))?;
        let basis_dim = checked_power(order, ndims)?;
        let test_dim = checked_power(tests, ndims)?;
        let stencil_len = checked_product(order, tests)?;
        checked_product(
            num_components,
            checked_product(test_dim, std::mem::size_of::<T>())?,
        )?;
        checked_product(stencil_len, std::mem::size_of::<T>())?;
        let center_elements = checked_product(site_dim, checked_product(basis_dim, basis_dim)?)?;
        checked_product(center_elements, std::mem::size_of::<T>())?;
        let first_elements = checked_product(fused_site_dim, basis_dim)?;
        checked_product(first_elements, std::mem::size_of::<T>())?;
        checked_product(
            test_dim,
            checked_product(ndims, std::mem::size_of::<f64>())?,
        )?;
        let basis = get_chebyshev_grid(degree)?;
        let test_points_1d = dense_test_points(order)?;
        let mut weights = Vec::with_capacity(stencil_len);
        for alpha in 0..order {
            for &point in &test_points_1d {
                weights.push(T::from_f64(basis.evaluate(alpha, point)?));
            }
        }
        Ok(Plan {
            domain: NInterval::new(lower, upper)?,
            num_bits,
            max_depth: options.max_depth.unwrap_or(num_bits - 1),
            site_dim,
            num_components,
            external_index: attach_external.then(|| DynIndex::new_dyn(num_components)),
            basis,
            test_points_1d,
            num_test_points: test_dim,
            num_nodes: basis_dim,
            weights: Matrix::from_col_major_vec(tests, order, weights),
            tail: OnceLock::new(),
            options,
        })
    }

    /// The constant tail for up to `num_bits - 1` sites.
    ///
    /// Lanes that need it at the same time may each build it, and all but one
    /// result is dropped. Holding a lock across the engine work instead could
    /// block a thread on its own lock if the lane executor steals work.
    fn constant_tail(&self, session: &mut Session<'_>) -> Result<&ConstantTail> {
        if let Some(tail) = self.tail.get() {
            return Ok(tail);
        }
        let ndims = self.domain.ndims();
        let tail = ConstantTail::build::<T>(&self.basis, ndims, self.num_bits - 1, session)?;
        Ok(self.tail.get_or_init(|| tail))
    }

    /// Uncompressed train of a box from the node values of its children, in
    /// child order. The orthogonality center is node 0.
    fn refined_train(
        &self,
        children: &[(NInterval, Vec<T>)],
        remaining: usize,
        session: &mut Session<'_>,
    ) -> Result<InterpolativeQtt> {
        let components = self.num_components;
        let first_dim = components * self.site_dim;
        let mut first = Vec::with_capacity(checked_product(first_dim, self.num_nodes)?);
        for channel in 0..self.num_nodes {
            for (_, values) in children {
                first.extend_from_slice(&values[channel * components..][..components]);
            }
        }
        self.constant_tail(session)?
            .train(first, first_dim, remaining, session)
    }

    /// Apply the Kronecker stencil without forming its dense product.
    fn apply_stencil(&self, values: &[T], session: &mut Session<'_>) -> Result<Vec<T>> {
        apply_stencil_vector(
            std::slice::from_ref(&self.weights),
            self.basis.len(),
            self.domain.ndims(),
            self.num_components,
            values,
            session,
        )
    }
}

fn run_waves<T: InterpolativeScalar>(
    plan: &Plan<'_, T>,
    mut run: impl FnMut(Vec<BoxSpec>) -> Result<Vec<PatchOutcome>>,
) -> Result<Vec<InterpolativePatch>> {
    let mut state = WaveState::new(plan);
    while !state.wave.is_empty() {
        let results = run(std::mem::take(&mut state.wave))?;
        state.advance(plan, results)?;
    }
    Ok(state.finish())
}

/// Shared breadth-first acceptance and splitting, owned by the MPI root only.
struct WaveState {
    wave: Vec<BoxSpec>,
    accepted: Vec<InterpolativePatch>,
}

impl WaveState {
    fn new<T: InterpolativeScalar>(plan: &Plan<'_, T>) -> Self {
        Self {
            wave: vec![BoxSpec {
                domain: plan.domain.clone(),
                prefix: vec![vec![]; plan.domain.ndims()],
                depth: 0,
            }],
            accepted: Vec::new(),
        }
    }

    fn advance<T: InterpolativeScalar>(
        &mut self,
        plan: &Plan<'_, T>,
        results: Vec<PatchOutcome>,
    ) -> Result<()> {
        let mut next = Vec::new();
        let mut leaves = self
            .accepted
            .len()
            .checked_add(results.len())
            .ok_or_else(|| invalid_argument("patch count overflows"))?;
        for PatchOutcome { spec, patch } in results {
            if let Some(patch) = patch {
                let rank = patch.tree.link_dims().into_iter().max().unwrap_or(1);
                if patch.error_estimate <= plan.options.tolerance
                    && plan.options.max_bond_dim.is_none_or(|cap| rank <= cap)
                {
                    self.accepted.push(patch);
                    continue;
                }
                if spec.depth >= plan.max_depth {
                    return Err(InterpolativeQttError::NotConverged {
                        prefix: patch.prefix,
                        error_estimate: patch.error_estimate,
                        rank,
                    });
                }
            }
            leaves = leaves
                .checked_add(plan.site_dim - 1)
                .ok_or_else(|| invalid_argument("patch count overflows"))?;
            if leaves > plan.options.max_patches {
                return Err(InterpolativeQttError::PatchLimit {
                    limit: plan.options.max_patches,
                });
            }
            let children = spec.domain.split()?;
            for (mask, domain) in children.into_iter().enumerate() {
                let mut prefix = spec.prefix.clone();
                for (axis, bits) in prefix.iter_mut().enumerate() {
                    bits.push((mask >> axis) & 1);
                }
                next.push(BoxSpec {
                    domain,
                    prefix,
                    depth: spec.depth + 1,
                });
            }
        }
        next.sort_by(|a, b| a.prefix.cmp(&b.prefix));
        self.wave = next;
        Ok(())
    }

    fn finish(mut self) -> Vec<InterpolativePatch> {
        self.accepted.sort_by(|a, b| a.prefix.cmp(&b.prefix));
        self.accepted
    }
}

fn patch_body<T, F, E>(
    plan: &Plan<'_, T>,
    evaluate: &F,
    patch: BoxSpec,
    engine: &mut CpuEngine,
) -> Result<PatchOutcome>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let remaining = plan.num_bits - patch.depth;
    // Chebyshev node values of each immediate child, in split order.
    let mut children: Vec<(NInterval, Vec<T>)> = Vec::new();
    let mut last_site = None;
    let mut interpolation_error = 0.0_f64;
    if remaining == 1 {
        let pieces = patch.domain.split()?;
        let points: Vec<_> = pieces
            .iter()
            .flat_map(|piece| piece.start().iter().copied())
            .collect();
        let shape = [patch.domain.ndims(), pieces.len()];
        let points =
            ColMajorArrayRef::new(&points, &shape).map_err(|e| invalid_argument(e.to_string()))?;
        let values = sample_components(evaluate, engine, points, plan.num_components)?;
        last_site = Some(ColMajorArray::new(
            values,
            vec![1, plan.num_components * plan.site_dim, 1],
        )?);
    } else {
        for interval in patch.domain.split()? {
            let nodes = (plan.basis.grid(), plan.num_nodes);
            let tests = (plan.test_points_1d.as_slice(), plan.num_test_points);
            let values = sample_grid(plan, evaluate, engine, &interval, nodes)?;
            let reference = sample_grid(plan, evaluate, engine, &interval, tests)?;
            let predictions = plan.apply_stencil(&values, &mut Session::new(engine))?;
            for (&prediction, &target) in predictions.iter().zip(&reference) {
                let residual = (prediction - target).abs_val();
                if !residual.is_finite() {
                    return Err(InterpolativeQttError::NonFinite);
                }
                interpolation_error = interpolation_error.max(residual);
            }
            children.push((interval, values));
        }
    }
    // Compression only adds to the error, so this box must split. At the depth
    // limit it goes on, to report its compressed rank and full error.
    if interpolation_error > plan.options.tolerance && patch.depth < plan.max_depth {
        return Ok(PatchOutcome {
            spec: patch,
            patch: None,
        });
    }
    // The discarded Frobenius weight covers the whole patch tensor and grows
    // with its grid size, so it is not comparable with the per-value tolerance.
    // Measure the change per value on the train actually returned instead.
    let mut session = Session::new(engine);
    let (tree, mut site_indices) = match last_site {
        Some(core) => TreeTN::from_chain_cores(vec![core])?,
        None => plan.refined_train(&children, remaining, &mut session)?,
    };
    let mut tree =
        tree.compress_chain_on_session(plan.options.compression_tolerance, None, &mut session)?;
    let error_estimate = if remaining == 1 {
        // A one-site train has no bond to truncate.
        interpolation_error
    } else {
        interpolation_error
            + compression_change(
                plan,
                &patch.domain,
                &children,
                &tree,
                &site_indices,
                &mut session,
            )?
    };
    if !error_estimate.is_finite() {
        return Err(InterpolativeQttError::NonFinite);
    }
    if let Some(ext) = &plan.external_index {
        unfuse_external_index::<T>(&mut tree, &mut site_indices, ext, plan.site_dim)?;
    }
    Ok(PatchOutcome {
        patch: Some(InterpolativePatch {
            prefix: patch.prefix.clone(),
            tree,
            site_indices,
            external_index: plan.external_index.clone(),
            error_estimate,
        }),
        spec: patch,
    })
}

/// Sample the tensor-product grid of `count` points that the per-axis
/// coordinates `grid` (in `[0, 1]`) span on `interval`.
fn sample_grid<T, F, E>(
    plan: &Plan<'_, T>,
    evaluate: &F,
    engine: &mut CpuEngine,
    interval: &NInterval,
    (grid, count): (&[f64], usize),
) -> Result<Vec<T>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let points = interval_points(interval, grid)?;
    let shape = [interval.ndims(), count];
    let points =
        ColMajorArrayRef::new(&points, &shape).map_err(|e| invalid_argument(e.to_string()))?;
    sample_components(evaluate, engine, points, plan.num_components)
}

/// Per-axis grid indices of an `L`-site patch at which compression is checked.
///
/// When the axis has at most `2 * validation` points, every index is returned.
/// Otherwise each of the two child halves contributes the indices nearest to
/// the validation coordinates mapped onto that half, so both child boundaries
/// (including the patch midpoint, where the child interpolants meet) and the
/// child interiors are sampled. The result is sorted and unique.
fn compression_check_indices(test_points_1d: &[f64], sites: usize) -> Vec<u64> {
    // INVARIANT: 1 <= sites <= 52 (validated num_bits), so grid indices fit in
    // u64 and are exactly representable in f64.
    let size = 1u64 << sites;
    if size <= 2 * test_points_1d.len() as u64 {
        return (0..size).collect();
    }
    let half = size / 2;
    let last = (half - 1) as f64;
    let mut indices: Vec<u64> = [0, half]
        .iter()
        .flat_map(|&offset| {
            test_points_1d
                .iter()
                .map(move |&t| offset + (t * last).round() as u64)
        })
        .collect();
    indices.dedup();
    indices
}

/// Maximum `|compressed train - interpolant|` over the grid points from
/// [`compression_check_indices`] on every axis.
///
/// Every box of the patch driver is safe, so the uncompressed multiscale train
/// equals, at each grid point, the Chebyshev interpolant of the immediate child
/// that owns the point. The points of one child form a tensor-product grid, so
/// its interpolant is applied one axis at a time.
fn compression_change<T: InterpolativeScalar>(
    plan: &Plan<'_, T>,
    domain: &NInterval,
    children: &[(NInterval, Vec<T>)],
    compressed: &TreeTN<IdxTensor, usize>,
    site_indices: &[DynIndex],
    session: &mut Session<'_>,
) -> Result<f64> {
    let sites = site_indices.len();
    let ndims = domain.ndims();
    // Match sampled node sets to children by their exact intervals: the
    // assembly splits this domain with the same `NInterval::split`, and every
    // box of the driver is safe, so each child was sampled exactly once.
    let pieces = domain.split()?;
    let node_values: Vec<&[T]> = pieces
        .iter()
        .map(|piece| {
            children
                .iter()
                .find(|(interval, _)| interval == piece)
                .map(|(_, values)| values.as_slice())
                .unwrap_or_else(|| {
                    tensor4all_tensorbackend::invariant_violated(
                        "patched compression check",
                        "a child box was not sampled on its Chebyshev nodes",
                    )
                })
        })
        .collect();
    let axis = compression_check_indices(&plan.test_points_1d, sites);
    let num_components = plan.num_components;
    let eval_count = checked_product(num_components, checked_power(axis.len(), ndims)?)?;
    checked_product(
        eval_count,
        checked_product(sites, std::mem::size_of::<usize>())?,
    )?;
    checked_product(eval_count, std::mem::size_of::<T>())?;
    // Both halves of the axis hold the same local positions, so one stencil
    // serves every child and every axis.
    let halves = axis.split_at(axis.len() / 2);
    let points = halves.0.len();
    let size = (1u64 << (sites - 1)) as f64;
    let mut weights = Vec::with_capacity(checked_product(points, plan.basis.len())?);
    for alpha in 0..plan.basis.len() {
        for &k in halves.0 {
            weights.push(T::from_f64(plan.basis.evaluate(alpha, k as f64 / size)?));
        }
    }
    let weights = Matrix::from_col_major_vec(points, plan.basis.len(), weights);
    let child_points = product_indices(points, ndims, checked_power(points, ndims)?);
    let mut interpolants = Vec::with_capacity(eval_count);
    let mut indices = Vec::with_capacity(checked_product(sites, eval_count)?);
    let mut quantics = vec![0usize; sites];
    for (child, values) in node_values.into_iter().enumerate() {
        interpolants.extend(apply_stencil_vector(
            std::slice::from_ref(&weights),
            plan.basis.len(),
            ndims,
            num_components,
            values,
            session,
        )?);
        for multi in &child_points {
            for (level, site) in quantics.iter_mut().enumerate() {
                let shift = sites - 1 - level;
                *site = multi
                    .iter()
                    .enumerate()
                    .map(|(d, &i)| {
                        let half = if (child >> d) & 1 == 0 {
                            halves.0
                        } else {
                            halves.1
                        };
                        (((half[i] >> shift) & 1) as usize) << d
                    })
                    .sum::<usize>();
            }
            for comp in 0..num_components {
                indices.push(comp + num_components * quantics[0]);
                indices.extend_from_slice(&quantics[1..]);
            }
        }
    }
    let shape = [sites, eval_count];
    let indices = ColMajorArrayRef::new(&indices, &shape)?;
    let mut evaluator =
        TreeTNCachedEvaluator::new(compressed, site_indices, CachedEvaluatorOptions::default())?;
    let values = evaluator.evaluate_batched_typed_on_session::<T>(
        session,
        indices,
        EvaluationHint::default(),
    )?;
    values
        .into_iter()
        .zip(interpolants)
        .try_fold(0.0_f64, |worst, (value, interpolant)| {
            let residual = (value - interpolant).abs_val();
            if !residual.is_finite() {
                return Err(InterpolativeQttError::NonFinite);
            }
            Ok(worst.max(residual))
        })
}

/// Apply a one-axis tensor-product stencil along every axis of `values`,
/// without forming the dense Kronecker product.
///
/// `values` stores `num_components` values per node column-major as
/// `[num_components, order_0, ..., order_{D-1}]`. `weights` holds one
/// `[tests, order]` matrix per contracted axis, in axis order, or exactly one
/// matrix that every axis shares. Returns `[num_components, tests_0, ..., tests_{D-1}]`
/// (component index fastest). When `num_components == 1`, skips the initial
/// transpose and reproduces the scalar path bitwise.
pub(crate) fn apply_stencil_vector<T: InterpolativeScalar>(
    weights: &[Matrix<T>],
    order: usize,
    ndims: usize,
    num_components: usize,
    values: &[T],
    session: &mut Session<'_>,
) -> Result<Vec<T>> {
    let mut values = if num_components > 1 {
        let node_dim = values.len() / num_components;
        let matrix = Matrix::from_col_major_vec(num_components, node_dim, values.to_vec());
        tensor4all_tensorbackend::transpose(&matrix).into_col_major_vec()
    } else {
        values.to_vec()
    };
    for axis in 0..ndims {
        // The current axis is first (contiguous). Rotate its new test axis
        // to the end, exposing the next node axis for the next GEMM.
        // After D rotations the original component-fastest, axis-zero-next order is restored.
        let columns = values.len() / order;
        let input = Matrix::from_col_major_vec(order, columns, values);
        let weights = weights.get(axis).unwrap_or(&weights[0]);
        let output = session.mat_mul(weights, &input)?;
        values = tensor4all_tensorbackend::transpose(&output).into_col_major_vec();
    }
    Ok(values)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample<T, F, E>(
    evaluate: &F,
    engine: &mut CpuEngine,
    points: ColMajorArrayRef<'_, f64>,
) -> Result<Vec<T>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    sample_components(evaluate, engine, points, 1)
}

pub(crate) fn sample_components<T, F, E>(
    evaluate: &F,
    engine: &mut CpuEngine,
    points: ColMajorArrayRef<'_, f64>,
    num_components: usize,
) -> Result<Vec<T>>
where
    T: InterpolativeScalar,
    F: Fn(ColMajorArrayRef<'_, f64>, Exec<'_>) -> std::result::Result<Vec<T>, E>,
    E: Into<Box<dyn Error + Send + Sync>>,
{
    let expected = checked_product(num_components, points.shape()[1])?;
    let values = engine
        .with_exec(|exec| evaluate(points, exec.token()))
        .map_err(|e| InterpolativeQttError::Execution {
            source: Box::new(e),
        })?
        .map_err(|e| InterpolativeQttError::Evaluation { source: e.into() })?;
    if values.len() != expected {
        return Err(InterpolativeQttError::BatchLength {
            expected,
            actual: values.len(),
        });
    }
    if values.iter().any(|x| !x.abs_val().is_finite()) {
        return Err(InterpolativeQttError::NonFinite);
    }
    Ok(values)
}

pub(crate) fn checked_product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid_argument("interpolation shape or byte count overflows"))
}

pub(crate) fn checked_power(base: usize, exponent: usize) -> Result<usize> {
    (0..exponent).try_fold(1, |n, _| checked_product(n, base))
}

pub(crate) fn product_indices(base: usize, ndims: usize, count: usize) -> Vec<Vec<usize>> {
    (0..count)
        .map(|mut flat| {
            (0..ndims)
                .map(|_| {
                    let i = flat % base;
                    flat /= base;
                    i
                })
                .collect()
        })
        .collect()
}

fn validate(
    lower: &[f64],
    upper: &[f64],
    num_bits: usize,
    degree: usize,
    options: &PatchedInterpolativeOptions,
) -> Result<()> {
    if lower.is_empty() || lower.len() != upper.len() || lower.len() >= usize::BITS as usize {
        return Err(invalid_argument(
            "bounds must have equal nonzero dimension below usize::BITS",
        ));
    }
    if lower
        .iter()
        .zip(upper)
        .any(|(&a, &b)| !a.is_finite() || !b.is_finite() || a >= b || !(b - a).is_finite())
    {
        return Err(invalid_argument(
            "bounds must be finite, strictly increasing and have finite lengths",
        ));
    }
    if num_bits == 0 || num_bits > 52 || degree == 0 {
        return Err(invalid_argument(
            "num_bits must be in 1..=52 and polynomial_degree at least one",
        ));
    }
    let grid_scale = 2.0_f64.powi(num_bits as i32);
    if lower.iter().zip(upper).any(|(&a, &b)| {
        let step = (b - a) / grid_scale;
        step == 0.0 || a + step <= a || b - step >= b
    }) {
        return Err(invalid_argument(
            "quantics grid spacing is not representable; reduce num_bits or rescale bounds",
        ));
    }
    if options.max_depth.is_some_and(|d| d >= num_bits)
        || options.max_bond_dim == Some(0)
        || options.max_patches == 0
    {
        return Err(invalid_argument(
            "max_depth must be below num_bits and resource limits must be positive",
        ));
    }
    if [options.tolerance, options.compression_tolerance]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(invalid_argument(
            "tolerances must be finite and nonnegative",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(any(feature = "hataori-mpi", feature = "hataori-mpi-rsmpi-rt"))]
pub(crate) mod mpi;
