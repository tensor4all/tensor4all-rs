//! Linear equation solver for Tree Tensor Networks (V_in = V_out case).
//!
//! This module provides the `square_linsolve` function for solving linear systems
//! of the form `(a₀ + a₁ * A) * x = b` where A is a TTN operator and x, b are TTN states,
//! and the input and output spaces are the same (V_in = V_out).
//!
//! # Algorithm
//!
//! The algorithm uses alternating updates (sweeping) similar to DMRG:
//! 1. Position environments to expose a local region
//! 2. Solve the local linear problem with GMRES (default), CG, or BiCGSTAB
//! 3. Move the center by exact QR (one-site ALS), or split by SVD (two-site MALS)
//! 4. Update environment caches
//!
//! # Inspired By
//!
//! This implementation is inspired by:
//! - [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl) - Core algorithm structure
//! - [KrylovKit.jl](https://github.com/Jutho/KrylovKit.jl) - Krylov solver integration pattern
//!
//! # References
//!
//! - Phys. Rev. B 72, 180403 (2005) - Noise term technique (not implemented in initial version)

pub(crate) mod local_linop;
mod pow2_scaling;
mod probe;
mod projected_state;
mod updater;

use crate::error::TreeTNOperationError;
pub use projected_state::ProjectedState;
use updater::SessionSquareLinsolveUpdater;
pub use updater::{LinsolveVerifyReport, NodeVerifyDetail, SquareLinsolveUpdater};

use std::hash::Hash;

use anyhow::{bail, Context, Result};

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, IndexLike, TensorLike, TensorVectorSpace};
use tensor4all_tensorbackend::explicit::Session;

use crate::linsolve::common::LinsolveOptions;
use crate::operator::{
    apply_linear_operator, apply_linear_operator_on_session, ApplyOptions, IndexMapping,
    LinearOperator,
};
use crate::{
    apply_local_update_sweep, CanonicalizationOptions, LocalUpdateStep, LocalUpdateSweepPlan,
    TreeTN,
};

/// Result of square_linsolve operation.
#[derive(Debug, Clone)]
pub struct SquareLinsolveResult<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// The solution TreeTN
    pub solution: TreeTN<T, V>,
    /// Number of sweeps performed
    pub sweeps: usize,
    /// Final residual estimate.
    ///
    /// With [`ResidualCheck::Full`](crate::ResidualCheck::Full) this is the
    /// relative residual norm `||(a0 I + a1 A)x - b|| / ||b||`; for an RHS with
    /// zero norm it is the absolute residual norm. With
    /// [`ResidualCheck::RandomProbe`](crate::ResidualCheck::RandomProbe) it is
    /// the maximum random-probe ratio over the requested samples, which is an
    /// estimator rather than a bound.
    pub residual: Option<f64>,
    /// Converged flag.
    ///
    /// With [`ResidualCheck::RandomProbe`](crate::ResidualCheck::RandomProbe)
    /// this is `residual < tol` for the probe's tolerance, not the per-sweep
    /// verdict: if [`LinsolveOptions::convergence_tol`] is also set, a solve that
    /// early-stopped on the full residual can still be reported as not
    /// converged (and the reported `residual` is the probe value).
    pub converged: bool,
}

/// Validate that operator, rhs, and init have compatible structures for linsolve.
///
/// Checks:
/// 1. Operator can act on init (same topology)
/// 2. Result of operator action has compatible site dimensions with rhs
fn validate_linsolve_inputs<T, V>(
    operator: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    init: &TreeTN<T, V>,
) -> Result<()>
where
    T: TensorLike,
    <T::Index as tensor4all_core::IndexLike>::Id:
        Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let init_network = init.site_index_network();
    let op_network = operator.site_index_network();
    let rhs_network = rhs.site_index_network();

    if rhs_network.node_count() == 0 {
        bail!("square_linsolve requires a nonempty network");
    }

    // Check 1: Operator can act on init
    let result_network = init_network
        .apply_operator_topology(op_network)
        .map_err(|e| anyhow::anyhow!("Operator cannot act on init: {}", e))?;

    // Check 2: Result has compatible dimensions with rhs
    if !result_network.compatible_site_dimensions(rhs_network) {
        return Err(anyhow::anyhow!(
            "Result of operator action is not compatible with RHS"
        ));
    }

    Ok(())
}

fn validate_square_linsolve_call<T, V>(
    operator: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    init: &TreeTN<T, V>,
    options: &LinsolveOptions,
    input_mapping: &Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
    output_mapping: &Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
) -> std::result::Result<(), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    options
        .validate_update_mode()
        .map_err(TreeTNOperationError::invalid_configuration)?;
    options
        .validate_convergence_tol()
        .map_err(TreeTNOperationError::invalid_configuration)?;
    options
        .residual_check
        .validate()
        .map_err(|error| TreeTNOperationError::invalid_configuration(anyhow::Error::new(error)))?;
    tensor4all_core::validate_svd_truncation_options(
        options.truncation.max_bond_dim(),
        options.truncation.svd_policy(),
    )
    .map_err(|error| TreeTNOperationError::invalid_configuration(anyhow::Error::new(error)))?;
    options.validate_local_solver()?;
    if input_mapping.is_some() != output_mapping.is_some() {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!("input_mapping and output_mapping must both be Some or both be None"),
        ));
    }
    validate_linsolve_inputs(operator, rhs, init)?;
    validate_single_precision_coefficients(&[operator, rhs, init], &options.a0, &options.a1)?;
    if options.nsite == 2 && rhs.node_count() < 2 {
        return Err(TreeTNOperationError::invalid_configuration(anyhow::anyhow!(
            "square_linsolve requires at least two sites with nsite=2; use nsite=1 for a single-node solve"
        )));
    }
    Ok(())
}

/// Solve the linear system `(a₀ + a₁ * H) |x⟩ = |b⟩` for TreeTN.
///
/// This solver is for the square case where V_in = V_out (input and output spaces are the same).
/// Use [`LinsolveOptions::with_nsite(1)`](LinsolveOptions::with_nsite) for one-site
/// ALS, which optimizes one tensor at a time and transports the center by exact
/// QR. Without enrichment its bond dimensions cannot grow, so insufficient
/// initial ranks can prevent convergence; enable
/// [`LinsolveOptions::with_enrichment`] to grow bonds from the local residual
/// (see [`ResidualEnrichment`](crate::ResidualEnrichment)). Redundant
/// dimensions may shrink during QR. Explicit bond caps and SVD policies are
/// rejected in this mode. The default two-site MALS mode
/// can adapt ranks using SVD. A single-node network requires one-site mode.
///
/// [`LinsolveOptions::with_local_solver`] selects GMRES (default), CG, or
/// BiCGSTAB. CG requires the effective operator `a0 I + a1 H` to be Hermitian
/// positive-definite. Core errors propagate; a breakdown never triggers fallback.
/// Local nonconvergence returns the best local iterate and the outer true
/// residual controls sweep convergence.
///
/// # Arguments
///
/// * `operator` - The operator H as a TreeTN (must have compatible structure with `rhs`)
/// * `rhs` - The right-hand side |b⟩ as a TreeTN
/// * `init` - Initial guess for |x⟩
/// * `center` - Node to use as sweep center
/// * `options` - Solver options
/// * `input_mapping` - Optional per-node mapping from state site index to operator input index.
///
///   Required when the operator (MPO) uses internal indices distinct from the state's site indices.
/// * `output_mapping` - Optional per-node mapping from state site index to operator output index.
///
///   Required when the operator (MPO) uses internal indices distinct from the state's site indices.
///
/// # Returns
///
/// The solution TreeTN, or an error if solving fails.
///
/// # Errors
///
/// Invalid options are always errors; no value is clamped. Before any sweep or
/// shortcut, [`TreeTNOperationError::InvalidConfiguration`] is returned when
/// - `nsite` is not 1 or 2, or one-site mode has a bond cap or SVD policy;
/// - `convergence_tol` is negative or not finite;
/// - `max_bond_dim` is zero or the SVD policy threshold is negative or not
///   finite;
/// - `residual_check` is `RandomProbe` with `rank = 0`, `samples = 0`, or a
///   `tol` that is negative or not finite;
/// - [`LinsolveOptions::validate_local_solver`] rejects the coefficients or the
///   local solver options (a non-finite `a0` or `a1`, `a0 = a1 = 0`, invalid
///   active GMRES controls, changed `gmres_*` controls with CG or BiCGSTAB,
///   invalid native CG/BiCGSTAB options);
/// - only one of `input_mapping` and `output_mapping` is provided;
/// - two-site mode is requested for a single-node network.
///
/// Also before any sweep, [`TreeTNOperationError`] is returned when
/// - the network is empty, the operator cannot act on `init`, or its result is
///   incompatible with `rhs`;
/// - a node of `operator`, `rhs` or `init` is single precision and `a0` or `a1`
///   is outside the `f32` range (an `InvalidConfiguration`), since `scale`
///   converts them to the storage precision;
/// - the identity-only closed form needs a factor of `1 / a0` outside the `f32`
///   range for a network with a single-precision node;
/// - `a0` is zero and the operator term is zero (`a1 = 0` or a zero operator),
///   so the system is singular.
///
/// During the solve it is returned when the initial guess cannot be
/// canonicalized, the sweep plan cannot be built, or an update or residual
/// evaluation fails. Local solver failures carry the
/// [`tensor4all_core::krylov::KrylovError`] in the source chain:
/// `InvalidOptions` for a GMRES restart length whose Krylov workspace cannot be
/// allocated or a CG/BiCGSTAB stopping threshold that overflows,
/// `NonHermitian` and `NonPositiveCurvature` from CG, `NumericalBreakdown` from
/// CG or BiCGSTAB, and `Operation` from any solver when the local operator or a
/// tensor operation fails. No other solver is tried.
///
/// Reaching the sweep limit without meeting `convergence_tol`, including local
/// solves that exhaust their iteration budgets, returns `converged = false`,
/// not an error.
///
/// # Example
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{square_linsolve, IndexMapping, LinsolveOptions, TreeTN};
///
/// # fn main() -> anyhow::Result<()> {
/// let phys_dim = 2usize;
/// let s0 = DynIndex::new_dyn(phys_dim);
/// let s1 = DynIndex::new_dyn(phys_dim);
/// let b01 = DynIndex::new_dyn(phys_dim);
///
/// // Right-hand side |b>: a two-site state with bond dimension two.
/// let mut rhs = TreeTN::<IdxTensor, usize>::new();
/// let a = IdxTensor::from_dense(
///     vec![s0.clone(), b01.clone()],
///     vec![1.0_f64, 0.0, 0.0, 2.0],
/// )?;
/// let b = IdxTensor::from_dense(
///     vec![b01.clone(), s1.clone()],
///     vec![3.0_f64, 0.0, 0.0, 4.0],
/// )?;
/// let n0 = rhs.add_tensor(0, a)?;
/// let n1 = rhs.add_tensor(1, b)?;
/// rhs.connect(n0, &b01, n1, &b01)?;
///
/// // Identity MPO with internal input/output indices and a dim-1 bond.
/// let s0_in = DynIndex::new_dyn(phys_dim);
/// let s1_in = DynIndex::new_dyn(phys_dim);
/// let s0_out = DynIndex::new_dyn(phys_dim);
/// let s1_out = DynIndex::new_dyn(phys_dim);
/// let m_bond = DynIndex::new_dyn(1);
/// let mut id = vec![0.0_f64; phys_dim * phys_dim];
/// for i in 0..phys_dim {
///     id[i * phys_dim + i] = 1.0;
/// }
/// let mut operator = TreeTN::<IdxTensor, usize>::new();
/// let t0 = IdxTensor::from_dense(
///     vec![s0_out.clone(), s0_in.clone(), m_bond.clone()],
///     id.clone(),
/// )?;
/// let t1 = IdxTensor::from_dense(
///     vec![m_bond.clone(), s1_out.clone(), s1_in.clone()],
///     id.clone(),
/// )?;
/// let m0 = operator.add_tensor(0, t0)?;
/// let m1 = operator.add_tensor(1, t1)?;
/// operator.connect(m0, &m_bond, m1, &m_bond)?;
///
/// // Map each state site to the operator's internal in/out indices.
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: s0.clone(), internal_index: s0_in });
/// input_mapping.insert(1usize, IndexMapping { true_index: s1.clone(), internal_index: s1_in });
/// let mut output_mapping = HashMap::new();
///
/// // Zero initial guess: not the solution, so the assertions below prove the
/// // solver actually solves the system.
/// let mut init = TreeTN::<IdxTensor, usize>::new();
/// let iz0 = IdxTensor::from_dense(
///     vec![s0.clone(), b01.clone()],
///     vec![0.0_f64, 0.0, 0.0, 0.0],
/// )?;
/// let iz1 = IdxTensor::from_dense(
///     vec![b01.clone(), s1.clone()],
///     vec![0.0_f64, 0.0, 0.0, 0.0],
/// )?;
/// let in0 = init.add_tensor(0, iz0)?;
/// let in1 = init.add_tensor(1, iz1)?;
/// init.connect(in0, &b01, in1, &b01)?;
///
/// output_mapping.insert(0usize, IndexMapping { true_index: s0, internal_index: s0_out });
/// output_mapping.insert(1usize, IndexMapping { true_index: s1, internal_index: s1_out });
/// let options = LinsolveOptions::default()
///     .with_nfullsweeps(5)
///     .with_gmres_tol(1.0e-10)
///     .with_gmres_restart_dim(10)
///     .with_gmres_max_restarts(30)
///     .with_max_bond_dim(4)
///     .with_convergence_tol(1.0e-8);
/// let result = square_linsolve(
///     &operator,
///     &rhs,
///     init,
///     &0usize,
///     options,
///     Some(input_mapping),
///     Some(output_mapping),
/// )?;
/// assert!(result.residual.is_some_and(|residual| residual < 1.0e-8));
/// let expected = rhs.contract_to_tensor()?.to_vec::<f64>()?;
/// let actual = result.solution.contract_to_tensor()?.to_vec::<f64>()?;
/// let diff: f64 = expected
///     .iter()
///     .zip(actual.iter())
///     .map(|(e, a)| (e - a).powi(2))
///     .sum();
/// assert!(diff.sqrt() < 1.0e-6);
/// # Ok(())
/// # }
/// ```
pub fn square_linsolve<T, V>(
    operator: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    init: TreeTN<T, V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
    output_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
) -> std::result::Result<SquareLinsolveResult<T, V>, TreeTNOperationError>
where
    T: TensorLike + 'static,
    <T::Index as IndexLike>::Id:
        Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync + 'static,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug + 'static,
{
    validate_square_linsolve_call(
        operator,
        rhs,
        &init,
        &options,
        &input_mapping,
        &output_mapping,
    )?;

    // A gradient-tracked `a1 = 0` must stay in the graph, so it sweeps.
    let identity_only =
        (options.a1.is_zero() && !options.a1.tracks_grad()) || operator_is_zero(operator)?;
    // The closed form is exact for every local solver. ALS must still project
    // an identity solve into the initial bond spaces, so it sweeps instead.
    if identity_only && (options.nsite == 2 || options.a0.is_zero()) {
        return solve_identity_term_only(
            operator,
            rhs,
            &init,
            options,
            input_mapping,
            output_mapping,
        )
        .map_err(TreeTNOperationError::from);
    }

    // Canonicalize initial guess towards center
    let mut x = init.canonicalize([center.clone()], CanonicalizationOptions::default())?;

    // Every enabled residual check (full or random probe) needs the operator.
    let needs_residual_operator =
        options.residual_check.is_enabled() || options.convergence_tol.is_some();
    let residual_operator = if needs_residual_operator {
        Some(linear_operator_for_residual(
            operator,
            &x,
            input_mapping.clone(),
            output_mapping.clone(),
        )?)
    } else {
        None
    };

    // Create SquareLinsolveUpdater with or without index mappings
    let mut updater = match (input_mapping, output_mapping) {
        (Some(input), Some(output)) => SquareLinsolveUpdater::with_index_mappings(
            operator.clone(),
            input,
            output,
            rhs.clone(),
            options.clone(),
        ),
        (None, None) => SquareLinsolveUpdater::new(operator.clone(), rhs.clone(), options.clone()),
        _ => {
            return Err(anyhow::anyhow!(
                "input_mapping and output_mapping must both be Some or both be None"
            )
            .into());
        }
    };

    // Each edge includes the neighbor receiving the QR factor in one-site ALS.
    // Both changed tensors then participate in reference/cache synchronization.
    let plan = if x.node_count() == 1 {
        LocalUpdateSweepPlan {
            nsite: 1,
            steps: vec![LocalUpdateStep {
                nodes: vec![center.clone()],
                new_center: center.clone(),
            }],
        }
    } else {
        LocalUpdateSweepPlan::from_treetn(&x, center, 2)
            .ok_or_else(|| anyhow::anyhow!("Failed to create sweep plan"))?
    };

    let mut final_sweeps = 0;

    let mut residual = None;
    let mut converged = false;

    // Perform sweeps
    for sweep in 0..options.nfullsweeps {
        final_sweeps = sweep + 1;
        apply_local_update_sweep(&mut x, &plan, &mut updater)?;
        if let Some(tol) = options.convergence_tol {
            let current_residual = relative_linear_system_residual(
                residual_operator
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing residual operator"))?,
                &x,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                residual_apply_options_for(&options.residual_check),
            )?;
            residual = Some(current_residual);
            if current_residual < tol {
                converged = true;
                break;
            }
        }
    }

    if let Some((spec, tol)) = probe::probe_spec(&options.residual_check) {
        let operator = residual_operator
            .as_ref()
            .context("random probe requires a residual operator")?;
        let samples = probe::random_probe(
            operator,
            &x,
            rhs,
            options.a0.clone(),
            options.a1.clone(),
            spec,
        )?;
        let probe_residual = probe::max_probe_ratio(&samples);
        residual = Some(probe_residual);
        converged = probe_residual < tol;
    } else if residual.is_none() && options.residual_check.is_full() {
        let final_residual = relative_linear_system_residual(
            residual_operator
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing residual operator"))?,
            &x,
            rhs,
            options.a0.clone(),
            options.a1.clone(),
            residual_apply_options_for(&options.residual_check),
        )?;
        converged = options
            .convergence_tol
            .is_some_and(|tol| final_residual < tol);
        residual = Some(final_residual);
    }

    Ok(SquareLinsolveResult {
        solution: x,
        sweeps: final_sweeps,
        residual,
        converged,
    })
}

fn operator_is_zero<T, V>(operator: &TreeTN<T, V>) -> Result<bool>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut operator = operator.clone();
    Ok(operator.norm()? == 0.0)
}

/// Multiply `tn` by `1 / divisor` through
/// [`AnyScalar::reciprocal_factors`], whose doc gives the range and rounding
/// guarantees.
///
/// [`TreeTN::scale_mut`] applies each factor to one node, so the range and
/// rounding properties of the factors hold for that node's stored entries. In
/// a gauge where that node's entries are far from the represented values (for
/// example `2^-1000` on one node and `2^1000` on another), the node can
/// underflow or overflow although the represented quotient is finite.
///
/// A network with a single-precision node rejects a factor outside the `f32`
/// range, which that node's `scale` would turn into zero or infinity.
fn has_single_precision_node<T, V>(tn: &TreeTN<T, V>) -> bool
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    tn.node_indices()
        .into_iter()
        .filter_map(|node| tn.tensor(node))
        .any(TensorVectorSpace::is_single_precision)
}

/// `scale` converts a coefficient to the storage precision of the node it
/// multiplies, so networks with a single-precision node need `a0` and `a1` in
/// the `f32` range.
fn validate_single_precision_coefficients<T, V>(
    networks: &[&TreeTN<T, V>],
    a0: &AnyScalar,
    a1: &AnyScalar,
) -> std::result::Result<(), TreeTNOperationError>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if !networks.iter().any(|tn| has_single_precision_node(tn)) {
        return Ok(());
    }
    for (name, value) in [("a0", a0), ("a1", a1)] {
        if !value.is_in_single_precision_range() {
            return Err(TreeTNOperationError::invalid_configuration(
                anyhow::anyhow!(
                    "{name} = {value:?} is outside the f32 range of the single-precision networks"
                ),
            ));
        }
    }
    Ok(())
}

fn divide_by_scalar<T, V>(tn: &mut TreeTN<T, V>, divisor: &AnyScalar) -> Result<()>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let factors = divisor
        .reciprocal_factors()
        .map_err(anyhow::Error::new)
        .context("square_linsolve: identity-only closed form")?;
    if has_single_precision_node(tn) {
        if let Some(factor) = factors.iter().find(|f| !f.is_in_single_precision_range()) {
            bail!(
                "square_linsolve: identity-only closed form: dividing single-precision \
                 tensors by a0 = {divisor:?} needs the factor {factor:?}, outside the f32 range"
            );
        }
    }
    for factor in factors {
        tn.scale_mut(factor)?;
    }
    Ok(())
}

fn solve_identity_term_only<T, V>(
    operator: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    init: &TreeTN<T, V>,
    options: LinsolveOptions,
    input_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
    output_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
) -> Result<SquareLinsolveResult<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if options.a0.is_zero() {
        bail!("square_linsolve: a0 and effective operator term are both zero");
    }

    let mut solution = rhs.clone();
    divide_by_scalar(&mut solution, &options.a0)?;
    let (residual, converged) =
        if let Some((spec, tol)) = probe::probe_spec(&options.residual_check) {
            let residual_operator =
                linear_operator_for_residual(operator, init, input_mapping, output_mapping)?;
            let samples = probe::random_probe(
                &residual_operator,
                &solution,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                spec,
            )?;
            let probe_residual = probe::max_probe_ratio(&samples);
            (Some(probe_residual), probe_residual < tol)
        } else if options.residual_check.is_full() || options.convergence_tol.is_some() {
            let residual_operator =
                linear_operator_for_residual(operator, init, input_mapping, output_mapping)?;
            let residual = relative_linear_system_residual(
                &residual_operator,
                &solution,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                residual_apply_options_for(&options.residual_check),
            )?;
            let converged = options.convergence_tol.is_some_and(|tol| residual < tol);
            (Some(residual), converged)
        } else {
            (None, false)
        };

    Ok(SquareLinsolveResult {
        solution,
        sweeps: 0,
        residual,
        converged,
    })
}

fn residual_apply_options_for<V>(check: &crate::ResidualCheck) -> ApplyOptions<V> {
    match check {
        crate::ResidualCheck::Full { apply } => ApplyOptions {
            method: apply.method,
            max_bond_dim: apply.max_bond_dim,
            initial_max_bond_dim: apply.initial_max_bond_dim,
            svd_policy: apply.svd_policy,
            qr_rtol: apply.qr_rtol,
            nfullsweeps: apply.nfullsweeps,
            convergence_tol: apply.convergence_tol,
            src_options: apply.src_options.clone(),
            center: None,
        },
        crate::ResidualCheck::Off | crate::ResidualCheck::RandomProbe { .. } => {
            ApplyOptions::naive()
        }
    }
}

fn linear_operator_for_residual<T, V>(
    operator: &TreeTN<T, V>,
    state: &TreeTN<T, V>,
    input_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
    output_mapping: Option<std::collections::HashMap<V, IndexMapping<T::Index>>>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    match (input_mapping, output_mapping) {
        (Some(input), Some(output)) => Ok(LinearOperator::new(operator.clone(), input, output)),
        (None, None) => {
            LinearOperator::from_mpo_and_state(operator.clone(), state).map_err(anyhow::Error::from)
        }
        _ => Err(anyhow::anyhow!(
            "input_mapping and output_mapping must both be Some or both be None"
        )),
    }
}

/// Compute the true relative residual of a TreeTN linear system.
///
/// This evaluates `||(a0 I + a1 A)x - b|| / ||b||` by applying `operator` to
/// `solution`, combining the identity and operator terms, and measuring the
/// TreeTN norm of the resulting residual. When `||b||` is exactly zero, the
/// absolute residual norm is returned; a small nonzero `||b||` still yields the
/// relative residual.
///
/// # Arguments
/// * `operator` - Linear operator `A` including any input/output index mappings.
/// * `solution` - Candidate solution `x`.
/// * `rhs` - Right-hand side `b`.
/// * `a0` - Identity coefficient.
/// * `a1` - Operator coefficient.
/// * `apply_options` - Options for applying `A`; use [`ApplyOptions::naive`] for
///
///   an exact residual of the represented TreeTN.
///
/// # Returns
/// The relative residual norm, or the absolute residual norm for zero RHS.
///
/// # Errors
///
/// Returns [`TreeTNOperationError::InvalidConfiguration`] when a node of
/// `operator`, `solution` or `rhs` is single precision and `a0` or `a1` is
/// outside the `f32` range, [`TreeTNOperationError::Operation`] when the norm of
/// `rhs` is not finite, which would make the relative residual zero, and
/// [`TreeTNOperationError`] when scaling `solution` or `rhs`, applying
/// `operator`, combining the two terms, or evaluating the residual and RHS norms
/// fails.
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{
///     relative_linear_system_residual, ApplyOptions, IndexMapping, LinearOperator, TreeTN,
/// };
///
/// let site = DynIndex::new_dyn(2);
/// let s_in = DynIndex::new_dyn(2);
/// let s_out = DynIndex::new_dyn(2);
/// let state_tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 5.0]).unwrap();
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0]).unwrap();
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![s_out.clone(), s_in.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0],
/// ).unwrap();
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0]).unwrap();
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: s_in });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: site, internal_index: s_out });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping);
///
/// let residual = relative_linear_system_residual(
///     &operator,
///     &state,
///     &state,
///     0.0,
///     1.0,
///     ApplyOptions::naive(),
/// ).unwrap();
/// assert!(residual < 1.0e-12);
/// ```
pub fn relative_linear_system_residual<T, V, A0, A1>(
    operator: &LinearOperator<T, V>,
    solution: &TreeTN<T, V>,
    rhs: &TreeTN<T, V>,
    a0: A0,
    a1: A1,
    apply_options: ApplyOptions<V>,
) -> std::result::Result<f64, TreeTNOperationError>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    A0: Into<AnyScalar>,
    A1: Into<AnyScalar>,
{
    let a0 = a0.into();
    let a1 = a1.into();
    validate_single_precision_coefficients(&[&operator.mpo, solution, rhs], &a0, &a1)?;
    let mut lhs = solution.clone();
    lhs.scale_mut(a0)?;

    if !a1.is_zero() {
        let mut ax = apply_linear_operator(operator, solution, apply_options)?;
        ax.scale_mut(a1)?;
        lhs = lhs.add_reindexed_like_self(&ax)?;
    }

    let mut negative_rhs = rhs.clone();
    negative_rhs.scale_mut(AnyScalar::new_real(-1.0))?;
    let mut residual = lhs.add_reindexed_like_self(&negative_rhs)?;

    // Both norms stay in log space, so an rhs whose squared norm overflows
    // or underflows f64 (|b| = 1e200 or 1e-200) still gives the true ratio.
    let log_rhs_norm = rhs.clone().log_norm()?;
    // A norm that overflows would make the relative residual zero.
    if log_rhs_norm.is_nan() || log_rhs_norm == f64::INFINITY {
        return Err(TreeTNOperationError::Operation {
            source: anyhow::anyhow!(
                "relative_linear_system_residual: the rhs norm is not finite (log norm {log_rhs_norm})"
            ),
        });
    }
    let log_residual_norm = residual.log_norm()?;
    if log_rhs_norm == f64::NEG_INFINITY {
        // An exactly zero rhs: report the absolute residual.
        return Ok(log_residual_norm.exp());
    }
    Ok((log_residual_norm - log_rhs_norm).exp())
}

/// Solve the linear system `(a₀ + a₁ * H) |x⟩ = |b⟩` for a `TreeTN<IdxTensor, V>`
/// on a caller-held explicit [`Session`].
///
/// This is the explicit-session counterpart of [`square_linsolve`]. Every tensor
/// contraction, canonicalization, local Krylov solve, factorization, bond
/// enrichment, and outer residual evaluation executes on `session` without
/// entering the process-global backend.
///
/// # Arguments
///
/// * `operator` - The operator `H` as a TreeTN.
/// * `rhs` - The right-hand side `|b⟩` as a TreeTN.
/// * `init` - Initial guess for `|x⟩`.
/// * `center` - Node to use as sweep center.
/// * `options` - Solver options.
/// * `input_mapping` - Optional per-node mapping from state site index to operator input index.
/// * `output_mapping` - Optional per-node mapping from state site index to operator output index.
/// * `session` - Caller-held explicit execution session.
///
/// # Errors
///
/// Returns [`TreeTNOperationError::InvalidConfiguration`] for invalid solver
/// options, mismatched `input_mapping`/`output_mapping` presence, single-node
/// `nsite = 2`, or single-precision networks with `a0` or `a1` outside the
/// `f32` range. Returns [`TreeTNOperationError`] when the network is empty or
/// incompatible, when `a0` and the operator term are both zero, when any tensor
/// operand is gradient-tracked or unsupported by the explicit session, or when
/// canonicalization, sweep planning, local Krylov solving, factorization, or
/// residual evaluation fails.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::{
///     square_linsolve_on_session, IndexMapping, LinsolveOptions, TreeTN,
/// };
///
/// # fn main() -> anyhow::Result<()> {
/// let phys_dim = 2usize;
/// let s0 = DynIndex::new_dyn(phys_dim);
/// let s1 = DynIndex::new_dyn(phys_dim);
/// let b01 = DynIndex::new_dyn(phys_dim);
///
/// let mut rhs = TreeTN::<IdxTensor, usize>::new();
/// let a = IdxTensor::from_dense(
///     vec![s0.clone(), b01.clone()],
///     vec![1.0_f64, 0.0, 0.0, 2.0],
/// )?;
/// let b = IdxTensor::from_dense(
///     vec![b01.clone(), s1.clone()],
///     vec![3.0_f64, 0.0, 0.0, 4.0],
/// )?;
/// let n0 = rhs.add_tensor(0, a)?;
/// let n1 = rhs.add_tensor(1, b)?;
/// rhs.connect(n0, &b01, n1, &b01)?;
///
/// let s0_in = DynIndex::new_dyn(phys_dim);
/// let s1_in = DynIndex::new_dyn(phys_dim);
/// let s0_out = DynIndex::new_dyn(phys_dim);
/// let s1_out = DynIndex::new_dyn(phys_dim);
/// let m_bond = DynIndex::new_dyn(1);
/// let id = vec![1.0_f64, 0.0, 0.0, 1.0];
/// let mut operator = TreeTN::<IdxTensor, usize>::new();
/// let t0 = IdxTensor::from_dense(
///     vec![s0_out.clone(), s0_in.clone(), m_bond.clone()],
///     id.clone(),
/// )?;
/// let t1 = IdxTensor::from_dense(
///     vec![m_bond.clone(), s1_out.clone(), s1_in.clone()],
///     id,
/// )?;
/// let m0 = operator.add_tensor(0, t0)?;
/// let m1 = operator.add_tensor(1, t1)?;
/// operator.connect(m0, &m_bond, m1, &m_bond)?;
///
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: s0.clone(), internal_index: s0_in });
/// input_mapping.insert(1usize, IndexMapping { true_index: s1.clone(), internal_index: s1_in });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: s0.clone(), internal_index: s0_out });
/// output_mapping.insert(1usize, IndexMapping { true_index: s1.clone(), internal_index: s1_out });
///
/// let mut init = TreeTN::<IdxTensor, usize>::new();
/// let iz0 = IdxTensor::from_dense(vec![s0, b01.clone()], vec![0.0_f64; 4])?;
/// let iz1 = IdxTensor::from_dense(vec![b01.clone(), s1], vec![0.0_f64; 4])?;
/// let in0 = init.add_tensor(0, iz0)?;
/// let in1 = init.add_tensor(1, iz1)?;
/// init.connect(in0, &b01, in1, &b01)?;
///
/// let options = LinsolveOptions::default()
///     .with_nfullsweeps(5)
///     .with_gmres_tol(1.0e-10)
///     .with_max_bond_dim(4)
///     .with_convergence_tol(1.0e-8);
///
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let result = square_linsolve_on_session(
///     &operator,
///     &rhs,
///     init,
///     &0usize,
///     options,
///     Some(input_mapping),
///     Some(output_mapping),
///     &mut session,
/// )?;
/// assert!(result.converged);
/// assert!(result.residual.is_some_and(|r| r < 1.0e-8));
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors square_linsolve plus session.
pub fn square_linsolve_on_session<V>(
    operator: &TreeTN<IdxTensor, V>,
    rhs: &TreeTN<IdxTensor, V>,
    init: TreeTN<IdxTensor, V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<std::collections::HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<std::collections::HashMap<V, IndexMapping<DynIndex>>>,
    session: &mut Session<'_>,
) -> std::result::Result<SquareLinsolveResult<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug + 'static,
{
    validate_square_linsolve_call(
        operator,
        rhs,
        &init,
        &options,
        &input_mapping,
        &output_mapping,
    )?;

    let identity_only = (options.a1.is_zero() && !options.a1.tracks_grad())
        || operator_is_zero_on_session(operator, session)?;
    if identity_only && (options.nsite == 2 || options.a0.is_zero()) {
        return solve_identity_term_only_on_session(
            operator,
            rhs,
            &init,
            options,
            input_mapping,
            output_mapping,
            session,
        )
        .map_err(TreeTNOperationError::from);
    }

    let mut x = init.canonicalize_on_session(
        [center.clone()],
        CanonicalizationOptions::default(),
        session,
    )?;

    // Every enabled residual check (full or random probe) needs the operator.
    let needs_residual_operator =
        options.residual_check.is_enabled() || options.convergence_tol.is_some();
    let residual_operator = if needs_residual_operator {
        Some(linear_operator_for_residual(
            operator,
            &x,
            input_mapping.clone(),
            output_mapping.clone(),
        )?)
    } else {
        None
    };

    let mut updater = match (input_mapping, output_mapping) {
        (Some(input), Some(output)) => SquareLinsolveUpdater::with_index_mappings(
            operator.clone(),
            input,
            output,
            rhs.clone(),
            options.clone(),
        ),
        (None, None) => SquareLinsolveUpdater::new(operator.clone(), rhs.clone(), options.clone()),
        _ => {
            return Err(anyhow::anyhow!(
                "input_mapping and output_mapping must both be Some or both be None"
            )
            .into());
        }
    };

    let plan = if x.node_count() == 1 {
        LocalUpdateSweepPlan {
            nsite: 1,
            steps: vec![LocalUpdateStep {
                nodes: vec![center.clone()],
                new_center: center.clone(),
            }],
        }
    } else {
        LocalUpdateSweepPlan::from_treetn(&x, center, 2)
            .ok_or_else(|| anyhow::anyhow!("Failed to create sweep plan"))?
    };

    let mut final_sweeps = 0;
    let mut residual = None;
    let mut converged = false;

    for sweep in 0..options.nfullsweeps {
        final_sweeps = sweep + 1;
        {
            let mut session_updater = SessionSquareLinsolveUpdater::new(&mut updater, session);
            apply_local_update_sweep(&mut x, &plan, &mut session_updater)?;
        }
        if let Some(tol) = options.convergence_tol {
            let current_residual = relative_linear_system_residual_on_session(
                residual_operator
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing residual operator"))?,
                &x,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                residual_apply_options_for(&options.residual_check),
                session,
            )?;
            residual = Some(current_residual);
            if current_residual < tol {
                converged = true;
                break;
            }
        }
    }

    if let Some((spec, tol)) = probe::probe_spec(&options.residual_check) {
        let operator = residual_operator
            .as_ref()
            .context("random probe requires a residual operator")?;
        let samples = probe::random_probe_on_session(
            operator,
            &x,
            rhs,
            options.a0.clone(),
            options.a1.clone(),
            spec,
            session,
        )?;
        let probe_residual = probe::max_probe_ratio(&samples);
        residual = Some(probe_residual);
        converged = probe_residual < tol;
    } else if residual.is_none() && options.residual_check.is_full() {
        let final_residual = relative_linear_system_residual_on_session(
            residual_operator
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing residual operator"))?,
            &x,
            rhs,
            options.a0.clone(),
            options.a1.clone(),
            residual_apply_options_for(&options.residual_check),
            session,
        )?;
        converged = options
            .convergence_tol
            .is_some_and(|tol| final_residual < tol);
        residual = Some(final_residual);
    }

    Ok(SquareLinsolveResult {
        solution: x,
        sweeps: final_sweeps,
        residual,
        converged,
    })
}

fn operator_is_zero_on_session<V>(
    operator: &TreeTN<IdxTensor, V>,
    session: &mut Session<'_>,
) -> Result<bool>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut operator = operator.clone();
    Ok(operator.norm_on_session(session)? == 0.0)
}

fn divide_by_scalar_on_session<V>(
    tn: &mut TreeTN<IdxTensor, V>,
    divisor: &AnyScalar,
    session: &mut Session<'_>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let factors = divisor
        .reciprocal_factors()
        .map_err(anyhow::Error::new)
        .context("square_linsolve_on_session: identity-only closed form")?;
    if has_single_precision_node(tn) {
        if let Some(factor) = factors.iter().find(|f| !f.is_in_single_precision_range()) {
            bail!(
                "square_linsolve_on_session: identity-only closed form: dividing single-precision \
                 tensors by a0 = {divisor:?} needs the factor {factor:?}, outside the f32 range"
            );
        }
    }
    for factor in factors {
        tn.scale_mut_on_session(factor, session)?;
    }
    Ok(())
}

fn solve_identity_term_only_on_session<V>(
    operator: &TreeTN<IdxTensor, V>,
    rhs: &TreeTN<IdxTensor, V>,
    init: &TreeTN<IdxTensor, V>,
    options: LinsolveOptions,
    input_mapping: Option<std::collections::HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<std::collections::HashMap<V, IndexMapping<DynIndex>>>,
    session: &mut Session<'_>,
) -> Result<SquareLinsolveResult<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if options.a0.is_zero() {
        bail!("square_linsolve_on_session: a0 and effective operator term are both zero");
    }

    let mut solution = rhs.clone();
    divide_by_scalar_on_session(&mut solution, &options.a0, session)?;
    let (residual, converged) =
        if let Some((spec, tol)) = probe::probe_spec(&options.residual_check) {
            let residual_operator =
                linear_operator_for_residual(operator, init, input_mapping, output_mapping)?;
            let samples = probe::random_probe_on_session(
                &residual_operator,
                &solution,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                spec,
                session,
            )?;
            let probe_residual = probe::max_probe_ratio(&samples);
            (Some(probe_residual), probe_residual < tol)
        } else if options.residual_check.is_full() || options.convergence_tol.is_some() {
            let residual_operator =
                linear_operator_for_residual(operator, init, input_mapping, output_mapping)?;
            let residual = relative_linear_system_residual_on_session(
                &residual_operator,
                &solution,
                rhs,
                options.a0.clone(),
                options.a1.clone(),
                residual_apply_options_for(&options.residual_check),
                session,
            )?;
            let converged = options.convergence_tol.is_some_and(|tol| residual < tol);
            (Some(residual), converged)
        } else {
            (None, false)
        };

    Ok(SquareLinsolveResult {
        solution,
        sweeps: 0,
        residual,
        converged,
    })
}

/// Compute the true relative residual of a `TreeTN<IdxTensor, V>` linear system
/// on a caller-held explicit [`Session`].
///
/// This is the explicit-session counterpart of [`relative_linear_system_residual`].
/// It evaluates `||(a0 I + a1 A)x - b|| / ||b||` (or the absolute residual norm
/// when `||b|| == 0`) without entering the process-global backend.
///
/// # Arguments
///
/// * `operator` - Linear operator `A` including any input/output index mappings.
/// * `solution` - Candidate solution `x`.
/// * `rhs` - Right-hand side `b`.
/// * `a0` - Identity coefficient.
/// * `a1` - Operator coefficient.
/// * `apply_options` - Options for applying `A`; [`ApplyOptions::naive`] and
///   [`ApplyOptions::zipup`] are supported on explicit sessions.
/// * `session` - Caller-held explicit execution session.
///
/// # Errors
///
/// Returns [`TreeTNOperationError::InvalidConfiguration`] when a node of
/// `operator`, `solution`, or `rhs` is single precision and `a0` or `a1` is
/// outside the `f32` range, or when `apply_options` selects a contraction
/// method (`Fit` or `Src`) that has no explicit-session path. Returns
/// [`TreeTNOperationError::Operation`] when the norm of `rhs` is not finite,
/// and [`TreeTNOperationError`] when scaling, applying `operator`, combining
/// terms, or evaluating log-norms on `session` fails.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::{
///     relative_linear_system_residual_on_session, ApplyOptions, IndexMapping, LinearOperator,
///     TreeTN,
/// };
///
/// # fn main() -> anyhow::Result<()> {
/// let site = DynIndex::new_dyn(2);
/// let s_in = DynIndex::new_dyn(2);
/// let s_out = DynIndex::new_dyn(2);
/// let state_tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 5.0])?;
/// let state = TreeTN::<IdxTensor, usize>::from_tensors(vec![state_tensor], vec![0])?;
/// let mpo_tensor = IdxTensor::from_dense(
///     vec![s_out.clone(), s_in.clone()],
///     vec![1.0_f64, 0.0, 0.0, 1.0],
/// )?;
/// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(vec![mpo_tensor], vec![0])?;
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: s_in });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: site, internal_index: s_out });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping);
///
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let residual = relative_linear_system_residual_on_session(
///     &operator,
///     &state,
///     &state,
///     0.0,
///     1.0,
///     ApplyOptions::naive(),
///     &mut session,
/// )?;
/// assert!(residual < 1.0e-12);
/// # Ok(())
/// # }
/// ```
pub fn relative_linear_system_residual_on_session<V, A0, A1>(
    operator: &LinearOperator<IdxTensor, V>,
    solution: &TreeTN<IdxTensor, V>,
    rhs: &TreeTN<IdxTensor, V>,
    a0: A0,
    a1: A1,
    apply_options: ApplyOptions<V>,
    session: &mut Session<'_>,
) -> std::result::Result<f64, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    A0: Into<AnyScalar>,
    A1: Into<AnyScalar>,
{
    let a0 = a0.into();
    let a1 = a1.into();
    validate_single_precision_coefficients(&[&operator.mpo, solution, rhs], &a0, &a1)?;
    let mut lhs = solution.clone();
    lhs.scale_mut_on_session(a0, session)?;

    if !a1.is_zero() {
        let mut ax = apply_linear_operator_on_session(operator, solution, apply_options, session)?;
        ax.scale_mut_on_session(a1, session)?;
        lhs = lhs.add_reindexed_like_self_on_session(&ax, session)?;
    }

    let mut negative_rhs = rhs.clone();
    negative_rhs.scale_mut_on_session(AnyScalar::new_real(-1.0), session)?;
    let mut residual = lhs.add_reindexed_like_self_on_session(&negative_rhs, session)?;

    let log_rhs_norm = rhs.clone().log_norm_on_session(session)?;
    if log_rhs_norm.is_nan() || log_rhs_norm == f64::INFINITY {
        return Err(TreeTNOperationError::Operation {
            source: anyhow::anyhow!(
                "relative_linear_system_residual_on_session: the rhs norm is not finite (log norm {log_rhs_norm})"
            ),
        });
    }
    let log_residual_norm = residual.log_norm_on_session(session)?;
    if log_rhs_norm == f64::NEG_INFINITY {
        return Ok(log_residual_norm.exp());
    }
    Ok((log_residual_norm - log_rhs_norm).exp())
}

#[cfg(test)]
mod tests;
