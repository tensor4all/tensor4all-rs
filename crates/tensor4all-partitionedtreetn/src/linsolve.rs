//! Patched linear solver for `(a0 + a1 A) x = b`.
//!
//! Routes automatically from the operator's projectors before any numerics:
//! - [`LinsolveRoute::PatchLocal`] when no operator block connects two distinct
//!   state patches (solves each patch independently with
//!   [`tensor4all_treetn::square_linsolve`]).
//! - [`LinsolveRoute::GlobalKrylov`] otherwise (runs
//!   [`tensor4all_core::krylov::gmres_with_truncation`] over the whole
//!   [`PartitionedTreeTN`]).

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};

use hataori_tenferro::TenferroLanes;
use tensor4all_core::krylov::{gmres_with_truncation, GmresOptions};
use tensor4all_core::{AnyScalar, DynIndex, TensorIndex, TensorVectorSpace};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{
    contraction::ContractionOptions, square_linsolve, square_linsolve_on_session, IndexMapping,
    LinsolveOptions,
};

use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::{reorder_for_lpt, restore_canonical_order, WorkCost};
use crate::partitioned_tree_tn::coverage::ensure_covered;
use crate::partitioned_tree_tn::PatchRunner;
use crate::partitioned_tree_tn::{group_patch_keys, template_site_positions, PartitionedTreeTN};
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// The route [`partitioned_linsolve`] takes, chosen from the operator's
/// projectors before any numerical work.
///
/// [`linsolve_route`] reports it before a solve, and
/// [`PartitionedLinsolveResult::route`] after one.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::LinsolveRoute;
///
/// assert_ne!(LinsolveRoute::PatchLocal, LinsolveRoute::GlobalKrylov);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinsolveRoute {
    /// No operator block connects two distinct state patches; each supported
    /// patch is solved independently with `square_linsolve`.
    PatchLocal,
    /// At least one operator block couples two distinct state patches; the
    /// whole partitioned system is solved with `gmres_with_truncation`.
    ///
    /// This route carries two costs: it forms one truncated sum per Krylov
    /// vector, and convergence is not certified.
    GlobalKrylov,
}

/// Result of [`partitioned_linsolve`].
///
/// `residual` is the relative residual of the whole coupled system, not the
/// maximum of per-patch residuals, except on
/// [`LinsolveRoute::PatchLocal`] under
/// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe):
/// then each patch reports its maximum probe ratio and the global `residual`
/// is the maximum over patches (an estimator, not a bound).
/// `patch_residuals` and `sweeps` are populated on
/// [`LinsolveRoute::PatchLocal`]; `krylov_iterations` is populated on
/// [`LinsolveRoute::GlobalKrylov`].
#[derive(Clone, Debug)]
pub struct PartitionedLinsolveResult<V = usize>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Computed solution partition. Patches with neither an operator block nor
    /// a right-hand-side block are omitted.
    pub solution: PartitionedTreeTN<V>,
    /// Whether the solver reported convergence within the requested tolerance.
    ///
    /// On [`LinsolveRoute::PatchLocal`] with `ResidualCheck::Off` and
    /// `convergence_tol = None`, this is `false` (meaning "not checked",
    /// matching `square_linsolve`). Under
    /// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
    /// on [`LinsolveRoute::PatchLocal`] it is the AND of the per-patch
    /// `probe_residual < tol` verdicts.
    pub converged: bool,
    /// Residual of the whole coupled system.
    ///
    /// For [`ResidualCheck::Full`](tensor4all_treetn::ResidualCheck::Full) this
    /// is the relative residual `‖(a0 + a1 A) x - b‖ / ‖b‖` (or `Some(0.0)`
    /// when `‖b‖ == 0`). For
    /// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
    /// on [`LinsolveRoute::PatchLocal`] it is the maximum per-patch probe ratio,
    /// which is an estimator rather than a bound. It is `None` when residual
    /// computation was skipped (for example on
    /// [`LinsolveRoute::PatchLocal`] with `ResidualCheck::Off` and
    /// `convergence_tol = None`).
    pub residual: Option<f64>,
    /// Per-patch residuals on [`LinsolveRoute::PatchLocal`] (empty on
    /// [`LinsolveRoute::GlobalKrylov`]). Each patch entry is `None` when that
    /// patch skipped its residual check. Under
    /// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
    /// each `Some` is that patch's maximum probe ratio.
    pub patch_residuals: Vec<(Projector, Option<f64>)>,
    /// Per-patch sweep counts on [`LinsolveRoute::PatchLocal`] (empty on
    /// [`LinsolveRoute::GlobalKrylov`]).
    pub sweeps: Vec<(Projector, usize)>,
    /// Total Krylov iterations on [`LinsolveRoute::GlobalKrylov`] (`0` on
    /// [`LinsolveRoute::PatchLocal`]).
    pub krylov_iterations: usize,
    /// Route selected from the operator projectors.
    pub route: LinsolveRoute,
}

/// Extract `(input_state_projector, output_state_projector)` for an operator
/// patch from its projector and the optional index mappings.
fn operator_block_endpoints<V>(
    op_proj: &Projector,
    input_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<(Projector, Projector)> {
    match (input_mapping, output_mapping) {
        (Some(in_map), Some(out_map)) => {
            let mut p_in = Projector::new();
            let mut p_out = Projector::new();
            for m in in_map.values() {
                if let Some(val) = op_proj.get(&m.internal_index) {
                    p_in.insert(m.true_index.clone(), val)?;
                }
            }
            for m in out_map.values() {
                if let Some(val) = op_proj.get(&m.internal_index) {
                    p_out.insert(m.true_index.clone(), val)?;
                }
            }
            Ok((p_in, p_out))
        }
        (None, None) => Ok((op_proj.clone(), op_proj.clone())),
        _ => Err(PartitionedTreeTNError::InvalidOptions {
            operation: "partitioned_linsolve",
            reason: "input_mapping and output_mapping must both be Some or both be None",
        }),
    }
}

fn reindex_partition<V>(
    part: &PartitionedTreeTN<V>,
    mapping: &HashMap<V, IndexMapping<DynIndex>>,
    to_internal: bool,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut current = part.clone();
    for m in mapping.values() {
        let (from, to) = if to_internal {
            (&m.true_index, &m.internal_index)
        } else {
            (&m.internal_index, &m.true_index)
        };
        if from != to {
            current =
                current
                    .replaceind(from, to)
                    .map_err(|err| PartitionedTreeTNError::TreeTN {
                        source: anyhow::Error::new(err).into(),
                    })?;
        }
    }
    Ok(current)
}

/// Validate `options.residual_check` once per entry point.
///
/// Rejecting a `RandomProbe` configuration here, before routing, keeps the same
/// `LinsolveOptions` legal or illegal on every route; previously the
/// `GlobalKrylov` route (which ignores the variant) accepted rank/samples/tol
/// values that the patch-local route rejects.
fn validate_residual_check(options: &LinsolveOptions, operation: &'static str) -> Result<()> {
    options
        .residual_check
        .validate()
        .map_err(|source| PartitionedTreeTNError::InvalidResidualCheck { operation, source })
}

fn contraction_options_from_linsolve(options: &LinsolveOptions) -> ContractionOptions {
    let mut c = ContractionOptions::default();
    if let Some(max_bond_dim) = options.truncation.max_bond_dim() {
        c = c.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = options.truncation.svd_policy() {
        c = c.with_svd_policy(policy);
    }
    c
}

enum RoutePlan<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    PatchLocal {
        diag_blocks: FxHashMap<Projector, &'a SubDomainTreeTN<V>>,
    },
    GlobalKrylov {
        rhs_projectors: FxHashSet<Projector>,
        op_output_projectors: Vec<Projector>,
    },
}

impl<V> RoutePlan<'_, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    fn route(&self) -> LinsolveRoute {
        match self {
            Self::PatchLocal { .. } => LinsolveRoute::PatchLocal,
            Self::GlobalKrylov { .. } => LinsolveRoute::GlobalKrylov,
        }
    }
}

fn analyze_route<'a, V>(
    operation: &'static str,
    operator: &'a PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    input_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<RoutePlan<'a, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    if input_mapping.is_some() != output_mapping.is_some() {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation,
            reason: "input_mapping and output_mapping must both be Some or both be None",
        });
    }
    if rhs.is_empty() {
        return Err(PartitionedTreeTNError::Empty);
    }
    ensure_covered(&Projector::new(), rhs.coverage())?;
    crate::partitioned_tree_tn::ensure_no_derived_regions(operator.derived_regions())?;
    crate::partitioned_tree_tn::ensure_no_derived_regions(rhs.derived_regions())?;

    // Inspect operator incidence from projectors alone, before any numerics.
    let mut is_coupled = false;
    let mut diag_blocks: FxHashMap<Projector, &'a SubDomainTreeTN<V>> = FxHashMap::default();
    let mut op_output_projectors: Vec<Projector> = Vec::new();
    let rhs_projectors: FxHashSet<Projector> = rhs.iter().map(|(p, _)| p.clone()).collect();

    for (op_proj, op_patch) in operator {
        let (p_in, p_out) = operator_block_endpoints(op_proj, input_mapping, output_mapping)?;
        op_output_projectors.push(p_out.clone());
        if p_in != p_out {
            is_coupled = true;
        } else {
            // If an operator block overlaps a rhs patch without matching its
            // exact projector key (e.g., an unprojected or coarser operator
            // block), route to GlobalKrylov so patched contraction handles it.
            let overlaps_nonexact = rhs_projectors
                .iter()
                .any(|rp| rp != &p_out && p_out.intersection(rp).is_some());
            if overlaps_nonexact {
                is_coupled = true;
            } else {
                diag_blocks.insert(p_out, op_patch);
            }
        }
    }

    if !is_coupled {
        Ok(RoutePlan::PatchLocal { diag_blocks })
    } else {
        Ok(RoutePlan::GlobalKrylov {
            rhs_projectors,
            op_output_projectors,
        })
    }
}

/// Report the route [`partitioned_linsolve`] and
/// [`partitioned_linsolve_on_lanes`] take for `operator` and `rhs`, without
/// solving.
///
/// The solvers choose their route with the same analysis, so the reported route
/// is the one they take for the same `operator`, `rhs` and mappings. The query
/// compares projectors only: it reads no tensor and runs no tensor operation.
///
/// Call it before [`partitioned_linsolve_on_lanes`] when a serial solve is not
/// acceptable: on [`LinsolveRoute::GlobalKrylov`] that function solves the whole
/// system on the calling thread and leaves its lanes idle. The caller decides
/// whether to run that solve.
///
/// # Arguments
///
/// * `operator` - Patched linear operator `A`.
/// * `rhs` - Right-hand side `b`.
/// * `input_mapping` - Optional per-node mapping from state site index to operator input index.
/// * `output_mapping` - Optional per-node mapping from state site index to operator output index.
///
/// The mappings are the ones the solvers take, borrowed here so that the caller
/// can pass them on.
///
/// # Errors
///
/// Returns the errors of the analysis it shares with the solvers:
/// [`PartitionedTreeTNError::InvalidOptions`] when only one of the two mappings
/// is given, [`PartitionedTreeTNError::Empty`] if `rhs` is empty,
/// [`PartitionedTreeTNError::OutsideCoverage`] when `rhs` carries a partial
/// coverage that does not cover the full domain,
/// [`PartitionedTreeTNError::DerivedRegion`] when `operator` or `rhs` carries
/// derived regions, and
/// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] when a mapping
/// pairs an operator index with a state index too small for a coordinate the
/// operator fixes. It does not check the solver options, the initial guess or
/// `item_sites`.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     linsolve_route, LinsolveRoute, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{IndexMapping, TreeTN};
///
/// let site = DynIndex::new_dyn(2);
/// let input = DynIndex::new_dyn(2);
/// let output = DynIndex::new_dyn(2);
/// let patch = |indices: Vec<DynIndex>, values: Vec<f64>, fixed: Vec<(DynIndex, usize)>| {
///     let tree = TreeTN::from_tensors(vec![IdxTensor::from_dense(indices, values)?], vec![0usize])?;
///     Ok::<_, Box<dyn std::error::Error>>(SubDomainTreeTN::new(tree, Projector::from_pairs(fixed)?)?)
/// };
/// let rhs = PartitionedTreeTN::from_subdomains(vec![
///     patch(vec![site.clone()], vec![3.0, 0.0], vec![(site.clone(), 0)])?,
///     patch(vec![site.clone()], vec![0.0, 2.0], vec![(site.clone(), 1)])?,
/// ])?;
/// let to = |internal: &DynIndex| {
///     HashMap::from([(0usize, IndexMapping { true_index: site.clone(), internal_index: internal.clone() })])
/// };
/// let (input_mapping, output_mapping) = (to(&input), to(&output));
///
/// // This block maps input patch 1 to output patch 0, so it couples two patches:
/// // `partitioned_linsolve_on_lanes` would solve on the calling thread.
/// let coupled = PartitionedTreeTN::from_subdomain(patch(
///     vec![output.clone(), input.clone()],
///     vec![0.0, 0.0, 0.5, 0.0],
///     vec![(output.clone(), 0), (input.clone(), 1)],
/// )?)?;
/// let route = linsolve_route(&coupled, &rhs, Some(&input_mapping), Some(&output_mapping))?;
/// assert_eq!(route, LinsolveRoute::GlobalKrylov);
///
/// // This block stays within patch 1, so the lanes solve the patches independently.
/// let patch_local = PartitionedTreeTN::from_subdomain(patch(
///     vec![output.clone(), input.clone()],
///     vec![0.0, 0.0, 0.0, 0.5],
///     vec![(output, 1), (input, 1)],
/// )?)?;
/// let route = linsolve_route(&patch_local, &rhs, Some(&input_mapping), Some(&output_mapping))?;
/// assert_eq!(route, LinsolveRoute::PatchLocal);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn linsolve_route<V>(
    operator: &PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    input_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<&HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<LinsolveRoute>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    Ok(analyze_route(
        "linsolve_route",
        operator,
        rhs,
        input_mapping,
        output_mapping,
    )?
    .route())
}

/// Solve `(a0 + a1 A) x = b` for patched `operator` `A`, right-hand side `rhs`
/// `b`, and initial guess `init`.
///
/// The route is chosen from the operator's projectors before any numerics:
/// - If every operator block has identical input and output state projectors,
///   [`LinsolveRoute::PatchLocal`] solves each supported patch independently
///   with [`square_linsolve`], never forming or visiting absent operator blocks.
/// - Otherwise, [`LinsolveRoute::GlobalKrylov`] runs [`gmres_with_truncation`]
///   on the whole partitioned network using `options.gmres_tol`,
///   `options.gmres_restart_dim`, `options.gmres_max_restarts`, and
///   `options.truncation`. On the global route, `nfullsweeps`, `nsite`,
///   `enrichment`, and `local_solver` are unused. The global route carries two
///   costs: one truncated sum per Krylov vector, and convergence is not
///   certified.
///
/// On [`LinsolveRoute::PatchLocal`], [`PartitionedLinsolveResult::residual`] is
/// normally the residual of the whole coupled system, not the maximum of
/// per-patch residuals. Under
/// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
/// it is instead the maximum per-patch probe ratio (an estimator, not a bound).
/// [`LinsolveRoute::GlobalKrylov`] always computes the full relative residual
/// and ignores the random-probe variant. No
/// solution patch is created where there is neither an operator block nor a
/// right-hand-side block, and [`PartitionedLinsolveResult::solution`] preserves
/// `rhs.coverage()` when compatible (`None` stays `None`, and full-domain
/// explicit coverage is carried onto the returned solution).
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `operator` or `rhs` carries derived regions.
///
/// Returns [`PartitionedTreeTNError::Empty`] if `rhs` is empty,
/// [`PartitionedTreeTNError::OutsideCoverage`] when `rhs` carries a partial
/// coverage that does not cover the full domain (matching
/// [`PartitionedTreeTN::norm`]),
/// [`PartitionedTreeTNError::InvalidResidualCheck`] when
/// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
/// has `rank = 0`, `samples = 0`, or a negative or non-finite `tol` (the typed
/// [`ResidualCheckError`](tensor4all_treetn::ResidualCheckError) is its source),
/// [`PartitionedTreeTNError::InvalidOptions`] when mappings are half-specified
/// or `a0 == 0` on a patch with no operator block, or
/// [`PartitionedTreeTNError::TreeTN`] (preserving the underlying
/// `TreeTNOperationError` as source) when a per-patch solve or Krylov operation
/// fails.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     partitioned_linsolve, LinsolveRoute, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{IndexMapping, LinsolveOptions, TreeTN};
///
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let s0_in = DynIndex::new_dyn(2);
/// let s0_out = DynIndex::new_dyn(2);
/// let s1_in = DynIndex::new_dyn(2);
/// let s1_out = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
///
/// let mut rhs_tree = TreeTN::<IdxTensor, usize>::new();
/// let n0 = rhs_tree.add_tensor(0, IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0_f64, 0.0])?)?;
/// let n1 = rhs_tree.add_tensor(1, IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![2.0_f64, 4.0])?)?;
/// rhs_tree.connect(n0, &bond, n1, &bond)?;
/// let p0 = Projector::from_pairs([(s0.clone(), 0)])?;
/// let rhs = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(rhs_tree.clone(), p0.clone())?)?;
///
/// let op_bond = DynIndex::new_dyn(1);
/// let mut op_tree = TreeTN::<IdxTensor, usize>::new();
/// let m0 = op_tree.add_tensor(0, IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), op_bond.clone()], vec![1.0_f64, 0.0, 0.0, 0.0])?)?;
/// let m1 = op_tree.add_tensor(1, IdxTensor::from_dense(vec![op_bond.clone(), s1_out.clone(), s1_in.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?)?;
/// op_tree.connect(m0, &op_bond, m1, &op_bond)?;
/// let op = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
///     op_tree,
///     Projector::from_pairs([(s0_out.clone(), 0), (s0_in.clone(), 0)])?,
/// )?)?;
///
/// let mut in_map = HashMap::new();
/// in_map.insert(0, IndexMapping { true_index: s0.clone(), internal_index: s0_in });
/// in_map.insert(1, IndexMapping { true_index: s1.clone(), internal_index: s1_in });
/// let mut out_map = HashMap::new();
/// out_map.insert(0, IndexMapping { true_index: s0, internal_index: s0_out });
/// out_map.insert(1, IndexMapping { true_index: s1, internal_index: s1_out });
///
/// let init = rhs.scale(AnyScalar::new_real(0.0))?;
/// let opts = LinsolveOptions::default()
///     .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
///     .with_nfullsweeps(3);
/// let res = partitioned_linsolve(&op, &rhs, init, &0usize, opts, Some(in_map), Some(out_map))?;
/// assert_eq!(res.route, LinsolveRoute::PatchLocal);
/// assert!(res.residual.expect("residual computed") < 1.0e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn partitioned_linsolve<V>(
    operator: &PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    validate_residual_check(&options, "partitioned_linsolve")?;
    match analyze_route(
        "partitioned_linsolve",
        operator,
        rhs,
        input_mapping.as_ref(),
        output_mapping.as_ref(),
    )? {
        RoutePlan::PatchLocal { diag_blocks } => solve_patch_local(
            &diag_blocks,
            rhs,
            init,
            center,
            options,
            input_mapping,
            output_mapping,
        ),
        RoutePlan::GlobalKrylov {
            rhs_projectors,
            op_output_projectors,
        } => solve_global_krylov(
            operator,
            rhs,
            init,
            &rhs_projectors,
            &op_output_projectors,
            center,
            options,
            input_mapping,
            output_mapping,
        ),
    }
}

/// Solve `(a0 + a1 A) x = b` on caller-owned scheduler lanes (`TenferroLanes`).
///
/// This is the lanes counterpart of [`partitioned_linsolve`]. Routing is
/// decided from the operator's projectors before any numerical work:
///
/// - On [`LinsolveRoute::PatchLocal`], each supported patch is solved
///   independently across `lanes` using a lane-local explicit [`Session`] and
///   [`square_linsolve_on_session`] without entering the process-global
///   backend. Output patches, per-patch residuals, sweep counts, and the
///   global residual are assembled in canonical patch order, and the
///   first error in canonical order is returned, independent of lane count and
///   index allocation order. Under
///   [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
///   the assembled global residual is the maximum per-patch probe ratio.
/// - On [`LinsolveRoute::GlobalKrylov`] (when any operator block couples
///   distinct state patches or overlaps a state patch non-exactly), this
///   function falls back to the serial [`partitioned_linsolve`] global Krylov
///   path and produces bit-for-bit identical output. That solve runs on the
///   calling thread and leaves the lanes idle; call [`linsolve_route`] first to
///   learn the route before solving.
///
/// On both routes, [`PartitionedLinsolveResult::solution`] preserves
/// `rhs.coverage()` when compatible (`None` stays `None`, and full-domain
/// explicit coverage is carried onto the returned solution).
///
/// # Grouping and deterministic order
///
/// `item_sites` wraps `&[DynIndex]` in `Option` so callers can distinguish
/// ungrouped per-patch dispatch from grouped dispatch on
/// [`LinsolveRoute::PatchLocal`] without changing the mathematical result:
///
/// - `None` schedules one lane item per patch without grouping.
/// - `Some(sites)` groups patches that agree on the projected coordinates of
///   `sites` into one lane item; every site in `sites` must belong to `rhs`'s
///   shared site space with matching dimension and be projected by every patch
///   in `rhs`. Groups are ordered by their sorted `(node_name, axis, coord)`
///   key (independent of `sites` order and `DynIndex` allocation IDs), and
///   patches within each group keep their logical `(node_name, axis, coord)`
///   order. Each lane executes its item's patches sequentially on an explicit
///   [`Session`], with no `lanes.len() == 1` special case.
/// - `item_sites` is validated on both routes before execution so an invalid
///   site is never silently ignored even when routing selects
///   [`LinsolveRoute::GlobalKrylov`].
///
/// # Arguments
///
/// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
/// * `operator` - Patched linear operator `A`.
/// * `rhs` - Right-hand side `b`.
/// * `init` - Initial guess for `x`.
/// * `center` - Sweep center node.
/// * `options` - Linear solver options.
/// * `input_mapping` - Optional per-node mapping from state site index to operator input index.
/// * `output_mapping` - Optional per-node mapping from state site index to operator output index.
/// * `item_sites` - Optional subset of universally projected site indices used to group patches into lane items on [`LinsolveRoute::PatchLocal`].
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `operator` or `rhs` carries derived regions.
///
/// Returns [`PartitionedTreeTNError::Empty`] if `rhs` is empty,
/// [`PartitionedTreeTNError::OutsideCoverage`] when `rhs` carries a partial
/// coverage that does not cover the full domain (matching
/// [`PartitionedTreeTN::norm`]),
/// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` contains a
/// site outside `rhs`'s shared site space or not projected by every patch in
/// `rhs`,
/// [`PartitionedTreeTNError::SiteIndexMismatch`] when a site in `item_sites`
/// has a different dimension than the corresponding site in `rhs`,
/// [`PartitionedTreeTNError::InvalidResidualCheck`] when
/// [`ResidualCheck::RandomProbe`](tensor4all_treetn::ResidualCheck::RandomProbe)
/// has `rank = 0`, `samples = 0`, or a negative or non-finite `tol` (the typed
/// [`ResidualCheckError`](tensor4all_treetn::ResidualCheckError) is its source),
/// [`PartitionedTreeTNError::InvalidOptions`] when mappings are half-specified
/// or `a0 == 0` on a patch with no operator block,
/// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails on
/// [`LinsolveRoute::PatchLocal`], or [`PartitionedTreeTNError::TreeTN`]
/// (preserving the underlying `TreeTNOperationError` and `IdxTensorError`
/// source chain) when a per-patch solve, explicit-session scaling (including
/// gradient-tracked `options.a0` or `options.a1` on [`LinsolveRoute::PatchLocal`],
/// which the explicit-session path rejects unlike serial
/// [`partitioned_linsolve`]), or serial [`LinsolveRoute::GlobalKrylov`]
/// fallback fails.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     partitioned_linsolve_on_lanes, LinsolveRoute, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{IndexMapping, LinsolveOptions, TreeTN};
///
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let s0_in = DynIndex::new_dyn(2);
/// let s0_out = DynIndex::new_dyn(2);
/// let s1_in = DynIndex::new_dyn(2);
/// let s1_out = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
///
/// let mut rhs_tree = TreeTN::<IdxTensor, usize>::new();
/// let n0 = rhs_tree.add_tensor(0, IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0_f64, 0.0])?)?;
/// let n1 = rhs_tree.add_tensor(1, IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![2.0_f64, 4.0])?)?;
/// rhs_tree.connect(n0, &bond, n1, &bond)?;
/// let p0 = Projector::from_pairs([(s0.clone(), 0)])?;
/// let rhs = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(rhs_tree, p0)?)?;
///
/// let op_bond = DynIndex::new_dyn(1);
/// let mut op_tree = TreeTN::<IdxTensor, usize>::new();
/// let m0 = op_tree.add_tensor(0, IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), op_bond.clone()], vec![1.0_f64, 0.0, 0.0, 0.0])?)?;
/// let m1 = op_tree.add_tensor(1, IdxTensor::from_dense(vec![op_bond.clone(), s1_out.clone(), s1_in.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?)?;
/// op_tree.connect(m0, &op_bond, m1, &op_bond)?;
/// let op = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
///     op_tree,
///     Projector::from_pairs([(s0_out.clone(), 0), (s0_in.clone(), 0)])?,
/// )?)?;
///
/// let mut in_map = HashMap::new();
/// in_map.insert(0, IndexMapping { true_index: s0.clone(), internal_index: s0_in });
/// in_map.insert(1, IndexMapping { true_index: s1.clone(), internal_index: s1_in });
/// let mut out_map = HashMap::new();
/// out_map.insert(0, IndexMapping { true_index: s0, internal_index: s0_out });
/// out_map.insert(1, IndexMapping { true_index: s1, internal_index: s1_out });
///
/// let init = rhs.scale(AnyScalar::new_real(0.0))?;
/// let opts = LinsolveOptions::default()
///     .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
///     .with_nfullsweeps(3);
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let res = partitioned_linsolve_on_lanes(
///     &mut lanes,
///     &op,
///     &rhs,
///     init,
///     &0usize,
///     opts,
///     Some(in_map),
///     Some(out_map),
///     None,
/// )?;
/// assert_eq!(res.route, LinsolveRoute::PatchLocal);
/// assert!(res.residual.expect("residual computed") < 1.0e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors partitioned_linsolve with lanes and item_sites added.
pub fn partitioned_linsolve_on_lanes<V>(
    lanes: &mut TenferroLanes,
    operator: &PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    item_sites: Option<&[DynIndex]>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    validate_residual_check(&options, "partitioned_linsolve_on_lanes")?;
    let route_plan = analyze_route(
        "partitioned_linsolve_on_lanes",
        operator,
        rhs,
        input_mapping.as_ref(),
        output_mapping.as_ref(),
    )?;
    let first_rhs_patch = rhs
        .iter()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?
        .1
        .data();
    let site_positions = template_site_positions(first_rhs_patch);
    let rhs_keys: Vec<Projector> = rhs.iter().map(|(proj, _)| proj.clone()).collect();
    let groups = group_patch_keys(&site_positions, rhs_keys, item_sites)?;
    match route_plan {
        RoutePlan::PatchLocal { diag_blocks } => solve_patch_local_with(
            "partitioned_linsolve_on_lanes",
            &mut PatchRunner::Lanes(lanes),
            &diag_blocks,
            rhs,
            init,
            center,
            options,
            input_mapping,
            output_mapping,
            groups,
        ),
        RoutePlan::GlobalKrylov {
            rhs_projectors,
            op_output_projectors,
        } => solve_global_krylov(
            operator,
            rhs,
            init,
            &rhs_projectors,
            &op_output_projectors,
            center,
            options,
            input_mapping,
            output_mapping,
        ),
    }
}

/// Solve `(a0 + a1 A) x = b` patch by patch, one patch after another on the
/// caller's `session`.
///
/// This is the session counterpart of [`partitioned_linsolve_on_lanes`], for a
/// caller that already holds a [`Session`] (for example inside a lane item)
/// and must not enter the process-global backend. It supports
/// [`LinsolveRoute::PatchLocal`] only and returns the same solution, residuals
/// and sweep counts as [`partitioned_linsolve_on_lanes`] on that route, bit
/// for bit. [`LinsolveRoute::GlobalKrylov`] has no session form: when the
/// operator's projectors select it (any operator block couples distinct state
/// patches or overlaps a state patch non-exactly), this function returns an
/// error before any numerical work. [`linsolve_route`] reports the route
/// without building the arguments of a solve.
///
/// # Arguments
///
/// * `session` - Explicit session every patch is solved on.
/// * `operator` - Patched linear operator `A`.
/// * `rhs` - Right-hand side `b`.
/// * `init` - Initial guess for `x`.
/// * `center` - Sweep center node.
/// * `options` - Linear solver options.
/// * `input_mapping` - Optional per-node mapping from state site index to operator input index.
/// * `output_mapping` - Optional per-node mapping from state site index to operator output index.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] when the operator
/// selects [`LinsolveRoute::GlobalKrylov`], and otherwise the errors of
/// [`partitioned_linsolve_on_lanes`] except
/// [`PartitionedTreeTNError::InvalidItemSites`] and
/// [`PartitionedTreeTNError::LaneFanOut`].
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{AnyScalar, DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     partitioned_linsolve_on_session, LinsolveRoute, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::{IndexMapping, LinsolveOptions, TreeTN};
///
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let s0_in = DynIndex::new_dyn(2);
/// let s0_out = DynIndex::new_dyn(2);
/// let s1_in = DynIndex::new_dyn(2);
/// let s1_out = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
///
/// let mut rhs_tree = TreeTN::<IdxTensor, usize>::new();
/// let n0 = rhs_tree.add_tensor(0, IdxTensor::from_dense(vec![s0.clone(), bond.clone()], vec![1.0_f64, 0.0])?)?;
/// let n1 = rhs_tree.add_tensor(1, IdxTensor::from_dense(vec![bond.clone(), s1.clone()], vec![2.0_f64, 4.0])?)?;
/// rhs_tree.connect(n0, &bond, n1, &bond)?;
/// let p0 = Projector::from_pairs([(s0.clone(), 0)])?;
/// let rhs = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(rhs_tree, p0)?)?;
///
/// // The operator is the identity on the patch `s0 = 0`, so `(1 + A) x = b` gives `x = b / 2`.
/// let op_bond = DynIndex::new_dyn(1);
/// let mut op_tree = TreeTN::<IdxTensor, usize>::new();
/// let m0 = op_tree.add_tensor(0, IdxTensor::from_dense(vec![s0_out.clone(), s0_in.clone(), op_bond.clone()], vec![1.0_f64, 0.0, 0.0, 0.0])?)?;
/// let m1 = op_tree.add_tensor(1, IdxTensor::from_dense(vec![op_bond.clone(), s1_out.clone(), s1_in.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?)?;
/// op_tree.connect(m0, &op_bond, m1, &op_bond)?;
/// let op = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
///     op_tree,
///     Projector::from_pairs([(s0_out.clone(), 0), (s0_in.clone(), 0)])?,
/// )?)?;
///
/// let mut in_map = HashMap::new();
/// in_map.insert(0, IndexMapping { true_index: s0.clone(), internal_index: s0_in });
/// in_map.insert(1, IndexMapping { true_index: s1.clone(), internal_index: s1_in });
/// let mut out_map = HashMap::new();
/// out_map.insert(0, IndexMapping { true_index: s0, internal_index: s0_out });
/// out_map.insert(1, IndexMapping { true_index: s1, internal_index: s1_out });
///
/// let init = rhs.scale(AnyScalar::new_real(0.0))?;
/// let opts = LinsolveOptions::default()
///     .with_coefficients(AnyScalar::new_real(1.0), AnyScalar::new_real(1.0))
///     .with_nfullsweeps(3);
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let res = partitioned_linsolve_on_session(
///     &mut session,
///     &op,
///     &rhs,
///     init,
///     &0usize,
///     opts,
///     Some(in_map),
///     Some(out_map),
/// )?;
/// assert_eq!(res.route, LinsolveRoute::PatchLocal);
/// assert!(res.residual.ok_or("residual not computed")? < 1.0e-8);
/// let half_b = rhs.scale(AnyScalar::new_real(0.5))?;
/// for (_, distance) in res.solution.patch_distances(&half_b)? {
///     assert!(distance < 1.0e-8);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors partitioned_linsolve with the session added.
pub fn partitioned_linsolve_on_session<V>(
    session: &mut Session<'_>,
    operator: &PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    validate_residual_check(&options, "partitioned_linsolve_on_session")?;
    let route_plan = analyze_route(
        "partitioned_linsolve_on_session",
        operator,
        rhs,
        input_mapping.as_ref(),
        output_mapping.as_ref(),
    )?;
    let first_rhs_patch = rhs
        .iter()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?
        .1
        .data();
    let site_positions = template_site_positions(first_rhs_patch);
    let rhs_keys: Vec<Projector> = rhs.iter().map(|(proj, _)| proj.clone()).collect();
    let groups = group_patch_keys(&site_positions, rhs_keys, None)?;
    match route_plan {
        RoutePlan::PatchLocal { diag_blocks } => solve_patch_local_with(
            "partitioned_linsolve_on_session",
            &mut PatchRunner::Session(session),
            &diag_blocks,
            rhs,
            init,
            center,
            options,
            input_mapping,
            output_mapping,
            groups,
        ),
        RoutePlan::GlobalKrylov { .. } => Err(PartitionedTreeTNError::InvalidOptions {
            operation: "partitioned_linsolve_on_session",
            reason: "the operator couples distinct patches (GlobalKrylov route), which has no \
                     session form; use partitioned_linsolve or partitioned_linsolve_on_lanes",
        }),
    }
}

struct PatchSolveOutput<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    bp_norm: f64,
    patch_res: Option<f64>,
    sweeps: usize,
    converged: bool,
    subdomain: SubDomainTreeTN<V>,
}

// INVARIANT: internal patch-local dispatcher mirrors `solve_patch_local` with `operation`, `runner` and `groups` added.
#[allow(clippy::too_many_arguments)]
fn solve_patch_local_with<V>(
    operation: &'static str,
    runner: &mut PatchRunner<'_, '_>,
    diag_blocks: &FxHashMap<Projector, &SubDomainTreeTN<V>>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    groups: Vec<Vec<Projector>>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    let patches: Vec<(&Projector, &SubDomainTreeTN<V>)> = rhs.iter().collect();
    let patch_index_by_proj: FxHashMap<&Projector, usize> = patches
        .iter()
        .enumerate()
        .map(|(idx, (proj, _))| (*proj, idx))
        .collect();
    let grouped_indices: Vec<Vec<usize>> = groups
        .into_iter()
        .map(|group| {
            group
                .into_iter()
                .map(|proj| patch_index_by_proj[&proj])
                .collect()
        })
        .collect();
    let (dispatch_groups, dispatch_order) =
        reorder_for_lpt(runner.lane_count(), grouped_indices, |group| {
            group.iter().fold(WorkCost::ZERO, |acc, &patch_idx| {
                let Some(&(proj, rhs_patch)) = patches.get(patch_idx) else {
                    return acc;
                };
                let op_cost = diag_blocks
                    .get(proj)
                    .map_or(WorkCost::ZERO, |op| WorkCost::of_subdomain(op));
                let init_cost = init
                    .get(proj)
                    .map_or(WorkCost::ZERO, WorkCost::of_subdomain);
                acc.add(op_cost)
                    .add(WorkCost::of_subdomain(rhs_patch))
                    .add(init_cost)
            })
        });
    let first_error_idx = AtomicUsize::new(usize::MAX);

    let inv_a0 = if options.a0.is_zero() {
        None
    } else {
        Some(AnyScalar::new_real(1.0) / options.a0.clone())
    };
    type PatchSlot<V> = (usize, Option<Result<PatchSolveOutput<V>>>);
    let outcome = runner.map_items(
        dispatch_groups,
        |group_patch_indices, session| -> Vec<PatchSlot<V>> {
            {
                let mut group_results = Vec::with_capacity(group_patch_indices.len());
                for patch_idx in group_patch_indices {
                    if patch_idx > first_error_idx.load(Ordering::Acquire) {
                        group_results.push((patch_idx, None));
                        continue;
                    }
                    let (proj, rhs_patch) = patches[patch_idx];

                    let mut solve_one = || -> Result<PatchSolveOutput<V>> {
                        let bp_norm = rhs_patch
                            .data()
                            .clone()
                            .norm_on_session(session)
                            .map_err(PartitionedTreeTNError::from)?;
                        if let Some(op_patch) = diag_blocks.get(proj) {
                            let init_tree = match init.get(proj) {
                                Some(p) => p.data().clone(),
                                None => rhs_patch
                                    .data()
                                    .scale_on_session(AnyScalar::new_real(0.0), session)
                                    .map_err(PartitionedTreeTNError::from)?,
                            };
                            let res = square_linsolve_on_session(
                                op_patch.data(),
                                rhs_patch.data(),
                                init_tree,
                                center,
                                options.clone(),
                                input_mapping.clone(),
                                output_mapping.clone(),
                                session,
                            )
                            .map_err(PartitionedTreeTNError::from)?;
                            let subdomain = SubDomainTreeTN::new_on_session(
                                res.solution,
                                proj.clone(),
                                session,
                            )?;
                            Ok(PatchSolveOutput {
                                bp_norm,
                                patch_res: res.residual,
                                sweeps: res.sweeps,
                                converged: res.converged,
                                subdomain,
                            })
                        } else {
                            let Some(inv_a0) = inv_a0.as_ref() else {
                                return Err(PartitionedTreeTNError::InvalidOptions {
                                    operation,
                                    reason:
                                        "a0 is zero on a patch with no operator block; system is singular",
                                });
                            };
                            let sol_tree = rhs_patch
                                .data()
                                .scale_on_session(inv_a0.clone(), session)
                                .map_err(PartitionedTreeTNError::from)?;
                            let subdomain = SubDomainTreeTN::new_on_session(
                                sol_tree,
                                proj.clone(),
                                session,
                            )?;
                            Ok(PatchSolveOutput {
                                bp_norm,
                                patch_res: Some(0.0),
                                sweeps: 0,
                                converged: true,
                                subdomain,
                            })
                        }
                    };

                    match solve_one() {
                        Ok(result) => group_results.push((patch_idx, Some(Ok(result)))),
                        Err(err) => {
                            first_error_idx.fetch_min(patch_idx, Ordering::AcqRel);
                            group_results.push((patch_idx, Some(Err(err))));
                        }
                    }
                }
                group_results
            }
        },
    )?;
    let per_group = restore_canonical_order(dispatch_order, outcome)?;

    let mut per_patch: Vec<Option<Result<PatchSolveOutput<V>>>> =
        (0..patches.len()).map(|_| None).collect();
    for group_results in per_group {
        for (patch_idx, slot) in group_results {
            per_patch[patch_idx] = slot;
        }
    }

    let mut solution_patches = Vec::with_capacity(patches.len());
    let mut patch_residuals = Vec::with_capacity(patches.len());
    let mut sweeps = Vec::with_capacity(patches.len());
    let mut all_converged = true;
    let mut all_residuals_computed = true;
    let mut b_norm = 0.0_f64;
    let mut residual_abs = 0.0_f64;
    let probe_mode = options.residual_check.is_random_probe();
    let mut max_probe = 0.0_f64;

    for (patch_idx, slot) in per_patch.into_iter().enumerate() {
        let Some(result) = slot else {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: format!(
                    "patch {patch_idx} was skipped without an earlier recorded patch error"
                ),
            });
        };
        let out = result?;
        let (proj, _) = patches[patch_idx];
        b_norm = b_norm.hypot(out.bp_norm);
        if let Some(patch_res) = out.patch_res {
            if probe_mode {
                max_probe = max_probe.max(patch_res);
            } else {
                residual_abs = residual_abs.hypot(patch_res * out.bp_norm);
            }
        } else {
            all_residuals_computed = false;
        }
        all_converged &= out.converged;
        patch_residuals.push((proj.clone(), out.patch_res));
        sweeps.push((proj.clone(), out.sweeps));
        solution_patches.push(out.subdomain);
    }

    let solution = PartitionedTreeTN::from_subdomains(solution_patches)?
        .preserve_compatible_coverage(rhs.coverage())?;
    let residual = if !all_residuals_computed {
        None
    } else if probe_mode {
        Some(max_probe)
    } else if b_norm == 0.0 {
        Some(0.0)
    } else {
        Some(residual_abs / b_norm)
    };

    Ok(PartitionedLinsolveResult {
        solution,
        converged: all_converged,
        residual,
        patch_residuals,
        sweeps,
        krylov_iterations: 0,
        route: LinsolveRoute::PatchLocal,
    })
}

fn solve_patch_local<V>(
    diag_blocks: &FxHashMap<Projector, &SubDomainTreeTN<V>>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    let mut b_norm = 0.0_f64;
    let mut solution_patches = Vec::new();
    let mut patch_residuals = Vec::new();
    let mut sweeps = Vec::new();
    let mut all_converged = true;
    let mut all_residuals_computed = true;
    let mut residual_abs = 0.0_f64;
    let probe_mode = options.residual_check.is_random_probe();
    let mut max_probe = 0.0_f64;

    for (proj, rhs_patch) in rhs {
        let bp_norm = rhs_patch.norm()?;
        b_norm = b_norm.hypot(bp_norm);
        if let Some(op_patch) = diag_blocks.get(proj) {
            let init_tree = match init.get(proj) {
                Some(p) => p.data().clone(),
                None => rhs_patch
                    .data()
                    .scale(AnyScalar::new_real(0.0))
                    .map_err(PartitionedTreeTNError::from)?,
            };
            let res = square_linsolve(
                op_patch.data(),
                rhs_patch.data(),
                init_tree,
                center,
                options.clone(),
                input_mapping.clone(),
                output_mapping.clone(),
            )
            .map_err(PartitionedTreeTNError::from)?;
            if let Some(patch_res) = res.residual {
                if probe_mode {
                    max_probe = max_probe.max(patch_res);
                } else {
                    residual_abs = residual_abs.hypot(patch_res * bp_norm);
                }
            } else {
                all_residuals_computed = false;
            }
            all_converged &= res.converged;
            patch_residuals.push((proj.clone(), res.residual));
            sweeps.push((proj.clone(), res.sweeps));
            solution_patches.push(SubDomainTreeTN::new(res.solution, proj.clone())?);
        } else {
            // Absent operator block is zero: equation reduces to a0 * x_p = b_p.
            if options.a0.is_zero() {
                return Err(PartitionedTreeTNError::InvalidOptions {
                    operation: "partitioned_linsolve",
                    reason: "a0 is zero on a patch with no operator block; system is singular",
                });
            }
            let inv_a0 = AnyScalar::new_real(1.0) / options.a0.clone();
            let sol_tree = rhs_patch
                .data()
                .scale(inv_a0)
                .map_err(PartitionedTreeTNError::from)?;
            patch_residuals.push((proj.clone(), Some(0.0)));
            sweeps.push((proj.clone(), 0));
            solution_patches.push(SubDomainTreeTN::new(sol_tree, proj.clone())?);
        }
    }

    let solution = PartitionedTreeTN::from_subdomains(solution_patches)?
        .preserve_compatible_coverage(rhs.coverage())?;
    let residual = if !all_residuals_computed {
        None
    } else if probe_mode {
        Some(max_probe)
    } else if b_norm == 0.0 {
        Some(0.0)
    } else {
        Some(residual_abs / b_norm)
    };

    Ok(PartitionedLinsolveResult {
        solution,
        converged: all_converged,
        residual,
        patch_residuals,
        sweeps,
        krylov_iterations: 0,
        route: LinsolveRoute::PatchLocal,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_global_krylov<V>(
    operator: &PartitionedTreeTN<V>,
    rhs: &PartitionedTreeTN<V>,
    init: PartitionedTreeTN<V>,
    rhs_projectors: &FxHashSet<Projector>,
    op_output_projectors: &[Projector],
    center: &V,
    options: LinsolveOptions,
    input_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
    output_mapping: Option<HashMap<V, IndexMapping<DynIndex>>>,
) -> Result<PartitionedLinsolveResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'static,
{
    // Restrict initial guess to supported output patches so unsupported patches
    // never enter the Krylov subspace or the returned solution.
    let mut init_patches: Vec<SubDomainTreeTN<V>> = init
        .into_iter()
        .filter(|(proj, _)| {
            rhs_projectors.contains(proj)
                || op_output_projectors
                    .iter()
                    .any(|p_out| p_out.intersection(proj).is_some())
        })
        .map(|(_, patch)| patch)
        .collect();
    if init_patches.is_empty() {
        for (proj, rhs_patch) in rhs {
            let zero_tree = rhs_patch
                .data()
                .scale(AnyScalar::new_real(0.0))
                .map_err(PartitionedTreeTNError::from)?;
            init_patches.push(SubDomainTreeTN::new(zero_tree, proj.clone())?);
        }
    }
    let init_supported = PartitionedTreeTN::from_subdomains(init_patches)?;

    let c_opts = contraction_options_from_linsolve(&options);
    let trunc_opts = options.truncation;
    let a0 = options.a0.clone();
    let a1 = options.a1.clone();

    let apply_a = |x: &PartitionedTreeTN<V>| -> anyhow::Result<PartitionedTreeTN<V>> {
        if a1.is_zero() {
            return Ok(x.scale(a0.clone())?);
        }
        let x_in = match input_mapping.as_ref() {
            Some(map) => reindex_partition(x, map, true)?,
            None => x.clone(),
        };
        let ax_out = operator.contract(&x_in, center, c_opts.clone())?;
        let ax = match output_mapping.as_ref() {
            Some(map) => reindex_partition(&ax_out, map, false)?,
            None => ax_out,
        };
        if a0.is_zero() {
            Ok(ax.scale(a1.clone())?)
        } else {
            Ok(x.axpby_truncated(a0.clone(), &ax, a1.clone(), center, trunc_opts)?)
        }
    };

    let truncate_fn = |x: &mut PartitionedTreeTN<V>| -> anyhow::Result<()> {
        let mut truncated_patches = Vec::with_capacity(x.len());
        for (_, patch) in x.iter() {
            let mut p = patch.clone();
            p.truncate(center, trunc_opts)?;
            truncated_patches.push(p);
        }
        *x = PartitionedTreeTN::from_subdomains(truncated_patches)?;
        Ok(())
    };

    let gmres_opts = GmresOptions {
        max_iter: options.gmres_restart_dim,
        rtol: options.gmres_tol,
        max_restarts: options.gmres_max_restarts,
        verbose: false,
        check_true_residual: true,
    };

    let gmres_res = gmres_with_truncation(
        |x| apply_a(x),
        rhs,
        &init_supported,
        &gmres_opts,
        truncate_fn,
    )
    .map_err(|err| PartitionedTreeTNError::TreeTN {
        source: anyhow::Error::new(err).into(),
    })?;

    // Compute true residual of the whole coupled system.
    let b_norm = rhs.norm()?;
    let residual = if b_norm == 0.0 {
        0.0
    } else {
        let ax = apply_a(&gmres_res.solution).map_err(|err| {
            match err.downcast::<PartitionedTreeTNError>() {
                Ok(e) => e,
                Err(other) => PartitionedTreeTNError::TreeTN {
                    source: other.into(),
                },
            }
        })?;
        let diff = ax
            .axpby(AnyScalar::new_real(1.0), rhs, AnyScalar::new_real(-1.0))
            .map_err(|err| PartitionedTreeTNError::TreeTN {
                source: anyhow::Error::new(err).into(),
            })?;
        diff.norm()? / b_norm
    };

    let solution = gmres_res
        .solution
        .preserve_compatible_coverage(rhs.coverage())?;

    Ok(PartitionedLinsolveResult {
        solution,
        converged: gmres_res.converged,
        residual: Some(residual),
        patch_residuals: Vec::new(),
        sweeps: Vec::new(),
        krylov_iterations: gmres_res.iterations,
        route: LinsolveRoute::GlobalKrylov,
    })
}
