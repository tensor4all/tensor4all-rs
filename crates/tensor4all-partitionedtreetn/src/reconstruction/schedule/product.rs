//! Multi-factor subset-operator product scheduling (certified or isometric passes).

use std::{collections::HashSet, fmt::Debug, hash::Hash};

use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, IdxTensor};
use tensor4all_tensorbackend::ExecutionEngine;
use tensor4all_treetn::LinearOperator;

use super::super::engine::{ensure_untracked_tree, host_session};
use super::super::lanes::{ensure_serial_cpu_lanes, run_on_one_lane};
use super::super::{invalid, SubsetOperatorOptions};
use super::{
    schedule_merge_refine_on_session, schedule_merge_refine_with_execution, MergeRefineOptions,
    MergeRefineResult, OperatorApplication, ReconstructionTarget, ReconstructionTolerance,
    ScheduleExecution, SubsetOperators,
};
use crate::Result;

/// Schedule a sequence of square subset operators, applied pass by pass to
/// every input leaf under certified or isometric application.
///
/// `factors` are applied in order to each input patch without forming the product
/// MPO, preserving the original state topology between passes. Each pair
/// contains an operator and its selected state indices in sorted operator-node
/// order, as in [`super::schedule_merge_refine`]. Their selections must be
/// nonempty and disjoint, and their union must equal `selection`. Each factor
/// must also have one input and one output mapping per node with matching
/// internal dimensions.
///
/// `options.application` must be [`OperatorApplication::Certified`] or
/// [`OperatorApplication::Isometric`].
///
/// Under [`OperatorApplication::Certified`], before
/// processing any leaf, the scheduler computes a safe upper bound
/// `M_k >= ||A_k||_2` for each constructed factor `A_k` (using the `A_k^H A_k -
/// alpha I` defect when it fits within memory limits and falling back to `||A_k||_F`
/// otherwise). When pass `k` finishes with certified error `e_k`, later passes
/// amplify it by `W_k = prod_{j > k} M_j`, so the leaf contribution is
/// `sum_k W_k e_k`. Each pass divides the remaining leaf budget in final-output
/// units equally across the remaining passes and scales the local pass budget
/// down by `W_k`.
///
/// `subset.unitary` selects whether `reference_scale` keeps `preimage.reference_scale()`
/// (`true`) or multiplies it by `prod_k M_k` (`false`); the propagated factor
/// bounds `M_k` are always enforced regardless of `subset.unitary`.
///
/// Under [`OperatorApplication::Isometric`], `subset.unitary` must be `true`:
/// it asserts that every factor is an isometry up to the caller's `defect`,
/// a bound on `||A_k^H A_k - I||_2` that the scheduler does not check (see
/// [`OperatorApplication::isometric_with_defect`]). Each pass fits its factor
/// and charges its error from the overlap plus the defect term
/// `defect ||x||^2` on its own input, as described on
/// [`OperatorApplication::Isometric`]. Each factor amplifies an earlier pass's
/// error by `M_k = sqrt(1 + defect)`, rounded up by one ULP, so the leaf
/// contribution is again `sum_k W_k e_k`. With `defect = 0` (the default of
/// [`OperatorApplication::isometric`]), `M_k` is exactly `1` and the pass
/// errors add. Neither mode forms the product MPO or falls back to it.
///
/// `center`, `selection`, `tolerance`, `options`, and `exec` otherwise have the
/// same meaning as in [`super::schedule_merge_refine`]. Operator construction
/// error and backend roundoff beyond the norm-bound margins are excluded.
///
/// # Errors
///
/// Returns [`crate::PartitionedTreeTNError::InvalidOptions`] for fewer than two
/// factors, invalid or overlapping selections, mismatched per-node input/output
/// dimensions, an application other than certified or isometric, an isometric
/// application without `subset.unitary`, or the invalid options documented on
/// [`super::schedule_merge_refine`]. Also propagates topology, memory, operator,
/// fit, and backend errors, including
/// [`crate::PartitionedTreeTNError::IsometricBudgetUnreachable`].
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::*, PartitionedTreeTN, SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_treetn::{ApplyOptions, IndexMapping, LinearOperator, TreeTN};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sites = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(sites.clone(), vec![1.0, 2.0, 3.0, 4.0])?],
///     vec![0usize],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut engine = CpuEngine::serial();
/// let preimage = ReconstructionTarget::from_partition(&state, &mut engine)?;
/// let scale_op = |site: &DynIndex, factor: f64| -> Result<_, Box<dyn std::error::Error>> {
///     let input = DynIndex::new_dyn(2);
///     let output = DynIndex::new_dyn(2);
///     let mpo = TreeTN::from_tensors(vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()], vec![factor, 0.0, 0.0, factor],
///     )?], vec![0usize])?;
///     Ok(LinearOperator::new(mpo,
///         [(0, IndexMapping { true_index: site.clone(), internal_index: input })].into(),
///         [(0, IndexMapping { true_index: site.clone(), internal_index: output })].into())?)
/// };
/// let (left, right) = (scale_op(&sites[0], 1.0)?, scale_op(&sites[1], 2.0)?);
/// let factors = [(&left, &sites[0..1]), (&right, &sites[1..2])];
/// let options = MergeRefineOptions {
///     application: OperatorApplication::certified(0.5), ..Default::default()
/// };
/// let result = schedule_merge_refine_product(
///     &preimage, &0, &factors, &sites, &SubsetOperatorOptions { unitary: true },
///     ReconstructionTolerance { rtol: 1e-8, atol: 0.0 }, &options, &mut engine,
/// )?;
/// assert!(result.report().application_error_bound.unwrap() <= 0.5 * result.report().absolute_tolerance);
/// assert!((result.into_partition()?.norm()? - 2.0 * 30.0_f64.sqrt()).abs() < 1e-10);
///
/// // Two isometries (a Hadamard gate on each site), fitted with measured errors.
/// let h = std::f64::consts::FRAC_1_SQRT_2;
/// let hadamard = |site: &DynIndex| -> Result<_, Box<dyn std::error::Error>> {
///     let input = DynIndex::new_dyn(2);
///     let output = DynIndex::new_dyn(2);
///     let mpo = TreeTN::from_tensors(vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()], vec![h, h, h, -h],
///     )?], vec![0usize])?;
///     Ok(LinearOperator::new(mpo,
///         [(0, IndexMapping { true_index: site.clone(), internal_index: input })].into(),
///         [(0, IndexMapping { true_index: site.clone(), internal_index: output })].into())?)
/// };
/// let (left, right) = (hadamard(&sites[0])?, hadamard(&sites[1])?);
/// let factors = [(&left, &sites[0..1]), (&right, &sites[1..2])];
/// let options = MergeRefineOptions {
///     application: OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
///     ..Default::default()
/// };
/// let result = schedule_merge_refine_product(
///     &preimage, &0, &factors, &sites, &SubsetOperatorOptions { unitary: true },
///     ReconstructionTolerance { rtol: 1e-6, atol: 0.0 }, &options, &mut engine,
/// )?;
/// let report = result.report().clone();
/// assert!(report.application_error_bound.unwrap() <= 0.5 * report.absolute_tolerance);
/// // The transform is unitary: the norm sqrt(30) is preserved within the error.
/// assert!((result.into_partition()?.norm()? - 30.0_f64.sqrt()).abs() <= report.error_bound);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // Mirrors `schedule_merge_refine` with `factors`.
pub fn schedule_merge_refine_product<V, OperatorV>(
    preimage: &ReconstructionTarget<V>,
    center: &V,
    factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
    selection: &[DynIndex],
    subset: &SubsetOperatorOptions,
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
    exec: &mut dyn ExecutionEngine,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_factors(factors, selection, &options.application)?;
    let mut session = host_session(exec)?;
    preimage.ensure_untracked()?;
    for (operator, _) in factors {
        ensure_untracked_tree(operator.mpo())?;
    }
    schedule_merge_refine_on_session(
        preimage,
        center,
        SubsetOperators::Product(factors, subset),
        selection,
        tolerance,
        options,
        &mut session,
    )
}

fn validate_factors<V, OperatorV>(
    factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
    selection: &[DynIndex],
    application: &OperatorApplication<V>,
) -> Result<()>
where
    OperatorV: Clone + Hash + Eq + Send + Sync + Debug,
{
    if factors.len() < 2 {
        return Err(invalid("an operator product requires at least two factors"));
    }
    if !matches!(
        application,
        OperatorApplication::Certified { .. } | OperatorApplication::Isometric { .. }
    ) {
        return Err(invalid(
            "an operator product requires certified or isometric application",
        ));
    }
    let selected: HashSet<_> = selection.iter().collect();
    let mut covered = HashSet::with_capacity(selection.len());
    if selected.len() != selection.len()
        || factors.iter().any(|(_, indices)| {
            indices.is_empty()
                || indices
                    .iter()
                    .any(|index| !selected.contains(index) || !covered.insert(index))
        })
        || covered.len() != selected.len()
    {
        return Err(invalid(
            "factor selections must be nonempty, disjoint, and cover the selected indices exactly",
        ));
    }
    Ok(())
}

/// Apply an operator product independently to input leaves on caller-owned CPU lanes.
///
/// This is the lane counterpart of [`schedule_merge_refine_product`]:
/// it retains the same ordered error accounting and serial merge-refine trajectory,
/// so its output and numerical report are bitwise identical across lane counts.
/// A single lane executes the serial path. Multi-lane engines must be serial;
/// [`MergeRefineOptions::max_parallel_leaf_applications`] limits concurrent leaf
/// work, and under certified application each leaf retains its memory limit.
///
/// # Errors
/// Returns [`crate::PartitionedTreeTNError::InvalidOptions`] for non-serial
/// engines in a multi-lane executor, and [`crate::PartitionedTreeTNError::LaneFanOut`]
/// for lane failures. Also returns the errors documented by
/// [`schedule_merge_refine_product`].
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::*, PartitionedTreeTN, SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_partitionedtreetn::TenferroLanes;
/// use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sites = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
/// let tree = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(sites.clone(), vec![1.0, 2.0, 3.0, 4.0])?],
///     vec![0usize],
/// )?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let preimage = ReconstructionTarget::from_partition_on_lanes(&mut lanes, &state)?;
/// let scale_op = |site: &DynIndex, factor: f64| -> Result<_, Box<dyn std::error::Error>> {
///     let input = DynIndex::new_dyn(2);
///     let output = DynIndex::new_dyn(2);
///     let mpo = TreeTN::from_tensors(vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()], vec![factor, 0.0, 0.0, factor],
///     )?], vec![0usize])?;
///     Ok(LinearOperator::new(mpo,
///         [(0, IndexMapping { true_index: site.clone(), internal_index: input })].into(),
///         [(0, IndexMapping { true_index: site.clone(), internal_index: output })].into())?)
/// };
/// let (left, right) = (scale_op(&sites[0], 1.0)?, scale_op(&sites[1], 2.0)?);
/// let factors = [(&left, &sites[0..1]), (&right, &sites[1..2])];
/// let options = MergeRefineOptions {
///     application: OperatorApplication::certified(0.5), ..Default::default()
/// };
/// let result = schedule_merge_refine_product_on_lanes(
///     &mut lanes, &preimage, &0, &factors, &sites, &SubsetOperatorOptions { unitary: true },
///     ReconstructionTolerance { rtol: 1e-8, atol: 0.0 }, &options,
/// )?;
/// assert!(result.report().application_error_bound.is_some_and(|bound|
///     bound <= 0.5 * result.report().absolute_tolerance));
/// assert!((result.into_partition()?.norm()? - 2.0 * 30.0_f64.sqrt()).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors the serial API and adds the executor.
pub fn schedule_merge_refine_product_on_lanes<V, OperatorV>(
    lanes: &mut TenferroLanes,
    preimage: &ReconstructionTarget<V>,
    center: &V,
    factors: &[(&LinearOperator<IdxTensor, OperatorV>, &[DynIndex])],
    selection: &[DynIndex],
    subset: &SubsetOperatorOptions,
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_factors(factors, selection, &options.application)?;
    ensure_serial_cpu_lanes(lanes, "schedule_merge_refine_product_on_lanes")?;
    preimage.ensure_untracked()?;
    for (operator, _) in factors {
        ensure_untracked_tree(operator.mpo())?;
    }
    if lanes.lane_count() == 1 {
        return run_on_one_lane(lanes, |session| {
            schedule_merge_refine_on_session(
                preimage,
                center,
                SubsetOperators::Product(factors, subset),
                selection,
                tolerance,
                options,
                session,
            )
        });
    }
    schedule_merge_refine_with_execution(
        preimage,
        center,
        SubsetOperators::Product(factors, subset),
        selection,
        tolerance,
        options,
        &mut ScheduleExecution::Lanes(lanes),
    )
}
