//! Caller-owned lane execution for adaptive merge-refine schedules.

use std::{fmt::Debug, hash::Hash};

use hataori_tenferro::TenferroLanes;
use tensor4all_core::IdxTensor;
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::LinearOperator;

use super::super::engine::ensure_untracked_tree;
use super::super::lanes::{ensure_serial_cpu_lanes, run_on_one_lane};
use super::{
    schedule_merge_refine_on_session, schedule_merge_refine_with_execution, MergeRefineOptions,
    MergeRefineResult, ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
    SubsetOperators,
};
use crate::{DynIndex, Result};

/// Apply leaf operators on caller-owned CPU lanes. Under
/// [`MergePolicy::Tolerance`](super::MergePolicy::Tolerance), also batch the
/// sibling-pair merges of every level that needs no adaptive probe: each region
/// either splits all eligible axes because
/// [`MergeRefineOptions::output_split_depth`] forces it, or has no axis left to
/// refine. Pair jobs start largest estimated cost first,
/// `(chi_left + chi_right)^3`. In a level with an adaptive probe the regions run
/// one after another, and several lanes share the pair merges of one region's
/// candidates: the unsplit candidate, then all single-axis probes, then the joint
/// probe. One region then holds up to `1 + D` candidates for `D` coordinate axes,
/// against two on one lane. All other merge-refine work runs on one lane.
///
/// Arguments and result have the same meaning as [`super::schedule_merge_refine`].
/// A single lane executes the same implementation as that function. With
/// multiple lanes every engine must be serial; canonical error accumulation
/// makes results bit-identical across lane counts on the same host and build.
/// [`MergeRefineOptions::max_parallel_leaf_applications`] bounds concurrent
/// work; a certified `memory_limit` applies to each leaf independently.
///
/// # Errors
///
/// Returns [`crate::PartitionedTreeTNError::InvalidOptions`] for non-serial
/// engines in a multi-lane executor and [`crate::PartitionedTreeTNError::LaneFanOut`]
/// for lane failures. Also returns the errors from [`super::schedule_merge_refine`].
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::{DynIndex, IdxTensor, PartitionedTreeTN,
///     SubDomainTreeTN, TenferroLanes, TreeTN, reconstruction::*};
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_treetn::{IndexMapping, LinearOperator};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let site = DynIndex::new_dyn(2);
/// let tree = TreeTN::from_tensors(vec![IdxTensor::from_dense(
///     vec![site.clone()], vec![3.0, 4.0])?], vec![0usize])?;
/// let state = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let target = ReconstructionTarget::from_partition_on_lanes(&mut lanes, &state)?;
/// let input = DynIndex::new_dyn(2);
/// let output = DynIndex::new_dyn(2);
/// let mpo = TreeTN::from_tensors(vec![IdxTensor::from_dense(
///     vec![input.clone(), output.clone()], vec![1.0, 0.0, 0.0, 1.0])?], vec![0usize])?;
/// let operator = LinearOperator::new(mpo,
///     [(0, IndexMapping { true_index: site.clone(), internal_index: input })].into(),
///     [(0, IndexMapping { true_index: site.clone(), internal_index: output })].into())?;
/// let result = schedule_merge_refine_on_lanes(&mut lanes, &target, &0, &operator,
///     &[site], &SubsetOperatorOptions { unitary: true },
///     ReconstructionTolerance::default(), &MergeRefineOptions::default())?;
/// assert_eq!(result.report().applied_operator_count, 1);
/// assert_eq!(result.report().error_bound, 0.0);
/// assert!((result.into_partition()?.norm()? - 5.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors the serial API and adds the executor.
pub fn schedule_merge_refine_on_lanes<V, OperatorV>(
    lanes: &mut TenferroLanes,
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operator: &LinearOperator<IdxTensor, OperatorV>,
    selection: &[DynIndex],
    subset: &SubsetOperatorOptions,
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_serial_cpu_lanes(lanes, "schedule_merge_refine_on_lanes")?;
    preimage.ensure_untracked()?;
    ensure_untracked_tree(operator.mpo())?;
    if lanes.lane_count() == 1 {
        return run_on_one_lane(lanes, |session| {
            schedule_merge_refine_on_session(
                preimage,
                center,
                SubsetOperators::Single(operator, subset),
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
        SubsetOperators::Single(operator, subset),
        selection,
        tolerance,
        options,
        &mut ScheduleExecution::Lanes(lanes),
    )
}

pub(super) enum ScheduleExecution<'a, 'engine> {
    Session(&'a mut Session<'engine>),
    Lanes(&'a mut TenferroLanes),
}
