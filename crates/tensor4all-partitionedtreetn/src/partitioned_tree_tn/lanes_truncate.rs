//! Adaptive patch-wise truncation on caller-owned scheduler lanes (#1495, #1498).

use rustc_hash::FxHashMap;
use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, SvdTruncationPolicy};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::TruncationOptions;

use super::lanes_add::{group_patch_keys, patch_logical_key, template_site_positions};
use super::lanes_map::PatchRunner;
use super::{ensure_center, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::patching::{
    checked_finite_sum, prepare_adaptive_truncation, subdomain_volume,
    validate_adaptive_truncation_options, BudgetAllocation, TruncationPrep,
};
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

type SitePositions<V> = FxHashMap<DynIndex, (V, usize, usize)>;

fn truncation_options(
    policy: SvdTruncationPolicy,
    max_bond_dim: Option<usize>,
) -> TruncationOptions {
    let mut options = TruncationOptions::default().with_svd_policy(policy);
    if let Some(cap) = max_bond_dim {
        options = options.with_max_bond_dim(cap);
    }
    options
}

/// Truncate every patch adaptively on caller-owned scheduler lanes.
///
/// This is the lanes counterpart of [`crate::truncate_adaptive`]: it preserves
/// the same [`BudgetAllocation`] rules (`Volume` or `Norm`), bond-dimension
/// cap, coverage, and per-patch budget metadata, while executing every patch
/// norm and truncation on each lane's explicit backend session.
///
/// See [`PartitionedTreeTN::add_on_lanes`] for `item_sites` grouping semantics
/// and the `None` vs. `Some(&[])` distinction. Patches within each lane item
/// run sequentially in deterministic logical `(node_name, axis, coord)` order
/// (independent of `DynIndex` allocation IDs and insertion order), with no
/// `lanes.len() == 1` special case. Results are bit-identical across lane
/// counts, `item_sites` groupings, and `item_sites` slice orderings.
///
/// # Arguments
///
/// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
/// * `partitioned` - Partition to truncate.
/// * `center` - Node of the shared topology that each truncated patch's
///   TreeTN is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `allocation` - [`BudgetAllocation::Volume`] for volume-proportional
///   absolute squared-tail budgets (dropping negligible patches), or
///   [`BudgetAllocation::Norm`] for per-patch relative squared-tail cutoffs
///   (retaining every patch).
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
/// * `item_sites` - Optional subset of projected sites carried by every
///   patch; patches sharing the same projected coordinates on `item_sites` run
///   sequentially in one lane item. Pass `None` for one patch per lane item.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partitioned` carries derived regions.
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for a negative or
/// non-finite `cutoff`, `max_bond_dim == Some(0)`, or a zero-dimension site
/// index, [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` names
/// a site outside the partition's layout or not projected by every patch,
/// [`PartitionedTreeTNError::OverlappingProjectors`],
/// [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`] (including when an
/// `item_sites` index has a dimension different from the partition's site
/// space), or [`PartitionedTreeTNError::DTypeMismatch`] when the stored
/// partition is invalid, [`PartitionedTreeTNError::InvalidCenter`] for a
/// center absent from the topology,
/// [`PartitionedTreeTNError::VolumeOverflow`] when a patch volume exceeds the
/// finite `f64` range, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when
/// a patch norm, volume sum, or budget is non-finite,
/// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or a
/// typed TreeTN error for norm or truncation.
///
/// # Examples
///
/// ```
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_on_lanes, BudgetAllocation, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let patch = |values: Vec<f64>, coord: usize| -> Result<_, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(site.clone(), coord)])?,
///     )?)
/// };
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     patch(vec![10.0, 0.0], 0)?,
///     patch(vec![0.0, 0.01], 1)?,
/// ])?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
///
/// let dropped = truncate_adaptive_on_lanes(
///     &mut lanes,
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     Some(2),
///     None,
/// )?;
/// assert_eq!(dropped.len(), 1);
/// assert!(dropped.contains(&Projector::from_pairs([(site.clone(), 0)])?));
///
/// let kept = truncate_adaptive_on_lanes(
///     &mut lanes,
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Norm,
///     Some(2),
///     None,
/// )?;
/// assert_eq!(kept.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn truncate_adaptive_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    item_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    truncate_adaptive_with_budget_sites_on_lanes(
        lanes,
        partitioned,
        center,
        cutoff,
        allocation,
        max_bond_dim,
        item_sites,
        None,
    )
}

/// Truncate every patch adaptively on caller-owned scheduler lanes, optionally
/// computing [`BudgetAllocation::Volume`] budgets independently per group of patches.
///
/// This is the lanes counterpart of [`crate::truncate_adaptive_with_budget_sites`]
/// and extends [`truncate_adaptive_on_lanes`] with `budget_sites`:
///
/// - When `budget_sites` is `None`, behavior is identical to
///   [`truncate_adaptive_on_lanes`] (one global norm and volume reference over
///   the whole partition).
/// - When `budget_sites` is `Some(sites)`, patches are partitioned by their
///   projected coordinates on `sites`, and under [`BudgetAllocation::Volume`] each
///   group computes its own squared norm `||F_g||²` and total volume `V_g`,
///   assigning each patch `p` in group `g` the squared-tail budget
///   `cutoff * ||F_g||² * (V_p / V_g)`.
/// - [`BudgetAllocation::Norm`] is per patch already and is unaffected by
///   `budget_sites` (though `budget_sites` is still validated).
/// - `item_sites` controls lane scheduling independently of `budget_sites`
///   (including `item_sites == budget_sites`, `item_sites = None`, or any other
///   valid subset of projected sites). Results are bit-identical across lane
///   counts, `item_sites` groupings, and slice orderings.
///
/// # Arguments
///
/// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
/// * `partitioned` - Partition to truncate.
/// * `center` - Node of the shared topology that each truncated patch's
///   TreeTN is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `allocation` - [`BudgetAllocation::Volume`] or [`BudgetAllocation::Norm`].
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
/// * `item_sites` - Optional subset of projected sites carried by every
///   patch; patches sharing the same projected coordinates on `item_sites` run
///   sequentially in one lane item. Pass `None` for one patch per lane item.
/// * `budget_sites` - Optional subset of projected sites carried by every
///   patch that defines independent [`BudgetAllocation::Volume`] budget groups.
///   Pass `None` for a single global reference across the whole partition.
///
/// # Errors
///
/// Returns the same errors as [`truncate_adaptive_on_lanes`], including
/// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` or
/// `budget_sites` names a site outside the partition's layout or not projected
/// by every patch, and [`PartitionedTreeTNError::SiteIndexMismatch`] when an
/// index in `item_sites` or `budget_sites` has a dimension different from the
/// partition's site space.
///
/// # Examples
///
/// ```
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_with_budget_sites_on_lanes, BudgetAllocation, PartitionedTreeTN,
///     Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let outer = DynIndex::new_dyn(2);
/// let inner = DynIndex::new_dyn(2);
/// let patch = |values: Vec<f64>, o: usize, i: usize| -> Result<_, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![outer.clone(), inner.clone()], values)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(outer.clone(), o), (inner.clone(), i)])?,
///     )?)
/// };
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     patch(vec![100.0; 4], 0, 0)?,
///     patch(vec![100.0; 4], 0, 1)?,
///     patch(vec![1e-3; 4], 1, 0)?,
///     patch(vec![1e-3; 4], 1, 1)?,
/// ])?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
/// let outer_slice = std::slice::from_ref(&outer);
/// let kept = truncate_adaptive_with_budget_sites_on_lanes(
///     &mut lanes,
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     None,
///     Some(outer_slice),
///     Some(outer_slice),
/// )?;
/// assert_eq!(kept.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn truncate_adaptive_with_budget_sites_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    item_sites: Option<&[DynIndex]>,
    budget_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    truncate_adaptive_with_budget_sites_with(
        &mut PatchRunner::Lanes(lanes),
        partitioned,
        center,
        cutoff,
        allocation,
        max_bond_dim,
        item_sites,
        budget_sites,
    )
}

/// Truncate every patch adaptively, one patch after another on the caller's
/// `session`.
///
/// This is the session counterpart of [`truncate_adaptive_on_lanes`], for a
/// caller that already holds a [`Session`] (for example inside a lane item)
/// and must not enter the process-global backend. It returns the same patches
/// as [`truncate_adaptive_on_lanes`], bit for bit.
///
/// # Arguments
///
/// * `session` - Explicit session every patch runs on.
/// * `partitioned` - Partition to truncate.
/// * `center` - Node of the shared topology that each truncated patch's
///   TreeTN is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `allocation` - [`BudgetAllocation::Volume`] or [`BudgetAllocation::Norm`].
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
///
/// # Errors
///
/// Returns the same errors as [`truncate_adaptive_on_lanes`] except
/// [`PartitionedTreeTNError::InvalidItemSites`] and
/// [`PartitionedTreeTNError::LaneFanOut`].
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_on_session, BudgetAllocation, PartitionedTreeTN, Projector,
///     SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let patch = |values: Vec<f64>, v: usize| -> Result<_, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), v)])?)?)
/// };
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     patch(vec![10.0, 0.0], 0)?,
///     patch(vec![0.0, 1.0e-4], 1)?,
/// ])?;
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// // Under `Volume`, the tiny patch falls below its share of the budget and is dropped.
/// let truncated = truncate_adaptive_on_session(
///     &mut session,
///     &partition,
///     &0,
///     1.0e-6,
///     BudgetAllocation::Volume,
///     None,
/// )?;
/// assert_eq!(truncated.len(), 1);
/// assert!(truncated.contains(&Projector::from_pairs([(site, 0)])?));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn truncate_adaptive_on_session<V>(
    session: &mut Session<'_>,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    truncate_adaptive_with_budget_sites_with(
        &mut PatchRunner::Session(session),
        partitioned,
        center,
        cutoff,
        allocation,
        max_bond_dim,
        None,
        None,
    )
}

/// Truncate every patch adaptively, one patch after another on the caller's
/// `session`, optionally computing [`BudgetAllocation::Volume`] budgets
/// independently per group of patches.
///
/// This is the session counterpart of
/// [`truncate_adaptive_with_budget_sites_on_lanes`] (see there for
/// `budget_sites`) and returns the same patches, bit for bit.
///
/// # Arguments
///
/// * `session` - Explicit session every patch runs on.
/// * `partitioned` - Partition to truncate.
/// * `center` - Node of the shared topology that each truncated patch's
///   TreeTN is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `allocation` - [`BudgetAllocation::Volume`] or [`BudgetAllocation::Norm`].
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
/// * `budget_sites` - Optional subset of projected sites carried by every
///   patch that defines independent [`BudgetAllocation::Volume`] budget groups.
///   Pass `None` for a single global reference across the whole partition.
///
/// # Errors
///
/// Returns the same errors as [`truncate_adaptive_with_budget_sites_on_lanes`]
/// except [`PartitionedTreeTNError::LaneFanOut`];
/// [`PartitionedTreeTNError::InvalidItemSites`] refers to `budget_sites`.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_with_budget_sites_on_session, BudgetAllocation, PartitionedTreeTN,
///     Projector, SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::TreeTN;
///
/// let outer = DynIndex::new_dyn(2);
/// let inner = DynIndex::new_dyn(2);
/// let patch = |values: Vec<f64>, o: usize, i: usize| -> Result<_, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![outer.clone(), inner.clone()], values)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(outer.clone(), o), (inner.clone(), i)])?,
///     )?)
/// };
/// let partition = PartitionedTreeTN::from_subdomains(vec![
///     patch(vec![100.0; 4], 0, 0)?,
///     patch(vec![100.0; 4], 0, 1)?,
///     patch(vec![1e-3; 4], 1, 0)?,
///     patch(vec![1e-3; 4], 1, 1)?,
/// ])?;
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// // Each `outer` group has its own budget, so the small group survives.
/// let kept = truncate_adaptive_with_budget_sites_on_session(
///     &mut session,
///     &partition,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     None,
///     Some(std::slice::from_ref(&outer)),
/// )?;
/// assert_eq!(kept.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn truncate_adaptive_with_budget_sites_on_session<V>(
    session: &mut Session<'_>,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    budget_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    truncate_adaptive_with_budget_sites_with(
        &mut PatchRunner::Session(session),
        partitioned,
        center,
        cutoff,
        allocation,
        max_bond_dim,
        None,
        budget_sites,
    )
}

#[allow(clippy::too_many_arguments)]
fn truncate_adaptive_with_budget_sites_with<V>(
    runner: &mut PatchRunner<'_, '_>,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    allocation: BudgetAllocation,
    max_bond_dim: Option<usize>,
    item_sites: Option<&[DynIndex]>,
    budget_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_adaptive_truncation_options(cutoff, max_bond_dim)?;
    partitioned.validate_contents()?;
    super::ensure_no_derived_regions(partitioned.derived_regions())?;
    let coverage = partitioned.coverage().map(|cov| cov.to_vec());
    if partitioned.is_empty() {
        return Ok(PartitionedTreeTN::new()
            .with_canonical_coverage(coverage)
            .with_site_indices_if_none(partitioned.site_indices_opt()));
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;

    let site_positions = template_site_positions(template.data());
    let keys: Vec<Projector> = partitioned.data.keys().cloned().collect();
    let groups = group_patch_keys(&site_positions, keys.clone(), item_sites)?;
    let budget_groups = match budget_sites {
        Some(sites) => Some(group_patch_keys(&site_positions, keys, Some(sites))?),
        None => None,
    };

    let truncated = match allocation {
        BudgetAllocation::Volume => truncate_adaptive_volume_with(
            runner,
            partitioned,
            &site_positions,
            groups,
            budget_groups,
            center,
            cutoff,
            None,
            max_bond_dim,
        )?,
        BudgetAllocation::Norm => {
            truncate_adaptive_norm_with(runner, partitioned, groups, center, cutoff, max_bond_dim)?
        }
    };
    Ok(truncated.with_canonical_coverage(coverage))
}

/// Truncate every patch with volume-proportional budgets against an external
/// reference on caller-owned scheduler lanes.
///
/// This is the lanes counterpart of [`crate::truncate_adaptive_with_reference`]:
/// it assigns each patch the squared-tail budget
/// `cutoff * reference_norm_squared * (patch_volume / total_volume)`, where
/// `patch_volume` is the product of the dimensions of the site indices the
/// patch's projector leaves free. Any patch whose squared norm is at or below
/// its budget is dropped; retained patches are truncated with the absolute
/// squared-tail policy and record their `budget_squared`, while executing every
/// patch norm and truncation on each lane's explicit backend session.
///
/// A `reference_norm_squared` smaller than the piece's own squared norm is
/// accepted: budgets shrink proportionally and fewer patches are dropped.
///
/// When `partitioned` is empty and `total_volume == 0.0`, this returns an empty
/// partition (preserving coverage metadata). For a non-empty partition,
/// `total_volume` must be at least the sum of the patch volumes in `partitioned`.
///
/// See [`PartitionedTreeTN::add_on_lanes`] for `item_sites` grouping semantics
/// and the `None` vs. `Some(&[])` distinction. Results are bit-identical across
/// lane counts, `item_sites` groupings, and `item_sites` slice orderings.
///
/// # Arguments
///
/// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
/// * `partitioned` - Partition (or disjoint piece of a partition) to truncate.
/// * `center` - Node of the shared topology that each truncated patch's
///   TreeTN is canonicalized towards.
/// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
/// * `reference_norm_squared` - External reference squared norm (must be finite
///   and positive when `total_volume > 0.0`, and finite and non-negative when
///   `total_volume == 0.0`).
/// * `total_volume` - External reference total volume (must be finite,
///   non-negative, and at least the sum of patch volumes in `partitioned`).
/// * `max_bond_dim` - Optional positive upper bound on every internal bond
///   dimension.
/// * `item_sites` - Optional subset of projected sites carried by every
///   patch; patches sharing the same projected coordinates on `item_sites` run
///   sequentially in one lane item. Pass `None` for one patch per lane item.
///
/// # Returns
///
/// A new [`PartitionedTreeTN`] containing the retained truncated patches (with
/// their assigned `budget_squared` metadata) and the input's coverage metadata.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partitioned` carries
/// derived regions, [`PartitionedTreeTNError::InvalidOptions`] for a negative or
/// non-finite `cutoff`, `max_bond_dim == Some(0)`, a negative or non-finite
/// `total_volume`, a `total_volume` smaller than the sum of patch volumes in
/// `partitioned`, a negative or non-finite `reference_norm_squared`, a zero
/// `reference_norm_squared` with a non-zero `total_volume`, or a zero-dimension
/// site index, [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites`
/// names a site outside the partition's layout or not projected by every patch,
/// [`PartitionedTreeTNError::OverlappingProjectors`],
/// [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`] (including when an `item_sites`
/// index has a dimension different from the partition's site space), or
/// [`PartitionedTreeTNError::DTypeMismatch`] when the stored partition is
/// invalid, [`PartitionedTreeTNError::InvalidCenter`] for a center absent from
/// the topology, [`PartitionedTreeTNError::VolumeOverflow`] when a patch volume
/// exceeds the finite `f64` range, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a
/// patch norm, volume sum, or budget is non-finite, [`PartitionedTreeTNError::LaneFanOut`]
/// when the lane executor fails, or a typed TreeTN error for norm or truncation.
///
/// # Examples
///
/// Note: `whole.norm_squared()` below requires full coverage and returns an
/// error on a partition with partial coverage.
///
/// ```
/// use std::collections::HashSet;
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     truncate_adaptive_on_lanes, truncate_adaptive_with_reference_on_lanes, BudgetAllocation,
///     PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::TreeTN;
///
/// let site = DynIndex::new_dyn(2);
/// let patch = |values: Vec<f64>, coord: usize| -> Result<_, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(
///         tree,
///         Projector::from_pairs([(site.clone(), coord)])?,
///     )?)
/// };
/// let p0 = patch(vec![10.0, 0.0], 0)?;
/// let p1 = patch(vec![0.0, 0.01], 1)?;
/// let whole = PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone()])?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
///
/// let expected = truncate_adaptive_on_lanes(
///     &mut lanes,
///     &whole,
///     &0,
///     0.1,
///     BudgetAllocation::Volume,
///     Some(2),
///     None,
/// )?;
/// let ref_norm_sq = whole.norm_squared()?;
/// let piece0 = PartitionedTreeTN::from_subdomains(vec![p0])?;
/// let piece1 = PartitionedTreeTN::from_subdomains(vec![p1])?;
/// let t0 = truncate_adaptive_with_reference_on_lanes(
///     &mut lanes,
///     &piece0,
///     &0,
///     0.1,
///     ref_norm_sq,
///     2.0,
///     Some(2),
///     None,
/// )?;
/// let t1 = truncate_adaptive_with_reference_on_lanes(
///     &mut lanes,
///     &piece1,
///     &0,
///     0.1,
///     ref_norm_sq,
///     2.0,
///     Some(2),
///     None,
/// )?;
/// let got_keys: HashSet<_> = t0.projectors().chain(t1.projectors()).cloned().collect();
/// let exp_keys: HashSet<_> = expected.projectors().cloned().collect();
/// assert_eq!(got_keys, exp_keys);
/// assert_eq!(t1.len(), 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn truncate_adaptive_with_reference_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    center: &V,
    cutoff: f64,
    reference_norm_squared: f64,
    total_volume: f64,
    max_bond_dim: Option<usize>,
    item_sites: Option<&[DynIndex]>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let coverage = match prepare_adaptive_truncation(
        partitioned,
        center,
        cutoff,
        max_bond_dim,
        Some((reference_norm_squared, total_volume)),
    )? {
        TruncationPrep::Empty(empty) => return Ok(empty),
        TruncationPrep::Ready { coverage } => coverage,
    };

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    let site_positions = template_site_positions(template.data());
    let keys: Vec<Projector> = partitioned.data.keys().cloned().collect();
    let groups = group_patch_keys(&site_positions, keys, item_sites)?;

    let truncated = truncate_adaptive_volume_with(
        &mut PatchRunner::Lanes(lanes),
        partitioned,
        &site_positions,
        groups,
        None,
        center,
        cutoff,
        Some((reference_norm_squared, total_volume)),
        max_bond_dim,
    )?;
    Ok(truncated.with_canonical_coverage(coverage))
}

#[allow(clippy::too_many_arguments)]
fn truncate_adaptive_volume_with<V>(
    runner: &mut PatchRunner<'_, '_>,
    partitioned: &PartitionedTreeTN<V>,
    site_positions: &SitePositions<V>,
    groups: Vec<Vec<Projector>>,
    budget_groups: Option<Vec<Vec<Projector>>>,
    center: &V,
    cutoff: f64,
    reference: Option<(f64, f64)>,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Phase 1: compute per-patch volume and norm_squared on lanes.
    let norm_results = runner.run_lpt(
        groups,
        |keys| {
            keys.iter().fold(WorkCost::ZERO, |acc, projector| {
                acc.add(
                    partitioned
                        .data
                        .get(projector)
                        .map_or(WorkCost::ZERO, WorkCost::of_subdomain),
                )
            })
        },
        |keys, session| {
            let mut group_stats: Vec<(Projector, f64, f64)> = Vec::with_capacity(keys.len());
            for projector in keys {
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    continue;
                };
                let volume = subdomain_volume(subdomain)?;
                let mut data = subdomain.data().clone();
                let norm_squared = data
                    .norm_squared_on_session(session)
                    .map_err(PartitionedTreeTNError::from)?;
                if !norm_squared.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                group_stats.push((projector, volume, norm_squared));
            }
            Ok(group_stats)
        },
    )?;
    let grouped_stats: Vec<Vec<(Projector, f64, f64)>> =
        norm_results.into_iter().collect::<Result<Vec<_>>>()?;

    let work_groups: Vec<Vec<(Projector, f64)>> = if let Some(budget_groups) = budget_groups {
        let stats_by_projector: FxHashMap<&Projector, (f64, f64)> = grouped_stats
            .iter()
            .flat_map(|group| group.iter().map(|(p, v, ns)| (p, (*v, *ns))))
            .collect();
        let mut retained_budgets: FxHashMap<Projector, f64> =
            FxHashMap::with_capacity_and_hasher(stats_by_projector.len(), Default::default());
        for group_keys in budget_groups {
            let present: Vec<(Projector, (f64, f64))> = group_keys
                .into_iter()
                .filter_map(|projector| {
                    stats_by_projector
                        .get(&projector)
                        .map(|&stats| (projector, stats))
                })
                .collect();
            let group_items: Vec<(f64, f64)> = present.iter().map(|&(_, stats)| stats).collect();
            let budgets = crate::patching::volume_group_budgets(&group_items, cutoff)?;
            for ((projector, _), budget) in present.into_iter().zip(budgets) {
                if let Some(local_cutoff_squared) = budget {
                    retained_budgets.insert(projector, local_cutoff_squared);
                }
            }
        }
        let mut work_groups: Vec<Vec<(Projector, f64)>> = Vec::with_capacity(grouped_stats.len());
        for group in grouped_stats {
            let mut retained: Vec<(Projector, f64)> = Vec::with_capacity(group.len());
            for (projector, _, _) in group {
                if let Some(local_cutoff_squared) = retained_budgets.remove(&projector) {
                    retained.push((projector, local_cutoff_squared));
                }
            }
            if !retained.is_empty() {
                work_groups.push(retained);
            }
        }
        work_groups
    } else {
        let (reference_norm_squared, total_volume) = match reference {
            Some((ref_norm_sq, ref_total_vol)) => {
                // Sort a flat view by `patch_logical_key` so `piece_volume` is
                // summed in the exact same order regardless of lane count,
                // `item_sites` grouping, or `DynIndex` allocation IDs.
                let mut flat_stats: Vec<(&Projector, f64, f64)> = grouped_stats
                    .iter()
                    .flat_map(|group| group.iter().map(|(p, v, ns)| (p, *v, *ns)))
                    .collect();
                flat_stats.sort_by_key(|(p, _, _)| patch_logical_key(p, site_positions));

                let piece_volume =
                    checked_finite_sum(flat_stats.iter().map(|(_, volume, _)| *volume))?;
                if ref_total_vol < piece_volume {
                    return Err(PartitionedTreeTNError::InvalidOptions {
                        operation: "patching",
                        reason:
                            "total_volume must be at least the sum of patch volumes in the partition",
                    });
                }
                (ref_norm_sq, ref_total_vol)
            }
            None => {
                // Sort a flat view by `patch_logical_key` so `total_norm_squared` is
                // summed in the exact same order regardless of lane count, `item_sites`
                // grouping, or `DynIndex` allocation IDs.
                let mut flat_stats: Vec<(&Projector, f64, f64)> = grouped_stats
                    .iter()
                    .flat_map(|group| group.iter().map(|(p, v, ns)| (p, *v, *ns)))
                    .collect();
                flat_stats.sort_by_key(|(p, _, _)| patch_logical_key(p, site_positions));

                let total_volume =
                    checked_finite_sum(flat_stats.iter().map(|(_, volume, _)| *volume))?;
                if total_volume == 0.0 {
                    return Ok(PartitionedTreeTN::new()
                        .with_site_indices_if_none(partitioned.site_indices_opt()));
                }
                let total_norm_squared =
                    checked_finite_sum(flat_stats.iter().map(|(_, _, ns)| *ns))?;
                (total_norm_squared, total_volume)
            }
        };
        let global_cutoff_squared = cutoff * reference_norm_squared;
        if !global_cutoff_squared.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }

        let mut work_groups: Vec<Vec<(Projector, f64)>> = Vec::with_capacity(grouped_stats.len());
        for group in grouped_stats {
            let mut retained: Vec<(Projector, f64)> = Vec::with_capacity(group.len());
            for (projector, volume, norm_squared) in group {
                let local_cutoff_squared = global_cutoff_squared * (volume / total_volume);
                if !local_cutoff_squared.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                if norm_squared <= local_cutoff_squared {
                    continue;
                }
                retained.push((projector, local_cutoff_squared));
            }
            if !retained.is_empty() {
                work_groups.push(retained);
            }
        }
        work_groups
    };

    if work_groups.is_empty() {
        return Ok(
            PartitionedTreeTN::new().with_site_indices_if_none(partitioned.site_indices_opt())
        );
    }

    // Phase 2: truncate retained patches on lanes, keeping the same `item_sites` grouping.
    let trunc_results = runner.run_lpt(
        work_groups,
        |items| {
            items.iter().fold(WorkCost::ZERO, |acc, (projector, _)| {
                acc.add(
                    partitioned
                        .data
                        .get(projector)
                        .map_or(WorkCost::ZERO, WorkCost::of_subdomain),
                )
            })
        },
        |items, session| {
            let mut results: Vec<(Projector, SubDomainTreeTN<V>)> = Vec::with_capacity(items.len());
            for (projector, local_cutoff_squared) in items {
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    continue;
                };
                let mut patch = subdomain.clone();
                let policy = SvdTruncationPolicy::new(local_cutoff_squared)
                    .with_squared_values()
                    .with_discarded_tail_sum()
                    .with_absolute();
                let options = truncation_options(policy, max_bond_dim);
                patch.truncate_on_session(center, options, session)?;
                let patch = patch.with_budget_squared(local_cutoff_squared)?;
                results.push((projector, patch));
            }
            Ok(results)
        },
    )?;
    let results = trunc_results.into_iter().collect::<Result<Vec<_>>>()?;

    let mut data = FxHashMap::with_capacity_and_hasher(partitioned.data.len(), Default::default());
    for (projector, patch) in results.into_iter().flatten() {
        data.insert(projector, patch);
    }
    Ok(PartitionedTreeTN {
        data,
        coverage: None,
        derived_regions: Vec::new(),
        site_indices: partitioned.site_indices.clone(),
    })
}

fn truncate_adaptive_norm_with<V>(
    runner: &mut PatchRunner<'_, '_>,
    partitioned: &PartitionedTreeTN<V>,
    groups: Vec<Vec<Projector>>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum()
        .with_relative();
    let options = truncation_options(policy, max_bond_dim);

    let outcome = runner.run_lpt(
        groups,
        |keys| {
            keys.iter().fold(WorkCost::ZERO, |acc, projector| {
                acc.add(
                    partitioned
                        .data
                        .get(projector)
                        .map_or(WorkCost::ZERO, WorkCost::of_subdomain),
                )
            })
        },
        |keys, session| {
            let mut results: Vec<(Projector, SubDomainTreeTN<V>)> = Vec::with_capacity(keys.len());
            for projector in keys {
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    continue;
                };
                let mut patch = subdomain.clone();
                let mut data = patch.data().clone();
                let norm_squared = data
                    .norm_squared_on_session(session)
                    .map_err(PartitionedTreeTNError::from)?;
                if !norm_squared.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                patch.truncate_on_session(center, options, session)?;
                results.push((projector, patch.without_budget_squared()));
            }
            Ok(results)
        },
    )?;
    let results = outcome.into_iter().collect::<Result<Vec<_>>>()?;

    let mut data = FxHashMap::with_capacity_and_hasher(partitioned.data.len(), Default::default());
    for (projector, patch) in results.into_iter().flatten() {
        data.insert(projector, patch);
    }
    Ok(PartitionedTreeTN {
        data,
        coverage: None,
        derived_regions: Vec::new(),
        site_indices: partitioned.site_indices.clone(),
    })
}

#[cfg(test)]
mod tests;
