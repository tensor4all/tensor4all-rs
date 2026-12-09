//! Adaptive patch-wise truncation on caller-owned scheduler lanes (#1495, #1498).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, SvdTruncationPolicy};
use tensor4all_treetn::TruncationOptions;

use super::lanes_add::{group_patch_keys, patch_logical_key, template_site_positions};
use super::lanes_map::run_in_lanes_lpt;
use super::{ensure_center, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::patching::{
    checked_finite_sum, prepare_adaptive_truncation, subdomain_volume,
    validate_adaptive_truncation_options, BudgetAllocation, TruncationPrep,
};
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

type SitePositions<V> = HashMap<DynIndex, (V, usize, usize)>;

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
/// [`PartitionedTreeTNError::VolumeOverflow`] when the total patch volume
/// overflows `usize`, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when
/// a patch norm or budget is non-finite,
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
    validate_adaptive_truncation_options(cutoff, max_bond_dim)?;
    partitioned.validate_contents()?;
    super::ensure_no_derived_regions(partitioned.derived_regions())?;
    let coverage = partitioned.coverage().map(|cov| cov.to_vec());
    if partitioned.is_empty() {
        return Ok(PartitionedTreeTN::new().with_canonical_coverage(coverage));
    }

    let template = partitioned
        .values()
        .next()
        .ok_or(PartitionedTreeTNError::Empty)?;
    ensure_center(template.data(), center)?;

    let site_positions = template_site_positions(template.data());
    let keys: Vec<Projector> = partitioned.data.keys().cloned().collect();
    let groups = group_patch_keys(&site_positions, keys, item_sites)?;

    let truncated = match allocation {
        BudgetAllocation::Volume => truncate_adaptive_volume_on_lanes(
            lanes,
            partitioned,
            &site_positions,
            groups,
            center,
            cutoff,
            None,
            max_bond_dim,
        )?,
        BudgetAllocation::Norm => truncate_adaptive_norm_on_lanes(
            lanes,
            partitioned,
            groups,
            center,
            cutoff,
            max_bond_dim,
        )?,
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
/// the topology, [`PartitionedTreeTNError::VolumeOverflow`] when patch volumes
/// overflow `usize`, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a
/// patch norm or budget is non-finite, [`PartitionedTreeTNError::LaneFanOut`]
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

    let truncated = truncate_adaptive_volume_on_lanes(
        lanes,
        partitioned,
        &site_positions,
        groups,
        center,
        cutoff,
        Some((reference_norm_squared, total_volume)),
        max_bond_dim,
    )?;
    Ok(truncated.with_canonical_coverage(coverage))
}

#[allow(clippy::too_many_arguments)]
fn truncate_adaptive_volume_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    site_positions: &SitePositions<V>,
    groups: Vec<Vec<Projector>>,
    center: &V,
    cutoff: f64,
    reference: Option<(f64, f64)>,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Phase 1: compute per-patch volume and norm_squared on lanes.
    let norm_results = run_in_lanes_lpt(
        lanes,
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
            let mut group_stats: Vec<(Projector, usize, f64)> = Vec::with_capacity(keys.len());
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
    let grouped_stats: Vec<Vec<(Projector, usize, f64)>> =
        norm_results.into_iter().collect::<Result<Vec<_>>>()?;

    let (reference_norm_squared, total_volume) = match reference {
        Some((ref_norm_sq, ref_total_vol)) => {
            let piece_volume = grouped_stats
                .iter()
                .flat_map(|group| group.iter())
                .try_fold(0usize, |total, (_, v, _)| {
                    total
                        .checked_add(*v)
                        .ok_or(PartitionedTreeTNError::VolumeOverflow)
                })?;
            if ref_total_vol < piece_volume as f64 {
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
            let mut flat_stats: Vec<(&Projector, usize, f64)> = grouped_stats
                .iter()
                .flat_map(|group| group.iter().map(|(p, v, ns)| (p, *v, *ns)))
                .collect();
            flat_stats.sort_by_key(|(p, _, _)| patch_logical_key(p, site_positions));

            let total_volume = flat_stats.iter().try_fold(0usize, |total, (_, v, _)| {
                total
                    .checked_add(*v)
                    .ok_or(PartitionedTreeTNError::VolumeOverflow)
            })?;
            if total_volume == 0 {
                return Ok(PartitionedTreeTN::new());
            }
            let total_norm_squared = checked_finite_sum(flat_stats.iter().map(|(_, _, ns)| *ns))?;
            (total_norm_squared, total_volume as f64)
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
            let local_cutoff_squared = global_cutoff_squared * (volume as f64 / total_volume);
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

    if work_groups.is_empty() {
        return Ok(PartitionedTreeTN::new());
    }

    // Phase 2: truncate retained patches on lanes, keeping the same `item_sites` grouping.
    let trunc_results = run_in_lanes_lpt(
        lanes,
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

    let mut data = HashMap::with_capacity(partitioned.data.len());
    for (projector, patch) in results.into_iter().flatten() {
        data.insert(projector, patch);
    }
    Ok(PartitionedTreeTN {
        data,
        coverage: None,
        derived_regions: Vec::new(),
    })
}

fn truncate_adaptive_norm_on_lanes<V>(
    lanes: &mut TenferroLanes,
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

    let outcome = run_in_lanes_lpt(
        lanes,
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

    let mut data = HashMap::with_capacity(partitioned.data.len());
    for (projector, patch) in results.into_iter().flatten() {
        data.insert(projector, patch);
    }
    Ok(PartitionedTreeTN {
        data,
        coverage: None,
        derived_regions: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_cpu::CpuEngine;
    use tensor4all_core::IdxTensor;
    use tensor4all_treetn::TreeTN;

    #[test]
    fn truncate_adaptive_with_reference_on_lanes_matches_whole_budget_squared() {
        let site_a = DynIndex::new_dyn(2);
        let site_b = DynIndex::new_dyn(3);
        let make = |values: Vec<f64>, proj: Projector| {
            let tensor =
                IdxTensor::from_dense(vec![site_a.clone(), site_b.clone()], values).unwrap();
            let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
            SubDomainTreeTN::new(tree, proj).unwrap()
        };
        let p0 = make(
            vec![10.0, 0.0, 2.0, 0.0, 3.0, 0.0],
            Projector::from_pairs([(site_a.clone(), 0)]).unwrap(),
        );
        let p1 = make(
            vec![0.0, 0.01, 0.0, 0.0, 0.0, 0.0],
            Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 0)]).unwrap(),
        );
        let p2 = make(
            vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
            Projector::from_pairs([(site_a.clone(), 1), (site_b.clone(), 1)]).unwrap(),
        );
        let whole =
            PartitionedTreeTN::from_subdomains(vec![p0.clone(), p1.clone(), p2.clone()]).unwrap();
        let ref_norm_sq = whole.norm_squared().unwrap();
        // Volumes: p0=3, p1=1, p2=1 => total_volume = 5.
        let total_volume = 5.0;
        let piece0 = PartitionedTreeTN::from_subdomains(vec![p0]).unwrap();
        let piece12 = PartitionedTreeTN::from_subdomains(vec![p1, p2]).unwrap();

        let mut ref_lanes = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
        let expected = truncate_adaptive_on_lanes(
            &mut ref_lanes,
            &whole,
            &0,
            0.1,
            BudgetAllocation::Volume,
            None,
            None,
        )
        .unwrap();
        assert_eq!(expected.len(), 2);

        for n_lanes in [1, 2, 4] {
            for item_sites in [None, Some(std::slice::from_ref(&site_a))] {
                let mut lanes =
                    TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect())
                        .unwrap();
                let t0 = truncate_adaptive_with_reference_on_lanes(
                    &mut lanes,
                    &piece0,
                    &0,
                    0.1,
                    ref_norm_sq,
                    total_volume,
                    None,
                    item_sites,
                )
                .unwrap();
                let t12 = truncate_adaptive_with_reference_on_lanes(
                    &mut lanes,
                    &piece12,
                    &0,
                    0.1,
                    ref_norm_sq,
                    total_volume,
                    None,
                    item_sites,
                )
                .unwrap();

                assert_eq!(t0.len() + t12.len(), expected.len());
                for (proj, exp_patch) in expected.iter() {
                    let got_patch = t0.get(proj).or_else(|| t12.get(proj)).unwrap();
                    assert_eq!(
                        got_patch.budget_squared(),
                        exp_patch.budget_squared(),
                        "budget_squared mismatch for n_lanes={n_lanes}, item_sites={item_sites:?}"
                    );
                }
            }
        }
    }
}
