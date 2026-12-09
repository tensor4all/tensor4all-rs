//! Adaptive patch-wise truncation on caller-owned scheduler lanes (#1495, #1498).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Mutex;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, SvdTruncationPolicy};
use tensor4all_treetn::TruncationOptions;

use super::lanes_add::{group_patch_keys, patch_logical_key, template_site_positions};
use super::{ensure_center, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::patching::{
    checked_finite_sum, subdomain_volume, validate_adaptive_truncation_options, BudgetAllocation,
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

fn extract_lane_error<T>(
    outcome: std::result::Result<T, MapInError>,
    errors: Mutex<Vec<Option<PartitionedTreeTNError>>>,
) -> Result<T> {
    match outcome {
        Ok(results) => Ok(results),
        Err(MapInError::Callback(error)) => {
            let stored = errors
                .into_inner()
                .unwrap_or_default()
                .into_iter()
                .flatten()
                .next();
            match stored {
                Some(err) => Err(err),
                None => Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("a lane callback failed without a recorded error: {error}"),
                }),
            }
        }
        Err(error) => Err(PartitionedTreeTNError::LaneFanOut {
            message: format!("the lane executor failed: {error}"),
        }),
    }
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
    let groups = group_patch_keys(&site_positions, keys, item_sites)?;

    let truncated = match allocation {
        BudgetAllocation::Volume => truncate_adaptive_volume_on_lanes(
            lanes,
            partitioned,
            &site_positions,
            groups,
            center,
            cutoff,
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

fn truncate_adaptive_volume_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    site_positions: &SitePositions<V>,
    groups: Vec<Vec<Projector>>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Phase 1: compute per-patch volume and norm_squared on lanes.
    let indexed_groups: Vec<(usize, Vec<Projector>)> = groups.into_iter().enumerate().collect();
    let norm_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_groups.len()).map(|_| None).collect());

    let norm_outcome = map_in_lanes(lanes, indexed_groups, |(group_idx, keys), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = norm_errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            let mut group_stats: Vec<(Projector, usize, f64)> = Vec::with_capacity(keys.len());
            for projector in keys {
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    continue;
                };
                let volume = match subdomain_volume(subdomain) {
                    Ok(v) => v,
                    Err(err) => return Err(record_err(err)),
                };
                let mut data = subdomain.data().clone();
                let norm_squared = match data
                    .norm_squared_on_session(&mut session)
                    .map_err(PartitionedTreeTNError::from)
                {
                    Ok(ns) => ns,
                    Err(err) => return Err(record_err(err)),
                };
                if !norm_squared.is_finite() {
                    return Err(record_err(PartitionedTreeTNError::NonFiniteAdaptiveValue));
                }
                group_stats.push((projector, volume, norm_squared));
            }
            Ok(group_stats)
        })
    });
    let grouped_stats: Vec<Vec<(Projector, usize, f64)>> =
        extract_lane_error(norm_outcome, norm_errors)?;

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
        return Ok(
            PartitionedTreeTN::new().with_site_indices_if_none(partitioned.site_indices_opt())
        );
    }
    let total_norm_squared = checked_finite_sum(flat_stats.iter().map(|(_, _, ns)| *ns))?;
    let global_cutoff_squared = cutoff * total_norm_squared;
    if !global_cutoff_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }

    let mut work_groups: Vec<Vec<(Projector, f64)>> = Vec::with_capacity(grouped_stats.len());
    for group in grouped_stats {
        let mut retained: Vec<(Projector, f64)> = Vec::with_capacity(group.len());
        for (projector, volume, norm_squared) in group {
            let local_cutoff_squared =
                global_cutoff_squared * (volume as f64 / total_volume as f64);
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
        return Ok(
            PartitionedTreeTN::new().with_site_indices_if_none(partitioned.site_indices_opt())
        );
    }

    // Phase 2: truncate retained patches on lanes, keeping the same `item_sites` grouping.
    let indexed_work: Vec<(usize, Vec<(Projector, f64)>)> =
        work_groups.into_iter().enumerate().collect();
    let trunc_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_work.len()).map(|_| None).collect());

    let trunc_outcome = map_in_lanes(lanes, indexed_work, |(group_idx, items), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = trunc_errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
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
                if let Err(err) = patch.truncate_on_session(center, options, &mut session) {
                    return Err(record_err(err));
                }
                let patch = match patch.with_budget_squared(local_cutoff_squared) {
                    Ok(p) => p,
                    Err(err) => return Err(record_err(err)),
                };
                results.push((projector, patch));
            }
            Ok(results)
        })
    });
    let results = extract_lane_error(trunc_outcome, trunc_errors)?;

    let mut data = HashMap::with_capacity(partitioned.data.len());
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
    let indexed_groups: Vec<(usize, Vec<Projector>)> = groups.into_iter().enumerate().collect();
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_groups.len()).map(|_| None).collect());
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum()
        .with_relative();
    let options = truncation_options(policy, max_bond_dim);

    let outcome = map_in_lanes(lanes, indexed_groups, |(group_idx, keys), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            let mut results: Vec<(Projector, SubDomainTreeTN<V>)> = Vec::with_capacity(keys.len());
            for projector in keys {
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    continue;
                };
                let mut patch = subdomain.clone();
                let mut data = patch.data().clone();
                let norm_squared = match data
                    .norm_squared_on_session(&mut session)
                    .map_err(PartitionedTreeTNError::from)
                {
                    Ok(ns) => ns,
                    Err(err) => return Err(record_err(err)),
                };
                if !norm_squared.is_finite() {
                    return Err(record_err(PartitionedTreeTNError::NonFiniteAdaptiveValue));
                }
                if let Err(err) = patch.truncate_on_session(center, options, &mut session) {
                    return Err(record_err(err));
                }
                results.push((projector, patch.without_budget_squared()));
            }
            Ok(results)
        })
    });
    let results = extract_lane_error(outcome, errors)?;

    let mut data = HashMap::with_capacity(partitioned.data.len());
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
