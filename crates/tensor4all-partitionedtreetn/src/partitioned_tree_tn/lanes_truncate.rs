//! Adaptive patch-wise truncation on caller-owned scheduler lanes (#1495).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Mutex;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_treetn::{TreeTN, TruncationOptions};

use super::{ensure_center, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::patching::{
    checked_finite_sum, subdomain_volume, validate_adaptive_truncation_options, BudgetAllocation,
};
use crate::projector::Projector;
use crate::SubDomainTreeTN;

type SitePositions<V> = HashMap<DynIndex, (V, usize, usize)>;
type LogicalKey<V> = Vec<(V, usize, usize)>;

/// Map every site index in `template` to its logical `(node_name, axis, dim)`
/// position, independent of `DynIndex` allocation IDs.
fn template_site_positions<V>(template: &TreeTN<IdxTensor, V>) -> SitePositions<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut names = template.node_names();
    names.sort();
    let mut positions = HashMap::new();
    for name in names {
        for (axis, index) in template
            .node_site_indices(&name)
            .unwrap_or_default()
            .into_iter()
            .enumerate()
        {
            positions.insert(index.clone(), (name.clone(), axis, index.dim));
        }
    }
    positions
}

/// Logical ordering key for a patch projector: sorted `(node_name, axis, coord)`
/// tuples in the shared template topology, independent of `DynIndex` allocation IDs.
fn patch_logical_key<V>(projector: &Projector, site_positions: &SitePositions<V>) -> LogicalKey<V>
where
    V: Clone + Ord,
{
    let mut entries: LogicalKey<V> = projector
        .iter()
        .filter_map(|(index, &coord)| {
            site_positions
                .get(index)
                .map(|(node, axis, _)| (node.clone(), *axis, coord))
        })
        .collect();
    entries.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
    entries
}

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
/// norm and truncation on each lane's explicit backend session. Patches are
/// ordered deterministically by their logical `(node_name, axis, coord)` key
/// (independent of `DynIndex` allocation IDs and insertion order), with no
/// `lanes.len() == 1` special case.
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
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partitioned` carries derived regions.
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for a negative or
/// non-finite `cutoff`, `max_bond_dim == Some(0)`, or a zero-dimension site
/// index, [`PartitionedTreeTNError::OverlappingProjectors`],
/// [`PartitionedTreeTNError::TopologyMismatch`],
/// [`PartitionedTreeTNError::SiteIndexMismatch`], or
/// [`PartitionedTreeTNError::DTypeMismatch`] when the stored partition is
/// invalid, [`PartitionedTreeTNError::InvalidCenter`] for a center absent from
/// the topology, [`PartitionedTreeTNError::VolumeOverflow`] when the total
/// patch volume overflows `usize`,
/// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a patch norm or
/// budget is non-finite, [`PartitionedTreeTNError::LaneFanOut`] when the lane
/// executor fails, or a typed TreeTN error for norm or truncation.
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
    let mut keys: Vec<Projector> = partitioned.data.keys().cloned().collect();
    keys.sort_by_key(|key| patch_logical_key(key, &site_positions));

    let truncated = match allocation {
        BudgetAllocation::Volume => truncate_adaptive_volume_on_lanes(
            lanes,
            partitioned,
            keys,
            center,
            cutoff,
            max_bond_dim,
        )?,
        BudgetAllocation::Norm => {
            truncate_adaptive_norm_on_lanes(lanes, partitioned, keys, center, cutoff, max_bond_dim)?
        }
    };
    Ok(truncated.with_canonical_coverage(coverage))
}

fn truncate_adaptive_volume_on_lanes<V>(
    lanes: &mut TenferroLanes,
    partitioned: &PartitionedTreeTN<V>,
    keys: Vec<Projector>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Phase 1: compute per-patch volume and norm_squared on lanes (LPT-ordered).
    let phase1_weights: Vec<usize> = keys
        .iter()
        .map(|proj| {
            partitioned
                .data
                .get(proj)
                .map_or(0, SubDomainTreeTN::max_bond_dim)
        })
        .collect();
    let phase1_order = super::lanes_map::lpt_order(&phase1_weights);
    let mut key_slots: Vec<Option<Projector>> = keys.into_iter().map(Some).collect();
    let indexed_keys: Vec<(usize, Projector)> = phase1_order
        .iter()
        .filter_map(|&orig_idx| key_slots[orig_idx].take().map(|p| (orig_idx, p)))
        .collect();
    let norm_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_keys.len()).map(|_| None).collect());

    let norm_outcome = map_in_lanes(lanes, indexed_keys, |(item_idx, projector), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = norm_errors.lock()
                    && let Some(slot) = slots.get_mut(item_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            let Some(subdomain) = partitioned.data.get(&projector) else {
                return Ok(None);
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
            Ok(Some((projector, volume, norm_squared)))
        })
    });
    let stats: Vec<(Projector, usize, f64)> = super::lanes_map::restore_canonical_order(
        &phase1_order,
        extract_lane_error(norm_outcome, norm_errors)?,
    )
    .into_iter()
    .flatten()
    .collect();

    // `map_in_lanes` preserves input item order, which is already sorted by
    // `patch_logical_key`, so `total_norm_squared` is independent of lane count
    // and `DynIndex` allocation IDs.
    let total_volume = stats.iter().try_fold(0usize, |total, (_, v, _)| {
        total
            .checked_add(*v)
            .ok_or(PartitionedTreeTNError::VolumeOverflow)
    })?;
    if total_volume == 0 {
        return Ok(PartitionedTreeTN::new());
    }
    let total_norm_squared = checked_finite_sum(stats.iter().map(|(_, _, ns)| *ns))?;
    let global_cutoff_squared = cutoff * total_norm_squared;
    if !global_cutoff_squared.is_finite() {
        return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
    }

    let mut work_items: Vec<(Projector, f64)> = Vec::with_capacity(stats.len());
    for (projector, volume, norm_squared) in stats {
        let local_cutoff_squared = global_cutoff_squared * (volume as f64 / total_volume as f64);
        if !local_cutoff_squared.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }
        if norm_squared <= local_cutoff_squared {
            continue;
        }
        work_items.push((projector, local_cutoff_squared));
    }

    if work_items.is_empty() {
        return Ok(PartitionedTreeTN::new());
    }

    // Phase 2: truncate retained patches on lanes (LPT-ordered).
    let phase2_weights: Vec<usize> = work_items
        .iter()
        .map(|(proj, _)| {
            partitioned
                .data
                .get(proj)
                .map_or(0, SubDomainTreeTN::max_bond_dim)
        })
        .collect();
    let phase2_order = super::lanes_map::lpt_order(&phase2_weights);
    let mut work_slots: Vec<Option<(Projector, f64)>> = work_items.into_iter().map(Some).collect();
    let indexed_work: Vec<(usize, Projector, f64)> = phase2_order
        .iter()
        .filter_map(|&orig_idx| {
            work_slots[orig_idx]
                .take()
                .map(|(p, budget)| (orig_idx, p, budget))
        })
        .collect();
    let trunc_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_work.len()).map(|_| None).collect());

    let trunc_outcome = map_in_lanes(
        lanes,
        indexed_work,
        |(item_idx, projector, local_cutoff_squared), lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
                let record_err = |err: PartitionedTreeTNError| -> String {
                    let msg = err.to_string();
                    if let Ok(mut slots) = trunc_errors.lock()
                        && let Some(slot) = slots.get_mut(item_idx)
                    {
                        *slot = Some(err);
                    }
                    msg
                };
                let Some(subdomain) = partitioned.data.get(&projector) else {
                    return Ok(None);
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
                Ok(Some((projector, patch)))
            })
        },
    );
    let results = extract_lane_error(trunc_outcome, trunc_errors)?;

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
    keys: Vec<Projector>,
    center: &V,
    cutoff: f64,
    max_bond_dim: Option<usize>,
) -> Result<PartitionedTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let weights: Vec<usize> = keys
        .iter()
        .map(|proj| {
            partitioned
                .data
                .get(proj)
                .map_or(0, SubDomainTreeTN::max_bond_dim)
        })
        .collect();
    let order = super::lanes_map::lpt_order(&weights);
    let mut key_slots: Vec<Option<Projector>> = keys.into_iter().map(Some).collect();
    let indexed_keys: Vec<(usize, Projector)> = order
        .iter()
        .filter_map(|&orig_idx| key_slots[orig_idx].take().map(|p| (orig_idx, p)))
        .collect();
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_keys.len()).map(|_| None).collect());
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum()
        .with_relative();
    let options = truncation_options(policy, max_bond_dim);

    let outcome = map_in_lanes(lanes, indexed_keys, |(item_idx, projector), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = errors.lock()
                    && let Some(slot) = slots.get_mut(item_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            let Some(subdomain) = partitioned.data.get(&projector) else {
                return Ok(None);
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
            Ok(Some((projector, patch.without_budget_squared())))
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
    })
}
