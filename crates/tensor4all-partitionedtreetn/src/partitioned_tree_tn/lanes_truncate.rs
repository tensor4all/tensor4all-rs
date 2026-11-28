//! Adaptive patch-wise truncation on caller-owned scheduler lanes (#1495, #1498).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Mutex;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
use tensor4all_treetn::{TreeTN, TruncationOptions};

use super::{ensure_center, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::patching::BudgetAllocation;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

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

/// Validate `item_sites` against the shared template site space and return the
/// deduplicated `(node_name, axis, index)` entries in logical `(node_name, axis)`
/// order.
fn resolve_item_sites<V>(
    site_positions: &SitePositions<V>,
    item_sites: &[DynIndex],
) -> Result<Vec<(V, usize, DynIndex)>>
where
    V: Clone + Ord,
{
    let mut resolved: Vec<(V, usize, DynIndex)> = Vec::with_capacity(item_sites.len());
    for site in item_sites {
        let Some((node, axis, template_dim)) = site_positions.get(site) else {
            return Err(PartitionedTreeTNError::InvalidItemSites {
                index: site.clone(),
            });
        };
        if *template_dim != site.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
        resolved.push((node.clone(), *axis, site.clone()));
    }
    resolved.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    resolved.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    Ok(resolved)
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

/// Group patch keys into deterministic lane items using logical
/// `(node_name, axis, coord)` keys from `template`.
fn group_patch_keys<V>(
    site_positions: &SitePositions<V>,
    mut keys: Vec<Projector>,
    item_sites: Option<&[DynIndex]>,
) -> Result<Vec<Vec<Projector>>>
where
    V: Clone + Ord,
{
    keys.sort_by_key(|key| patch_logical_key(key, site_positions));

    let Some(sites) = item_sites else {
        return Ok(keys.into_iter().map(|key| vec![key]).collect());
    };

    let resolved = resolve_item_sites(site_positions, sites)?;

    let mut groups: BTreeMap<LogicalKey<V>, Vec<Projector>> = BTreeMap::new();
    for key in keys {
        let mut group_key: LogicalKey<V> = Vec::with_capacity(resolved.len());
        for (node, axis, site) in &resolved {
            let Some(coord) = key.get(site) else {
                return Err(PartitionedTreeTNError::InvalidItemSites {
                    index: site.clone(),
                });
            };
            group_key.push((node.clone(), *axis, coord));
        }
        groups.entry(group_key).or_default().push(key);
    }

    Ok(groups.into_values().collect())
}

fn validate_adaptive_options(cutoff: f64, max_bond_dim: Option<usize>) -> Result<()> {
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "cutoff must be finite and non-negative",
        });
    }
    if max_bond_dim == Some(0) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "max_bond_dim must be at least 1",
        });
    }
    Ok(())
}

fn subdomain_volume<V>(subdomain: &SubDomainTreeTN<V>) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    subdomain
        .all_indices()
        .into_iter()
        .try_fold(1usize, |product, index| {
            if index.dim == 0 {
                return Err(PartitionedTreeTNError::InvalidOptions {
                    operation: "patching",
                    reason: "TreeTN site indices must have positive dimensions",
                });
            }
            let factor = if subdomain.projector().is_projected_at(&index) {
                1
            } else {
                index.dim
            };
            product
                .checked_mul(factor)
                .ok_or(PartitionedTreeTNError::VolumeOverflow)
        })
}

fn checked_finite_sum(values: impl IntoIterator<Item = f64>) -> Result<f64> {
    values.into_iter().try_fold(0.0, |sum, value| {
        if !value.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }
        let next = sum + value;
        if next.is_finite() {
            Ok(next)
        } else {
            Err(PartitionedTreeTNError::NonFiniteAdaptiveValue)
        }
    })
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

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Truncate every patch adaptively on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`crate::truncate_adaptive`]: it
    /// preserves the same [`BudgetAllocation`] rules (`Volume` or `Norm`),
    /// bond-dimension cap, coverage, and per-patch budget metadata, while
    /// executing every patch norm and truncation on each lane's explicit
    /// backend session. Every lane runs its assigned item's patches
    /// sequentially through the same code path, with no `lanes.len() == 1`
    /// special case.
    ///
    /// See [`Self::add_on_lanes`] for the `item_sites` grouping and
    /// deterministic ordering contract.
    ///
    /// # Arguments
    ///
    /// * `center` - Node of the shared topology that each truncated patch's
    ///   TreeTN is canonicalized towards.
    /// * `cutoff` - Non-negative finite squared discarded-weight cutoff.
    /// * `allocation` - [`BudgetAllocation::Volume`] for volume-proportional
    ///   absolute squared-tail budgets (dropping negligible patches), or
    ///   [`BudgetAllocation::Norm`] for per-patch relative squared-tail
    ///   cutoffs (retaining every patch).
    /// * `max_bond_dim` - Optional positive upper bound on every internal bond
    ///   dimension.
    /// * `item_sites` - Optional subset of projected sites carried by every
    ///   patch that defines one parallel item, or `None` for one patch per
    ///   item.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] for a negative or
    /// non-finite `cutoff`, `max_bond_dim == Some(0)`, or a zero-dimension site
    /// index, [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] (including when an
    /// `item_sites` index has a dimension different from the partition's site
    /// space), or [`PartitionedTreeTNError::DTypeMismatch`] when the stored
    /// partition is invalid, [`PartitionedTreeTNError::InvalidCenter`] for a
    /// center absent from the topology,
    /// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` names a
    /// site outside the layout or not projected by every patch,
    /// [`PartitionedTreeTNError::VolumeOverflow`] when the total patch volume
    /// overflows `usize`, [`PartitionedTreeTNError::NonFiniteAdaptiveValue`]
    /// when a patch norm or budget is non-finite,
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or
    /// a typed TreeTN error for norm or truncation.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     BudgetAllocation, PartitionedTreeTN, Projector, SubDomainTreeTN,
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
    /// let dropped = partition.truncate_adaptive_on_lanes(
    ///     &0,
    ///     0.1,
    ///     BudgetAllocation::Volume,
    ///     Some(2),
    ///     None,
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(dropped.len(), 1);
    /// assert!(dropped.contains(&Projector::from_pairs([(site.clone(), 0)])?));
    ///
    /// let kept = partition.truncate_adaptive_on_lanes(
    ///     &0,
    ///     0.1,
    ///     BudgetAllocation::Norm,
    ///     Some(2),
    ///     Some(vec![site]),
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(kept.len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate_adaptive_on_lanes(
        &self,
        center: &V,
        cutoff: f64,
        allocation: BudgetAllocation,
        max_bond_dim: Option<usize>,
        item_sites: Option<Vec<DynIndex>>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        validate_adaptive_options(cutoff, max_bond_dim)?;
        self.validate_contents()?;
        let coverage = self.coverage().map(|cov| cov.to_vec());
        if self.is_empty() {
            if let Some(sites) = item_sites.as_deref()
                && let Some(first) = sites.first()
            {
                return Err(PartitionedTreeTNError::InvalidItemSites {
                    index: first.clone(),
                });
            }
            return Ok(PartitionedTreeTN::new().with_canonical_coverage(coverage));
        }

        let template = self.values().next().ok_or(PartitionedTreeTNError::Empty)?;
        ensure_center(template.data(), center)?;

        let site_positions = template_site_positions(template.data());
        let keys: Vec<Projector> = self.data.keys().cloned().collect();
        let groups = group_patch_keys(&site_positions, keys, item_sites.as_deref())?;

        let truncated = match allocation {
            BudgetAllocation::Volume => self.truncate_adaptive_volume_on_lanes(
                &site_positions,
                groups,
                center,
                cutoff,
                max_bond_dim,
                lanes,
            )?,
            BudgetAllocation::Norm => {
                self.truncate_adaptive_norm_on_lanes(groups, center, cutoff, max_bond_dim, lanes)?
            }
        };
        Ok(truncated.with_canonical_coverage(coverage))
    }

    fn truncate_adaptive_volume_on_lanes(
        &self,
        site_positions: &SitePositions<V>,
        groups: Vec<Vec<Projector>>,
        center: &V,
        cutoff: f64,
        max_bond_dim: Option<usize>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        // Phase 1: compute per-patch volume and norm_squared on lanes.
        let indexed_groups: Vec<(usize, Vec<Projector>)> = groups.into_iter().enumerate().collect();
        let norm_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
            Mutex::new((0..indexed_groups.len()).map(|_| None).collect());

        let norm_outcome = map_in_lanes(lanes, indexed_groups, |(group_idx, keys), lane| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let mut group_stats: Vec<(Projector, usize, f64)> = Vec::with_capacity(keys.len());
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = norm_errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            for projector in keys {
                let Some(subdomain) = self.data.get(&projector) else {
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
        });
        let grouped_stats = extract_lane_error(norm_outcome, norm_errors)?;

        // Sum volume and norm_squared in logical patch order so the global
        // budget is bit-for-bit independent of lane count and item_sites.
        let mut flat_stats: Vec<(&Projector, usize, f64)> = grouped_stats
            .iter()
            .flat_map(|g| g.iter().map(|(p, v, ns)| (p, *v, *ns)))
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
        let global_cutoff_squared = cutoff * total_norm_squared;
        if !global_cutoff_squared.is_finite() {
            return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
        }

        // Assign per-patch local budgets and filter out negligible patches.
        let mut work_groups: Vec<Vec<(Projector, f64)>> = Vec::with_capacity(grouped_stats.len());
        for group in grouped_stats {
            let mut work_items: Vec<(Projector, f64)> = Vec::with_capacity(group.len());
            for (projector, volume, norm_squared) in group {
                let local_cutoff_squared =
                    global_cutoff_squared * (volume as f64 / total_volume as f64);
                if !local_cutoff_squared.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                if norm_squared <= local_cutoff_squared {
                    continue;
                }
                work_items.push((projector, local_cutoff_squared));
            }
            if !work_items.is_empty() {
                work_groups.push(work_items);
            }
        }

        if work_groups.is_empty() {
            return Ok(PartitionedTreeTN::new());
        }

        // Phase 2: truncate retained patches on lanes.
        let indexed_work: Vec<(usize, Vec<(Projector, f64)>)> =
            work_groups.into_iter().enumerate().collect();
        let trunc_errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
            Mutex::new((0..indexed_work.len()).map(|_| None).collect());

        let trunc_outcome = map_in_lanes(lanes, indexed_work, |(group_idx, items), lane| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let mut results: Vec<(Projector, SubDomainTreeTN<V>)> = Vec::with_capacity(items.len());
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = trunc_errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            for (projector, local_cutoff_squared) in items {
                let Some(subdomain) = self.data.get(&projector) else {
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
        });
        let group_results = extract_lane_error(trunc_outcome, trunc_errors)?;

        let mut data = HashMap::with_capacity(self.data.len());
        for group in group_results {
            for (projector, patch) in group {
                data.insert(projector, patch);
            }
        }
        Ok(Self {
            data,
            coverage: None,
        })
    }

    fn truncate_adaptive_norm_on_lanes(
        &self,
        groups: Vec<Vec<Projector>>,
        center: &V,
        cutoff: f64,
        max_bond_dim: Option<usize>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        let indexed_groups: Vec<(usize, Vec<Projector>)> = groups.into_iter().enumerate().collect();
        let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
            Mutex::new((0..indexed_groups.len()).map(|_| None).collect());
        let policy = SvdTruncationPolicy::new(cutoff)
            .with_squared_values()
            .with_discarded_tail_sum()
            .with_relative();
        let options = truncation_options(policy, max_bond_dim);

        let outcome = map_in_lanes(lanes, indexed_groups, |(group_idx, keys), lane| {
            let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
            let mut results: Vec<(Projector, SubDomainTreeTN<V>)> = Vec::with_capacity(keys.len());
            let record_err = |err: PartitionedTreeTNError| -> String {
                let msg = err.to_string();
                if let Ok(mut slots) = errors.lock()
                    && let Some(slot) = slots.get_mut(group_idx)
                {
                    *slot = Some(err);
                }
                msg
            };
            for projector in keys {
                let Some(subdomain) = self.data.get(&projector) else {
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
        });
        let group_results = extract_lane_error(outcome, errors)?;

        let mut data = HashMap::with_capacity(self.data.len());
        for group in group_results {
            for (projector, patch) in group {
                data.insert(projector, patch);
            }
        }
        Ok(Self {
            data,
            coverage: None,
        })
    }
}
