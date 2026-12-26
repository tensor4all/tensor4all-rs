//! Fixed-layout patch-wise contraction on caller-owned scheduler lanes (#1495).

use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};

use hataori_tenferro::TenferroLanes;
use tensor4all_core::DynIndex;
use tensor4all_tensorbackend::explicit::Session;

use super::lanes_map::PatchRunner;
use super::{
    derive_contraction_coverage, ensure_covered, ensure_refinement_within, fixed_projector_indices,
    grid_len, has_overlapping_pair, nonempty_templates, prepare_contraction,
    truncation_options_from_contraction, value_grid, PartitionedContractionOptions,
    PartitionedTreeTN, ProjectorIndex, AUTOMATIC_REFINEMENT_LIMIT,
};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::{reorder_for_lpt, restore_canonical_order, WorkCost};
use crate::projector::Projector;
use crate::subdomain_tree_tn::{
    validate_group_sum_options, validate_session_contraction_options, SubDomainTreeTN,
};

/// Logical position `(node_name, side, axis, dim)` of an output site index in
/// the contraction's uncontracted site space (`side = 0` for left operand,
/// `side = 1` for right operand), independent of `DynIndex` allocation IDs.
type OutputSitePositions<V> = FxHashMap<DynIndex, (V, u8, usize, usize)>;
type LogicalKey<V> = Vec<(V, u8, usize, usize)>;
type PairList<'a, V> = Vec<(&'a SubDomainTreeTN<V>, &'a SubDomainTreeTN<V>)>;
type OutputGroup<'a, V> = (Projector, PairList<'a, V>);

/// Map every uncontracted output site index to its logical `(node_name, side,
/// axis, dim)` position across all patches of `left` and `right`.
fn output_site_positions<V>(
    left: &PartitionedTreeTN<V>,
    right: &PartitionedTreeTN<V>,
    output_sites: &[DynIndex],
) -> OutputSitePositions<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let output_set: FxHashSet<&DynIndex> = output_sites.iter().collect();
    let left_union = left.union_node_sites();
    let right_union = right.union_node_sites();
    let mut positions = FxHashMap::with_capacity_and_hasher(output_sites.len(), Default::default());
    for (name, sites) in &left_union {
        for (axis, index) in sites.iter().enumerate() {
            if output_set.contains(index) {
                positions.insert(index.clone(), (name.clone(), 0u8, axis, index.dim));
            }
        }
    }
    for (name, sites) in &right_union {
        for (axis, index) in sites.iter().enumerate() {
            if output_set.contains(index) {
                positions.insert(index.clone(), (name.clone(), 1u8, axis, index.dim));
            }
        }
    }
    positions
}

/// Validate `item_sites` against the contraction's output site space and return
/// the deduplicated `(node_name, side, axis, index)` entries in logical order.
fn resolve_output_item_sites<V>(
    site_positions: &OutputSitePositions<V>,
    item_sites: &[DynIndex],
) -> Result<Vec<(V, u8, usize, DynIndex)>>
where
    V: Clone + Ord,
{
    let mut resolved: Vec<(V, u8, usize, DynIndex)> = Vec::with_capacity(item_sites.len());
    for site in item_sites {
        let Some((node, side, axis, template_dim)) = site_positions.get(site) else {
            return Err(PartitionedTreeTNError::InvalidItemSites {
                index: site.clone(),
            });
        };
        if *template_dim != site.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
        resolved.push((node.clone(), *side, *axis, site.clone()));
    }
    resolved.sort_by(|a, b| (&a.0, a.1, a.2).cmp(&(&b.0, b.1, b.2)));
    resolved.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1 && a.2 == b.2);
    Ok(resolved)
}

/// Logical ordering key for an output projector: sorted `(node_name, side,
/// axis, coord)` tuples in the contraction's output site space, independent of
/// `DynIndex` allocation IDs.
fn output_logical_key<V>(
    projector: &Projector,
    site_positions: &OutputSitePositions<V>,
) -> LogicalKey<V>
where
    V: Clone + Ord,
{
    let mut entries: LogicalKey<V> = projector
        .iter()
        .filter_map(|(index, &coord)| {
            site_positions
                .get(index)
                .map(|(node, side, axis, _)| (node.clone(), *side, *axis, coord))
        })
        .collect();
    entries.sort_by(|a, b| (&a.0, a.1, a.2, a.3).cmp(&(&b.0, b.1, b.2, b.3)));
    entries
}

/// Group output-projector groups into deterministic lane items.
///
/// - `item_sites == None`: one lane item per output projector, sorted by its
///   logical `(node_name, side, axis, coord)` key.
/// - `item_sites == Some(sites)`: every site in `sites` must belong to the
///   output site space with matching dimension and be projected by every
///   planned output projector. Output groups sharing the projected coordinates
///   on `sites` are bundled into one lane item; items are ordered by their
///   sorted `(node_name, side, axis, coord)` tuple on `sites`, and output
///   groups within each item keep their logical key order.
fn group_output_items<'a, V>(
    site_positions: &OutputSitePositions<V>,
    mut groups: Vec<OutputGroup<'a, V>>,
    item_sites: Option<&[DynIndex]>,
) -> Result<Vec<Vec<OutputGroup<'a, V>>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    groups.sort_by_key(|(proj, _)| output_logical_key(proj, site_positions));

    let Some(sites) = item_sites else {
        return Ok(groups.into_iter().map(|group| vec![group]).collect());
    };

    let resolved = resolve_output_item_sites(site_positions, sites)?;
    let mut items: BTreeMap<LogicalKey<V>, Vec<OutputGroup<'a, V>>> = BTreeMap::new();
    for group in groups {
        let mut group_key: LogicalKey<V> = Vec::with_capacity(resolved.len());
        for (node, side, axis, site) in &resolved {
            let Some(coord) = group.0.get(site) else {
                return Err(PartitionedTreeTNError::InvalidItemSites {
                    index: site.clone(),
                });
            };
            group_key.push((node.clone(), *side, *axis, coord));
        }
        items.entry(group_key).or_default().push(group);
    }

    Ok(items.into_values().collect())
}

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Contract two partitions on caller-owned scheduler lanes using the
    /// fixed-layout decomposition of [`Self::contract`].
    ///
    /// This is the lanes counterpart of [`Self::contract`]: it performs the
    /// same validation, automatic operand refinement when needed (via
    /// explicit-session projection on `lanes`), compatible pair grouping by
    /// output projector, per-group summation in canonical pair order according
    /// to `options.group_sum`, and derived coverage propagation, while
    /// executing every tensor contraction, group sum, truncation, and
    /// refinement projection on each lane's explicit [`Session`] so no stage
    /// enters the process-global execution backend.
    ///
    /// # Grouping and deterministic order
    ///
    /// `item_sites` controls how output-projector groups are bundled into lane
    /// work items without changing the canonical order of summed contributions
    /// inside any output projector:
    ///
    /// - `None` schedules one lane item per output projector, ordered by its
    ///   logical `(node_name, side, axis, coord)` key in the contraction's
    ///   output site space.
    /// - `Some(sites)` groups output projectors that agree on the projected
    ///   coordinates of `sites` into one lane item that runs sequentially on
    ///   one lane. Every index in `sites` must belong to the uncontracted
    ///   output site space with matching dimension and be projected by every
    ///   planned output projector.
    ///
    /// Results are bit-identical across 1, 2, and 4 lanes and independent of
    /// `item_sites` grouping, `item_sites` slice order, and `DynIndex`
    /// allocation order. When multiple items fail, the first error in
    /// canonical item order is returned and later items cooperatively cancel.
    ///
    /// # Arguments
    ///
    /// * `other` - Second operand, with the same named topology.
    /// * `center` - Existing node used as the contraction and truncation center.
    /// * `options` - TreeTN contraction method, rank policy, and group-sum options.
    /// * `item_sites` - Optional subset of projected output site indices
    ///   defining one parallel lane item, or `None` for one output projector
    ///   per lane item.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// A new partition holding the contracted output patches and derived
    /// coverage.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity contraction encounters a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries derived regions.
    ///
    /// Returns the errors of [`Self::contract`] —
    /// [`PartitionedTreeTNError::Empty`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] (including dimension
    /// mismatch in `item_sites`),
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::InvalidCenter`],
    /// [`PartitionedTreeTNError::InvalidOptions`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::RefinementTooLarge`],
    /// [`PartitionedTreeTNError::GroupSumLimit`],
    /// [`PartitionedTreeTNError::OutsideCoverage`],
    /// [`PartitionedTreeTNError::FitResidualCheckFailed`] — as well as
    /// [`PartitionedTreeTNError::InvalidItemSites`] when `item_sites` names an
    /// index outside the output site space or not projected by every output
    /// group, [`PartitionedTreeTNError::LaneFanOut`] when the lane executor
    /// fails, or [`PartitionedTreeTNError::TreeTN`] for contraction, sum,
    /// truncation, or unsupported session method (such as
    /// [`ContractionMethod::Src`](tensor4all_treetn::contraction::ContractionMethod::Src))
    /// failures.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let k = DynIndex::new_dyn(2);
    /// let matrix = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(matrix.clone(), Projector::from_pairs([(x.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(matrix, Projector::from_pairs([(x.clone(), 1)])?)?,
    /// ])?;
    /// let ones = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(
    ///     TreeTN::from_tensors(vec![IdxTensor::from_dense(vec![k], vec![1.0_f64, 1.0])?], vec![0usize])?,
    /// )?)?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let contracted = rows.contract_on_lanes(
    ///     &ones,
    ///     &0,
    ///     ContractionOptions::default(),
    ///     None,
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(contracted.len(), 2);
    /// assert_eq!(contracted.to_treetn()?.to_dense()?.to_vec::<f64>()?, vec![4.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_on_lanes(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        let options = options.into();
        validate_session_contraction_options(&options.contraction)?;
        self.validate_contents()?;
        other.validate_contents()?;
        if let Some((left, right)) =
            self.refined_for_contract_on_lanes(other, center, AUTOMATIC_REFINEMENT_LIMIT, lanes)?
        {
            return left.contract_with_selection_on_lanes(
                &right, center, options, None, item_sites, lanes,
            );
        }
        self.contract_with_selection_on_lanes(other, center, options, None, item_sites, lanes)
    }

    /// Contract two partitions on caller-owned scheduler lanes, forming only
    /// the output patches whose projector is in `wanted`.
    ///
    /// This is the lanes counterpart of [`Self::contract_selected`]: pairs
    /// whose output projector is not in `wanted` are skipped before dispatch,
    /// operands are never automatically refined, and every wanted output group
    /// is contracted, summed in canonical pair order, and truncated on its
    /// lane's explicit [`Session`] without entering the process-global
    /// execution backend.
    ///
    /// See [`Self::contract_on_lanes`] for the `item_sites` grouping,
    /// determinism, canonical first-error, and cooperative cancellation
    /// contracts.
    ///
    /// # Arguments
    ///
    /// * `other` - Second operand, with the same named topology.
    /// * `center` - Existing node used as the contraction and truncation center.
    /// * `options` - TreeTN contraction method, rank policy, and group-sum options.
    /// * `wanted` - Exact output projector keys to form (duplicates ignored;
    ///   empty slice returns an empty partition with empty canonical coverage).
    /// * `item_sites` - Optional subset of projected output site indices
    ///   defining one parallel lane item, or `None` for one output projector
    ///   per lane item.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key, with coverage
    /// set to the canonicalized `wanted` projectors.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when a derived region constrains a contracted index or overlaps `wanted`.
    ///
    /// Returns the errors of [`Self::contract_on_lanes`], including
    /// [`PartitionedTreeTNError::OutsideCoverage`] when any projector in
    /// `wanted` lies outside the operands' derived output coverage and
    /// [`PartitionedTreeTNError::InvalidItemSites`] even when `wanted` is
    /// empty, and [`PartitionedTreeTNError::FitResidualCheckFailed`] when the
    /// Fit of a pair fails its residual check.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let k = DynIndex::new_dyn(2);
    /// let matrix = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(matrix.clone(), Projector::from_pairs([(x.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(matrix, Projector::from_pairs([(x.clone(), 1)])?)?,
    /// ])?;
    /// let ones = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(
    ///     TreeTN::from_tensors(vec![IdxTensor::from_dense(vec![k], vec![1.0_f64, 1.0])?], vec![0usize])?,
    /// )?)?;
    /// let row1 = Projector::from_pairs([(x, 1)])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let selected = rows.contract_selected_on_lanes(
    ///     &ones,
    ///     &0,
    ///     ContractionOptions::default(),
    ///     &[row1.clone()],
    ///     None,
    ///     &mut lanes,
    /// )?;
    /// assert_eq!(selected.len(), 1);
    /// let patch = selected.get(&row1).ok_or("missing row 1")?;
    /// assert_eq!(patch.data().to_dense()?.to_vec::<f64>()?, vec![0.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_selected_on_lanes(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection_on_lanes(
            other,
            center,
            options.into(),
            Some(&wanted),
            item_sites,
            lanes,
        )
    }

    /// Contract only the requested output projector keys, one output after
    /// another on the caller's `session`.
    ///
    /// This is the session counterpart of [`Self::contract_selected_on_lanes`],
    /// for a caller that already holds a [`Session`] (for example inside a
    /// lane item) and must not enter the process-global backend. It plans the
    /// same pairs, sums contributions in the same order and returns the same
    /// patches as [`Self::contract_selected_on_lanes`], bit for bit.
    ///
    /// # Arguments
    ///
    /// * `other` - Right operand partition.
    /// * `center` - Node of the shared topology each output patch is
    ///   canonicalized towards.
    /// * `options` - Pairwise contraction and group-sum options.
    /// * `wanted` - Exact output projector keys to form (duplicates ignored;
    ///   empty slice returns an empty partition with empty canonical coverage).
    /// * `session` - Explicit session every output runs on.
    ///
    /// # Returns
    ///
    /// A new partition holding at most one patch per wanted key, with coverage
    /// set to the canonicalized `wanted` projectors.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::contract_selected_on_lanes`], including
    /// [`PartitionedTreeTNError::FitResidualCheckFailed`], except
    /// [`PartitionedTreeTNError::InvalidItemSites`] and
    /// [`PartitionedTreeTNError::LaneFanOut`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let x = DynIndex::new_dyn(2);
    /// let k = DynIndex::new_dyn(2);
    /// let matrix = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![x.clone(), k.clone()], vec![1.0_f64, 2.0, 3.0, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let rows = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(matrix.clone(), Projector::from_pairs([(x.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(matrix, Projector::from_pairs([(x.clone(), 1)])?)?,
    /// ])?;
    /// let ones = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(
    ///     TreeTN::from_tensors(vec![IdxTensor::from_dense(vec![k], vec![1.0_f64, 1.0])?], vec![0usize])?,
    /// )?)?;
    /// let row1 = Projector::from_pairs([(x, 1)])?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    ///
    /// let selected = rows.contract_selected_on_session(
    ///     &ones,
    ///     &0,
    ///     ContractionOptions::default(),
    ///     &[row1.clone()],
    ///     &mut session,
    /// )?;
    /// assert_eq!(selected.len(), 1);
    /// let patch = selected.get(&row1).ok_or("missing row 1")?;
    /// // Row 1 of the column-major matrix is (2, 4); summed over `k` it gives 6.
    /// assert_eq!(patch.data().to_dense()?.to_vec::<f64>()?, vec![0.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract_selected_on_session(
        &self,
        other: &Self,
        center: &V,
        options: impl Into<PartitionedContractionOptions>,
        wanted: &[Projector],
        session: &mut Session<'_>,
    ) -> Result<Self> {
        let wanted: FxHashSet<Projector> = wanted.iter().cloned().collect();
        self.contract_with_selection_with(
            other,
            center,
            options.into(),
            Some(&wanted),
            None,
            None,
            &mut PatchRunner::Session(session),
        )
    }

    /// Explicit-session counterpart of [`Self::refined_for_contract`]: detects
    /// overlapping non-identical pair output projectors from metadata alone,
    /// then refines both operands on `lanes` via `project_on_session` so no
    /// refinement projection enters the process-global backend.
    fn refined_for_contract_on_lanes(
        &self,
        other: &Self,
        center: &V,
        limit: usize,
        lanes: &mut TenferroLanes,
    ) -> Result<Option<(Self, Self)>> {
        let Some((left_template, right_template, output_sites)) =
            prepare_contraction(self, other, center)?
        else {
            return Ok(None);
        };

        let rights: Vec<&SubDomainTreeTN<V>> = other.data.values().collect();
        let right_projectors: Vec<&Projector> =
            rights.iter().map(|right| right.projector()).collect();
        let right_index = ProjectorIndex::new(&right_projectors);
        let mut outputs: Vec<Projector> = Vec::new();
        let any_implicit =
            self.has_implicit_identity_patches() || other.has_implicit_identity_patches();
        for left in self.data.values() {
            for position in right_index.overlapping(left.projector()) {
                let Some(merged) = left.projector().intersection(right_projectors[position]) else {
                    continue;
                };
                if any_implicit {
                    let pair_out = crate::subdomain_tree_tn::contraction_output_site_indices(
                        left.data(),
                        rights[position].data(),
                    )?;
                    outputs.push(merged.filter_indices(&pair_out));
                } else {
                    outputs.push(merged.filter_indices(&output_sites));
                }
            }
        }
        let output_references: Vec<&Projector> = outputs.iter().collect();
        if !has_overlapping_pair(&output_references, true) {
            return Ok(None);
        }

        let fixed = fixed_projector_indices(&outputs);
        let left_sites: Vec<DynIndex> = if any_implicit {
            self.union_node_sites().into_values().flatten().collect()
        } else {
            left_template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?
                .0
        };
        let right_sites: Vec<DynIndex> = if any_implicit {
            other.union_node_sites().into_values().flatten().collect()
        } else {
            right_template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?
                .0
        };
        let on = |sites: &[DynIndex]| -> Vec<DynIndex> {
            fixed
                .iter()
                .filter(|index| sites.contains(index))
                .cloned()
                .collect()
        };
        let left_fixed = on(&left_sites);
        let right_fixed = on(&right_sites);
        ensure_refinement_within(grid_len(&left_fixed).max(grid_len(&right_fixed)), limit)?;
        let left_refined = self.refine_to_on_lanes(&value_grid(&left_fixed), lanes)?;
        let right_refined = other.refine_to_on_lanes(&value_grid(&right_fixed), lanes)?;
        Ok(Some((left_refined, right_refined)))
    }

    fn contract_with_selection_on_lanes(
        &self,
        other: &Self,
        center: &V,
        options: PartitionedContractionOptions,
        wanted: Option<&FxHashSet<Projector>>,
        item_sites: Option<&[DynIndex]>,
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        self.contract_with_selection_with(
            other,
            center,
            options,
            wanted,
            None,
            item_sites,
            &mut PatchRunner::Lanes(lanes),
        )
    }

    /// `initial`, when given, warm-starts the Fit of each wanted output formed
    /// by one pair (see [`Self::contract_selected_from_initial_on_session`]).
    #[allow(clippy::too_many_arguments)] // `initial` and the runner select the two entry families.
    pub(super) fn contract_with_selection_with(
        &self,
        other: &Self,
        center: &V,
        options: PartitionedContractionOptions,
        wanted: Option<&FxHashSet<Projector>>,
        initial: Option<&Self>,
        item_sites: Option<&[DynIndex]>,
        runner: &mut PatchRunner<'_, '_>,
    ) -> Result<Self> {
        let group_sum = options.resolved_group_sum();
        let group_sum_limit_bytes = options.group_sum_limit_bytes;
        let options = options.contraction;
        validate_session_contraction_options(&options)?;
        if initial.is_some() {
            super::warm_start::ensure_fit_method(&options)?;
        }
        validate_group_sum_options(group_sum, &options)?;
        self.validate_contents()?;
        other.validate_contents()?;
        nonempty_templates(self, other)?;
        let Some((_, _, output_sites)) = prepare_contraction(self, other, center)? else {
            return Err(PartitionedTreeTNError::Empty);
        };
        let derived_coverage =
            derive_contraction_coverage(self.coverage(), other.coverage(), &output_sites)?;
        let result_coverage = if let Some(wanted_set) = wanted {
            let mut canonical_wanted: Vec<Projector> = wanted_set.iter().cloned().collect();
            canonical_wanted.sort_by(Projector::canonical_cmp);
            for projector in &canonical_wanted {
                ensure_covered(projector, derived_coverage.as_deref())?;
            }
            super::ensure_contraction_derived_allowed(
                self.derived_regions(),
                other.derived_regions(),
                &output_sites,
                Some(&canonical_wanted),
            )?;
            Some(canonical_wanted)
        } else {
            super::ensure_contraction_derived_allowed(
                self.derived_regions(),
                other.derived_regions(),
                &output_sites,
                None,
            )?;
            derived_coverage
        };

        let site_positions = output_site_positions(self, other, &output_sites);
        if let Some(sites) = item_sites {
            // Validate item_sites against the output site space up front so
            // invalid or contracted sites are rejected even when `wanted` is
            // empty or matches no pairs.
            let _ = resolve_output_item_sites(&site_positions, sites)?;
        }

        // Plan compatible pairs in exact canonical left-then-right order and
        // group them by output projector without changing pair order inside any
        // output projector group.
        let mut groups: Vec<OutputGroup<'_, V>> = Vec::new();
        let mut positions: FxHashMap<Projector, usize> = FxHashMap::default();
        self.for_each_planned_pair(other, center, wanted, |(left, right, output)| {
            match positions.get(&output) {
                Some(&position) => groups[position].1.push((left, right)),
                None => {
                    positions.insert(output.clone(), groups.len());
                    groups.push((output, vec![(left, right)]));
                }
            }
            Ok(())
        })?;

        let items = group_output_items(&site_positions, groups, item_sites)?;
        let indexed_items: Vec<(usize, Vec<OutputGroup<'_, V>>)> =
            items.into_iter().enumerate().collect();
        let (dispatch_items, dispatch_order) =
            reorder_for_lpt(runner.lane_count(), indexed_items, |(_, output_groups)| {
                output_groups
                    .iter()
                    .fold(WorkCost::ZERO, |acc, (_, pairs)| {
                        pairs.iter().fold(acc, |acc, (left, right)| {
                            acc.add(WorkCost::of_subdomain(left))
                                .add(WorkCost::of_subdomain(right))
                        })
                    })
            });
        let duplicate_options = truncation_options_from_contraction(&options);
        let first_error_idx = AtomicUsize::new(usize::MAX);
        #[cfg(test)]
        let contracted_pairs = AtomicUsize::new(0);

        let outcome = runner.map_items(
            dispatch_items,
            |(item_idx, output_groups), session| -> Option<Result<Vec<SubDomainTreeTN<V>>>> {
                {
                    if item_idx > first_error_idx.load(Ordering::Acquire) {
                        return None;
                    }
                    let mut item_subdomains = Vec::with_capacity(output_groups.len());

                    let run_item = || -> Result<Option<Vec<SubDomainTreeTN<V>>>> {
                        for (expected_output, pairs) in output_groups {
                            if item_idx > first_error_idx.load(Ordering::Acquire) {
                                return Ok(None);
                            }
                            let seed = super::warm_start::warm_start_seed(
                                initial,
                                &expected_output,
                                pairs.len(),
                            );
                            let mut contributions = Vec::with_capacity(pairs.len());
                            for (left, right) in pairs {
                                if item_idx > first_error_idx.load(Ordering::Acquire) {
                                    return Ok(None);
                                }
                                #[cfg(test)]
                                contracted_pairs.fetch_add(1, Ordering::Relaxed);
                                let Some(contribution) = left
                                    .contract_partition_pair_on_session(
                                        right,
                                        center,
                                        options.clone(),
                                        seed,
                                        session,
                                    )
                                    .map_err(|error| error.naming_output(&expected_output))?
                                else {
                                    continue;
                                };
                                debug_assert_eq!(
                                    contribution.projector(),
                                    &expected_output,
                                    "predicted output projector differs from the contracted pair's"
                                );
                                contributions.push((left, right, contribution));
                            }
                            if contributions.is_empty() {
                                continue;
                            }
                            if contributions.len() == 1 {
                                if let Some((left, right, mut single)) = contributions.pop() {
                                    if left.max_bond_dim() == 1 || right.max_bond_dim() == 1 {
                                        if left.has_implicit_identity_nodes()
                                            || right.has_implicit_identity_nodes()
                                        {
                                            crate::subdomain_tree_tn::implicit_identity::truncate_single_unit_bond_implicit_identity(
                                                &mut single,
                                                left,
                                                right,
                                                center,
                                                &options,
                                                Some(&mut *session),
                                            )?;
                                        } else if options
                                            .max_bond_dim
                                            .is_some_and(|cap| single.max_bond_dim() > cap)
                                        {
                                            single.truncate_on_session(
                                                center,
                                                duplicate_options,
                                                session,
                                            )?;
                                        }
                                    }
                                    item_subdomains.push(single);
                                }
                                continue;
                            }
                            let terms: Vec<_> = contributions.iter().map(|(_, _, s)| s).collect();
                            SubDomainTreeTN::ensure_group_sum_within(
                                &terms,
                                group_sum,
                                &options,
                                group_sum_limit_bytes,
                                "contract",
                            )?;
                            let combined = SubDomainTreeTN::sum_group_checked_on_session(
                                &terms,
                                center,
                                group_sum,
                                &options,
                                session,
                            )?;
                            item_subdomains.push(combined);
                        }
                        Ok(Some(item_subdomains))
                    };

                    match run_item() {
                        Ok(Some(subdomains)) => Some(Ok(subdomains)),
                        Ok(None) => None,
                        Err(err) => {
                            first_error_idx.fetch_min(item_idx, Ordering::AcqRel);
                            Some(Err(err))
                        }
                    }
                }
            },
        )?;
        // The items run on lane threads; the count belongs to the calling thread.
        #[cfg(test)]
        super::CONTRACTED_PAIRS
            .with(|count| count.set(count.get() + contracted_pairs.into_inner()));
        let per_item = restore_canonical_order(dispatch_order, outcome)?;

        let mut subdomains = Vec::new();
        for (item_idx, slot) in per_item.into_iter().enumerate() {
            let Some(result) = slot else {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!(
                        "contraction item {item_idx} was skipped without an earlier recorded error"
                    ),
                });
            };
            subdomains.extend(result?);
        }

        let result = PartitionedTreeTN::from_subdomains(subdomains)?;
        Ok(result.with_canonical_coverage(result_coverage))
    }
}
