//! Per-patch and grouped patch mapping on caller-owned scheduler lanes
//! (#1495, #1498).

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Mutex;

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::DynIndex;
use tensor4all_tensorbackend::explicit::Session;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// Distribute `items` over `lanes`, opening an explicit [`Session`] per lane
/// item and preserving the first typed [`PartitionedTreeTNError`] in input
/// item order.
fn run_in_lanes<Item, Out, F>(lanes: &mut TenferroLanes, items: Vec<Item>, f: F) -> Result<Vec<Out>>
where
    Item: Send,
    Out: Send,
    F: Fn(Item, &mut Session<'_>) -> Result<Out> + Sync,
{
    let indexed_items: Vec<(usize, Item)> = items.into_iter().enumerate().collect();
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..indexed_items.len()).map(|_| None).collect());

    let outcome = map_in_lanes(lanes, indexed_items, |(item_idx, item), lane| {
        let mut session = Session::new(lane);
        f(item, &mut session).map_err(|err| {
            let msg = err.to_string();
            if let Ok(mut slots) = errors.lock()
                && let Some(slot) = slots.get_mut(item_idx)
            {
                *slot = Some(err);
            }
            msg
        })
    });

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
    /// Apply `f` to every patch on caller-owned scheduler lanes and collect
    /// the results into a validated partition.
    ///
    /// This is the lanes counterpart of [`Self::try_map_patches`]: patches are
    /// ordered deterministically by [`Self::iter`], distributed over `lanes`
    /// with one explicit [`Session`] per lane item (with no `lanes.len() == 1`
    /// special case), and reassembled in canonical order so results are
    /// bit-identical across lane counts.
    ///
    /// The callback `f` receives each patch and the lane's explicit
    /// [`Session`], and may change the patch's tensor network, site indices,
    /// and projector provided all returned patches share one named topology,
    /// site-index placement, and scalar dtype, and have pairwise disjoint
    /// projectors. The collected patches are validated through
    /// [`Self::from_subdomains`].
    ///
    /// When [`Self::coverage`] is `Some(cov)` and `cov` remains valid on the
    /// mapped site space, `cov` is preserved and every output projector must
    /// lie inside `cov`; any output projector reaching outside `cov` returns
    /// [`PartitionedTreeTNError::OutsideCoverage`]. If `f` removes or changes
    /// a site index referenced by `cov` so `cov` cannot be transported, the
    /// result carries no coverage (`None`, meaning absent patches read as
    /// exact zeros everywhere); re-attach one with [`Self::with_coverage`].
    /// On any error, `self` is left untouched.
    ///
    /// # Arguments
    ///
    /// * `f` - Per-patch mapping callback taking a patch and the lane's
    ///   explicit [`Session`].
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns the first error raised by `f` in canonical [`Self::iter`]
    /// order, [`PartitionedTreeTNError::LaneFanOut`] when the lane executor
    /// fails, [`PartitionedTreeTNError::OutsideCoverage`] if `self.coverage()`
    /// is `Some(cov)` on a compatible site space and a returned patch's
    /// projector reaches outside `cov`, or the first validation error from
    /// [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`], or a patch
    /// validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let k = DynIndex::new_dyn(2);
    /// let a = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![k.clone(), bond.clone()], vec![1.0_f64, 2.0, 3.0, 5.0])?,
    ///         IdxTensor::from_dense(vec![bond, a], vec![1.0_f64, 0.0, 0.0, 1.0])?,
    ///     ],
    ///     vec![0usize, 1],
    /// )?;
    /// let p0 = Projector::from_pairs([(k.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(k, 1)])?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), p0.clone())?,
    ///     SubDomainTreeTN::new(tree, p1.clone())?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let opts = TruncationOptions::default().with_max_bond_dim(1);
    ///
    /// let mapped = partition.try_map_patches_on_lanes(
    ///     |patch, session| {
    ///         let mut out = patch.clone();
    ///         out.truncate_on_session(&0, opts, session)?;
    ///         Ok(out)
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(mapped.len(), 2);
    /// assert_eq!(mapped.get(&p0).ok_or("missing p0")?.data().link_dims(), vec![1]);
    /// assert_eq!(mapped.get(&p1).ok_or("missing p1")?.data().link_dims(), vec![1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patches_on_lanes<F>(&self, f: F, lanes: &mut TenferroLanes) -> Result<Self>
    where
        F: Fn(&SubDomainTreeTN<V>, &mut Session<'_>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        let patches: Vec<&SubDomainTreeTN<V>> = self.iter().map(|(_, patch)| patch).collect();
        let mapped = run_in_lanes(lanes, patches, |patch, session| f(patch, session))?;
        Self::from_subdomains(mapped)?.preserve_compatible_coverage(self.coverage())
    }

    /// Group patches that agree on the projected values of `group_by`, apply
    /// `f` once per group on caller-owned scheduler lanes, and collect all
    /// returned patches into a validated partition.
    ///
    /// This is the lanes counterpart of [`Self::try_map_patch_groups`]: for
    /// each patch in `self`, its group key is the restriction of its projector
    /// to the indices in `group_by` that it projects. Groups are ordered in
    /// deterministic ascending [`Projector`] order, and the patches within
    /// each group keep their deterministic [`Self::iter`] order, independent
    /// of insertion order. Each group forms one lane item that runs
    /// sequentially on one lane with an explicit [`Session`], with no
    /// `lanes.len() == 1` special case, so results are bit-identical across
    /// lane counts.
    ///
    /// When `group_by` is empty and `self` is non-empty, every patch falls into
    /// one group with an empty [`Projector`] in [`Self::iter`] order. When
    /// `self` is empty, `f` is not called and an empty partition is returned.
    ///
    /// For each group, `f` receives the group's shared projector, the slice of
    /// patches in that group, and the lane's explicit [`Session`], and may
    /// return any number of patches (zero to drop the group, one to merge the
    /// group, or several). Every returned patch must agree with the group's
    /// projector on every index in `group_by`; it is never silently re-keyed.
    /// All returned patches across all groups must have distinct, pairwise
    /// disjoint projectors and share one named topology, site-index placement,
    /// and scalar dtype, validated through [`Self::from_subdomains`].
    ///
    /// When [`Self::coverage`] is `Some(cov)` and `cov` remains valid on the
    /// mapped site space, `cov` is preserved and every output projector must
    /// lie inside `cov`; any output projector reaching outside `cov` returns
    /// [`PartitionedTreeTNError::OutsideCoverage`]. If `f` removes or changes
    /// a site index referenced by `cov` so `cov` cannot be transported, the
    /// result carries no coverage (`None`, meaning absent patches read as
    /// exact zeros everywhere); re-attach one with [`Self::with_coverage`].
    /// On any error, `self` is left untouched.
    ///
    /// # Arguments
    ///
    /// * `group_by` - Projected site indices whose coordinates define each
    ///   group.
    /// * `f` - Per-group callback taking the group's shared projector, the
    ///   group's patches in canonical [`Self::iter`] order, and the lane's
    ///   explicit [`Session`].
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns the first error raised by `f` in canonical group order,
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails,
    /// [`PartitionedTreeTNError::ProjectorMismatch`] if a returned patch's
    /// projector disagrees with its group's projector on any index in
    /// `group_by`, [`PartitionedTreeTNError::OverlappingProjectors`] if two
    /// returned patches have equal or overlapping projectors,
    /// [`PartitionedTreeTNError::OutsideCoverage`] if `self.coverage()` is
    /// `Some(cov)` on a compatible site space and a returned patch's projector
    /// reaches outside `cov`, or the first validation error from
    /// [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`], or a patch validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site_g = DynIndex::new_dyn(2);
    /// let site_s = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![site_g.clone(), bond.clone()], vec![1.0_f64, 2.0])?,
    ///         IdxTensor::from_dense(vec![bond, site_s.clone()], vec![3.0_f64, 4.0])?,
    ///     ],
    ///     vec![0usize, 1usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 0)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree.clone(),
    ///         Projector::from_pairs([(site_g.clone(), 0), (site_s.clone(), 1)])?,
    ///     )?,
    ///     SubDomainTreeTN::new(
    ///         tree,
    ///         Projector::from_pairs([(site_g.clone(), 1), (site_s.clone(), 0)])?,
    ///     )?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let opts = TruncationOptions::default().with_max_bond_dim(1);
    ///
    /// let merged = partition.try_map_patch_groups_on_lanes(
    ///     std::slice::from_ref(&site_g),
    ///     |group_proj, group, session| {
    ///         let mut sum = group[0].data().clone();
    ///         for patch in &group[1..] {
    ///             sum = sum
    ///                 .add(patch.data())
    ///                 .map_err(PartitionedTreeTNError::from)?;
    ///         }
    ///         let mut out = SubDomainTreeTN::new(sum, group_proj.clone())?;
    ///         out.truncate_on_session(&0, opts, session)?;
    ///         Ok(vec![out])
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(merged.len(), 2);
    /// assert!(merged.contains(&Projector::from_pairs([(site_g.clone(), 0)])?));
    /// assert!(merged.contains(&Projector::from_pairs([(site_g, 1)])?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patch_groups_on_lanes<F>(
        &self,
        group_by: &[DynIndex],
        f: F,
        lanes: &mut TenferroLanes,
    ) -> Result<Self>
    where
        F: Fn(
                &Projector,
                &[&SubDomainTreeTN<V>],
                &mut Session<'_>,
            ) -> Result<Vec<SubDomainTreeTN<V>>>
            + Sync,
    {
        let mut groups: HashMap<Projector, Vec<&SubDomainTreeTN<V>>> = HashMap::new();
        for (projector, patch) in self.iter() {
            let group_key = projector.filter_indices(group_by);
            groups.entry(group_key).or_default().push(patch);
        }

        let mut ordered_groups: Vec<(Projector, Vec<&SubDomainTreeTN<V>>)> =
            groups.into_iter().collect();
        ordered_groups.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));

        let group_results = run_in_lanes(
            lanes,
            ordered_groups,
            |(group_proj, group_patches), session| {
                let out_patches = f(&group_proj, &group_patches, session)?;
                for out_patch in &out_patches {
                    for idx in group_by {
                        if out_patch.projector().get(idx) != group_proj.get(idx) {
                            return Err(PartitionedTreeTNError::ProjectorMismatch);
                        }
                    }
                }
                Ok(out_patches)
            },
        )?;

        let mut mapped = Vec::new();
        let mut seen_projectors = HashSet::new();
        for out_patches in group_results {
            for out_patch in out_patches {
                if !seen_projectors.insert(out_patch.projector().clone()) {
                    return Err(PartitionedTreeTNError::OverlappingProjectors);
                }
                mapped.push(out_patch);
            }
        }

        Self::from_subdomains(mapped)?.preserve_compatible_coverage(self.coverage())
    }
}
