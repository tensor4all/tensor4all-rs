//! Refinement and restriction of a partition on caller-owned scheduler lanes
//! (#1495, #1521, #1575).

use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;

use super::lanes_map::run_in_lanes_lpt;
use super::{
    ensure_covered, intersect_coverages, projector_covered_by, refine_coverage, validate_coverage,
    PartitionedTreeTN,
};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::projector::index::ProjectorIndex;
use crate::projector::Projector;
use crate::subdomain_tree_tn::{validate_projector_against_data, SubDomainTreeTN};

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn project_pairs_on_lanes(
        &self,
        projectors: &[Projector],
        lanes: &mut TenferroLanes,
    ) -> Result<Vec<SubDomainTreeTN<V>>> {
        let ordered = self.ordered_patches();
        let Some(&first_patch) = ordered.first() else {
            return Ok(Vec::new());
        };
        if projectors.is_empty() {
            return Ok(Vec::new());
        }

        // `self.validate_contents()` guarantees every patch shares one site
        // space, so validating `projectors` once against `first_patch` finds
        // the exact first projector error that serial `(ordered, projectors)`
        // iteration would hit, while allowing lane dispatch to visit only
        // intersecting `(patch, projector)` pairs.
        let mut first_invalid: Option<(usize, PartitionedTreeTNError)> = None;
        if self.has_implicit_identity_patches() {
            'outer: for patch in &ordered {
                for (idx, projector) in projectors.iter().enumerate() {
                    if let Err(err) = validate_projector_against_data(patch.data(), projector) {
                        first_invalid = Some((idx, err));
                        break 'outer;
                    }
                }
            }
        } else {
            for (idx, projector) in projectors.iter().enumerate() {
                if let Err(err) = validate_projector_against_data(first_patch.data(), projector) {
                    first_invalid = Some((idx, err));
                    break;
                }
            }
        }

        let valid_len = first_invalid.as_ref().map_or(projectors.len(), |(i, _)| *i);
        let valid_refs: Vec<&Projector> = projectors[..valid_len].iter().collect();
        let proj_index = ProjectorIndex::new(&valid_refs);

        let mut pairs: Vec<(&SubDomainTreeTN<V>, &Projector)> = Vec::new();
        if let Some((_, first_err)) = first_invalid {
            for pos in proj_index.overlapping(first_patch.projector()) {
                pairs.push((first_patch, valid_refs[pos]));
            }
            if !pairs.is_empty() {
                let results = run_in_lanes_lpt(
                    lanes,
                    pairs,
                    |(patch, _)| WorkCost::of_subdomain(patch),
                    |(patch, projector), session| patch.project_on_session(projector, session),
                )?;
                for result in results {
                    let _ = result?;
                }
            }
            return Err(first_err);
        }

        for patch in ordered {
            for pos in proj_index.overlapping(patch.projector()) {
                pairs.push((patch, valid_refs[pos]));
            }
        }
        let results = run_in_lanes_lpt(
            lanes,
            pairs,
            |(patch, _)| WorkCost::of_subdomain(patch),
            |(patch, projector), session| patch.project_on_session(projector, session),
        )?;
        let mut projected_patches = Vec::with_capacity(results.len());
        for result in results {
            if let Some(projected) = result? {
                projected_patches.push(projected);
            }
        }
        Ok(projected_patches)
    }

    /// Project every patch onto the pairwise-disjoint `layout` on caller-owned
    /// scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::refine_to`]: every
    /// `(patch, projector)` pair in canonical `(self.ordered_patches(), layout)`
    /// order is projected with [`SubDomainTreeTN::project_on_session`] across
    /// `lanes`, without touching the process-global default backend, and
    /// reassembled in canonical order so results are bit-identical across lane
    /// counts and to [`Self::refine_to`].
    ///
    /// A layout projector that conflicts with every patch contributes nothing,
    /// a patch region that no layout projector covers is dropped, and an empty
    /// `layout` returns an empty partition. When `self` carries a coverage, the
    /// result carries that coverage intersected with `layout`.
    ///
    /// # Arguments
    ///
    /// * `layout` - Pairwise-disjoint target projectors.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// A new [`PartitionedTreeTN`] whose keys are the layout projectors merged
    /// with the restrictions of the patch they were projected from, leaving
    /// `self` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when any layout projector overlaps a derived region.
    /// When `self.coverage()` is `None`, disjoint derived-region records are carried
    /// unchanged; when `self.coverage()` is `Some`, narrowing coverage to `layout`
    /// drops disjoint derived-region records so later reads outside `layout` report
    /// [`PartitionedTreeTNError::OutsideCoverage`].
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] when `layout`
    /// is not pairwise disjoint (duplicate projectors included),
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`] when a layout
    /// projector fixes an index this partition's tree does not carry,
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when a layout index
    /// matches a site identity with a different dimension,
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for a
    /// coordinate beyond that index's dimension,
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, and
    /// the patch, topology, dtype, and TreeTN validation errors documented by
    /// [`Self::from_subdomain`]. The receiver is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let k1 = DynIndex::new_dyn(2);
    /// let k2 = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![k1.clone(), k2.clone()],
    ///         vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let coarse = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(k1.clone(), 0)])?,
    /// )?)?;
    /// let layout = vec![
    ///     Projector::from_pairs([(k1.clone(), 0), (k2.clone(), 0)])?,
    ///     Projector::from_pairs([(k1.clone(), 0), (k2, 1)])?,
    /// ];
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let refined = coarse.refine_to_on_lanes(&layout, &mut lanes)?;
    /// assert_eq!(refined.len(), 2);
    /// assert!(refined.contains(&layout[1]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn refine_to_on_lanes(
        &self,
        layout: &[Projector],
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        self.validate_contents()?;
        if !Projector::are_disjoint(layout) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
        for projector in layout {
            super::ensure_disjoint_from_derived(projector, self.derived_regions())?;
        }
        let patches = self.project_pairs_on_lanes(layout, lanes)?;
        let result = Self::from_disjoint_subdomains(patches)?;
        let result = result.with_canonical_coverage(refine_coverage(self.coverage(), layout));
        if self.coverage().is_none() && !self.derived_regions().is_empty() {
            Ok(result.with_canonical_derived_regions(self.derived_regions().to_vec()))
        } else {
            Ok(result)
        }
    }

    /// Restrict this partition to the region selected by `selection`, without
    /// truncation, on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::restrict`]: it preserves the
    /// exact validation order (contents, disjointness, site-space validation
    /// before coverage checks), projects every `(patch, selected)` pair with
    /// [`SubDomainTreeTN::project_on_session`] across `lanes` without touching
    /// the process-global default backend, and reassembles results in canonical
    /// order so results are bit-identical across lane counts and to
    /// [`Self::restrict`].
    ///
    /// # Arguments
    ///
    /// * `selection` - Pairwise-disjoint projectors describing the region to
    ///   keep. They may extend beyond the stored patches but must stay inside
    ///   the source coverage.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Returns
    ///
    /// A new [`PartitionedTreeTN`] containing the projected non-empty pairwise
    /// intersections, leaving `self` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when any selected projector overlaps a derived region.
    ///
    /// Returns:
    /// - [`PartitionedTreeTNError::OverlappingProjectors`] when `selection`
    ///   contains overlapping projectors or `self`'s stored layout is not
    ///   pairwise disjoint;
    /// - [`PartitionedTreeTNError::ProjectorIndexNotFound`] when a selected
    ///   projector references a site index absent from the source TreeTN site
    ///   space;
    /// - [`PartitionedTreeTNError::SiteIndexMismatch`] when a selected index
    ///   matches a site identity with a different dimension;
    /// - [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] when a
    ///   selected projector coordinate is out of range for the matched site
    ///   index;
    /// - [`PartitionedTreeTNError::OutsideCoverage`] when a selected projector
    ///   reaches outside `self.coverage()`;
    /// - [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails;
    /// - plus the patch, dtype, and topology validation errors documented by
    ///   [`Self::from_subdomain`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s0 = DynIndex::new_dyn(2);
    /// let s1 = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![s0.clone(), s1.clone()],
    ///         vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(s0.clone(), 0)])?,
    /// )?)?;
    ///
    /// let selection = [
    ///     Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 0)])?,
    ///     Projector::from_pairs([(s0.clone(), 0), (s1.clone(), 1)])?,
    /// ];
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    /// let restricted = partition.restrict_on_lanes(&selection, &mut lanes)?;
    /// assert_eq!(restricted.len(), 2);
    /// assert!(restricted.contains(&selection[0]));
    /// assert!(restricted.contains(&selection[1]));
    /// assert_eq!(restricted.coverage().map(<[_]>::len), Some(2));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn restrict_on_lanes(
        &self,
        selection: &[Projector],
        lanes: &mut TenferroLanes,
    ) -> Result<Self> {
        self.validate_contents()?;
        if !Projector::are_disjoint(selection) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
        // Validate the selection against the source site space (when known)
        // before checking coverage, matching `Self::restrict`.
        if let Some(template) = self.values().next() {
            let (sites, _) = template
                .data()
                .all_site_indices()
                .map_err(PartitionedTreeTNError::from)?;
            validate_coverage(selection, Some(&sites), std::iter::empty::<Projector>())?;
        }
        for selected in selection {
            ensure_covered(selected, self.coverage())?;
            super::ensure_disjoint_from_derived(selected, self.derived_regions())?;
        }

        let projected_patches = self.project_pairs_on_lanes(selection, lanes)?;

        let selects_all = projector_covered_by(&Projector::new(), selection);
        let coverage = if self.coverage().is_none() && selects_all {
            None
        } else {
            intersect_coverages(Some(selection), self.coverage())
        };
        let site_indices = if coverage.is_none() {
            self.site_indices_opt()
        } else {
            None
        };
        Ok(Self::from_disjoint_subdomains(projected_patches)?
            .with_canonical_coverage(coverage)
            .with_site_indices_if_none(site_indices))
    }
}
