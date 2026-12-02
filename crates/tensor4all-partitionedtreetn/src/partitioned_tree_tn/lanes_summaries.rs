//! Per-patch norms, global norms, and patch distances on caller-owned
//! scheduler lanes (#1575, #1495).

use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::AnyScalar;
use tensor4all_treetn::{SumEngine, TreeTN};

use super::lanes_map::run_in_lanes;
use super::{ensure_covered, ensure_no_derived_regions, PartitionedTreeTN};
use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::Projector;
use crate::subdomain_tree_tn::{ensure_same_dtype, ensure_same_tree_structure, SubDomainTreeTN};

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Compute the squared Frobenius norm of all eager patches on caller-owned
    /// scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::norm_squared`]: each patch's
    /// squared norm is evaluated on a lane's explicit `Session` via
    /// [`TreeTN::norm_squared_on_session`], and the per-patch squared norms are
    /// summed in canonical [`Self::iter`] order so the result is bit-identical
    /// across lane counts and matches [`Self::norm_squared`].
    ///
    /// An empty partition returns `0.0`. The square of a norm above about
    /// `1.3e154` overflows; use [`Self::norm_on_lanes`] for the norm itself.
    ///
    /// # Arguments
    ///
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::OutsideCoverage`] when the partition
    /// has a partial coverage that does not cover the whole domain,
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] when stored partition metadata
    /// is inconsistent, [`PartitionedTreeTNError::LaneFanOut`] when the lane
    /// executor fails, or the first [`PartitionedTreeTNError::TreeTN`] error in
    /// canonical [`Self::iter`] order when a patch norm cannot be evaluated.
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
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site, 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let norm_sq = partition.norm_squared_on_lanes(&mut lanes)?;
    /// assert_eq!(norm_sq.to_bits(), partition.norm_squared()?.to_bits());
    /// assert!((norm_sq - 25.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn norm_squared_on_lanes(&self, lanes: &mut TenferroLanes) -> Result<f64> {
        self.validate_contents()?;
        self.ensure_no_implicit_identity("norm_squared_on_lanes")?;
        ensure_covered(&Projector::new(), self.coverage())?;
        ensure_no_derived_regions(self.derived_regions())?;
        let patches = self.ordered_patches();
        let squared_norms = run_in_lanes(lanes, patches, |patch, session| {
            let mut data = patch.data().clone();
            data.norm_squared_on_session(session)
                .map_err(PartitionedTreeTNError::from)
        })?;
        squared_norms
            .into_iter()
            .try_fold(0.0_f64, |sum, sq| Ok(sum + sq?))
    }

    /// Compute the Frobenius norm of all eager patches on caller-owned
    /// scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::norm`]: each patch's norm is
    /// evaluated on a lane's explicit `Session` via
    /// [`TreeTN::norm_on_session`], and the per-patch norms are accumulated
    /// with `f64::hypot` in canonical [`Self::iter`] order so the result is
    /// bit-identical across lane counts and matches [`Self::norm`], preserving
    /// representable norms even when their squares overflow or underflow.
    ///
    /// An empty partition returns `0.0`.
    ///
    /// # Arguments
    ///
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions.
    ///
    /// Returns the concrete validation and lane errors documented by
    /// [`Self::norm_squared_on_lanes`], including
    /// [`PartitionedTreeTNError::OutsideCoverage`],
    /// [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::LaneFanOut`], and the first
    /// [`PartitionedTreeTNError::TreeTN`] error in canonical [`Self::iter`]
    /// order.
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
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site, 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let norm = partition.norm_on_lanes(&mut lanes)?;
    /// assert_eq!(norm.to_bits(), partition.norm()?.to_bits());
    /// assert!((norm - 5.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn norm_on_lanes(&self, lanes: &mut TenferroLanes) -> Result<f64> {
        self.validate_contents()?;
        self.ensure_no_implicit_identity("norm_on_lanes")?;
        ensure_covered(&Projector::new(), self.coverage())?;
        ensure_no_derived_regions(self.derived_regions())?;
        let patches = self.ordered_patches();
        let norms = run_in_lanes(lanes, patches, |patch, session| {
            let mut data = patch.data().clone();
            data.norm_on_session(session)
                .map_err(PartitionedTreeTNError::from)
        })?;
        norms
            .into_iter()
            .try_fold(0.0_f64, |acc, norm| Ok(acc.hypot(norm?)))
    }

    /// Compute the Frobenius norm of each patch in canonical [`Self::iter`]
    /// order on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::patch_norms`]: each patch's
    /// norm `‖A_p‖` is evaluated on a lane's explicit `Session` via
    /// [`TreeTN::norm_on_session`] and collected in canonical [`Self::iter`]
    /// order so the output is bit-identical across lane counts and matches
    /// [`Self::patch_norms`]. An empty partition returns an empty vector.
    ///
    /// # Arguments
    ///
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when the partition carries derived regions.
    ///
    /// Returns the validation errors documented by [`Self::norm_squared`],
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or
    /// the first [`PartitionedTreeTNError::TreeTN`] error in canonical
    /// [`Self::iter`] order when a patch norm cannot be evaluated.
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
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let p0 = Projector::from_pairs([(site.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(site, 1)])?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), p1.clone())?,
    ///     SubDomainTreeTN::new(tree, p0.clone())?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let norms = partition.patch_norms_on_lanes(&mut lanes)?;
    /// assert_eq!(norms.len(), 2);
    /// assert_eq!(norms[0].0, p0);
    /// assert!((norms[0].1 - 3.0).abs() < 1.0e-12);
    /// assert_eq!(norms[1].0, p1);
    /// assert!((norms[1].1 - 4.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn patch_norms_on_lanes(&self, lanes: &mut TenferroLanes) -> Result<Vec<(Projector, f64)>> {
        self.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        self.ensure_no_implicit_identity("patch_norms_on_lanes")?;
        let items: Vec<(&Projector, &SubDomainTreeTN<V>)> = self.iter().collect();
        let results = run_in_lanes(lanes, items, |(projector, patch), session| {
            let mut data = patch.data().clone();
            let norm = data.norm_on_session(session)?;
            Ok((projector.clone(), norm))
        })?;
        results.into_iter().collect()
    }

    /// Compute the Frobenius distance `‖A_p - B_p‖` between matching patches
    /// of `self` and `other` in canonical [`Self::iter`] order on caller-owned
    /// scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::patch_distances`]: layout
    /// equality, tree structure, and scalar dtype are validated in canonical
    /// [`Self::iter`] order with the same earliest-key
    /// [`PartitionedTreeTNError::LayoutMismatch`] rule as
    /// [`Self::patch_distances`], and each patch difference is formed and
    /// measured on a lane's explicit `Session` via
    /// [`TreeTN::scale_on_session`], [`TreeTN::exact_sum_on_session`], and
    /// [`TreeTN::norm_on_session`]. Results and first-error ordering are
    /// bit-identical across lane counts and match [`Self::patch_distances`].
    ///
    /// # Arguments
    ///
    /// * `other` - Second partition with the same set of [`Projector`] keys.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when any
    /// patch carries implicit-identity nodes.
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either partition carries derived regions.
    ///
    /// Returns [`PartitionedTreeTNError::LayoutMismatch`] when the two
    /// partitions do not have identical [`Projector`] key sets (naming the
    /// first differing projector in canonical order),
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::DTypeMismatch`] when paired patches have
    /// incompatible tree structures or scalar dtypes, the validation errors
    /// documented by [`Self::norm_squared`],
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or
    /// the first [`PartitionedTreeTNError::TreeTN`] error in canonical
    /// [`Self::iter`] order when forming or taking the norm of a patch
    /// difference fails.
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
    /// let site = DynIndex::new_dyn(2);
    /// let make = |vals: Vec<f64>, coord: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    ///     let tree = TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], vals)?],
    ///         vec![0usize],
    ///     )?;
    ///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), coord)])?)?)
    /// };
    /// let left = PartitionedTreeTN::from_subdomains(vec![
    ///     make(vec![3.0, 0.0], 0)?,
    ///     make(vec![0.0, 10.0], 1)?,
    /// ])?;
    /// let right = PartitionedTreeTN::from_subdomains(vec![
    ///     make(vec![1.0, 0.0], 0)?,
    ///     make(vec![0.0, 6.0], 1)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let distances = left.patch_distances_on_lanes(&right, &mut lanes)?;
    /// assert_eq!(distances.len(), 2);
    /// assert!((distances[0].1 - 2.0).abs() < 1.0e-12);
    /// assert!((distances[1].1 - 4.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn patch_distances_on_lanes(
        &self,
        other: &Self,
        lanes: &mut TenferroLanes,
    ) -> Result<Vec<(Projector, f64)>> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        self.ensure_no_implicit_identity("patch_distances_on_lanes")?;
        other.ensure_no_implicit_identity("patch_distances_on_lanes")?;

        let first_left_only = self
            .iter()
            .find(|(projector, _)| !other.contains(projector));
        let first_right_only = other
            .iter()
            .find(|(projector, _)| !self.contains(projector));
        match (first_left_only, first_right_only) {
            (Some((left_proj, left_patch)), Some((right_proj, right_patch))) => {
                let first = if left_patch.patch_order_key() <= right_patch.patch_order_key() {
                    left_proj.clone()
                } else {
                    right_proj.clone()
                };
                return Err(PartitionedTreeTNError::LayoutMismatch { projector: first });
            }
            (Some((left_proj, _)), None) => {
                return Err(PartitionedTreeTNError::LayoutMismatch {
                    projector: left_proj.clone(),
                });
            }
            (None, Some((right_proj, _))) => {
                return Err(PartitionedTreeTNError::LayoutMismatch {
                    projector: right_proj.clone(),
                });
            }
            (None, None) => {}
        }

        let mut pairs = Vec::with_capacity(self.len());
        for (projector, left_patch) in self.iter() {
            let right_patch =
                other
                    .get(projector)
                    .ok_or_else(|| PartitionedTreeTNError::LayoutMismatch {
                        projector: projector.clone(),
                    })?;
            ensure_same_tree_structure(left_patch.data(), right_patch.data())?;
            ensure_same_dtype(left_patch.scalar_kind()?, right_patch.scalar_kind()?)?;
            pairs.push((projector, left_patch, right_patch));
        }

        let results = run_in_lanes(
            lanes,
            pairs,
            |(projector, left_patch, right_patch), session| {
                let neg_right = right_patch
                    .data()
                    .scale_on_session(AnyScalar::new_real(-1.0), session)?;
                let mut diff = TreeTN::exact_sum_on_session(
                    &[left_patch.data(), &neg_right],
                    SumEngine::Binary,
                    session,
                )?
                .network;
                let distance = diff.norm_on_session(session)?;
                Ok((projector.clone(), distance))
            },
        )?;
        results.into_iter().collect()
    }
}
