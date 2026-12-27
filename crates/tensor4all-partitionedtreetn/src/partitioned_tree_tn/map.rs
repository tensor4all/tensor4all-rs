//! Per-patch mapping and elementwise conjugation for [`PartitionedTreeTN`].

use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::AnyScalar;
use tensor4all_treetn::TruncationOptions;

use super::{ensure_center, ensure_no_derived_regions, validate_truncation_options};
use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::subdomain_tree_tn::{ScalarKind, SubDomainTreeTN};

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Apply `f` to every patch in canonical order and collect the results into
    /// a validated partition.
    ///
    /// Patches are visited in the deterministic order of [`Self::iter`]. The
    /// callback `f` may change each patch's tensor network, its site indices,
    /// and its projector — for example relabeling a projected site or removing
    /// a site by contraction — provided all returned patches share one named
    /// topology, site-index placement, and scalar dtype, and have pairwise
    /// disjoint projectors. `f` must keep projected sites projected, or return
    /// the projector that the returned network actually obeys.
    ///
    /// The collected patches are validated through [`Self::from_subdomains`],
    /// except that two patches with equal projectors are refused, not replaced.
    ///
    /// When [`Self::coverage`] is `Some(cov)` and `cov` remains valid on the
    /// mapped site space, `cov` is preserved and every output projector must
    /// lie inside `cov`; any output projector reaching outside `cov` returns
    /// [`PartitionedTreeTNError::OutsideCoverage`](crate::PartitionedTreeTNError::OutsideCoverage).
    /// If `f` removes or changes a site index referenced by `cov` so `cov`
    /// cannot be transported, returns
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`](crate::PartitionedTreeTNError::CoverageSiteSpaceChanged);
    /// call [`Self::clear_coverage`] first to opt out, then re-attach one with
    /// [`Self::with_coverage`].
    /// `f` is `Sync` so a lane-parallel variant can reuse the same closure
    /// bound without changing callers. On any error, `self` is left untouched.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`](crate::PartitionedTreeTNError::DerivedRegion) when a derived region cannot be preserved after mapping.
    ///
    /// Returns the first error raised by `f`,
    /// [`PartitionedTreeTNError::OverlappingProjectors`](crate::PartitionedTreeTNError::OverlappingProjectors)
    /// if two returned patches have equal or overlapping projectors,
    /// [`PartitionedTreeTNError::OutsideCoverage`](crate::PartitionedTreeTNError::OutsideCoverage)
    /// if `self.coverage()` is `Some(cov)` on a compatible site space and a
    /// returned patch's projector reaches outside `cov`,
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`](crate::PartitionedTreeTNError::CoverageSiteSpaceChanged)
    /// if `cov` cannot be transported to the mapped site space, or the first
    /// validation error from [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`](crate::PartitionedTreeTNError::TopologyMismatch),
    /// [`PartitionedTreeTNError::SiteIndexMismatch`](crate::PartitionedTreeTNError::SiteIndexMismatch),
    /// [`PartitionedTreeTNError::DTypeMismatch`](crate::PartitionedTreeTNError::DTypeMismatch),
    /// or a patch validation error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex};
    /// use tensor4all_partitionedtreetn::{
    ///     PartitionedTreeTN, PartitionedTreeTNError, Projector, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let new_site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    ///
    /// let relabeled = partition.try_map_patches(|patch| {
    ///     let data = patch
    ///         .data()
    ///         .replaceind(&site, &new_site)
    ///         .map_err(PartitionedTreeTNError::from)?;
    ///     let val = patch
    ///         .projector()
    ///         .get(&site)
    ///         .ok_or(PartitionedTreeTNError::ProjectorMismatch)?;
    ///     SubDomainTreeTN::new(data, Projector::from_pairs([(new_site.clone(), val)])?)
    /// })?;
    ///
    /// assert_eq!(relabeled.len(), 2);
    /// assert!(relabeled.contains(&Projector::from_pairs([(new_site.clone(), 0)])?));
    /// assert!(relabeled.contains(&Projector::from_pairs([(new_site, 1)])?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_map_patches<F>(&self, f: F) -> Result<Self>
    where
        F: Fn(&SubDomainTreeTN<V>) -> Result<SubDomainTreeTN<V>> + Sync,
    {
        let mapped = self.values().map(f).collect::<Result<Vec<_>>>()?;
        self.collect_mapped_patches(mapped)
    }

    /// Collect the outputs of a per-patch map, given in the order of
    /// [`Self::iter`], into a validated partition that carries the coverage and
    /// derived regions of `self`. Shared by the serial, session and lanes maps.
    /// Unlike [`Self::from_subdomains`], it refuses equal projectors.
    pub(super) fn collect_mapped_patches(&self, mapped: Vec<SubDomainTreeTN<V>>) -> Result<Self> {
        let projectors_preserved = self
            .projectors()
            .zip(&mapped)
            .all(|(projector, patch)| patch.projector() == projector);
        let result = if projectors_preserved {
            Self::from_disjoint_subdomains(mapped)?
        } else {
            ensure_no_derived_regions(self.derived_regions())?;
            let output_count = mapped.len();
            let collected = Self::from_subdomains(mapped)?;
            // `from_subdomains` keeps only the last patch of equal projectors.
            if collected.len() < output_count {
                return Err(PartitionedTreeTNError::OverlappingProjectors);
            }
            collected
        }
        .transport_coverage_strict(self.coverage())?;
        super::derived::preserve_derived_regions_after_map(result, self.derived_regions())
    }

    /// Return the elementwise complex conjugate of every patch in the
    /// partition, preserving all projectors and leaving `self` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`](crate::PartitionedTreeTNError::ImplicitIdentityUnsupported)
    /// when an implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidTopology`](crate::PartitionedTreeTNError::InvalidTopology),
    /// [`PartitionedTreeTNError::DTypeMismatch`](crate::PartitionedTreeTNError::DTypeMismatch),
    /// [`PartitionedTreeTNError::UnsupportedDType`](crate::PartitionedTreeTNError::UnsupportedDType),
    /// [`PartitionedTreeTNError::TensorStorage`](crate::PartitionedTreeTNError::TensorStorage),
    /// [`PartitionedTreeTNError::TensorConstruction`](crate::PartitionedTreeTNError::TensorConstruction),
    /// or [`PartitionedTreeTNError::TreeTN`](crate::PartitionedTreeTNError::TreeTN) if rebuilding a
    /// conjugated patch fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorIndex};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    ///
    /// let conj = partition.conj()?;
    /// let dense = conj.to_treetn()?.to_dense()?;
    /// assert_eq!(
    ///     dense.to_vec::<Complex64>()?,
    ///     vec![Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn conj(&self) -> Result<Self> {
        self.try_map_patches(|patch| {
            if patch.has_implicit_identity_nodes() {
                return crate::subdomain_tree_tn::implicit_identity::conj_implicit_identity_patch(
                    patch, None, "conj",
                );
            }
            let data = patch.data().conj();
            SubDomainTreeTN::new(data, patch.projector().clone())
        })
    }

    /// Return the elementwise real part of every patch in the partition without
    /// materializing the dense tensor, preserving coverage and patch keys.
    ///
    /// For a real-storage partition, returns a clone directly without forming a
    /// direct sum. For a complex-storage partition, forms
    /// `axpby_truncated(1/2, self, 1/2, self.conj(), center, options)`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] if `self` has no patches,
    /// [`PartitionedTreeTNError::InvalidOptions`] if `options` is
    /// invalid, [`PartitionedTreeTNError::DerivedRegion`] when a derived region
    /// is present, [`PartitionedTreeTNError::InvalidCenter`] if `center` is not a
    /// node of the partition's topology, or any error from [`Self::conj`] or
    /// [`Self::axpby_truncated`] (including eager truncation refusing
    /// `Complex32` with a rank cap).
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    ///
    /// let re = partition.real_part(&0usize, TruncationOptions::default())?;
    /// let vals = re.to_treetn()?.to_dense()?.to_vec::<Complex64>()?;
    /// assert!((vals[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(3.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn real_part(&self, center: &V, options: TruncationOptions) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        let template = self
            .data
            .values()
            .next()
            .ok_or(PartitionedTreeTNError::Empty)?;
        ensure_center(template.data(), center)?;
        if matches!(
            template.scalar_kind()?,
            Some(ScalarKind::F32 | ScalarKind::F64)
        ) {
            return Ok(self.clone());
        }
        let conj = self.conj()?;
        self.axpby_truncated(
            AnyScalar::new_real(0.5),
            &conj,
            AnyScalar::new_real(0.5),
            center,
            options,
        )
    }

    /// Return the elementwise imaginary part of every patch in the partition
    /// without materializing the dense tensor, preserving coverage and patch
    /// keys.
    ///
    /// For a real-storage partition, returns an exact zero partition with the
    /// same coverage, patch keys, and real dtype without forming a direct sum
    /// (requires finite entries: scaling by `0.0` turns non-finite entries into
    /// `NaN`). For a complex-storage partition, forms
    /// `axpby_truncated(-i/2, self, i/2, self.conj(), center, options)`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] if `self` has no patches,
    /// [`PartitionedTreeTNError::InvalidOptions`] if `options` is
    /// invalid, [`PartitionedTreeTNError::DerivedRegion`] when a derived region
    /// is present, [`PartitionedTreeTNError::InvalidCenter`] if `center` is not a
    /// node of the partition's topology, or any error from [`Self::scale`],
    /// [`Self::conj`], or [`Self::axpby_truncated`] (including eager truncation
    /// refusing `Complex32` with a rank cap).
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![site.clone()],
    ///         vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let partition = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), 1)])?)?,
    /// ])?;
    ///
    /// let im = partition.imag_part(&0usize, TruncationOptions::default())?;
    /// let vals = im.to_treetn()?.to_dense()?.to_vec::<Complex64>()?;
    /// assert!((vals[0] - Complex64::new(2.0, 0.0)).norm() < 1e-12);
    /// assert!((vals[1] - Complex64::new(-4.0, 0.0)).norm() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn imag_part(&self, center: &V, options: TruncationOptions) -> Result<Self> {
        validate_truncation_options(&options)?;
        self.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        let template = self
            .data
            .values()
            .next()
            .ok_or(PartitionedTreeTNError::Empty)?;
        ensure_center(template.data(), center)?;
        if matches!(
            template.scalar_kind()?,
            Some(ScalarKind::F32 | ScalarKind::F64)
        ) {
            return self.scale(AnyScalar::new_real(0.0));
        }
        let conj = self.conj()?;
        self.axpby_truncated(
            AnyScalar::new_complex(0.0, -0.5),
            &conj,
            AnyScalar::new_complex(0.0, 0.5),
            center,
            options,
        )
    }
}
