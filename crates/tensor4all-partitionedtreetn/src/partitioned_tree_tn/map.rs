//! Per-patch mapping and elementwise conjugation for [`PartitionedTreeTN`].

use std::fmt::Debug;
use std::hash::Hash;

use super::ensure_no_derived_regions;
use crate::error::Result;
use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::subdomain_tree_tn::SubDomainTreeTN;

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
    /// The collected patches are validated through [`Self::from_subdomains`].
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
    /// [`PartitionedTreeTNError::OutsideCoverage`](crate::PartitionedTreeTNError::OutsideCoverage)
    /// if `self.coverage()` is `Some(cov)` on a compatible site space and a
    /// returned patch's projector reaches outside `cov`,
    /// [`PartitionedTreeTNError::CoverageSiteSpaceChanged`](crate::PartitionedTreeTNError::CoverageSiteSpaceChanged)
    /// if `cov` cannot be transported to the mapped site space, or the first
    /// validation error from [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::TopologyMismatch`](crate::PartitionedTreeTNError::TopologyMismatch),
    /// [`PartitionedTreeTNError::SiteIndexMismatch`](crate::PartitionedTreeTNError::SiteIndexMismatch),
    /// [`PartitionedTreeTNError::DTypeMismatch`](crate::PartitionedTreeTNError::DTypeMismatch),
    /// [`PartitionedTreeTNError::OverlappingProjectors`](crate::PartitionedTreeTNError::OverlappingProjectors),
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
        let mut mapped = Vec::with_capacity(self.len());
        let mut projectors_preserved = true;
        for (projector, patch) in self.iter() {
            let out = f(patch)?;
            if out.projector() != projector {
                projectors_preserved = false;
            }
            mapped.push(out);
        }
        if !projectors_preserved {
            ensure_no_derived_regions(self.derived_regions())?;
        }
        let result = if projectors_preserved {
            Self::from_disjoint_subdomains(mapped)?
        } else {
            Self::from_subdomains(mapped)?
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
            let mut data = patch.data().clone();
            for node in data.node_indices() {
                if let Some(tensor) = data.tensor_mut(node) {
                    *tensor = tensor.conj();
                }
            }
            SubDomainTreeTN::new(data, patch.projector().clone())
        })
    }
}
