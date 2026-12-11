//! Constructing [`PartitionedTreeTN`] partitions from a layout of projectors.

use std::fmt::Debug;
use std::hash::Hash;

use hataori_tenferro::TenferroLanes;
use tensor4all_core::IdxTensor;
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::TreeTN;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::lanes_map::PatchRunner;
use crate::partitioned_tree_tn::PartitionedTreeTN;
use crate::projector::index::has_overlapping_pair;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

impl<V> PartitionedTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Build one patch per projector of `layout` from a function of the
    /// projector, in the order of `layout`.
    ///
    /// Returning `Ok(None)` from `build` leaves that patch absent rather than
    /// storing a zero patch. An empty `layout` (or a `build` callback that
    /// returns `Ok(None)` for every projector) yields an empty partition.
    ///
    /// Duplicate or overlapping projectors in `layout` are rejected before
    /// `build` is called. Each returned [`TreeTN`] is wrapped in a
    /// [`SubDomainTreeTN`] with its projector, and the collected patches are
    /// validated through [`Self::from_subdomains`]. `build` is `Sync` so a
    /// lane-parallel variant can reuse the same closure bound without changing
    /// callers.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] before calling
    /// `build` if `layout` contains duplicate or overlapping projectors;
    /// propagates the first error returned by `build`; or returns the first
    /// validation error from [`SubDomainTreeTN::new`] or
    /// [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`],
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`],
    /// [`PartitionedTreeTNError::InvalidTopology`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::UnsupportedDType`],
    /// [`PartitionedTreeTNError::TreeTN`],
    /// [`PartitionedTreeTNError::TensorStorage`], or
    /// [`PartitionedTreeTNError::TensorConstruction`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(3);
    /// let p0 = Projector::from_pairs([(site.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(site.clone(), 1)])?;
    /// let p2 = Projector::from_pairs([(site.clone(), 2)])?;
    ///
    /// let partition = PartitionedTreeTN::try_from_projectors(&[p0.clone(), p1.clone(), p2.clone()], |p| {
    ///     match p.get(&site) {
    ///         Some(1) => Ok(None),
    ///         Some(val) => {
    ///             let v = (val + 1) as f64;
    ///             let tree = TreeTN::from_tensors(
    ///                 vec![IdxTensor::from_dense(vec![site.clone()], vec![v, v, v])?],
    ///                 vec![0usize],
    ///             )?;
    ///             Ok(Some(tree))
    ///         }
    ///         None => Ok(None),
    ///     }
    /// })?;
    ///
    /// assert_eq!(partition.len(), 2);
    /// assert!(partition.contains(&p0));
    /// assert!(!partition.contains(&p1));
    /// assert!(partition.contains(&p2));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_from_projectors<F>(layout: &[Projector], build: F) -> Result<Self>
    where
        F: Fn(&Projector) -> Result<Option<TreeTN<IdxTensor, V>>> + Sync,
    {
        let projector_refs: Vec<&Projector> = layout.iter().collect();
        if has_overlapping_pair(&projector_refs, false) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }

        let mut subdomains = Vec::with_capacity(layout.len());
        for projector in layout {
            if let Some(tree) = build(projector)? {
                subdomains.push(SubDomainTreeTN::new(tree, projector.clone())?);
            }
        }
        Self::from_subdomains(subdomains)
    }

    /// Build one patch per projector of `layout` on caller-owned scheduler
    /// lanes, reassembling the validated partition in `layout` order.
    ///
    /// This is the lanes counterpart of [`Self::try_from_projectors`]:
    /// duplicate or overlapping projectors in `layout` are rejected before
    /// `build` is called. Each projector is distributed over `lanes` with an
    /// explicit [`Session`], and each returned [`TreeTN`] is wrapped in a
    /// [`SubDomainTreeTN`] via [`SubDomainTreeTN::new_on_session`] without
    /// entering the process-global default backend.
    ///
    /// Returning `Ok(None)` from `build` leaves that patch absent rather than
    /// storing a zero patch. An empty `layout` (or a `build` callback that
    /// returns `Ok(None)` for every projector) yields an empty partition.
    /// Results and first-error selection follow `layout` order identically
    /// across lane counts, and the collected patches are validated through
    /// [`Self::from_subdomains`].
    ///
    /// # Arguments
    ///
    /// * `layout` - Pairwise-disjoint projectors defining the target patches.
    /// * `build` - Per-projector builder taking a projector and the lane's
    ///   explicit [`Session`], returning `Ok(Some(tree))` for a present patch
    ///   or `Ok(None)` to omit it.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::OverlappingProjectors`] before calling
    /// `build` if `layout` contains duplicate or overlapping projectors;
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails;
    /// the first error returned by `build` or
    /// [`SubDomainTreeTN::new_on_session`] in `layout` order; or the first
    /// validation error from [`Self::from_subdomains`]:
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`],
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`],
    /// [`PartitionedTreeTNError::InvalidTopology`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::UnsupportedDType`],
    /// [`PartitionedTreeTNError::TreeTN`],
    /// [`PartitionedTreeTNError::TensorStorage`], or
    /// [`PartitionedTreeTNError::TensorConstruction`].
    ///
    /// # Examples
    ///
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(3);
    /// let p0 = Projector::from_pairs([(site.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(site.clone(), 1)])?;
    /// let p2 = Projector::from_pairs([(site.clone(), 2)])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let partition = PartitionedTreeTN::try_from_projectors_on_lanes(
    ///     &[p0.clone(), p1.clone(), p2.clone()],
    ///     |p, _session| match p.get(&site) {
    ///         Some(1) => Ok(None),
    ///         Some(val) => {
    ///             let v = (val + 1) as f64;
    ///             let tree = TreeTN::from_tensors(
    ///                 vec![IdxTensor::from_dense(vec![site.clone()], vec![v, v, v])?],
    ///                 vec![0usize],
    ///             )?;
    ///             Ok(Some(tree))
    ///         }
    ///         None => Ok(None),
    ///     },
    ///     &mut lanes,
    /// )?;
    ///
    /// assert_eq!(partition.len(), 2);
    /// assert!(partition.contains(&p0));
    /// assert!(!partition.contains(&p1));
    /// assert!(partition.contains(&p2));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_from_projectors_on_lanes<F>(
        layout: &[Projector],
        build: F,
        lanes: &mut TenferroLanes,
    ) -> Result<Self>
    where
        F: Fn(&Projector, &mut Session<'_>) -> Result<Option<TreeTN<IdxTensor, V>>> + Sync,
    {
        Self::try_from_projectors_with(layout, build, &mut PatchRunner::Lanes(lanes))
    }

    /// Build a partition from a projector layout, one projector after another
    /// on the caller's `session`.
    ///
    /// This is the session counterpart of [`Self::try_from_projectors_on_lanes`];
    /// `build` is handed the same `session` for every projector, and the
    /// result equals that of [`Self::try_from_projectors_on_lanes`] for the
    /// same `build`.
    ///
    /// # Arguments
    ///
    /// * `layout` - Pairwise-disjoint projectors defining the target patches.
    /// * `build` - Per-projector builder taking a projector and `session`,
    ///   returning `Ok(Some(tree))` for a present patch or `Ok(None)` to omit
    ///   it.
    /// * `session` - Explicit session every projector is built on.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::try_from_projectors_on_lanes`]
    /// except [`PartitionedTreeTNError::LaneFanOut`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, Projector};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(3);
    /// let p0 = Projector::from_pairs([(site.clone(), 0)])?;
    /// let p1 = Projector::from_pairs([(site.clone(), 1)])?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    ///
    /// let partition = PartitionedTreeTN::try_from_projectors_on_session(
    ///     &[p0.clone(), p1.clone()],
    ///     |p, _session| match p.get(&site) {
    ///         Some(0) => Ok(Some(TreeTN::from_tensors(
    ///             vec![IdxTensor::from_dense(vec![site.clone()], vec![2.0_f64, 2.0, 2.0])?],
    ///             vec![0usize],
    ///         )?)),
    ///         _ => Ok(None),
    ///     },
    ///     &mut session,
    /// )?;
    ///
    /// assert_eq!(partition.len(), 1);
    /// assert!(partition.contains(&p0));
    /// assert!(!partition.contains(&p1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_from_projectors_on_session<F>(
        layout: &[Projector],
        build: F,
        session: &mut Session<'_>,
    ) -> Result<Self>
    where
        F: Fn(&Projector, &mut Session<'_>) -> Result<Option<TreeTN<IdxTensor, V>>> + Sync,
    {
        Self::try_from_projectors_with(layout, build, &mut PatchRunner::Session(session))
    }

    fn try_from_projectors_with<F>(
        layout: &[Projector],
        build: F,
        runner: &mut PatchRunner<'_, '_>,
    ) -> Result<Self>
    where
        F: Fn(&Projector, &mut Session<'_>) -> Result<Option<TreeTN<IdxTensor, V>>> + Sync,
    {
        let projector_refs: Vec<&Projector> = layout.iter().collect();
        if has_overlapping_pair(&projector_refs, false) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }

        let built = runner.run(projector_refs, |projector, session| {
            match build(projector, session)? {
                Some(tree) => Ok(Some(SubDomainTreeTN::new_on_session(
                    tree,
                    projector.clone(),
                    session,
                )?)),
                None => Ok(None),
            }
        })?;

        let mut subdomains = Vec::with_capacity(layout.len());
        for entry in built {
            if let Some(subdomain) = entry? {
                subdomains.push(subdomain);
            }
        }
        Self::from_subdomains(subdomains)
    }
}
