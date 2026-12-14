//! Per-patch norms, global norms, and patch distances on caller-owned
//! scheduler lanes (#1575, #1495).

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

use anyhow::Context as _;
use hataori_tenferro::TenferroLanes;
use num_complex::{Complex32, Complex64};
use tensor4all_core::{
    conj_on_session, contract_pair_on_session, dense_values_on_session, AnyScalar, IdxTensor,
    PairwiseContractionOptions, TensorElement, TensorVectorSpace,
};
use tensor4all_treetn::{SumEngine, TreeTN, TreeTNOperationError};

use super::lanes_map::run_in_lanes_lpt;
use super::{
    ensure_covered, ensure_no_derived_regions, ensure_refinement_within, ensure_union_disjoint,
    nonempty_templates, PartitionedTreeTN, AUTOMATIC_REFINEMENT_LIMIT,
};
use crate::error::{PartitionedTreeTNError, Result};
use crate::lpt::WorkCost;
use crate::projector::Projector;
use crate::subdomain_tree_tn::{
    ensure_same_dtype, ensure_same_tree_structure, ScalarKind, SubDomainTreeTN,
};

#[derive(Debug)]
pub(crate) enum LaneScalar {
    F32(f32),
    F64(f64),
    C32(Complex32),
    C64(Complex64),
}

impl LaneScalar {
    pub(crate) fn real(&self) -> f64 {
        match *self {
            Self::F32(v) => f64::from(v),
            Self::F64(v) => v,
            Self::C32(v) => f64::from(v.re),
            Self::C64(v) => v.re,
        }
    }
}

fn invalid_graph(source: anyhow::Error) -> PartitionedTreeTNError {
    PartitionedTreeTNError::from(TreeTNOperationError::InvalidGraph { source })
}

fn extract_rank0_scalar_on_session<T: TensorElement + Copy>(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    result_tensor: &IdxTensor,
    dtype_label: &'static str,
) -> Result<T> {
    let values = dense_values_on_session::<T>(session, result_tensor, &[])
        .map_err(|err| TreeTNOperationError::from(anyhow::Error::new(err)))?;
    values.first().copied().ok_or_else(|| {
        invalid_graph(anyhow::anyhow!(
            "inner_on_lanes: rank-0 {dtype_label} tensor is empty"
        ))
    })
}

/// Contract `<left, right>` on an explicit `Session`, returning a plain host
/// scalar without constructing `AnyScalar` or touching the global backend.
///
/// NOTE: Keep this post-order DFS traversal and contraction order in sync with
/// `TreeTN::inner` in `crates/tensor4all-treetn/src/treetn/ops.rs`.
pub(crate) fn treetn_inner_scalar_on_session<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
    scalar_kind: Option<ScalarKind>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<LaneScalar>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if left.node_count() == 0 && right.node_count() == 0 {
        return Ok(LaneScalar::F64(1.0));
    }
    if !left.share_equivalent_site_index_network(right) {
        return Err(invalid_graph(anyhow::anyhow!(
            "inner_on_lanes: TreeTNs must have the same topology and site indices"
        )));
    }

    let root_name = left
        .node_names()
        .into_iter()
        .min()
        .ok_or_else(|| anyhow::anyhow!("Cannot compute inner product of empty TreeTN"))
        .context("inner_on_lanes: network must have at least one node")
        .map_err(invalid_graph)?;
    let right_sim = right.sim_internal_inds();

    let post_order = left
        .site_index_network()
        .post_order_dfs(&root_name)
        .ok_or_else(|| anyhow::anyhow!("Root node {:?} not found", root_name))
        .context("inner_on_lanes: failed to build post-order traversal")
        .map_err(invalid_graph)?;

    let mut parent_of: HashMap<V, Option<V>> = HashMap::new();
    parent_of.insert(root_name.clone(), None);
    let mut stack = vec![root_name.clone()];
    while let Some(node_name) = stack.pop() {
        let mut neighbors: Vec<V> = left.site_index_network().neighbors(&node_name).collect();
        neighbors.sort();
        for neighbor in neighbors {
            if parent_of.contains_key(&neighbor) {
                continue;
            }
            parent_of.insert(neighbor.clone(), Some(node_name.clone()));
            stack.push(neighbor);
        }
    }

    let mut envs: HashMap<V, IdxTensor> = HashMap::new();

    for node_name in post_order {
        let node_idx_left = left
            .node_index(&node_name)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in self", node_name))
            .context("inner_on_lanes: self node must exist")
            .map_err(invalid_graph)?;
        let node_idx_right = right_sim
            .node_index(&node_name)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in other", node_name))
            .context("inner_on_lanes: other node must exist")
            .map_err(invalid_graph)?;

        let left_tensor = left
            .tensor(node_idx_left)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))
            .context("inner_on_lanes: self tensor must exist")
            .map_err(invalid_graph)?;
        let mut env = conj_on_session(session, left_tensor)
            .map_err(|err| TreeTNOperationError::from(anyhow::Error::new(err)))?;

        let mut children: Vec<V> = parent_of
            .iter()
            .filter_map(|(child, parent)| {
                if parent.as_ref() == Some(&node_name) {
                    Some(child.clone())
                } else {
                    None
                }
            })
            .collect();
        children.sort();

        for child_name in children {
            let child_env = envs
                .remove(&child_name)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Missing child environment for child {:?} of node {:?}",
                        child_name,
                        node_name
                    )
                })
                .map_err(invalid_graph)?;
            env = contract_pair_on_session(
                session,
                &env,
                &child_env,
                PairwiseContractionOptions::new(),
            )
            .map_err(|err| TreeTNOperationError::from(anyhow::Error::new(err)))?;
        }

        let right_tensor = right_sim
            .tensor(node_idx_right)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", node_name))
            .context("inner_on_lanes: other tensor must exist")
            .map_err(invalid_graph)?;
        env = contract_pair_on_session(
            session,
            &env,
            right_tensor,
            PairwiseContractionOptions::new(),
        )
        .map_err(|err| TreeTNOperationError::from(anyhow::Error::new(err)))?;

        envs.insert(node_name, env);
    }

    let result_tensor = envs
        .remove(&root_name)
        .ok_or_else(|| anyhow::anyhow!("Root environment was not produced"))
        .context("inner_on_lanes: root contraction failed")
        .map_err(invalid_graph)?;
    if !envs.is_empty() {
        return Err(invalid_graph(anyhow::anyhow!(
            "inner_on_lanes: contraction left {} dangling environments",
            envs.len()
        )));
    }

    let scalar =
        match scalar_kind {
            Some(ScalarKind::F32) => LaneScalar::F32(extract_rank0_scalar_on_session::<f32>(
                session,
                &result_tensor,
                "f32",
            )?),
            Some(ScalarKind::F64) | None => LaneScalar::F64(
                extract_rank0_scalar_on_session::<f64>(session, &result_tensor, "f64")?,
            ),
            Some(ScalarKind::C32) => LaneScalar::C32(extract_rank0_scalar_on_session::<Complex32>(
                session,
                &result_tensor,
                "c32",
            )?),
            Some(ScalarKind::C64) => LaneScalar::C64(extract_rank0_scalar_on_session::<Complex64>(
                session,
                &result_tensor,
                "c64",
            )?),
        };
    Ok(scalar)
}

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
        let squared_norms = run_in_lanes_lpt(
            lanes,
            patches,
            |patch| WorkCost::of_subdomain(patch),
            |patch, session| {
                let mut data = patch.data().clone();
                data.norm_squared_on_session(session)
                    .map_err(PartitionedTreeTNError::from)
            },
        )?;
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
        let norms = run_in_lanes_lpt(
            lanes,
            patches,
            |patch| WorkCost::of_subdomain(patch),
            |patch, session| {
                let mut data = patch.data().clone();
                data.norm_on_session(session)
                    .map_err(PartitionedTreeTNError::from)
            },
        )?;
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
        let results = run_in_lanes_lpt(
            lanes,
            items,
            |(_, patch)| WorkCost::of_subdomain(patch),
            |(projector, patch), session| {
                let mut data = patch.data().clone();
                let norm = data.norm_on_session(session)?;
                Ok((projector.clone(), norm))
            },
        )?;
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

        let results = run_in_lanes_lpt(
            lanes,
            pairs,
            |(_, left_patch, right_patch)| {
                WorkCost::of_subdomain(left_patch).add(WorkCost::of_subdomain(right_patch))
            },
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

    /// Compute the exact inner product `⟨self, other⟩ = Σ conj(self)_i * other_i`
    /// on caller-owned scheduler lanes.
    ///
    /// This is the lanes counterpart of [`Self::inner`]: matching patch pairs are
    /// contracted in canonical [`Self::iter`] order on each lane's explicit
    /// `Session` without entering the process-global default backend, and the
    /// per-pair scalar contributions are accumulated on the caller thread in
    /// canonical patch-pair order. Results and first-error ordering are
    /// bit-identical across lane counts (`1`, `2`, `4`, …) and match
    /// [`Self::inner`] up to floating-point contraction rounding.
    ///
    /// Patches with equal projectors pair; a patch absent on one side is zero.
    /// When no patch pairs match (`pairs.is_empty()`), zero is returned before
    /// touching any tensor, matching [`Self::inner`].
    /// When the two operands have different patch layouts, both are refined onto
    /// their common refinement via [`Self::refine_to_on_lanes`] (bounded by
    /// [`AUTOMATIC_REFINEMENT_LIMIT`]) before pairing.
    ///
    /// # Arguments
    ///
    /// * `other` - Right-hand partition with the same tree structure and scalar dtype.
    /// * `lanes` - Caller-owned lane executor (`TenferroLanes`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when either operand carries
    /// derived regions, [`PartitionedTreeTNError::Empty`] if either operand is empty,
    /// [`PartitionedTreeTNError::OutsideCoverage`] if refinement encounters a region
    /// outside coverage, [`PartitionedTreeTNError::OverlappingProjectors`],
    /// [`PartitionedTreeTNError::TopologyMismatch`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`],
    /// [`PartitionedTreeTNError::DTypeMismatch`],
    /// [`PartitionedTreeTNError::RefinementTooLarge`],
    /// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails, or the
    /// first [`PartitionedTreeTNError::TreeTN`] error in canonical patch-pair order
    /// when a patch inner product or explicit-`Session` admission fails.
    ///
    /// `inner_on_lanes` conjugates each left tensor with `conj_on_session`, which
    /// requires dense host storage, then contracts it with the corresponding
    /// right tensor using `contract_pair_on_session`, which also serves
    /// structured and compact floating-point host payloads. AD-tracked and
    /// device-resident operands are refused; diagonal or structured storage on
    /// the left is refused, while the same storage on the right is supported.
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
    /// let p = PartitionedTreeTN::from_subdomains(vec![
    ///     SubDomainTreeTN::new(tree.clone(), Projector::from_pairs([(site.clone(), 0)])?)?,
    ///     SubDomainTreeTN::new(tree, Projector::from_pairs([(site, 1)])?)?,
    /// ])?;
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
    ///
    /// let value = p.inner_on_lanes(&p, &mut lanes)?;
    /// assert!((value.real() - 25.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn inner_on_lanes(&self, other: &Self, lanes: &mut TenferroLanes) -> Result<AnyScalar> {
        self.validate_contents()?;
        other.validate_contents()?;
        ensure_no_derived_regions(self.derived_regions())?;
        ensure_no_derived_regions(other.derived_regions())?;
        let (left_template, right_template) = nonempty_templates(self, other)?;
        ensure_same_tree_structure(left_template.data(), right_template.data())?;
        let scalar_kind = left_template.scalar_kind()?;
        ensure_same_dtype(scalar_kind, right_template.scalar_kind()?)?;

        if ensure_union_disjoint(&self.data, &other.data).is_ok() {
            return self.inner_patchwise_on_lanes(other, scalar_kind, lanes);
        }
        let atoms = Self::common_refinement(&[self, other])?;
        ensure_refinement_within(atoms.len(), AUTOMATIC_REFINEMENT_LIMIT)?;
        let left = self.refine_to_on_lanes(&atoms, lanes)?;
        let right = other.refine_to_on_lanes(&atoms, lanes)?;
        left.inner_patchwise_on_lanes(&right, scalar_kind, lanes)
    }

    fn inner_patchwise_on_lanes(
        &self,
        other: &Self,
        scalar_kind: Option<ScalarKind>,
        lanes: &mut TenferroLanes,
    ) -> Result<AnyScalar> {
        let pairs: Vec<(&SubDomainTreeTN<V>, &SubDomainTreeTN<V>)> = self
            .ordered_patches()
            .into_iter()
            .filter_map(|left| other.data.get(left.projector()).map(|right| (left, right)))
            .collect();
        if pairs.is_empty() {
            return Ok(if TensorVectorSpace::is_complex(self) {
                AnyScalar::new_complex(0.0, 0.0)
            } else {
                AnyScalar::new_real(0.0)
            });
        }

        let results = run_in_lanes_lpt(
            lanes,
            pairs,
            |(left, right)| WorkCost::of_subdomain(left).add(WorkCost::of_subdomain(right)),
            |(left, right), session| {
                treetn_inner_scalar_on_session(left.data(), right.data(), scalar_kind, session)
            },
        )?;

        let mut total: Option<AnyScalar> = None;
        for result in results {
            let term = match result? {
                LaneScalar::F32(v) => AnyScalar::from_value(v),
                LaneScalar::F64(v) => AnyScalar::from_value(v),
                LaneScalar::C32(v) => AnyScalar::from_value(v),
                LaneScalar::C64(v) => AnyScalar::from_value(v),
            };
            total = Some(match total {
                Some(acc) => acc + term,
                None => term,
            });
        }
        Ok(total.unwrap_or_else(|| {
            if TensorVectorSpace::is_complex(self) {
                AnyScalar::new_complex(0.0, 0.0)
            } else {
                AnyScalar::new_real(0.0)
            }
        }))
    }
}
