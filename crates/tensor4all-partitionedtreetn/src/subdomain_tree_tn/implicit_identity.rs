//! Full-topology implicit-identity patch support (#1410 Step 2).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::{AnyScalar, DynIndex, IdxTensor, LinearizationOrder};
use tensor4all_tensorbackend::{explicit::Session, StorageKind};
use tensor4all_treetn::{
    apply_local_update_sweep, contraction::ContractionOptions, CanonicalForm,
    CanonicalizationOptions, LocalUpdateSweepPlan, SessionTruncateUpdater, SumEngine, TreeTN,
    TruncateUpdater, TruncationOptions,
};

use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::Projector;
use crate::subdomain_tree_tn::{
    ensure_compatible_site_dimensions, ensure_same_topology, rebuild_masked_tree,
    rebuild_masked_tree_on_session, validate_data, validate_projector_against_data, ScalarKind,
    SubDomainTreeTN,
};

/// Validate that two patches with implicit-identity nodes share the same
/// topology, compatible site dimensions, and equal site index sets on every
/// node that is explicit in both patches.
pub(crate) fn ensure_compatible_implicit_structure<V>(
    left: &SubDomainTreeTN<V>,
    right: &SubDomainTreeTN<V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_same_topology(left.data(), right.data())?;
    ensure_compatible_site_dimensions(left.data(), right.data())?;
    for name in left.data().node_names() {
        if !left.is_implicit_identity(&name) && !right.is_implicit_identity(&name) {
            let l_sites = left.data().node_site_indices(&name).unwrap_or_default();
            let r_sites = right.data().node_site_indices(&name).unwrap_or_default();
            if l_sites.len() != r_sites.len() || l_sites.iter().any(|s| !r_sites.contains(s)) {
                return Err(PartitionedTreeTNError::SiteIndexMismatch);
            }
        }
    }
    Ok(())
}

/// Result of an implicit-identity pair contraction: the contracted TreeTN and
/// the surviving implicit-identity node set (if non-empty).
pub(crate) type ImplicitContractionResult<V> = (TreeTN<IdxTensor, V>, Option<BTreeSet<V>>);

impl<V> SubDomainTreeTN<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Return whether this subdomain carries any implicit-identity nodes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let patch = SubDomainTreeTN::from_treetn(tree)?;
    /// assert!(!patch.has_implicit_identity_nodes());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn has_implicit_identity_nodes(&self) -> bool {
        self.implicit_identity_nodes.is_some()
    }

    pub(crate) fn implicit_identity_nodes(&self) -> Option<&BTreeSet<V>> {
        self.implicit_identity_nodes.as_ref()
    }
}

impl<V> SubDomainTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Return whether `node` is tracked as an implicit-identity node.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s_in = DynIndex::new_dyn(2);
    /// let s_out = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![s_out, s_in, bond.clone()], vec![1.0_f64, 0.0, 0.0, 1.0])?,
    ///         IdxTensor::from_dense(vec![bond], vec![1.0_f64])?,
    ///     ],
    ///     vec![0usize, 1usize],
    /// )?;
    /// let patch = SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1usize])?;
    /// assert!(patch.has_implicit_identity_nodes());
    /// assert!(!patch.is_implicit_identity(&0));
    /// assert!(patch.is_implicit_identity(&1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn is_implicit_identity(&self, node: &V) -> bool {
        self.implicit_identity_nodes
            .as_ref()
            .is_some_and(|set| set.contains(node))
    }

    /// Construct an eagerly projected subdomain that tracks `implicit_identity_nodes`
    /// as implicit identity placeholders.
    ///
    /// Every node in `implicit_identity_nodes` must exist in `data` and hold a
    /// 1-element site-free scalar `1` tensor with bond dimension 1 on all incident
    /// edges. An empty iterator produces a regular subdomain with
    /// [`Self::has_implicit_identity_nodes`] equal to `false`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for a zero-node input,
    /// [`PartitionedTreeTNError::InvalidTopology`] for a non-tree input,
    /// [`PartitionedTreeTNError::DTypeMismatch`] or
    /// [`PartitionedTreeTNError::UnsupportedDType`] for invalid node dtypes,
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`],
    /// [`PartitionedTreeTNError::SiteIndexMismatch`], or
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for an invalid
    /// projector, [`PartitionedTreeTNError::InvalidOptions`] when an
    /// implicit-identity node is absent from `data`, carries site indices, has a
    /// bond dimension other than 1, or does not hold scalar `1`, or a typed
    /// backend/TreeTN error when local masking or rebuilding fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let s_in = DynIndex::new_dyn(2);
    /// let s_out = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let tree = TreeTN::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![s_out, s_in, bond.clone()], vec![2.0_f64, 0.0, 0.0, 3.0])?,
    ///         IdxTensor::from_dense(vec![bond], vec![1.0_f64])?,
    ///     ],
    ///     vec![0usize, 1usize],
    /// )?;
    /// let patch = SubDomainTreeTN::with_implicit_identity_nodes(tree, Projector::new(), [1usize])?;
    /// assert!(patch.has_implicit_identity_nodes());
    /// assert!(patch.is_implicit_identity(&1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_implicit_identity_nodes(
        data: TreeTN<IdxTensor, V>,
        projector: Projector,
        implicit_identity_nodes: impl IntoIterator<Item = V>,
    ) -> Result<Self> {
        let _ = validate_data(&data)?;
        validate_projector_against_data(&data, &projector)?;
        let set: BTreeSet<V> = implicit_identity_nodes.into_iter().collect();
        let implicit = if set.is_empty() {
            None
        } else {
            validate_implicit_identity_nodes(&data, &set)?;
            Some(set)
        };
        let data = rebuild_masked_tree(&data, &projector)?;
        Self::from_masked_data_with_implicit(data, projector, None, implicit)
    }
}

/// Shared explicit-session admission predicate for fast paths (#1410, #1589).
///
/// A tensor is admitted on an explicit `Session` fast path iff it does not
/// track gradients, uses dense host storage, and has an already-materialized
/// content digest (so reading or skipping it never enters the process-global
/// execution backend).
pub(crate) fn admits_on_session(tensor: &IdxTensor) -> bool {
    !tensor.tracks_grad()
        && tensor.storage_kind() == StorageKind::Dense
        && tensor.content_digest().is_some()
}

/// Check that a 1-element dense host tensor holds scalar `1`.
fn is_scalar_one(tensor: &IdxTensor) -> Result<bool> {
    if !admits_on_session(tensor) {
        return Ok(false);
    }
    if tensor.is_f64() {
        Ok(tensor.with_dense_host_slice::<f64, _>(|s| s.len() == 1 && s[0] == 1.0_f64)?)
    } else if tensor.is_f32() {
        Ok(tensor.with_dense_host_slice::<f32, _>(|s| s.len() == 1 && s[0] == 1.0_f32)?)
    } else if tensor.is_c64() {
        Ok(
            tensor.with_dense_host_slice::<num_complex::Complex64, _>(|s| {
                s.len() == 1 && s[0] == num_complex::Complex64::new(1.0, 0.0)
            })?,
        )
    } else if tensor.is_c32() {
        Ok(
            tensor.with_dense_host_slice::<num_complex::Complex32, _>(|s| {
                s.len() == 1 && s[0] == num_complex::Complex32::new(1.0, 0.0)
            })?,
        )
    } else {
        Ok(false)
    }
}

/// Validate that every node in `implicit` exists in `data` and holds a
/// 1-element site-free scalar `1` tensor with bond dimension 1 on all incident edges.
pub(crate) fn validate_implicit_identity_nodes<V>(
    data: &TreeTN<IdxTensor, V>,
    implicit: &BTreeSet<V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    for name in implicit {
        let Some(node_idx) = data.node_index(name) else {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "with_implicit_identity_nodes",
                reason: "every implicit-identity node must exist in the TreeTN topology",
            });
        };
        if data
            .node_site_indices(name)
            .is_some_and(|sites| !sites.is_empty())
        {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "with_implicit_identity_nodes",
                reason: "implicit-identity nodes must be site-free",
            });
        }
        let tensor = data
            .tensor(node_idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        if tensor.indices().iter().any(|idx| idx.dim != 1) {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "with_implicit_identity_nodes",
                reason: "implicit-identity nodes must hold a 1-element tensor with bond dim 1",
            });
        }
        if !is_scalar_one(tensor)? {
            return Err(PartitionedTreeTNError::InvalidOptions {
                operation: "with_implicit_identity_nodes",
                reason: "implicit-identity nodes must hold a 1-element dense scalar 1 tensor",
            });
        }
    }
    Ok(())
}

/// Verify that every explicit (non-implicit) node tensor in `patch` satisfies
/// [`admits_on_session`], refusing AD-tracked, non-dense, or digest-less tensors
/// with [`PartitionedTreeTNError::ImplicitIdentityUnsupported`].
pub(crate) fn ensure_explicit_tensors_admitted<V>(
    patch: &SubDomainTreeTN<V>,
    operation: &'static str,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    for name in patch.data().node_names() {
        if patch.is_implicit_identity(&name) {
            continue;
        }
        let idx = patch
            .data()
            .node_index(&name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let tensor = patch
            .data()
            .tensor(idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        if !admits_on_session(tensor) {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation,
                reason: "explicit tensors in implicit-identity operations must be non-AD dense host tensors with a content digest",
            });
        }
    }
    Ok(())
}

/// Drop `drop_indices` (all of dimension 1) from `tensor` by selecting index 0.
fn squeeze_dim1_indices(
    tensor: &IdxTensor,
    drop_indices: &[DynIndex],
    session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<IdxTensor> {
    if !admits_on_session(tensor) {
        return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation,
            reason: "explicit tensors in implicit-identity operations must be non-AD dense host tensors with a content digest",
        });
    }
    if drop_indices.is_empty() {
        return Ok(tensor.clone());
    }
    let zeros = vec![0usize; drop_indices.len()];
    match session {
        Some(sess) => {
            tensor4all_core::select_indices_on_session(sess, tensor, drop_indices, &zeros)
                .map_err(|err| PartitionedTreeTNError::tree(err.to_string()))
        }
        None => tensor
            .select_indices(drop_indices, &zeros)
            .map_err(PartitionedTreeTNError::from),
    }
}

/// Contract two local tensors `(first, second)` over their shared (contractable) indices,
/// or form their outer product when they share no indices (e.g. 0-site scalar/bridge nodes).
fn contract_local_pair(
    first: &IdxTensor,
    second: &IdxTensor,
    session: Option<&mut Session<'_>>,
) -> Result<IdxTensor> {
    match session {
        Some(sess) => tensor4all_core::contract_pair_on_session(
            sess,
            first,
            second,
            tensor4all_core::PairwiseContractionOptions::default(),
        )
        .map_err(PartitionedTreeTNError::from),
        None => tensor4all_core::contract_pair(first, second).map_err(PartitionedTreeTNError::from),
    }
}

/// Fuse `old_indices` into `new_index` on `tensor`.
fn fuse_local_indices(
    tensor: &IdxTensor,
    old_indices: &[DynIndex],
    new_index: DynIndex,
    session: Option<&mut Session<'_>>,
) -> Result<IdxTensor> {
    match session {
        Some(sess) => tensor4all_core::fuse_indices_on_session(
            sess,
            tensor,
            old_indices,
            new_index,
            LinearizationOrder::ColumnMajor,
        )
        .map_err(PartitionedTreeTNError::from),
        None => tensor
            .fuse_indices(old_indices, new_index, LinearizationOrder::ColumnMajor)
            .map_err(PartitionedTreeTNError::from),
    }
}

/// Build a dense tensor without touching the global backend when `on_session` is true.
fn make_dense_tensor<T: tensor4all_tensorbackend::TensorElement>(
    indices: Vec<DynIndex>,
    values: Vec<T>,
    on_session: bool,
) -> Result<IdxTensor> {
    if on_session {
        IdxTensor::from_dense_compact(indices, values).map_err(PartitionedTreeTNError::from)
    } else {
        IdxTensor::from_dense(indices, values).map_err(PartitionedTreeTNError::from)
    }
}

/// Attach dim-1 bond legs to `tensor` without arithmetic or global-backend entry.
fn attach_dim1_bonds(
    tensor: &IdxTensor,
    attach_bonds: Vec<DynIndex>,
    kind: ScalarKind,
    session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<IdxTensor> {
    if !admits_on_session(tensor) {
        return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
            operation,
            reason: "cannot rebuild AD-tracked, non-dense, or digest-less tensor in implicit-identity path",
        });
    }
    if attach_bonds.is_empty() {
        return Ok(tensor.clone());
    }
    let on_session = session.is_some();
    let compact = match session {
        Some(sess) => tensor4all_core::select_indices_on_session(sess, tensor, &[], &[])
            .map_err(|err| PartitionedTreeTNError::tree(err.to_string()))?,
        None => tensor.clone(),
    };
    let mut new_indices = compact.indices().to_vec();
    new_indices.extend(attach_bonds);
    match kind {
        ScalarKind::F32 => {
            let vals = compact.with_dense_host_slice::<f32, _>(|s| s.to_vec())?;
            make_dense_tensor(new_indices, vals, on_session)
        }
        ScalarKind::F64 => {
            let vals = compact.with_dense_host_slice::<f64, _>(|s| s.to_vec())?;
            make_dense_tensor(new_indices, vals, on_session)
        }
        ScalarKind::C32 => {
            let vals =
                compact.with_dense_host_slice::<num_complex::Complex32, _>(|s| s.to_vec())?;
            make_dense_tensor(new_indices, vals, on_session)
        }
        ScalarKind::C64 => {
            let vals =
                compact.with_dense_host_slice::<num_complex::Complex64, _>(|s| s.to_vec())?;
            make_dense_tensor(new_indices, vals, on_session)
        }
    }
}

/// Find the bond index connecting nodes `a` and `b` in `data`, if any.
fn bond_between<V>(data: &TreeTN<IdxTensor, V>, a: &V, b: &V) -> Option<DynIndex>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let edge = data.edge_between(a, b)?;
    data.bond_index(edge).cloned()
}

/// Return the canonical ordered pair `(min, max)` for an undirected edge.
fn edge_key<V: Ord + Clone>(a: &V, b: &V) -> (V, V) {
    if a <= b {
        (a.clone(), b.clone())
    } else {
        (b.clone(), a.clone())
    }
}

/// Derive `TruncationOptions` from `ContractionOptions`.
fn truncation_options_from_contraction(options: &ContractionOptions) -> TruncationOptions {
    let mut trunc = TruncationOptions::default();
    if let Some(max_dim) = options.max_bond_dim {
        trunc = trunc.with_max_bond_dim(max_dim);
    }
    if let Some(policy) = options.svd_policy {
        trunc = trunc.with_svd_policy(policy);
    }
    trunc
}

/// Fast-path contraction when at least one operand has implicit-identity nodes.
///
/// Returns `Ok(None)` only when explicit-session admission refuses an operand
/// tensor so the caller can fall back to the exact session contraction path.
/// Otherwise returns `Ok(Some((contracted_tree, output_implicit_nodes)))`.
pub(crate) fn try_contract_implicit_identity_pair<V>(
    left: &SubDomainTreeTN<V>,
    right: &SubDomainTreeTN<V>,
    center: &V,
    options: &ContractionOptions,
    exact_unit_bonds: bool,
    mut session: Option<&mut Session<'_>>,
) -> Result<Option<ImplicitContractionResult<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut node_names = left.data().node_names();
    node_names.sort();

    // Enforce explicit-session admission on every non-implicit tensor of both operands.
    // Implicit nodes are never read or materialized.
    if session.is_some() {
        for name in &node_names {
            if !left.is_implicit_identity(name) {
                let idx = left.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let tensor = left
                    .data()
                    .tensor(idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
                if !admits_on_session(tensor) {
                    return Ok(None);
                }
            }
            if !right.is_implicit_identity(name) {
                let idx = right.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let tensor = right
                    .data()
                    .tensor(idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
                if !admits_on_session(tensor) {
                    return Ok(None);
                }
            }
        }
    }

    // Determine output implicit-identity set: a node is implicit iff BOTH operands are implicit.
    let mut out_implicit = BTreeSet::new();
    for name in &node_names {
        if left.is_implicit_identity(name) && right.is_implicit_identity(name) {
            out_implicit.insert(name.clone());
        }
    }

    // Build adjacency list from `left.data()` (same topology as `right.data()`).
    let mut neighbors: BTreeMap<V, Vec<V>> = BTreeMap::new();
    for name in &node_names {
        let mut adj: Vec<V> = left.data().site_index_network().neighbors(name).collect();
        adj.sort();
        neighbors.insert(name.clone(), adj);
    }

    // Freshen ALL internal bond indices of `right` up front so no internal bond
    // of `right` can ever alias any internal bond of `left` (e.g. self-contraction
    // or cross-edge aliasing).
    let mut right_fresh_bonds: BTreeMap<(V, V), DynIndex> = BTreeMap::new();
    let mut fused_edge_bonds: BTreeMap<(V, V), DynIndex> = BTreeMap::new();
    let mut edge_cross_bond: BTreeMap<(V, V), DynIndex> = BTreeMap::new();

    for u in &node_names {
        for v in &neighbors[u] {
            if u >= v {
                continue;
            }
            let key = edge_key(u, v);
            let br = bond_between(right.data(), u, v)
                .ok_or_else(|| PartitionedTreeTNError::tree("missing right bond index"))?;
            right_fresh_bonds.insert(key.clone(), DynIndex::new_dyn(br.dim));

            let l_u = !left.is_implicit_identity(u);
            let l_v = !left.is_implicit_identity(v);
            let r_u = !right.is_implicit_identity(u);
            let r_v = !right.is_implicit_identity(v);

            if (l_u && r_u) && (l_v && r_v) {
                let bl = bond_between(left.data(), u, v)
                    .ok_or_else(|| PartitionedTreeTNError::tree("missing left bond index"))?;
                let dim = bl
                    .dim
                    .checked_mul(br.dim)
                    .ok_or(PartitionedTreeTNError::VolumeOverflow)?;
                fused_edge_bonds.insert(key, DynIndex::new_dyn(dim));
            } else if (l_u && !r_u && !l_v && r_v) || (!l_u && r_u && l_v && !r_v) {
                let bl = bond_between(left.data(), u, v)
                    .ok_or_else(|| PartitionedTreeTNError::tree("missing left bond index"))?;
                edge_cross_bond.insert(key, bl);
            }
        }
    }

    let mut out_tensors: Vec<IdxTensor> = Vec::with_capacity(node_names.len());
    for name in &node_names {
        let l_imp = left.is_implicit_identity(name);
        let r_imp = right.is_implicit_identity(name);

        let tensor = match (l_imp, r_imp) {
            (true, true) => {
                let l_idx = left.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let mut t = left
                    .data()
                    .tensor(l_idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                    .clone();
                for nb in &neighbors[name] {
                    if !right.is_implicit_identity(nb) && left.is_implicit_identity(nb) {
                        let key = edge_key(name, nb);
                        let bl = bond_between(left.data(), name, nb).ok_or_else(|| {
                            PartitionedTreeTNError::tree("missing left bond index")
                        })?;
                        let fresh_br = right_fresh_bonds.get(&key).ok_or_else(|| {
                            PartitionedTreeTNError::tree("missing fresh right bond")
                        })?;
                        t = t.replaceind(&bl, fresh_br)?;
                    }
                }
                t
            }
            (true, false) => {
                let r_idx = right.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let mut t = right
                    .data()
                    .tensor(r_idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                    .clone();
                for nb in &neighbors[name] {
                    let key = edge_key(name, nb);
                    let br = bond_between(right.data(), name, nb)
                        .ok_or_else(|| PartitionedTreeTNError::tree("missing right bond index"))?;
                    if let Some(cross_bond) = edge_cross_bond.get(&key) {
                        t = t.replaceind(&br, cross_bond)?;
                    } else {
                        let fresh_br = right_fresh_bonds.get(&key).ok_or_else(|| {
                            PartitionedTreeTNError::tree("missing fresh right bond")
                        })?;
                        t = t.replaceind(&br, fresh_br)?;
                    }
                }
                t
            }
            (false, true) => {
                let l_idx = left.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                left.data()
                    .tensor(l_idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                    .clone()
            }
            (false, false) => {
                let l_idx = left.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let r_idx = right.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let l_tensor = left
                    .data()
                    .tensor(l_idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
                let mut r_tensor = right
                    .data()
                    .tensor(r_idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                    .clone();

                let mut l_drop = Vec::new();
                let mut r_drop = Vec::new();
                let mut to_fuse: Vec<(DynIndex, DynIndex, DynIndex)> = Vec::new();

                for nb in &neighbors[name] {
                    let nb_l_imp = left.is_implicit_identity(nb);
                    let nb_r_imp = right.is_implicit_identity(nb);
                    let key = edge_key(name, nb);
                    let br = bond_between(right.data(), name, nb)
                        .ok_or_else(|| PartitionedTreeTNError::tree("missing right bond index"))?;
                    let fresh_br = right_fresh_bonds
                        .get(&key)
                        .ok_or_else(|| PartitionedTreeTNError::tree("missing fresh right bond"))?;
                    if let Some(new_bond) = fused_edge_bonds.get(&key) {
                        let bl = bond_between(left.data(), name, nb).ok_or_else(|| {
                            PartitionedTreeTNError::tree("missing left bond index")
                        })?;
                        r_tensor = r_tensor.replaceind(&br, fresh_br)?;
                        to_fuse.push((bl, fresh_br.clone(), new_bond.clone()));
                    } else if nb_l_imp && !nb_r_imp {
                        let bl = bond_between(left.data(), name, nb).ok_or_else(|| {
                            PartitionedTreeTNError::tree("missing left bond index")
                        })?;
                        l_drop.push(bl);
                        r_tensor = r_tensor.replaceind(&br, fresh_br)?;
                    } else {
                        r_drop.push(br);
                    }
                }

                let l_squeezed =
                    squeeze_dim1_indices(l_tensor, &l_drop, session.as_deref_mut(), "contract")?;
                let r_squeezed =
                    squeeze_dim1_indices(&r_tensor, &r_drop, session.as_deref_mut(), "contract")?;
                let mut contracted =
                    contract_local_pair(&l_squeezed, &r_squeezed, session.as_deref_mut())?;

                for (bl, fresh_br, new_bond) in to_fuse {
                    contracted = fuse_local_indices(
                        &contracted,
                        &[bl, fresh_br],
                        new_bond,
                        session.as_deref_mut(),
                    )?;
                }
                contracted
            }
        };
        out_tensors.push(tensor);
    }

    let mut tree = TreeTN::from_tensors(out_tensors, node_names)?;
    let out_implicit_opt = if out_implicit.is_empty() {
        None
    } else {
        Some(out_implicit)
    };

    // Apply truncation per `options` when not exempt as a unit-bond partition pair.
    // `options.method` is intentionally not consulted on this implicit-identity path:
    // touched nodes are contracted exactly and truncated under `max_bond_dim`/`svd_policy`.
    // Single unit-bond contributions exceeding `max_bond_dim` on touched/explicit
    // internal edges are truncated in group accumulation so multi-contribution
    // groups are never double-truncated before summation.
    let needs_truncation =
        !exact_unit_bonds || (left.max_bond_dim() > 1 && right.max_bond_dim() > 1);
    if needs_truncation
        && (options.max_bond_dim.is_some() || options.svd_policy.is_some())
        && tree.link_dims().into_iter().any(|d| d > 1)
    {
        let trunc_opts = truncation_options_from_contraction(options);
        if let Some(ref imp_set) = out_implicit_opt {
            tree = truncate_explicit_components(
                &tree, imp_set, center, trunc_opts, session, "contract",
            )?;
        } else if !left.has_implicit_identity_nodes() && right.has_implicit_identity_nodes() {
            let touched: BTreeSet<V> = tree
                .node_names()
                .into_iter()
                .filter(|n| !right.is_implicit_identity(n))
                .collect();
            truncate_touched_region(
                &mut tree,
                left.data(),
                &touched,
                center,
                trunc_opts,
                session,
            )?;
        } else if left.has_implicit_identity_nodes() && !right.has_implicit_identity_nodes() {
            let touched: BTreeSet<V> = tree
                .node_names()
                .into_iter()
                .filter(|n| !left.is_implicit_identity(n))
                .collect();
            truncate_touched_region(
                &mut tree,
                right.data(),
                &touched,
                center,
                trunc_opts,
                session,
            )?;
        } else {
            match session {
                Some(sess) => tree.truncate_mut_on_session([center.clone()], trunc_opts, sess)?,
                None => tree.truncate_mut([center.clone()], trunc_opts)?,
            }
        }
    }

    Ok(Some((tree, out_implicit_opt)))
}

/// Check whether any internal edge with both endpoints in `region` has bond
/// dimension strictly greater than `cap`.
fn region_exceeds_cap<V>(tree: &TreeTN<IdxTensor, V>, region: &BTreeSet<V>, cap: usize) -> bool
where
    V: Clone + Hash + Eq + Send + Sync + Debug + Ord,
{
    for u in region {
        for v in region {
            if u < v {
                if let Some(edge) = tree.edge_between(u, v) {
                    if let Some(bond) = tree.bond_index(edge) {
                        if bond.dim > cap {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Apply targeted implicit-identity truncation to a single unit-bond
/// contribution when any touched/explicit internal edge exceeds
/// `options.max_bond_dim`, leaving already-bounded touched edges zero-SVD
/// even when untouched edges exceed `max_bond_dim`.
pub(crate) fn truncate_single_unit_bond_implicit_identity<V>(
    single: &mut SubDomainTreeTN<V>,
    left: &SubDomainTreeTN<V>,
    right: &SubDomainTreeTN<V>,
    center: &V,
    options: &ContractionOptions,
    mut session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug + Ord,
{
    let Some(cap) = options.max_bond_dim else {
        return Ok(());
    };
    let remask = |tree: TreeTN<IdxTensor, V>,
                  projector: &Projector,
                  session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>|
     -> Result<TreeTN<IdxTensor, V>> {
        if projector.is_empty() {
            return Ok(tree);
        }
        match session {
            Some(sess) => super::rebuild_masked_tree_on_session(&tree, projector, sess),
            None => super::rebuild_masked_tree(&tree, projector),
        }
    };
    let trunc_opts = truncation_options_from_contraction(options);
    if let Some(imp_set) = single.implicit_identity_nodes().cloned() {
        let explicit: BTreeSet<V> = single
            .data()
            .node_names()
            .into_iter()
            .filter(|n| !imp_set.contains(n))
            .collect();
        if !region_exceeds_cap(single.data(), &explicit, cap) {
            return Ok(());
        }
        let tree = truncate_explicit_components(
            single.data(),
            &imp_set,
            center,
            trunc_opts,
            session.as_deref_mut(),
            "contract",
        )?;
        let tree = remask(tree, single.projector(), session)?;
        single.replace_data_preserving_implicit(tree)?;
        return Ok(());
    }
    if !left.has_implicit_identity_nodes() && right.has_implicit_identity_nodes() {
        let touched: BTreeSet<V> = single
            .data()
            .node_names()
            .into_iter()
            .filter(|n| !right.is_implicit_identity(n))
            .collect();
        if !region_exceeds_cap(single.data(), &touched, cap) {
            return Ok(());
        }
        let mut tree = single.data().clone();
        truncate_touched_region(
            &mut tree,
            left.data(),
            &touched,
            center,
            trunc_opts,
            session.as_deref_mut(),
        )?;
        let tree = remask(tree, single.projector(), session)?;
        single.replace_data_preserving_implicit(tree)?;
        return Ok(());
    }
    if left.has_implicit_identity_nodes() && !right.has_implicit_identity_nodes() {
        let touched: BTreeSet<V> = single
            .data()
            .node_names()
            .into_iter()
            .filter(|n| !left.is_implicit_identity(n))
            .collect();
        if !region_exceeds_cap(single.data(), &touched, cap) {
            return Ok(());
        }
        let mut tree = single.data().clone();
        truncate_touched_region(
            &mut tree,
            right.data(),
            &touched,
            center,
            trunc_opts,
            session.as_deref_mut(),
        )?;
        let tree = remask(tree, single.projector(), session)?;
        single.replace_data_preserving_implicit(tree)?;
        return Ok(());
    }
    if single.max_bond_dim() > cap {
        match session {
            Some(sess) => single.truncate_on_session(center, trunc_opts, sess)?,
            None => single.truncate(center, trunc_opts)?,
        }
    }
    Ok(())
}

/// Build an identity matrix tensor of `kind` on `(s0, s1)` with the given dim-1 bonds.
fn identity_matrix_tensor(
    s0: &DynIndex,
    s1: &DynIndex,
    bonds: Vec<DynIndex>,
    kind: ScalarKind,
    on_session: bool,
) -> Result<IdxTensor> {
    if s0.dim != s1.dim {
        return Err(PartitionedTreeTNError::SiteIndexMismatch);
    }
    let d = s0.dim;
    let mut indices = vec![s0.clone(), s1.clone()];
    indices.extend(bonds);
    match kind {
        ScalarKind::F32 => {
            let mut vals = vec![0.0_f32; d * d];
            for i in 0..d {
                vals[i + i * d] = 1.0_f32;
            }
            make_dense_tensor(indices, vals, on_session)
        }
        ScalarKind::F64 => {
            let mut vals = vec![0.0_f64; d * d];
            for i in 0..d {
                vals[i + i * d] = 1.0_f64;
            }
            make_dense_tensor(indices, vals, on_session)
        }
        ScalarKind::C32 => {
            let mut vals = vec![num_complex::Complex32::new(0.0, 0.0); d * d];
            for i in 0..d {
                vals[i + i * d] = num_complex::Complex32::new(1.0, 0.0);
            }
            make_dense_tensor(indices, vals, on_session)
        }
        ScalarKind::C64 => {
            let mut vals = vec![num_complex::Complex64::new(0.0, 0.0); d * d];
            for i in 0..d {
                vals[i + i * d] = num_complex::Complex64::new(1.0, 0.0);
            }
            make_dense_tensor(indices, vals, on_session)
        }
    }
}

/// Build a 1-element site-free scalar `1` tensor of `kind` with the given dim-1 bonds.
fn scalar_one_tensor(
    bonds: Vec<DynIndex>,
    kind: ScalarKind,
    on_session: bool,
) -> Result<IdxTensor> {
    match kind {
        ScalarKind::F32 => make_dense_tensor(bonds, vec![1.0_f32], on_session),
        ScalarKind::F64 => make_dense_tensor(bonds, vec![1.0_f64], on_session),
        ScalarKind::C32 => make_dense_tensor(
            bonds,
            vec![num_complex::Complex32::new(1.0, 0.0)],
            on_session,
        ),
        ScalarKind::C64 => make_dense_tensor(
            bonds,
            vec![num_complex::Complex64::new(1.0, 0.0)],
            on_session,
        ),
    }
}

/// Return whether `scalar` is an identity no-op for `kind` (real 1.0, never
/// silently dropping a complex-scalar promotion on a real multi-node patch).
fn is_identity_scalar_for_kind(scalar: &AnyScalar, kind: ScalarKind) -> bool {
    let real_kind = matches!(kind, ScalarKind::F32 | ScalarKind::F64);
    if real_kind && scalar.is_complex() {
        return false;
    }
    scalar.real() == 1.0 && scalar.imag() == 0.0
}

/// Scale an implicit-identity `SubDomainTreeTN` by `scalar`, scaling only one
/// explicit node (keeping all implicit-identity nodes as scalar `1`).
///
/// If all nodes are implicit and `scalar != 1`, node 0 is promoted to an
/// explicit 0-site scalar `[scalar]` node so its value is never ignored.
pub(crate) fn scale_implicit_identity_patch<V>(
    patch: &SubDomainTreeTN<V>,
    scalar: AnyScalar,
    session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_explicit_tensors_admitted(patch, operation)?;
    let mut node_names = patch.data().node_names();
    node_names.sort();
    let explicit_target = node_names.iter().find(|n| !patch.is_implicit_identity(n));
    let kind = patch.scalar_kind()?.ok_or(PartitionedTreeTNError::Empty)?;
    let (target_name, drop_from_implicit) = match explicit_target {
        Some(name) => (name, false),
        None => {
            if is_identity_scalar_for_kind(&scalar, kind) {
                return Ok(patch.clone());
            }
            (
                node_names.first().ok_or(PartitionedTreeTNError::Empty)?,
                true,
            )
        }
    };

    let mut data = patch.data().clone();
    let node_idx = data
        .node_index(target_name)
        .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
    let tensor = data
        .tensor(node_idx)
        .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
    let scaled = match session {
        Some(sess) => {
            let sub = TreeTN::from_tensors(vec![tensor.clone()], vec![target_name.clone()])?;
            let scaled_sub = sub.scale_on_session(scalar, sess)?;
            let sub_idx = scaled_sub.node_index(target_name).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            scaled_sub
                .tensor(sub_idx)
                .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                .clone()
        }
        None => {
            let sub = TreeTN::from_tensors(vec![tensor.clone()], vec![target_name.clone()])?;
            let scaled_sub = sub.scale(scalar)?;
            let sub_idx = scaled_sub.node_index(target_name).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            scaled_sub
                .tensor(sub_idx)
                .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                .clone()
        }
    };
    data.replace_tensor(node_idx, scaled)?;

    let mut out_implicit = patch.implicit_identity_nodes().cloned();
    if drop_from_implicit {
        if let Some(ref mut set) = out_implicit {
            set.remove(target_name);
            if set.is_empty() {
                out_implicit = None;
            }
        }
    }

    SubDomainTreeTN::from_masked_data_with_implicit(
        data,
        patch.projector().clone(),
        patch.budget_squared(),
        out_implicit,
    )
}

/// Conjugate an implicit-identity `SubDomainTreeTN`, conjugating only explicit
/// nodes (skipping implicit-identity nodes since `conj(1) = 1`).
pub(crate) fn conj_implicit_identity_patch<V>(
    patch: &SubDomainTreeTN<V>,
    mut session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_explicit_tensors_admitted(patch, operation)?;
    let mut data = patch.data().clone();
    let mut node_names = data.node_names();
    node_names.sort();
    for name in &node_names {
        if patch.is_implicit_identity(name) {
            continue;
        }
        let node_idx = data
            .node_index(name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let tensor = data
            .tensor(node_idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let conj_t = match session.as_deref_mut() {
            Some(sess) => tensor4all_core::conj_on_session(sess, tensor)?,
            None => tensor.conj(),
        };
        data.replace_tensor(node_idx, conj_t)?;
    }
    SubDomainTreeTN::from_masked_data_with_implicit(
        data,
        patch.projector().clone(),
        patch.budget_squared(),
        patch.implicit_identity_nodes().cloned(),
    )
}

/// Compute the minimal connected Steiner subtree spanning `terminals` in a tree.
///
/// Repeatedly prunes degree-1 leaves that are not in `terminals`.
fn steiner_subtree<V>(data: &TreeTN<IdxTensor, V>, terminals: &BTreeSet<V>) -> BTreeSet<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut active: BTreeSet<V> = data.node_names().into_iter().collect();
    let mut degree: BTreeMap<V, usize> = BTreeMap::new();
    let mut leaves: VecDeque<V> = VecDeque::new();
    for v in &active {
        let deg = data.site_index_network().neighbors(v).count();
        degree.insert(v.clone(), deg);
        if deg <= 1 && !terminals.contains(v) {
            leaves.push_back(v.clone());
        }
    }
    while let Some(leaf) = leaves.pop_front() {
        if !active.remove(&leaf) {
            continue;
        }
        for nb in data.site_index_network().neighbors(&leaf) {
            if active.contains(&nb) {
                if let Some(d) = degree.get_mut(&nb) {
                    *d = d.saturating_sub(1);
                    if *d <= 1 && !terminals.contains(&nb) {
                        leaves.push_back(nb);
                    }
                }
            }
        }
    }
    active
}

/// Compute `a * left + b * right` (or `left + right` when `scales` is `None`,
/// avoiding `AnyScalar` construction inside `Session` callbacks) for two
/// implicit-identity patches with the same topology, dtype, and projector.
///
/// Spans the minimal connected Steiner subtree `H` connecting `E_left ∪ E_right`.
/// Nodes in `V \ H` stay dim-1 implicit identity; bridge nodes in
/// `H \ (E_left ∪ E_right)` hold site-free scalar `1` before the sum and become
/// explicit site-free pass-through bond tensors after the sum.
pub(crate) fn axpby_implicit_identity_patches<V>(
    left: &SubDomainTreeTN<V>,
    right: &SubDomainTreeTN<V>,
    scales: Option<(AnyScalar, AnyScalar)>,
    mut session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_explicit_tensors_admitted(left, operation)?;
    ensure_explicit_tensors_admitted(right, operation)?;
    let on_session = session.is_some();
    let mut node_names = left.data().node_names();
    node_names.sort();
    let kind = left.scalar_kind()?.ok_or(PartitionedTreeTNError::Empty)?;

    let mut terminals = BTreeSet::new();
    for name in &node_names {
        if !left.is_implicit_identity(name) || !right.is_implicit_identity(name) {
            terminals.insert(name.clone());
        }
    }

    // If both are all-implicit, write the combined scalar directly into node 0
    // (without constructing AnyScalar on Session) and drop node 0 from `out_implicit`
    // unless the combined scalar is 1.
    if terminals.is_empty() {
        let (re, im, is_cplx) = match &scales {
            Some((a, b)) => (
                a.real() + b.real(),
                a.imag() + b.imag(),
                a.is_complex() || b.is_complex(),
            ),
            None => (2.0, 0.0, false),
        };
        let real_kind = matches!(kind, ScalarKind::F32 | ScalarKind::F64);
        if !is_cplx && re == 1.0 && im == 0.0 {
            return Ok(left.clone());
        }
        if real_kind && is_cplx && node_names.len() > 1 {
            return Err(PartitionedTreeTNError::DTypeMismatch {
                expected: if matches!(kind, ScalarKind::F32) {
                    "f32".to_string()
                } else {
                    "f64".to_string()
                },
                actual: "Complex64".to_string(),
            });
        }
        let n0 = &node_names[0];
        let mut data = left.data().clone();
        let idx0 = data
            .node_index(n0)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let bonds = data
            .tensor(idx0)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
            .indices()
            .to_vec();
        let new_t = match (kind, is_cplx) {
            (ScalarKind::F32, false) => make_dense_tensor(bonds, vec![re as f32], on_session)?,
            (ScalarKind::F64, false) => make_dense_tensor(bonds, vec![re], on_session)?,
            (ScalarKind::C32, _) | (ScalarKind::F32, true) => make_dense_tensor(
                bonds,
                vec![num_complex::Complex32::new(re as f32, im as f32)],
                on_session,
            )?,
            (ScalarKind::C64, _) | (ScalarKind::F64, true) => {
                make_dense_tensor(bonds, vec![num_complex::Complex64::new(re, im)], on_session)?
            }
        };
        data.replace_tensor(idx0, new_t)?;
        let mut out_implicit = left.implicit_identity_nodes().cloned();
        if let Some(ref mut set) = out_implicit {
            set.remove(n0);
            if set.is_empty() {
                out_implicit = None;
            }
        }
        return SubDomainTreeTN::from_masked_data_with_implicit(
            data,
            left.projector().clone(),
            left.budget_squared(),
            out_implicit,
        );
    }

    let span = steiner_subtree(left.data(), &terminals);
    let span_nodes: Vec<V> = span.iter().cloned().collect();
    let mut out_implicit = BTreeSet::new();
    for name in &node_names {
        if !span.contains(name) {
            out_implicit.insert(name.clone());
        }
    }

    // Build connected-subtree TreeTNs on `span_nodes` for left and right.
    let build_span_sub = |src: &SubDomainTreeTN<V>,
                          other: &SubDomainTreeTN<V>,
                          mut sess: Option<&mut Session<'_>>|
     -> Result<TreeTN<IdxTensor, V>> {
        let mut sub_tensors = Vec::with_capacity(span_nodes.len());
        for name in &span_nodes {
            let mut drop_bonds = Vec::new();
            let mut keep_bonds = Vec::new();
            for nb_name in src.data().site_index_network().neighbors(name) {
                let b_idx = bond_between(src.data(), name, &nb_name)
                    .ok_or_else(|| PartitionedTreeTNError::tree("missing bond index"))?;
                if out_implicit.contains(&nb_name) {
                    drop_bonds.push(b_idx);
                } else {
                    keep_bonds.push(b_idx);
                }
            }
            let tensor = if src.is_implicit_identity(name) {
                let other_sites = other.data().node_site_indices(name).unwrap_or_default();
                if other_sites.is_empty() {
                    // Bridge node or 0-site explicit scalar node: site-free scalar 1.
                    scalar_one_tensor(keep_bonds, kind, on_session)?
                } else if other_sites.len() == 2 {
                    identity_matrix_tensor(
                        &other_sites[0],
                        &other_sites[1],
                        keep_bonds,
                        kind,
                        on_session,
                    )?
                } else {
                    return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                        operation,
                        reason:
                            "implicit-identity union requires 0 or 2 site indices per explicit node",
                    });
                }
            } else {
                let idx = src.data().node_index(name).ok_or_else(|| {
                    PartitionedTreeTNError::tree("TreeTN node name has no node index")
                })?;
                let t = src
                    .data()
                    .tensor(idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
                squeeze_dim1_indices(t, &drop_bonds, sess.as_deref_mut(), operation)?
            };
            sub_tensors.push(tensor);
        }
        TreeTN::from_tensors(sub_tensors, span_nodes.clone()).map_err(PartitionedTreeTNError::from)
    };

    let sub_l = build_span_sub(left, right, session.as_deref_mut())?;
    let sub_r = build_span_sub(right, left, session.as_deref_mut())?;

    let summed_sub = match (session.as_deref_mut(), scales) {
        (Some(sess), Some((a, b))) => {
            let sl = sub_l.scale_on_session(a, sess)?;
            let sr = sub_r.scale_on_session(b, sess)?;
            TreeTN::exact_sum_on_session(&[&sl, &sr], SumEngine::Binary, sess)?.network
        }
        (Some(sess), None) => {
            TreeTN::exact_sum_on_session(&[&sub_l, &sub_r], SumEngine::Binary, sess)?.network
        }
        (None, Some((a, b))) => TreeTN::axpby(&sub_l, a, &sub_r, b)?,
        (None, None) => TreeTN::exact_sum(&[&sub_l, &sub_r], SumEngine::Binary)?.network,
    };

    // Reattach `out_implicit` nodes with fresh dim-1 bonds to their neighbors.
    let mut implicit_edge_bonds: HashMap<(V, V), DynIndex> = HashMap::new();
    for u in &node_names {
        for v in left.data().site_index_network().neighbors(u) {
            if u < &v && (out_implicit.contains(u) || out_implicit.contains(&v)) {
                implicit_edge_bonds.insert(edge_key(u, &v), DynIndex::new_dyn(1));
            }
        }
    }

    let out_kind = if let Some(n0) = span_nodes.first() {
        let idx = summed_sub
            .node_index(n0)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let t = summed_sub
            .tensor(idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        if t.is_c64() {
            ScalarKind::C64
        } else if t.is_c32() {
            ScalarKind::C32
        } else if t.is_f32() {
            ScalarKind::F32
        } else {
            ScalarKind::F64
        }
    } else {
        kind
    };

    let mut final_tensors = Vec::with_capacity(node_names.len());
    for name in &node_names {
        let mut attach_bonds = Vec::new();
        for nb_name in left.data().site_index_network().neighbors(name) {
            let key = edge_key(name, &nb_name);
            if let Some(b_idx) = implicit_edge_bonds.get(&key) {
                attach_bonds.push(b_idx.clone());
            }
        }
        if out_implicit.contains(name) {
            final_tensors.push(scalar_one_tensor(attach_bonds, out_kind, on_session)?);
        } else {
            let idx = summed_sub.node_index(name).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            let t = summed_sub
                .tensor(idx)
                .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
            final_tensors.push(attach_dim1_bonds(
                t,
                attach_bonds,
                out_kind,
                session.as_deref_mut(),
                operation,
            )?);
        }
    }

    let full_tree = TreeTN::from_tensors(final_tensors, node_names)?;
    let out_implicit_opt = if out_implicit.is_empty() {
        None
    } else {
        Some(out_implicit)
    };
    SubDomainTreeTN::from_masked_data_with_implicit(
        full_tree,
        left.projector().clone(),
        left.budget_squared(),
        out_implicit_opt,
    )
}

/// Find the node in `component` closest to `center` in the full tree `data`.
fn closest_node_in_component<V>(
    data: &TreeTN<IdxTensor, V>,
    center: &V,
    component: &BTreeSet<V>,
) -> V
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if component.contains(center) {
        return center.clone();
    }
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(center.clone());
    queue.push_back(center.clone());
    while let Some(curr) = queue.pop_front() {
        for nb in data.site_index_network().neighbors(&curr) {
            if component.contains(&nb) {
                return nb;
            }
            if visited.insert(nb.clone()) {
                queue.push_back(nb);
            }
        }
    }
    component
        .iter()
        .next()
        .cloned()
        .unwrap_or_else(|| center.clone())
}

/// Populate `ortho_towards` on the edges of `tree` to point toward `root`,
/// without reading or reallocating any node tensor. With `scope = Some(set)`
/// only edges with both endpoints in `set` are visited (`set` must contain
/// `root`); with `None` the whole tree is walked.
fn populate_ortho_towards_root<V>(
    tree: &mut TreeTN<IdxTensor, V>,
    root: &V,
    scope: Option<&BTreeSet<V>>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root.clone());
    queue.push_back(root.clone());
    let mut edges_to_set: Vec<(V, V)> = Vec::new();
    while let Some(curr) = queue.pop_front() {
        for nb in tree.site_index_network().neighbors(&curr) {
            if scope.is_none_or(|set| set.contains(&nb)) && visited.insert(nb.clone()) {
                edges_to_set.push((curr.clone(), nb.clone()));
                queue.push_back(nb);
            }
        }
    }
    for (parent, child) in edges_to_set {
        let edge = tree
            .edge_between(&parent, &child)
            .ok_or_else(|| PartitionedTreeTNError::tree("missing edge for ortho_towards"))?;
        tree.set_edge_ortho_towards(edge, Some(parent))?;
    }
    Ok(())
}

/// Truncate only the touched edges of `tree` after contracting a full state
/// `full_state` with an implicit-identity operator whose explicit support is
/// `touched`.
///
/// Nodes inside the convex hull of `full_state`'s existing unitary canonical
/// region and `touched` are re-canonicalized and written back as a whole, so
/// hull nodes the target selection never touched may be rewritten. Nodes
/// outside that hull are never read, factorized, or reallocated. When `full_state` is already unitary-canonicalized, one QR
/// pass over that minimal convex hull establishes a single canonical center
/// inside each touched component, followed by a two-site `LocalUpdateSweepPlan`
/// truncation sweep restricted strictly to that component's internal edges.
fn truncate_touched_region<V>(
    tree: &mut TreeTN<IdxTensor, V>,
    full_state: &TreeTN<IdxTensor, V>,
    touched: &BTreeSet<V>,
    center: &V,
    options: TruncationOptions,
    mut session: Option<&mut Session<'_>>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Partition `touched` into connected components that have at least one
    // internal edge with bond dim > 1.
    let mut visited = BTreeSet::new();
    let mut active_components: Vec<BTreeSet<V>> = Vec::new();
    for name in touched {
        if !visited.insert(name.clone()) {
            continue;
        }
        let mut comp = BTreeSet::new();
        let mut queue = VecDeque::new();
        comp.insert(name.clone());
        queue.push_back(name.clone());
        while let Some(curr) = queue.pop_front() {
            for nb in tree.site_index_network().neighbors(&curr) {
                if touched.contains(&nb) && visited.insert(nb.clone()) {
                    comp.insert(nb.clone());
                    queue.push_back(nb);
                }
            }
        }
        if comp.len() >= 2 {
            let has_bond_gt_1 = comp.iter().any(|u| {
                tree.site_index_network().neighbors(u).any(|v| {
                    comp.contains(&v) && bond_between(tree, u, &v).is_some_and(|b| b.dim > 1)
                })
            });
            if has_bond_gt_1 {
                active_components.push(comp);
            }
        }
    }

    if active_components.is_empty() {
        return Ok(());
    }

    let mut current_region: BTreeSet<V> =
        if full_state.canonical_form() == Some(CanonicalForm::Unitary)
            && !full_state.canonical_region().is_empty()
        {
            full_state.canonical_region().iter().cloned().collect()
        } else {
            // Input state is not unitary-canonicalized: establish a single
            // unitary center at the first touched component with one forced QR
            // pass (a non-forced pass may skip on a matching form tag and leave
            // a non-isometric center).
            let initial_root = closest_node_in_component(tree, center, &active_components[0]);
            match session.as_deref_mut() {
                Some(sess) => tree.canonicalize_mut_on_session(
                    [initial_root.clone()],
                    CanonicalizationOptions::forced(),
                    sess,
                )?,
                None => tree
                    .canonicalize_mut([initial_root.clone()], CanonicalizationOptions::forced())?,
            }
            [initial_root].into_iter().collect()
        };

    for (comp_idx, comp) in active_components.iter().enumerate() {
        let local_root = closest_node_in_component(tree, center, comp);

        let mut dirty = current_region.clone();
        if comp_idx == 0 {
            // Include all touched nodes (other components and single-node
            // touched components) in the first QR pass so every node outside
            // `local_root` is unitary-isometric before any SVD truncation.
            // For a single connected touched component, `touched == comp`.
            dirty.extend(touched.iter().cloned());
        } else {
            dirty.extend(comp.iter().cloned());
        }
        let hull = steiner_subtree(tree, &dirty);

        if hull.len() > 1 {
            let hull_nodes: Vec<V> = hull.iter().cloned().collect();
            let mut sub = tree.extract_subtree(&hull_nodes)?;
            match session.as_deref_mut() {
                Some(sess) => sub.canonicalize_mut_on_session(
                    [local_root.clone()],
                    CanonicalizationOptions::forced(),
                    sess,
                )?,
                None => {
                    sub.canonicalize_mut([local_root.clone()], CanonicalizationOptions::forced())?
                }
            }
            tree.replace_subtree(&hull_nodes, &sub)?;
        }

        tree.set_canonical_region([local_root.clone()])?;
        tree.set_canonical_form(Some(CanonicalForm::Unitary));
        // Scoped to the hull (which contains `comp` and `local_root`): the
        // sweep only needs the component's edges, so no per-component
        // whole-tree walk.
        populate_ortho_towards_root(tree, &local_root, Some(&hull))?;

        let comp_nodes: Vec<V> = comp.iter().cloned().collect();
        let comp_sub = tree.extract_subtree(&comp_nodes)?;
        let plan =
            LocalUpdateSweepPlan::from_treetn(&comp_sub, &local_root, 2).ok_or_else(|| {
                PartitionedTreeTNError::tree("failed to build targeted truncation sweep plan")
            })?;

        match session.as_deref_mut() {
            Some(sess) => {
                let mut updater =
                    SessionTruncateUpdater::new(options.max_bond_dim(), options.svd_policy(), sess);
                apply_local_update_sweep(tree, &plan, &mut updater)?;
            }
            None => {
                let mut updater =
                    TruncateUpdater::new(options.max_bond_dim(), options.svd_policy());
                apply_local_update_sweep(tree, &plan, &mut updater)?;
            }
        }

        current_region = [local_root].into_iter().collect();
    }

    // Nodes outside every hull are original input nodes that were already
    // isometric toward the old region, hence toward the final center; record
    // that once for the whole tree (metadata only, no tensor access).
    if let Some(final_root) = current_region.iter().next() {
        populate_ortho_towards_root(tree, final_root, None)?;
    }

    Ok(())
}

/// Truncate only the connected explicit components whose internal bond dim > 1,
/// leaving every implicit-identity `[1]` node completely untouched.
fn truncate_explicit_components<V>(
    data: &TreeTN<IdxTensor, V>,
    implicit: &BTreeSet<V>,
    center: &V,
    options: TruncationOptions,
    mut session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut node_names = data.node_names();
    node_names.sort();
    let explicit_set: BTreeSet<V> = node_names
        .iter()
        .filter(|n| !implicit.contains(*n))
        .cloned()
        .collect();

    // Partition `explicit_set` into connected components.
    let mut visited = BTreeSet::new();
    let mut components: Vec<BTreeSet<V>> = Vec::new();
    for name in &explicit_set {
        if !visited.insert(name.clone()) {
            continue;
        }
        let mut comp = BTreeSet::new();
        let mut queue = VecDeque::new();
        comp.insert(name.clone());
        queue.push_back(name.clone());
        while let Some(curr) = queue.pop_front() {
            for nb in data.site_index_network().neighbors(&curr) {
                if explicit_set.contains(&nb) && visited.insert(nb.clone()) {
                    comp.insert(nb.clone());
                    queue.push_back(nb);
                }
            }
        }
        components.push(comp);
    }

    let mut updated_tensors: BTreeMap<V, IdxTensor> = BTreeMap::new();
    for comp in components {
        if comp.len() <= 1 {
            continue;
        }
        // Check whether any internal edge of `comp` has bond dim > 1.
        let has_bond_gt_1 = comp.iter().any(|u| {
            data.site_index_network()
                .neighbors(u)
                .any(|v| comp.contains(&v) && bond_between(data, u, &v).is_some_and(|b| b.dim > 1))
        });
        if !has_bond_gt_1 {
            continue;
        }

        let comp_nodes: Vec<V> = comp.iter().cloned().collect();
        let mut sub_tensors = Vec::with_capacity(comp_nodes.len());
        let mut boundary_bonds: BTreeMap<V, Vec<DynIndex>> = BTreeMap::new();
        for u in &comp_nodes {
            let mut drop = Vec::new();
            for nb in data.site_index_network().neighbors(u) {
                if !comp.contains(&nb) {
                    if let Some(b) = bond_between(data, u, &nb) {
                        drop.push(b);
                    }
                }
            }
            let idx = data.node_index(u).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            let t = data
                .tensor(idx)
                .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
            sub_tensors.push(squeeze_dim1_indices(
                t,
                &drop,
                session.as_deref_mut(),
                operation,
            )?);
            boundary_bonds.insert(u.clone(), drop);
        }

        let mut sub_tree = TreeTN::from_tensors(sub_tensors, comp_nodes.clone())?;
        let local_center = closest_node_in_component(data, center, &comp);
        match session.as_deref_mut() {
            Some(sess) => sub_tree.truncate_mut_on_session([local_center], options, sess)?,
            None => sub_tree.truncate_mut([local_center], options)?,
        }

        for u in &comp_nodes {
            let idx = sub_tree.node_index(u).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            let t = sub_tree
                .tensor(idx)
                .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
            let kind = if t.is_c64() {
                ScalarKind::C64
            } else if t.is_c32() {
                ScalarKind::C32
            } else if t.is_f32() {
                ScalarKind::F32
            } else {
                ScalarKind::F64
            };
            let drop = boundary_bonds.remove(u).unwrap_or_default();
            let restored = attach_dim1_bonds(t, drop, kind, session.as_deref_mut(), operation)?;
            updated_tensors.insert(u.clone(), restored);
        }
    }

    if updated_tensors.is_empty() {
        return Ok(data.clone());
    }

    let mut final_tensors = Vec::with_capacity(node_names.len());
    for name in &node_names {
        if let Some(t) = updated_tensors.remove(name) {
            final_tensors.push(t);
        } else {
            let idx = data.node_index(name).ok_or_else(|| {
                PartitionedTreeTNError::tree("TreeTN node name has no node index")
            })?;
            final_tensors.push(
                data.tensor(idx)
                    .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?
                    .clone(),
            );
        }
    }
    TreeTN::from_tensors(final_tensors, node_names).map_err(PartitionedTreeTNError::from)
}

/// Truncate an implicit-identity `SubDomainTreeTN` in place, operating only on
/// explicit connected components with bond dim > 1 and preserving
/// `implicit_identity_nodes` untouched.
pub(crate) fn truncate_implicit_identity_patch<V>(
    patch: &mut SubDomainTreeTN<V>,
    center: &V,
    options: TruncationOptions,
    mut session: Option<&mut Session<'_>>,
    operation: &'static str,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_explicit_tensors_admitted(patch, operation)?;
    if patch.max_bond_dim() <= 1 {
        return Ok(());
    }
    let Some(implicit) = patch.implicit_identity_nodes().cloned() else {
        return Ok(());
    };
    let data = truncate_explicit_components(
        patch.data(),
        &implicit,
        center,
        options,
        session.as_deref_mut(),
        operation,
    )?;
    let masked = match session {
        Some(sess) => rebuild_masked_tree_on_session(&data, patch.projector(), sess)?,
        None => rebuild_masked_tree(&data, patch.projector())?,
    };
    patch.replace_data_preserving_implicit(masked)
}
