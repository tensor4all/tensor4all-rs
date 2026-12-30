//! Eagerly projected TreeTN subdomains.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt::Debug;
use std::hash::Hash;

pub(crate) mod implicit_identity;

use crate::error::{PartitionedTreeTNError, Result};
use crate::partitioned_tree_tn::{ApproximateGroupSum, GroupSum, GroupSumMethod};
use crate::projector::Projector;
use tensor4all_core::{
    default_svd_truncation_policy, validate_svd_truncation_options, AnyScalar, DynIndex, IdxTensor,
    IndexLike, SingularValueMeasure, SvdTruncationOptionsError, SvdTruncationPolicy, TagSetLike,
    TensorElement, TensorIndex, ThresholdScale,
};
use tensor4all_treetn::{
    contraction::{self, ContractionMethod, ContractionOptions, ContractionTopology},
    FitOptions, PerAddCutoff, SiteIndexNetwork, SumEngine, TreeTN, TruncationOptions,
    TruncationReport,
};

/// A TreeTN together with the projector defining its subdomain.
///
/// The stored TreeTN is always eagerly masked. Every original site axis is
/// retained, and values outside the projector are zero. When the projector is
/// non-empty, rebuilding from masked local tensors clears canonical and
/// orthogonality metadata; when the projector is empty, canonical metadata on
/// the stored TreeTN is preserved.
///
/// Operations that rewrite the stored tensors numerically keep that invariant:
/// construction masks exactly, strict addition and the exact sum place the
/// masked blocks of their terms unchanged, and the operations that
/// canonicalize or truncate (`truncate`, `truncate_on_session`, and the pair
/// contraction) mask every projected site again before they store the result,
/// because rounding residue would otherwise reach the off-projector entries.
///
/// `V` names TreeTN nodes. The tensor storage is intentionally fixed to
/// [`IdxTensor`] because projection uses its differentiable `mask_index` API.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::TreeTN;
/// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
///
/// let site = DynIndex::new_dyn(2);
/// let tensor = IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?;
/// let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
/// let subdomain = SubDomainTreeTN::new(
///     tree,
///     Projector::from_pairs([(site.clone(), 1)])?,
/// )?;
///
/// assert_eq!(subdomain.node_count(), 1);
/// assert_eq!(subdomain.data().tensor(subdomain.data().node_index(&0).unwrap())
///     .unwrap().to_vec::<f64>()?, vec![0.0, 4.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct SubDomainTreeTN<V = usize>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    data: TreeTN<IdxTensor, V>,
    projector: Projector,
    budget_squared: Option<f64>,
    order_key: PatchOrderKey<V>,
    implicit_identity_nodes: Option<BTreeSet<V>>,
}

/// A crate-internal probe result; reports remain owned by the TreeTN layer.
#[derive(Debug)]
// INVARIANT: a probe returns the completed patch by value, without an extra heap allocation.
#[allow(clippy::large_enum_variant)]
pub(crate) enum SubDomainContractionOutcome<V: Clone + Hash + Eq + Send + Sync + Debug> {
    Completed(SubDomainTreeTN<V>),
    Saturated,
}

// This type cannot contain a DynIndex or its allocation ID. Content is not part
// of it: the digest is only needed where two keys tie, and it is computed there.
pub(crate) type PatchOrderKey<V> = (
    Vec<(V, usize, Vec<String>, usize, i64)>,
    Vec<(V, usize)>,
    Vec<(V, usize, usize)>,
);

#[cfg(test)]
pub(crate) static LANE_SCALAR_PREFACTOR_FAST_PATHS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Scalar-prefactor fast-path hits on serial `contract_pair`, thread-isolated
    /// so parallel test execution never races on exact-count assertions.
    pub(crate) static SCALAR_PREFACTOR_FAST_PATHS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Content digests computed for ordering, so a test can assert that an input
    /// without metadata ties computes none.
    pub(crate) static CONTENT_DIGEST_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };

    /// Exact sums built (a single term counts as one), so a test can assert
    /// that a refused group sum leaves no other group built first.
    pub(crate) static EXACT_SUMS_BUILT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };

    /// Calls to [`SubDomainTreeTN::validate_invariants`] on the current thread,
    /// so tests can assert deterministically that `replace_selected` validates
    /// only the replaced patches rather than the whole partition.
    pub(crate) static VALIDATE_INVARIANTS_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Fixed seed of the patch digest fold.
///
/// It is unrelated to `IdxTensor::content_digest`'s seed: the patch fold only
/// has to fold per-node digests reproducibly.
const PATCH_DIGEST_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Fold one 64-bit word into the patch digest state.
///
/// The patch digest only has to be reproducible across processes and builds, so
/// it carries its own fixed mix instead of borrowing an unstable `Hasher`. The
/// word is added rather than XORed for the reason `IdxTensor::content_digest`
/// documents: an XOR step is linear over GF(2), so paired bit flips between two
/// inputs cancel.
fn mix_digest(state: u64, word: u64) -> u64 {
    let mixed = state.wrapping_add(word).wrapping_mul(0x0000_0100_0000_01b3);
    mixed ^ (mixed >> 32)
}

/// Content digest of every node tensor, folded in sorted node-name order.
///
/// `names` must be the patch's sorted node names, so two patches the signature
/// component already matches fold the same nodes in the same order.
///
/// Each node contributes its leg roles before its payload: which physical axis
/// is a site index and which is an internal bond, with the bond's labels and
/// dimension. Without that, two networks over the same site indices whose node
/// tensors carry the same buffer under a different leg order would share a
/// digest while being different networks. Bond allocation ids are not hashed.
fn tree_content_digest<V>(data: &TreeTN<IdxTensor, V>, names: &[V]) -> Option<u64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut state = PATCH_DIGEST_SEED;
    for name in names {
        let node = data.node_index(name)?;
        let tensor = data.tensor(node)?;
        let site_indices = data.node_site_indices(name).unwrap_or_default();
        for index in tensor.indices() {
            let mut tags: Vec<_> = index.tags.iter().collect();
            tags.sort();
            let is_site = u64::from(site_indices.contains(index));
            state = mix_digest(state, is_site);
            state = mix_digest(state, index.dim as u64);
            state = mix_digest(state, index.plev as u64);
            state = mix_digest(state, tags.len() as u64);
            for tag in tags {
                for byte in tag.as_bytes() {
                    state = mix_digest(state, u64::from(*byte));
                }
            }
        }
        state = mix_digest(state, tensor.content_digest()?);
    }
    Some(state)
}

/// Sort patches by their metadata key, then re-order what ties on it by content.
///
/// The first pass sorts on the metadata comparator alone. Every run of two or
/// more items that compare equal is then re-sorted by content digest, so a
/// metadata tie is broken by payload content while a run of one item is left
/// alone.
///
/// The digest is a linear pass over a patch's payload, so this is what keeps
/// ordering free when nothing ties: an input without metadata ties never calls
/// `digest`. Items that also compare equal on content keep their relative order,
/// and that last case is numerically inert for a sum.
pub(crate) fn sort_by_patch_order<T>(
    items: &mut Vec<T>,
    compare: impl Fn(&T, &T) -> Ordering,
    digest: impl Fn(&T) -> Option<u64>,
) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&left, &right| compare(&items[left], &items[right]));
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len()
            && compare(&items[order[end]], &items[order[start]]) == Ordering::Equal
        {
            end += 1;
        }
        if end - start > 1 {
            // One digest per item of the run, and stable, so content-identical
            // items keep the input order.
            order[start..end].sort_by_cached_key(|&index| digest(&items[index]));
        }
        start = end;
    }
    // `order` is a permutation of `0..items.len()`: sorting never drops or
    // duplicates an index.
    let mut slots: Vec<Option<T>> = std::mem::take(items).into_iter().map(Some).collect();
    for index in order {
        items.extend(slots[index].take());
    }
}

/// Build the patch ordering key from a patch's own data and projector.
fn build_order_key<V>(data: &TreeTN<IdxTensor, V>, projector: &Projector) -> PatchOrderKey<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut names = data.node_names();
    names.sort();
    let mut signature = Vec::new();
    let mut labels = Vec::new();
    let mut coordinates = Vec::new();
    for name in &names {
        for (axis, index) in data
            .node_site_indices(name)
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let mut tags: Vec<_> = index.tags.iter().collect();
            tags.sort();
            signature.push((name.clone(), axis, tags, index.dim, index.plev));
            labels.push((name.clone(), axis));
            if let Some(value) = projector.get(index) {
                coordinates.push((name.clone(), axis, value));
            }
        }
    }
    (signature, labels, coordinates)
}

impl<V> SubDomainTreeTN<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Return the eagerly projected TreeTN by immutable reference.
    pub fn data(&self) -> &TreeTN<IdxTensor, V> {
        &self.data
    }

    /// Return the projector by immutable reference.
    pub fn projector(&self) -> &Projector {
        &self.projector
    }

    /// Consume the subdomain and return its eagerly projected TreeTN.
    pub fn into_data(self) -> TreeTN<IdxTensor, V> {
        self.data
    }

    /// Return the number of TreeTN nodes.
    pub fn node_count(&self) -> usize {
        self.data.node_count()
    }

    /// Return whether the TreeTN has no nodes.
    pub fn is_empty(&self) -> bool {
        self.data.node_count() == 0
    }

    /// Return all full site indices, including every axis on every node.
    ///
    /// Nodes appear in the stored TreeTN's node order and each node's axes in
    /// its tensor's leg order ([`TreeTN::node_site_indices`]), the same order
    /// as the TreeTN's `external_indices()`. Full index equality, rather than
    /// ID-only equality, is used by the stored network and projector.
    pub fn all_indices(&self) -> Vec<DynIndex> {
        self.data
            .node_names()
            .into_iter()
            .flat_map(|name| self.data.node_site_indices(&name).unwrap_or_default())
            .collect()
    }

    /// Return the TreeTN site-index network describing node topology and site axes.
    pub fn site_index_network(&self) -> &SiteIndexNetwork<V, DynIndex> {
        self.data.site_index_network()
    }

    /// Return whether `index` is fixed by this subdomain projector.
    pub fn is_projected_at(&self, index: &DynIndex) -> bool {
        self.projector.is_projected_at(index)
    }

    fn validate_projector(&self, projector: &Projector) -> Result<()>
    where
        V: Ord,
    {
        validate_projector_against_data(&self.data, projector)
    }
}

impl<V> SubDomainTreeTN<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Return the largest internal bond dimension, or one for a bondless tree.
    pub fn max_bond_dim(&self) -> usize {
        self.data.link_dims().into_iter().fold(1, usize::max)
    }

    pub(crate) fn validate_invariants(&self) -> Result<()> {
        #[cfg(test)]
        VALIDATE_INVARIANTS_CALLS.with(|count| count.set(count.get() + 1));
        validate_data(&self.data)?;
        self.validate_projector(&self.projector)?;
        if let Some(budget_squared) = self.budget_squared {
            validate_budget_squared(budget_squared)?;
        }
        if let Some(ref implicit) = self.implicit_identity_nodes {
            implicit_identity::validate_implicit_identity_nodes(&self.data, implicit)?;
        }
        Ok(())
    }

    /// Order patches by index signature, then by their own projector
    /// coordinates in logical labels.
    ///
    /// This is the metadata key alone. Content is not part of it because
    /// fingerprinting a payload costs a linear pass; callers order by content
    /// only inside a metadata tie, through [`sort_by_patch_order`] and
    /// [`Self::content_digest`].
    pub(crate) fn patch_order_key(&self) -> &PatchOrderKey<V> {
        &self.order_key
    }

    /// Content digest of this patch's payloads, for breaking metadata ties.
    ///
    /// Covers every node tensor in sorted node-name order, each preceded by that
    /// node's leg roles and canonical bond labels, and each node's own payload
    /// bit patterns. `None` when a payload cannot be read without materializing
    /// it, in which case the patch keeps its metadata order.
    pub(crate) fn content_digest(&self) -> Option<u64> {
        #[cfg(test)]
        CONTENT_DIGEST_CALLS.with(|count| count.set(count.get() + 1));
        let mut names = self.data.node_names();
        names.sort();
        tree_content_digest(&self.data, &names)
    }

    /// Content digest of this patch followed by `other`, for ordering a patch
    /// pair as one item.
    pub(crate) fn paired_content_digest(&self, other: &Self) -> Option<u64> {
        Some(mix_digest(
            mix_digest(PATCH_DIGEST_SEED, self.content_digest()?),
            other.content_digest()?,
        ))
    }

    pub(crate) fn budget_squared(&self) -> Option<f64> {
        self.budget_squared
    }

    pub(crate) fn with_budget_squared(mut self, budget_squared: f64) -> Result<Self> {
        validate_budget_squared(budget_squared)?;
        self.budget_squared = Some(budget_squared);
        Ok(self)
    }

    /// Drop any inherited absolute budget metadata.
    ///
    /// Used when a stage truncates with a relative policy instead, so a later
    /// consumer cannot mistake a stale absolute budget for the active rule.
    pub(crate) fn without_budget_squared(mut self) -> Self {
        self.budget_squared = None;
        self
    }

    pub(crate) fn scalar_kind(&self) -> Result<Option<ScalarKind>> {
        validate_data(&self.data)
    }

    pub(crate) fn from_masked_data(
        data: TreeTN<IdxTensor, V>,
        projector: Projector,
        budget_squared: Option<f64>,
    ) -> Result<Self> {
        Self::from_masked_data_with_implicit(data, projector, budget_squared, None)
    }

    pub(crate) fn from_masked_data_with_implicit(
        data: TreeTN<IdxTensor, V>,
        projector: Projector,
        budget_squared: Option<f64>,
        implicit_identity_nodes: Option<BTreeSet<V>>,
    ) -> Result<Self> {
        validate_data(&data)?;
        validate_projector_against_data(&data, &projector)?;
        if let Some(budget_squared) = budget_squared {
            validate_budget_squared(budget_squared)?;
        }
        let implicit_identity_nodes = match implicit_identity_nodes {
            Some(set) if !set.is_empty() => {
                implicit_identity::validate_implicit_identity_nodes(&data, &set)?;
                Some(set)
            }
            _ => None,
        };
        let order_key = build_order_key(&data, &projector);
        debug_assert!(
            !std::any::type_name::<PatchOrderKey<()>>().contains(std::any::type_name::<DynIndex>())
        );
        debug_assert_eq!(
            order_key.2.len(),
            projector.len(),
            "key must use logical coordinates, never DynIndex IDs"
        );
        Ok(Self {
            data,
            projector,
            budget_squared,
            order_key,
            implicit_identity_nodes,
        })
    }

    pub(crate) fn replace_data_preserving_implicit(
        &mut self,
        data: TreeTN<IdxTensor, V>,
    ) -> Result<()> {
        validate_data(&data)?;
        validate_projector_against_data(&data, &self.projector)?;
        if let Some(ref implicit) = self.implicit_identity_nodes {
            implicit_identity::validate_implicit_identity_nodes(&data, implicit)?;
        }
        self.order_key = build_order_key(&data, &self.projector);
        self.data = data;
        Ok(())
    }

    /// Construct an eagerly projected subdomain from a TreeTN and projector.
    ///
    /// The input topology must be one connected acyclic TreeTN. Every
    /// projector index must match a full site-index identity in the TreeTN;
    /// coordinates are checked against the TreeTN dimension, not merely the
    /// dimension carried by the projector key. All nodes must use one
    /// supported homogeneous `IdxTensor` scalar dtype.
    ///
    /// Construction masks each selected local tensor with
    /// [`IdxTensor::mask_index`], retains all site axes, and rebuilds the
    /// TreeTN when the projector is non-empty (clearing canonical metadata);
    /// when the projector is empty, the input TreeTN and its canonical
    /// metadata are preserved. It never materializes the full network.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for a zero-node input or
    /// [`PartitionedTreeTNError::InvalidTopology`] for a non-tree input,
    /// [`PartitionedTreeTNError::DTypeMismatch`] for mixed
    /// node dtypes, [`PartitionedTreeTNError::ProjectorIndexNotFound`] for an
    /// absent full site identity,
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for an
    /// invalid coordinate, or a typed backend/TreeTN error when local masking
    /// or rebuilding fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let subdomain = SubDomainTreeTN::new(
    ///     tree,
    ///     Projector::from_pairs([(site.clone(), 0)])?,
    /// )?;
    /// assert_eq!(subdomain.projector().get(&site), Some(0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(data: TreeTN<IdxTensor, V>, projector: Projector) -> Result<Self> {
        let _ = validate_data(&data)?;
        validate_projector_against_data(&data, &projector)?;
        let data = rebuild_masked_tree(&data, &projector)?;
        Self::from_masked_data(data, projector, None)
    }

    /// Construct an eagerly masked subdomain on a caller-held explicit `Session`,
    /// without entering the process-global execution backend.
    ///
    /// Constructs a `SubDomainTreeTN` on an explicit `session`, matching
    /// [`Self::new`] on dense host tensors without gradient tracking (a strict
    /// subset: structured/diagonal, AD-tracked, and device-resident operands
    /// are refused on `session`).
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for a zero-node input or
    /// [`PartitionedTreeTNError::InvalidTopology`] for a non-tree input,
    /// [`PartitionedTreeTNError::DTypeMismatch`] or
    /// [`PartitionedTreeTNError::UnsupportedDType`] for invalid node dtypes,
    /// [`PartitionedTreeTNError::ProjectorIndexNotFound`] for an absent full
    /// site identity, [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`]
    /// for an invalid coordinate, [`PartitionedTreeTNError::TensorStorage`] or
    /// [`PartitionedTreeTNError::TensorConstruction`] when local masking fails
    /// (including when a projected tensor is refused by `Session` admission,
    /// such as structured/diagonal, AD-tracked, or device-resident operands),
    /// or [`PartitionedTreeTNError::TreeTN`] when rebuilding the TreeTN fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    /// let subdomain = SubDomainTreeTN::new_on_session(
    ///     tree,
    ///     Projector::from_pairs([(site.clone(), 0)])?,
    ///     &mut session,
    /// )?;
    /// assert_eq!(subdomain.projector().get(&site), Some(0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new_on_session(
        data: TreeTN<IdxTensor, V>,
        projector: Projector,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        let _ = validate_data(&data)?;
        validate_projector_against_data(&data, &projector)?;
        let data = rebuild_masked_tree_on_session(&data, &projector, session)?;
        Self::from_masked_data(data, projector, None)
    }

    /// Construct a subdomain with an empty projector.
    ///
    /// Because the projector is empty, no local masking is required and
    /// canonical and orthogonality metadata present on the input TreeTN are
    /// preserved.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::Empty`] for a zero-node input or
    /// [`PartitionedTreeTNError::InvalidTopology`] for a non-tree input,
    /// [`PartitionedTreeTNError::DTypeMismatch`] or
    /// [`PartitionedTreeTNError::UnsupportedDType`] for invalid node dtypes,
    /// [`PartitionedTreeTNError::TensorStorage`] or
    /// [`PartitionedTreeTNError::TensorConstruction`] when rebuilding fails,
    /// and [`PartitionedTreeTNError::TreeTN`] for other TreeTN validation errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![2.0_f64, 3.0])?],
    ///     vec![0usize],
    /// )?;
    /// let subdomain = SubDomainTreeTN::from_treetn(tree)?;
    /// assert!(subdomain.projector().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_treetn(data: TreeTN<IdxTensor, V>) -> Result<Self> {
        Self::new(data, Projector::new())
    }

    /// Apply compatible new restrictions and return another eagerly masked value.
    ///
    /// Existing restrictions are already represented in `self.data`, so only
    /// newly added projector entries are sent through `mask_index`. A
    /// conflicting projector returns `Ok(None)` without changing `self`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorIndexNotFound`] or
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for invalid
    /// restrictions, [`PartitionedTreeTNError::TensorStorage`] or
    /// [`PartitionedTreeTNError::TensorConstruction`] when masking fails, and
    /// [`PartitionedTreeTNError::TreeTN`] when site-space validation or rebuilding
    /// the TreeTN fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![left.clone(), right.clone()],
    ///         vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let source = SubDomainTreeTN::new(tree, Projector::from_pairs([(left.clone(), 0)])?)?;
    /// let result = source.project(&Projector::from_pairs([(right.clone(), 1)])?)?;
    /// let result = result.ok_or("conflicting projector")?;
    /// assert_eq!(result.projector().get(&left), Some(0));
    /// assert_eq!(result.projector().get(&right), Some(1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn project(&self, projector: &Projector) -> Result<Option<Self>> {
        self.validate_projector(projector)?;
        let Some(merged_projector) = self.projector.intersection(projector) else {
            return Ok(None);
        };
        self.validate_projector(&merged_projector)?;

        let mut additions = Projector::new();
        for (index, &value) in projector.iter() {
            if self.projector.get(index) != Some(value) {
                additions.insert(index.clone(), value)?;
            }
        }

        let data = rebuild_masked_tree(&self.data, &additions)?;
        Self::from_masked_data_with_implicit(
            data,
            merged_projector,
            self.budget_squared,
            self.implicit_identity_nodes.clone(),
        )
        .map(Some)
    }

    /// Project this subdomain onto `projector` on a caller-owned explicit `Session`.
    ///
    /// Projects a `SubDomainTreeTN` on an explicit `session`, matching
    /// [`Self::project`] on dense host tensors without gradient tracking (a
    /// strict subset: structured/diagonal, AD-tracked, and device-resident
    /// operands are refused on `session`). A conflicting projector returns
    /// `Ok(None)` without changing `self`.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorIndexNotFound`] or
    /// [`PartitionedTreeTNError::ProjectorCoordinateOutOfBounds`] for invalid
    /// restrictions, [`PartitionedTreeTNError::TensorStorage`] or
    /// [`PartitionedTreeTNError::TensorConstruction`] when local masking fails
    /// (including when a projected tensor is refused by `Session` admission,
    /// such as structured/diagonal, AD-tracked, or device-resident operands),
    /// and [`PartitionedTreeTNError::TreeTN`] when site-space validation or
    /// rebuilding the TreeTN fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{Projector, SubDomainTreeTN};
    /// use tensor4all_tensorbackend::explicit::Session;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![left.clone(), right.clone()],
    ///         vec![1.0_f64, 2.0, 3.0, 4.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    /// let source = SubDomainTreeTN::new_on_session(
    ///     tree,
    ///     Projector::from_pairs([(left.clone(), 0)])?,
    ///     &mut session,
    /// )?;
    /// let result = source.project_on_session(
    ///     &Projector::from_pairs([(right.clone(), 1)])?,
    ///     &mut session,
    /// )?;
    /// let result = result.ok_or("conflicting projector")?;
    /// assert_eq!(result.projector().get(&left), Some(0));
    /// assert_eq!(result.projector().get(&right), Some(1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn project_on_session(
        &self,
        projector: &Projector,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Option<Self>> {
        self.validate_projector(projector)?;
        let Some(merged_projector) = self.projector.intersection(projector) else {
            return Ok(None);
        };
        self.validate_projector(&merged_projector)?;

        let mut additions = Projector::new();
        for (index, &value) in projector.iter() {
            if self.projector.get(index) != Some(value) {
                additions.insert(index.clone(), value)?;
            }
        }

        let data = rebuild_masked_tree_on_session(&self.data, &additions, session)?;
        Self::from_masked_data_with_implicit(
            data,
            merged_projector,
            self.budget_squared,
            self.implicit_identity_nodes.clone(),
        )
        .map(Some)
    }

    /// Add two subdomains with the same projector using strict TreeTN addition.
    ///
    /// The stored TreeTNs are already eagerly masked, so this method performs no
    /// projector pass. The result retains every site axis and the left budget
    /// metadata.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ProjectorMismatch`] when the projector
    /// keys differ, [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when
    /// one operand carries implicit-identity nodes and the other is a full patch,
    /// [`PartitionedTreeTNError::TopologyMismatch`] or
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when the TreeTN structures
    /// differ, [`PartitionedTreeTNError::DTypeMismatch`] for mixed scalar dtypes,
    /// or [`PartitionedTreeTNError::TreeTN`] for strict addition failures.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_treetn::TreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let make = |values| {
    ///     TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], values)?],
    ///         vec![0usize],
    ///     )
    /// };
    /// let left = SubDomainTreeTN::from_treetn(make(vec![1.0_f64, 2.0])?)?;
    /// let right = SubDomainTreeTN::from_treetn(make(vec![3.0_f64, 4.0])?)?;
    /// let sum = left.add(&right)?;
    /// let node = sum.data().node_index(&0).ok_or("missing node")?;
    /// assert_eq!(sum.data().tensor(node).ok_or("missing tensor")?.to_vec::<f64>()?,
    ///            vec![4.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.has_implicit_identity_nodes() != other.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "add",
                reason: "cannot add an implicit-identity patch with a full patch",
            });
        }
        if self.has_implicit_identity_nodes() {
            self.validate_invariants()?;
            other.validate_invariants()?;
            implicit_identity::ensure_compatible_implicit_structure(self, other)?;
            ensure_same_dtype(self.scalar_kind()?, other.scalar_kind()?)?;
            if self.projector != other.projector {
                return Err(PartitionedTreeTNError::ProjectorMismatch);
            }
            return implicit_identity::axpby_implicit_identity_patches(
                self, other, None, None, "add",
            );
        }
        Self::exact_sum(&[self, other], SumEngine::Binary)
    }

    /// Add two subdomains with the same projector on a caller-owned explicit `Session`.
    ///
    /// Multi-node trees without implicit-identity nodes use the session's
    /// block-diagonal direct sum; implicit-identity patches keep their
    /// structured summation path. A single-node tree sums with
    /// [`tensor4all_core::axpby_on_session`], which aligns the axes and sums
    /// the compact host payloads, so no call enters the process-global
    /// execution backend.
    pub(crate) fn add_on_session(
        &self,
        other: &Self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        if self.has_implicit_identity_nodes() != other.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "add",
                reason: "cannot add an implicit-identity patch with a full patch",
            });
        }
        if self.has_implicit_identity_nodes() {
            self.validate_invariants()?;
            other.validate_invariants()?;
            implicit_identity::ensure_compatible_implicit_structure(self, other)?;
            ensure_same_dtype(self.scalar_kind()?, other.scalar_kind()?)?;
            if self.projector != other.projector {
                return Err(PartitionedTreeTNError::ProjectorMismatch);
            }
            return implicit_identity::axpby_implicit_identity_patches(
                self,
                other,
                None,
                Some(session),
                "exact_sum",
            );
        }
        let terms = [self, other];
        let first = Self::validate_sum_terms(&terms)?;
        if first.node_count() != 1 {
            return Self::exact_sum_checked_on_session(&terms, SumEngine::Binary, session);
        }
        let node_names = first.data.node_names();
        let name = &node_names[0];
        let lhs_idx = self
            .data
            .node_index(name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let rhs_idx = other
            .data
            .node_index(name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let lhs = self
            .data
            .tensor(lhs_idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let rhs = other
            .data
            .tensor(rhs_idx)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;

        // `axpby_on_session` aligns `rhs` to `lhs`'s index order and publishes
        // both operands as compact host storage on `session`, so the sum never
        // enters the process-global backend.
        let one = || tensor4all_core::AnyScalar::new_real(1.0);
        let sum_tensor = tensor4all_core::axpby_on_session(session, lhs, one(), rhs, one())
            .map_err(|err| PartitionedTreeTNError::tree(err.to_string()))?;
        let tree = TreeTN::from_tensors(vec![sum_tensor], node_names)?;
        Self::from_masked_data(tree, first.projector.clone(), first.budget_squared)
    }

    /// Sum subdomains with one projector exactly, building the sum with the
    /// method `engine` chooses ([`TreeTN::exact_sum`]).
    ///
    /// Every term is checked as [`add`](Self::add) checks its operands: valid
    /// invariants, the tree structure and dtype of `terms[0]`, and an equal
    /// projector key. The stored TreeTNs are already eagerly masked, so the
    /// sum is masked as well; it keeps `terms[0]`'s budget metadata. A single
    /// term is returned as a clone. Which method ran is not reported; the
    /// routines that sum patches document that.
    pub(crate) fn exact_sum(terms: &[&Self], engine: SumEngine) -> Result<Self> {
        let first = Self::validate_sum_terms(terms)?;
        if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
            return Self::exact_sum_checked(terms, engine);
        }
        Self::build_exact_sum(first, terms, engine)
    }

    /// Validate and build an exact sum on the caller's explicit session.
    pub(crate) fn exact_sum_on_session(
        terms: &[&Self],
        engine: SumEngine,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        Self::validate_sum_terms(terms)?;
        Self::exact_sum_checked_on_session(terms, engine, session)
    }

    /// [`exact_sum`](Self::exact_sum), refused before anything is allocated
    /// when [`ensure_exact_sum_within`](Self::ensure_exact_sum_within) refuses
    /// it.
    ///
    /// A single term is returned as a clone without a check: it is already
    /// held. `operation` names the caller in the error.
    pub(crate) fn exact_sum_within(
        terms: &[&Self],
        engine: SumEngine,
        limit_bytes: usize,
        operation: &'static str,
    ) -> Result<Self> {
        let first = Self::validate_sum_terms(terms)?;
        if terms.len() > 1 {
            Self::check_sum_size(terms, limit_bytes, operation)?;
        }
        if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
            return Self::exact_sum_checked(terms, engine);
        }
        Self::build_exact_sum(first, terms, engine)
    }

    /// Return [`PartitionedTreeTNError::GroupSumLimit`] when the estimated
    /// size of the exact sum of `terms`
    /// ([`TreeTN::estimate_exact_sum_bytes`]) exceeds `limit_bytes`.
    ///
    /// The terms are first checked as [`exact_sum`](Self::exact_sum) checks
    /// them. Only metadata is read, so a routine that sums several groups can
    /// check every group before building any. Fewer than two terms pass
    /// without a check: a single term is already held. `operation` names the
    /// caller in the error.
    pub(crate) fn ensure_exact_sum_within(
        terms: &[&Self],
        limit_bytes: usize,
        operation: &'static str,
    ) -> Result<()> {
        if terms.len() < 2 {
            return Ok(());
        }
        Self::validate_sum_terms(terms)?;
        Self::check_sum_size(terms, limit_bytes, operation)
    }

    /// [`exact_sum`](Self::exact_sum) of terms that
    /// [`ensure_exact_sum_within`](Self::ensure_exact_sum_within) has accepted,
    /// without checking them a second time.
    ///
    /// Terms that were not checked first and cannot be summed still fail, in
    /// [`TreeTN::exact_sum`], with a TreeTN error instead of the typed mismatch
    /// error [`exact_sum`](Self::exact_sum) returns.
    pub(crate) fn exact_sum_checked(terms: &[&Self], engine: SumEngine) -> Result<Self> {
        let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
        if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
            let mut acc = (*first).clone();
            for term in &terms[1..] {
                acc = acc.add(term)?;
            }
            return Ok(acc);
        }
        Self::build_exact_sum(first, terms, engine)
    }

    /// [`exact_sum_checked`](Self::exact_sum_checked) executed on a caller-owned
    /// explicit [`Session`](tensor4all_tensorbackend::explicit::Session) so no
    /// node addition or direct sum enters the process-global backend.
    pub(crate) fn exact_sum_checked_on_session(
        terms: &[&Self],
        engine: SumEngine,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
        if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
            let mut acc = (*first).clone();
            for term in &terms[1..] {
                acc = acc.add_on_session(term, session)?;
            }
            return Ok(acc);
        }
        #[cfg(test)]
        EXACT_SUMS_BUILT.with(|count| count.set(count.get() + 1));
        let data: Vec<_> = terms.iter().map(|term| &term.data).collect();
        let network = TreeTN::exact_sum_on_session(&data, engine, session)
            .map_err(PartitionedTreeTNError::from)?
            .network;
        ensure_same_tree_structure(&first.data, &network)?;
        Self::from_masked_data(network, first.projector.clone(), first.budget_squared)
    }

    /// Return [`PartitionedTreeTNError::GroupSumLimit`] when the estimated
    /// size of the group sum (or pairwise seed) of `terms` exceeds
    /// `limit_bytes`. `operation` names the caller in the error.
    pub(crate) fn ensure_group_sum_within(
        terms: &[&Self],
        group_sum: GroupSum,
        truncation: TruncationOptions,
        limit_bytes: usize,
        operation: &'static str,
    ) -> Result<()> {
        if terms.len() < 2 {
            return Ok(());
        }
        Self::validate_sum_terms(terms)?;
        match (group_sum.method_for(terms.len()), truncation.max_bond_dim()) {
            (GroupSumMethod::Exact(_), _) | (_, None) => {
                Self::check_sum_size(terms, limit_bytes, operation)
            }
            (GroupSumMethod::Approximate(_), Some(cap)) => {
                if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
                    return Self::check_sum_size(terms, limit_bytes, operation);
                }
                Self::check_pairwise_seed_size(terms, cap, limit_bytes, operation)
            }
        }
    }

    /// Estimate the peak per-step pairwise seed size in bytes when every
    /// intermediate add is truncated to at most `max_bond_dim`.
    fn check_pairwise_seed_size(
        terms: &[&Self],
        max_bond_dim: usize,
        limit_bytes: usize,
        operation: &'static str,
    ) -> Result<()> {
        let first = &terms[0].data;
        let mut estimated_bytes = 0usize;
        for node_name in first.node_names() {
            let site_prod: usize = first
                .site_space(&node_name)
                .map(|sites| {
                    sites
                        .iter()
                        .fold(1usize, |acc, idx| acc.saturating_mul(idx.dim()))
                })
                .unwrap_or(1);
            let mut bond_prod = 1usize;
            for neighbor in first.site_index_network().neighbors(&node_name) {
                let mut sum_bond = 0usize;
                let mut max_term_bond = 0usize;
                for term in terms {
                    let dim = term
                        .data
                        .edge_between(&node_name, &neighbor)
                        .and_then(|e| term.data.bond_index(e))
                        .map(|idx| idx.dim())
                        .unwrap_or(1);
                    sum_bond = sum_bond.saturating_add(dim);
                    max_term_bond = max_term_bond.max(dim);
                }
                let bounded_bond = sum_bond.min(max_bond_dim.max(max_term_bond).saturating_mul(2));
                bond_prod = bond_prod.saturating_mul(bounded_bond);
            }
            let node_bytes = site_prod.saturating_mul(bond_prod).saturating_mul(16);
            estimated_bytes = estimated_bytes.saturating_add(node_bytes);
        }
        if estimated_bytes > limit_bytes {
            return Err(PartitionedTreeTNError::GroupSumLimit {
                operation,
                terms: terms.len(),
                estimated_bytes,
                limit_bytes,
            });
        }
        Ok(())
    }

    /// Sum validated `terms` using `group_sum`, resolved for their number, and
    /// `truncation` (serial path). `operation` names the caller in the errors.
    pub(crate) fn sum_group_checked(
        terms: &[&Self],
        center: &V,
        group_sum: GroupSum,
        truncation: TruncationOptions,
        operation: &'static str,
    ) -> Result<Self> {
        match group_sum.method_for(terms.len()) {
            GroupSumMethod::Exact(engine) => {
                let mut combined = Self::exact_sum_checked(terms, engine)?;
                combined.truncate(center, truncation)?;
                Ok(combined)
            }
            GroupSumMethod::Approximate(ApproximateGroupSum::Pairwise { order }) => {
                let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
                if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
                    let mut combined = Self::exact_sum_checked(terms, SumEngine::Binary)?;
                    combined.truncate(center, truncation)?;
                    return Ok(combined);
                }
                let data: Vec<_> = terms.iter().map(|term| &term.data).collect();
                let per_add = Self::group_sum_per_add(center, truncation, operation)?;
                let network = TreeTN::pairwise_sum(&data, order, Some(per_add))
                    .map_err(PartitionedTreeTNError::from)?;
                ensure_same_tree_structure(&first.data, &network)?;
                let masked = rebuild_masked_tree(&network, &first.projector)?;
                Self::from_masked_data(masked, first.projector.clone(), first.budget_squared)
            }
            GroupSumMethod::Approximate(ApproximateGroupSum::FitWithPairwiseSeed {
                order,
                sweeps,
            }) => {
                let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
                if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
                    let mut combined = Self::exact_sum_checked(terms, SumEngine::Binary)?;
                    combined.truncate(center, truncation)?;
                    return Ok(combined);
                }
                let owned_data: Vec<_> = terms.iter().map(|term| term.data.clone()).collect();
                let per_add = Self::group_sum_per_add(center, truncation, operation)?;
                let fit_opts = Self::group_sum_fit_options(truncation, sweeps);
                let network =
                    TreeTN::fit_sum_with_pairwise_seed(&owned_data, order, per_add, fit_opts)
                        .map_err(PartitionedTreeTNError::from)?
                        .network;
                ensure_same_tree_structure(&first.data, &network)?;
                let masked = rebuild_masked_tree(&network, &first.projector)?;
                Self::from_masked_data(masked, first.projector.clone(), first.budget_squared)
            }
        }
    }

    /// [`sum_group_checked`](Self::sum_group_checked) executed on a
    /// caller-owned explicit [`Session`](tensor4all_tensorbackend::explicit::Session)
    /// so no operation enters the process-global backend.
    pub(crate) fn sum_group_checked_on_session(
        terms: &[&Self],
        center: &V,
        group_sum: GroupSum,
        truncation: TruncationOptions,
        operation: &'static str,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Self> {
        match group_sum.method_for(terms.len()) {
            GroupSumMethod::Exact(engine) => {
                let mut combined = Self::exact_sum_checked_on_session(terms, engine, session)?;
                combined.truncate_on_session(center, truncation, session)?;
                Ok(combined)
            }
            GroupSumMethod::Approximate(ApproximateGroupSum::Pairwise { order }) => {
                let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
                if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
                    let mut combined =
                        Self::exact_sum_checked_on_session(terms, SumEngine::Binary, session)?;
                    combined.truncate_on_session(center, truncation, session)?;
                    return Ok(combined);
                }
                let data: Vec<_> = terms.iter().map(|term| &term.data).collect();
                let per_add = Self::group_sum_per_add(center, truncation, operation)?;
                let network = TreeTN::pairwise_sum_on_session(&data, order, Some(per_add), session)
                    .map_err(PartitionedTreeTNError::from)?;
                ensure_same_tree_structure(&first.data, &network)?;
                let masked = rebuild_masked_tree_on_session(&network, &first.projector, session)?;
                Self::from_masked_data(masked, first.projector.clone(), first.budget_squared)
            }
            GroupSumMethod::Approximate(ApproximateGroupSum::FitWithPairwiseSeed {
                order,
                sweeps,
            }) => {
                let first = terms.first().ok_or(PartitionedTreeTNError::Empty)?;
                if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
                    let mut combined =
                        Self::exact_sum_checked_on_session(terms, SumEngine::Binary, session)?;
                    combined.truncate_on_session(center, truncation, session)?;
                    return Ok(combined);
                }
                let owned_data: Vec<_> = terms.iter().map(|term| term.data.clone()).collect();
                let per_add = Self::group_sum_per_add(center, truncation, operation)?;
                let fit_opts = Self::group_sum_fit_options(truncation, sweeps);
                let network = TreeTN::fit_sum_with_pairwise_seed_on_session(
                    &owned_data,
                    order,
                    per_add,
                    fit_opts,
                    session,
                )
                .map_err(PartitionedTreeTNError::from)?
                .network;
                ensure_same_tree_structure(&first.data, &network)?;
                let masked = rebuild_masked_tree_on_session(&network, &first.projector, session)?;
                Self::from_masked_data(masked, first.projector.clone(), first.budget_squared)
            }
        }
    }

    /// Compare the estimated size of the exact sum of validated `terms` with
    /// `limit_bytes`.
    fn check_sum_size(terms: &[&Self], limit_bytes: usize, operation: &'static str) -> Result<()> {
        if terms.iter().any(|t| t.has_implicit_identity_nodes()) {
            // Conservative estimate for implicit-identity sums whose explicit supports may differ.
            let max_elems: usize = terms
                .iter()
                .map(|t| {
                    t.data
                        .node_names()
                        .iter()
                        .filter_map(|n| t.data.node_index(n).and_then(|i| t.data.tensor(i)))
                        .map(|ten| ten.indices().iter().map(|idx| idx.dim).product::<usize>())
                        .sum::<usize>()
                })
                .max()
                .unwrap_or(0);
            let estimated_bytes = max_elems
                .saturating_mul(16)
                .saturating_mul(terms.len())
                .saturating_mul(terms.len());
            if estimated_bytes > limit_bytes {
                return Err(PartitionedTreeTNError::GroupSumLimit {
                    operation,
                    terms: terms.len(),
                    estimated_bytes,
                    limit_bytes,
                });
            }
            return Ok(());
        }
        let data: Vec<_> = terms.iter().map(|term| &term.data).collect();
        let estimated_bytes = TreeTN::estimate_exact_sum_bytes(&data)?;
        if estimated_bytes > limit_bytes {
            return Err(PartitionedTreeTNError::GroupSumLimit {
                operation,
                terms: terms.len(),
                estimated_bytes,
                limit_bytes,
            });
        }
        Ok(())
    }

    /// Check every term of an exact sum as [`add`](Self::add) checks its
    /// operands and return the first.
    fn validate_sum_terms<'a>(terms: &[&'a Self]) -> Result<&'a Self> {
        let (first, rest) = terms.split_first().ok_or(PartitionedTreeTNError::Empty)?;
        first.validate_invariants()?;
        let first_kind = first.scalar_kind()?;
        let any_implicit = terms.iter().any(|t| t.has_implicit_identity_nodes());
        let all_implicit = terms.iter().all(|t| t.has_implicit_identity_nodes());
        if any_implicit && !all_implicit {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "exact_sum",
                reason: "cannot sum an implicit-identity patch with a full patch",
            });
        }
        for term in rest {
            term.validate_invariants()?;
            if any_implicit {
                implicit_identity::ensure_compatible_implicit_structure(first, term)?;
            } else {
                ensure_same_tree_structure(&first.data, &term.data)?;
            }
            ensure_same_dtype(first_kind, term.scalar_kind()?)?;
            if first.projector != term.projector {
                return Err(PartitionedTreeTNError::ProjectorMismatch);
            }
        }
        Ok(first)
    }

    /// Build the exact sum of validated `terms`, whose first term is `first`.
    fn build_exact_sum(first: &Self, terms: &[&Self], engine: SumEngine) -> Result<Self> {
        #[cfg(test)]
        EXACT_SUMS_BUILT.with(|count| count.set(count.get() + 1));
        let data: Vec<_> = terms.iter().map(|term| &term.data).collect();
        let network = TreeTN::exact_sum(&data, engine)
            .map_err(PartitionedTreeTNError::from)?
            .network;
        ensure_same_tree_structure(&first.data, &network)?;
        Self::from_masked_data(network, first.projector.clone(), first.budget_squared)
    }

    fn group_sum_per_add<'a>(
        center: &'a V,
        truncation: TruncationOptions,
        operation: &'static str,
    ) -> Result<PerAddCutoff<'a, V>> {
        let policy = relative_group_sum_policy(truncation, operation)?;
        let cutoff = match policy.measure {
            SingularValueMeasure::SquaredValue => policy.threshold,
            SingularValueMeasure::Value => policy.threshold * policy.threshold,
        };
        Ok(PerAddCutoff {
            center,
            cutoff,
            max_bond_dim: truncation.max_bond_dim(),
        })
    }

    fn group_sum_fit_options(truncation: TruncationOptions, sweeps: usize) -> FitOptions {
        let mut fit = FitOptions::new(sweeps).with_svd_policy(
            truncation
                .svd_policy()
                .unwrap_or_else(default_svd_truncation_policy),
        );
        if let Some(max_bond_dim) = truncation.max_bond_dim() {
            fit = fit.with_max_bond_dim(max_bond_dim);
        }
        fit
    }

    /// Truncate this eagerly masked subdomain towards an explicit TreeTN center.
    ///
    /// The operation works on a clone and commits only after TreeTN truncation
    /// and invariant validation succeed. It preserves all site axes, the
    /// projector, and the internal squared budget. Canonicalization and the SVD
    /// sweep leave rounding residue outside the projected slice of the stored
    /// tensors, so when the projector is non-empty the result is masked again
    /// on every projected site before it is stored (which clears the fresh
    /// canonical metadata); when the projector is empty, canonical metadata on
    /// the truncated TreeTN is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
    /// [`PartitionedTreeTNError::InvalidOptions`] when `options` requests an
    /// invalid bond dimension, [`PartitionedTreeTNError::TopologyMismatch`] or
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] if truncation changes the
    /// site structure, or [`PartitionedTreeTNError::TreeTN`] for canonicalization,
    /// SVD, or backend failures. The receiver is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?],
    ///     vec!["center".to_string()],
    /// )?;
    /// let mut subdomain = SubDomainTreeTN::from_treetn(tree)?;
    /// subdomain.truncate(&"center".to_string(), TruncationOptions::default())?;
    /// assert_eq!(subdomain.node_count(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate(&mut self, center: &V, options: TruncationOptions) -> Result<()> {
        validate_truncation_options(&options)?;
        self.validate_invariants()?;
        ensure_center(&self.data, center)?;
        if self.has_implicit_identity_nodes() {
            return implicit_identity::truncate_implicit_identity_patch(
                self, center, options, None, "truncate",
            );
        }

        let mut data = self.data.clone();
        data.truncate_mut([center.clone()], options)
            .map_err(PartitionedTreeTNError::from)?;
        self.store_truncated_data(&data, None)
    }

    /// [`Self::truncate`] that also reports the norm it discarded.
    ///
    /// The truncated subdomain is the one of [`Self::truncate`]. The report
    /// describes the TreeTN truncation of the stored network; masking the result
    /// again on the projected sites removes rounding residue only. See
    /// [`TruncationReport`] for the meaning of the numbers.
    ///
    /// # Arguments
    ///
    /// * `center` - Existing node that the network is truncated towards.
    /// * `options` - SVD policy and maximum bond dimension.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] for a
    /// patch with implicit-identity nodes, whose norm is not defined without the
    /// dimensions of the implicit sites, and the errors of [`Self::truncate`]
    /// for every other patch. The receiver is unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// // The matrix diag(4, 3) has norm 5; a cap of 1 drops the singular value 3.
    /// let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?;
    /// let right = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0])?;
    /// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
    /// let mut patch = SubDomainTreeTN::from_treetn(tree)?;
    ///
    /// let report =
    ///     patch.truncate_with_report(&0, TruncationOptions::default().with_max_bond_dim(1))?;
    /// assert_eq!(patch.max_bond_dim(), 1);
    /// assert!((report.relative_error_bound().by_max_bond_dim - 0.6).abs() < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate_with_report(
        &mut self,
        center: &V,
        options: TruncationOptions,
    ) -> Result<TruncationReport<V>> {
        self.validate_reported_truncation(center, &options, "truncate_with_report")?;
        let (data, report) = self
            .data
            .clone()
            .truncate_with_report([center.clone()], options)?;
        self.store_truncated_data(&data, None)?;
        Ok(report)
    }

    /// Validate the input of a truncation that reports its discarded norm.
    fn validate_reported_truncation(
        &self,
        center: &V,
        options: &TruncationOptions,
        operation: &'static str,
    ) -> Result<()> {
        validate_truncation_options(options)?;
        self.validate_invariants()?;
        ensure_center(&self.data, center)?;
        if self.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation,
                reason: "the discarded norm of an implicit-identity patch needs explicit site dimensions; truncate without a report",
            });
        }
        Ok(())
    }

    /// Validate the truncated network, mask it again and store it.
    fn store_truncated_data(
        &mut self,
        data: &TreeTN<IdxTensor, V>,
        session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
    ) -> Result<()> {
        ensure_same_tree_structure(&self.data, data)?;
        validate_data(data)?;
        validate_projector_against_data(data, &self.projector)?;
        self.data = match session {
            Some(session) => rebuild_masked_tree_on_session(data, &self.projector, session)?,
            None => rebuild_masked_tree(data, &self.projector)?,
        };
        Ok(())
    }

    /// Truncate this eagerly masked subdomain towards an explicit TreeTN center
    /// on a caller-owned explicit `Session`.
    ///
    /// Mirrors [`Self::truncate`] while routing pre-canonicalization,
    /// conditioning QR, two-site SVD, and internal contractions through
    /// `session` via [`TreeTN::truncate_mut_on_session`], so no stage enters
    /// the process-global execution backend. As in [`Self::truncate`], the
    /// stored tensors are masked again on every projected site through
    /// `session` before they are stored.
    ///
    /// Results are bit-identical across repeated session runs and, for
    /// `f64`/`Complex64` operands, agree with eager [`Self::truncate`] up to
    /// the floating-point rounding difference documented on
    /// [`TreeTN::truncate_on_session`] (verified within `1e-12` relative
    /// tolerance in tests).
    ///
    /// Unlike eager [`Self::truncate`], which rejects `f32` and `Complex32`
    /// operands with an unsupported-storage-type error, `truncate_on_session`
    /// delegates to [`TreeTN::truncate_mut_on_session`] and supports `f32` and
    /// `Complex32` while preserving the operand dtype.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity patch carries a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
    /// [`PartitionedTreeTNError::InvalidOptions`] when `options` requests an
    /// invalid bond dimension or SVD policy,
    /// [`PartitionedTreeTNError::TopologyMismatch`] or
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] if truncation changes the
    /// site structure, or [`PartitionedTreeTNError::TreeTN`] for
    /// canonicalization, SVD, or backend failures on `session`. Unlike eager
    /// [`Self::truncate`], `f32` and `Complex32` operands are supported rather
    /// than rejected as unsupported storage types. The receiver is unchanged on
    /// error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?],
    ///     vec!["center".to_string()],
    /// )?;
    /// let mut subdomain = SubDomainTreeTN::from_treetn(tree)?;
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// subdomain.truncate_on_session(
    ///     &"center".to_string(),
    ///     TruncationOptions::default(),
    ///     &mut session,
    /// )?;
    /// assert_eq!(subdomain.node_count(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate_on_session(
        &mut self,
        center: &V,
        options: TruncationOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<()> {
        validate_truncation_options(&options)?;
        self.validate_invariants()?;
        ensure_center(&self.data, center)?;
        if self.has_implicit_identity_nodes() {
            return implicit_identity::truncate_implicit_identity_patch(
                self,
                center,
                options,
                Some(session),
                "truncate_on_session",
            );
        }

        let mut data = self.data.clone();
        data.truncate_mut_on_session([center.clone()], options, session)
            .map_err(PartitionedTreeTNError::from)?;
        self.store_truncated_data(&data, Some(session))
    }

    /// [`Self::truncate_on_session`] that also reports the norm it discarded.
    ///
    /// The truncated subdomain is the one of [`Self::truncate_on_session`], bit
    /// for bit, and the report is the one of
    /// [`TreeTN::truncate_with_report_on_session`]; see [`TruncationReport`] for
    /// the meaning of the numbers.
    ///
    /// # Arguments
    ///
    /// * `center` - Existing node that the network is truncated towards.
    /// * `options` - SVD policy and maximum bond dimension.
    /// * `session` - Explicit session the numerics run on.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] for a
    /// patch with implicit-identity nodes, and the errors of
    /// [`Self::truncate_on_session`] for every other patch. The receiver is
    /// unchanged on error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    /// use tensor4all_treetn::{TreeTN, TruncationOptions};
    ///
    /// // The matrix diag(4, 3) has rank 2: a cap of 2 cuts nothing.
    /// let (s0, s1, bond) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let left = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?;
    /// let right = IdxTensor::from_dense(vec![bond, s1], vec![4.0, 0.0, 0.0, 3.0])?;
    /// let tree = TreeTN::from_tensors(vec![left, right], vec![0usize, 1])?;
    /// let mut patch = SubDomainTreeTN::from_treetn(tree)?;
    ///
    /// let mut backend = CpuBackend::with_threads(1)?;
    /// let mut session = Session::new(backend.engine_mut());
    /// let options = TruncationOptions::default().with_max_bond_dim(2);
    /// let report = patch.truncate_with_report_on_session(&0, options, &mut session)?;
    /// assert_eq!(patch.max_bond_dim(), 2);
    /// assert_eq!(report.error_bound().by_max_bond_dim, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn truncate_with_report_on_session(
        &mut self,
        center: &V,
        options: TruncationOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<TruncationReport<V>> {
        self.validate_reported_truncation(center, &options, "truncate_with_report_on_session")?;
        let (data, report) = self.data.clone().truncate_with_report_on_session(
            [center.clone()],
            options,
            session,
        )?;
        self.store_truncated_data(&data, Some(session))?;
        Ok(report)
    }

    /// Contract two compatible subdomains at an explicit TreeTN center.
    ///
    /// The operation contracts the already masked stored TreeTNs directly.
    /// Compatible projectors are merged, then entries for site indices absent
    /// from the contracted output are removed. The returned subdomain retains
    /// the left budget metadata; canonical metadata is preserved when the
    /// output projector is empty and cleared when non-empty masking rebuilds
    /// local tensors.
    /// Contraction canonicalizes both operands first, which leaves rounding
    /// residue outside the projected slice of the stored tensors; the returned
    /// subdomain is masked again on every projected site before it is stored,
    /// so its represented tensor changes only by that residue.
    /// For full operands (neither carrying implicit-identity nodes), this
    /// standalone operation always uses the requested contraction method and
    /// truncation policy, including dimension-one operands. When either
    /// operand carries implicit-identity nodes, touched nodes are contracted
    /// exactly and only the touched edges are truncated under `max_bond_dim`
    /// and `svd_policy` (`method` is not consulted). Nodes inside the
    /// canonical-center-to-touched hull are re-canonicalized and rewritten as
    /// a whole; only nodes outside that hull stay byte-identical to the input
    /// state. By contrast, [`crate::PartitionedTreeTN::contract`] and
    /// `contract_selected` contract dimension-one patch pairs exactly before
    /// any output-group truncation.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when an
    /// implicit-identity contraction encounters a non-admitted explicit tensor.
    ///
    /// Returns [`PartitionedTreeTNError::TopologyMismatch`] when named node
    /// topologies differ, [`PartitionedTreeTNError::SiteIndexMismatch`] when a
    /// contractable site index is assigned to different nodes,
    /// [`PartitionedTreeTNError::DTypeMismatch`] for mixed dtypes,
    /// [`PartitionedTreeTNError::InvalidCenter`] for an absent center,
    /// [`PartitionedTreeTNError::InvalidOptions`] for forbidden dense/reference
    /// options, or [`PartitionedTreeTNError::TreeTN`] for contraction failures.
    /// The latter wraps `TreeTNOperationError::InvalidConfiguration` for invalid
    /// initialization, RSVD, SRC, or residual-check options, and
    /// `TreeTNOperationError::FitResidualCheckFailed` for a Fit that fails its
    /// residual check, preserving the typed source.
    /// Returns `Ok(None)` when the projector regions conflict.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    /// use tensor4all_treetn::{contraction::ContractionOptions, TreeTN};
    ///
    /// let left_site = DynIndex::new_dyn(2);
    /// let right_site = DynIndex::new_dyn(2);
    /// let left = SubDomainTreeTN::from_treetn(TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![left_site], vec![1.0_f64, 2.0])?],
    ///     vec![0usize],
    /// )?)?;
    /// let right = SubDomainTreeTN::from_treetn(TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![right_site], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?)?;
    /// let result = left.contract(&right, &0, ContractionOptions::default())?;
    /// assert!(result.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contract(
        &self,
        other: &Self,
        center: &V,
        options: ContractionOptions,
    ) -> Result<Option<Self>> {
        self.contract_pair(other, center, options, false, None)
    }

    /// Partition algebra preserves exact unit-bond pairs; adaptive probes and
    /// standalone subdomain contraction retain their compressed-pair policy.
    ///
    /// A `seed` replaces the zip-up start of a compressed Fit pair (see
    /// [`Self::warm_start_from`]); an exact pair ignores it.
    pub(crate) fn contract_partition_pair(
        &self,
        other: &Self,
        center: &V,
        options: ContractionOptions,
        seed: Option<&Self>,
    ) -> Result<Option<Self>> {
        self.contract_pair(other, center, options, true, seed)
    }

    /// [`contract_partition_pair`](Self::contract_partition_pair) executed on a
    /// caller-owned explicit [`Session`](tensor4all_tensorbackend::explicit::Session)
    /// so no stage enters the process-global backend.
    pub(crate) fn contract_partition_pair_on_session(
        &self,
        other: &Self,
        center: &V,
        options: ContractionOptions,
        seed: Option<&Self>,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<Option<Self>> {
        validate_session_contraction_options(&options)?;
        let Some(merged) = self.prepare_pair_contraction(other, center, &options)? else {
            return Ok(None);
        };
        if self.has_implicit_identity_nodes() || other.has_implicit_identity_nodes() {
            if let Some((data, out_implicit)) =
                implicit_identity::try_contract_implicit_identity_pair(
                    self,
                    other,
                    center,
                    &options,
                    true,
                    Some(session),
                )?
            {
                return self
                    .finish_pair_contraction_with_implicit(
                        data,
                        merged,
                        Some(session),
                        out_implicit,
                    )
                    .map(Some);
            }
        }
        let data = if self.max_bond_dim() == 1 || other.max_bond_dim() == 1 {
            if let Some((target, scalar, replacements, prefactor_is_left)) =
                self.try_scalar_prefactor_pair(other, &options, true)
            {
                #[cfg(test)]
                LANE_SCALAR_PREFACTOR_FAST_PATHS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                apply_scalar_prefactor_on_session(
                    &target.data,
                    scalar,
                    &replacements,
                    prefactor_is_left,
                    session,
                )?
            } else {
                let topology = if options.method == ContractionMethod::Zipup {
                    ContractionTopology::PruneScalarSubtrees
                } else {
                    ContractionTopology::PreserveInputTopology
                };
                contraction::contract_local_exact_on_session(
                    &self.data,
                    &other.data,
                    center,
                    topology,
                    session,
                )?
            }
        } else if let Some(seed) = seed {
            tensor4all_treetn::contract_fit_from_initial_on_session(
                &self.data,
                &other.data,
                center,
                FitOptions::from(&options),
                self.warm_start_from(seed)?,
                session,
            )?
        } else {
            contraction::contract_on_session(&self.data, &other.data, center, options, session)?
        };
        self.finish_pair_contraction(data, merged, Some(session))
            .map(Some)
    }

    fn contract_pair(
        &self,
        other: &Self,
        center: &V,
        options: ContractionOptions,
        exact_unit_bonds: bool,
        seed: Option<&Self>,
    ) -> Result<Option<Self>> {
        let Some(merged) = self.prepare_pair_contraction(other, center, &options)? else {
            return Ok(None);
        };
        if self.has_implicit_identity_nodes() || other.has_implicit_identity_nodes() {
            if let Some((data, out_implicit)) =
                implicit_identity::try_contract_implicit_identity_pair(
                    self,
                    other,
                    center,
                    &options,
                    exact_unit_bonds,
                    None,
                )?
            {
                return self
                    .finish_pair_contraction_with_implicit(data, merged, None, out_implicit)
                    .map(Some);
            }
        }
        let data = if exact_unit_bonds && (self.max_bond_dim() == 1 || other.max_bond_dim() == 1) {
            if let Some((target, scalar, replacements, prefactor_is_left)) =
                self.try_scalar_prefactor_pair(other, &options, false)
            {
                #[cfg(test)]
                SCALAR_PREFACTOR_FAST_PATHS.with(|count| count.set(count.get() + 1));
                apply_scalar_prefactor(&target.data, scalar, &replacements, prefactor_is_left)?
            } else {
                let topology = if options.method == ContractionMethod::Zipup {
                    ContractionTopology::PruneScalarSubtrees
                } else {
                    ContractionTopology::PreserveInputTopology
                };
                contraction::contract_local_exact(&self.data, &other.data, center, topology)?
            }
        } else if let Some(seed) = seed {
            tensor4all_treetn::contract_fit_from_initial(
                &self.data,
                &other.data,
                center,
                FitOptions::from(&options),
                self.warm_start_from(seed)?,
            )?
        } else {
            contraction::contract(&self.data, &other.data, center, options)?
        };
        self.finish_pair_contraction(data, merged, None).map(Some)
    }

    /// The network a warm-started Fit of this pair sweeps from: `seed`'s data,
    /// an earlier result for the pair's output projector.
    ///
    /// The seed must have this pair's topology and dtype; the Fit entry then
    /// checks that it carries the pair's output site indices and brings it to
    /// canonical form at the center. Its bonds are free.
    fn warm_start_from(&self, seed: &Self) -> Result<TreeTN<IdxTensor, V>> {
        ensure_same_topology(&self.data, &seed.data)?;
        ensure_same_dtype(self.scalar_kind()?, seed.scalar_kind()?)?;
        Ok(seed.data.clone())
    }

    /// Detect whether either unit-bond operand acts as a scalar multiple of the
    /// identity on the other operand, returning `(target, scalar, replacements, prefactor_is_left)`.
    fn try_scalar_prefactor_pair<'a>(
        &'a self,
        other: &'a Self,
        options: &ContractionOptions,
        on_session: bool,
    ) -> Option<(&'a Self, AnyScalar, IndexReplacements, bool)> {
        if self.max_bond_dim() == 1 {
            if let Some((scalar, replacements)) =
                self.try_extract_scalar_prefactor(other, options, on_session)
            {
                return Some((other, scalar, replacements, true));
            }
        }
        if other.max_bond_dim() == 1 {
            if let Some((scalar, replacements)) =
                other.try_extract_scalar_prefactor(self, options, on_session)
            {
                return Some((self, scalar, replacements, false));
            }
        }
        None
    }

    fn try_extract_scalar_prefactor(
        &self,
        target: &Self,
        options: &ContractionOptions,
        on_session: bool,
    ) -> Option<(AnyScalar, Vec<(DynIndex, DynIndex)>)> {
        // Fall back to the existing contraction path, which reports any dtype error.
        let kind = self.scalar_kind().ok()??;
        match kind {
            ScalarKind::F64 => {
                self.extract_scalar_prefactor_typed::<f64>(target, options, on_session, 1.0, 0.0)
            }
            ScalarKind::F32 => {
                self.extract_scalar_prefactor_typed::<f32>(target, options, on_session, 1.0, 0.0)
            }
            ScalarKind::C64 => self.extract_scalar_prefactor_typed::<num_complex::Complex64>(
                target,
                options,
                on_session,
                num_complex::Complex64::new(1.0, 0.0),
                num_complex::Complex64::new(0.0, 0.0),
            ),
            ScalarKind::C32 => self.extract_scalar_prefactor_typed::<num_complex::Complex32>(
                target,
                options,
                on_session,
                num_complex::Complex32::new(1.0, 0.0),
                num_complex::Complex32::new(0.0, 0.0),
            ),
        }
    }

    fn extract_scalar_prefactor_typed<T>(
        &self,
        target: &Self,
        options: &ContractionOptions,
        on_session: bool,
        one: T,
        zero: T,
    ) -> Option<(AnyScalar, Vec<(DynIndex, DynIndex)>)>
    where
        T: tensor4all_tensorbackend::StorageScalar
            + Copy
            + PartialEq
            + std::ops::MulAssign
            + Into<AnyScalar>,
    {
        let mut names = self.data.node_names();
        names.sort();
        let mut product = one;
        let mut replacements = Vec::new();
        for name in names {
            let node_idx = self.data.node_index(&name)?;
            let tensor = self.data.tensor(node_idx)?;
            // Never extract primal floats from AD-tracked tensors (would drop the grad tape).
            if tensor.tracks_grad() {
                return None;
            }
            // On explicit-session paths, defer non-dense, AD-tracked, or unmaterialized
            // payloads on *either* operand to `contract_local_exact_on_session` so
            // `Session` admission rules stay uniform for identity and non-identity
            // prefactors and `with_dense_host_slice` never enters the global backend.
            if on_session {
                let target_idx = target.data.node_index(&name)?;
                let target_tensor = target.data.tensor(target_idx)?;
                if !implicit_identity::admits_on_session(tensor)
                    || !implicit_identity::admits_on_session(target_tensor)
                {
                    return None;
                }
            }
            let p_sites = self.data.node_site_indices(&name).unwrap_or_default();
            let t_sites = target.data.node_site_indices(&name).unwrap_or_default();
            let mut contracted = Vec::new();
            let mut uncontracted = Vec::new();
            for site in p_sites {
                if t_sites.contains(&site) {
                    contracted.push(site);
                } else {
                    uncontracted.push(site);
                }
            }
            match (contracted.len(), uncontracted.len()) {
                (0, 0) => {
                    if options.method == ContractionMethod::Zipup
                        && t_sites.is_empty()
                        && self.node_count() > 1
                    {
                        return None;
                    }
                    // Fall back to the existing contraction path, which reports any read error.
                    let factor = tensor
                        .with_dense_host_slice::<T, _>(|values| {
                            (values.len() == 1).then_some(values[0])
                        })
                        .ok()??;
                    product *= factor;
                }
                (1, 1) => {
                    let s_in = &contracted[0];
                    let s_out = &uncontracted[0];
                    let d = s_in.dim;
                    if d == 0 || d != s_out.dim {
                        return None;
                    }
                    let active_in = target.projector().get(s_in);
                    // Preserve per-node eager masking: if `self` projects `s_out` to a
                    // coordinate not already fixed on `target`'s `s_in`, scaling only one
                    // node of `target` could leave other nodes nonzero outside `out.projector()`.
                    if self
                        .projector
                        .get(s_out)
                        .is_some_and(|k_out| active_in != Some(k_out))
                    {
                        return None;
                    }
                    let pos_in = tensor.indices().iter().position(|idx| idx == s_in)?;
                    let pos_out = tensor.indices().iter().position(|idx| idx == s_out)?;
                    let in_first = pos_in < pos_out;
                    // Fall back to the existing contraction path, which reports any read error.
                    let factor = tensor
                        .with_dense_host_slice::<T, _>(|values| {
                            extract_matrix_scalar_identity(values, d, in_first, active_in, zero)
                        })
                        .ok()??;
                    product *= factor;
                    replacements.push((s_in.clone(), s_out.clone()));
                }
                _ => return None,
            }
        }
        Some((product.into(), replacements))
    }

    /// Probe a pair through the TreeTN outcome owner, retaining the ordinary
    /// subdomain validation, projector and inherited-budget semantics.
    pub(crate) fn contract_with_outcome(
        &self,
        other: &Self,
        center: &V,
        options: ContractionOptions,
        threshold: std::num::NonZeroUsize,
    ) -> Result<Option<SubDomainContractionOutcome<V>>> {
        let Some(merged) = self.prepare_pair_contraction(other, center, &options)? else {
            return Ok(None);
        };
        match contraction::contract_with_outcome(
            &self.data,
            &other.data,
            center,
            options,
            Some(threshold),
        )? {
            contraction::ContractionOutcome::Completed { network, .. } => self
                .finish_pair_contraction(network, merged, None)
                .map(SubDomainContractionOutcome::Completed)
                .map(Some),
            contraction::ContractionOutcome::Saturated { .. } => {
                Ok(Some(SubDomainContractionOutcome::Saturated))
            }
            // The upstream outcome enum is non-exhaustive.
            _ => Err(PartitionedTreeTNError::tree(
                "unsupported contraction outcome; update the partitioned adapter",
            )),
        }
    }

    fn prepare_pair_contraction(
        &self,
        other: &Self,
        center: &V,
        options: &ContractionOptions,
    ) -> Result<Option<Projector>> {
        validate_contraction_options(options)?;
        self.validate_invariants()?;
        other.validate_invariants()?;
        ensure_same_topology(&self.data, &other.data)?;
        ensure_same_dtype(self.scalar_kind()?, other.scalar_kind()?)?;
        validate_contraction_site_assignment(&self.data, &other.data)?;
        ensure_center(&self.data, center)?;
        if !self.projector.is_compatible_with(&other.projector) {
            return Ok(None);
        }

        let merged_projector = self
            .projector
            .intersection(&other.projector)
            .ok_or(PartitionedTreeTNError::ProjectorConflict)?;
        Ok(Some(merged_projector))
    }

    fn finish_pair_contraction(
        &self,
        data: TreeTN<IdxTensor, V>,
        merged_projector: Projector,
        session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
    ) -> Result<Self> {
        self.finish_pair_contraction_with_implicit(data, merged_projector, session, None)
    }

    fn finish_pair_contraction_with_implicit(
        &self,
        data: TreeTN<IdxTensor, V>,
        merged_projector: Projector,
        session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
        implicit_identity_nodes: Option<BTreeSet<V>>,
    ) -> Result<Self> {
        let (site_indices, _) = data
            .all_site_indices()
            .map_err(PartitionedTreeTNError::from)?;
        let projector = merged_projector.filter_indices(&site_indices);
        // Canonicalization before the contraction leaves rounding residue
        // outside the projected slice of the stored tensors even though the
        // represented tensor stays projected; mask again before storing.
        let data = match session {
            Some(session) => rebuild_masked_tree_on_session(&data, &projector, session)?,
            None => rebuild_masked_tree(&data, &projector)?,
        };
        Self::from_masked_data_with_implicit(
            data,
            projector,
            self.budget_squared,
            implicit_identity_nodes,
        )
    }

    pub(crate) fn ensure_norm_supported(&self) -> Result<()> {
        if self.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "norm",
                reason: "cannot compute norm of an implicit-identity patch without explicit site dimensions",
            });
        }
        Ok(())
    }

    pub(crate) fn norm_on_session(
        &self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<f64> {
        self.ensure_norm_supported()?;
        self.data
            .clone()
            .norm_on_session(session)
            .map_err(PartitionedTreeTNError::from)
    }

    /// Compute the squared Frobenius norm on a caller-owned explicit `Session`,
    /// canonicalizing the stored tree in place instead of cloning it.
    ///
    /// The canonicalization keeps the represented tensor; it reuses an existing
    /// single unitary center and otherwise sweeps once towards one. Matches
    /// [`Self::norm_squared`] on dense host tensors without gradient tracking,
    /// and refuses implicit-identity patches like it does.
    pub(crate) fn norm_squared_on_session(
        &mut self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<f64> {
        if self.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "norm_squared",
                reason: "cannot compute norm_squared of an implicit-identity patch without explicit site dimensions",
            });
        }
        self.data
            .norm_squared_on_session(session)
            .map_err(PartitionedTreeTNError::from)
    }

    /// Compute `Re(<self, other>)` on an explicit execution `session` without
    /// touching the global backend.
    pub(crate) fn inner_real_on_session(
        &self,
        other: &Self,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> Result<f64> {
        if self.has_implicit_identity_nodes() || other.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "inner",
                reason: "cannot compute inner product of implicit-identity patches without explicit site dimensions",
            });
        }
        let left_kind = self.scalar_kind()?;
        let right_kind = other.scalar_kind()?;
        ensure_same_tree_structure(&self.data, &other.data)?;
        ensure_same_dtype(left_kind, right_kind)?;
        let scalar = crate::partitioned_tree_tn::treetn_inner_scalar_on_session(
            &self.data,
            &other.data,
            left_kind,
            session,
        )?;
        Ok(scalar.real())
    }

    /// Compute the Frobenius norm without mutating the stored TreeTN.
    ///
    /// This clones the TreeTN wrapper and allows the clone to canonicalize
    /// internally. The cost is one TreeTN metadata/tensor clone plus the
    /// underlying canonicalization sweep; it does not materialize the full
    /// site tensor.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when the
    /// patch carries implicit-identity nodes, or
    /// [`PartitionedTreeTNError::TreeTN`] when TreeTN canonicalization
    /// or norm evaluation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let subdomain = SubDomainTreeTN::from_treetn(tree)?;
    /// assert!((subdomain.norm()? - 5.0).abs() < 1.0e-12);
    /// assert!(subdomain.data().canonical_region().is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn norm(&self) -> Result<f64> {
        self.ensure_norm_supported()?;
        let mut data = self.data.clone();
        data.norm().map_err(PartitionedTreeTNError::from)
    }

    /// Compute the squared Frobenius norm without mutating the stored TreeTN.
    ///
    /// This clones the TreeTN wrapper and lets the clone canonicalize, with the
    /// same linear-network clone and sweep cost as [`Self::norm`]. No full dense
    /// materialization is performed.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when the
    /// patch carries implicit-identity nodes, or
    /// [`PartitionedTreeTNError::TreeTN`] when TreeTN canonicalization
    /// or norm evaluation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let tree = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site], vec![3.0_f64, 4.0])?],
    ///     vec![0usize],
    /// )?;
    /// let subdomain = SubDomainTreeTN::from_treetn(tree)?;
    /// assert!((subdomain.norm_squared()? - 25.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn norm_squared(&self) -> Result<f64> {
        if self.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "norm_squared",
                reason: "cannot compute norm_squared of an implicit-identity patch without explicit site dimensions",
            });
        }
        let mut data = self.data.clone();
        data.norm_squared().map_err(PartitionedTreeTNError::from)
    }

    /// Compute the inner product using the already masked stored TreeTNs.
    ///
    /// No projector is reapplied and no dense materialization is performed.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when
    /// either patch carries implicit-identity nodes,
    /// [`PartitionedTreeTNError::TopologyMismatch`] or
    /// [`PartitionedTreeTNError::SiteIndexMismatch`] when the stored trees
    /// differ, [`PartitionedTreeTNError::DTypeMismatch`] for mixed scalar
    /// dtypes, and [`PartitionedTreeTNError::TreeTN`] when the TreeTN inner
    /// product fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::TreeTN;
    /// use tensor4all_partitionedtreetn::SubDomainTreeTN;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let make = || {
    ///     TreeTN::from_tensors(
    ///         vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
    ///         vec![0usize],
    ///     )
    /// };
    /// let left = SubDomainTreeTN::from_treetn(make()?)?;
    /// let right = SubDomainTreeTN::from_treetn(make()?)?;
    /// assert!((left.inner(&right)?.real() - 25.0).abs() < 1.0e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn inner(&self, other: &Self) -> Result<tensor4all_core::AnyScalar> {
        if self.has_implicit_identity_nodes() || other.has_implicit_identity_nodes() {
            return Err(PartitionedTreeTNError::ImplicitIdentityUnsupported {
                operation: "inner",
                reason: "cannot compute inner product of implicit-identity patches without explicit site dimensions",
            });
        }
        self.validate_invariants()?;
        other.validate_invariants()?;
        ensure_same_tree_structure(&self.data, &other.data)?;
        ensure_same_dtype(self.scalar_kind()?, other.scalar_kind()?)?;
        self.data
            .inner(&other.data)
            .map_err(PartitionedTreeTNError::from)
    }
}

type IndexReplacements = Vec<(DynIndex, DynIndex)>;

fn extract_matrix_scalar_identity<T: Copy + PartialEq>(
    values: &[T],
    dim: usize,
    in_first: bool,
    active_in: Option<usize>,
    zero: T,
) -> Option<T> {
    if values.len() != dim.checked_mul(dim)? {
        return None;
    }
    if let Some(k) = active_in {
        if k >= dim {
            return None;
        }
        let diag = values[k + k * dim];
        for j in 0..dim {
            if j == k {
                continue;
            }
            let entry = if in_first {
                values[k + j * dim]
            } else {
                values[j + k * dim]
            };
            if entry != zero {
                return None;
            }
        }
        return Some(diag);
    }
    let diag = values[0];
    for col in 0..dim {
        for row in 0..dim {
            let entry = values[row + col * dim];
            if row == col {
                if entry != diag {
                    return None;
                }
            } else if entry != zero {
                return None;
            }
        }
    }
    Some(diag)
}

fn replace_target_site_indices<V>(
    data: &TreeTN<IdxTensor, V>,
    replacements: &[(DynIndex, DynIndex)],
    prefactor_is_left: bool,
    mut session: Option<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut result = data.clone();
    for (old, new) in replacements {
        result =
            TensorIndex::replaceind(&result, old, new).map_err(PartitionedTreeTNError::from)?;
        let Some(node_name) = result.site_index_network().find_node_by_index(new).cloned() else {
            continue;
        };
        // On single-site nodes, `node_site_indices` is `[new]` regardless of bond
        // positions, so renaming in place avoids per-node bond transposes while
        // preserving `PatchOrderKey` parity with `contract_local_exact`.
        if result
            .site_index_network()
            .site_space(&node_name)
            .is_none_or(|sites| sites.len() <= 1)
        {
            continue;
        }
        let Some(node_idx) = result.node_index(&node_name) else {
            continue;
        };
        let Some(tensor) = result.tensor(node_idx) else {
            continue;
        };
        let current = tensor.indices();
        let mut desired: Vec<DynIndex> = Vec::with_capacity(current.len());
        if prefactor_is_left {
            desired.push(new.clone());
            desired.extend(current.iter().filter(|idx| *idx != new).cloned());
        } else {
            desired.extend(current.iter().filter(|idx| *idx != new).cloned());
            desired.push(new.clone());
        }
        if desired != current {
            let permuted = match session.as_deref_mut() {
                Some(sess) => tensor4all_core::permute_indices_on_session(sess, tensor, &desired)
                    .map_err(|err| PartitionedTreeTNError::tree(err.to_string()))?,
                None => tensor
                    .permute_indices(&desired)
                    .map_err(|err| PartitionedTreeTNError::tree(err.to_string()))?,
            };
            result
                .replace_tensor(node_idx, permuted)
                .map_err(PartitionedTreeTNError::from)?;
        }
    }
    Ok(result)
}

fn apply_scalar_prefactor<V>(
    target: &TreeTN<IdxTensor, V>,
    scalar: AnyScalar,
    replacements: &[(DynIndex, DynIndex)],
    prefactor_is_left: bool,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut result = replace_target_site_indices(target, replacements, prefactor_is_left, None)?;
    result.scale_mut(scalar)?;
    Ok(result)
}

fn apply_scalar_prefactor_on_session<V>(
    target: &TreeTN<IdxTensor, V>,
    scalar: AnyScalar,
    replacements: &[(DynIndex, DynIndex)],
    prefactor_is_left: bool,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut result =
        replace_target_site_indices(target, replacements, prefactor_is_left, Some(session))?;
    result.scale_mut_on_session(scalar, session)?;
    Ok(result)
}

pub(crate) fn ensure_same_topology<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if left.same_topology(right) {
        Ok(())
    } else {
        Err(PartitionedTreeTNError::TopologyMismatch)
    }
}

pub(crate) fn ensure_same_tree_structure<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_same_topology(left, right)?;
    if left.share_equivalent_site_index_network(right) {
        ensure_compatible_site_dimensions(left, right)
    } else {
        Err(PartitionedTreeTNError::SiteIndexMismatch)
    }
}

/// Require equal dimensions for every site index identity shared by both trees.
///
/// [`DynIndex`] equality and hashing include ID, tags, and prime level but
/// exclude the dimension, so an identity-matching pair with different
/// dimensions must be rejected explicitly; otherwise two TreeTNs could be
/// treated as structurally identical while holding incompatible site spaces.
pub(crate) fn ensure_compatible_site_dimensions<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (left_indices, _) = left
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    let (right_indices, _) = right
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    for left_index in &left_indices {
        if let Some(right_index) = right_indices
            .iter()
            .find(|candidate| *candidate == left_index)
        {
            if left_index.dim != right_index.dim {
                return Err(PartitionedTreeTNError::SiteIndexMismatch);
            }
        }
    }
    Ok(())
}

pub(crate) fn ensure_same_dtype(
    expected: Option<ScalarKind>,
    actual: Option<ScalarKind>,
) -> Result<()> {
    if expected == actual {
        return Ok(());
    }
    Err(PartitionedTreeTNError::DTypeMismatch {
        expected: expected
            .map(|dtype| dtype.name().to_string())
            .unwrap_or_else(|| "empty".to_string()),
        actual: actual
            .map(|dtype| dtype.name().to_string())
            .unwrap_or_else(|| "empty".to_string()),
    })
}

pub(crate) fn ensure_center<V>(data: &TreeTN<IdxTensor, V>, center: &V) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    if data.node_index(center).is_some() {
        Ok(())
    } else {
        Err(PartitionedTreeTNError::InvalidCenter)
    }
}

fn validate_budget_squared(budget_squared: f64) -> Result<()> {
    if !budget_squared.is_finite() || budget_squared < 0.0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "patching",
            reason: "squared patch budgets must be finite and non-negative",
        });
    }
    Ok(())
}

pub(crate) fn validate_truncation_options(options: &TruncationOptions) -> Result<()> {
    validate_svd_truncation_options(options.max_bond_dim(), options.svd_policy()).map_err(|error| {
        match error {
            SvdTruncationOptionsError::ZeroMaxBondDim => PartitionedTreeTNError::InvalidOptions {
                operation: "truncate",
                reason: "max_bond_dim must be greater than zero",
            },
            SvdTruncationOptionsError::InvalidThreshold(_) => {
                PartitionedTreeTNError::InvalidOptions {
                    operation: "truncate",
                    reason: "SVD truncation threshold must be finite and non-negative",
                }
            }
        }
    })
}

/// Check that `truncation` suits `group_sum`. `operation` names the caller in
/// the error.
pub(crate) fn validate_group_sum_options(
    group_sum: GroupSum,
    truncation: TruncationOptions,
    operation: &'static str,
) -> Result<()> {
    if !matches!(group_sum, GroupSum::Exact(_)) {
        relative_group_sum_policy(truncation, operation)?;
    }
    Ok(())
}

/// The SVD policy of an approximate group sum, which must be relative.
fn relative_group_sum_policy(
    truncation: TruncationOptions,
    operation: &'static str,
) -> Result<SvdTruncationPolicy> {
    let policy = truncation
        .svd_policy()
        .unwrap_or_else(default_svd_truncation_policy);
    if policy.scale == ThresholdScale::Absolute {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation,
            reason: "approximate GroupSum (Pairwise / FitWithPairwiseSeed / ExactUpTo) requires a relative SvdTruncationPolicy; absolute threshold scaling is not supported",
        });
    }
    Ok(policy)
}

pub(crate) fn validate_contraction_options(options: &ContractionOptions) -> Result<()> {
    validate_svd_truncation_options(options.max_bond_dim, options.svd_policy).map_err(|error| {
        match error {
            SvdTruncationOptionsError::ZeroMaxBondDim => PartitionedTreeTNError::InvalidOptions {
                operation: "contract",
                reason: "max_bond_dim must be greater than zero",
            },
            SvdTruncationOptionsError::InvalidThreshold(_) => {
                PartitionedTreeTNError::InvalidOptions {
                    operation: "contract",
                    reason: "SVD truncation threshold must be finite and non-negative",
                }
            }
        }
    })?;
    if matches!(options.method, ContractionMethod::Naive) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "contract",
            reason: "dense/reference contraction is not allowed in partition algebra",
        });
    }
    if matches!(options.method, ContractionMethod::Fit) && options.nfullsweeps == 0 {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "contract",
            reason: "Fit contraction requires at least one full sweep",
        });
    }
    if options
        .qr_rtol
        .is_some_and(|rtol| !rtol.is_finite() || rtol < 0.0)
    {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "contract",
            reason: "qr_rtol must be finite and non-negative",
        });
    }
    if options
        .convergence_tol
        .is_some_and(|tol| !tol.is_finite() || tol < 0.0)
    {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "contract",
            reason: "convergence_tol must be finite and non-negative",
        });
    }
    options.validate()?;
    Ok(())
}

/// Validate contraction options for explicit-session / lane execution.
///
/// Enforces [`validate_contraction_options`] and additionally rejects
/// [`ContractionMethod::Src`] up front — before unit-bond shortcuts, empty
/// `wanted` selections, or automatic refinement — because SRC has no
/// explicit-session route.
pub(crate) fn validate_session_contraction_options(options: &ContractionOptions) -> Result<()> {
    validate_contraction_options(options)?;
    if matches!(options.method, ContractionMethod::Src) {
        return Err(PartitionedTreeTNError::from(
            tensor4all_treetn::TreeTNOperationError::InvalidConfiguration {
                source: anyhow::anyhow!(
                    "contract_on_lanes does not support ContractionMethod::Src; use ContractionMethod::Zipup or ContractionMethod::Fit"
                ),
            },
        ));
    }
    Ok(())
}

pub(crate) fn validate_contraction_site_assignment<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (left_indices, left_nodes) = left
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    let (right_indices, right_nodes) = right
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;

    ensure_compatible_site_dimensions(left, right)?;
    for (left_index, left_node) in left_indices.iter().zip(&left_nodes) {
        for (right_index, right_node) in right_indices.iter().zip(&right_nodes) {
            if left_index.is_contractable(right_index) && left_node != right_node {
                return Err(PartitionedTreeTNError::SiteIndexMismatch);
            }
        }
    }
    Ok(())
}

/// Site indices that survive the contraction of `left` with `right`: those
/// without a contractable partner on the other side.
///
/// This is the output-index rule of TreeTN contraction, which pairs indices by
/// [`IndexLike::is_contractable`] rather than by equality. Site indices are
/// unique within one TreeTN, so testing each index against the whole other side
/// gives the same pairing as the contraction's one-to-one matching.
pub(crate) fn contraction_output_site_indices<V>(
    left: &TreeTN<IdxTensor, V>,
    right: &TreeTN<IdxTensor, V>,
) -> Result<Vec<DynIndex>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (left_indices, _) = left
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    let (right_indices, _) = right
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    let unpaired = |indices: &[DynIndex], others: &[DynIndex]| {
        indices
            .iter()
            .filter(|index| !others.iter().any(|other| index.is_contractable(other)))
            .cloned()
            .collect::<Vec<_>>()
    };
    let mut output = unpaired(&left_indices, &right_indices);
    output.extend(unpaired(&right_indices, &left_indices));
    Ok(output)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarKind {
    F32,
    F64,
    C32,
    C64,
}

impl ScalarKind {
    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::C32 => "Complex32",
            Self::C64 => "Complex64",
        }
    }

    /// Machine epsilon of the kind's real component type.
    pub(crate) fn epsilon(self) -> f64 {
        match self {
            Self::F32 | Self::C32 => f64::from(f32::EPSILON),
            Self::F64 | Self::C64 => f64::EPSILON,
        }
    }
}

/// The scalar kind of the element type `T`, read from a one-element tensor
/// of `T`, for checking that a partition holds the type a caller names.
pub(crate) fn scalar_kind_of<T: TensorElement + Default>() -> Result<ScalarKind> {
    let probe = IdxTensor::from_dense(vec![DynIndex::new_dyn(1)], vec![T::default()])?;
    scalar_kind(&probe)
}

fn scalar_kind(tensor: &IdxTensor) -> Result<ScalarKind> {
    if tensor.is_f32() {
        Ok(ScalarKind::F32)
    } else if tensor.is_f64() {
        Ok(ScalarKind::F64)
    } else if tensor.is_c32() {
        Ok(ScalarKind::C32)
    } else if tensor.is_c64() {
        Ok(ScalarKind::C64)
    } else {
        Err(PartitionedTreeTNError::UnsupportedDType {
            dtype: format!("{:?}", tensor.storage_kind()),
        })
    }
}

fn validate_data<V>(data: &TreeTN<IdxTensor, V>) -> Result<Option<ScalarKind>>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    if data.node_count() == 0 {
        return Err(PartitionedTreeTNError::Empty);
    }
    data.validate_tree()
        .map_err(PartitionedTreeTNError::invalid_topology)?;

    let mut dtype: Option<ScalarKind> = None;
    for name in data.node_names() {
        let node = data
            .node_index(&name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let tensor = data
            .tensor(node)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let actual = scalar_kind(tensor)?;
        if let Some(expected) = dtype {
            if expected != actual {
                return Err(PartitionedTreeTNError::DTypeMismatch {
                    expected: expected.name().to_string(),
                    actual: actual.name().to_string(),
                });
            }
        } else {
            dtype = Some(actual);
        }
    }
    Ok(dtype)
}

pub(crate) fn validate_projector_against_data<V>(
    data: &TreeTN<IdxTensor, V>,
    projector: &Projector,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (site_indices, _) = data
        .all_site_indices()
        .map_err(PartitionedTreeTNError::from)?;
    for (index, &value) in projector.iter() {
        let Some(matched) = site_indices.iter().find(|candidate| *candidate == index) else {
            return Err(PartitionedTreeTNError::ProjectorIndexNotFound {
                index: index.clone(),
            });
        };
        // `DynIndex` equality excludes the dimension, so an identity-matching
        // alias with a different dimension must be rejected before masking;
        // otherwise the alias reaches `mask_index` and fails as an internal
        // label-shape mismatch instead of a public site mismatch.
        if index.dim != matched.dim {
            return Err(PartitionedTreeTNError::SiteIndexMismatch);
        }
        if value >= matched.dim {
            return Err(PartitionedTreeTNError::ProjectorCoordinateOutOfBounds {
                index: index.clone(),
                value,
                dim: matched.dim,
            });
        }
    }
    Ok(())
}

fn rebuild_masked_tree<V>(
    data: &TreeTN<IdxTensor, V>,
    projector: &Projector,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if projector.is_empty() {
        return Ok(data.clone());
    }
    let node_names = data.node_names();
    let mut tensors = Vec::with_capacity(node_names.len());

    for name in &node_names {
        let node = data
            .node_index(name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let source = data
            .tensor(node)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let mut tensor = source.clone();
        for (index, &value) in projector.iter() {
            // Mask using the canonical site index resolved from this tensor,
            // never the projector key: an identity-equal alias with a
            // different dimension would otherwise fail below `mask_index` as
            // an internal label-shape mismatch.
            if let Some(canonical) = tensor
                .indices()
                .iter()
                .find(|candidate| *candidate == index)
            {
                tensor = tensor.mask_index(canonical, value)?;
            }
        }
        tensors.push(tensor);
    }

    TreeTN::from_tensors(tensors, node_names).map_err(PartitionedTreeTNError::from)
}

fn rebuild_masked_tree_on_session<V>(
    data: &TreeTN<IdxTensor, V>,
    projector: &Projector,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if projector.is_empty() {
        return Ok(data.clone());
    }
    let node_names = data.node_names();
    let mut tensors = Vec::with_capacity(node_names.len());

    for name in &node_names {
        let node = data
            .node_index(name)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node name has no node index"))?;
        let source = data
            .tensor(node)
            .ok_or_else(|| PartitionedTreeTNError::tree("TreeTN node has no tensor"))?;
        let mut tensor = source.clone();
        for (index, &value) in projector.iter() {
            if let Some(canonical) = tensor
                .indices()
                .iter()
                .find(|candidate| *candidate == index)
                .cloned()
            {
                let dim = canonical.dim();
                let mask = match scalar_kind(&tensor)? {
                    ScalarKind::F32 => {
                        let mut indicator = vec![0.0_f32; dim];
                        if let Some(slot) = indicator.get_mut(value) {
                            *slot = 1.0_f32;
                        }
                        IdxTensor::from_dense_compact(vec![canonical.clone()], indicator)?
                    }
                    ScalarKind::F64 => {
                        let mut indicator = vec![0.0_f64; dim];
                        if let Some(slot) = indicator.get_mut(value) {
                            *slot = 1.0_f64;
                        }
                        IdxTensor::from_dense_compact(vec![canonical.clone()], indicator)?
                    }
                    ScalarKind::C32 => {
                        let mut indicator = vec![num_complex::Complex32::new(0.0, 0.0); dim];
                        if let Some(slot) = indicator.get_mut(value) {
                            *slot = num_complex::Complex32::new(1.0, 0.0);
                        }
                        IdxTensor::from_dense_compact(vec![canonical.clone()], indicator)?
                    }
                    ScalarKind::C64 => {
                        let mut indicator = vec![num_complex::Complex64::new(0.0, 0.0); dim];
                        if let Some(slot) = indicator.get_mut(value) {
                            *slot = num_complex::Complex64::new(1.0, 0.0);
                        }
                        IdxTensor::from_dense_compact(vec![canonical.clone()], indicator)?
                    }
                };
                tensor = tensor4all_core::contract_with_options_on_session(
                    session,
                    &[&tensor, &mask],
                    tensor4all_core::ContractionOptions::new()
                        .with_retain_indices(std::slice::from_ref(&canonical)),
                )?;
            }
        }
        tensors.push(tensor);
    }

    TreeTN::from_tensors(tensors, node_names).map_err(PartitionedTreeTNError::from)
}

#[cfg(test)]
mod tests;
