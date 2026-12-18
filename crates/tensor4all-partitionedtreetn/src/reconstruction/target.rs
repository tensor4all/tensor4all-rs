use rustc_hash::{FxHashMap, FxHashSet};
use std::{fmt::Debug, hash::Hash, num::NonZeroUsize};

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{AnyScalar, IdxTensor, IndexLike, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, ExecutionEngine};
use tensor4all_treetn::{
    apply_linear_operator_certified_to_indices,
    apply_linear_operator_certified_to_indices_on_session, apply_linear_operator_to_indices,
    apply_linear_operator_to_indices_on_session,
    apply_linear_operator_to_indices_with_overlap_on_session, contraction::ContractionOptions,
    linear_operator_image_norm_squared_on_session, partial_contract, ApplyOptions, LinearOperator,
    PartialContractionSpec, RestructureOptions, SiteIndexNetwork, TreeTN, TruncationOptions,
};

use super::application::{certified_failure, LeafApplication, PreparedLeafApplication};
mod product;
use super::engine::{ensure_untracked_tree, host_session, MergeExecution};
use super::lanes::{run_bounded_jobs_on_lanes, run_on_one_lane};
use super::{finite, invalid, IsometricNorm, SubsetOperatorOptions};
use crate::lpt::{reorder_for_lpt, restore_canonical_order, WorkCost};
use crate::subdomain_tree_tn::{
    ensure_center, ensure_same_dtype, ensure_same_topology, ensure_same_tree_structure,
    sort_by_patch_order, PatchOrderKey,
};
use crate::{
    DynIndex, PartitionedTreeTN, PartitionedTreeTNError, Projector, Result, SubDomainTreeTN,
};

#[derive(Debug, Clone)]
enum Patch<V: Clone + Hash + Eq + Send + Sync + Debug> {
    Stored(Box<SubDomainTreeTN<V>>),
    Product(Box<(SubDomainTreeTN<V>, SubDomainTreeTN<V>)>),
}

impl<V: Clone + Hash + Eq + Ord + Send + Sync + Debug> Patch<V> {
    fn order_key(&self) -> (&PatchOrderKey<V>, Option<&PatchOrderKey<V>>) {
        match self {
            Self::Stored(patch) => (patch.patch_order_key(), None),
            Self::Product(pair) => (pair.0.patch_order_key(), Some(pair.1.patch_order_key())),
        }
    }

    /// Content digest of the patch, or of both factors of a tensor product.
    fn content_digest(&self) -> Option<u64> {
        match self {
            Self::Stored(patch) => patch.content_digest(),
            Self::Product(pair) => pair.0.paired_content_digest(&pair.1),
        }
    }
}

/// One transformed image together with the preimage support it came from.
#[derive(Debug, Clone)]
pub(super) struct PreparedImage<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Preimage patch support, including its selected-index constraints.
    pub(super) source: Projector,
    /// Image retaining only the patch's spectator constraints.
    pub(super) image: SubDomainTreeTN<V>,
    /// Application error of `image`: zero for the exact application, the
    /// measured deviation from it for a measured one, the proved bound for a
    /// certified one, and the overlap-measured error for an isometric one.
    pub(super) error: f64,
}

/// Images of every preimage patch, with their provenance and the pinned scale.
#[derive(Debug, Clone)]
pub(super) struct PreparedImages<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// One entry per preimage patch, in `preimage`'s canonical patch order.
    pub(super) images: Vec<PreparedImage<V>>,
    /// `amplification * preimage.reference_scale()`.
    pub(super) scale: f64,
}

/// Immutable orthogonal target and its pinned reference scale.
///
/// The scale is the exact L2 norm for [`Self::from_partition`] and
/// [`Self::from_tensor_products`]. [`Self::from_subset_operator`] instead pins
/// the preimage scale times an operator amplification factor, which is an upper
/// bound for a general operator; see its documentation.
///
/// Orthogonality is established through disjoint projector supports, never a
/// caller-supplied boolean. [`Self::from_partition`] snapshots an existing
/// partition. [`Self::from_tensor_products`] retains independent factors and
/// computes the norm without constructing their products. Reconstruction
/// borrows this value and never replaces it with an intermediate approximation.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{DynIndex, IdxTensor, TreeTN, SubDomainTreeTN,
///     PartitionedTreeTN, reconstruction::ReconstructionTarget};
/// use tensor4all_tensorbackend::CpuEngine;
/// let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0, 4.0])?;
/// let patch = SubDomainTreeTN::from_treetn(TreeTN::from_tensors(vec![tensor], vec![0usize])?)?;
/// let mut engine = CpuEngine::serial();
/// let target = ReconstructionTarget::from_partition(
///     &PartitionedTreeTN::from_subdomain(patch)?, &mut engine)?;
/// assert!((target.reference_scale() - 5.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct ReconstructionTarget<V = usize>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    patches: Vec<(Projector, Patch<V>)>,
    pub(super) network: Option<SiteIndexNetwork<V, DynIndex>>,
    scale: f64,
    /// Exact L2 norm of each patch, parallel to `patches`, whose Euclidean
    /// norm is `scale`; `None` for [`Self::from_subset_operator`], whose scale
    /// is propagated rather than measured.
    patch_norms: Option<Vec<f64>>,
}

impl<V: Clone + Hash + Eq + Ord + Send + Sync + Debug> ReconstructionTarget<V> {
    /// Snapshot `partition` and pin its L2 norm, computed from disjoint patch
    /// norms on the caller's host engine `exec`.
    ///
    /// The empty partition is a valid zero target with no site topology.
    /// No full dense tensor or global direct sum is constructed, and the
    /// process-global backend is never entered. The parts must contain
    /// untracked tensors. The result can feed [`super::schedule_merge_refine`] on the
    /// same engine.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when `exec` targets a
    /// device allocation domain or a patch holds a tensor that tracks
    /// gradients. Returns [`PartitionedTreeTNError::DerivedRegion`] when
    /// `partition` carries derived regions, and
    /// [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a patch
    /// has implicit-identity nodes. Propagates invalid topology, site identity,
    /// dtype, projector, and backend errors. Returns
    /// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a norm is
    /// non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::{
    ///     reconstruction::ReconstructionTarget, DynIndex, IdxTensor, PartitionedTreeTN,
    ///     SubDomainTreeTN, TreeTN,
    /// };
    /// use tensor4all_tensorbackend::CpuEngine;
    /// let mut engine = CpuEngine::serial();
    /// let empty =
    ///     ReconstructionTarget::from_partition(&PartitionedTreeTN::<usize>::new(), &mut engine)?;
    /// assert_eq!(empty.reference_scale(), 0.0);
    ///
    /// let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![3.0, 4.0])?;
    /// let tree = TreeTN::from_tensors(vec![tensor], vec![0usize])?;
    /// let partition = PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree)?)?;
    /// let target = ReconstructionTarget::from_partition(&partition, &mut engine)?;
    /// assert!((target.reference_scale() - 5.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_partition(
        partition: &PartitionedTreeTN<V>,
        exec: &mut dyn ExecutionEngine,
    ) -> Result<Self> {
        let mut session = host_session(exec)?;
        let execution = &mut MergeExecution::Session(&mut session);
        partition.validate_contents()?;
        crate::partitioned_tree_tn::ensure_no_derived_regions(partition.derived_regions())?;
        let mut patches: Vec<_> = partition.values().collect();
        for patch in &patches {
            ensure_untracked_tree(patch.data())?;
        }
        sort_by_patch_order(
            &mut patches,
            |a, b| a.patch_order_key().cmp(b.patch_order_key()),
            |patch| patch.content_digest(),
        );
        let network = patches.first().map(|p| p.site_index_network().clone());
        let mut scale = 0.0_f64;
        let mut stored = Vec::with_capacity(patches.len());
        let mut patch_norms = Vec::with_capacity(patches.len());
        for patch in patches {
            let norm = finite(execution.norm(patch)?)?;
            scale = finite(scale.hypot(norm))?;
            patch_norms.push(norm);
            stored.push((
                patch.projector().clone(),
                Patch::Stored(Box::new(patch.clone())),
            ));
        }
        Ok(Self {
            patches: stored,
            network,
            scale,
            patch_norms: Some(patch_norms),
        })
    }

    /// Snapshot `partition` and compute its L2 norm from disjoint patch norms
    /// on caller-owned scheduler `lanes`, without entering the process-global
    /// execution backend.
    ///
    /// Mirrors [`Self::from_partition`] using [`TreeTN::norm_on_session`] across
    /// `lanes`, accumulating patch norms in canonical patch order for
    /// lane-count invariance.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::DerivedRegion`] when `partition` carries derived regions
    /// and [`PartitionedTreeTNError::ImplicitIdentityUnsupported`] when a patch
    /// has implicit-identity nodes.
    /// Propagates invalid topology, site identity, dtype, projector, lane
    /// executor, and backend errors. Returns
    /// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a norm is
    /// non-finite.
    ///
    /// # Examples
    /// ```
    /// use hataori_tenferro::TenferroLanes;
    /// use tenferro_cpu::CpuEngine;
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, reconstruction::ReconstructionTarget};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()])?;
    /// let target = ReconstructionTarget::from_partition_on_lanes(
    ///     &mut lanes,
    ///     &PartitionedTreeTN::<usize>::new(),
    /// )?;
    /// assert_eq!(target.reference_scale(), 0.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_partition_on_lanes(
        lanes: &mut TenferroLanes,
        partition: &PartitionedTreeTN<V>,
    ) -> Result<Self> {
        partition.validate_contents()?;
        crate::partitioned_tree_tn::ensure_no_derived_regions(partition.derived_regions())?;
        let mut patches: Vec<&SubDomainTreeTN<V>> = partition.values().collect();
        sort_by_patch_order(
            &mut patches,
            |a, b| a.patch_order_key().cmp(b.patch_order_key()),
            |patch| patch.content_digest(),
        );
        let network = patches.first().map(|p| p.site_index_network().clone());
        if patches.is_empty() {
            return Ok(Self {
                patches: Vec::new(),
                network,
                scale: 0.0,
                patch_norms: Some(Vec::new()),
            });
        }
        for patch in &patches {
            patch.ensure_norm_supported()?;
        }
        let (dispatch_patches, dispatch_order) =
            reorder_for_lpt(lanes.lane_count(), patches.clone(), |patch| {
                WorkCost::of_subdomain(patch)
            });
        let outcome = map_in_lanes(lanes, dispatch_patches, |patch, lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                let mut session = tensor4all_tensorbackend::explicit::Session::new(lane);
                Ok::<_, String>(patch.norm_on_session(&mut session).and_then(finite))
            })
        });
        let norms: Vec<Result<f64>> = match outcome {
            Ok(results) => restore_canonical_order(dispatch_order, results)?,
            Err(MapInError::Callback(error)) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("a lane callback failed unexpectedly: {error}"),
                });
            }
            Err(error) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("the lane executor failed: {error}"),
                });
            }
        };
        let mut scale = 0.0_f64;
        let mut stored = Vec::with_capacity(patches.len());
        let mut patch_norms = Vec::with_capacity(patches.len());
        for (patch, norm_result) in patches.into_iter().zip(norms) {
            let norm = norm_result?;
            scale = finite(scale.hypot(norm))?;
            patch_norms.push(norm);
            stored.push((
                patch.projector().clone(),
                Patch::Stored(Box::new(patch.clone())),
            ));
        }
        Ok(Self {
            patches: stored,
            network,
            scale,
            patch_norms: Some(patch_norms),
        })
    }

    /// Prepare disjoint patches `left ⊗ right` on explicitly independent site spaces.
    ///
    /// Both factors must have the same named tree topology, which defines the
    /// output topology. A node owns the union of its factors' external indices.
    /// All pairs must use the same left and right site assignments and dtype.
    /// No external indices may coincide or contract across factors. Reindex or
    /// restructure factors explicitly before calling when needed.
    ///
    /// Products remain factorized here. Each patch norm is the product of its
    /// factor norms; the reference scale is their Euclidean norm. During
    /// reconstruction, the existing non-dense partial-contraction path forms
    /// local products without a rank cap or approximation threshold.
    /// Validation of arbitrary projector supports uses pairwise overlap checks.
    ///
    /// # Errors
    /// Returns topology, site, dtype, and projector errors for incompatible
    /// factors, `InvalidOptions` for non-independent spaces,
    /// `OverlappingProjectors` for overlapping (including duplicate) supports,
    /// or `NonFiniteAdaptiveValue` for a non-finite factor or product norm.
    /// Backend norm errors preserve their source.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_partitionedtreetn::{DynIndex, IdxTensor, TreeTN, SubDomainTreeTN,
    ///     reconstruction::ReconstructionTarget};
    /// let make = |values| -> Result<_, Box<dyn std::error::Error>> {
    ///     let tensor = IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], values)?;
    ///     Ok(SubDomainTreeTN::from_treetn(TreeTN::from_tensors(vec![tensor], vec![0usize])?)?)
    /// };
    /// let target = ReconstructionTarget::from_tensor_products(vec![
    ///     (make(vec![3.0, 4.0])?, make(vec![0.0, 2.0])?),
    /// ])?;
    /// assert!((target.reference_scale() - 10.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_tensor_products(
        mut pairs: Vec<(SubDomainTreeTN<V>, SubDomainTreeTN<V>)>,
    ) -> Result<Self> {
        sort_by_patch_order(
            &mut pairs,
            |(a, aa), (b, bb)| {
                (a.patch_order_key(), aa.patch_order_key())
                    .cmp(&(b.patch_order_key(), bb.patch_order_key()))
            },
            |(left, right)| left.paired_content_digest(right),
        );
        let mut projectors = Vec::with_capacity(pairs.len());
        let mut network = None;
        for (left, right) in &pairs {
            left.validate_invariants()?;
            right.validate_invariants()?;
            ensure_same_topology(left.data(), right.data())?;
            ensure_same_dtype(left.scalar_kind()?, right.scalar_kind()?)?;
            if let Some((first_left, first_right)) = pairs.first() {
                ensure_same_tree_structure(first_left.data(), left.data())?;
                ensure_same_tree_structure(first_right.data(), right.data())?;
                ensure_same_dtype(first_left.scalar_kind()?, left.scalar_kind()?)?;
            }
            let left_indices = left.all_indices();
            let right_indices = right.all_indices();
            if left_indices
                .iter()
                .any(|a| right_indices.iter().any(|b| a == b || a.is_contractable(b)))
            {
                return Err(invalid("tensor-product factors must have independent site indices; reindex factors explicitly"));
            }
            if network.is_none() {
                let mut combined = left.site_index_network().clone();
                let (indices, owners) = right.data().all_site_indices()?;
                for (index, owner) in indices.into_iter().zip(owners) {
                    combined.add_site_index(&owner, index)?;
                }
                network = Some(combined);
            }
            let projector = left
                .projector()
                .intersection(right.projector())
                .ok_or(PartitionedTreeTNError::ProjectorConflict)?;
            projectors.push(projector);
        }
        // INVARIANT: arbitrary partial assignments require compatibility checks;
        // reuse Projector's existing O(M²) metadata-only validator, never form
        // product tensors to establish orthogonality.
        if !Projector::are_disjoint(&projectors) {
            return Err(PartitionedTreeTNError::OverlappingProjectors);
        }
        let mut scale = 0.0_f64;
        let mut normed_patches = Vec::with_capacity(pairs.len());
        for ((left, right), projector) in pairs.into_iter().zip(projectors) {
            let patch_norm = finite(finite(left.norm()?)? * finite(right.norm()?)?)?;
            scale = finite(scale.hypot(patch_norm))?;
            normed_patches.push((
                projector,
                Patch::Product(Box::new((left, right))),
                patch_norm,
            ));
        }
        sort_by_patch_order(
            &mut normed_patches,
            |(_, left, _), (_, right, _)| left.order_key().cmp(&right.order_key()),
            |(_, patch, _)| patch.content_digest(),
        );
        let (patches, patch_norms) = normed_patches
            .into_iter()
            .map(|(projector, patch, norm)| ((projector, patch), norm))
            .unzip();
        Ok(Self {
            patches,
            network,
            scale,
            patch_norms: Some(patch_norms),
        })
    }

    /// Prepare the images of `preimage` under `operator` acting on an ordered subset.
    ///
    /// `selection` lists one full site index per operator node, in the operator's
    /// sorted node order. Operator node names may have a different type from
    /// the state node names; binding and exact owner grouping happen here.
    /// That node order defines the logical bit order: for a
    /// quantics Fourier transform its node 0 is the most significant input bit
    /// (`k1`), and the output at node `j` carries the bit-reversed frequency bit
    /// `r_(R+1-j)`, so no output bit-reversal permutation is applied here.
    /// Selection order is independent of reconstruction's `patch_order`.
    ///
    /// The selection may skip nodes (noncontiguous indices) and each selected
    /// index may share its tree node with spectator site indices, which keep
    /// their identity, dimension, and node assignment. Several selected indices
    /// may also share one tree node: the operator MPO nodes carrying them are
    /// fused into a single multi-site node, which is exact and adds no
    /// truncation error, so the operator and the state agree on the node
    /// grouping. That fusion requires those operator nodes to form one connected
    /// group inside the operator's own topology; a group separated by another
    /// owner's node is rejected rather than mis-bound.
    ///
    /// [`SubsetOperatorOptions::unitary`] selects how the reference scale is
    /// derived. `false` (the default) multiplies the preimage's
    /// [`Self::reference_scale`] by the selected-space operator's Frobenius
    /// (Hilbert--Schmidt) norm, which upper-bounds its induced amplification.
    /// `true` is a caller guarantee that the operator preserves the L2 norm, so
    /// the amplification factor is exactly `1`. For an `N`-dimensional unitary
    /// the Frobenius norm is `sqrt(N)` while the induced 2-norm is `1`; the
    /// option assumes the latter and does not assert a unit Frobenius norm.
    /// Spectator identity factors are neither materialized nor counted, because
    /// `||A ⊗ I||_2 = ||A||_2 <= ||A||_F`. Successive applications multiply
    /// these amplification factors instead of recomputing an output norm.
    ///
    /// The transformed images are never summed into one network and their
    /// output norm is never measured. For a general operator the returned scale
    /// is therefore a norm-based upper bound and `rtol` is relative to that
    /// scale, not to `||A x||_2`; the two coincide for a unitary acting on an
    /// exactly known input scale. Each image keeps only its spectator
    /// constraints.
    ///
    /// The operator is applied exactly, by zip-up with a zero SVD threshold
    /// centred at the node that balances the site bits, so the prepared target
    /// carries no application error beyond backend roundoff. On a chain every
    /// block the zip-up forms is bounded by the physical dimension; on other
    /// trees the largest block is estimated first and a term above `2^28`
    /// elements is refused (see `# Errors`). Truncating the
    /// application with an explicitly measured deviation is available through
    /// [`super::schedule_merge_refine`], whose item budget charges it, rather than
    /// here: this immutable target has no place to carry that error. The
    /// approximation made when *constructing* the operator, for example
    /// `FourierOptions::tolerance` and `max_bond_dim`, is not included in
    /// [`ReconstructionReport::error_bound`](super::ReconstructionReport), which
    /// only bounds the reconstruction of these images.
    ///
    /// # Errors
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when the selection does
    /// not match the operator's node count, repeats an index, or selects indices
    /// that share one tree node without forming one connected group of operator
    /// nodes (split the selection or restructure the operator),
    /// [`PartitionedTreeTNError::ResourceLimit`] before any application when the
    /// state is a tree that is not a chain and the exact zip-up of some patch is
    /// estimated to form a block above `2^28` elements (use a chain layout or
    /// fewer selected sites; the limit is fixed), and
    /// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] or backend errors from
    /// patch materialization, application, the operator's Frobenius norm, and
    /// scaling.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashMap;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_partitionedtreetn::{
    ///     reconstruction::{ReconstructionTarget, SubsetOperatorOptions},
    ///     PartitionedTreeTN, SubDomainTreeTN,
    /// };
    /// use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// use tensor4all_tensorbackend::CpuEngine;
    ///
    /// let site = DynIndex::new_dyn(2);
    /// let state = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?], vec![0usize])?;
    /// let preimage = ReconstructionTarget::from_partition(
    ///     &PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(state)?)?,
    ///     &mut CpuEngine::serial(),
    /// )?;
    ///
    /// // A 2x2 identity operator written as a one-node MPO.
    /// let internal_input = DynIndex::new_dyn(2);
    /// let internal_output = DynIndex::new_dyn(2);
    /// let mpo = TreeTN::from_tensors(
    ///     vec![IdxTensor::from_dense(
    ///         vec![internal_input.clone(), internal_output.clone()],
    ///         vec![1.0, 0.0, 0.0, 1.0],
    ///     )?],
    ///     vec![0usize],
    /// )?;
    /// let operator_input = DynIndex::new_dyn(2);
    /// let operator_output = DynIndex::new_dyn(2);
    /// let mut input_mapping = HashMap::new();
    /// input_mapping.insert(
    ///     0usize,
    ///     IndexMapping { true_index: operator_input, internal_index: internal_input },
    /// );
    /// let mut output_mapping = HashMap::new();
    /// output_mapping.insert(
    ///     0usize,
    ///     IndexMapping { true_index: operator_output, internal_index: internal_output },
    /// );
    /// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
    ///
    /// // The default scales by the operator's Frobenius norm sqrt(2).
    /// let target = ReconstructionTarget::from_subset_operator(
    ///     &preimage, &0, &operator, &[site.clone()], &SubsetOperatorOptions::default())?;
    /// assert!((target.reference_scale() - 5.0 * 2.0_f64.sqrt()).abs() < 1e-12);
    ///
    /// // A caller that guarantees unitarity keeps the preimage scale.
    /// let unitary = ReconstructionTarget::from_subset_operator(
    ///     &preimage, &0, &operator, &[site], &SubsetOperatorOptions { unitary: true })?;
    /// assert!((unitary.reference_scale() - 5.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// [`SubsetOperatorOptions::unitary`]: super::SubsetOperatorOptions::unitary
    pub fn from_subset_operator<OperatorV>(
        preimage: &Self,
        center: &V,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        selection: &[DynIndex],
        options: &SubsetOperatorOptions,
    ) -> Result<Self>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        if preimage.patches.is_empty() {
            if selection.is_empty() {
                return Ok(Self {
                    patches: Vec::new(),
                    network: None,
                    scale: 0.0,
                    patch_norms: Some(Vec::new()),
                });
            }
            return Err(invalid(
                "cannot apply a subset operator to an empty target; build a target with sites first",
            ));
        }

        let prepared = Self::prepare_subset_images(
            preimage,
            center,
            operator,
            selection,
            options,
            LeafApplication::Exact,
        )?;
        let mut patches: Vec<_> = prepared
            .images
            .into_iter()
            .map(|prepared| {
                let projector = prepared.image.projector().clone();
                (projector, Patch::Stored(Box::new(prepared.image)))
            })
            .collect();
        sort_by_patch_order(
            &mut patches,
            |(_, left), (_, right)| left.order_key().cmp(&right.order_key()),
            |(_, patch)| patch.content_digest(),
        );

        Ok(Self {
            patches,
            network: preimage.network.clone(),
            scale: prepared.scale,
            patch_norms: None,
        })
    }

    /// Validate `operator` and `selection` against `preimage`'s site topology
    /// and return the quotient target topology and true-index binding pairs.
    pub(super) fn plan_subset_operator<OperatorV>(
        preimage: &Self,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        selection: &[DynIndex],
    ) -> Result<SubsetOperatorPlan<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let mut operator_nodes = operator.mpo().node_names();
        operator_nodes.sort();
        if operator_nodes.len() != selection.len() {
            return Err(invalid(
                "selection must contain exactly one full index per operator node",
            ));
        }
        let mut seen = FxHashSet::default();
        for index in selection {
            if !seen.insert(index) {
                return Err(invalid("selection must not repeat a full site index"));
            }
        }

        let network = preimage
            .network
            .as_ref()
            .ok_or_else(|| invalid("preimage target has no site topology"))?;
        let mpo_network = operator.mpo().site_index_network();
        let mut target = SiteIndexNetwork::<V, DynIndex>::new();
        let mut owners: FxHashMap<OperatorV, V> =
            FxHashMap::with_capacity_and_hasher(operator_nodes.len(), Default::default());
        let mut input_pairs = Vec::with_capacity(selection.len());
        let mut output_pairs = Vec::with_capacity(selection.len());
        for (node, target_index) in operator_nodes.iter().zip(selection) {
            let owner = network
                .find_node_by_index(target_index)
                .ok_or_else(|| {
                    invalid("selection index must belong to the preimage target site space")
                })?
                .clone();
            let inputs = operator
                .get_input_mappings(node)
                .ok_or_else(|| invalid("every operator node needs exactly one input mapping"))?;
            let outputs = operator
                .get_output_mappings(node)
                .ok_or_else(|| invalid("every operator node needs exactly one output mapping"))?;
            let ([input], [output]) = (inputs, outputs) else {
                return Err(invalid(
                    "subset operators must carry one input and one output mapping per node",
                ));
            };
            if !target.has_node(&owner) {
                target
                    .add_node(owner.clone(), std::collections::HashSet::new())
                    .map_err(merging)?;
            }
            for index in [&input.internal_index, &output.internal_index] {
                target
                    .add_site_index(&owner, index.clone())
                    .map_err(merging)?;
            }
            input_pairs.push((input.true_index.clone(), target_index.clone()));
            output_pairs.push((output.true_index.clone(), target_index.clone()));
            owners.insert(node.clone(), owner);
        }
        // INVARIANT: a fused node must be reachable inside its own group. A
        // group threaded through another owner's node cannot be fused without
        // absorbing sites that belong elsewhere, so reject it with guidance
        // instead of mis-binding a multi-site operator node.
        for owner in target.node_names().into_iter().cloned().collect::<Vec<V>>() {
            let members: FxHashSet<OperatorV> = owners
                .iter()
                .filter(|(_, candidate)| **candidate == owner)
                .map(|(node, _)| node.clone())
                .collect();
            if !is_connected_group(mpo_network, &members) {
                return Err(invalid(
                    "selected indices that share one tree node need operator MPO nodes forming one connected group; split the selection or restructure the operator",
                ));
            }
        }
        // The quotient topology: keep one edge per pair of distinct owners.
        let mut linked = FxHashSet::default();
        for (left, right) in mpo_network.edges() {
            let (Some(owner_left), Some(owner_right)) = (owners.get(&left), owners.get(&right))
            else {
                continue;
            };
            if owner_left == owner_right {
                continue;
            }
            let pair = if owner_left <= owner_right {
                (owner_left.clone(), owner_right.clone())
            } else {
                (owner_right.clone(), owner_left.clone())
            };
            if linked.insert(pair.clone()) {
                target.add_edge(&pair.0, &pair.1).map_err(merging)?;
            }
        }
        Ok(SubsetOperatorPlan {
            target,
            input_pairs,
            output_pairs,
        })
    }

    /// Compute balanced zip-up centers for every materialized term and enforce
    /// the exact tree block limit on non-chain topologies.
    pub(super) fn validate_exact_zipup_centers(
        terms: &[SubDomainTreeTN<V>],
        operator: &LinearOperator<IdxTensor, V>,
    ) -> Result<Vec<Option<V>>> {
        let operator_nodes: FxHashSet<V> = operator.mpo().node_names().into_iter().collect();
        let operator_bond = operator.mpo().link_dims().into_iter().max().unwrap_or(1);
        let operator_center = balanced_center(operator.mpo().site_index_network());
        let mut centers = Vec::with_capacity(terms.len());
        for term in terms {
            let state = term.data();
            let term_center = operator_center
                .clone()
                .or_else(|| balanced_center(state.site_index_network()));
            if let Some(term_center) = &term_center {
                let peak = tree_zipup_peak(
                    state.site_index_network(),
                    |left, right| {
                        state
                            .edge_between(left, right)
                            .and_then(|edge| state.bond_index(edge))
                            .map_or(1, IndexLike::dim)
                    },
                    &operator_nodes,
                    operator_bond,
                    term_center,
                );
                refuse_large_tree_block(peak, EXACT_TREE_BLOCK_LIMIT)?;
            }
            centers.push(term_center);
        }
        Ok(centers)
    }

    /// The zip-up center of every exact term: the balanced node of the term's
    /// own state, as the serial schedule chooses it.
    ///
    /// When `refuse_large_blocks` is set, a term whose largest exact block
    /// exceeds `EXACT_TREE_BLOCK_LIMIT` is refused before any application. A
    /// certified application forms no exact image and gates its own memory,
    /// so it passes `false`.
    pub(super) fn exact_term_centers(
        terms: &[SubDomainTreeTN<V>],
        operator: &LinearOperator<IdxTensor, V>,
        refuse_large_blocks: bool,
    ) -> Result<Vec<Option<V>>> {
        let operator_nodes: FxHashSet<V> = operator.mpo().node_names().into_iter().collect();
        let operator_bond = operator.mpo().link_dims().into_iter().max().unwrap_or(1);
        let mut centers = Vec::with_capacity(terms.len());
        for term in terms {
            let state = term.data();
            let term_center = balanced_center(state.site_index_network());
            if let Some(term_center) = &term_center {
                let peak = tree_zipup_peak(
                    state.site_index_network(),
                    |left, right| {
                        state
                            .edge_between(left, right)
                            .and_then(|edge| state.bond_index(edge))
                            .map_or(1, IndexLike::dim)
                    },
                    &operator_nodes,
                    operator_bond,
                    term_center,
                );
                if refuse_large_blocks {
                    refuse_large_tree_block(peak, EXACT_TREE_BLOCK_LIMIT)?;
                }
            }
            centers.push(term_center);
        }
        Ok(centers)
    }

    pub(super) fn ensure_untracked(&self) -> Result<()> {
        for (_, patch) in &self.patches {
            match patch {
                Patch::Stored(patch) => ensure_untracked_tree(patch.data())?,
                Patch::Product(pair) => {
                    ensure_untracked_tree(pair.0.data())?;
                    ensure_untracked_tree(pair.1.data())?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn prepare_subset_operator_on_session<OperatorV>(
        &self,
        center: &V,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        target: &SiteIndexNetwork<V, DynIndex>,
        options: &SubsetOperatorOptions,
        session: &mut Session<'_>,
    ) -> Result<PreparedSubsetOperator<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let terms = self.materialize_terms_on_session(center, session)?;
        let operator = operator
            .fuse_to_on_session(target, session)
            .map_err(merging)?;
        let amplification = if options.unitary {
            1.0
        } else {
            finite(operator.mpo().clone().norm_on_session(session)?)?
        };
        Ok(PreparedSubsetOperator {
            terms,
            operator,
            amplification,
        })
    }

    pub(super) fn prepare_subset_images_on_session<OperatorV>(
        &self,
        center: &V,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        selection: &[DynIndex],
        options: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
        session: &mut Session<'_>,
    ) -> Result<PreparedImages<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let SubsetOperatorPlan {
            target,
            input_pairs,
            output_pairs,
        } = Self::plan_subset_operator(self, operator, selection)?;
        let PreparedSubsetOperator {
            terms,
            operator,
            amplification,
        } = self.prepare_subset_operator_on_session(center, operator, &target, options, session)?;
        // The same centers as the serial schedule: a different zip-up center
        // gives the same tensor with larger bonds. A certified application
        // forms no exact image and gates its own memory.
        let centers = Self::exact_term_centers(&terms, &operator, application.forms_exact_image())?;
        let scale = finite(amplification * self.scale)?;
        let application = application.prepare(scale, terms.len())?;
        let mut images = Vec::with_capacity(terms.len());
        for (term, term_center) in terms.into_iter().zip(centers) {
            images.push(apply_subset_image_on_session(
                term,
                term_center,
                &operator,
                &input_pairs,
                &output_pairs,
                selection,
                application,
                session,
            )?);
        }
        Ok(PreparedImages { images, scale })
    }

    // INVARIANT: this private lane route mirrors the serial preparation arguments
    // and adds only the caller's concurrency cap and executor.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_subset_images_on_lanes<OperatorV>(
        &self,
        center: &V,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        selection: &[DynIndex],
        options: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
        limit: Option<NonZeroUsize>,
        lanes: &mut TenferroLanes,
    ) -> Result<PreparedImages<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let SubsetOperatorPlan {
            target,
            input_pairs,
            output_pairs,
        } = Self::plan_subset_operator(self, operator, selection)?;
        let PreparedSubsetOperator {
            terms,
            operator,
            amplification,
        } = run_on_one_lane(lanes, |session| {
            self.prepare_subset_operator_on_session(center, operator, &target, options, session)
        })?;
        let centers = Self::exact_term_centers(&terms, &operator, application.forms_exact_image())?;
        let scale = finite(amplification * self.scale)?;
        let application = application.prepare(scale, terms.len())?;
        let images = run_bounded_jobs_on_lanes(
            lanes,
            terms.into_iter().zip(centers).collect(),
            limit,
            |(term, term_center), session| {
                apply_subset_image_on_session(
                    term,
                    term_center,
                    &operator,
                    &input_pairs,
                    &output_pairs,
                    selection,
                    application,
                    session,
                )
            },
        )?;
        Ok(PreparedImages { images, scale })
    }

    /// Apply `operator` to `selection` on every patch of `preimage`.
    ///
    /// This is the preparation seam shared by [`Self::from_subset_operator`] and
    /// [`super::schedule_merge_refine`]. Every result keeps the preimage patch
    /// support it came from, so a caller that schedules the transform over dyadic
    /// input leaves can recover that leaf geometry instead of inferring it from
    /// the spectator-only image projector. `application` selects how each patch
    /// is transformed and what error its image carries; the exact application
    /// leaves only backend roundoff.
    ///
    /// # Errors
    /// Propagates the selection, operator-mapping, node-merging, and application
    /// errors documented on [`Self::from_subset_operator`].
    pub(super) fn prepare_subset_images<OperatorV>(
        preimage: &Self,
        center: &V,
        operator: &LinearOperator<IdxTensor, OperatorV>,
        selection: &[DynIndex],
        options: &SubsetOperatorOptions,
        application: LeafApplication<'_, V>,
    ) -> Result<PreparedImages<V>>
    where
        OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let SubsetOperatorPlan {
            target,
            input_pairs,
            output_pairs,
        } = Self::plan_subset_operator(preimage, operator, selection)?;
        let operator = operator
            .restructure_to(&target, &RestructureOptions::default())
            .map_err(merging)?;

        // The output norm is deliberately not measured: doing so would need
        // either a global direct sum of the images (TreeTN addition adds bond
        // dimensions and restores the global-rank bottleneck) or a
        // pairwise-overlap Gram sum (O(M^2) and cancellation-prone). Scale the
        // preimage's reference scale by the operator's amplification factor
        // instead. `unitary = true` is the caller's guarantee of factor 1;
        // otherwise the selected-space operator's Frobenius norm is a norm-based
        // upper bound. Successive applications multiply these factors. The
        // scale is fixed before any application, because a certified
        // application takes its budget from it.
        let amplification = if options.unitary {
            1.0
        } else {
            // `TreeTN::norm` canonicalizes a clone; the MPO is gauge-invariant.
            finite(operator.mpo().clone().norm()?)?
        };
        let scale = finite(amplification * preimage.scale)?;

        // INVARIANT: unless the application is certified, the exact application
        // is always performed. It is the prepared image when the caller requests
        // no truncation, and the measured reference when the caller does, so an
        // approximate application never becomes a silent error that the report
        // would mis-attribute. A certified application is never compared with an
        // exact image: its proved bound is the charged error.
        //
        // It is a zip-up with a zero SVD threshold and no cap, centred at the
        // balanced node, not the naive local product: the naive product makes
        // every bond input bond × operator bond wide (7200 for a two-axis
        // interleaved Fourier transform at R = 10), while the zip-up keeps each
        // factorized block bounded by the physical dimension of the side it has
        // processed (#1279; see the design note on exact application in
        // `orthogonal-target-reconstruction.md`). The threshold must be explicit:
        // `svd_policy = None` resolves to the default relative cutoff, which is
        // not exact.
        //
        // On a chain every block is bounded on both sides by the physical
        // dimension. On other trees only the processed side is, so the largest
        // block is estimated for every term before any application, and a term
        // above `EXACT_TREE_BLOCK_LIMIT` is refused instead of allocated.
        let terms = preimage.materialize_terms(center)?;
        // The certified application forms no exact image; it estimates and
        // gates its own memory, and supports chains only.
        let centers = Self::exact_term_centers(&terms, &operator, application.forms_exact_image())?;
        let application = application.prepare(scale, terms.len())?;
        let mut images = Vec::with_capacity(preimage.patches.len());
        for (term, term_center) in terms.into_iter().zip(centers) {
            let exact_options = exact_apply_options(term_center);
            let apply_with = |options: ApplyOptions<V>| -> Result<TreeTN<IdxTensor, V>> {
                apply_linear_operator_to_indices(
                    &operator,
                    term.data(),
                    &input_pairs,
                    &output_pairs,
                    options,
                )
                .map_err(|error| {
                    PartitionedTreeTNError::tree(format!("subset operator apply: {error}"))
                })
            };
            let (data, error) = match application {
                PreparedLeafApplication::Certified(options) => {
                    let certified = apply_linear_operator_certified_to_indices(
                        &operator,
                        term.data(),
                        &input_pairs,
                        &output_pairs,
                        options,
                    )
                    .map_err(certified_failure)?;
                    let bound = certified.bound();
                    (certified.into_network(), bound)
                }
                PreparedLeafApplication::Measured(requested) => {
                    let exact = apply_with(exact_options)?;
                    let approximate = apply_with(requested.clone())?;
                    let mut difference = exact.axpby(1.0, &approximate, -1.0)?;
                    (approximate, finite(difference.norm()?)?)
                }
                PreparedLeafApplication::Isometric { .. } => {
                    return Err(invalid(
                        "OperatorApplication::Isometric needs an explicit execution engine; use schedule_merge_refine",
                    ));
                }
                PreparedLeafApplication::Exact => (apply_with(exact_options)?, 0.0),
            };
            // Images of disjoint patches generally overlap and the selected
            // constraints no longer hold, so keep only the spectator ones. The
            // original support stays as input provenance.
            let source = term.projector().clone();
            images.push(PreparedImage {
                image: SubDomainTreeTN::new(data, spectator_projector(&source, selection))?,
                source,
                error,
            });
        }

        Ok(PreparedImages { images, scale })
    }

    /// Return the target's reference scale, fixed at construction.
    ///
    /// It is the exact L2 norm for [`Self::from_partition`] and
    /// [`Self::from_tensor_products`], and a norm-based upper bound for
    /// [`Self::from_subset_operator`] with a general operator.
    ///
    /// # Examples
    /// ```
    /// use tensor4all_partitionedtreetn::{PartitionedTreeTN, reconstruction::ReconstructionTarget};
    /// use tensor4all_tensorbackend::CpuEngine;
    /// let target = ReconstructionTarget::from_partition(
    ///     &PartitionedTreeTN::<usize>::new(),
    ///     &mut CpuEngine::serial(),
    /// )?;
    /// assert_eq!(target.reference_scale(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reference_scale(&self) -> f64 {
        self.scale
    }

    /// Borrow the canonical patch supports, in the order [`Self::materialize_terms`] uses.
    ///
    /// Used by callers that must validate patch geometry before paying for
    /// operator application.
    pub(super) fn patch_projectors(&self) -> impl Iterator<Item = &Projector> {
        self.patches.iter().map(|(projector, _)| projector)
    }

    /// Exact L2 norm of each patch, in the order of [`Self::patch_projectors`];
    /// `None` when the target was built by [`Self::from_subset_operator`], whose
    /// reference scale is propagated through the operator rather than measured
    /// patch by patch.
    pub(super) fn patch_norms(&self) -> Option<&[f64]> {
        self.patch_norms.as_deref()
    }

    pub(super) fn site_positions(&self) -> FxHashMap<DynIndex, (V, usize, usize)> {
        let Some((_, patch)) = self.patches.first() else {
            return FxHashMap::default();
        };
        let factors: Vec<&SubDomainTreeTN<V>> = match patch {
            Patch::Stored(patch) => vec![patch],
            Patch::Product(pair) => vec![&pair.0, &pair.1],
        };
        let mut nodes = factors[0].data().node_names();
        nodes.sort();
        let mut positions = FxHashMap::default();
        for node in nodes {
            let mut axis = 0usize;
            for factor in &factors {
                for index in factor.data().node_site_indices(&node).unwrap_or_default() {
                    positions.insert(index.clone(), (node.clone(), axis, index.dim));
                    axis += 1;
                }
            }
        }
        positions
    }

    pub(super) fn logical_site_indices(&self) -> Vec<DynIndex> {
        let Some((_, patch)) = self.patches.first() else {
            return Vec::new();
        };
        let factors: Vec<&SubDomainTreeTN<V>> = match patch {
            Patch::Stored(patch) => vec![patch],
            Patch::Product(pair) => vec![&pair.0, &pair.1],
        };
        let mut nodes = factors[0].data().node_names();
        nodes.sort();
        nodes
            .into_iter()
            .flat_map(|node| {
                factors.iter().flat_map(move |patch| {
                    patch.data().node_site_indices(&node).unwrap_or_default()
                })
            })
            .collect()
    }

    pub(super) fn materialize_terms(&self, center: &V) -> Result<Vec<SubDomainTreeTN<V>>> {
        let mut terms = Vec::with_capacity(self.patches.len());
        for (projector, patch) in &self.patches {
            let data = match patch {
                Patch::Stored(patch) => {
                    ensure_center(patch.data(), center)?;
                    patch.data().clone()
                }
                Patch::Product(pair) => {
                    let (left, right) = pair.as_ref();
                    ensure_center(left.data(), center)?;
                    let spec = PartialContractionSpec {
                        contract_pairs: Vec::new(),
                        diagonal_pairs: Vec::new(),
                        output_order: None,
                    };
                    let options = ContractionOptions::default()
                        .with_svd_policy(SvdTruncationPolicy::new(0.0))
                        .with_qr_rtol(0.0);
                    partial_contract(left.data(), right.data(), &spec, center, options)?
                }
            };
            // Products and stored patches are zero outside their original
            // support. Retain that metadata until a requested output region
            // deliberately groups several original supports.
            terms.push(SubDomainTreeTN::new(data, projector.clone())?);
        }
        Ok(terms)
    }

    /// Materialize terms for scheduling on a caller-owned explicit
    /// `Session`, without re-masking already validated `Patch::Stored`
    /// subdomains and without entering the process-global execution backend.
    fn materialize_terms_on_session(
        &self,
        center: &V,
        session: &mut Session<'_>,
    ) -> Result<Vec<SubDomainTreeTN<V>>> {
        let mut terms = Vec::with_capacity(self.patches.len());
        for (projector, patch) in &self.patches {
            match patch {
                Patch::Stored(patch) => {
                    ensure_center(patch.data(), center)?;
                    terms.push(patch.as_ref().clone());
                }
                Patch::Product(pair) => {
                    let (left, right) = pair.as_ref();
                    ensure_center(left.data(), center)?;
                    let options = ContractionOptions::default()
                        .with_svd_policy(SvdTruncationPolicy::new(0.0))
                        .with_qr_rtol(0.0);
                    let data = tensor4all_treetn::contraction::contract_on_session(
                        left.data(),
                        right.data(),
                        center,
                        options,
                        session,
                    )
                    .map_err(PartitionedTreeTNError::from)?;
                    terms.push(SubDomainTreeTN::new_on_session(
                        data,
                        projector.clone(),
                        session,
                    )?);
                }
            }
        }
        Ok(terms)
    }
}

pub(super) struct PreparedSubsetOperator<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    pub(super) terms: Vec<SubDomainTreeTN<V>>,
    pub(super) operator: LinearOperator<IdxTensor, V>,
    pub(super) amplification: f64,
}

pub(super) struct SubsetTermBinding<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    pub(super) operator: &'a LinearOperator<IdxTensor, V>,
    pub(super) input_pairs: &'a [(DynIndex, DynIndex)],
    pub(super) output_pairs: &'a [(DynIndex, DynIndex)],
    pub(super) selection: &'a [DynIndex],
}

pub(super) fn apply_subset_term_with_truncation_on_session<V>(
    term: &SubDomainTreeTN<V>,
    center: Option<V>,
    binding: &SubsetTermBinding<'_, V>,
    truncation: &TruncationOptions,
    session: &mut Session<'_>,
) -> Result<SubDomainTreeTN<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let data = apply_subset_term_on_session(
        term.data(),
        binding.operator,
        binding.input_pairs,
        binding.output_pairs,
        stage0_apply_options(center, truncation),
        session,
    )?;
    SubDomainTreeTN::new_on_session(
        data,
        spectator_projector(term.projector(), binding.selection),
        session,
    )
}

/// Build zip-up apply options for Stage 0 leaf operator application.
///
/// When a bond cap is set without an SVD policy, an explicit zero threshold
/// preserves singular values until the cap requires truncation. Leaving the
/// policy unset would apply the global default SVD cutoff before reaching the
/// requested bond cap.
fn stage0_apply_options<V>(center: Option<V>, truncation: &TruncationOptions) -> ApplyOptions<V> {
    if truncation.svd_policy().is_none() && truncation.max_bond_dim().is_none() {
        return exact_apply_options(center);
    }
    ApplyOptions {
        svd_policy: truncation
            .svd_policy()
            .or(Some(SvdTruncationPolicy::new(0.0))),
        max_bond_dim: truncation.max_bond_dim(),
        center,
        ..ApplyOptions::zipup()
    }
}

// INVARIANT: the prepared operator and its bindings are shared by all leaves.
#[allow(clippy::too_many_arguments)]
fn apply_subset_image_on_session<V>(
    term: SubDomainTreeTN<V>,
    term_center: Option<V>,
    operator: &LinearOperator<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    selection: &[DynIndex],
    application: PreparedLeafApplication<'_, V>,
    session: &mut Session<'_>,
) -> Result<PreparedImage<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let source = term.projector().clone();
    let apply_with = |options, session: &mut Session<'_>| {
        apply_subset_term_on_session(
            term.data(),
            operator,
            input_pairs,
            output_pairs,
            options,
            session,
        )
    };
    let (data, error) = match application {
        PreparedLeafApplication::Certified(options) => {
            let certified = apply_linear_operator_certified_to_indices_on_session(
                operator,
                term.data(),
                input_pairs,
                output_pairs,
                options,
                session,
            )
            .map_err(certified_failure)?;
            let bound = certified.bound();
            (certified.into_network(), bound)
        }
        PreparedLeafApplication::Measured(requested) => {
            let exact = apply_with(exact_apply_options(term_center), session)?;
            let approximate = apply_with(requested.clone(), session)?;
            let error = MergeExecution::Session(session).difference_norm(&exact, &approximate)?;
            (approximate, error)
        }
        PreparedLeafApplication::Isometric {
            options,
            budget,
            defect,
            norm,
        } => apply_isometric_fit_on_session(
            operator,
            term.data(),
            input_pairs,
            output_pairs,
            options,
            IsometricCharge {
                budget,
                defect,
                norm,
            },
            session,
        )?,
        PreparedLeafApplication::Exact => {
            (apply_with(exact_apply_options(term_center), session)?, 0.0)
        }
    };
    Ok(PreparedImage {
        image: SubDomainTreeTN::new_on_session(
            data,
            spectator_projector(&source, selection),
            session,
        )?,
        source,
        error,
    })
}

/// Fit attempts after the first one before an isometric leaf is refused.
const ISOMETRIC_FIT_RETRIES: usize = 6;
/// Factor applied to the SVD threshold on an isometric retry whose larger
/// start cap cannot change the fit (see [`next_isometric_attempt`]).
const ISOMETRIC_RETRY_THRESHOLD_FACTOR: f64 = 0.1;
/// Zip-up start cap of an isometric fit whose options set neither cap.
const ISOMETRIC_DEFAULT_START_CAP: usize = 8;
/// Multiple of `f64::EPSILON` charged for the cancellation in
/// `||x||^2 + ||y||^2 - 2 Re <y|A|x>`.
const ISOMETRIC_ROUNDOFF_FACTOR: f64 = 64.0;

/// The charged error of a fit `y` of an operator `A` with
/// `||A^H A - I||_2 <= defect`: `sqrt(m^2 + defect ||x||^2)`, where
/// `m^2 = ||x||^2 + ||y||^2 - 2 Re <y|A|x>` plus a roundoff charge for the
/// cancellation, so a negative or tiny difference is never read as zero.
///
/// `m^2 = ||A x - y||^2 + (||x||^2 - ||A x||^2)`, and the last term is at
/// least `-defect ||x||^2`, so the charge bounds `||A x - y||` up to roundoff.
fn isometric_residual(
    input_norm: f64,
    output_norm: f64,
    overlap: AnyScalar,
    defect: f64,
) -> Result<f64> {
    let input_sq = input_norm * input_norm;
    let output_sq = output_norm * output_norm;
    let squared = input_sq + output_sq - 2.0 * overlap.real();
    let roundoff = ISOMETRIC_ROUNDOFF_FACTOR
        * f64::EPSILON
        * (input_sq + output_sq + 2.0 * overlap.real().abs());
    finite((squared.max(0.0) + roundoff + defect * input_sq).sqrt())
}

/// The charged error of a fit `y` when `||A x||^2` was measured:
/// `sqrt(||A x||^2 + ||y||^2 - 2 Re <y|A|x>)`, which is `||A x - y||` for the
/// stored operator, plus the roundoff charge of [`isometric_residual`] taken
/// on `max(||x||^2, ||A x||^2)`, so it is never below that charge's
/// roundoff term. No defect term.
fn measured_isometric_residual(
    input_norm: f64,
    image_sq: f64,
    output_norm: f64,
    overlap: AnyScalar,
) -> Result<f64> {
    let input_sq = input_norm * input_norm;
    let output_sq = output_norm * output_norm;
    let squared = image_sq + output_sq - 2.0 * overlap.real();
    let roundoff = ISOMETRIC_ROUNDOFF_FACTOR
        * f64::EPSILON
        * (input_sq.max(image_sq) + output_sq + 2.0 * overlap.real().abs());
    finite((squared.max(0.0) + roundoff).sqrt())
}

/// The start cap and SVD threshold of the isometric retry after an attempt
/// that missed its budget.
///
/// A fit misses its budget for one of two reasons. Its sweeps may not have
/// converged from a start capped too low, so the image holds less rank than
/// the threshold allows; a larger start fixes that, and a tighter threshold
/// would only keep more rank than the budget needs (#1845). Or the threshold
/// itself discards more than the budget; then a larger start changes nothing.
/// The start therefore doubles on every retry, up to `max_bond_dim`, and the
/// threshold shrinks by [`ISOMETRIC_RETRY_THRESHOLD_FACTOR`] only when the cap
/// could not have limited the failed attempt: its image stayed below its
/// start cap, or the start cannot grow any further.
///
/// # Arguments
///
/// * `start` - start cap of the failed attempt.
/// * `image_bond` - largest bond of the failed attempt's image.
/// * `threshold` - SVD threshold of the failed attempt.
/// * `max_bond_dim` - the caller's cap on every bond, if any.
///
/// Returns the start cap and threshold of the next attempt.
fn next_isometric_attempt(
    start: usize,
    image_bond: usize,
    threshold: f64,
    max_bond_dim: Option<usize>,
) -> (usize, f64) {
    let mut next = start.saturating_mul(2);
    if let Some(cap) = max_bond_dim {
        next = next.min(cap);
    }
    if next > start && image_bond >= start {
        (next, threshold)
    } else {
        (next, threshold * ISOMETRIC_RETRY_THRESHOLD_FACTOR)
    }
}

/// What an isometric fit may spend and how its error is charged.
#[derive(Clone, Copy)]
pub(super) struct IsometricCharge {
    /// The leaf's (or pass's) error budget.
    pub(super) budget: f64,
    /// The caller's bound on `||A^H A - I||_2`.
    pub(super) defect: f64,
    /// Whether `||A x||^2` is measured instead of charging `defect`.
    pub(super) norm: IsometricNorm,
}

/// Fit `operator` to `state` within `charge.budget`, charging each attempt
/// the error measured from its overlap plus the caller's defect term
/// `defect ||x||^2` (see [`isometric_residual`]). With
/// [`IsometricNorm::Measured`], `||A x||^2` is measured once, before the
/// attempts, and no defect term is charged
/// (see [`measured_isometric_residual`]); when the measurement's estimated
/// peak exceeds its memory limit, the defect term is charged instead.
///
/// The first attempt takes the caller's SVD policy, or by default a relative
/// discarded-tail threshold of `b / (||x|| sqrt(edges))`, where
/// `b = sqrt(budget^2 - defect ||x||^2)` is what the defect term leaves of
/// the budget (`b = budget` when `defect = 0`), and the caller's start cap
/// (`initial_max_bond_dim`, else `max_bond_dim`, else
/// [`ISOMETRIC_DEFAULT_START_CAP`]). Each retry doubles the start cap, which
/// never exceeds `max_bond_dim`, and tightens the threshold by
/// [`ISOMETRIC_RETRY_THRESHOLD_FACTOR`] only when a larger start cannot change
/// the fit ([`next_isometric_attempt`]). Returns the image and its charged
/// error. When the
/// defect term alone exceeds the budget, no fit is attempted.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_isometric_fit_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    options: &ApplyOptions<V>,
    charge: IsometricCharge,
    session: &mut Session<'_>,
) -> Result<(TreeTN<IdxTensor, V>, f64)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let IsometricCharge {
        budget,
        defect,
        norm,
    } = charge;
    let input_norm = finite(state.clone().norm_on_session(session).map_err(merging)?)?;
    // ||A x||^2 does not depend on the fit, so every attempt shares it.
    let image_sq = match norm {
        IsometricNorm::Defect => None,
        IsometricNorm::Measured { memory_limit } => linear_operator_image_norm_squared_on_session(
            operator,
            state,
            input_pairs,
            output_pairs,
            memory_limit,
            session,
        )
        .map_err(|error| PartitionedTreeTNError::tree(format!("isometric image norm: {error}")))?,
    };
    let defect_sq = if image_sq.is_some() {
        0.0
    } else {
        finite(defect * input_norm * input_norm)?
    };
    if defect_sq.sqrt() > budget {
        return Err(PartitionedTreeTNError::IsometricBudgetUnreachable {
            operation: "isometric operator application",
            residual: defect_sq.sqrt(),
            budget,
            attempts: 0,
        });
    }
    // The part of the budget the fit's own error may spend.
    let fit_budget = if defect_sq == 0.0 {
        budget
    } else {
        (budget * budget - defect_sq).max(0.0).sqrt()
    };
    let edges = state.node_count().saturating_sub(1).max(1) as f64;
    let base_policy = options.svd_policy.unwrap_or_else(|| {
        // A relative discarded-tail threshold of 1 already allows dropping
        // the whole spectrum (the rank stays at least 1), so the clamp loses
        // nothing. It keeps the threshold finite when the leaf is zero or
        // the budget dwarfs its norm, where the quotient would overflow.
        let threshold = (fit_budget / input_norm.max(f64::MIN_POSITIVE) / edges.sqrt())
            .clamp(f64::MIN_POSITIVE, 1.0);
        SvdTruncationPolicy::new(threshold).with_discarded_tail_sum()
    });
    // INVARIANT: `validate_isometric_options` rejected zero caps.
    let base_start = options
        .initial_max_bond_dim
        .or(options.max_bond_dim)
        .unwrap_or(ISOMETRIC_DEFAULT_START_CAP);
    let mut residual = f64::INFINITY;
    let mut start = match options.max_bond_dim {
        Some(cap) => base_start.min(cap),
        None => base_start,
    };
    let mut policy = base_policy;
    let mut last_image_bond = 0;
    for attempt in 0..=ISOMETRIC_FIT_RETRIES {
        if attempt > 0 {
            (start, policy.threshold) = next_isometric_attempt(
                start,
                last_image_bond,
                policy.threshold,
                options.max_bond_dim,
            );
        }
        let attempt_options = ApplyOptions {
            initial_max_bond_dim: Some(start),
            svd_policy: Some(policy),
            ..options.clone()
        };
        let (image, overlap) = apply_linear_operator_to_indices_with_overlap_on_session(
            operator,
            state,
            input_pairs,
            output_pairs,
            attempt_options,
            session,
        )
        .map_err(|error| PartitionedTreeTNError::tree(format!("isometric fit: {error}")))?;
        let output_norm = finite(image.clone().norm_on_session(session).map_err(merging)?)?;
        residual = match image_sq {
            Some(image_sq) => {
                measured_isometric_residual(input_norm, image_sq, output_norm, overlap)?
            }
            None => isometric_residual(input_norm, output_norm, overlap, defect)?,
        };
        if residual <= budget {
            return Ok((image, residual));
        }
        last_image_bond = image.link_dims().into_iter().max().unwrap_or(1);
    }
    Err(PartitionedTreeTNError::IsometricBudgetUnreachable {
        operation: "isometric operator application",
        residual,
        budget,
        attempts: ISOMETRIC_FIT_RETRIES + 1,
    })
}

fn exact_apply_options<V>(center: Option<V>) -> ApplyOptions<V> {
    ApplyOptions {
        svd_policy: Some(SvdTruncationPolicy::new(0.0)),
        max_bond_dim: None,
        center,
        ..ApplyOptions::zipup()
    }
}

fn apply_subset_term_on_session<V>(
    state: &TreeTN<IdxTensor, V>,
    operator: &LinearOperator<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    options: ApplyOptions<V>,
    session: &mut Session<'_>,
) -> Result<TreeTN<IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    apply_linear_operator_to_indices_on_session(
        operator,
        state,
        input_pairs,
        output_pairs,
        options,
        session,
    )
    .map_err(|error| PartitionedTreeTNError::tree(format!("subset operator apply: {error}")))
}

fn spectator_projector(source: &Projector, selection: &[DynIndex]) -> Projector {
    let mut projector = source.clone();
    for index in selection {
        projector.remove(index);
    }
    projector
}

/// Validated quotient topology and external index bindings for a subset operator.
pub(super) struct SubsetOperatorPlan<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    pub(super) target: SiteIndexNetwork<V, DynIndex>,
    pub(super) input_pairs: Vec<(DynIndex, DynIndex)>,
    pub(super) output_pairs: Vec<(DynIndex, DynIndex)>,
}

/// Wrap a node-merging failure with the operation that raised it.
pub(super) fn merging(error: tensor4all_treetn::TreeTNOperationError) -> PartitionedTreeTNError {
    PartitionedTreeTNError::tree(format!("subset operator node merging: {error}"))
}

/// True when `members` form one connected group using group-internal edges only.
///
/// Connectivity inside the group, not merely inside the whole operator, is what
/// makes local fusion of one owner's operator nodes possible.
fn is_connected_group<V>(network: &SiteIndexNetwork<V, DynIndex>, members: &FxHashSet<V>) -> bool
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if members.len() <= 1 {
        return true;
    }
    let Some(start) = members.iter().next() else {
        return true;
    };
    let mut seen = FxHashSet::default();
    let mut stack = vec![start.clone()];
    seen.insert(start.clone());
    while let Some(node) = stack.pop() {
        for neighbor in network.neighbors(&node) {
            if members.contains(&neighbor) && seen.insert(neighbor.clone()) {
                stack.push(neighbor);
            }
        }
    }
    seen.len() == members.len()
}

/// Largest block, in elements, that the exact application may form on a tree
/// that is not a chain: `2^28`, 4 GiB in complex `f64` (#1279).
///
/// A chain needs no limit, since the chain zip-up bounds every block on both
/// sides by the physical dimension; on other trees only the processed side is
/// bounded. The largest block measured on a chain, two interleaved axes at
/// R = 10, is about `2^24.3` elements.
const EXACT_TREE_BLOCK_LIMIT: usize = 1 << 28;

/// The nodes of `network` in depth-first order from `root`, each after its
/// parent, and every node's parent; empty when `root` is absent.
fn rooted_order<V>(network: &SiteIndexNetwork<V, DynIndex>, root: &V) -> (Vec<V>, FxHashMap<V, V>)
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut parent: FxHashMap<V, V> = FxHashMap::default();
    let mut order = Vec::new();
    if !network.has_node(root) {
        return (order, parent);
    }
    let mut stack = vec![root.clone()];
    let mut visited: FxHashSet<V> = [root.clone()].into_iter().collect();
    while let Some(node) = stack.pop() {
        for next in network.neighbors(&node) {
            if visited.insert(next.clone()) {
                parent.insert(next.clone(), node.clone());
                stack.push(next);
            }
        }
        order.push(node);
    }
    (order, parent)
}

/// The children of `node` under the rooting recorded in `parent`.
fn children<'a, V>(
    network: &'a SiteIndexNetwork<V, DynIndex>,
    parent: &'a FxHashMap<V, V>,
    node: &'a V,
) -> impl Iterator<Item = V> + 'a
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    network
        .neighbors(node)
        .filter(move |next| parent.get(next) == Some(node))
}

/// The node whose largest neighbouring subtree carries the fewest site bits,
/// ties broken by node order; `None` for an empty network.
///
/// A site's bits are `log2` of its dimension. The exact zip-up of
/// `prepare_subset_images` factorizes blocks bounded by the physical dimension
/// of the side already processed, which grows towards the centre; centring here
/// keeps that side at most about half of the total (#1279). On a chain this is
/// the middle by bits rather than the default endpoint.
fn balanced_center<V>(network: &SiteIndexNetwork<V, DynIndex>) -> Option<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut names: Vec<V> = network.node_names().into_iter().cloned().collect();
    names.sort();
    let root = names.first()?.clone();
    let bits = |node: &V| -> f64 {
        network.site_space(node).map_or(0.0, |sites| {
            sites.iter().map(|site| (site.dim() as f64).log2()).sum()
        })
    };
    let (order, parent) = rooted_order(network, &root);

    // Bits of the subtree below each node, children before parents.
    let mut below: FxHashMap<V, f64> = order
        .iter()
        .map(|node| (node.clone(), bits(node)))
        .collect();
    for node in order.iter().rev() {
        let own = below.get(node).copied().unwrap_or(0.0);
        if let Some(up) = parent.get(node) {
            if let Some(total) = below.get_mut(up) {
                *total += own;
            }
        }
    }
    let total = below.get(&root).copied().unwrap_or(0.0);

    names
        .into_iter()
        .map(|node| {
            let above = total - below.get(&node).copied().unwrap_or(0.0);
            let largest = children(network, &parent, &node)
                .map(|child| below.get(&child).copied().unwrap_or(0.0))
                .fold(above, f64::max);
            (largest, node)
        })
        // `min_by` keeps the first of equal minima, so ties go to the smaller name.
        .min_by(|left, right| left.0.total_cmp(&right.0))
        .map(|(_, node)| node)
}

/// An upper estimate, in elements, of the largest block the exact zip-up forms
/// when it applies an operator on `operator_nodes` to a state on `network`
/// centred at `center`; `None` on a chain, where the chain schedule bounds every
/// block (see [`EXACT_TREE_BLOCK_LIMIT`]).
///
/// It follows the tree zip-up from the leaves to `center`. A node outside the
/// centre whose subtree holds no operator node is emitted unchanged, so its
/// parent keeps only the state bond to it. Every other node contracts its
/// children's remainders with its own state and operator tensors into a block of
/// `(remainders × site dimensions) × (state bond × operator bond)` towards its
/// parent, and passes on a remainder no wider than the smaller of the two
/// factors; the centre's block has no parent side. `state_bond` gives the state's
/// bond dimension on an edge; every operator bond is taken as `operator_bond`,
/// the operator's largest, which overestimates bonds the operator only passes
/// through. The estimate is a float, so it does not overflow.
fn tree_zipup_peak<V>(
    network: &SiteIndexNetwork<V, DynIndex>,
    state_bond: impl Fn(&V, &V) -> usize,
    operator_nodes: &FxHashSet<V>,
    operator_bond: usize,
    center: &V,
) -> Option<f64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if network
        .node_names()
        .into_iter()
        .all(|node| network.neighbors(node).count() <= 2)
    {
        return None;
    }
    let site_dimension = |node: &V| -> f64 {
        network.site_space(node).map_or(1.0, |sites| {
            sites.iter().map(|site| site.dim() as f64).product()
        })
    };
    let (order, parent) = rooted_order(network, center);
    let mut acts: FxHashMap<V, bool> =
        FxHashMap::with_capacity_and_hasher(order.len(), Default::default());
    let mut remainder: FxHashMap<V, f64> =
        FxHashMap::with_capacity_and_hasher(order.len(), Default::default());
    let mut peak = 0.0_f64;
    for node in order.iter().rev() {
        let mut processed = site_dimension(node);
        let mut acts_below = operator_nodes.contains(node);
        for child in children(network, &parent, node) {
            processed *= remainder.get(&child).copied().unwrap_or(1.0);
            acts_below |= acts.get(&child).copied().unwrap_or(false);
        }
        acts.insert(node.clone(), acts_below);
        let Some(up) = parent.get(node) else {
            peak = peak.max(processed);
            continue;
        };
        let bond = state_bond(node, up) as f64;
        if acts_below {
            let outward = bond * operator_bond as f64;
            peak = peak.max(processed * outward);
            remainder.insert(node.clone(), processed.min(outward));
        } else {
            remainder.insert(node.clone(), bond);
        }
    }
    Some(peak)
}

/// Refuse an exact application whose estimated largest block exceeds `limit`
/// elements; `peak` is [`tree_zipup_peak`]'s estimate, `None` on a chain.
///
/// # Errors
/// Returns [`PartitionedTreeTNError::ResourceLimit`] when `peak` exceeds `limit`.
fn refuse_large_tree_block(peak: Option<f64>, limit: usize) -> Result<()> {
    match peak {
        Some(peak) if peak > limit as f64 => Err(PartitionedTreeTNError::ResourceLimit {
            operation: "exact subset operator application on a tree that is not a chain",
            limit: "zip-up block (elements; use a chain layout)",
            // `as` saturates a float above `usize::MAX`.
            value: peak as usize,
        }),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests;
