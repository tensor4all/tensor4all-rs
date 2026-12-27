//! Local update operations for TreeTN.
//!
//! This module provides APIs for:
//! - Extracting a sub-tree from a TreeTN (creating a new TreeTN object)
//! - Replacing a sub-tree with another TreeTN of the same appearance
//! - Generating sweep plans for local update algorithms (truncation, fitting)
//!
//! These operations are fundamental for local update algorithms in tensor networks.

use crate::error::TreeTNOperationError;
use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

use anyhow::Context;

use tensor4all_core::{IndexLike, TensorLike};

use super::TreeTN;
use crate::node_name_network::NodeNameNetwork;
use crate::CanonicalForm;

// ============================================================================
// Local Update Sweep Plan
// ============================================================================

/// A single step in a local update sweep.
///
/// Each step specifies:
/// - Which nodes to extract for local update
/// - Where the canonical center should be after the update
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalUpdateStep<V> {
    /// Nodes to extract for local update.
    /// For nsite=1: single node
    /// For nsite=2: two adjacent nodes (an edge)
    pub nodes: Vec<V>,

    /// The canonical center after this update step.
    /// For nsite=1: same as `nodes[0]`.
    /// For nsite=2: the node in the direction of the next step.
    pub new_center: V,
}

/// A complete sweep plan for local updates.
///
/// Generated from an Euler tour, this plan specifies the sequence of
/// local update operations for algorithms like truncation and fitting.
///
/// # Sweep Direction
/// The sweep follows an Euler tour starting from the root, visiting each
/// edge twice (forward and backward). This ensures all bonds are updated
/// in both directions, which is essential for algorithms like DMRG/TEBD.
///
/// # nsite Parameter
/// - `nsite=1`: Single-site updates. Each step extracts one node.
/// - `nsite=2`: Two-site updates. Each step extracts two adjacent nodes (an edge).
///
/// Two-site updates are more expensive but can change bond dimensions and
/// are necessary for algorithms like TDVP-2 or two-site DMRG.
#[derive(Debug, Clone)]
pub struct LocalUpdateSweepPlan<V> {
    /// The sequence of update steps.
    pub steps: Vec<LocalUpdateStep<V>>,

    /// Number of sites per update (1 or 2).
    pub nsite: usize,
}

impl<V> LocalUpdateSweepPlan<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Generate a sweep plan from a TreeTN's topology.
    ///
    /// Convenience method that extracts the NodeNameNetwork topology from a TreeTN.
    pub fn from_treetn<T>(treetn: &TreeTN<T, V>, root: &V, nsite: usize) -> Option<Self>
    where
        T: TensorLike,
    {
        Self::new(treetn.site_index_network().topology(), root, nsite)
    }

    /// Generate a sweep plan from a NodeNameNetwork.
    ///
    /// Uses Euler tour traversal to visit all edges in both directions.
    ///
    /// # Arguments
    /// * `network` - The network topology
    /// * `root` - The starting node for the sweep
    /// * `nsite` - Number of sites per update (1 or 2)
    ///
    /// # Returns
    /// A sweep plan, or `None` if the root doesn't exist or nsite is invalid.
    ///
    /// # Example
    /// For nsite=1 on chain A-B-C with root B:
    /// - Euler tour vertices: [B, A, B, C, B]
    /// - Steps: [(B, B), (A, A), (B, B), (C, C)] (each vertex except last)
    ///
    /// For nsite=2 on chain A-B-C with root B:
    /// - Euler tour edges: [(B,A), (A,B), (B,C), (C,B)]
    /// - Steps: [({B,A}, A), ({A,B}, B), ({B,C}, C), ({C,B}, B)]
    pub fn new(network: &NodeNameNetwork<V>, root: &V, nsite: usize) -> Option<Self> {
        if nsite != 1 && nsite != 2 {
            return None;
        }

        let root_idx = network.node_index(root)?;

        match nsite {
            1 => {
                // nsite=1: Use vertex sequence from Euler tour
                let vertices = network.euler_tour_vertices_by_index(root_idx);
                if vertices.is_empty() {
                    return Some(Self::empty(nsite));
                }

                // Each vertex (except the last return to root) is a step
                // The new_center is the current vertex itself
                let steps: Vec<_> = vertices
                    .iter()
                    .take(vertices.len().saturating_sub(1))
                    .filter_map(|&v| {
                        let name = network.node_name(v)?.clone();
                        Some(LocalUpdateStep {
                            nodes: vec![name.clone()],
                            new_center: name,
                        })
                    })
                    .collect();

                Some(Self { steps, nsite })
            }
            2 => {
                // nsite=2: Use edge sequence from Euler tour
                let edges = network.euler_tour_edges_by_index(root_idx);
                if edges.is_empty() {
                    // Single node: no edges to update
                    return Some(Self::empty(nsite));
                }

                // Each edge (u, v) becomes a step with nodes [u, v]
                // The new_center is v (the direction we're moving)
                let steps: Vec<_> = edges
                    .iter()
                    .filter_map(|&(u, v)| {
                        let u_name = network.node_name(u)?.clone();
                        let v_name = network.node_name(v)?.clone();
                        Some(LocalUpdateStep {
                            nodes: vec![u_name, v_name.clone()],
                            new_center: v_name,
                        })
                    })
                    .collect();

                Some(Self { steps, nsite })
            }
            _ => None,
        }
    }

    /// Create an empty sweep plan.
    pub fn empty(nsite: usize) -> Self {
        Self {
            steps: Vec::new(),
            nsite,
        }
    }

    /// Check if the plan is empty.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Number of update steps.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Iterate over the steps.
    pub fn iter(&self) -> impl Iterator<Item = &LocalUpdateStep<V>> {
        self.steps.iter()
    }
}

// ============================================================================
// Boundary edge/bond utilities
// ============================================================================

/// Boundary edge information: (node_in_region, neighbor_outside, bond_index).
///
/// Represents an edge connecting a node inside the region to a neighbor outside the region.
#[derive(Debug, Clone)]
pub struct BoundaryEdge<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq,
{
    /// Node inside the region
    pub node_in_region: V,
    /// Neighbor outside the region
    pub neighbor_outside: V,
    /// Bond index connecting node_in_region to neighbor_outside
    pub bond_index: T::Index,
}

/// Get all boundary edges for a given region in a TreeTN.
///
/// Returns edges connecting nodes inside the region to neighbors outside the region.
/// This is useful for maintaining stable bond IDs across updates (e.g., for environment cache consistency).
///
/// # Arguments
/// * `treetn` - The TreeTN to analyze
/// * `region` - Nodes that are inside the region
///
/// # Returns
/// Vector of boundary edges, each containing the node in region, neighbor outside, and bond index.
/// # Errors
///
/// This function is currently infallible: it always returns `Ok` and never
/// constructs a [`TreeTNOperationError`]. A region node or neighbor whose edge
/// or bond index is missing is silently skipped.
///
pub fn get_boundary_edges<T, V>(
    treetn: &TreeTN<T, V>,
    region: &[V],
) -> std::result::Result<Vec<BoundaryEdge<T, V>>, TreeTNOperationError>
where
    T: TensorLike,
    T::Index: IndexLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut boundary_edges = Vec::new();
    let region_set: HashSet<&V> = region.iter().collect();

    for node in region {
        for neighbor in treetn.site_index_network().neighbors(node) {
            if !region_set.contains(&neighbor) {
                // This is a boundary edge: node is in region, neighbor is outside
                if let Some(edge) = treetn.edge_between(node, &neighbor) {
                    if let Some(bond) = treetn.bond_index(edge) {
                        boundary_edges.push(BoundaryEdge {
                            node_in_region: node.clone(),
                            neighbor_outside: neighbor.clone(),
                            bond_index: bond.clone(),
                        });
                    }
                }
            }
        }
    }

    Ok(boundary_edges)
}

// ============================================================================
// LocalUpdater trait
// ============================================================================

/// Trait for local update operations during a sweep.
///
/// Implementors of this trait provide the actual update logic that transforms
/// a local subtree into an updated version. This allows different algorithms
/// (truncation, fitting, DMRG, TDVP) to share the same sweep infrastructure.
///
/// # Type Parameters
/// - `T`: Tensor type implementing TensorLike
/// - `V`: Node name type
///
/// # Workflow
/// During `apply_local_update_sweep`:
/// 1. For each step in the sweep plan:
///    a. Extract the subtree containing `step.nodes`
///    b. Call `update()` with the extracted subtree and step info
///    c. Replace the subtree in the original TreeTN with the updated one
///    d. Update the canonical center to `step.new_center`
pub trait LocalUpdater<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Optional hook called before performing an update step.
    ///
    /// This is called with the full TreeTN state *before* the update is applied.
    /// Implementors can use it to validate assumptions or prefetch/update caches.
    /// # Errors
    ///
    /// The default implementation is infallible and returns `Ok(())`;
    /// implementors may return a [`TreeTNOperationError`] when their validation
    /// or cache prefetch fails.
    ///
    fn before_step(
        &mut self,
        _step: &LocalUpdateStep<V>,
        _full_treetn_before: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        Ok(())
    }

    /// Update a local subtree.
    ///
    /// # Arguments
    /// * `subtree` - The extracted subtree to update
    /// * `step` - The current step information (nodes and new_center)
    /// * `full_treetn` - Reference to the full (global) TreeTN. This provides global context
    ///
    ///   (e.g., topology, neighbor relations, and index/bond metadata) that some update
    ///   algorithms may need. It may be unused by simple updaters.
    ///
    /// # Returns
    /// The updated subtree, which must have the same "appearance" as the input
    /// (same nodes, same external indices, same ortho_towards structure).
    ///
    /// # Errors
    ///
    /// Implementations return a [`TreeTNOperationError`] when the local update
    /// fails, for example a contraction, factorization, or shape mismatch.
    ///
    fn update(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
        full_treetn: &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>;

    /// Optional hook called after an update step has been applied to the full TreeTN.
    ///
    /// This is called after:
    /// - The updated subtree has been inserted back into the full TreeTN
    /// - The canonical center has been moved to `step.new_center`
    ///
    /// Implementors can use this to update caches that must see the post-update state.
    /// # Errors
    ///
    /// The default implementation is infallible and returns `Ok(())`;
    /// implementors may return a [`TreeTNOperationError`] when their cache
    /// update fails.
    ///
    fn after_step(
        &mut self,
        _step: &LocalUpdateStep<V>,
        _full_treetn_after: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        Ok(())
    }
}

/// Apply a local update sweep to a TreeTN.
///
/// This function orchestrates the sweep by:
/// 1. Iterating through the sweep plan
/// 2. For each step:
///    a. Validate that the canonical center is a single node within the extracted subtree
///    b. Extract the local subtree
///    c. Call the updater to transform it
///    d. Replace the subtree back into the TreeTN
///
/// # Arguments
/// * `treetn` - The TreeTN to update (modified in place)
/// * `plan` - The sweep plan specifying the update order
/// * `updater` - The local updater implementation
///
/// # Preconditions
/// - The TreeTN must be canonicalized with a single-node canonical center
/// - The canonical center must be within the first step's nodes
///
/// # Returns
/// `Ok(())` if the sweep completes successfully.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when the staged network is not canonicalized to a single
/// center, when that center is not within the current step's nodes, or when a
/// hook, subtree extraction/replacement, or canonical-region update fails.
///
pub fn apply_local_update_sweep<T, V, U>(
    treetn: &mut TreeTN<T, V>,
    plan: &LocalUpdateSweepPlan<V>,
    updater: &mut U,
) -> std::result::Result<(), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    U: LocalUpdater<T, V>,
{
    let mut staged = treetn.clone();

    for step in plan.iter() {
        // Validate: canonical_region must be a single node within the step's nodes
        let canonical_region = staged.canonical_region();
        if canonical_region.is_empty() {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!("TreeTN is not canonicalized: canonical_region is empty")
                    .context("apply_local_update_sweep: TreeTN must be canonicalized before sweep"),
            ));
        }
        if canonical_region.len() != 1 {
            return Err(TreeTNOperationError::invalid_configuration(
                anyhow::anyhow!(
                    "canonical_region must be a single node, got {} nodes",
                    canonical_region.len()
                )
                .context("apply_local_update_sweep: canonical_region must be a single node"),
            ));
        }
        let center_node = canonical_region.iter().next().ok_or_else(|| {
            anyhow::anyhow!("canonical_region reported one node but yielded none")
        })?;
        let step_nodes_set: HashSet<V> = step.nodes.iter().cloned().collect();
        if !step_nodes_set.contains(center_node) {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!(
                    "canonical_region {:?} is not within the extracted subtree {:?}",
                    center_node,
                    step.nodes
                )
                .context(
                    "apply_local_update_sweep: canonical_region must be within extracted subtree",
                ),
            ));
        }

        updater
            .before_step(step, &staged)
            .context("apply_local_update_sweep: LocalUpdater::before_step failed")?;

        // Extract subtree for the nodes in this step
        let subtree = staged.extract_subtree(&step.nodes)?;

        // Apply the update
        let updated_subtree = updater.update(subtree, step, &staged)?;

        // Replace the subtree back
        staged.replace_subtree(&step.nodes, &updated_subtree)?;

        // Update canonical center
        staged.set_canonical_region([step.new_center.clone()])?;

        updater
            .after_step(step, &staged)
            .context("apply_local_update_sweep: LocalUpdater::after_step failed")?;
    }

    *treetn = staged;
    Ok(())
}

// ============================================================================
// TruncateUpdater - LocalUpdater implementation for truncation
// ============================================================================

use tensor4all_core::{Canonical, DiscardedNorm, FactorizeOptions, SvdTruncationPolicy};

/// What the truncated SVD of one sweep step reports about its singular values.
///
/// A field is `None` when the factorization of the tensor type does not report it.
pub(super) struct StepSpectrum {
    /// The singular values that the step kept, nonincreasing.
    pub(super) retained: Option<Vec<f64>>,
    /// The norm that the step discarded.
    pub(super) discarded_norm: Option<DiscardedNorm>,
}

/// The two-site truncation step of an updater, with the spectrum of its SVD.
///
/// [`LocalUpdater::update`] of the truncation updaters is this step without the
/// spectrum; a truncation that reports what it discarded reads the spectrum.
pub(super) trait TruncateStep<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Truncate the edge of `step` in the two-node `subtree`.
    fn truncate_step(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
    ) -> std::result::Result<(TreeTN<T, V>, StepSpectrum), TreeTNOperationError>;
}

/// Truncation updater for nsite=2 sweeps.
///
/// This updater performs SVD-based truncation on two-site subtrees,
/// compressing bond dimensions while preserving the tensor train structure.
///
/// # Algorithm
/// For each step with nodes [A, B] where B is the new center:
/// 1. If the recorded gauge is [`CanonicalForm::Unitary`] with center A, as in
///    [`TreeTN::truncate`], B is an isometry and AB has the singular values of A.
///    Factorize A using SVD with truncation, `A = U S V^H`. U becomes the new A,
///    and `S V^H B` becomes the new B.
/// 2. Without that gauge, factorize the block AB the same way. U becomes the new
///    A, and `S V^H` becomes the new B.
/// 3. In both cases, if the bond is small enough to make the SVD cheaper, split
///    `A = Q R` by an exact QR first, use R in place of A, and multiply U by Q.
/// 4. B is the orthogonality center (isometry pointing towards B).
///
/// # Usage
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{apply_local_update_sweep, LocalUpdateSweepPlan, TreeTN, TruncateUpdater};
///
/// # fn main() -> anyhow::Result<()> {
/// let s0 = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(1);
/// let s1 = DynIndex::new_dyn(2);
/// let t0 = IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0])?;
/// let t1 = IdxTensor::from_dense(vec![bond, s1], vec![1.0, 0.0])?;
/// let mut treetn = TreeTN::<IdxTensor, usize>::from_tensors(vec![t0, t1], vec![0, 1])?;
/// treetn.canonicalize_mut(std::iter::once(0usize), Default::default())?;
///
/// let plan = LocalUpdateSweepPlan::from_treetn(&treetn, &0usize, 2).unwrap();
/// let mut updater = TruncateUpdater::new(
///     Some(4),
///     Some(tensor4all_core::SvdTruncationPolicy::new(1e-10)),
/// );
/// apply_local_update_sweep(&mut treetn, &plan, &mut updater)?;
///
/// assert_eq!(treetn.node_count(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct TruncateUpdater {
    /// Maximum bond dimension after truncation.
    pub max_bond_dim: Option<usize>,
    /// Explicit SVD truncation policy.
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// Caller-owned execution context. When set, the two-site SVD runs
    /// through the context-scoped factorization path; otherwise the legacy
    /// host path is used.
    pub context: Option<tensor4all_tensorbackend::ExecutionContext>,
}

impl TruncateUpdater {
    /// Create a new truncation updater.
    ///
    /// # Arguments
    /// * `max_bond_dim` - Maximum bond dimension (None for no limit)
    /// * `svd_policy` - SVD truncation policy override (None uses the global default)
    pub fn new(max_bond_dim: Option<usize>, svd_policy: Option<SvdTruncationPolicy>) -> Self {
        Self {
            max_bond_dim,
            svd_policy,
            context: None,
        }
    }

    /// Create a truncation updater bound to a caller-owned execution context.
    ///
    /// # Arguments
    /// * `max_bond_dim` - Maximum bond dimension (None for no limit)
    /// * `svd_policy` - SVD truncation policy override (None uses the global default)
    /// * `context` - Execution context owning the truncated tensors
    pub fn new_in(
        max_bond_dim: Option<usize>,
        svd_policy: Option<SvdTruncationPolicy>,
        context: tensor4all_tensorbackend::ExecutionContext,
    ) -> Self {
        Self {
            max_bond_dim,
            svd_policy,
            context: Some(context),
        }
    }
}

impl<T, V> LocalUpdater<T, V> for TruncateUpdater
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// # Errors
    ///
    /// Returns an error when the step does not have exactly two nodes, when a
    /// node, edge, bond, or tensor is missing, when the factorization options are
    /// invalid, or when contracting, factorizing, or replacing the updated
    /// tensors fails.
    ///
    fn update(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
        _full_treetn: &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError> {
        let (subtree, _) = self.truncate_step(subtree, step)?;
        Ok(subtree)
    }
}

impl<T, V> TruncateStep<T, V> for TruncateUpdater
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn truncate_step(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
    ) -> std::result::Result<(TreeTN<T, V>, StepSpectrum), TreeTNOperationError> {
        let context = self.context.as_ref();
        truncate_two_site_step_with(
            subtree,
            step,
            self.max_bond_dim,
            self.svd_policy,
            |tensor, left, opts| match context {
                Some(context) => tensor.factorize_in(left, opts, context),
                None => tensor.factorize(left, opts),
            },
            |lhs, rhs| T::contract(&[lhs, rhs]).map_err(anyhow::Error::from),
            super::global_stack::<T>,
            super::global_select::<T>,
        )
    }
}

/// Shared two-site truncation step parameterized by the tensor-level
/// factorization, contraction, and singleton-axis operations.
///
/// Both [`TruncateUpdater`] (eager / context-scoped) and
/// [`SessionTruncateUpdater`] (caller-owned explicit `Session`) delegate to
/// this single implementation so conditioning QR, empty-side handling, and
/// canonical-center updates cannot drift between routes.
#[allow(clippy::too_many_arguments)]
fn truncate_two_site_step_with<T, V, Factorize, Contract, Stack, Select>(
    mut subtree: TreeTN<T, V>,
    step: &LocalUpdateStep<V>,
    max_bond_dim: Option<usize>,
    svd_policy: Option<SvdTruncationPolicy>,
    factorize: Factorize,
    contract_pair: Contract,
    stack: Stack,
    select: Select,
) -> std::result::Result<(TreeTN<T, V>, StepSpectrum), TreeTNOperationError>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
    Factorize: Fn(
        &T,
        &[T::Index],
        &FactorizeOptions,
    ) -> std::result::Result<
        tensor4all_core::FactorizeResult<T>,
        tensor4all_core::FactorizeError,
    >,
    Contract: Fn(&T, &T) -> anyhow::Result<T>,
    Stack: Fn(&T, T::Index, isize) -> anyhow::Result<T>,
    Select: Fn(&T, &T::Index, usize) -> anyhow::Result<T>,
{
    if step.nodes.len() != 2 {
        return Err(anyhow::anyhow!(
            "TruncateUpdater requires exactly 2 nodes, got {}",
            step.nodes.len()
        )
        .into());
    }

    let node_a = &step.nodes[0];
    let node_b = &step.nodes[1];

    let idx_a = subtree
        .node_index(node_a)
        .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in subtree", node_a))?;
    let idx_b = subtree
        .node_index(node_b)
        .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in subtree", node_b))?;

    let edge_ab = subtree
        .edge_between(node_a, node_b)
        .ok_or_else(|| anyhow::anyhow!("No edge between {:?} and {:?}", node_a, node_b))?;
    let bond_ab = subtree
        .bond_index(edge_ab)
        .ok_or_else(|| anyhow::anyhow!("Bond index not found"))?
        .clone();

    let tensor_a = subtree
        .tensor(idx_a)
        .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?} in subtree", node_a))?;
    let tensor_b = subtree
        .tensor(idx_b)
        .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?} in subtree", node_b))?;

    let left_inds: Vec<_> = tensor_a
        .external_indices_cow()
        .iter()
        .filter(|idx| *idx != &bond_ab)
        .cloned()
        .collect();

    let mut options = FactorizeOptions::svd().with_canonical(Canonical::Left);
    if let Some(max_bond_dim) = max_bond_dim {
        options = options.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = svd_policy {
        options = options.with_svd_policy(policy);
    }
    options
        .validate()
        .map_err(|error| anyhow::anyhow!("Invalid factorization options: {error}"))?;

    // INVARIANT: with a unitary gauge centered at A, B is an isometry from its
    // other indices to the bond. Then `A B` has the singular values of `A`, and
    // `A = U S V^H` gives the SVD `U S (V^H B)` of the block, so B stays out of the
    // SVD. The recorded gauge is trusted here as `canonicalize` trusts it.
    let b_is_isometry = subtree.canonical_form == Some(CanonicalForm::Unitary)
        && subtree.canonical_region.len() == 1
        && subtree.canonical_region.contains(node_a)
        && subtree.ortho_towards_node(edge_ab) == Some(node_a);

    // Condition A by an exact QR when that makes the operand of the SVD smaller:
    // the bond is smaller than the rows and, if B enters the SVD, than its columns.
    let columns: usize = tensor_b
        .external_indices_cow()
        .iter()
        .filter(|index| *index != &bond_ab)
        .map(|index| index.dim())
        .product();
    let rows: usize = left_inds.iter().map(|index| index.dim()).product();
    let qr_options = FactorizeOptions::qr().with_qr_rtol(0.0);
    let operand_sides = if b_is_isometry {
        rows
    } else {
        rows.min(columns)
    };
    let conditioned = if operand_sides <= bond_ab.dim() {
        None
    } else {
        factorize(tensor_a, &left_inds, &qr_options)
            .ok()
            .filter(|qr| qr.rank == bond_ab.dim())
    };

    let (left_prefix, factor_input, factor_left_inds) = match conditioned {
        Some(qr) => {
            let reduced = if b_is_isometry {
                qr.right
            } else {
                contract_pair(&qr.right, tensor_b)
                    .context("Failed to contract the conditioned A with B")?
            };
            (Some(qr.left), reduced, vec![qr.bond_index])
        }
        None if b_is_isometry => (None, tensor_a.clone(), left_inds),
        None => (
            None,
            contract_pair(tensor_a, tensor_b).context("Failed to contract A and B")?,
            left_inds,
        ),
    };

    let factorize_result = super::factorize_allowing_empty_side_with(
        &factor_input,
        &factor_left_inds,
        |tensor, left| {
            factorize(tensor, left, &options)
                .map_err(|e| anyhow::anyhow!("Factorization failed: {e}"))
        },
        stack,
        select,
    )?;
    let spectrum = StepSpectrum {
        retained: factorize_result.singular_values,
        discarded_norm: factorize_result.discarded_norm,
    };

    let new_tensor_a = match left_prefix {
        Some(q) => contract_pair(&q, &factorize_result.left)
            .context("Failed to apply the conditioning QR to A")?,
        None => factorize_result.left,
    };
    let new_tensor_b = if b_is_isometry {
        contract_pair(&factorize_result.right, tensor_b)
            .context("Failed to apply the truncated bond matrix to B")?
    } else {
        factorize_result.right
    };
    let new_bond = factorize_result.bond_index;

    subtree.replace_edge_bond(edge_ab, new_bond.clone())?;
    subtree.replace_tensor_preserving_gauge(idx_a, new_tensor_a)?;
    subtree.replace_tensor_preserving_gauge(idx_b, new_tensor_b)?;
    subtree.set_ortho_towards(&new_bond, Some(step.new_center.clone()));
    subtree.set_canonical_region([step.new_center.clone()])?;

    Ok((subtree, spectrum))
}

/// Two-site truncation updater bound to a caller-owned explicit `Session`.
///
/// The explicit-session counterpart of [`TruncateUpdater`]: delegates to the
/// same two-site SVD truncation step while routing every QR, SVD, pairwise
/// contraction, and singleton-axis stack/select through `session` so no call
/// enters the process-global execution backend.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::{
///     apply_local_update_sweep, CanonicalizationOptions, LocalUpdateSweepPlan,
///     SessionTruncateUpdater, TreeTN,
/// };
///
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let bond = DynIndex::new_dyn(2);
/// let mut tn = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![s0, bond.clone()], vec![1.0, 0.0, 0.0, 1.0])?,
///         IdxTensor::from_dense(vec![bond, s1], vec![1.0, 0.0, 0.0, 1.0])?,
///     ],
///     vec![0usize, 1usize],
/// )?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// tn.canonicalize_mut_on_session([0usize], CanonicalizationOptions::default(), &mut session)?;
/// let plan = LocalUpdateSweepPlan::from_treetn(&tn, &0usize, 2).unwrap();
/// let mut updater = SessionTruncateUpdater::new(Some(1), None, &mut session);
/// apply_local_update_sweep(&mut tn, &plan, &mut updater)?;
/// assert_eq!(tn.link_dims(), vec![1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SessionTruncateUpdater<'a, 'b> {
    pub(crate) max_bond_dim: Option<usize>,
    pub(crate) svd_policy: Option<SvdTruncationPolicy>,
    pub(crate) session: &'a mut tensor4all_tensorbackend::explicit::Session<'b>,
}

impl<'a, 'b> SessionTruncateUpdater<'a, 'b> {
    /// Create a new explicit-session two-site truncation updater.
    pub fn new(
        max_bond_dim: Option<usize>,
        svd_policy: Option<SvdTruncationPolicy>,
        session: &'a mut tensor4all_tensorbackend::explicit::Session<'b>,
    ) -> Self {
        Self {
            max_bond_dim,
            svd_policy,
            session,
        }
    }
}

impl<V> LocalUpdater<tensor4all_core::IdxTensor, V> for SessionTruncateUpdater<'_, '_>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn update(
        &mut self,
        subtree: TreeTN<tensor4all_core::IdxTensor, V>,
        step: &LocalUpdateStep<V>,
        _full_treetn: &TreeTN<tensor4all_core::IdxTensor, V>,
    ) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError> {
        let (subtree, _) = self.truncate_step(subtree, step)?;
        Ok(subtree)
    }
}

impl<V> TruncateStep<tensor4all_core::IdxTensor, V> for SessionTruncateUpdater<'_, '_>
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn truncate_step(
        &mut self,
        subtree: TreeTN<tensor4all_core::IdxTensor, V>,
        step: &LocalUpdateStep<V>,
    ) -> std::result::Result<
        (TreeTN<tensor4all_core::IdxTensor, V>, StepSpectrum),
        TreeTNOperationError,
    > {
        use tensor4all_core::{
            contract_pair_on_session, factorize_on_session, select_indices_on_session,
            stack_along_new_index_on_session, PairwiseContractionOptions,
        };

        let session = std::cell::RefCell::new(&mut *self.session);
        let contract_opts = PairwiseContractionOptions::default();
        truncate_two_site_step_with(
            subtree,
            step,
            self.max_bond_dim,
            self.svd_policy,
            |tensor, left, opts| {
                factorize_on_session(&mut session.borrow_mut(), tensor, left, opts)
            },
            |lhs, rhs| {
                contract_pair_on_session(&mut session.borrow_mut(), lhs, rhs, contract_opts)
                    .map_err(anyhow::Error::from)
            },
            |tensor, index, axis| {
                stack_along_new_index_on_session(&mut session.borrow_mut(), &[tensor], index, axis)
                    .map_err(anyhow::Error::from)
            },
            |tensor, index, position| {
                select_indices_on_session(
                    &mut session.borrow_mut(),
                    tensor,
                    std::slice::from_ref(index),
                    &[position],
                )
                .map_err(anyhow::Error::from)
            },
        )
    }
}

// ============================================================================
// Sub-tree extraction
// ============================================================================

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Extract a sub-tree from this TreeTN.
    ///
    /// Creates a new TreeTN containing only the specified nodes and their
    /// connecting edges. Tensors are cloned into the new TreeTN.
    ///
    /// # Arguments
    /// * `node_names` - The names of nodes to include in the sub-tree
    ///
    /// # Returns
    /// A new TreeTN containing the specified sub-tree, or an error if:
    /// - Any specified node doesn't exist
    /// - The specified nodes don't form a connected subtree
    ///
    /// # Notes
    /// - Bond indices between included nodes are preserved
    /// - Bond indices to excluded nodes become external (site) indices in the sub-tree
    /// - ortho_towards directions are copied for edges within the sub-tree
    /// - canonical_region is intersected with the extracted nodes
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when `node_names` is empty, when a name is unknown, when
    /// the nodes are not connected, or when copying a tensor or edge into the
    /// subtree fails.
    ///
    pub fn extract_subtree(
        &self,
        node_names: &[V],
    ) -> std::result::Result<Self, TreeTNOperationError>
    where
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
        V: Ord,
    {
        if node_names.is_empty() {
            return Err(TreeTNOperationError::invalid_configuration(
                anyhow::anyhow!("Cannot extract empty subtree"),
            ));
        }

        // Fast path for 1-node and 2-node subtrees (the common case in local update sweeps),
        // avoiding HashSet and neighbor-Vec allocations.
        if node_names.len() == 1 {
            let name = &node_names[0];
            let node_idx = self.graph.node_index(name).ok_or_else(|| {
                TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!("Node {:?} does not exist", name)
                        .context("extract_subtree: invalid node name"),
                )
            })?;
            let tensor = self
                .tensor(node_idx)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", name))?
                .clone();
            let mut subtree = TreeTN::<T, V>::new();
            subtree
                .add_tensor(name.clone(), tensor)
                .context("extract_subtree: failed to add tensor")?;
            if self.canonical_region.contains(name) {
                subtree.canonical_region.insert(name.clone());
                subtree.canonical_form = self.canonical_form;
            }
            return Ok(subtree);
        }

        if node_names.len() == 2 && node_names[0] != node_names[1] {
            let name_a = &node_names[0];
            let name_b = &node_names[1];
            let idx_a = self.graph.node_index(name_a).ok_or_else(|| {
                TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!("Node {:?} does not exist", name_a)
                        .context("extract_subtree: invalid node name"),
                )
            })?;
            let idx_b = self.graph.node_index(name_b).ok_or_else(|| {
                TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!("Node {:?} does not exist", name_b)
                        .context("extract_subtree: invalid node name"),
                )
            })?;
            let orig_edge = self.edge_between(name_a, name_b).ok_or_else(|| {
                TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!("Specified nodes do not form a connected subtree")
                        .context("extract_subtree: nodes must be connected"),
                )
            })?;
            let bond_index = self
                .bond_index(orig_edge)
                .ok_or_else(|| anyhow::anyhow!("Bond index not found"))?
                .clone();
            let tensor_a = self
                .tensor(idx_a)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", name_a))?
                .clone();
            let tensor_b = self
                .tensor(idx_b)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", name_b))?
                .clone();

            let mut subtree = TreeTN::<T, V>::new();
            let sub_a = subtree
                .add_tensor(name_a.clone(), tensor_a)
                .context("extract_subtree: failed to add tensor")?;
            let sub_b = subtree
                .add_tensor(name_b.clone(), tensor_b)
                .context("extract_subtree: failed to add tensor")?;
            subtree
                .connect(sub_a, &bond_index, sub_b, &bond_index)
                .context("extract_subtree: failed to connect nodes")?;
            if let Some(ortho_dir) = self.ortho_towards.get(&bond_index) {
                if ortho_dir == name_a || ortho_dir == name_b {
                    subtree.ortho_towards.insert(bond_index, ortho_dir.clone());
                }
            }
            if self.canonical_region.contains(name_a) {
                subtree.canonical_region.insert(name_a.clone());
            }
            if self.canonical_region.contains(name_b) {
                subtree.canonical_region.insert(name_b.clone());
            }
            if !subtree.canonical_region.is_empty() {
                subtree.canonical_form = self.canonical_form;
            }
            return Ok(subtree);
        }

        // Validate all nodes exist
        for name in node_names {
            if self.graph.node_index(name).is_none() {
                return Err(TreeTNOperationError::invalid_graph(
                    anyhow::anyhow!("Node {:?} does not exist", name)
                        .context("extract_subtree: invalid node name"),
                ));
            }
        }

        // Check connectivity: the specified nodes must form a connected subtree
        let node_indices: HashSet<_> = node_names
            .iter()
            .filter_map(|n| self.graph.node_index(n))
            .collect();

        if !self.site_index_network.is_connected_subset(&node_indices) {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!("Specified nodes do not form a connected subtree")
                    .context("extract_subtree: nodes must be connected"),
            ));
        }

        let node_name_set: HashSet<V> = node_names.iter().cloned().collect();

        // Create new TreeTN with extracted tensors
        let mut subtree = TreeTN::<T, V>::new();

        // Step 1: Add all nodes with their tensors
        for name in node_names {
            let node_idx = self
                .graph
                .node_index(name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} does not exist", name))?;
            let tensor = self
                .tensor(node_idx)
                .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", name))?
                .clone();

            subtree
                .add_tensor(name.clone(), tensor)
                .context("extract_subtree: failed to add tensor")?;
        }

        // Step 2: Add edges between nodes in the subtree
        // Track which edges we've already added to avoid duplicates
        let mut added_edges: HashSet<(V, V)> = HashSet::new();

        for name in node_names {
            let neighbors: Vec<V> = self.site_index_network.neighbors(name).collect();

            for neighbor in neighbors {
                // Only add edge if neighbor is also in the subtree
                if !node_name_set.contains(&neighbor) {
                    continue;
                }

                // Avoid adding the same edge twice (undirected)
                let edge_key = if *name < neighbor {
                    (name.clone(), neighbor.clone())
                } else {
                    (neighbor.clone(), name.clone())
                };

                if added_edges.contains(&edge_key) {
                    continue;
                }
                added_edges.insert(edge_key);

                // Get bond index from original TreeTN
                let orig_edge = self.edge_between(name, &neighbor).ok_or_else(|| {
                    anyhow::anyhow!("Edge not found between {:?} and {:?}", name, neighbor)
                })?;

                let bond_index = self
                    .bond_index(orig_edge)
                    .ok_or_else(|| anyhow::anyhow!("Bond index not found"))?
                    .clone();

                // Get node indices in new subtree
                let subtree_node_a = subtree
                    .graph
                    .node_index(name)
                    .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in subtree", name))?;
                let subtree_node_b = subtree
                    .graph
                    .node_index(&neighbor)
                    .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in subtree", neighbor))?;

                // Connect in subtree
                subtree
                    .connect(subtree_node_a, &bond_index, subtree_node_b, &bond_index)
                    .context("extract_subtree: failed to connect nodes")?;

                // Copy ortho_towards if it exists (keyed by full bond index)
                if let Some(ortho_dir) = self.ortho_towards.get(&bond_index) {
                    // Only copy if the direction node is in the subtree
                    if node_name_set.contains(ortho_dir) {
                        subtree
                            .ortho_towards
                            .insert(bond_index.clone(), ortho_dir.clone());
                    }
                }
            }
        }

        // Step 3: Set canonical_region to intersection with extracted nodes
        let new_center: HashSet<V> = self
            .canonical_region
            .intersection(&node_name_set)
            .cloned()
            .collect();
        subtree.canonical_region = new_center;

        // Copy canonical_form if any center nodes were included
        if !subtree.canonical_region.is_empty() {
            subtree.canonical_form = self.canonical_form;
        }

        Ok(subtree)
    }
}

// ============================================================================
// Sub-tree replacement
// ============================================================================

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Replace a sub-tree with another TreeTN of the same topology.
    ///
    /// This method replaces the tensors and ortho_towards directions for a subset
    /// of nodes with those from another TreeTN. The replacement TreeTN must have
    /// the same topology (nodes and edges) as the sub-tree being replaced.
    ///
    /// # Arguments
    /// * `node_names` - The names of nodes to replace
    /// * `replacement` - The TreeTN to use as replacement
    ///
    /// # Returns
    /// `Ok(())` if the replacement succeeds, or an error if:
    /// - Any specified node doesn't exist
    /// - The replacement doesn't have the same topology as the extracted sub-tree
    /// - Tensor replacement fails
    ///
    /// # Notes
    /// - The replacement TreeTN must have the same nodes, edges, and site indices
    /// - Bond dimensions may differ (this is the typical use case for truncation)
    /// - ortho_towards may differ (will be copied from replacement)
    /// - The original TreeTN is modified in-place
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the current subtree cannot be extracted, when
    /// `replacement` has a different topology, or when a bond or tensor cannot be
    /// updated to the replacement value.
    ///
    pub fn replace_subtree(
        &mut self,
        node_names: &[V],
        replacement: &Self,
    ) -> std::result::Result<(), TreeTNOperationError>
    where
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
        V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    {
        if node_names.is_empty() {
            return Ok(()); // Nothing to replace
        }

        // Extract current subtree for comparison
        let current_subtree = self.extract_subtree(node_names)?;

        // Verify that replacement has the same topology (nodes and edges)
        // Note: site index network may differ due to bond dimension changes in truncation
        if !current_subtree.same_topology(replacement) {
            return Err(TreeTNOperationError::invalid_graph(
                anyhow::anyhow!(
                    "Replacement TreeTN does not have the same topology as the current subtree"
                )
                .context("replace_subtree: topology mismatch"),
            ));
        }

        let node_name_set: HashSet<V> = node_names.iter().cloned().collect();
        let mut processed_edges: HashSet<(V, V)> = HashSet::new();

        // Step 1: Update edge bond indices FIRST (before replacing tensors)
        // This is crucial because replace_tensor validates that tensors contain connection indices
        for name in node_names {
            let neighbors: Vec<V> = self.site_index_network.neighbors(name).collect();

            for neighbor in neighbors {
                // Only process edges within the subtree
                if !node_name_set.contains(&neighbor) {
                    continue;
                }

                let edge_key = if *name < neighbor {
                    (name.clone(), neighbor.clone())
                } else {
                    (neighbor.clone(), name.clone())
                };

                if processed_edges.contains(&edge_key) {
                    continue;
                }
                processed_edges.insert(edge_key.clone());

                // Get edges in both self and replacement
                let self_edge = self
                    .edge_between(name, &neighbor)
                    .ok_or_else(|| anyhow::anyhow!("Edge not found in self"))?;
                let replacement_edge = replacement
                    .edge_between(name, &neighbor)
                    .ok_or_else(|| anyhow::anyhow!("Edge not found in replacement"))?;

                // Get new bond index from replacement
                let new_bond = replacement
                    .bond_index(replacement_edge)
                    .ok_or_else(|| anyhow::anyhow!("Bond index not found in replacement"))?
                    .clone();

                // Update bond index in self
                self.replace_edge_bond(self_edge, new_bond.clone())
                    .with_context(|| {
                        format!(
                            "replace_subtree: failed to update bond between {:?} and {:?}",
                            name, neighbor
                        )
                    })?;

                // Copy ortho_towards from replacement (using the new bond)
                match replacement.ortho_towards.get(&new_bond) {
                    Some(dir) => {
                        self.ortho_towards.insert(new_bond, dir.clone());
                    }
                    None => {
                        self.ortho_towards.remove(&new_bond);
                    }
                }
            }
        }

        // Step 2: Replace tensors (now bond indices match)
        for name in node_names {
            let self_node_idx = self
                .graph
                .node_index(name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found", name))?;
            let replacement_node_idx = replacement
                .graph
                .node_index(name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in replacement", name))?;

            let new_tensor = replacement
                .tensor(replacement_node_idx)
                .ok_or_else(|| {
                    anyhow::anyhow!("Tensor not found for node {:?} in replacement", name)
                })?
                .clone();

            self.replace_tensor_preserving_gauge(self_node_idx, new_tensor)
                .with_context(|| {
                    format!(
                        "replace_subtree: failed to replace tensor at node {:?}",
                        name
                    )
                })?;
        }

        // Update canonical_region: remove old nodes, add from replacement
        for name in node_names {
            self.canonical_region.remove(name);
        }
        for name in &replacement.canonical_region {
            if node_name_set.contains(name) {
                self.canonical_region.insert(name.clone());
            }
        }

        // Update canonical_form if replacement has one
        if replacement.canonical_form.is_some() {
            self.canonical_form = replacement.canonical_form;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests;
