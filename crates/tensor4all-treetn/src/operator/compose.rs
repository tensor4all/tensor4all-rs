//! Composition of exclusive (non-overlapping) operators.
//!
//! This module provides functions to compose multiple operators that act on
//! non-overlapping regions into a single operator on the full target space.

use crate::error::TreeTNOperationError;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt::Debug;
use std::hash::Hash;

use anyhow::{Context, Result};
use petgraph::stable_graph::NodeIndex;

use tensor4all_core::{AnyScalar, IndexLike, TensorLike};

use super::index_mapping::IndexMapping;
use super::linear_operator::LinearOperator;
use super::Operator;
use crate::site_index_network::SiteIndexNetwork;
use crate::treetn::TreeTN;

/// Check if a set of operators are exclusive (non-overlapping) on the target network.
/// Operators are exclusive if:
/// 1. **Vertex-disjoint**: No two operators share a node
/// 2. **Connected subtrees**: Each operator's nodes form a connected subtree
/// 3. **Path-exclusive**: Paths between different operators don't cross other operators
/// # Arguments
/// * `target` - The target site index network (full space)
/// * `operators` - The operators to check
/// # Returns
/// `true` if operators are exclusive, `false` otherwise.
pub fn are_exclusive_operators<T, V, O>(
    target: &SiteIndexNetwork<V, T::Index>,
    operators: &[&O],
) -> bool
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    O: Operator<T, V>,
{
    // Collect node sets for each operator
    let node_sets: Vec<std::collections::HashSet<V>> =
        operators.iter().map(|op| op.node_names()).collect();

    // 1. Check vertex-disjoint
    for i in 0..node_sets.len() {
        for j in (i + 1)..node_sets.len() {
            if !node_sets[i].is_disjoint(&node_sets[j]) {
                return false;
            }
        }
    }

    // 2. Check each operator's nodes form a connected subtree in target
    for node_set in &node_sets {
        if node_set.is_empty() {
            continue;
        }

        // Convert to NodeIndex set
        let node_indices: std::collections::HashSet<NodeIndex> = node_set
            .iter()
            .filter_map(|name| target.node_index(name))
            .collect();

        if node_indices.len() != node_set.len() {
            // Some nodes don't exist in target
            return false;
        }

        if !target.is_connected_subset(&node_indices) {
            return false;
        }
    }

    // 3. Path-exclusive check: paths between operators should not cross other operators
    for i in 0..node_sets.len() {
        for j in (i + 1)..node_sets.len() {
            if !check_path_exclusive::<T, V>(target, &node_sets[i], &node_sets[j], &node_sets) {
                return false;
            }
        }
    }

    true
}

/// Check if paths between two operator regions don't cross other operators.
fn check_path_exclusive<T, V>(
    target: &SiteIndexNetwork<V, T::Index>,
    set_a: &std::collections::HashSet<V>,
    set_b: &std::collections::HashSet<V>,
    all_sets: &[std::collections::HashSet<V>],
) -> bool
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Find a node from each set
    let node_a = match set_a.iter().next() {
        Some(n) => n,
        None => return true, // Empty set
    };
    let node_b = match set_b.iter().next() {
        Some(n) => n,
        None => return true,
    };

    // Get path between them
    let idx_a = match target.node_index(node_a) {
        Some(idx) => idx,
        None => return false,
    };
    let idx_b = match target.node_index(node_b) {
        Some(idx) => idx,
        None => return false,
    };

    let path = match target.path_between(idx_a, idx_b) {
        Some(p) => p,
        None => return false, // No path means disconnected, which is fine for exclusivity
    };

    // Check that path nodes (excluding endpoints) don't belong to other operators
    let other_operator_nodes: FxHashSet<&V> = all_sets
        .iter()
        .filter(|s| *s != set_a && *s != set_b)
        .flat_map(|s| s.iter())
        .collect();

    for node_idx in &path[1..path.len().saturating_sub(1)] {
        if let Some(name) = target.node_name(*node_idx) {
            if other_operator_nodes.contains(name) {
                return false;
            }
        }
    }

    true
}

/// Whether any tensor of any of `operators` is complex: the identity factors
/// that complete them must then be complex too, so the composed network has
/// one scalar type.
pub(crate) fn any_complex_operator<T, V>(operators: &[&LinearOperator<T, V>]) -> bool
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    operators.iter().any(|op| {
        let mpo = &op.mpo;
        mpo.node_indices()
            .into_iter()
            .filter_map(|node| mpo.tensor(node))
            .any(|tensor| tensor.is_complex())
    })
}

/// `tensor` in the common scalar type: promoted to complex when `complex` and
/// it is real, unchanged otherwise.
pub(crate) fn in_common_dtype<T: TensorLike>(tensor: T, complex: bool) -> Result<T> {
    if complex && !tensor.is_complex() {
        Ok(tensor.scale(AnyScalar::new_complex(1.0, 0.0))?)
    } else {
        Ok(tensor)
    }
}

/// Tensor construction and outer-product leaves for operator composition.
pub(crate) trait ComposeOps<T: TensorLike> {
    fn in_common_dtype(&mut self, tensor: T, complex: bool) -> Result<T>;
    fn identity_factor(
        &mut self,
        inputs: &[T::Index],
        outputs: &[T::Index],
        complex: bool,
    ) -> Result<T>;
    fn ones(&mut self, indices: &[T::Index]) -> Result<T>;
    fn outer_product(&mut self, lhs: &T, rhs: &T) -> Result<T>;
}

/// Process-global operator composition leaves.
pub(crate) struct GlobalComposeOps;

impl<T: TensorLike> ComposeOps<T> for GlobalComposeOps {
    fn in_common_dtype(&mut self, tensor: T, complex: bool) -> Result<T> {
        in_common_dtype(tensor, complex)
    }

    fn identity_factor(
        &mut self,
        inputs: &[T::Index],
        outputs: &[T::Index],
        complex: bool,
    ) -> Result<T> {
        identity_factor(inputs, outputs, complex)
    }

    fn ones(&mut self, indices: &[T::Index]) -> Result<T> {
        T::ones(indices).map_err(anyhow::Error::from)
    }

    fn outer_product(&mut self, lhs: &T, rhs: &T) -> Result<T> {
        lhs.outer_product(rhs).map_err(anyhow::Error::from)
    }
}

/// Session-explicit operator composition leaves that build dense-compact
/// identity/ones tensors and run scaling and outer products on `session`,
/// never entering the process-global backend or emitting `Compact(Diag)`
/// payloads that `contract_pair_on_session` rejects.
pub(crate) struct SessionComposeOps<'a, 'session> {
    session: &'a mut tensor4all_tensorbackend::explicit::Session<'session>,
}

impl<'a, 'session> SessionComposeOps<'a, 'session> {
    pub(crate) fn new(
        session: &'a mut tensor4all_tensorbackend::explicit::Session<'session>,
    ) -> Self {
        Self { session }
    }
}

impl ComposeOps<tensor4all_core::IdxTensor> for SessionComposeOps<'_, '_> {
    fn in_common_dtype(
        &mut self,
        tensor: tensor4all_core::IdxTensor,
        complex: bool,
    ) -> Result<tensor4all_core::IdxTensor> {
        if complex && !tensor.is_complex() {
            tensor4all_core::scale_on_session(
                self.session,
                &tensor,
                AnyScalar::new_complex(1.0, 0.0),
            )
            .map_err(anyhow::Error::from)
        } else {
            Ok(tensor)
        }
    }

    fn identity_factor(
        &mut self,
        inputs: &[tensor4all_core::DynIndex],
        outputs: &[tensor4all_core::DynIndex],
        complex: bool,
    ) -> Result<tensor4all_core::IdxTensor> {
        tensor4all_core::structured_identity_tensor(inputs, outputs, complex)
            .map_err(anyhow::Error::from)
    }

    fn ones(
        &mut self,
        indices: &[tensor4all_core::DynIndex],
    ) -> Result<tensor4all_core::IdxTensor> {
        let len = indices.iter().try_fold(1usize, |acc, idx| {
            acc.checked_mul(idx.dim())
                .ok_or_else(|| anyhow::anyhow!("ones tensor size overflow"))
        })?;
        tensor4all_core::IdxTensor::from_dense_compact(indices.to_vec(), vec![1.0_f64; len])
            .map_err(anyhow::Error::from)
    }

    fn outer_product(
        &mut self,
        lhs: &tensor4all_core::IdxTensor,
        rhs: &tensor4all_core::IdxTensor,
    ) -> Result<tensor4all_core::IdxTensor> {
        use tensor4all_tensorbackend::StorageKind;
        if lhs.storage_kind() != StorageKind::Dense || rhs.storage_kind() != StorageKind::Dense {
            return tensor4all_core::structured_outer_product_ones(lhs, rhs)
                .map_err(anyhow::Error::from);
        }
        tensor4all_core::contract_pair_on_session(
            self.session,
            lhs,
            rhs,
            tensor4all_core::PairwiseContractionOptions::new(),
        )
        .map_err(anyhow::Error::from)
    }
}

/// The identity `T::delta(inputs, outputs)`, made complex when `complex`.
///
/// `T::delta` builds a real tensor; an operator completed by real identities
/// would mix scalar types, which callers that require one dtype per network
/// (such as `PartitionedTreeTN`) reject.
pub(crate) fn identity_factor<T: TensorLike>(
    inputs: &[T::Index],
    outputs: &[T::Index],
    complex: bool,
) -> Result<T> {
    in_common_dtype(T::delta(inputs, outputs)?, complex)
}

/// Compose exclusive LinearOperators into a single LinearOperator.
/// This function takes multiple non-overlapping operators and combines them into
/// a single operator that acts on the full target space. Gap positions (nodes not
/// covered by any operator) are filled with identity operators. The composed
/// network has one scalar type, the operators' common one: when any operator
/// tensor is complex, the real operator tensors and the identities are promoted
/// to complex (an exact conversion); otherwise everything stays real.
/// # Arguments
/// * `target` - The full site index network (defines the output structure)
/// * `operators` - Non-overlapping LinearOperators to compose
/// * `gap_site_indices` - Site indices for gap nodes: node_name -> [(input_index, output_index), ...]
/// # Returns
/// A LinearOperator representing the composed operator on the full target space.
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `operators` are not exclusive (they overlap or do not
/// form connected subtrees), when a target node has no operator and
/// `gap_site_indices` does not provide it, when an identity/ones tensor or an
/// outer product fails, or when building the composed [`TreeTN`] fails.
#[allow(clippy::type_complexity)]
pub fn compose_exclusive_linear_operators<T, V>(
    target: &SiteIndexNetwork<V, T::Index>,
    operators: &[&LinearOperator<T, V>],
    gap_site_indices: &std::collections::HashMap<V, Vec<(T::Index, T::Index)>>,
) -> std::result::Result<LinearOperator<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    compose_exclusive_linear_operators_inner(
        target,
        operators,
        gap_site_indices,
        true,
        &mut GlobalComposeOps,
    )
    .map_err(TreeTNOperationError::from)
}

/// Compose exclusive [`LinearOperator`]s on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session) without entering
/// the process-global execution backend.
///
/// Mirrors [`compose_exclusive_linear_operators`] using structured
/// diagonal/copy gap identities (never dense `side_dim^2` materialization) and
/// session-explicit scaling and outer products.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `operators` are not exclusive (they
/// overlap or do not form connected subtrees), when a target node has no
/// operator and `gap_site_indices` does not provide it, when a structured
/// identity/ones tensor or an outer product fails on `session`, or when
/// building the composed [`TreeTN`] fails.
///
/// # Examples
///
/// ```
/// use std::collections::{HashMap, HashSet};
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine, StorageKind};
/// use tensor4all_treetn::{
///     compose_exclusive_linear_operators_on_session, IndexMapping, LinearOperator,
///     SiteIndexNetwork, TreeTN,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let (s0_in, s0_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let (s1_in, s1_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let op_tensor = IdxTensor::from_dense_compact(
///     vec![s0_in.clone(), s0_out.clone()],
///     vec![1.0, 0.0, 0.0, 2.0],
/// )?;
/// let op = LinearOperator::new(
///     TreeTN::from_tensors(vec![op_tensor], vec![0usize])?,
///     HashMap::from([(0, IndexMapping { true_index: s0_in.clone(), internal_index: s0_in.clone() })]),
///     HashMap::from([(0, IndexMapping { true_index: s0_out.clone(), internal_index: s0_out.clone() })]),
/// )?;
/// let mut target = SiteIndexNetwork::new();
/// target.add_node(0usize, HashSet::from([s0_in.clone(), s0_out.clone()]))?;
/// target.add_node(1usize, HashSet::from([s1_in.clone(), s1_out.clone()]))?;
/// target.add_edge(&0, &1)?;
/// let gaps = HashMap::from([(1usize, vec![(s1_in, s1_out)])]);
/// let composed = compose_exclusive_linear_operators_on_session(&target, &[&op], &gaps, &mut session)?;
/// assert_eq!(composed.mpo().node_count(), 2);
/// let gap_idx = composed.mpo().node_index(&1).unwrap();
/// assert_ne!(composed.mpo().tensor(gap_idx).unwrap().storage_kind(), StorageKind::Dense);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::type_complexity)] // INVARIANT: matches `compose_exclusive_linear_operators`'s `gap_site_indices` map signature.
pub fn compose_exclusive_linear_operators_on_session<V>(
    target: &SiteIndexNetwork<V, tensor4all_core::DynIndex>,
    operators: &[&LinearOperator<tensor4all_core::IdxTensor, V>],
    gap_site_indices: &std::collections::HashMap<
        V,
        Vec<(tensor4all_core::DynIndex, tensor4all_core::DynIndex)>,
    >,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<LinearOperator<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut ops = SessionComposeOps::new(session);
    compose_exclusive_linear_operators_inner(target, operators, gap_site_indices, true, &mut ops)
        .map_err(TreeTNOperationError::from)
}

// INVARIANT: matches `compose_exclusive_linear_operators`'s `gap_site_indices` map signature.
#[allow(clippy::type_complexity)]
pub(crate) fn compose_exclusive_linear_operators_unchecked_with<T, V>(
    target: &SiteIndexNetwork<V, T::Index>,
    operators: &[&LinearOperator<T, V>],
    gap_site_indices: &std::collections::HashMap<V, Vec<(T::Index, T::Index)>>,
    ops: &mut impl ComposeOps<T>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    compose_exclusive_linear_operators_inner(target, operators, gap_site_indices, false, ops)
}

// INVARIANT: matches `compose_exclusive_linear_operators`'s `gap_site_indices` map signature.
#[allow(clippy::type_complexity)]
pub(crate) fn compose_exclusive_linear_operators_with<T, V>(
    target: &SiteIndexNetwork<V, T::Index>,
    operators: &[&LinearOperator<T, V>],
    gap_site_indices: &std::collections::HashMap<V, Vec<(T::Index, T::Index)>>,
    ops: &mut impl ComposeOps<T>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    compose_exclusive_linear_operators_inner(target, operators, gap_site_indices, true, ops)
}

#[allow(clippy::type_complexity)]
fn compose_exclusive_linear_operators_inner<T, V>(
    target: &SiteIndexNetwork<V, T::Index>,
    operators: &[&LinearOperator<T, V>],
    gap_site_indices: &std::collections::HashMap<V, Vec<(T::Index, T::Index)>>,
    validate_exclusivity: bool,
    ops: &mut impl ComposeOps<T>,
) -> Result<LinearOperator<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // 1. Validate exclusivity
    if validate_exclusivity && !are_exclusive_operators::<T, V, _>(target, operators) {
        return Err(anyhow::anyhow!(
            "Operators are not exclusive: they may overlap or not form connected subtrees"
        ))
        .context("compose_exclusive_linear_operators: operators must be exclusive");
    }

    // 2. Collect covered nodes and build node-to-operator map
    let covered: FxHashSet<V> = operators.iter().flat_map(|op| op.node_names()).collect();

    let mut node_to_operator: FxHashMap<V, usize> = FxHashMap::default();
    for (op_idx, op) in operators.iter().enumerate() {
        for name in op.node_names() {
            node_to_operator.insert(name, op_idx);
        }
    }

    // 3. Identify gap nodes
    let all_target_nodes: FxHashSet<V> = target.node_names().into_iter().cloned().collect();
    // Sorted so the composed MPO's node order (and hence its from_tensors edge
    // order) does not depend on hash-set iteration order.
    let mut gaps: Vec<V> = all_target_nodes.difference(&covered).cloned().collect();
    gaps.sort();
    let gap_set: FxHashSet<V> = gaps.iter().cloned().collect();

    // 4. Identify cross-component edges and create dummy link pairs
    // An edge is cross-component if endpoints are in different operators or one is a gap
    let mut dummy_links_for_node: FxHashMap<V, Vec<T::Index>> = FxHashMap::default();

    for (node_a, node_b) in target.edges() {
        let comp_a = node_to_operator.get(&node_a);
        let comp_b = node_to_operator.get(&node_b);
        let is_gap_a = gap_set.contains(&node_a);
        let is_gap_b = gap_set.contains(&node_b);

        let is_cross = match (comp_a, comp_b, is_gap_a, is_gap_b) {
            (Some(a), Some(b), false, false) => a != b,
            _ => true,
        };

        if is_cross {
            let (link_a, link_b) = T::Index::create_dummy_link_pair();
            dummy_links_for_node
                .entry(node_a.clone())
                .or_default()
                .push(link_a);
            dummy_links_for_node
                .entry(node_b.clone())
                .or_default()
                .push(link_b);
        }
    }

    // 5. Build tensors and mappings
    let complex = any_complex_operator(operators);
    let mut tensors: Vec<T> = Vec::new();
    let mut result_node_names: Vec<V> = Vec::new();
    let mut combined_input_mapping: FxHashMap<V, Vec<IndexMapping<T::Index>>> =
        FxHashMap::default();
    let mut combined_output_mapping: FxHashMap<V, Vec<IndexMapping<T::Index>>> =
        FxHashMap::default();

    // 5a. Add tensors from operators (with dummy links added via outer product).
    // `Operator::node_names` is a HashSet; visit it sorted for a deterministic
    // node order.
    for op in operators {
        let mut op_node_names: Vec<V> = op.node_names().into_iter().collect();
        op_node_names.sort();
        for name in op_node_names {
            let node_idx = op
                .mpo()
                .node_index(&name)
                .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in operator", name))?;
            let mut tensor = ops.in_common_dtype(
                op.mpo()
                    .tensor(node_idx)
                    .ok_or_else(|| anyhow::anyhow!("Tensor not found for node {:?}", name))?
                    .clone(),
                complex,
            )?;

            // Add dummy links via outer product with ones tensor
            if let Some(links) = dummy_links_for_node.get(&name) {
                for link in links {
                    let ones = ops.ones(std::slice::from_ref(link)).with_context(|| {
                        format!("Failed to create ones tensor for dummy link at {:?}", name)
                    })?;
                    tensor = ops.outer_product(&tensor, &ones).with_context(|| {
                        format!("Failed to add dummy link to tensor at {:?}", name)
                    })?;
                }
            }

            tensors.push(tensor);
            result_node_names.push(name.clone());

            // Copy mappings
            if let Some(input_maps) = op.get_input_mappings(&name) {
                combined_input_mapping.insert(name.clone(), input_maps.to_vec());
            }
            if let Some(output_maps) = op.get_output_mappings(&name) {
                combined_output_mapping.insert(name.clone(), output_maps.to_vec());
            }
        }
    }

    // 5b. Add identity tensors at gaps (with dummy links added via outer product)
    for gap_name in gaps {
        let index_pairs = gap_site_indices.get(&gap_name).ok_or_else(|| {
            anyhow::anyhow!("Site indices not provided for gap node {:?}", gap_name)
        })?;

        // Collect site indices for delta
        let input_indices: Vec<T::Index> = index_pairs.iter().map(|(i, _)| i.clone()).collect();
        let output_indices: Vec<T::Index> = index_pairs.iter().map(|(_, o)| o.clone()).collect();

        if !index_pairs.is_empty() {
            combined_input_mapping
                .entry(gap_name.clone())
                .or_insert_with(Vec::new)
                .extend(input_indices.iter().map(|index| IndexMapping {
                    true_index: index.clone(),
                    internal_index: index.clone(),
                }));
            combined_output_mapping
                .entry(gap_name.clone())
                .or_insert_with(Vec::new)
                .extend(output_indices.iter().map(|index| IndexMapping {
                    true_index: index.clone(),
                    internal_index: index.clone(),
                }));
        }

        // Create delta tensor for site indices
        let mut identity_tensor = ops
            .identity_factor(&input_indices, &output_indices, complex)
            .with_context(|| format!("Failed to build identity tensor for gap {:?}", gap_name))?;

        // Add dummy links via outer product (bond indices, not site indices)
        if let Some(links) = dummy_links_for_node.get(&gap_name) {
            for link in links {
                let ones = ops.ones(std::slice::from_ref(link)).with_context(|| {
                    format!(
                        "Failed to create ones tensor for dummy link at gap {:?}",
                        gap_name
                    )
                })?;
                identity_tensor =
                    ops.outer_product(&identity_tensor, &ones)
                        .with_context(|| {
                            format!("Failed to add dummy link to gap tensor {:?}", gap_name)
                        })?;
            }
        }

        tensors.push(identity_tensor);
        result_node_names.push(gap_name);
    }

    // 6. Create TreeTN from tensors
    let mpo = TreeTN::from_tensors(tensors, result_node_names)
        .context("compose_exclusive_linear_operators: failed to create TreeTN")?;

    Ok(LinearOperator::new_multi(
        mpo,
        combined_input_mapping.into_iter().collect(),
        combined_output_mapping.into_iter().collect(),
    )?)
}

#[cfg(test)]
mod tests;
