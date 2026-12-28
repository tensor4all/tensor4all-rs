//! ProjectedOperator: 3-chain environment for operator application.
//!
//! Computes `<psi|H|v>` efficiently for Tree Tensor Networks.
//!
//! # Index Mapping
//!
//! For MPOs where input/output site indices have different IDs from the state's
//! site indices (required because a tensor cannot have two indices with the same ID),
//! use `with_index_mappings` to define the correspondence.

use crate::error::TreeTNOperationError;
use std::collections::HashMap;
use std::hash::Hash;

use anyhow::Result;

use tensor4all_core::{
    conj_on_session, contract_pair_on_session, contract_with_options_on_session,
    permute_indices_on_session, AnyScalar, ContractionOptions as CoreContractionOptions, IdxTensor,
    IndexLike, PairwiseContractionOptions, TensorLike,
};
use tensor4all_tensorbackend::explicit::Session;

use super::environment::{EnvironmentCache, NetworkTopology};
use crate::operator::IndexMapping;
use crate::treetn::contraction::read_scalar_on_session;
use crate::treetn::TreeTN;

/// Execution strategy for projected environment and local operator tensor ops.
pub(crate) trait ProjectedTensorOps<T: TensorLike> {
    fn contract_refs(&mut self, tensors: &[&T]) -> Result<T>;
    fn contract_pair(&mut self, lhs: &T, rhs: &T) -> Result<T>;
    fn contract_or_outer_product(&mut self, lhs: &T, rhs: &T) -> Result<T>;
    fn conj(&mut self, tensor: &T) -> Result<T>;
    fn permuteinds(&mut self, tensor: &T, new_indices: &[T::Index]) -> Result<T>;
    /// The value of a rank-zero `tensor`.
    fn read_scalar(&mut self, tensor: &T) -> Result<AnyScalar>;
}

pub(crate) struct GlobalProjectedOps;

impl<T: TensorLike> ProjectedTensorOps<T> for GlobalProjectedOps {
    fn contract_refs(&mut self, tensors: &[&T]) -> Result<T> {
        T::contract(tensors).map_err(anyhow::Error::new)
    }

    fn contract_pair(&mut self, lhs: &T, rhs: &T) -> Result<T> {
        lhs.contract_pair(rhs).map_err(anyhow::Error::new)
    }

    fn contract_or_outer_product(&mut self, lhs: &T, rhs: &T) -> Result<T> {
        crate::treetn::contract_or_outer_product(lhs, rhs)
    }

    fn conj(&mut self, tensor: &T) -> Result<T> {
        Ok(tensor.conj())
    }

    fn permuteinds(&mut self, tensor: &T, new_indices: &[T::Index]) -> Result<T> {
        tensor.permuteinds(new_indices).map_err(anyhow::Error::new)
    }

    fn read_scalar(&mut self, tensor: &T) -> Result<AnyScalar> {
        tensor.to_scalar().map_err(anyhow::Error::new)
    }
}

pub(crate) struct SessionProjectedOps<'a, 'session> {
    session: &'a mut Session<'session>,
}

impl<'a, 'session> SessionProjectedOps<'a, 'session> {
    pub(crate) fn new(session: &'a mut Session<'session>) -> Self {
        Self { session }
    }
}

impl ProjectedTensorOps<IdxTensor> for SessionProjectedOps<'_, '_> {
    fn contract_refs(&mut self, tensors: &[&IdxTensor]) -> Result<IdxTensor> {
        match tensors {
            [only] => Ok((*only).clone()),
            [lhs, rhs] => {
                contract_pair_on_session(self.session, lhs, rhs, PairwiseContractionOptions::new())
                    .map_err(anyhow::Error::from)
            }
            _ => contract_with_options_on_session(
                self.session,
                tensors,
                CoreContractionOptions::new(),
            )
            .map_err(anyhow::Error::from),
        }
    }

    fn contract_pair(&mut self, lhs: &IdxTensor, rhs: &IdxTensor) -> Result<IdxTensor> {
        contract_pair_on_session(self.session, lhs, rhs, PairwiseContractionOptions::new())
            .map_err(anyhow::Error::from)
    }

    fn contract_or_outer_product(&mut self, lhs: &IdxTensor, rhs: &IdxTensor) -> Result<IdxTensor> {
        contract_pair_on_session(self.session, lhs, rhs, PairwiseContractionOptions::new())
            .map_err(anyhow::Error::from)
    }

    fn conj(&mut self, tensor: &IdxTensor) -> Result<IdxTensor> {
        conj_on_session(self.session, tensor).map_err(anyhow::Error::from)
    }

    fn permuteinds(
        &mut self,
        tensor: &IdxTensor,
        new_indices: &[tensor4all_core::DynIndex],
    ) -> Result<IdxTensor> {
        permute_indices_on_session(self.session, tensor, new_indices).map_err(anyhow::Error::from)
    }

    fn read_scalar(&mut self, tensor: &IdxTensor) -> Result<AnyScalar> {
        read_scalar_on_session(self.session, tensor)
    }
}

/// ProjectedOperator: Manages 3-chain environments for operator application.
///
/// This computes `<psi|H|v>` for each local region during the sweep.
///
/// For Tree Tensor Networks, the environment is computed by contracting
/// all tensors outside the "open region" into environment tensors.
/// The open region consists of nodes being updated in the current sweep step.
///
/// # Structure
///
/// For each edge (from, to) pointing towards the open region, we cache:
/// ```text
/// env[(from, to)] = contraction of:
///   - bra tensor at `from` (conjugated)
///   - operator tensor at `from`
///   - ket tensor at `from`
///   - all child environments (edges pointing away from `to`)
/// ```
///
/// This forms a "3-chain" sandwich: `<bra| H |ket>` contracted over
/// all nodes except the open region.
pub struct ProjectedOperator<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// The operator H
    operator: TreeTN<T, V>,
    /// Environment cache
    envs: EnvironmentCache<T, V>,
    /// Input index mapping (true site index -> MPO's internal input index)
    /// Used when MPO has internal indices different from state's site indices.
    input_mapping: Option<HashMap<V, IndexMapping<T::Index>>>,
    /// Output index mapping (true site index -> MPO's internal output index)
    output_mapping: Option<HashMap<V, IndexMapping<T::Index>>>,
    /// Stable temporary local mappings used to avoid regenerating temp indices
    /// on every projected operator application.
    temp_mapping: Option<HashMap<V, LocalIndexMapping<T::Index>>>,
    /// Operator tensors with internal site indices already replaced by stable
    /// temporary input/output indices.
    temp_operator_tensors: HashMap<V, T>,
}

#[derive(Clone)]
struct LocalIndexMapping<I> {
    true_in: I,
    internal_in: I,
    temp_in: I,
    true_out: I,
    internal_out: I,
    temp_out: I,
}

fn build_temp_mappings<V, I>(
    input_mapping: &HashMap<V, IndexMapping<I>>,
    output_mapping: &HashMap<V, IndexMapping<I>>,
) -> HashMap<V, LocalIndexMapping<I>>
where
    V: Clone + Hash + Eq,
    I: IndexLike,
{
    let mut mappings = HashMap::with_capacity(input_mapping.len().min(output_mapping.len()));
    for (node, input) in input_mapping {
        if let Some(output) = output_mapping.get(node) {
            mappings.insert(
                node.clone(),
                LocalIndexMapping {
                    true_in: input.true_index.clone(),
                    internal_in: input.internal_index.clone(),
                    temp_in: input.internal_index.sim(),
                    true_out: output.true_index.clone(),
                    internal_out: output.internal_index.clone(),
                    temp_out: output.internal_index.sim(),
                },
            );
        }
    }
    mappings
}

enum ContractOperand<'a, T> {
    Borrowed(&'a T),
    Owned(T),
}

impl<'a, T> ContractOperand<'a, T> {
    fn as_ref(&'a self) -> &'a T {
        match self {
            Self::Borrowed(tensor) => tensor,
            Self::Owned(tensor) => tensor,
        }
    }
}

fn same_index_set<I: IndexLike>(left: &[I], right: &[I]) -> bool {
    left.len() == right.len()
        && left.iter().all(|left_idx| {
            right
                .iter()
                .any(|right_idx| left_idx == right_idx && left_idx.dim() == right_idx.dim())
        })
}

impl<T, V> ProjectedOperator<T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id:
        Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync + 'static,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Create a new ProjectedOperator.
    pub fn new(operator: TreeTN<T, V>) -> Self {
        Self {
            operator,
            envs: EnvironmentCache::new(),
            input_mapping: None,
            output_mapping: None,
            temp_mapping: None,
            temp_operator_tensors: HashMap::new(),
        }
    }

    /// Create a new ProjectedOperator with index mappings from a LinearOperator.
    ///
    /// The mappings define how state's site indices relate to MPO's internal indices.
    /// This is required when the MPO uses internal indices (s_in_tmp, s_out_tmp)
    /// that differ from the state's site indices.
    pub fn with_index_mappings(
        operator: TreeTN<T, V>,
        input_mapping: HashMap<V, IndexMapping<T::Index>>,
        output_mapping: HashMap<V, IndexMapping<T::Index>>,
    ) -> Self {
        let temp_mapping = build_temp_mappings(&input_mapping, &output_mapping);
        Self {
            operator,
            envs: EnvironmentCache::new(),
            input_mapping: Some(input_mapping),
            output_mapping: Some(output_mapping),
            temp_mapping: Some(temp_mapping),
            temp_operator_tensors: HashMap::new(),
        }
    }

    fn ensure_temp_operator_tensor(&mut self, node: &V) -> Result<()> {
        if self.temp_operator_tensors.contains_key(node) {
            return Ok(());
        }
        let Some(mapping) = self
            .temp_mapping
            .as_ref()
            .and_then(|mappings| mappings.get(node))
        else {
            return Ok(());
        };
        let node_idx = self
            .operator
            .node_index(node)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in operator", node))?;
        let tensor = self
            .operator
            .tensor(node_idx)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found in operator"))?;
        let tensor = tensor
            .replaceind(&mapping.internal_in, &mapping.temp_in)?
            .replaceind(&mapping.internal_out, &mapping.temp_out)?;
        self.temp_operator_tensors.insert(node.clone(), tensor);
        Ok(())
    }

    pub(crate) fn operator(&self) -> &TreeTN<T, V> {
        &self.operator
    }

    pub(crate) fn input_mapping(&self) -> Option<&HashMap<V, IndexMapping<T::Index>>> {
        self.input_mapping.as_ref()
    }

    pub(crate) fn output_mapping(&self) -> Option<&HashMap<V, IndexMapping<T::Index>>> {
        self.output_mapping.as_ref()
    }

    /// Apply the operator to a local tensor: compute `H|v⟩` at the current position.
    ///
    /// If index mappings are set (via `with_index_mappings`), this method:
    /// 1. Transforms input `v`'s site indices using **unique** temp indices (avoids duplicate IDs)
    /// 2. Contracts with MPO tensors and environment tensors
    /// 3. Transforms result's temp output indices back to true site indices
    /// 4. Replaces bra-side boundary bonds with ket-side so output lives in same space as `v`
    /// 5. Permutes result to `v`'s index order so output structure matches input
    ///
    /// # Arguments
    /// * `v` - The local tensor to apply the operator to
    /// * `region` - The nodes in the open region
    /// * `ket_state` - The current state |ket⟩ (used for ket in environment computation)
    /// * `bra_state` - The reference state ⟨bra| (used for bra in environment computation)
    ///
    ///   For V_in = V_out, this is the same as ket_state.
    ///   For V_in ≠ V_out, this should be a state in V_out.
    /// * `topology` - Network topology for traversal
    ///
    /// # Returns
    /// The result of applying H to v: `H|v⟩`, with same index set and order as `v`.
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when environment preparation fails, when a region node's
    /// operator mappings are missing or inconsistent, or when replacing indices
    /// or contracting the local tensors fails.
    ///
    pub fn apply<NT: NetworkTopology<V>>(
        &mut self,
        v: &T,
        region: &[V],
        ket_state: &TreeTN<T, V>,
        bra_state: &TreeTN<T, V>,
        topology: &NT,
    ) -> std::result::Result<T, TreeTNOperationError> {
        self.apply_with_ops(
            v,
            region,
            ket_state,
            bra_state,
            topology,
            &mut GlobalProjectedOps,
        )
    }

    pub(crate) fn apply_with_ops<NT: NetworkTopology<V>, Ops: ProjectedTensorOps<T>>(
        &mut self,
        v: &T,
        region: &[V],
        ket_state: &TreeTN<T, V>,
        bra_state: &TreeTN<T, V>,
        topology: &NT,
        ops: &mut Ops,
    ) -> std::result::Result<T, TreeTNOperationError> {
        self.ensure_environments_with_ops(region, ket_state, bra_state, topology, ops)?;

        let mut all_tensors = Vec::with_capacity(1 + region.len() + region.len().saturating_mul(2));
        let mut temp_out_to_true: Vec<(T::Index, T::Index)> = Vec::with_capacity(region.len());

        if let (Some(ref input_mapping), Some(ref output_mapping)) =
            (&self.input_mapping, &self.output_mapping)
        {
            // MPO-with-mappings path: use unique temp indices to avoid duplicate IDs.
            // Replace true_index -> temp_in on v (never use internal_index on v).
            // Use same temp_in/temp_out on op tensors so they contract with v.
            let mut per_node: Vec<Option<LocalIndexMapping<T::Index>>> =
                Vec::with_capacity(region.len());
            for node in region {
                match (input_mapping.get(node), output_mapping.get(node)) {
                    (Some(_), Some(_)) => {
                        let mapping = self
                            .temp_mapping
                            .as_ref()
                            .and_then(|mappings| mappings.get(node))
                            .cloned()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "Missing temporary index mapping for operator node {:?}",
                                    node
                                )
                            })?;
                        per_node.push(Some(mapping));
                    }
                    (None, None) => {
                        if self
                            .operator
                            .site_space(node)
                            .is_some_and(|site_space| !site_space.is_empty())
                        {
                            return Err(anyhow::anyhow!(
                                "Missing index mappings for operator node {:?} with non-empty site space",
                                node
                            ).into());
                        }
                        per_node.push(None);
                    }
                    (None, Some(_)) => {
                        return Err(
                            anyhow::anyhow!("Missing input_mapping for node {:?}", node).into()
                        );
                    }
                    (Some(_), None) => {
                        return Err(
                            anyhow::anyhow!("Missing output_mapping for node {:?}", node).into(),
                        );
                    }
                }
            }

            for (node, mapping) in region.iter().zip(per_node.iter()) {
                if mapping.is_some() {
                    self.ensure_temp_operator_tensor(node)?;
                }
            }

            if per_node.iter().any(Option::is_some) {
                let mut transformed_v = v.clone();
                for mapping in per_node.iter().flatten() {
                    transformed_v = transformed_v
                        .replaceind(&mapping.true_in, &mapping.temp_in)
                        .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))?;
                }
                all_tensors.push(ContractOperand::Owned(transformed_v));
            } else {
                all_tensors.push(ContractOperand::Borrowed(v));
            }

            for (node, mapping) in region.iter().zip(per_node.iter()) {
                if let Some(mapping) = mapping {
                    let t = self
                        .temp_operator_tensors
                        .get(node)
                        .ok_or_else(|| anyhow::anyhow!("missing cached operator tensor"))?;
                    temp_out_to_true.push((mapping.temp_out.clone(), mapping.true_out.clone()));
                    all_tensors.push(ContractOperand::Borrowed(t));
                } else {
                    let node_idx = self
                        .operator
                        .node_index(node)
                        .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in operator", node))?;
                    let tensor = self
                        .operator
                        .tensor(node_idx)
                        .ok_or_else(|| anyhow::anyhow!("Tensor not found in operator"))?;
                    all_tensors.push(ContractOperand::Borrowed(tensor));
                }
            }
        } else {
            // No mappings: plain path
            all_tensors.push(ContractOperand::Borrowed(v));
            for node in region {
                let node_idx = self
                    .operator
                    .node_index(node)
                    .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in operator", node))?;
                let tensor = self
                    .operator
                    .tensor(node_idx)
                    .ok_or_else(|| anyhow::anyhow!("Tensor not found in operator"))?;
                all_tensors.push(ContractOperand::Borrowed(tensor));
            }
        }

        // Collect environments from neighbors outside the region
        for node in region {
            for neighbor in topology.neighbors(node) {
                if region.contains(&neighbor) {
                    continue;
                }
                if let Some(env) = self.envs.get(&neighbor, node) {
                    all_tensors.push(ContractOperand::Borrowed(env));
                }
            }
        }

        let tensor_refs: Vec<&T> = all_tensors.iter().map(ContractOperand::as_ref).collect();
        let mut contracted = ops
            .contract_refs(&tensor_refs)
            .map_err(TreeTNOperationError::from)?;

        // Replace temp_out -> true_index
        for (temp_out, true_idx) in &temp_out_to_true {
            contracted = contracted
                .replaceind(temp_out, true_idx)
                .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))?;
        }

        // Bra -> ket boundary bonds in result so output lives in same space as v (ket bonds).
        for node in region {
            for neighbor in topology.neighbors(node) {
                if region.contains(&neighbor) {
                    continue;
                }
                let ket_edge = match ket_state.edge_between(node, &neighbor) {
                    Some(e) => e,
                    None => continue,
                };
                let bra_edge = match bra_state.edge_between(node, &neighbor) {
                    Some(e) => e,
                    None => continue,
                };
                let ket_bond = match ket_state.bond_index(ket_edge) {
                    Some(b) => b.clone(),
                    None => continue,
                };
                let bra_bond = match bra_state.bond_index(bra_edge) {
                    Some(b) => b.clone(),
                    None => continue,
                };
                if contracted.external_indices().iter().any(|i| i == &bra_bond) {
                    contracted = contracted
                        .replaceind(&bra_bond, &ket_bond)
                        .map_err(|e| TreeTNOperationError::from(anyhow::Error::new(e)))?;
                }
            }
        }

        // Align result to v's index order
        let v_inds = v.external_indices();
        let res_inds = contracted.external_indices();
        if same_index_set(&v_inds, &res_inds) {
            contracted = ops
                .permuteinds(&contracted, &v_inds)
                .map_err(TreeTNOperationError::from)?;
        }

        Ok(contracted)
    }

    /// Apply the operator projected to a bond-center tensor.
    ///
    /// This is used by one-site TDVP after factoring a site tensor as `Q * R`:
    /// the left endpoint environment is computed with the temporary `Q` tensor,
    /// the right endpoint environment is taken from the current state/reference
    /// environments, and the result is mapped back to the input bond-center
    /// index space.
    pub(crate) fn apply_edge_center<NT: NetworkTopology<V>>(
        &mut self,
        center: &T,
        edge: (&V, &V),
        left_tensors: (&T, &T),
        bra_to_ket_indices: &[(T::Index, T::Index)],
        states: (&TreeTN<T, V>, &TreeTN<T, V>),
        topology: &NT,
    ) -> Result<T> {
        let mut ops = GlobalProjectedOps;
        let (left, right) = edge;
        let (left_ket_tensor, left_bra_tensor) = left_tensors;
        let (ket_state, bra_state) = states;
        if !self.envs.contains(right, left) {
            let env = self.compute_environment_with_ops(
                right, left, ket_state, bra_state, topology, &mut ops,
            )?;
            self.envs.insert(right.clone(), left.clone(), env);
        }

        let left_env = self.compute_environment_from_node_tensors_with_ops(
            (left, right),
            (left_ket_tensor, left_bra_tensor),
            (ket_state, bra_state),
            topology,
            &mut ops,
        )?;
        let right_env = self
            .envs
            .get(right, left)
            .ok_or_else(|| anyhow::anyhow!("missing right environment for edge center"))?;

        let mut contracted = T::contract(&[center, &left_env, right_env])?;
        for (bra_idx, ket_idx) in bra_to_ket_indices {
            if contracted
                .external_indices()
                .iter()
                .any(|idx| idx == bra_idx)
            {
                contracted = contracted.replaceind(bra_idx, ket_idx)?;
            }
        }

        let center_inds = center.external_indices();
        let res_inds = contracted.external_indices();
        if same_index_set(&center_inds, &res_inds) {
            contracted = contracted.permuteinds(&center_inds)?;
        }

        Ok(contracted)
    }

    /// Ensure environments are computed for neighbors of the region.
    fn ensure_environments_with_ops<NT: NetworkTopology<V>, Ops: ProjectedTensorOps<T>>(
        &mut self,
        region: &[V],
        ket_state: &TreeTN<T, V>,
        bra_state: &TreeTN<T, V>,
        topology: &NT,
        ops: &mut Ops,
    ) -> Result<()> {
        for node in region {
            for neighbor in topology.neighbors(node) {
                if !region.contains(&neighbor) && !self.envs.contains(&neighbor, node) {
                    let env = self.compute_environment_with_ops(
                        &neighbor, node, ket_state, bra_state, topology, ops,
                    )?;
                    self.envs.insert(neighbor.clone(), node.clone(), env);
                }
            }
        }
        Ok(())
    }

    /// Recursively compute environment for edge (from, to).
    fn compute_environment_with_ops<NT: NetworkTopology<V>, Ops: ProjectedTensorOps<T>>(
        &mut self,
        from: &V,
        to: &V,
        ket_state: &TreeTN<T, V>,
        bra_state: &TreeTN<T, V>,
        topology: &NT,
        ops: &mut Ops,
    ) -> Result<T> {
        let node_idx_bra = bra_state
            .node_index(from)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in bra_state", from))?;
        let node_idx_ket = ket_state
            .node_index(from)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in ket_state", from))?;

        let tensor_bra = bra_state
            .tensor(node_idx_bra)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found in bra_state"))?;
        let tensor_ket = ket_state
            .tensor(node_idx_ket)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found in ket_state"))?;

        self.compute_environment_from_node_tensors_with_ops(
            (from, to),
            (tensor_ket, tensor_bra),
            (ket_state, bra_state),
            topology,
            ops,
        )
    }

    fn compute_environment_from_node_tensors_with_ops<
        NT: NetworkTopology<V>,
        Ops: ProjectedTensorOps<T>,
    >(
        &mut self,
        edge: (&V, &V),
        tensors: (&T, &T),
        states: (&TreeTN<T, V>, &TreeTN<T, V>),
        topology: &NT,
        ops: &mut Ops,
    ) -> Result<T> {
        let (from, to) = edge;
        let (tensor_ket, tensor_bra) = tensors;
        let (ket_state, bra_state) = states;
        let child_neighbors: Vec<V> = topology.neighbors(from).filter(|n| n != to).collect();

        for child in &child_neighbors {
            if !self.envs.contains(child, from) {
                let child_env = self.compute_environment_with_ops(
                    child, from, ket_state, bra_state, topology, ops,
                )?;
                self.envs.insert(child.clone(), from.clone(), child_env);
            }
        }

        let child_envs: Vec<&T> = child_neighbors
            .iter()
            .filter_map(|child| self.envs.get(child, from))
            .collect();
        let child_envs_is_empty = child_envs.is_empty();

        let node_idx_op = self
            .operator
            .node_index(from)
            .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in operator", from))?;
        let tensor_op = self
            .operator
            .tensor(node_idx_op)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found in operator"))?;

        let bra_conj = ops.conj(tensor_bra)?;

        let input_unmapped = self
            .input_mapping
            .as_ref()
            .is_none_or(|mapping| !mapping.contains_key(from));
        let output_unmapped = self
            .output_mapping
            .as_ref()
            .is_none_or(|mapping| !mapping.contains_key(from));
        let operator_site_is_empty = self
            .operator
            .site_space(from)
            .is_some_and(|site_space| site_space.is_empty());
        let no_site_spectator = input_unmapped && output_unmapped && operator_site_is_empty;

        let mut tensor_refs = Vec::with_capacity(3 + child_envs.len());

        if let Some(ref input_mapping) = self.input_mapping {
            if let Some(mapping) = input_mapping.get(from) {
                tensor_refs.push(ContractOperand::Owned(
                    tensor_ket.replaceind(&mapping.true_index, &mapping.internal_index)?,
                ));
            } else {
                tensor_refs.push(ContractOperand::Borrowed(tensor_ket));
            }
        } else {
            tensor_refs.push(ContractOperand::Borrowed(tensor_ket));
        }

        if !no_site_spectator {
            tensor_refs.push(ContractOperand::Borrowed(tensor_op));
        }

        if let Some(ref output_mapping) = self.output_mapping {
            if let Some(mapping) = output_mapping.get(from) {
                tensor_refs.push(ContractOperand::Owned(
                    bra_conj.replaceind(&mapping.true_index, &mapping.internal_index)?,
                ));
            } else {
                tensor_refs.push(ContractOperand::Owned(bra_conj));
            }
        } else {
            tensor_refs.push(ContractOperand::Owned(bra_conj));
        }

        tensor_refs.extend(child_envs.into_iter().map(ContractOperand::Borrowed));
        let tensor_refs = tensor_refs
            .iter()
            .map(ContractOperand::as_ref)
            .collect::<Vec<_>>();
        let contracted = if no_site_spectator && child_envs_is_empty {
            ops.contract_or_outer_product(tensor_refs[0], tensor_refs[1])?
        } else {
            ops.contract_refs(&tensor_refs)?
        };
        if no_site_spectator {
            ops.contract_pair(&contracted, tensor_op)
        } else {
            Ok(contracted)
        }
    }

    /// Compute the local dimension (size of the local Hilbert space).
    pub fn local_dimension(&self, region: &[V]) -> usize {
        let mut dim = 1;
        for node in region {
            if let Some(site_space) = self.operator.site_space(node) {
                for idx in site_space {
                    dim *= idx.dim();
                }
            }
        }
        dim
    }

    /// Invalidate caches affected by updates to the given region.
    pub fn invalidate<NT: NetworkTopology<V>>(&mut self, region: &[V], topology: &NT) {
        self.envs.invalidate(region, topology);
    }
}
