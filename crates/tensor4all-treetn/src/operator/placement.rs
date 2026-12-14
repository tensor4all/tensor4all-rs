//! Placing a [`LinearOperator`] on a state: node names and true indices in one
//! checked call.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::{IndexLike, TensorLike};

use super::index_mapping::IndexMapping;
use super::linear_operator::LinearOperator;
use super::mapping_check::{check_inputs_cover_node, held_index, HeldIndex};
use crate::error::TreeTNOperationError;
use crate::site_index_network::SiteIndexNetwork;

/// Which true indices a placed operator's outputs take; see
/// [`LinearOperator::place_on`].
///
/// The input side of a placement is owned by the state: inputs always take
/// the state's site indices. The output side is not, so the caller chooses.
///
/// # Examples
///
/// ```
/// use tensor4all_core::DynIndex;
/// use tensor4all_treetn::OutputPlacement;
///
/// let (own_output, wanted) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let outputs = OutputPlacement::Pairs(vec![(own_output, wanted.clone())]);
/// assert!(matches!(outputs, OutputPlacement::Pairs(ref pairs) if pairs[0].1 == wanted));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputPlacement<I> {
    /// Keep the operator's own output true indices (for example the fresh
    /// indices a constructor gave it).
    Own,
    /// Each output takes the state index its node's input was bound to, so the
    /// result lives in the state's site space. Only for operators with exactly
    /// one input and one output mapping at every node that has an output.
    StateIndices,
    /// Caller-given `(operator output true index, desired index)` pairs. An
    /// output not named keeps its own index. A desired index need not be an
    /// index of the state.
    Pairs(Vec<(I, I)>),
}

fn invalid_graph(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_graph(anyhow::anyhow!(message))
}

fn invalid_configuration(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_configuration(anyhow::anyhow!(message))
}

/// Where a true index sits among `mappings`: its node and position. Errors
/// when it is no mapping's true index, or several mappings' true index.
fn locate<V, I>(
    mappings: &HashMap<V, Vec<IndexMapping<I>>>,
    index: &I,
    role: &str,
) -> Result<(V, usize), TreeTNOperationError>
where
    V: Clone + Debug,
    I: IndexLike + Debug,
{
    let mut hits = mappings.iter().flat_map(|(node, list)| {
        list.iter()
            .enumerate()
            .filter(|(_, mapping)| mapping.true_index == *index)
            .map(move |(position, mapping)| (node.clone(), position, mapping.true_index.dim()))
    });
    match (hits.next(), hits.next()) {
        // Index equality ignores the dimension: the pair must name the
        // operator's index with its own dimension.
        (Some((_, _, dim)), None) if dim != index.dim() => Err(invalid_configuration(format!(
            "{role} pair names {index:?} with dimension {}, but the operator's {role} true \
             index has dimension {dim}",
            index.dim()
        ))),
        (Some((node, position, _)), None) => Ok((node, position)),
        (None, _) => Err(invalid_configuration(format!(
            "{role} pair names {index:?}, which is not an {role} true index of the operator"
        ))),
        (Some(_), Some(_)) => Err(invalid_configuration(format!(
            "{role} pair names {index:?}, which is the {role} true index of more than one mapping"
        ))),
    }
}

impl<T, V> LinearOperator<T, V>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq + Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Place the operator on a state: rename its nodes to state nodes and bind
    /// its true indices to the state's site indices, checked together.
    ///
    /// The operator is renamed with `nodes` (as by [`Self::rename_nodes`]).
    /// Then, at each operator node, which must be a state node, the true input
    /// indices are taken from the state's site space at that node:
    ///
    /// - an input named in `input_pairs` takes its paired state index, which
    ///   must be a site index of the state at the input's node;
    /// - another input takes the state site index of its dimension, when it is
    ///   the only unpaired one of that dimension at the node and the only
    ///   unpaired input of that dimension; otherwise the node is ambiguous and
    ///   refused, never matched to the first index that fits.
    ///
    /// Every state site index at an operator node must be bound to an input,
    /// so that the operator acts on all of them. The outputs then take the
    /// indices `outputs` selects. The result is accepted by
    /// [`apply_linear_operator`](crate::apply_linear_operator) and
    /// [`Self::to_state_network`] on that state's site space. Indices are
    /// compared by full index equality and by dimension: index equality ignores
    /// the dimension, so an index the state or the operator holds with another
    /// dimension is refused, not bound.
    ///
    /// # Arguments
    ///
    /// * `state` - The state's site index network, for example
    ///   `tree.site_index_network()`.
    /// * `nodes` - `(operator node, state node)` pairs; operator nodes not
    ///   listed keep their names. Empty when the names already agree.
    /// * `input_pairs` - `(operator true input index, state site index)`
    ///   pairs, as [`bind_linear_operator_indices`](crate::bind_linear_operator_indices)
    ///   takes them. Needed only at nodes with several inputs of one dimension,
    ///   such as multi-axis quantics nodes.
    /// * `outputs` - The output indices; see [`OutputPlacement`].
    ///
    /// # Returns
    ///
    /// The placed operator. On error the operator is consumed and no operator
    /// is returned; clone it first to keep it.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError::InvalidGraph`] when an operator node is
    /// not a state node, a paired state index is not a site index of the state
    /// at its input's node (the message names the node holding it), or a state
    /// site index at an operator node has no input (the message names the node
    /// and the index). Returns [`TreeTNOperationError::InvalidConfiguration`]
    /// when a pair names an index that is not exactly one mapping's true index,
    /// a paired index differs in dimension from the index the state or the
    /// operator holds, an index is paired twice, a dimension differs from the
    /// internal index,
    /// an input has no state site index of its dimension at its node, a node
    /// is ambiguous without pairs, [`OutputPlacement::StateIndices`] meets a
    /// node without exactly one input and one output mapping, two outputs get
    /// one index, or an output gets the site index of a state node the operator
    /// leaves as identity. Returns the errors of [`Self::rename_nodes`].
    ///
    /// # Examples
    ///
    /// A two-node operator built on nodes `0, 1` placed on nodes `2, 1` of a
    /// three-node chain, in reversed order, with the result in the state's
    /// site space:
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_treetn::{
    ///     apply_linear_operator, ApplyOptions, IndexMapping, LinearOperator, OutputPlacement,
    ///     TreeTN,
    /// };
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // State: a product state on a three-node chain.
    /// let sites: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    /// let bonds = [DynIndex::new_dyn(1), DynIndex::new_dyn(1)];
    /// let state = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![sites[0].clone(), bonds[0].clone()], vec![1.0, 2.0])?,
    ///         IdxTensor::from_dense(vec![bonds[0].clone(), sites[1].clone(), bonds[1].clone()], vec![3.0, 4.0])?,
    ///         IdxTensor::from_dense(vec![bonds[1].clone(), sites[2].clone()], vec![5.0, 6.0])?,
    ///     ],
    ///     vec![0, 1, 2],
    /// )?;
    ///
    /// // Operator: a bit flip on each of two nodes, with its own fresh indices.
    /// let flip = [0.0, 1.0, 1.0, 0.0];
    /// let (in0, out0, in1, out1) =
    ///     (DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// let link = DynIndex::new_dyn(1);
    /// let mpo = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![in0.clone(), out0.clone(), link.clone()], flip.to_vec())?,
    ///         IdxTensor::from_dense(vec![link, in1.clone(), out1.clone()], flip.to_vec())?,
    ///     ],
    ///     vec![0, 1],
    /// )?;
    /// let fresh = || DynIndex::new_dyn(2);
    /// let operator = LinearOperator::new(
    ///     mpo,
    ///     HashMap::from([
    ///         (0, IndexMapping { true_index: fresh(), internal_index: in0 }),
    ///         (1, IndexMapping { true_index: fresh(), internal_index: in1 }),
    ///     ]),
    ///     HashMap::from([
    ///         (0, IndexMapping { true_index: fresh(), internal_index: out0 }),
    ///         (1, IndexMapping { true_index: fresh(), internal_index: out1 }),
    ///     ]),
    /// )?;
    ///
    /// let placed = operator.place_on(
    ///     state.site_index_network(),
    ///     &[(0, 2), (1, 1)],
    ///     &[],
    ///     OutputPlacement::StateIndices,
    /// )?;
    /// assert_eq!(placed.get_input_mapping(&2).unwrap().true_index, sites[2]);
    ///
    /// // Flipping sites 1 and 2 reverses their values; site 0 is untouched.
    /// let result = apply_linear_operator(&placed, &state, ApplyOptions::naive())?;
    /// let expected = TreeTN::<IdxTensor, usize>::from_tensors(
    ///     vec![
    ///         IdxTensor::from_dense(vec![sites[0].clone(), bonds[0].clone()], vec![1.0, 2.0])?,
    ///         IdxTensor::from_dense(vec![bonds[0].clone(), sites[1].clone(), bonds[1].clone()], vec![4.0, 3.0])?,
    ///         IdxTensor::from_dense(vec![bonds[1].clone(), sites[2].clone()], vec![6.0, 5.0])?,
    ///     ],
    ///     vec![0, 1, 2],
    /// )?;
    /// assert!(result.to_dense()?.sub(&expected.to_dense()?)?.maxabs()? < 1e-12);
    ///
    /// // Placed on a node the state lacks, the operator is refused.
    /// let error = placed.place_on(state.site_index_network(), &[(2, 7)], &[], OutputPlacement::Own);
    /// assert!(error.is_err());
    /// # Ok(())
    /// # }
    /// ```
    pub fn place_on(
        self,
        state: &SiteIndexNetwork<V, T::Index>,
        nodes: &[(V, V)],
        input_pairs: &[(T::Index, T::Index)],
        outputs: OutputPlacement<T::Index>,
    ) -> Result<Self, TreeTNOperationError> {
        let Self {
            mpo,
            mut input_mapping,
            mut output_mapping,
        } = self.rename_nodes(nodes)?;

        let operator_nodes = mpo_nodes(&mpo);
        bind_inputs(&mut input_mapping, &operator_nodes, state, input_pairs)?;
        bind_outputs(&input_mapping, &mut output_mapping, outputs)?;
        check_outputs_distinct(&operator_nodes, &output_mapping, state)?;
        Self::new_multi(mpo, input_mapping, output_mapping)
    }
}

/// The MPO's node names, in order.
fn mpo_nodes<T, V>(mpo: &crate::treetn::TreeTN<T, V>) -> Vec<V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut nodes = mpo.node_names();
    nodes.sort();
    nodes
}

/// Bind every input's true index to a state site index at its node: explicit
/// pairs first, then unique dimensions; then check that the inputs cover the
/// node's site space.
fn bind_inputs<V, I>(
    input_mapping: &mut HashMap<V, Vec<IndexMapping<I>>>,
    nodes: &[V],
    state: &SiteIndexNetwork<V, I>,
    input_pairs: &[(I, I)],
) -> Result<(), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    // Every operator node must be a state node, before any pair is resolved.
    if let Some(node) = nodes.iter().find(|node| state.site_space(node).is_none()) {
        return Err(invalid_graph(format!(
            "operator node {node:?} is not a node of the state"
        )));
    }

    let mut bound: HashMap<(V, usize), I> = HashMap::new();
    let mut used: HashSet<I> = HashSet::new();
    for (operator_index, state_index) in input_pairs {
        let (node, position) = locate(input_mapping, operator_index, "input")?;
        let internal = &input_mapping[&node][position].internal_index;
        let site_space = state.site_space(&node).ok_or_else(|| {
            invalid_graph(format!("operator node {node:?} is not a node of the state"))
        })?;
        match held_index(site_space, state_index) {
            HeldIndex::Same => {}
            HeldIndex::OtherDim(held) => {
                return Err(invalid_configuration(format!(
                    "input pair ({operator_index:?}, {state_index:?}): the state index has \
                     dimension {} but the state holds it at node {node:?} with dimension {}",
                    state_index.dim(),
                    held.dim()
                )));
            }
            HeldIndex::Absent => {
                let location = match state.find_node_by_index(state_index) {
                    Some(other) => format!("it is a site index of state node {other:?}"),
                    None => "it is not a site index of the state".to_string(),
                };
                return Err(invalid_graph(format!(
                    "input pair ({operator_index:?}, {state_index:?}): the state index is not a \
                     site index of the state at node {node:?}; {location}"
                )));
            }
        }
        if state_index.dim() != internal.dim() {
            return Err(invalid_configuration(format!(
                "input pair ({operator_index:?}, {state_index:?}) at node {node:?}: the state \
                 index has dimension {} but the operator input has dimension {}",
                state_index.dim(),
                internal.dim()
            )));
        }
        if bound.contains_key(&(node.clone(), position)) || !used.insert(state_index.clone()) {
            return Err(invalid_configuration(format!(
                "input pair ({operator_index:?}, {state_index:?}): an index is paired twice"
            )));
        }
        bound.insert((node, position), state_index.clone());
    }

    for node in nodes {
        let Some(mappings) = input_mapping.get_mut(node) else {
            // A node without inputs: the coverage check below refuses it
            // when the state has site indices there.
            check_inputs_cover_node(state, node, &[])?;
            continue;
        };
        let site_space = state.site_space(node).ok_or_else(|| {
            invalid_graph(format!("operator node {node:?} is not a node of the state"))
        })?;
        let free: Vec<&I> = site_space
            .iter()
            .filter(|index| !used.contains(*index))
            .collect();
        let unpaired: Vec<usize> = (0..mappings.len())
            .filter(|position| !bound.contains_key(&(node.clone(), *position)))
            .collect();
        for &position in &unpaired {
            let dim = mappings[position].internal_index.dim();
            let candidates: Vec<&&I> = free.iter().filter(|index| index.dim() == dim).collect();
            let rivals = unpaired
                .iter()
                .filter(|other| mappings[**other].internal_index.dim() == dim)
                .count();
            match (candidates.as_slice(), rivals) {
                ([index], 1) => {
                    bound.insert((node.clone(), position), (**index).clone());
                }
                ([], _) => {
                    return Err(invalid_configuration(format!(
                        "input {:?} at node {node:?} has dimension {dim}, and no unpaired state \
                         site index there has that dimension",
                        mappings[position].true_index
                    )));
                }
                _ => {
                    return Err(invalid_configuration(format!(
                        "node {node:?} has {} unpaired state site indices and {rivals} unpaired \
                         inputs of dimension {dim}; give explicit (operator true index, state \
                         index) pairs for them",
                        candidates.len()
                    )));
                }
            }
        }
        for (position, mapping) in mappings.iter_mut().enumerate() {
            if let Some(index) = bound.remove(&(node.clone(), position)) {
                mapping.true_index = index;
            }
        }
        check_inputs_cover_node(state, node, mappings)?;
    }
    Ok(())
}

/// Set the outputs' true indices as `outputs` selects.
fn bind_outputs<V, I>(
    input_mapping: &HashMap<V, Vec<IndexMapping<I>>>,
    output_mapping: &mut HashMap<V, Vec<IndexMapping<I>>>,
    outputs: OutputPlacement<I>,
) -> Result<(), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    match outputs {
        OutputPlacement::Own => Ok(()),
        OutputPlacement::StateIndices => {
            // A node with an empty output list is a node without outputs, as
            // if it were omitted.
            let mut nodes: Vec<&V> = output_mapping
                .iter()
                .filter(|(_, list)| !list.is_empty())
                .map(|(node, _)| node)
                .collect();
            nodes.sort();
            let bindings = nodes
                .into_iter()
                .map(|node| {
                    let inputs = input_mapping
                        .get(node)
                        .map(Vec::as_slice)
                        .unwrap_or_default();
                    match (inputs, output_mapping[node].as_slice()) {
                        ([input], [output]) => {
                            if input.true_index.dim() == output.internal_index.dim() {
                                Ok((node.clone(), input.true_index.clone()))
                            } else {
                                Err(invalid_configuration(format!(
                                    "output at node {node:?} has dimension {} but the state \
                                     index bound to its input has dimension {}",
                                    output.internal_index.dim(),
                                    input.true_index.dim()
                                )))
                            }
                        }
                        (inputs, outputs) => Err(invalid_configuration(format!(
                            "OutputPlacement::StateIndices needs one input and one output \
                             mapping at node {node:?}, which has {} and {}; give output pairs",
                            inputs.len(),
                            outputs.len()
                        ))),
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            for (node, index) in bindings {
                if let Some(output) = output_mapping
                    .get_mut(&node)
                    .and_then(|list| list.first_mut())
                {
                    output.true_index = index;
                }
            }
            Ok(())
        }
        OutputPlacement::Pairs(pairs) => {
            let mut named: HashSet<&I> = HashSet::new();
            let mut targets = Vec::with_capacity(pairs.len());
            for (operator_index, desired) in &pairs {
                if !named.insert(operator_index) {
                    return Err(invalid_configuration(format!(
                        "output pair names {operator_index:?} twice"
                    )));
                }
                let (node, position) = locate(output_mapping, operator_index, "output")?;
                let internal = &output_mapping[&node][position].internal_index;
                if desired.dim() != internal.dim() {
                    return Err(invalid_configuration(format!(
                        "output pair ({operator_index:?}, {desired:?}) at node {node:?}: the \
                         desired index has dimension {} but the operator output has dimension {}",
                        desired.dim(),
                        internal.dim()
                    )));
                }
                targets.push((node, position, desired.clone()));
            }
            for (node, position, desired) in targets {
                if let Some(output) = output_mapping
                    .get_mut(&node)
                    .and_then(|list| list.get_mut(position))
                {
                    output.true_index = desired;
                }
            }
            Ok(())
        }
    }
}

/// The result's site indices must stay distinct: no two outputs share an
/// index, and no output takes the site index of a state node the operator
/// leaves as identity.
fn check_outputs_distinct<V, I>(
    nodes: &[V],
    output_mapping: &HashMap<V, Vec<IndexMapping<I>>>,
    state: &SiteIndexNetwork<V, I>,
) -> Result<(), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    let operator_nodes: HashSet<&V> = nodes.iter().collect();
    let mut seen: HashSet<&I> = HashSet::new();
    let mut sorted: Vec<(&V, &Vec<IndexMapping<I>>)> = output_mapping.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    for (node, mappings) in sorted {
        for mapping in mappings {
            let index = &mapping.true_index;
            if !seen.insert(index) {
                return Err(invalid_configuration(format!(
                    "output index {index:?} at node {node:?} is the true index of more than one \
                     output"
                )));
            }
            if let Some(other) = state
                .find_node_by_index(index)
                .filter(|other| !operator_nodes.contains(other))
            {
                return Err(invalid_configuration(format!(
                    "output index {index:?} at node {node:?} is the site index of state node \
                     {other:?}, which the operator leaves as identity"
                )));
            }
        }
    }
    Ok(())
}
