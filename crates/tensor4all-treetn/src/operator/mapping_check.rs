//! Checks of a [`LinearOperator`](super::LinearOperator)'s index mappings.
//!
//! [`validate_operator_mappings`] checks the mappings against the operator's
//! own MPO; `LinearOperator`'s constructors and
//! [`map_mpo`](super::LinearOperator::map_mpo) go through it.
//! `ArcLinearOperator::into_linear_operator` does not: it rebuilds an operator
//! from an `ArcLinearOperator`'s public fields as they are.
//! [`check_inputs_at_node`] checks one operator node's true input indices
//! against the site space of the state the operator is applied to; the
//! application entries, `to_state_network` and `place_on` share it, and
//! [`check_inputs_cover_node`] adds that every state site index at the node is
//! an input.
//!
//! Index equality and hashing ignore the dimension, so a site space can hold
//! an index equal to the one looked up but of another dimension. Every check
//! that binds an index by equality goes through [`held_index`], which also
//! compares the dimension of the index the site space holds.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::IndexLike;

use super::index_mapping::IndexMapping;
use crate::error::TreeTNOperationError;
use crate::site_index_network::SiteIndexNetwork;

/// How a site space holds an index.
pub(crate) enum HeldIndex<'a, I> {
    /// The space holds an index equal to the one looked up, of its dimension.
    Same,
    /// The space holds an index equal to the one looked up (same id, tags and
    /// prime level), of another dimension.
    OtherDim(&'a I),
    /// The space holds no index equal to the one looked up.
    Absent,
}

/// Look `index` up in `space` and compare the dimension of the index `space`
/// holds, which index equality does not.
pub(crate) fn held_index<'a, I: IndexLike>(space: &'a HashSet<I>, index: &I) -> HeldIndex<'a, I> {
    match space.get(index) {
        Some(held) if held.dim() == index.dim() => HeldIndex::Same,
        Some(held) => HeldIndex::OtherDim(held),
        None => HeldIndex::Absent,
    }
}

fn invalid_graph(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_graph(anyhow::anyhow!(message))
}

fn invalid_configuration(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_configuration(anyhow::anyhow!(message))
}

/// Check every input and output mapping against the operator's MPO.
///
/// Each mapping's node must be a node of the MPO, its internal index a site
/// index of the MPO at that node, of the dimension the MPO holds it with and
/// of the dimension of its true index, and no internal index may be mapped
/// twice (on either side). Nodes are checked in order, so the first error
/// reported does not depend on hash order.
///
/// # Errors
///
/// [`TreeTNOperationError::InvalidGraph`] when a mapping's node is not an MPO
/// node or its internal index is not a site index of the MPO at that node;
/// [`TreeTNOperationError::InvalidConfiguration`] when a mapping's internal
/// index differs in dimension from the index the MPO holds or from its true
/// index, or an internal index is mapped twice.
pub(crate) fn validate_operator_mappings<V, I>(
    mpo: &SiteIndexNetwork<V, I>,
    input_mapping: &HashMap<V, Vec<IndexMapping<I>>>,
    output_mapping: &HashMap<V, Vec<IndexMapping<I>>>,
) -> Result<(), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    let mut sides: Vec<(&V, &'static str, &[IndexMapping<I>])> =
        [("input", input_mapping), ("output", output_mapping)]
            .into_iter()
            .flat_map(|(role, mappings)| {
                mappings
                    .iter()
                    .map(move |(node, list)| (node, role, list.as_slice()))
            })
            .collect();
    sides.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(b.1)));

    let mut mapped: HashSet<&I> = HashSet::new();
    for (node, role, mappings) in sides {
        let site_space = mpo.site_space(node).ok_or_else(|| {
            invalid_graph(format!(
                "{role} mapping at node {node:?}: the node is not a node of the operator's MPO"
            ))
        })?;
        for mapping in mappings {
            let internal = &mapping.internal_index;
            match held_index(site_space, internal) {
                HeldIndex::Same => {}
                HeldIndex::OtherDim(held) => {
                    return Err(invalid_configuration(format!(
                        "{role} mapping at node {node:?}: internal index {internal:?} has \
                         dimension {} but the MPO holds it at that node with dimension {}",
                        internal.dim(),
                        held.dim()
                    )));
                }
                HeldIndex::Absent => {
                    let location = match mpo.find_node_by_index(internal) {
                        Some(other) => format!("it is a site index of MPO node {other:?}"),
                        None => "it is not a site index of the MPO".to_string(),
                    };
                    return Err(invalid_graph(format!(
                        "{role} mapping at node {node:?}: internal index {internal:?} is not a \
                         site index of the MPO at that node; {location}"
                    )));
                }
            }
            if internal.dim() != mapping.true_index.dim() {
                return Err(invalid_configuration(format!(
                    "{role} mapping at node {node:?}: internal index {internal:?} has dimension \
                     {} but its true index {:?} has dimension {}",
                    internal.dim(),
                    mapping.true_index,
                    mapping.true_index.dim()
                )));
            }
            if !mapped.insert(internal) {
                return Err(invalid_configuration(format!(
                    "{role} mapping at node {node:?}: internal index {internal:?} is mapped more \
                     than once"
                )));
            }
        }
    }
    Ok(())
}

/// Check one operator node's true input indices against a state's site space.
///
/// The node must be a node of the state, and each input mapping's true index
/// must be a site index of the state at that node (full index equality), of
/// the dimension the state holds it with. On success, returns the state's
/// site space at the node so that a caller can make further node-local checks
/// on it.
///
/// # Errors
///
/// [`TreeTNOperationError::InvalidGraph`] when `node` is not a state node, or
/// when a true input index is not a site index of the state at `node`; the
/// message names the state node that holds the index, if any.
/// [`TreeTNOperationError::InvalidConfiguration`] when the state holds a true
/// input index at `node` with another dimension; the message names both.
pub(crate) fn check_inputs_at_node<'a, V, I>(
    state: &'a SiteIndexNetwork<V, I>,
    node: &V,
    inputs: &[IndexMapping<I>],
) -> Result<&'a HashSet<I>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    let site_space = state.site_space(node).ok_or_else(|| {
        invalid_graph(format!("operator node {node:?} is not a node of the state"))
    })?;
    inputs
        .iter()
        .map(|mapping| &mapping.true_index)
        .try_for_each(|index| match held_index(site_space, index) {
            HeldIndex::Same => Ok(()),
            HeldIndex::OtherDim(held) => Err(invalid_configuration(format!(
                "operator input {index:?} at node {node:?} has dimension {} but the state holds \
                 it there with dimension {}",
                index.dim(),
                held.dim()
            ))),
            HeldIndex::Absent => {
                let location = match state.find_node_by_index(index) {
                    Some(other) => format!("it is a site index of state node {other:?}"),
                    None => "it is not a site index of the state".to_string(),
                };
                Err(invalid_graph(format!(
                    "operator input {index:?} at node {node:?} is not a site index of the state \
                     there; {location}"
                )))
            }
        })?;
    Ok(site_space)
}

/// [`check_inputs_at_node`], and also that every site index of the state at
/// `node` is one of the node's inputs.
///
/// An operator acting at a node acts on all of the state's site indices there:
/// a site index left without an input mapping would be passed through or
/// dropped silently, so it is refused.
///
/// # Errors
///
/// The errors of [`check_inputs_at_node`], and
/// [`TreeTNOperationError::InvalidGraph`] naming the node and the index when a
/// state site index at `node` has no input mapping.
pub(crate) fn check_inputs_cover_node<'a, V, I>(
    state: &'a SiteIndexNetwork<V, I>,
    node: &V,
    inputs: &[IndexMapping<I>],
) -> Result<&'a HashSet<I>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    let site_space = check_inputs_at_node(state, node, inputs)?;
    let bound: HashSet<&I> = inputs.iter().map(|mapping| &mapping.true_index).collect();
    match site_space.iter().find(|index| !bound.contains(index)) {
        None => Ok(site_space),
        Some(index) => Err(invalid_graph(format!(
            "state site index {index:?} at operator node {node:?} is not an operator input"
        ))),
    }
}

/// Check the input side of an operator against a state, node by node.
///
/// Runs [`check_inputs_at_node`] on every node of `operator`'s MPO, in node
/// order, before an application rebinds the state's site indices.
///
/// # Errors
///
/// The errors of [`check_inputs_at_node`].
pub(crate) fn check_operator_inputs<V, I>(
    operator: &SiteIndexNetwork<V, I>,
    input_mapping: &HashMap<V, Vec<IndexMapping<I>>>,
    state: &SiteIndexNetwork<V, I>,
) -> Result<(), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    I: IndexLike + Debug,
{
    let mut nodes = operator.node_names();
    nodes.sort();
    nodes.into_iter().try_for_each(|node| {
        let inputs = input_mapping
            .get(node)
            .map(Vec::as_slice)
            .unwrap_or_default();
        check_inputs_at_node(state, node, inputs).map(|_| ())
    })
}
