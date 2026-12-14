//! Checks of a [`LinearOperator`](super::LinearOperator)'s index mappings.
//!
//! [`validate_operator_mappings`] checks the mappings against the operator's
//! own MPO; every constructor goes through it, so a `LinearOperator` always
//! holds mappings its MPO serves.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

use tensor4all_core::IndexLike;

use super::index_mapping::IndexMapping;
use crate::error::TreeTNOperationError;
use crate::site_index_network::SiteIndexNetwork;

fn invalid_graph(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_graph(anyhow::anyhow!(message))
}

fn invalid_configuration(message: String) -> TreeTNOperationError {
    TreeTNOperationError::invalid_configuration(anyhow::anyhow!(message))
}

/// Check every input and output mapping against the operator's MPO.
///
/// Each mapping's node must be a node of the MPO, its internal index a site
/// index of the MPO at that node with the dimension of its true index, and no
/// internal index may be mapped twice (on either side). Nodes are checked in
/// order, so the first error reported does not depend on hash order.
///
/// # Errors
///
/// [`TreeTNOperationError::InvalidGraph`] when a mapping's node is not an MPO
/// node or its internal index is not a site index of the MPO at that node;
/// [`TreeTNOperationError::InvalidConfiguration`] when a mapping's internal and
/// true indices differ in dimension or an internal index is mapped twice.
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
            if !site_space.contains(internal) {
                let location = match mpo.find_node_by_index(internal) {
                    Some(other) => format!("it is a site index of MPO node {other:?}"),
                    None => "it is not a site index of the MPO".to_string(),
                };
                return Err(invalid_graph(format!(
                    "{role} mapping at node {node:?}: internal index {internal:?} is not a \
                     site index of the MPO at that node; {location}"
                )));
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
