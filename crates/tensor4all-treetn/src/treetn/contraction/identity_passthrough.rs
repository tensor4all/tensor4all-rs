//! Subtree classification for zip-up identity pass-through (issue #1682).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use super::IdentityNodes;

#[cfg(test)]
mod tests;

/// Return all nodes belonging to untouched identity subtrees that hang directly
/// on `center`.
///
/// `edges` is a slice of directed `(child, parent)` tree edges oriented toward
/// `center` (as produced by `edges_to_canonicalize_by_names(center)`). It takes
/// directed `(child, parent)` pairs `&[(V, V)]` rather than an undirected edge
/// set so each node's parent toward `center` is explicit without re-rooting the
/// graph, while building a `parent -> children` adjacency map so the result is
/// completely independent of the order in which `edges` are listed (it does not
/// assume post-order).
///
/// A child `c` of `center` (and all of `c`'s descendants) is marked iff every
/// node in `c`'s subtree is present in `identity_nodes` with non-empty site
/// index pairs. Every node in a marked subtree is emitted unchanged without
/// factorization, so the untouched region keeps its input bond dimensions —
/// including bonds a truncating zip-up would otherwise have cut or capped
/// (such as under a gap `center` or inside a marked subtree with more than one
/// bond leaving it; issue #1682).
pub(super) fn center_hanging_identity_subtree_nodes<I, V>(
    edges: &[(V, V)],
    center: &V,
    identity_nodes: &IdentityNodes<I, V>,
) -> HashSet<V>
where
    V: Clone + Hash + Eq,
{
    if identity_nodes.is_empty() || edges.is_empty() {
        return HashSet::new();
    }

    let mut children: HashMap<&V, Vec<&V>> = HashMap::with_capacity(edges.len());
    for (child, parent) in edges {
        debug_assert!(
            child != center,
            "center-rooted tree edges must not have center as a child"
        );
        children.entry(parent).or_default().push(child);
    }

    let Some(root_children) = children.get(center) else {
        return HashSet::new();
    };

    let mut marked = HashSet::new();
    let mut visited = HashSet::with_capacity(edges.len());
    visited.insert(center);

    for &root_child in root_children {
        let mut stack = vec![root_child];
        let mut subtree = Vec::new();
        let mut all_skippable = true;

        while let Some(node) = stack.pop() {
            if !visited.insert(node) {
                debug_assert!(false, "center-rooted edges must form a tree without cycles");
                all_skippable = false;
                break;
            }
            let is_skippable = identity_nodes
                .get(node)
                .is_some_and(|pairs| !pairs.is_empty());
            if !is_skippable {
                all_skippable = false;
                break;
            }
            subtree.push(node);
            if let Some(node_children) = children.get(node) {
                stack.extend(node_children.iter().copied());
            }
        }

        if all_skippable {
            marked.extend(subtree.into_iter().cloned());
        }
    }

    marked
}
