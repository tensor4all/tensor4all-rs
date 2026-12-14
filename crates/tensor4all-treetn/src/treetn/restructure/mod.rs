//! Public scaffolding for multi-phase TreeTN restructuring.
//!
//! The approved B2a design is plan-first:
//! 1. Build a pure restructure plan from the current and target site-index networks.
//! 2. Execute that plan through split, move, and fuse phases.
//!
//! The initial implementation currently supports fuse-only, split-only,
//! swap-only, a conservative path-based swap-then-fuse mixed path, and a
//! conservative split-then-fuse mixed path.
//!
//! Unsupported patterns are reported explicitly. In particular, mixed cases
//! that require both splitting a node into multiple cross-node fragments and a
//! subsequent swap/move phase may still remain staged behind placeholder
//! errors.

use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::Hash;

use crate::named_graph::NamedGraph;
use crate::node_name_network::NodeNameNetwork;
use anyhow::{bail, Context, Result};
use petgraph::stable_graph::NodeIndex;
use tensor4all_core::{IndexLike, TensorLike};

use super::transform::{
    canonical_node_pair, choose_site_free_absorption_target, steiner_tree_indices,
};
use super::TreeTN;
use crate::error::TreeTNOperationError;
use crate::{RestructureOptions, SiteIndexNetwork};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct FragmentNode<CurrentV, TargetV> {
    current: CurrentV,
    split_rank: usize,
    target: TargetV,
}

type SplitThenFuseTarget<CurrentV, TargetV, I> =
    SiteIndexNetwork<FragmentNode<CurrentV, TargetV>, I>;

#[derive(Debug, Clone)]
enum RestructurePlanKind<CurrentV, TargetV, I>
where
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    I: IndexLike,
{
    FuseOnly,
    SplitOnly,
    SwapOnly {
        target_assignment: FxHashMap<I, CurrentV>,
    },
    SwapThenFuse {
        target_assignment: FxHashMap<I, CurrentV>,
    },
    SplitThenFuse {
        split_target: Box<SplitThenFuseTarget<CurrentV, TargetV, I>>,
    },
}

#[derive(Debug, Clone)]
struct RestructurePlan<CurrentV, TargetV, I>
where
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    I: IndexLike,
{
    kind: RestructurePlanKind<CurrentV, TargetV, I>,
}

fn collect_site_targets<T, TargetV>(
    target: &SiteIndexNetwork<TargetV, T::Index>,
) -> Result<FxHashMap<T::Index, TargetV>>
where
    T: TensorLike,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let mut site_to_target = FxHashMap::default();
    for target_node_name in target.node_names() {
        let site_space = target.site_space(target_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target node {:?} has no registered site space",
                target_node_name
            )
        })?;
        for site_idx in site_space {
            let existing = site_to_target.insert(site_idx.clone(), target_node_name.clone());
            if let Some(previous_target) = existing {
                bail!(
                    "restructure_to: site index {:?} appears in both target nodes {:?} and {:?}",
                    site_idx,
                    previous_target,
                    target_node_name
                );
            }
        }
    }
    Ok(site_to_target)
}

fn collect_current_site_indices<T, CurrentV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
) -> Result<FxHashSet<T::Index>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let mut site_indices = FxHashSet::default();
    for current_node_name in current.node_names() {
        let site_space = current.site_space(current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        for site_idx in site_space {
            site_indices.insert(site_idx.clone());
        }
    }
    Ok(site_indices)
}

fn current_nodes_map_uniquely_to_targets<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    site_to_target: &FxHashMap<T::Index, TargetV>,
) -> Result<bool>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    for current_node_name in current.node_names() {
        let site_space = current.site_space(current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        let target_names: FxHashSet<_> = site_space
            .iter()
            .map(|site_idx| {
                site_to_target
                    .get(site_idx)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "restructure_to: site index {:?} is present in the current network but missing from the target",
                            site_idx
                        )
                    })
            })
            .collect::<Result<_>>()?;
        if target_names.len() > 1 {
            return Ok(false);
        }
    }
    Ok(true)
}

fn collect_site_currents<T, CurrentV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
) -> Result<FxHashMap<T::Index, CurrentV>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let mut site_to_current = FxHashMap::default();
    for current_node_name in current.node_names() {
        let site_space = current.site_space(current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        for site_idx in site_space {
            let existing = site_to_current.insert(site_idx.clone(), current_node_name.clone());
            if let Some(previous_current) = existing {
                bail!(
                    "restructure_to: site index {:?} appears in both current nodes {:?} and {:?}",
                    site_idx,
                    previous_current,
                    current_node_name
                );
            }
        }
    }
    Ok(site_to_current)
}

fn target_nodes_map_uniquely_to_currents<T, CurrentV, TargetV>(
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_current: &FxHashMap<T::Index, CurrentV>,
) -> Result<bool>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    for target_node_name in target.node_names() {
        let site_space = target.site_space(target_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target node {:?} has no registered site space",
                target_node_name
            )
        })?;
        let current_names: FxHashSet<_> = site_space
            .iter()
            .map(|site_idx| {
                site_to_current
                    .get(site_idx)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "restructure_to: site index {:?} is present in the target but missing from the current network",
                            site_idx
                        )
                    })
            })
            .collect::<Result<_>>()?;
        if current_names.len() > 1 {
            return Ok(false);
        }
    }
    Ok(true)
}

fn target_nodes_span_connected_currents<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_current: &FxHashMap<T::Index, CurrentV>,
    full_graph: &NamedGraph<CurrentV, T, T::Index>,
) -> Result<bool>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    for target_node_name in target.node_names() {
        let site_space = target.site_space(target_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target node {:?} has no registered site space",
                target_node_name
            )
        })?;
        let current_names: FxHashSet<CurrentV> = site_space
            .iter()
            .map(|site_idx| {
                site_to_current.get(site_idx).cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "restructure_to: site index {:?} is present in the target but missing from the current network",
                        site_idx
                    )
                })
            })
            .collect::<Result<_>>()?;
        // Check connectivity through the full graph. Nodes that are connected
        // through internal nodes (nodes with empty site space) are considered
        // connected — those internals will be pulled in during contraction.
        let full_node_indices: FxHashSet<NodeIndex> = current_names
            .iter()
            .filter_map(|n| full_graph.node_index(n))
            .collect();
        if full_node_indices.is_empty() {
            return Ok(false);
        }
        // Compute Steiner tree spanning these indices in the full graph.
        let terms: Vec<NodeIndex> = full_node_indices.iter().copied().collect();
        let root = terms[0];
        let g = full_graph.graph();
        let mut steiner = full_node_indices.clone();
        for &term in &terms[1..] {
            if let Some((_, path)) =
                petgraph::algo::astar(g, root, |n| n == term, |_| 1usize, |_| 0usize)
            {
                steiner.extend(path);
            }
        }
        // Any extra node beyond the original set must be internal
        // (empty site space in the SiteIndexNetwork).
        for &idx in &steiner {
            if !full_node_indices.contains(&idx) {
                if let Some(name) = full_graph.node_name(idx) {
                    if current.site_space(name).is_some_and(|s| !s.is_empty()) {
                        return Ok(false);
                    }
                }
            }
        }
    }

    Ok(true)
}

fn collect_shared_targets<T, CurrentV, TargetV>(
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_current: &FxHashMap<T::Index, CurrentV>,
) -> Result<FxHashSet<TargetV>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let mut shared_targets = FxHashSet::default();
    for target_node_name in target.node_names() {
        let site_space = target.site_space(target_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target node {:?} has no registered site space",
                target_node_name
            )
        })?;
        let current_names: FxHashSet<_> = site_space
            .iter()
            .map(|site_idx| {
                site_to_current
                    .get(site_idx)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "restructure_to: site index {:?} is present in the target but missing from the current network",
                            site_idx
                        )
                    })
            })
            .collect::<Result<_>>()?;
        if current_names.len() > 1 {
            shared_targets.insert(target_node_name.clone());
        }
    }
    Ok(shared_targets)
}

fn build_split_then_fuse_target<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_target: &FxHashMap<T::Index, TargetV>,
    site_to_current: &FxHashMap<T::Index, CurrentV>,
    full_graph: &NamedGraph<CurrentV, T, T::Index>,
) -> Result<Option<SplitThenFuseTarget<CurrentV, TargetV, T::Index>>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    if !target_nodes_span_connected_currents::<T, CurrentV, TargetV>(
        current,
        target,
        site_to_current,
        full_graph,
    )? {
        return Ok(None);
    }

    let shared_targets = collect_shared_targets::<T, CurrentV, TargetV>(target, site_to_current)?;
    let mut split_target = SiteIndexNetwork::with_capacity(current.node_count(), 0);
    let mut current_node_names: Vec<_> = current.node_names().into_iter().cloned().collect();
    current_node_names.sort();

    for current_node_name in current_node_names {
        let site_space = current.site_space(&current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        let mut fragments: FxHashMap<TargetV, FxHashSet<T::Index>> = FxHashMap::default();
        for site_idx in site_space {
            let target_node_name = site_to_target.get(site_idx).cloned().ok_or_else(|| {
                anyhow::anyhow!(
                    "restructure_to: site index {:?} is present in the current network but missing from the target",
                    site_idx
                )
            })?;
            fragments
                .entry(target_node_name)
                .or_default()
                .insert(site_idx.clone());
        }

        let shared_targets_here: Vec<_> = fragments
            .keys()
            .filter(|target_name| shared_targets.contains(*target_name))
            .cloned()
            .collect();
        if shared_targets_here.len() > 1 {
            return Ok(None);
        }
        let boundary_target = shared_targets_here.first().cloned();

        let mut fragments: Vec<_> = fragments.into_iter().collect();
        fragments.sort_by(|(left_name, _), (right_name, _)| {
            let left_is_boundary = boundary_target.as_ref() == Some(left_name);
            let right_is_boundary = boundary_target.as_ref() == Some(right_name);
            left_is_boundary
                .cmp(&right_is_boundary)
                .then_with(|| left_name.cmp(right_name))
        });

        for (split_rank, (target_node_name, fragment_site_space)) in
            fragments.into_iter().enumerate()
        {
            split_target
                .add_node(
                    FragmentNode {
                        current: current_node_name.clone(),
                        split_rank,
                        target: target_node_name,
                    },
                    fragment_site_space
                        .into_iter()
                        .collect::<std::collections::HashSet<_>>(),
                )
                .map_err(anyhow::Error::msg)?;
        }
    }

    Ok(Some(split_target))
}

fn ordered_path_nodes<V>(topology: &NodeNameNetwork<V>) -> Option<Vec<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let graph = topology.graph();
    match topology.node_count() {
        0 => return Some(Vec::new()),
        1 => {
            let node = graph.node_indices().next()?;
            return Some(vec![topology.node_name(node)?.clone()]);
        }
        _ => {}
    }

    let mut leaves = Vec::new();
    for node in graph.node_indices() {
        let degree = graph.neighbors(node).count();
        if degree > 2 {
            return None;
        }
        if degree == 1 {
            leaves.push(node);
        }
    }
    if leaves.len() != 2 {
        return None;
    }

    leaves.sort_by_key(|node| topology.node_name(*node).cloned());
    let mut ordered = Vec::with_capacity(topology.node_count());
    let mut previous = None;
    let mut current = *leaves.first()?;

    loop {
        ordered.push(topology.node_name(current)?.clone());
        let next = graph
            .neighbors(current)
            .find(|neighbor| Some(*neighbor) != previous);
        let Some(next) = next else {
            break;
        };
        previous = Some(current);
        current = next;
    }

    if ordered.len() == topology.node_count() {
        Some(ordered)
    } else {
        None
    }
}

fn build_path_swap_then_fuse_assignment<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_target: &FxHashMap<T::Index, TargetV>,
) -> Result<Option<FxHashMap<T::Index, CurrentV>>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let current_path = match ordered_path_nodes(current.topology()) {
        Some(path) => path,
        None => return Ok(None),
    };
    let target_path = match ordered_path_nodes(target.topology()) {
        Some(path) => path,
        None => return Ok(None),
    };

    let mut contributor_counts: FxHashMap<TargetV, usize> = FxHashMap::default();
    for current_node_name in &current_path {
        let site_space = current.site_space(current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        let mut target_names: Vec<_> = site_space
            .iter()
            .map(|site_idx| {
                site_to_target
                    .get(site_idx)
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "restructure_to: site index {:?} is present in the current network but missing from the target",
                            site_idx
                        )
                    })
            })
            .collect::<Result<_>>()?;
        target_names.sort();
        target_names.dedup();
        if target_names.len() != 1 {
            return Ok(None);
        }
        let target_name = target_names.into_iter().next().ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no target mapping",
                current_node_name
            )
        })?;
        *contributor_counts.entry(target_name).or_default() += 1;
    }

    let total_contributors: usize = contributor_counts.values().sum();
    if total_contributors != current_path.len() {
        return Ok(None);
    }

    let mut contiguous_blocks: FxHashMap<TargetV, Vec<CurrentV>> = FxHashMap::default();
    let mut cursor = 0usize;
    for target_node_name in &target_path {
        let block_len = *contributor_counts.get(target_node_name).unwrap_or(&0);
        if block_len == 0 || cursor + block_len > current_path.len() {
            return Ok(None);
        }
        contiguous_blocks.insert(
            target_node_name.clone(),
            current_path[cursor..cursor + block_len].to_vec(),
        );
        cursor += block_len;
    }
    if cursor != current_path.len() {
        return Ok(None);
    }

    let mut target_assignment = FxHashMap::default();
    for target_node_name in &target_path {
        let block = contiguous_blocks.get(target_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: missing contiguous block for target {:?}",
                target_node_name
            )
        })?;
        let mut site_indices: Vec<_> = target
            .site_space(target_node_name)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "restructure_to: target node {:?} has no registered site space",
                    target_node_name
                )
            })?
            .iter()
            .cloned()
            .collect();
        site_indices.sort_by_key(|idx| format!("{:?}", idx));
        if site_indices.len() < block.len() {
            return Ok(None);
        }

        for (position, site_index) in site_indices.into_iter().enumerate() {
            let block_index = position.min(block.len() - 1);
            target_assignment.insert(site_index, block[block_index].clone());
        }
    }

    Ok(Some(target_assignment))
}

fn tree_children<V>(
    topology: &NodeNameNetwork<V>,
    node: NodeIndex,
    parent: Option<NodeIndex>,
) -> Vec<NodeIndex>
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    topology
        .graph()
        .neighbors(node)
        .filter(|neighbor| Some(*neighbor) != parent)
        .collect()
}

fn rooted_signature<V>(
    topology: &NodeNameNetwork<V>,
    node: NodeIndex,
    parent: Option<NodeIndex>,
    cache: &mut FxHashMap<(usize, Option<usize>), String>,
) -> String
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let key = (node.index(), parent.map(|p| p.index()));
    if let Some(signature) = cache.get(&key) {
        return signature.clone();
    }

    let mut child_signatures: Vec<String> = tree_children(topology, node, parent)
        .into_iter()
        .map(|child| rooted_signature(topology, child, Some(node), cache))
        .collect();
    child_signatures.sort();

    let signature = format!("({})", child_signatures.concat());
    cache.insert(key, signature.clone());
    signature
}

#[derive(Default)]
struct IsomorphicMatchState {
    current_cache: FxHashMap<(usize, Option<usize>), String>,
    target_cache: FxHashMap<(usize, Option<usize>), String>,
    mapping: FxHashMap<NodeIndex, NodeIndex>,
}

fn match_isomorphic_subtrees<CurrentV, TargetV>(
    current_topology: &NodeNameNetwork<CurrentV>,
    target_topology: &NodeNameNetwork<TargetV>,
    current_node: NodeIndex,
    current_parent: Option<NodeIndex>,
    target_node: NodeIndex,
    target_parent: Option<NodeIndex>,
    state: &mut IsomorphicMatchState,
) -> bool
where
    CurrentV: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    if let Some(existing) = state.mapping.insert(target_node, current_node) {
        if existing != current_node {
            return false;
        }
    }

    let current_children = tree_children(current_topology, current_node, current_parent);
    let target_children = tree_children(target_topology, target_node, target_parent);
    if current_children.len() != target_children.len() {
        return false;
    }

    let mut current_groups: FxHashMap<String, Vec<NodeIndex>> = FxHashMap::default();
    for child in current_children {
        let signature = rooted_signature(
            current_topology,
            child,
            Some(current_node),
            &mut state.current_cache,
        );
        current_groups.entry(signature).or_default().push(child);
    }

    let mut target_groups: FxHashMap<String, Vec<NodeIndex>> = FxHashMap::default();
    for child in target_children {
        let signature = rooted_signature(
            target_topology,
            child,
            Some(target_node),
            &mut state.target_cache,
        );
        target_groups.entry(signature).or_default().push(child);
    }

    if current_groups.len() != target_groups.len() {
        return false;
    }

    let mut signatures: Vec<String> = current_groups.keys().cloned().collect();
    signatures.sort();
    for signature in signatures {
        let mut current_bucket = match current_groups.remove(&signature) {
            Some(bucket) => bucket,
            None => return false,
        };
        let mut target_bucket = match target_groups.remove(&signature) {
            Some(bucket) => bucket,
            None => return false,
        };
        if current_bucket.len() != target_bucket.len() {
            return false;
        }

        current_bucket.sort_by_key(|node| node.index());
        target_bucket.sort_by_key(|node| node.index());

        for (current_child, target_child) in current_bucket.into_iter().zip(target_bucket) {
            if !match_isomorphic_subtrees(
                current_topology,
                target_topology,
                current_child,
                Some(current_node),
                target_child,
                Some(target_node),
                state,
            ) {
                return false;
            }
        }
    }

    true
}

fn match_tree_topologies<CurrentV, TargetV>(
    current_topology: &NodeNameNetwork<CurrentV>,
    target_topology: &NodeNameNetwork<TargetV>,
) -> Option<FxHashMap<NodeIndex, NodeIndex>>
where
    CurrentV: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    if current_topology.node_count() != target_topology.node_count() {
        return None;
    }
    if current_topology.edge_count() != target_topology.edge_count() {
        return None;
    }

    let mut current_roots: Vec<(String, NodeIndex)> = current_topology
        .graph()
        .node_indices()
        .map(|node| {
            (
                rooted_signature(current_topology, node, None, &mut FxHashMap::default()),
                node,
            )
        })
        .collect();
    current_roots.sort_by_key(|(signature, node)| (signature.clone(), node.index()));

    let mut target_roots: Vec<(String, NodeIndex)> = target_topology
        .graph()
        .node_indices()
        .map(|node| {
            (
                rooted_signature(target_topology, node, None, &mut FxHashMap::default()),
                node,
            )
        })
        .collect();
    target_roots.sort_by_key(|(signature, node)| (signature.clone(), node.index()));

    for (target_signature, target_root) in &target_roots {
        for (current_signature, current_root) in &current_roots {
            if current_signature != target_signature {
                continue;
            }

            let mut state = IsomorphicMatchState::default();
            if match_isomorphic_subtrees(
                current_topology,
                target_topology,
                *current_root,
                None,
                *target_root,
                None,
                &mut state,
            ) && state.mapping.len() == target_topology.node_count()
            {
                return Some(state.mapping);
            }
        }
    }

    None
}

fn build_swap_assignment<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
) -> Result<Option<FxHashMap<T::Index, CurrentV>>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let topology_mapping = match match_tree_topologies(current.topology(), target.topology()) {
        Some(mapping) => mapping,
        None => return Ok(None),
    };

    let mut assignment = FxHashMap::default();
    for target_node in target.graph().node_indices() {
        let target_name = target.node_name(target_node).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target topology mapping referenced a missing node index {:?}",
                target_node
            )
        })?;
        let current_node = *topology_mapping.get(&target_node).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target topology mapping did not assign a current node to {:?}",
                target_name
            )
        })?;
        let current_name = current.node_name(current_node).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current topology mapping referenced a missing node index {:?}",
                current_node
            )
        })?;
        let site_space = target.site_space(target_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: target node {:?} has no registered site space",
                target_name
            )
        })?;
        for site_idx in site_space {
            assignment.insert(site_idx.clone(), current_name.clone());
        }
    }

    Ok(Some(assignment))
}

fn target_quotient_matches_topology<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    site_to_target: &FxHashMap<T::Index, TargetV>,
    full_graph: &NamedGraph<CurrentV, T, T::Index>,
) -> Result<bool>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let mut target_to_current: FxHashMap<TargetV, FxHashSet<CurrentV>> = FxHashMap::default();
    for current_node_name in current.node_names() {
        let site_space = current.site_space(current_node_name).ok_or_else(|| {
            anyhow::anyhow!(
                "restructure_to: current node {:?} has no registered site space",
                current_node_name
            )
        })?;
        if site_space.is_empty() {
            continue;
        }

        let target_names: FxHashSet<_> = site_space
            .iter()
            .map(|site_idx| {
                site_to_target.get(site_idx).cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "restructure_to: site index {:?} is present in the current network but missing from the target",
                        site_idx
                    )
                })
            })
            .collect::<Result<_>>()?;
        let Some(target_name) = target_names.into_iter().next() else {
            continue;
        };
        target_to_current
            .entry(target_name)
            .or_default()
            .insert(current_node_name.clone());
    }

    for target_node_name in target.node_names() {
        if !target_to_current.contains_key(target_node_name) {
            return Ok(false);
        }
    }

    for current_nodes in target_to_current.values_mut() {
        let seed_indices: FxHashSet<_> = current_nodes
            .iter()
            .filter_map(|name| full_graph.node_index(name))
            .collect();
        if seed_indices.len() <= 1 {
            continue;
        }
        for idx in steiner_tree_indices(full_graph.graph(), &seed_indices) {
            let Some(name) = full_graph.node_name(idx) else {
                continue;
            };
            if current
                .site_space(name)
                .is_none_or(|site_space| site_space.is_empty())
            {
                current_nodes.insert(name.clone());
            }
        }
    }

    let mut current_to_target: FxHashMap<CurrentV, TargetV> = FxHashMap::default();
    for (target_name, current_nodes) in &target_to_current {
        for current_node_name in current_nodes {
            if let Some(existing) =
                current_to_target.insert(current_node_name.clone(), target_name.clone())
            {
                if existing != *target_name {
                    return Ok(false);
                }
            }
        }
    }

    let target_edges: FxHashSet<_> = target
        .edges()
        .map(|(left, right)| canonical_node_pair(&left, &right))
        .collect();

    loop {
        let mut additions = Vec::<(CurrentV, TargetV)>::new();
        for current_node_name in current.node_names() {
            if current_to_target.contains_key(current_node_name)
                || current
                    .site_space(current_node_name)
                    .is_some_and(|site_space| !site_space.is_empty())
            {
                continue;
            }

            let neighbor_targets: FxHashSet<TargetV> = current
                .neighbors(current_node_name)
                .filter_map(|neighbor| current_to_target.get(&neighbor).cloned())
                .collect();
            if let Some(target_name) =
                choose_site_free_absorption_target(&neighbor_targets, &target_edges)
            {
                additions.push((current_node_name.clone(), target_name));
            }
        }

        if additions.is_empty() {
            break;
        }

        for (current_node_name, target_name) in additions {
            current_to_target.insert(current_node_name, target_name);
        }
    }

    let mut quotient_edges = FxHashSet::default();
    for edge in full_graph.graph().edge_indices() {
        let Some((left_idx, right_idx)) = full_graph.graph().edge_endpoints(edge) else {
            continue;
        };
        let Some(left_name) = full_graph.node_name(left_idx) else {
            continue;
        };
        let Some(right_name) = full_graph.node_name(right_idx) else {
            continue;
        };
        match (
            current_to_target.get(left_name),
            current_to_target.get(right_name),
        ) {
            (Some(left_target), Some(right_target)) if left_target == right_target => {}
            (Some(left_target), Some(right_target)) => {
                quotient_edges.insert(canonical_node_pair(left_target, right_target));
            }
            (None, None) => {}
            _ => return Ok(false),
        }
    }

    Ok(quotient_edges == target_edges)
}

fn clone_tree<T, V>(tree: &TreeTN<T, V>) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    Ok(TreeTN {
        graph: tree.graph.clone(),
        canonical_region: tree.canonical_region.clone(),
        canonical_form: tree.canonical_form,
        site_index_network: tree.site_index_network.clone(),
        link_index_network: tree.link_index_network.clone(),
        ortho_towards: tree.ortho_towards.clone(),
    })
}

fn apply_final_truncation<T, V>(
    tree: TreeTN<T, V>,
    options: &RestructureOptions,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let Some(final_truncation) = options.final_truncation else {
        return Ok(tree);
    };
    let center = tree
        .node_names()
        .into_iter()
        .min()
        .ok_or_else(|| anyhow::anyhow!("restructure_to: cannot truncate an empty network"))?;
    tree.truncate([center], final_truncation)
        .context("restructure_to: final truncation")
}

fn build_plan<T, CurrentV, TargetV>(
    current: &SiteIndexNetwork<CurrentV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    full_graph: &NamedGraph<CurrentV, T, T::Index>,
) -> Result<RestructurePlan<CurrentV, TargetV, T::Index>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let site_to_target = collect_site_targets::<T, TargetV>(target)?;
    let site_to_current = collect_site_currents::<T, CurrentV>(current)?;
    let current_site_indices = collect_current_site_indices::<T, CurrentV>(current)?;
    let target_site_indices: FxHashSet<_> = site_to_target.keys().cloned().collect();

    if current_site_indices != target_site_indices {
        bail!("restructure_to: current and target must contain the same site indices");
    }

    let current_nodes_are_unique =
        current_nodes_map_uniquely_to_targets::<T, CurrentV, TargetV>(current, &site_to_target)?;
    if current_nodes_are_unique {
        if target_nodes_span_connected_currents::<T, CurrentV, TargetV>(
            current,
            target,
            &site_to_current,
            full_graph,
        )? && target_quotient_matches_topology::<T, CurrentV, TargetV>(
            current,
            target,
            &site_to_target,
            full_graph,
        )? {
            return Ok(RestructurePlan {
                kind: RestructurePlanKind::FuseOnly,
            });
        }

        if let Some(target_assignment) = build_path_swap_then_fuse_assignment::<T, CurrentV, TargetV>(
            current,
            target,
            &site_to_target,
        )? {
            return Ok(RestructurePlan {
                kind: RestructurePlanKind::SwapThenFuse { target_assignment },
            });
        }
    }

    if target_nodes_map_uniquely_to_currents::<T, CurrentV, TargetV>(target, &site_to_current)?
        && (!current_nodes_are_unique
            || target_quotient_matches_topology::<T, CurrentV, TargetV>(
                current,
                target,
                &site_to_target,
                full_graph,
            )?)
    {
        return Ok(RestructurePlan {
            kind: RestructurePlanKind::SplitOnly,
        });
    }

    if let Some(target_assignment) = build_swap_assignment::<T, CurrentV, TargetV>(current, target)?
    {
        return Ok(RestructurePlan {
            kind: RestructurePlanKind::SwapOnly { target_assignment },
        });
    }

    if let Some(split_target) = build_split_then_fuse_target::<T, CurrentV, TargetV>(
        current,
        target,
        &site_to_target,
        &site_to_current,
        full_graph,
    )? {
        return Ok(RestructurePlan {
            kind: RestructurePlanKind::SplitThenFuse {
                split_target: Box::new(split_target),
            },
        });
    }

    bail!(
        "restructure_to: planner placeholder only; split/move/mixed restructure planning is not implemented yet"
    )
}

fn execute_plan<T, CurrentV, TargetV>(
    tree: &TreeTN<T, CurrentV>,
    plan: RestructurePlan<CurrentV, TargetV, T::Index>,
    target: &SiteIndexNetwork<TargetV, T::Index>,
    options: &RestructureOptions,
) -> Result<TreeTN<T, TargetV>>
where
    T: TensorLike,
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    let result = match plan.kind {
        RestructurePlanKind::FuseOnly => tree.fuse_to(target),
        RestructurePlanKind::SplitOnly => tree.split_to(target, &options.split),
        RestructurePlanKind::SwapOnly { target_assignment } => {
            let mut working = clone_tree(tree)?;
            let target_std: std::collections::HashMap<_, _> =
                target_assignment.into_iter().collect();
            working
                .swap_site_indices(&target_std, &options.swap)
                .context("restructure_to: swap phase")?;
            Ok(working
                .fuse_to(target)
                .context("restructure_to: finalize after swap")?)
        }
        RestructurePlanKind::SwapThenFuse { target_assignment } => {
            let mut working = clone_tree(tree)?;
            let target_std: std::collections::HashMap<_, _> =
                target_assignment.into_iter().collect();
            working
                .swap_site_indices(&target_std, &options.swap)
                .context("restructure_to: swap phase")?;
            Ok(working
                .fuse_to(target)
                .context("restructure_to: finalize after swap")?)
        }
        RestructurePlanKind::SplitThenFuse { split_target } => {
            let split = tree
                .split_to(split_target.as_ref(), &options.split)
                .context("restructure_to: split phase")?;
            split
                .fuse_to(target)
                .context("restructure_to: fuse phase")
                .map_err(TreeTNOperationError::from)
        }
    }?;

    let result = apply_final_truncation(result, options)?;
    if target.edge_count() > 0
        && !result
            .site_index_network()
            .share_equivalent_site_index_network(target)
    {
        bail!(
            "restructure_to: result topology does not match target: expected edges {:?}, got {:?}",
            target.edges().collect::<Vec<_>>(),
            result.site_index_network().edges().collect::<Vec<_>>()
        );
    }

    Ok(result)
}

impl<T, V> TreeTN<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Restructure this TreeTN to match a target site-index network.
    ///
    /// This is the plan-first public entry point for Issue #423 B2a.
    ///
    /// The current staged implementation already handles:
    /// - fuse-only restructures, where each current node maps to exactly one
    ///
    ///   target node;
    /// - split-only restructures, where each target node maps to exactly one
    ///
    ///   current node;
    /// - swap-only restructures, where the current and target topologies are
    ///
    ///   tree-isomorphic and only the site assignments differ;
    /// - conservative path-based swap-then-fuse restructures, where the
    ///
    ///   current nodes already map uniquely to target nodes but their target
    ///   groups must be rearranged into contiguous path blocks before fusing;
    /// - conservative mixed split-then-fuse restructures, where each current
    ///
    ///   node has at most one cross-node target fragment that must retain the
    ///   original external bonds.
    ///
    /// Unsupported patterns are reported explicitly. In particular, mixed
    /// cases that require both split planning and a subsequent move/swap phase
    /// may still remain intentionally staged behind placeholder errors while
    /// the pure planner is expanded.
    ///
    /// Related types:
    /// - [`RestructureOptions`] configures the split, transport, and optional
    ///
    ///   final truncation phases.
    /// - [`SiteIndexNetwork`] describes the desired final topology plus site
    ///
    ///   grouping.
    /// - [`TreeTN::split_to`](crate::treetn::TreeTN::split_to) and
    ///
    ///   [`TreeTN::swap_site_indices`](crate::treetn::TreeTN::swap_site_indices)
    ///   remain the lower-level building blocks that the executor will use.
    ///
    /// # Arguments
    /// * `target` - Desired final topology and site grouping.
    /// * `options` - Phase-specific options for split, transport, and optional
    ///
    ///   final truncation.
    ///
    /// # Returns
    /// A new `TreeTN` with the target node naming and target site-index
    /// network.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the target site grouping cannot be planned (for
    /// example an incompatible or unsupported regrouping), or when executing the
    /// split, transport, swap, fuse, or final truncation phases fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashSet;
    ///
    /// use tensor4all_core::{DynIndex, IdxTensor, TensorLike};
    /// use tensor4all_treetn::{RestructureOptions, SiteIndexNetwork, TreeTN};
    ///
    /// # fn main() -> anyhow::Result<()> {
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let t0 = IdxTensor::from_dense(vec![left.clone(), bond.clone()], vec![1.0, 0.0])?;
    /// let t1 = IdxTensor::from_dense(vec![bond, right.clone()], vec![1.0, 0.0])?;
    /// let treetn = TreeTN::<IdxTensor, String>::from_tensors(
    ///     vec![t0, t1],
    ///     vec!["A".to_string(), "B".to_string()],
    /// )?;
    ///
    /// let mut target: SiteIndexNetwork<String, DynIndex> = SiteIndexNetwork::new();
    /// assert!(target
    ///     .add_node("AB".to_string(), HashSet::from([left.clone(), right.clone()]))
    ///     .is_ok());
    ///
    /// let result = treetn.restructure_to(&target, &RestructureOptions::default())?;
    ///
    /// assert_eq!(result.node_count(), 1);
    /// let dense = result.contract_to_tensor()?;
    /// let expected = treetn.contract_to_tensor()?;
    /// assert!(dense.distance(&expected).unwrap() < 1e-12);
    /// # Ok::<(), anyhow::Error>(())
    /// # }
    /// ```
    pub fn restructure_to<TargetV>(
        &self,
        target: &SiteIndexNetwork<TargetV, T::Index>,
        options: &RestructureOptions,
    ) -> std::result::Result<TreeTN<T, TargetV>, TreeTNOperationError>
    where
        TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    {
        let plan = build_plan::<T, V, TargetV>(self.site_index_network(), target, &self.graph)
            .context("restructure_to: build plan")?;
        execute_plan(self, plan, target, options)
            .context("restructure_to: execute plan")
            .map_err(TreeTNOperationError::from)
    }
}

fn apply_final_truncation_on_session<V>(
    tree: TreeTN<tensor4all_core::IdxTensor, V>,
    options: &RestructureOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<TreeTN<tensor4all_core::IdxTensor, V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let Some(final_truncation) = options.final_truncation else {
        return Ok(tree);
    };
    let center = tree.node_names().into_iter().min().ok_or_else(|| {
        anyhow::anyhow!("restructure_to_on_session: cannot truncate an empty network")
    })?;
    tree.truncate_on_session([center], final_truncation, session)
        .context("restructure_to_on_session: final truncation")
}

fn execute_plan_on_session<CurrentV, TargetV>(
    tree: &TreeTN<tensor4all_core::IdxTensor, CurrentV>,
    plan: RestructurePlan<CurrentV, TargetV, tensor4all_core::DynIndex>,
    target: &SiteIndexNetwork<TargetV, tensor4all_core::DynIndex>,
    options: &RestructureOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> Result<TreeTN<tensor4all_core::IdxTensor, TargetV>>
where
    CurrentV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let result = match plan.kind {
        RestructurePlanKind::FuseOnly => tree.fuse_to_on_session(target, session),
        RestructurePlanKind::SplitOnly => tree.split_to_on_session(target, &options.split, session),
        RestructurePlanKind::SwapOnly { target_assignment } => {
            let mut working = clone_tree(tree)?;
            let target_std: std::collections::HashMap<_, _> =
                target_assignment.into_iter().collect();
            working
                .swap_site_indices_on_session(&target_std, &options.swap, session)
                .context("restructure_to_on_session: swap phase")?;
            Ok(working
                .fuse_to_on_session(target, session)
                .context("restructure_to_on_session: finalize after swap")?)
        }
        RestructurePlanKind::SwapThenFuse { target_assignment } => {
            let mut working = clone_tree(tree)?;
            let target_std: std::collections::HashMap<_, _> =
                target_assignment.into_iter().collect();
            working
                .swap_site_indices_on_session(&target_std, &options.swap, session)
                .context("restructure_to_on_session: swap phase")?;
            Ok(working
                .fuse_to_on_session(target, session)
                .context("restructure_to_on_session: finalize after swap")?)
        }
        RestructurePlanKind::SplitThenFuse { split_target } => {
            let split = tree
                .split_to_on_session(split_target.as_ref(), &options.split, session)
                .context("restructure_to_on_session: split phase")?;
            split
                .fuse_to_on_session(target, session)
                .context("restructure_to_on_session: fuse phase")
                .map_err(TreeTNOperationError::from)
        }
    }?;

    let result = apply_final_truncation_on_session(result, options, session)?;
    if target.edge_count() > 0
        && !result
            .site_index_network()
            .share_equivalent_site_index_network(target)
    {
        bail!(
            "restructure_to_on_session: result topology does not match target: expected edges {:?}, got {:?}",
            target.edges().collect::<Vec<_>>(),
            result.site_index_network().edges().collect::<Vec<_>>()
        );
    }

    Ok(result)
}

impl<V> TreeTN<tensor4all_core::IdxTensor, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// Restructure this TreeTN to match a target site-index network on a
    /// caller-owned explicit
    /// [`Session`](tensor4all_tensorbackend::explicit::Session).
    ///
    /// Mirrors [`Self::restructure_to`] across all supported restructure plans
    /// (fuse-only, split-only, swap-only, swap-then-fuse, split-then-fuse, and
    /// optional final truncation) without entering the process-global default
    /// execution backend.
    ///
    /// # Arguments
    /// * `target` - Target [`SiteIndexNetwork`] describing the final topology and site grouping.
    /// * `options` - [`RestructureOptions`] configuring split, swap, and optional final truncation.
    /// * `session` - Caller-owned explicit execution session.
    ///
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when the current and target site sets
    /// differ, when the requested restructure pattern is unsupported, when any
    /// operand tensor touched by contraction, factorization, canonicalization,
    /// or truncation is not admitted by the explicit session (such as an
    /// AD-tracked or device-resident payload, or a diagonal or structured
    /// payload whose values are not all equal, or two such factors meeting
    /// without a dense neighbour; a uniform one is a scaled Kronecker delta and
    /// is contracted into its dense neighbour as an exact identity, but a
    /// factorization of such a factor still needs a dense operand; 0-step or
    /// single-node-group metadata paths do not enter `session`), when any
    /// internal split, swap, fuse, or truncation step fails on `session`, or
    /// when the resulting topology does not match `target`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashSet;
    ///
    /// use tensor4all_core::{DynIndex, IdxTensor};
    /// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
    /// use tensor4all_treetn::{RestructureOptions, SiteIndexNetwork, TreeTN};
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut engine = CpuEngine::serial();
    /// let mut session = Session::new(&mut engine);
    /// let left = DynIndex::new_dyn(2);
    /// let right = DynIndex::new_dyn(2);
    /// let bond = DynIndex::new_dyn(1);
    /// let t0 = IdxTensor::from_dense_compact(vec![left.clone(), bond.clone()], vec![1.0, 0.0])?;
    /// let t1 = IdxTensor::from_dense_compact(vec![bond, right.clone()], vec![1.0, 0.0])?;
    /// let treetn = TreeTN::<IdxTensor, String>::from_tensors(
    ///     vec![t0, t1],
    ///     vec!["A".to_string(), "B".to_string()],
    /// )?;
    ///
    /// let mut target: SiteIndexNetwork<String, DynIndex> = SiteIndexNetwork::new();
    /// target.add_node("AB".to_string(), HashSet::from([left, right]))?;
    ///
    /// let result = treetn.restructure_to_on_session(
    ///     &target,
    ///     &RestructureOptions::default(),
    ///     &mut session,
    /// )?;
    /// assert_eq!(result.node_count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn restructure_to_on_session<TargetV>(
        &self,
        target: &SiteIndexNetwork<TargetV, tensor4all_core::DynIndex>,
        options: &RestructureOptions,
        session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    ) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, TargetV>, TreeTNOperationError>
    where
        TargetV: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    {
        let plan = build_plan::<tensor4all_core::IdxTensor, V, TargetV>(
            self.site_index_network(),
            target,
            &self.graph,
        )
        .context("restructure_to_on_session: build plan")?;
        execute_plan_on_session(self, plan, target, options, session)
            .context("restructure_to_on_session: execute plan")
            .map_err(TreeTNOperationError::from)
    }
}

#[cfg(test)]
mod tests;
