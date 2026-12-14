//! Site index swap: reorder which node holds which site index.
//!
//! Implements swapping site indices between adjacent nodes along the tree
//! so that the network reaches a target assignment (index -> node name).

use crate::error::TreeTNOperationError;
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;

use anyhow::Result;

use tensor4all_core::{SvdTruncationPolicy, TensorLike};

use crate::node_name_network::NodeNameNetwork;

use super::TreeTN;

// ============================================================================
// SwapOptions
// ============================================================================

/// Options for site index swap (truncation during SVD).
///
/// When `max_bond_dim` or `svd_policy` are set, the swap may introduce
/// approximation error by truncating bond dimension. Default (both `None`)
/// allows rank growth to preserve the tensor exactly: `None` is an explicit
/// "no truncation" request and does *not* fall back to the process-global SVD
/// truncation policy.
///
/// # Examples
///
/// ```
/// use tensor4all_core::SvdTruncationPolicy;
/// use tensor4all_treetn::SwapOptions;
///
/// let exact = SwapOptions::default();
/// assert_eq!(exact.max_bond_dim, None);
/// assert_eq!(exact.svd_policy, None);
///
/// let policy = SvdTruncationPolicy::new(1e-10).with_squared_values();
/// let truncated = SwapOptions {
///     max_bond_dim: Some(16),
///     svd_policy: None,
/// }
/// .with_svd_policy(policy);
/// assert_eq!(truncated.max_bond_dim, Some(16));
/// assert_eq!(truncated.svd_policy, Some(policy));
/// ```
#[derive(Debug, Clone, Default)]
pub struct SwapOptions {
    /// Maximum bond dimension after each SVD (None = no limit).
    pub max_bond_dim: Option<usize>,
    /// SVD truncation policy (None = no truncation, equivalent to
    /// `Some(SvdTruncationPolicy::new(0.0))`).
    pub svd_policy: Option<SvdTruncationPolicy>,
}

impl SwapOptions {
    /// Set the SVD truncation policy applied to each swap factorization.
    ///
    /// # Arguments
    /// * `policy` - Scale, measure, and rank-selection rule forwarded whole to
    ///   the per-edge SVD.
    ///
    /// # Returns
    /// Updated options using `policy` for truncation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::SvdTruncationPolicy;
    /// use tensor4all_treetn::SwapOptions;
    ///
    /// let policy = SvdTruncationPolicy::new(1e-8).with_discarded_tail_sum();
    /// let options = SwapOptions::default().with_svd_policy(policy);
    ///
    /// assert_eq!(options.svd_policy, Some(policy));
    /// ```
    #[must_use]
    pub fn with_svd_policy(mut self, policy: SvdTruncationPolicy) -> Self {
        self.svd_policy = Some(policy);
        self
    }
}

// ============================================================================
// ScheduledSwapStep
// ============================================================================

/// A single two-site update step in a pre-computed swap schedule.
///
/// Use this to inspect exactly which edge is updated, whether the canonical
/// center must be transported first, and which site indices must end up on
/// each side of the edge after the local factorization.
///
/// Related types:
/// - [`SwapSchedule`] stores the full ordered sequence of these steps.
/// - [`SwapOptions`] controls truncation only during execution, not schedule construction.
///
/// # Examples
///
/// ```
/// use std::collections::HashSet;
///
/// use tensor4all_treetn::ScheduledSwapStep;
///
/// let step = ScheduledSwapStep {
///     transport_path: vec!["L0".to_string(), "C".to_string()],
///     node_a: "C".to_string(),
///     node_b: "L1".to_string(),
///     a_side_sites: HashSet::from(["s1".to_string()]),
///     b_side_sites: HashSet::from(["s0".to_string()]),
/// };
///
/// assert_eq!(step.transport_path, vec!["L0".to_string(), "C".to_string()]);
/// assert!(step.a_side_sites.contains("s1"));
/// assert!(step.b_side_sites.contains("s0"));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledSwapStep<V, K>
where
    K: Eq + Hash,
{
    /// Path to transport the canonical center before the swap.
    ///
    /// Empty when the center is already at `node_a` or `node_b`.
    /// Otherwise this is `[current_center, ..., node_a]`.
    pub transport_path: Vec<V>,
    /// The first node in the directed sweep edge.
    pub node_a: V,
    /// The second node in the directed sweep edge.
    pub node_b: V,
    /// Site index keys that should live on `node_a`'s side after this step.
    pub a_side_sites: HashSet<K>,
    /// Site index keys that should live on `node_b`'s side after this step.
    pub b_side_sites: HashSet<K>,
}

// ============================================================================
// SwapSchedule
// ============================================================================

/// Pre-computed swap schedule for `swap_site_indices`.
///
/// The schedule is derived purely from graph structure plus current and target
/// site assignments. It contains no tensor data and can therefore be built,
/// inspected, and unit-tested without performing any tensor contractions.
///
/// Related types:
/// - [`ScheduledSwapStep`] is one local two-site update in this schedule.
/// - [`SwapOptions`] affects execution of the schedule, but not its contents.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
///
/// use tensor4all_treetn::{NodeNameNetwork, SwapSchedule};
///
/// let mut topology = NodeNameNetwork::new();
/// topology.add_node("A".to_string()).unwrap();
/// topology.add_node("B".to_string()).unwrap();
/// topology.add_edge(&"A".to_string(), &"B".to_string()).unwrap();
///
/// let current = HashMap::from([("s0".to_string(), "A".to_string())]);
/// let target = HashMap::from([("s0".to_string(), "B".to_string())]);
/// let root = "A".to_string();
///
/// let schedule = SwapSchedule::build(&topology, &current, &target, &root).unwrap();
///
/// assert_eq!(schedule.root, "A");
/// assert_eq!(schedule.steps.len(), 1);
/// assert_eq!(schedule.steps[0].node_a, "A");
/// assert_eq!(schedule.steps[0].node_b, "B");
/// ```
#[derive(Debug, Clone)]
pub struct SwapSchedule<V, K>
where
    K: Eq + Hash,
{
    /// Root used for the base Euler sweep and initial canonicalization.
    pub root: V,
    /// Fully expanded sequence of swap steps.
    pub steps: Vec<ScheduledSwapStep<V, K>>,
}

impl<V, K> SwapSchedule<V, K>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    /// Build a capacity-preserving swap schedule from topology plus current and
    /// target assignments.
    ///
    /// The returned schedule is a pure graph computation. It avoids piling
    /// intermediate sites onto a single node during long-range permutations:
    ///
    /// - On linear chains where every node holds at most one initial and one
    ///   target site, it emits alternating adjacent 1-for-1 neighbor swaps
    ///   (cocktail-shaker sweeps), keeping every node at most one site at every
    ///   step with minimal canonical-center transport.
    /// - On general trees (including multi-site nodes, empty transit nodes,
    ///   partial targets, and count-changing targets), it first balances node
    ///   site counts along shortest surplus-to-deficit paths and then routes
    ///   sites via opposing pair swaps and leaf-peeling swaps, keeping every
    ///   node at most `max(c_init(v), c_target(v), 1)` sites at every step.
    ///
    /// # Arguments
    /// * `topology` - Tree topology whose nodes are named by `V`.
    /// * `current_assignment` - Current node for every site index key in the network.
    /// * `target_assignment` - Partial target map; indices not listed keep their current node.
    /// * `root` - Sweep root and assumed initial canonical center.
    ///
    /// # Returns
    /// A [`SwapSchedule`] containing the ordered local updates needed to realize `target_assignment`.
    ///
    /// # Errors
    /// Returns an error if `root` is missing, an index key in `target_assignment`
    /// is unknown, a referenced node is missing from `topology`, the topology is
    /// disconnected, or the schedule fails to satisfy the requested target assignment.
    pub fn build(
        topology: &NodeNameNetwork<V>,
        current_assignment: &HashMap<K, V>,
        target_assignment: &HashMap<K, V>,
        root: &V,
    ) -> std::result::Result<Self, TreeTNOperationError> {
        if !topology.has_node(root) {
            return Err(
                anyhow::anyhow!("SwapSchedule::build: root {:?} not in topology", root).into(),
            );
        }

        for (index, current_node) in current_assignment {
            if !topology.has_node(current_node) {
                return Err(anyhow::anyhow!(
                    "SwapSchedule::build: current node {:?} for index {:?} is not in the topology",
                    current_node,
                    index
                )
                .into());
            }
        }

        for (index, target_node) in target_assignment {
            if !current_assignment.contains_key(index) {
                return Err(anyhow::anyhow!(
                    "SwapSchedule::build: target_assignment contains index {:?} which is not in the network",
                    index
                ).into());
            }
            if !topology.has_node(target_node) {
                return Err(anyhow::anyhow!(
                    "SwapSchedule::build: target node {:?} for index {:?} is not in the topology",
                    target_node,
                    index
                )
                .into());
            }
        }

        let tree = IndexedTree::from_topology(topology, root)?;

        if positions_satisfy_targets(current_assignment, target_assignment) {
            return Ok(Self {
                root: root.clone(),
                steps: Vec::new(),
            });
        }

        let n = tree.len();
        let mut sites = Vec::with_capacity(current_assignment.len());
        let mut cur_node = Vec::with_capacity(current_assignment.len());
        let mut target_node = Vec::with_capacity(current_assignment.len());
        let mut c_init = vec![0usize; n];
        let mut c_target = vec![0usize; n];

        for (index, current_v) in current_assignment {
            let cur_id = tree.id_of(current_v).ok_or_else(|| {
                anyhow::anyhow!(
                    "SwapSchedule::build: current node {:?} not indexed",
                    current_v
                )
            })?;
            let target_v = target_assignment.get(index).unwrap_or(current_v);
            let tgt_id = tree.id_of(target_v).ok_or_else(|| {
                anyhow::anyhow!(
                    "SwapSchedule::build: target node {:?} not indexed",
                    target_v
                )
            })?;
            sites.push(index.clone());
            cur_node.push(cur_id);
            target_node.push(tgt_id);
            c_init[cur_id] += 1;
            c_target[tgt_id] += 1;
        }

        let steps = if c_init.iter().all(|&c| c <= 1) && c_target.iter().all(|&c| c <= 1) {
            if let Some(chain) = tree.linear_chain_order() {
                build_chain_schedule(&tree, &sites, &cur_node, &target_node, &chain)?
            } else {
                build_tree_schedule(&tree, &sites, &cur_node, &target_node, &c_target)?
            }
        } else {
            build_tree_schedule(&tree, &sites, &cur_node, &target_node, &c_target)?
        };

        Ok(Self {
            root: root.clone(),
            steps,
        })
    }
}

fn positions_satisfy_targets<V, K>(
    position: &HashMap<K, V>,
    target_assignment: &HashMap<K, V>,
) -> bool
where
    V: Eq,
    K: Hash + Eq,
{
    target_assignment
        .iter()
        .all(|(index, target_node)| position.get(index).is_some_and(|node| node == target_node))
}

// ============================================================================
// IndexedTree: compact tree representation for schedule construction
// ============================================================================

pub(crate) struct IndexedTree<V> {
    names: Vec<V>,
    name_to_id: FxHashMap<V, usize>,
    adj: Vec<Vec<usize>>,
    in_time: Vec<usize>,
    out_time: Vec<usize>,
    euler_edges: Vec<(usize, usize)>,
    root_id: usize,
}

impl<V> IndexedTree<V>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
{
    pub(crate) fn from_topology(topology: &NodeNameNetwork<V>, root: &V) -> Result<Self> {
        let root_graph_idx = topology.node_index(root).ok_or_else(|| {
            anyhow::anyhow!("SwapSchedule::build: root {:?} not in topology", root)
        })?;

        let graph = topology.graph();
        let node_count = graph.node_count();

        let mut names = Vec::with_capacity(node_count);
        let mut name_to_id = FxHashMap::with_capacity_and_hasher(node_count, Default::default());
        let mut graph_to_id = FxHashMap::with_capacity_and_hasher(node_count, Default::default());
        let mut id_to_graph = Vec::with_capacity(node_count);

        // Assign IDs in BFS order from root, verifying connectivity.
        let mut queue = VecDeque::new();
        graph_to_id.insert(root_graph_idx, 0usize);
        queue.push_back(root_graph_idx);

        while let Some(g_idx) = queue.pop_front() {
            let name = topology
                .node_name(g_idx)
                .ok_or_else(|| anyhow::anyhow!("SwapSchedule::build: node name not found"))?
                .clone();
            let id = names.len();
            names.push(name.clone());
            name_to_id.insert(name, id);
            id_to_graph.push(g_idx);

            for neighbor in graph.neighbors(g_idx) {
                if !graph_to_id.contains_key(&neighbor) {
                    let next_id = graph_to_id.len();
                    graph_to_id.insert(neighbor, next_id);
                    queue.push_back(neighbor);
                }
            }
        }

        if names.len() != node_count {
            return Err(anyhow::anyhow!(
                "SwapSchedule::build: topology must be connected"
            ));
        }

        let mut adj = vec![Vec::new(); node_count];
        for (id, &g_idx) in id_to_graph.iter().enumerate() {
            for neighbor in graph.neighbors(g_idx) {
                let nb_id = *graph_to_id
                    .get(&neighbor)
                    .ok_or_else(|| anyhow::anyhow!("SwapSchedule::build: neighbor not indexed"))?;
                adj[id].push(nb_id);
            }
        }

        // Iterative DFS from root (id = 0) to compute entry/exit timestamps and Euler tour.
        let mut in_time = vec![0usize; node_count];
        let mut out_time = vec![0usize; node_count];
        let mut euler_edges = Vec::with_capacity(node_count.saturating_sub(1) * 2);
        let mut timer = 0usize;

        // Stack: (node, parent, next_child_idx)
        let mut stack: Vec<(usize, Option<usize>, usize)> = vec![(0, None, 0)];
        in_time[0] = timer;
        timer += 1;

        while let Some((node, parent, next_idx)) = stack.pop() {
            if next_idx < adj[node].len() {
                let nb = adj[node][next_idx];
                stack.push((node, parent, next_idx + 1));
                if Some(nb) != parent {
                    euler_edges.push((node, nb));
                    in_time[nb] = timer;
                    timer += 1;
                    stack.push((nb, Some(node), 0));
                }
            } else {
                out_time[node] = timer;
                timer += 1;
                if let Some(p) = parent {
                    euler_edges.push((node, p));
                }
            }
        }

        Ok(Self {
            names,
            name_to_id,
            adj,
            in_time,
            out_time,
            euler_edges,
            root_id: 0,
        })
    }

    pub(crate) fn id_of(&self, name: &V) -> Option<usize> {
        self.name_to_id.get(name).copied()
    }
}

impl<V> IndexedTree<V> {
    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    /// Returns `true` iff `target` is on the A-side of adjacent edge `(node_a, node_b)`.
    pub(crate) fn is_on_a_side(&self, node_a: usize, node_b: usize, target: usize) -> bool {
        if target == node_a {
            return true;
        }
        if target == node_b {
            return false;
        }
        let in_a = self.in_time[node_a];
        let out_a = self.out_time[node_a];
        let in_b = self.in_time[node_b];
        let out_b = self.out_time[node_b];
        let in_t = self.in_time[target];
        let out_t = self.out_time[target];

        if in_a <= in_b && out_b <= out_a {
            !(in_b <= in_t && out_t <= out_b)
        } else {
            in_a <= in_t && out_t <= out_a
        }
    }

    /// Unique path of node IDs from `from` to `to` (inclusive).
    pub(crate) fn path(&self, from: usize, to: usize) -> Vec<usize> {
        if from == to {
            return vec![from];
        }
        let n = self.names.len();
        let mut prev = vec![usize::MAX; n];
        let mut queue = VecDeque::new();
        prev[from] = from;
        queue.push_back(from);

        while let Some(u) = queue.pop_front() {
            if u == to {
                break;
            }
            for &v in &self.adj[u] {
                if prev[v] == usize::MAX {
                    prev[v] = u;
                    queue.push_back(v);
                }
            }
        }

        let mut path = Vec::new();
        let mut cur = to;
        while cur != from {
            path.push(cur);
            cur = prev[cur];
        }
        path.push(from);
        path.reverse();
        path
    }

    /// If the tree is a linear chain (`len >= 2` and max degree `<= 2`), returns
    /// the ordered node IDs along the chain starting from the endpoint closer to `root_id`.
    pub(crate) fn linear_chain_order(&self) -> Option<Vec<usize>> {
        let n = self.names.len();
        if n < 2 || self.adj.iter().any(|neighbors| neighbors.len() > 2) {
            return None;
        }

        let mut endpoints = self
            .adj
            .iter()
            .enumerate()
            .filter_map(|(id, neighbors)| (neighbors.len() == 1).then_some(id));
        let ep0 = endpoints.next()?;
        let ep1 = endpoints.next()?;

        // Pick the endpoint closer to root_id (prefer root_id itself if it is an endpoint).
        let start = if ep0 == self.root_id {
            ep0
        } else if ep1 == self.root_id {
            ep1
        } else if self.path(self.root_id, ep0).len() <= self.path(self.root_id, ep1).len() {
            ep0
        } else {
            ep1
        };

        let mut order = Vec::with_capacity(n);
        let mut prev = usize::MAX;
        let mut cur = start;
        order.push(cur);
        while order.len() < n {
            let next = self.adj[cur].iter().copied().find(|&nb| nb != prev)?;
            order.push(next);
            prev = cur;
            cur = next;
        }
        Some(order)
    }
}

// ============================================================================
// ScheduleEmitter
// ============================================================================

struct ScheduleEmitter<'a, V, K>
where
    K: Eq + Hash,
{
    tree: &'a IndexedTree<V>,
    sites: &'a [K],
    at_node: Vec<Vec<usize>>,
    center: usize,
    steps: Vec<ScheduledSwapStep<V, K>>,
}

impl<'a, V, K> ScheduleEmitter<'a, V, K>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    fn new(tree: &'a IndexedTree<V>, sites: &'a [K], cur_node: &[usize]) -> Self {
        let mut at_node = vec![Vec::new(); tree.len()];
        for (sid, &nid) in cur_node.iter().enumerate() {
            at_node[nid].push(sid);
        }
        Self {
            tree,
            sites,
            at_node,
            center: tree.root_id,
            steps: Vec::new(),
        }
    }

    fn emit_edge(&mut self, node_a: usize, node_b: usize, new_a: Vec<usize>, new_b: Vec<usize>) {
        let transport_path = if self.center == node_a || self.center == node_b {
            Vec::new()
        } else {
            self.tree
                .path(self.center, node_a)
                .into_iter()
                .map(|id| self.tree.names[id].clone())
                .collect()
        };

        let a_side_sites = new_a.iter().map(|&sid| self.sites[sid].clone()).collect();
        let b_side_sites = new_b.iter().map(|&sid| self.sites[sid].clone()).collect();

        self.steps.push(ScheduledSwapStep {
            transport_path,
            node_a: self.tree.names[node_a].clone(),
            node_b: self.tree.names[node_b].clone(),
            a_side_sites,
            b_side_sites,
        });

        self.at_node[node_a] = new_a;
        self.at_node[node_b] = new_b;
        self.center = node_b;
    }

    /// Move a single site `site_id` across adjacent edge `(from, to)`, keeping
    /// all other sites on their current side. Canonical center ends on `to`.
    fn move_one_site(&mut self, from: usize, to: usize, site_id: usize) {
        let mut new_from = Vec::with_capacity(self.at_node[from].len().saturating_sub(1));
        for &sid in &self.at_node[from] {
            if sid != site_id {
                new_from.push(sid);
            }
        }
        let mut new_to = self.at_node[to].clone();
        new_to.push(site_id);
        self.emit_edge(from, to, new_from, new_to);
    }

    /// Exchange `move_to_b` (currently on `node_a`) with `move_to_a` (currently on `node_b`)
    /// across adjacent edge `(node_a, node_b)`. Canonical center ends on `node_b`.
    fn swap_sites_on_edge(
        &mut self,
        node_a: usize,
        node_b: usize,
        move_to_b: &[usize],
        move_to_a: &[usize],
    ) {
        let mut new_a = Vec::with_capacity(self.at_node[node_a].len());
        for &sid in &self.at_node[node_a] {
            if !move_to_b.contains(&sid) {
                new_a.push(sid);
            }
        }
        new_a.extend_from_slice(move_to_a);

        let mut new_b = Vec::with_capacity(self.at_node[node_b].len());
        for &sid in &self.at_node[node_b] {
            if !move_to_a.contains(&sid) {
                new_b.push(sid);
            }
        }
        new_b.extend_from_slice(move_to_b);

        self.emit_edge(node_a, node_b, new_a, new_b);
    }

    fn all_at_target(&self, target_node: &[usize]) -> bool {
        self.at_node
            .iter()
            .enumerate()
            .all(|(nid, list)| list.iter().all(|&sid| target_node[sid] == nid))
    }
}

// ============================================================================
// 1D chain cocktail-shaker schedule (<= 1 site per node at every step)
// ============================================================================

fn build_chain_schedule<V, K>(
    tree: &IndexedTree<V>,
    sites: &[K],
    cur_node: &[usize],
    target_node: &[usize],
    chain: &[usize],
) -> Result<Vec<ScheduledSwapStep<V, K>>>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    let n = chain.len();
    let mut pos_of_node = vec![0usize; n];
    for (pos, &nid) in chain.iter().enumerate() {
        pos_of_node[nid] = pos;
    }

    let mut slot: Vec<Option<usize>> = vec![None; n];
    let mut target_pos = vec![0usize; sites.len()];
    for sid in 0..sites.len() {
        slot[pos_of_node[cur_node[sid]]] = Some(sid);
        target_pos[sid] = pos_of_node[target_node[sid]];
    }

    let mut emitter = ScheduleEmitter::new(tree, sites, cur_node);
    let mut left_to_right = pos_of_node[tree.root_id] <= n / 2;
    let max_passes = 2 * n + 2;

    for _ in 0..max_passes {
        if slot
            .iter()
            .enumerate()
            .all(|(pos, s)| s.is_none_or(|sid| target_pos[sid] == pos))
        {
            break;
        }

        let mut any_moved = false;

        if left_to_right {
            for i in 0..(n - 1) {
                match (slot[i], slot[i + 1]) {
                    (Some(a), Some(b)) if target_pos[a] > target_pos[b] => {
                        emitter.emit_edge(chain[i], chain[i + 1], vec![b], vec![a]);
                        slot.swap(i, i + 1);
                        any_moved = true;
                    }
                    (Some(a), None) if target_pos[a] > i => {
                        emitter.emit_edge(chain[i], chain[i + 1], Vec::new(), vec![a]);
                        slot[i] = None;
                        slot[i + 1] = Some(a);
                        any_moved = true;
                    }
                    (None, Some(b)) if target_pos[b] <= i => {
                        emitter.emit_edge(chain[i], chain[i + 1], vec![b], Vec::new());
                        slot[i] = Some(b);
                        slot[i + 1] = None;
                        any_moved = true;
                    }
                    _ => {}
                }
            }
        } else {
            for i in (0..(n - 1)).rev() {
                match (slot[i], slot[i + 1]) {
                    (Some(a), Some(b)) if target_pos[a] > target_pos[b] => {
                        emitter.emit_edge(chain[i + 1], chain[i], vec![a], vec![b]);
                        slot.swap(i, i + 1);
                        any_moved = true;
                    }
                    (Some(a), None) if target_pos[a] > i => {
                        emitter.emit_edge(chain[i + 1], chain[i], vec![a], Vec::new());
                        slot[i] = None;
                        slot[i + 1] = Some(a);
                        any_moved = true;
                    }
                    (None, Some(b)) if target_pos[b] <= i => {
                        emitter.emit_edge(chain[i + 1], chain[i], Vec::new(), vec![b]);
                        slot[i] = Some(b);
                        slot[i + 1] = None;
                        any_moved = true;
                    }
                    _ => {}
                }
            }
        }

        if !any_moved {
            break;
        }
        left_to_right = !left_to_right;
    }

    if !emitter.all_at_target(target_node) {
        return Err(anyhow::anyhow!(
            "SwapSchedule::build: chain schedule did not converge"
        ));
    }

    Ok(emitter.steps)
}

// ============================================================================
// General-tree capacity-bounded schedule (Phase 1: count balance, Phase 2: routing)
// ============================================================================

fn build_tree_schedule<V, K>(
    tree: &IndexedTree<V>,
    sites: &[K],
    cur_node: &[usize],
    target_node: &[usize],
    c_target: &[usize],
) -> Result<Vec<ScheduledSwapStep<V, K>>>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    let mut emitter = ScheduleEmitter::new(tree, sites, cur_node);

    // Phase 1: Balance node counts so every node v has at_node[v].len() == c_target[v].
    // Transfers pull along shortest surplus -> deficit paths without exceeding
    // max(c_init(v), c_target(v), 1) on any node.
    balance_node_counts(&mut emitter, tree, target_node, c_target)?;

    // Phase 2: Route sites while strictly preserving node counts (empty transit nodes
    // hold at most 1 site during a swap across them).
    let n = tree.len();
    let mut fixed = vec![false; n];
    let mut active_degree: Vec<usize> = tree.adj.iter().map(Vec::len).collect();

    // Bound iterations generously; every outer iteration either fixes a site at a leaf
    // or terminates via happy swaps.
    let max_rounds = sites.len() + n + 2;
    for _ in 0..max_rounds {
        // 2a. Greedy opposing-pair (happy) swaps along the Euler tour.
        run_happy_swap_sweeps(&mut emitter, tree, target_node);

        if emitter.all_at_target(target_node) {
            return Ok(emitter.steps);
        }

        // 2b. Peel already-satisfied leaves from the unfixed subtree.
        peel_satisfied_leaves(
            tree,
            &emitter.at_node,
            target_node,
            &mut fixed,
            &mut active_degree,
        );

        // 2c. Pick an unfixed leaf that still misses at least one target site,
        // preferring one closest to the current canonical center.
        let leaf =
            pick_unfixed_leaf(tree, &fixed, &active_degree, emitter.center).ok_or_else(|| {
                anyhow::anyhow!("SwapSchedule::build: no unfixed leaf found before convergence")
            })?;

        // Find a site targeting `leaf` that is currently on another node (closest to `leaf`).
        let (src_node, site_id) =
            find_closest_missing_site(tree, &emitter.at_node, target_node, leaf).ok_or_else(
                || anyhow::anyhow!("SwapSchedule::build: missing site not found for unfixed leaf"),
            )?;

        route_site_to_leaf(&mut emitter, tree, target_node, src_node, leaf, site_id)?;
    }

    if !emitter.all_at_target(target_node) {
        return Err(anyhow::anyhow!(
            "SwapSchedule::build: tree schedule did not converge"
        ));
    }

    Ok(emitter.steps)
}

fn balance_node_counts<V, K>(
    emitter: &mut ScheduleEmitter<'_, V, K>,
    tree: &IndexedTree<V>,
    target_node: &[usize],
    c_target: &[usize],
) -> Result<()>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    let n = tree.len();
    loop {
        // Multi-source BFS from all surplus nodes to find the closest deficit node.
        let mut prev = vec![usize::MAX; n];
        let mut queue = VecDeque::new();
        for v in 0..n {
            if emitter.at_node[v].len() > c_target[v] {
                prev[v] = v;
                queue.push_back(v);
            }
        }
        if queue.is_empty() {
            return Ok(());
        }

        let mut dst = None;
        while let Some(u) = queue.pop_front() {
            if emitter.at_node[u].len() < c_target[u] {
                dst = Some(u);
                break;
            }
            for &nb in &tree.adj[u] {
                if prev[nb] == usize::MAX {
                    prev[nb] = u;
                    queue.push_back(nb);
                }
            }
        }

        let dst = dst.ok_or_else(|| {
            anyhow::anyhow!("SwapSchedule::build: surplus node has no matching deficit node")
        })?;

        // Reconstruct shortest surplus -> deficit path u_0, ..., u_m.
        let mut path = Vec::new();
        let mut cur = dst;
        while prev[cur] != cur {
            path.push(cur);
            cur = prev[cur];
        }
        path.push(cur);
        path.reverse();

        // Relay 1 site along path from u_0 to u_m by pulling from the nearest non-empty
        // predecessor of each deficit position. No node exceeds max(c_init, c_target, 1).
        let mut cur_idx = path.len() - 1;
        while cur_idx > 0 {
            let mut prev_idx = cur_idx - 1;
            while prev_idx > 0 && emitter.at_node[path[prev_idx]].is_empty() {
                prev_idx -= 1;
            }
            let u_prev = path[prev_idx];
            let u_next = path[prev_idx + 1];
            let site_id =
                pick_site_to_send(tree, &emitter.at_node[u_prev], target_node, u_prev, u_next)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "SwapSchedule::build: expected non-empty surplus predecessor"
                        )
                    })?;

            for j in prev_idx..cur_idx {
                emitter.move_one_site(path[j], path[j + 1], site_id);
            }
            cur_idx = prev_idx;
        }
    }
}

fn pick_site_to_send<V>(
    tree: &IndexedTree<V>,
    sites_at_u: &[usize],
    target_node: &[usize],
    u: usize,
    v: usize,
) -> Option<usize>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
{
    // Prefer a site whose target lies on the v-side of edge (u, v).
    if let Some(&sid) = sites_at_u
        .iter()
        .find(|&&sid| !tree.is_on_a_side(u, v, target_node[sid]))
    {
        return Some(sid);
    }
    // Next prefer any misplaced site (not already at home on u).
    if let Some(&sid) = sites_at_u.iter().find(|&&sid| target_node[sid] != u) {
        return Some(sid);
    }
    sites_at_u.first().copied()
}

fn run_happy_swap_sweeps<V, K>(
    emitter: &mut ScheduleEmitter<'_, V, K>,
    tree: &IndexedTree<V>,
    target_node: &[usize],
) where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    loop {
        let mut any_swapped = false;
        for &(u, v) in &tree.euler_edges {
            if emitter.at_node[u].is_empty() || emitter.at_node[v].is_empty() {
                continue;
            }
            let to_v: Vec<usize> = emitter.at_node[u]
                .iter()
                .copied()
                .filter(|&sid| !tree.is_on_a_side(u, v, target_node[sid]))
                .collect();
            if to_v.is_empty() {
                continue;
            }
            let to_u: Vec<usize> = emitter.at_node[v]
                .iter()
                .copied()
                .filter(|&sid| tree.is_on_a_side(u, v, target_node[sid]))
                .collect();
            let pairs = to_v.len().min(to_u.len());
            if pairs > 0 {
                emitter.swap_sites_on_edge(u, v, &to_v[..pairs], &to_u[..pairs]);
                any_swapped = true;
            }
        }
        if !any_swapped {
            break;
        }
    }
}

fn peel_satisfied_leaves<V>(
    tree: &IndexedTree<V>,
    at_node: &[Vec<usize>],
    target_node: &[usize],
    fixed: &mut [bool],
    active_degree: &mut [usize],
) {
    let mut queue = VecDeque::new();
    for v in 0..tree.len() {
        if !fixed[v] && active_degree[v] <= 1 && at_node[v].iter().all(|&sid| target_node[sid] == v)
        {
            queue.push_back(v);
        }
    }
    while let Some(v) = queue.pop_front() {
        if fixed[v] || active_degree[v] > 1 {
            continue;
        }
        if !at_node[v].iter().all(|&sid| target_node[sid] == v) {
            continue;
        }
        fixed[v] = true;
        for &nb in &tree.adj[v] {
            if !fixed[nb] {
                active_degree[nb] = active_degree[nb].saturating_sub(1);
                if active_degree[nb] <= 1 && at_node[nb].iter().all(|&sid| target_node[sid] == nb) {
                    queue.push_back(nb);
                }
            }
        }
    }
}

fn pick_unfixed_leaf<V>(
    tree: &IndexedTree<V>,
    fixed: &[bool],
    active_degree: &[usize],
    center: usize,
) -> Option<usize>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
{
    let mut best: Option<(usize, usize)> = None;
    for v in 0..tree.len() {
        if !fixed[v] && active_degree[v] <= 1 {
            let dist = tree.path(center, v).len();
            if best.is_none_or(|(best_dist, _)| dist < best_dist) {
                best = Some((dist, v));
            }
        }
    }
    best.map(|(_, v)| v)
}

fn find_closest_missing_site<V>(
    tree: &IndexedTree<V>,
    at_node: &[Vec<usize>],
    target_node: &[usize],
    leaf: usize,
) -> Option<(usize, usize)> {
    // BFS outward from `leaf` to find the nearest node holding a site targeting `leaf`.
    let mut visited = vec![false; tree.len()];
    let mut queue = VecDeque::new();
    visited[leaf] = true;
    queue.push_back(leaf);

    while let Some(u) = queue.pop_front() {
        if u != leaf {
            if let Some(&sid) = at_node[u].iter().find(|&&sid| target_node[sid] == leaf) {
                return Some((u, sid));
            }
        }
        for &nb in &tree.adj[u] {
            if !visited[nb] {
                visited[nb] = true;
                queue.push_back(nb);
            }
        }
    }
    None
}

fn route_site_to_leaf<V, K>(
    emitter: &mut ScheduleEmitter<'_, V, K>,
    tree: &IndexedTree<V>,
    target_node: &[usize],
    src: usize,
    leaf: usize,
    site_id: usize,
) -> Result<()>
where
    V: Clone + Hash + Eq + std::fmt::Debug + Send + Sync,
    K: Clone + Hash + Eq + std::fmt::Debug,
{
    let path = tree.path(src, leaf);
    let last_idx = path.len() - 1;
    let mut pos = 0usize;

    while pos < last_idx {
        // Find the next non-empty node along the path (guaranteed <= last_idx because
        // `leaf` has c_target[leaf] >= 1 and at_node[leaf].len() == c_target[leaf]).
        let mut next = pos + 1;
        while next < last_idx && emitter.at_node[path[next]].is_empty() {
            next += 1;
        }
        let u_next = path[next];
        let u_prev_edge = path[next - 1];

        let other_site = if next == last_idx {
            // At the destination leaf, swap with a site that does NOT belong at `leaf`.
            emitter.at_node[leaf]
                .iter()
                .copied()
                .find(|&sid| target_node[sid] != leaf)
                .ok_or_else(|| {
                    anyhow::anyhow!("SwapSchedule::build: destination leaf has no displaced site")
                })?
        } else {
            pick_site_to_send(
                tree,
                &emitter.at_node[u_next],
                target_node,
                u_next,
                u_prev_edge,
            )
            .ok_or_else(|| {
                anyhow::anyhow!("SwapSchedule::build: expected non-empty intermediate node")
            })?
        };

        if next == pos + 1 {
            // Adjacent 1-for-1 swap; center ends on path[next] for the next hop.
            emitter.swap_sites_on_edge(path[pos], u_next, &[site_id], &[other_site]);
        } else {
            // Transit across empty nodes path[pos+1..next] holding at most 1 site at a time.
            for j in pos..(next - 1) {
                emitter.move_one_site(path[j], path[j + 1], site_id);
            }
            // Swap at (u_next, u_prev_edge) so center lands on u_prev_edge for the return push.
            emitter.swap_sites_on_edge(u_next, u_prev_edge, &[other_site], &[site_id]);
            for j in ((pos + 1)..next).rev() {
                emitter.move_one_site(path[j], path[j - 1], other_site);
            }
        }

        pos = next;
    }

    Ok(())
}

// ============================================================================
// Helpers: current assignment
// ============================================================================

/// Build full site index -> node name from a TreeTN (all site indices).
pub(crate) fn current_site_assignment<T, V>(treetn: &TreeTN<T, V>) -> HashMap<T::Index, V>
where
    T: TensorLike,
    T::Index: Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut out: HashMap<T::Index, V> = HashMap::new();
    for node_name in treetn.node_names() {
        if let Some(site_space) = treetn.site_space(&node_name) {
            for idx in site_space {
                out.insert(idx.clone(), node_name.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
