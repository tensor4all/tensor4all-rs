//! Fit algorithm for TreeTN contraction.
//!
//! This module provides the fit (variational) algorithm for contracting two TreeTNs.
//! The algorithm iteratively optimizes `C ≈ A * B` by minimizing `||A*B - C||²`.
//!
//! # Algorithm Overview
//!
//! 1. Prepare input TNs with `sim_internal_inds()` to avoid index collision
//! 2. Initialize C (using zipup result or random)
//! 3. For each sweep:
//!    a. Compute/update environment tensors
//!    b. For each 2-site step:
//!       - Extract local tensors from A, B, C
//!       - Compute optimal local C tensor: L × A[i] × B[i] × A[j] × B[j] × R
//!       - Factorize and update C
//!       - Update environment cache
//!
//! # Environment Tensors
//!
//! For each edge (from, to), the environment `env[(from, to)]` represents:
//! - The contraction of the "from" side subtree of A×B with conj(C)
//! - Shape: (link_A, link_B, link_C) pointing towards "to"
//!
//! # References
//!
//! - T4AMPOContractions.jl: `contract_fit`, `leftenvironment!`, `rightenvironment!`
//! - ITensorNetworks.jl: `contract` with fitting algorithm

use crate::error::TreeTNOperationError;
use crate::ResidualCheck;
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::Hash;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rand::rngs::StdRng;
use rand::SeedableRng;

use tensor4all_core::{
    print_and_reset_contract_profile, print_and_reset_native_einsum_profile,
    reset_contract_profile, reset_native_einsum_profile, sort_indices_deterministic, AnyScalar,
    Canonical, DiscardedNorm, DynIndex, FactorizeAlg, FactorizeOptions, IdxTensor, IndexLike,
    SvdTruncationPolicy, TensorLike,
};

use num_complex::Complex64;

use super::contraction::{
    FitContractionReport, GlobalLeaves, IdentityNodes, LeafOps, LocalTruncationStep, SessionLeaves,
};
use super::localupdate::{LocalUpdateStep, LocalUpdateSweepPlan, LocalUpdater};
use super::TreeTN;

#[cfg(test)]
use std::cell::Cell;

#[derive(Debug, Default, Clone)]
struct FitProfile {
    zipup_init_time: Duration,
    canonicalize_time: Duration,
    sweep_time: Duration,
    env_get_time: Duration,
    env_leaf_time: Duration,
    env_internal_time: Duration,
    left_inds_time: Duration,
    two_site_contract_time: Duration,
    factorize_time: Duration,
    replace_time: Duration,
    invalidate_time: Duration,
    env_requests: usize,
    env_hits: usize,
    env_misses: usize,
    step_count: usize,
    sweep_count: usize,
}

thread_local! {
    static FIT_PROFILE_STATE: std::cell::RefCell<Option<FitProfile>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    static FORCE_FIT_PROFILE: Cell<bool> = const { Cell::new(false) };
}

fn fit_profile_enabled() -> bool {
    #[cfg(test)]
    if FORCE_FIT_PROFILE.with(Cell::get) {
        return true;
    }
    std::env::var("T4A_PROFILE_FIT").is_ok()
}

#[cfg(test)]
fn set_fit_profile_enabled_for_tests(enabled: bool) {
    FORCE_FIT_PROFILE.with(|slot| slot.set(enabled));
}

fn fit_profile_reset() {
    if fit_profile_enabled() {
        FIT_PROFILE_STATE.with(|state| {
            *state.borrow_mut() = Some(FitProfile::default());
        });
    }
}

fn with_fit_profile(f: impl FnOnce(&mut FitProfile)) {
    if fit_profile_enabled() {
        FIT_PROFILE_STATE.with(|state| {
            if let Some(profile) = state.borrow_mut().as_mut() {
                f(profile);
            }
        });
    }
}

fn take_fit_profile() -> Option<FitProfile> {
    FIT_PROFILE_STATE.with(|state| state.borrow_mut().take())
}

fn sorted_neighbors_by_node_index<T, V>(
    tn: &TreeTN<T, V>,
    node: &V,
    excluded: Option<&V>,
    context: &str,
) -> Result<Vec<V>>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut neighbors = Vec::new();
    for neighbor in tn.site_index_network().neighbors(node) {
        if excluded == Some(&neighbor) {
            continue;
        }
        let node_idx = tn.node_index(&neighbor).ok_or_else(|| {
            anyhow::anyhow!(
                "{context}: neighbor {:?} of node {:?} is missing from TreeTN node map",
                neighbor,
                node
            )
        })?;
        neighbors.push((node_idx.index(), neighbor));
    }
    neighbors.sort_by_key(|(index, _node)| *index);
    Ok(neighbors.into_iter().map(|(_index, node)| node).collect())
}

/// Like [`sorted_neighbors_by_node_index`], but caches the sorted neighbor list
/// of `node` in `cache` on first use.
///
/// The order depends only on the network topology, which is fixed for a whole
/// fit run, so the per-node sort and `node_index` lookups happen once per
/// (node, topology) instead of on every environment access.
fn cached_sorted_neighbors<T, V>(
    cache: &mut FxHashMap<V, Vec<V>>,
    tn: &TreeTN<T, V>,
    node: &V,
    context: &str,
) -> Result<Vec<V>>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    if let Some(order) = cache.get(node) {
        return Ok(order.clone());
    }
    let order = sorted_neighbors_by_node_index(tn, node, None, context)?;
    cache.insert(node.clone(), order.clone());
    Ok(order)
}

fn tensor_at_node<'a, T, V>(tn: &'a TreeTN<T, V>, node: &V, tree_name: &str) -> Result<&'a T>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let node_idx = tn
        .node_index(node)
        .ok_or_else(|| anyhow::anyhow!("Node {:?} not found in {}", node, tree_name))?;
    tn.tensor(node_idx)
        .ok_or_else(|| anyhow::anyhow!("Tensor for node {:?} not found in {}", node, tree_name))
}

fn tensors_share_contractable_index<T>(left: &T, right: &T) -> bool
where
    T: TensorLike,
{
    let left_indices = left.external_indices();
    let right_indices = right.external_indices();
    left_indices.iter().any(|left_index| {
        right_indices
            .iter()
            .any(|right_index| left_index.is_contractable(right_index))
    })
}

fn tensor_connected_components<T>(tensors: &[&T]) -> Vec<Vec<usize>>
where
    T: TensorLike,
{
    let mut visited = vec![false; tensors.len()];
    let mut components = Vec::new();

    for start in 0..tensors.len() {
        if visited[start] {
            continue;
        }

        let mut component = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;

        while let Some(current) = stack.pop() {
            component.push(current);
            for candidate in 0..tensors.len() {
                if visited[candidate] {
                    continue;
                }
                if tensors_share_contractable_index(tensors[current], tensors[candidate]) {
                    visited[candidate] = true;
                    stack.push(candidate);
                }
            }
        }

        component.sort_unstable();
        components.push(component);
    }

    components
}

fn contract_fit_tensor_refs<T>(tensors: &[&T], leaves: &dyn LeafOps<T>) -> Result<T>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    if tensors.is_empty() {
        return Err(anyhow::anyhow!(
            "fit contraction requires at least one tensor"
        ));
    }

    let components = tensor_connected_components(tensors);
    if components.len() == 1 {
        return leaves.contract_refs(tensors);
    }

    let mut contracted_components = Vec::with_capacity(components.len());
    for component in components {
        let component_refs = component
            .iter()
            .map(|&tensor_index| tensors[tensor_index])
            .collect::<Vec<_>>();
        let contracted = if component_refs.len() == 1 {
            component_refs[0].clone()
        } else {
            leaves
                .contract_refs(&component_refs)
                .map_err(|e| anyhow::anyhow!("component contract failed: {}", e))?
        };
        contracted_components.push(contracted);
    }

    let mut iter = contracted_components.into_iter();
    let mut result = iter
        .next()
        .ok_or_else(|| anyhow::anyhow!("fit contraction produced no components"))?;
    for component in iter {
        result = leaves
            .outer_product(&result, &component)
            .map_err(|e| anyhow::anyhow!("component outer product failed: {}", e))?;
    }

    Ok(result)
}

// ============================================================================
// FitEnvironment: Environment tensor cache
// ============================================================================

/// Environment tensor cache for fit algorithm.
///
/// Stores environment tensors for each directed edge (from, to).
/// The environment `env[(from, to)]` represents the contraction of the
/// "from" side subtree (A×B contracted with conj(C)).
///
/// # Lazy Evaluation
///
/// The cache starts empty. When an environment is requested via `get_or_compute`,
/// it is computed recursively from the leaves and cached for future use.
///
/// # Cache Invalidation
///
/// When tensors in a region T are updated, all caches containing those tensors
/// must be invalidated. The invalidation propagates recursively from T towards
/// the leaves of the tree.
#[derive(Debug, Clone)]
pub struct FitEnvironment<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq,
{
    /// Environment tensors: from -> to -> tensor.
    envs: FxHashMap<V, FxHashMap<V, T>>,
    /// Sorted neighbor lists (by `TreeTN` node index), cached per node.
    neighbor_order: FxHashMap<V, Vec<V>>,
}

impl<T, V> FitEnvironment<T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + std::fmt::Debug,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Create an empty environment cache.
    pub fn new() -> Self {
        Self {
            envs: FxHashMap::default(),
            neighbor_order: FxHashMap::default(),
        }
    }

    /// Get the environment tensor for edge (from, to) if it exists.
    pub fn get(&self, from: &V, to: &V) -> Option<&T> {
        self.envs.get(from).and_then(|to_envs| to_envs.get(to))
    }

    /// Insert an environment tensor for edge (from, to).
    /// Used by `get_or_compute`; tests may also seed it directly.
    pub(crate) fn insert(&mut self, from: V, to: V, env: T) {
        self.envs.entry(from).or_default().insert(to, env);
    }

    /// Check if environment exists for edge (from, to).
    pub fn contains(&self, from: &V, to: &V) -> bool {
        self.get(from, to).is_some()
    }

    /// Get the number of cached environments.
    pub fn len(&self) -> usize {
        self.envs.values().map(FxHashMap::len).sum()
    }

    /// Check if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    /// Clear all cached environments.
    pub fn clear(&mut self) {
        self.envs.clear();
        self.neighbor_order.clear();
    }

    /// Sorted neighbors of `node`, computing and caching the order on first use.
    fn sorted_neighbors(&mut self, tn: &TreeTN<T, V>, node: &V, context: &str) -> Result<Vec<V>> {
        cached_sorted_neighbors(&mut self.neighbor_order, tn, node, context)
    }

    /// Get or compute the environment tensor for edge (from, to).
    ///
    /// If the environment is cached, returns it directly.
    /// Otherwise, recursively computes it from child environments (towards leaves)
    /// and caches the result.
    ///
    /// # Arguments
    /// * `from` - The node whose subtree we're computing
    /// * `to` - The direction we're looking towards
    /// * `tn_a` - First input TreeTN
    /// * `tn_b` - Second input TreeTN
    /// * `tn_c` - Current approximation TreeTN
    /// # Errors
    ///
    /// Returns an error when `from` is not a node of `tn_c`, or when a node
    /// environment cannot be computed because a contraction fails or an index
    /// does not match.
    ///
    pub fn get_or_compute(
        &mut self,
        from: &V,
        to: &V,
        tn_a: &TreeTN<T, V>,
        tn_b: &TreeTN<T, V>,
        tn_c: &TreeTN<T, V>,
        leaves: &dyn LeafOps<T>,
    ) -> std::result::Result<T, TreeTNOperationError>
    where
        <T::Index as IndexLike>::Id:
            Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
        V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    {
        let started = fit_profile_enabled().then(Instant::now);
        with_fit_profile(|profile| {
            profile.env_requests += 1;
        });

        // If already cached, return a clone
        if let Some(env) = self.get(from, to) {
            if let Some(started) = started {
                with_fit_profile(|profile| {
                    profile.env_hits += 1;
                    profile.env_get_time += started.elapsed();
                });
            }
            return Ok(env.clone());
        }

        with_fit_profile(|profile| {
            profile.env_misses += 1;
        });

        // Get neighbors of `from` excluding `to`
        let mut child_neighbors =
            self.sorted_neighbors(tn_c, from, "FitEnvironment::get_or_compute")?;
        child_neighbors.retain(|neighbor| neighbor != to);

        // Recursively get or compute child environments
        let child_envs: Vec<T> = child_neighbors
            .iter()
            .map(|child| self.get_or_compute(child, from, tn_a, tn_b, tn_c, leaves))
            .collect::<std::result::Result<Vec<_>, TreeTNOperationError>>()?;

        // Compute the environment for (from, to) using child environments
        let env = compute_single_node_environment(from, to, tn_a, tn_b, tn_c, &child_envs, leaves)?;

        // Cache and return
        self.insert(from.clone(), to.clone(), env.clone());
        if let Some(started) = started {
            with_fit_profile(|profile| {
                profile.env_get_time += started.elapsed();
            });
        }
        Ok(env)
    }

    /// Invalidate all caches affected by updates to tensors in region T.
    ///
    /// For each `t ∈ T`:
    /// 1. Remove all `env[(t, *)]` (0th generation)
    /// 2. Recursively remove caches propagating towards leaves
    ///
    /// # Arguments
    /// * `region` - The set of nodes whose tensors were updated
    /// * `tn_c` - The TreeTN (for topology information)
    pub fn invalidate<'a>(&mut self, region: impl IntoIterator<Item = &'a V>, tn_c: &TreeTN<T, V>)
    where
        V: 'a + Send + Sync,
    {
        let _ = self.try_invalidate(region, tn_c);
    }

    fn try_invalidate<'a>(
        &mut self,
        region: impl IntoIterator<Item = &'a V>,
        tn_c: &TreeTN<T, V>,
    ) -> Result<()>
    where
        V: 'a + Send + Sync,
    {
        for t in region {
            // Get all neighbors of t
            let neighbors = self.sorted_neighbors(tn_c, t, "FitEnvironment::invalidate")?;

            // Remove all env[(t, *)] and propagate recursively
            for neighbor in neighbors {
                self.invalidate_recursive(t, &neighbor, tn_c)?;
            }
        }
        Ok(())
    }

    /// Recursively invalidate caches starting from env[(from, to)] towards leaves.
    ///
    /// If env[(from, to)] exists, remove it and propagate to env[(to, x)] for all x ≠ from.
    fn invalidate_recursive(&mut self, from: &V, to: &V, tn_c: &TreeTN<T, V>) -> Result<()> {
        // Remove env[(from, to)] if it exists
        let removed = self
            .envs
            .get_mut(from)
            .and_then(|to_envs| to_envs.remove(to))
            .is_some();
        if self.envs.get(from).is_some_and(FxHashMap::is_empty) {
            self.envs.remove(from);
        }
        if removed {
            // Propagate to next generation: env[(to, x)] for all neighbors x of to, x ≠ from
            let mut neighbors =
                self.sorted_neighbors(tn_c, to, "FitEnvironment::invalidate_recursive")?;
            neighbors.retain(|neighbor| neighbor != from);

            for neighbor in neighbors {
                self.invalidate_recursive(to, &neighbor, tn_c)?;
            }
        }
        Ok(())
    }

    /// Verify cache structural consistency.
    ///
    /// For any `env[(x, x1)]` where `x` is not a leaf (has neighbors other than `x1`),
    /// all child environments `env[(y, x)]` for neighbors `y ≠ x1` must exist.
    ///
    /// # Arguments
    /// * `tn_c` - The TreeTN (for topology information)
    ///
    /// # Returns
    /// `Ok(())` if consistent, or an error describing the inconsistency.
    /// # Errors
    ///
    /// Returns [`TreeTNOperationError`] when a cached environment's node is not in `tn_c`, or when
    /// a required child environment is missing.
    ///
    pub fn verify_structural_consistency(
        &self,
        tn_c: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError>
    where
        V: Clone + Hash + Eq + std::fmt::Debug,
    {
        for (from, to_envs) in self.envs.iter() {
            for to in to_envs.keys() {
                // Get neighbors of `from` excluding `to`
                let child_neighbors = sorted_neighbors_by_node_index(
                    tn_c,
                    from,
                    Some(to),
                    "FitEnvironment::verify_structural_consistency",
                )?;

                // If `from` is not a leaf, all child environments must exist
                for child in &child_neighbors {
                    if self.get(child, from).is_none() {
                        return Err(anyhow::anyhow!(
                            "Structural inconsistency: env[({:?}, {:?})] exists but child env[({:?}, {:?})] is missing",
                            from, to, child, from
                        ).into());
                    }
                }
            }
        }
        Ok(())
    }
}

impl<T, V> Default for FitEnvironment<T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + std::fmt::Debug,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Environment computation helpers
// ============================================================================

/// Environment cache for one sum target and the current variational state.
#[derive(Debug, Clone)]
pub(super) struct SumFitEnvironment<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq,
{
    envs: FxHashMap<V, FxHashMap<V, T>>,
    neighbor_order: FxHashMap<V, Vec<V>>,
}

impl<T, V> SumFitEnvironment<T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    pub(super) fn new() -> Self {
        Self {
            envs: FxHashMap::default(),
            neighbor_order: FxHashMap::default(),
        }
    }

    /// Sorted neighbors of `node`, computing and caching the order on first use.
    fn sorted_neighbors(&mut self, tn: &TreeTN<T, V>, node: &V, context: &str) -> Result<Vec<V>> {
        cached_sorted_neighbors(&mut self.neighbor_order, tn, node, context)
    }

    pub(super) fn get_or_compute(
        &mut self,
        from: &V,
        to: &V,
        target: &TreeTN<T, V>,
        psi: &TreeTN<T, V>,
        leaves: &dyn LeafOps<T>,
    ) -> std::result::Result<T, TreeTNOperationError> {
        if let Some(env) = self.envs.get(from).and_then(|to_envs| to_envs.get(to)) {
            return Ok(env.clone());
        }

        let mut child_neighbors =
            self.sorted_neighbors(psi, from, "SumFitEnvironment::get_or_compute")?;
        child_neighbors.retain(|neighbor| neighbor != to);
        let child_envs = child_neighbors
            .iter()
            .map(|child| self.get_or_compute(child, from, target, psi, leaves))
            .collect::<std::result::Result<Vec<_>, TreeTNOperationError>>()?;

        let target_tensor = tensor_at_node(target, from, "sum target")?;
        let psi_conj = leaves.conj(tensor_at_node(psi, from, "fit state")?)?;
        let mut tensor_refs = vec![target_tensor, &psi_conj];
        tensor_refs.extend(child_envs.iter());
        let env = contract_fit_tensor_refs(&tensor_refs, leaves)
            .map_err(|e| anyhow::anyhow!("sum target environment contraction failed: {e}"))?;
        self.envs
            .entry(from.clone())
            .or_default()
            .insert(to.clone(), env.clone());
        Ok(env)
    }

    fn prepare(
        &mut self,
        target: &TreeTN<T, V>,
        psi: &TreeTN<T, V>,
        leaves: &dyn LeafOps<T>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        for from in psi.node_names() {
            let neighbors: Vec<_> = psi.site_index_network().neighbors(&from).collect();
            for to in neighbors {
                self.get_or_compute(&from, &to, target, psi, leaves)?;
            }
        }
        Ok(())
    }

    fn invalidate(
        &mut self,
        region: &[V],
        psi: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        for node in region {
            let neighbors = self.sorted_neighbors(psi, node, "SumFitEnvironment::invalidate")?;
            for neighbor in neighbors {
                self.invalidate_recursive(node, &neighbor, psi)?;
            }
        }
        Ok(())
    }

    fn invalidate_recursive(
        &mut self,
        from: &V,
        to: &V,
        psi: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        let removed = self
            .envs
            .get_mut(from)
            .and_then(|to_envs| to_envs.remove(to))
            .is_some();
        if self.envs.get(from).is_some_and(FxHashMap::is_empty) {
            self.envs.remove(from);
        }
        if removed {
            let mut neighbors =
                self.sorted_neighbors(psi, to, "SumFitEnvironment::invalidate_recursive")?;
            neighbors.retain(|neighbor| neighbor != from);
            for neighbor in neighbors {
                self.invalidate_recursive(to, &neighbor, psi)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct FitFactorizeConfig {
    max_bond_dim: Option<usize>,
    svd_policy: Option<SvdTruncationPolicy>,
    qr_rtol: Option<f64>,
    factorize_alg: FactorizeAlg,
    randomized: tensor4all_core::RangeOptions,
}

fn fit_factorize_options(config: FitFactorizeConfig) -> Result<FactorizeOptions> {
    let mut options = match config.factorize_alg {
        FactorizeAlg::RSVD => FactorizeOptions::rsvd(config.max_bond_dim.unwrap_or(0)),
        FactorizeAlg::SVD => FactorizeOptions::svd(),
        FactorizeAlg::QR => FactorizeOptions::qr(),
        FactorizeAlg::LU => FactorizeOptions::lu(),
        FactorizeAlg::CI => FactorizeOptions::ci(),
    }
    .with_canonical(Canonical::Left);
    options.randomized = config.randomized;
    if let Some(max_bond_dim) = config.max_bond_dim {
        options = options.with_max_bond_dim(max_bond_dim);
    }
    if let Some(policy) = config.svd_policy {
        options = options.with_svd_policy(policy);
    }
    if let Some(qr_rtol) = config.qr_rtol {
        options = options.with_qr_rtol(qr_rtol);
    }
    options.validate()?;
    Ok(options)
}

struct FitExecution<'a, T: TensorLike> {
    leaves: &'a dyn LeafOps<T>,
    rng: &'a mut dyn rand::RngCore,
    discarded_norm: Option<&'a mut f64>,
    svd_discarded: Option<&'a mut DiscardedNorm>,
}

fn fit_two_site_update<T, V>(
    mut subtree: TreeTN<T, V>,
    step: &LocalUpdateStep<V>,
    full_treetn: &TreeTN<T, V>,
    local_optimum: T,
    left_bond_indices: &[T::Index],
    config: FitFactorizeConfig,
    execution: FitExecution<'_, T>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let node_u = step
        .nodes
        .first()
        .ok_or_else(|| anyhow::anyhow!("fit two-site update requires a first node"))?;
    let node_v = step
        .nodes
        .get(1)
        .ok_or_else(|| anyhow::anyhow!("fit two-site update requires a second node"))?;
    let site_c_u = full_treetn.site_space(node_u).cloned().ok_or_else(|| {
        anyhow::anyhow!(
            "fit two-site update: site space for node {:?} not found in full TreeTN",
            node_u
        )
    })?;

    let local_indices = local_optimum.external_indices();
    let left_inds_started = fit_profile_enabled().then(Instant::now);
    let mut left_inds: Vec<_> = local_indices
        .iter()
        .filter(|idx| site_c_u.contains(*idx) || left_bond_indices.iter().any(|bond| bond == *idx))
        .cloned()
        .collect();
    // Order the left legs by dimension and prime level, and break a tie by the
    // leg's position in the tensor rather than by its index identity: both the
    // site leg and every bond this split sees are minted inside the call
    // (`IndexLike::sim` for the diagonal output pair, `generate_id` for a bond),
    // so an identity-ordered tie makes the row order the SVD sees -- and hence
    // its rounding -- a property of the objects, not of the inputs (#1138).
    // `sort_by` is stable, so equal keys keep the order `external_indices`
    // gives them.
    left_inds.sort_by(|left, right| {
        left.dim()
            .cmp(&right.dim())
            .then_with(|| left.plev().cmp(&right.plev()))
    });
    if let Some(left_inds_started) = left_inds_started {
        with_fit_profile(|profile| {
            profile.left_inds_time += left_inds_started.elapsed();
        });
    }

    let mut options = fit_factorize_options(config)?;
    let bond_cap = if config.max_bond_dim.is_some() {
        config.max_bond_dim
    } else if config.svd_policy.is_some() || config.qr_rtol.is_some() {
        None
    } else {
        subtree
            .edge_between(node_u, node_v)
            .and_then(|edge| subtree.bond_index(edge))
            .map(|bond| bond.dim())
    };
    if let Some(bond_cap) = bond_cap {
        options = options.with_max_bond_dim(bond_cap);
    }

    let factorize_started = fit_profile_enabled().then(Instant::now);
    // A site-free endpoint leaves one side of the split empty; the shared
    // helper keeps the requested left-canonical form in that case, so the
    // norm ends up on `node_v` together with the canonical center.
    let factorize_result = super::factorize_allowing_empty_side_with(
        &local_optimum,
        &left_inds,
        |tensor, left| {
            let result = if options.alg == FactorizeAlg::RSVD {
                execution
                    .leaves
                    .factorize_with_rng(tensor, left, &options, execution.rng)
            } else {
                execution.leaves.factorize(tensor, left, &options)
            };
            result.map_err(|e| anyhow::anyhow!("factorization failed: {e}"))
        },
        |tensor, index, axis| execution.leaves.stack_new_index(tensor, index, axis),
        |tensor, index, position| execution.leaves.select_position(tensor, index, position),
    )?;
    if let Some(factorize_started) = factorize_started {
        with_fit_profile(|profile| {
            profile.factorize_time += factorize_started.elapsed();
        });
    }

    if let Some(svd_discarded) = execution.svd_discarded {
        *svd_discarded = factorize_result.discarded_norm.ok_or_else(|| {
            anyhow::anyhow!(
                "the SVD of this tensor type reports no discarded norm; fit without a report"
            )
        })?;
    }

    if let Some(discarded_norm) = execution.discarded_norm {
        let reconstructed = contract_fit_tensor_refs(
            &[&factorize_result.left, &factorize_result.right],
            execution.leaves,
        )?;
        let residual = execution
            .leaves
            .axpby(
                &local_optimum,
                AnyScalar::new_real(1.0),
                &reconstructed,
                AnyScalar::new_real(-1.0),
            )
            .map_err(|e| anyhow::anyhow!("fit truncation residual failed: {e}"))?;
        *discarded_norm = execution
            .leaves
            .tensor_norm(&residual)
            .map_err(|e| anyhow::anyhow!("fit truncation norm failed: {e}"))?;
    }

    let edge_uv = subtree.edge_between(node_u, node_v).ok_or_else(|| {
        anyhow::anyhow!(
            "fit two-site update: subtree is missing edge between {:?} and {:?}",
            node_u,
            node_v
        )
    })?;
    let idx_u_sub = subtree
        .node_index(node_u)
        .ok_or_else(|| anyhow::anyhow!("fit two-site update: node {:?} not found", node_u))?;
    let idx_v_sub = subtree
        .node_index(node_v)
        .ok_or_else(|| anyhow::anyhow!("fit two-site update: node {:?} not found", node_v))?;

    let replace_started = fit_profile_enabled().then(Instant::now);
    subtree.replace_edge_bond(edge_uv, factorize_result.bond_index.clone())?;
    subtree
        .replace_tensor_preserving_gauge(idx_u_sub, factorize_result.left)?
        .ok_or_else(|| anyhow::anyhow!("fit two-site update: first node disappeared"))?;
    subtree
        .replace_tensor_preserving_gauge(idx_v_sub, factorize_result.right)?
        .ok_or_else(|| anyhow::anyhow!("fit two-site update: second node disappeared"))?;
    subtree.set_ortho_towards(&factorize_result.bond_index, Some(step.new_center.clone()));
    subtree.set_canonical_region([step.new_center.clone()])?;
    if let Some(replace_started) = replace_started {
        with_fit_profile(|profile| {
            profile.replace_time += replace_started.elapsed();
        });
    }
    Ok(subtree)
}

/// Compute environment for a leaf node (no children in subtree).
fn compute_leaf_environment<T, V>(
    node: &V,
    _towards: &V,
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    tn_c: &TreeTN<T, V>,
    leaves: &dyn LeafOps<T>,
) -> Result<T>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let started = fit_profile_enabled().then(Instant::now);

    // Get tensors
    let tensor_a = tensor_at_node(tn_a, node, "tn_a")?;
    let tensor_b = tensor_at_node(tn_b, node, "tn_b")?;
    let tensor_c = tensor_at_node(tn_c, node, "tn_c")?;

    // A, B, and C must form one connected local environment.
    let c_conj = leaves.conj(tensor_c)?;
    let env = contract_fit_tensor_refs(&[tensor_a, tensor_b, &c_conj], leaves)?;

    if let Some(started) = started {
        with_fit_profile(|profile| {
            profile.env_leaf_time += started.elapsed();
        });
    }

    Ok(env)
}

/// Compute environment for a single node using child environments.
///
/// This computes: child_envs × A[node] × B[node] × conj(C[node])
/// leaving open only the indices connecting to `towards`.
fn compute_single_node_environment<T, V>(
    node: &V,
    towards: &V,
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    tn_c: &TreeTN<T, V>,
    child_envs: &[T],
    leaves: &dyn LeafOps<T>,
) -> Result<T>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let started = fit_profile_enabled().then(Instant::now);

    // Get local tensors
    let tensor_a = tensor_at_node(tn_a, node, "tn_a")?;
    let tensor_b = tensor_at_node(tn_b, node, "tn_b")?;
    let tensor_c = tensor_at_node(tn_c, node, "tn_c")?;

    if child_envs.is_empty() {
        // Leaf node: compute from tensors directly
        return compute_leaf_environment(node, towards, tn_a, tn_b, tn_c, leaves);
    }

    // Non-leaf: all local tensors and child environments must form one
    // connected contraction graph.
    let c_conj = leaves.conj(tensor_c)?;
    let mut tensor_refs: Vec<&T> = vec![tensor_a, tensor_b, &c_conj];
    tensor_refs.extend(child_envs.iter());
    let result = contract_fit_tensor_refs(&tensor_refs, leaves)?;

    if let Some(started) = started {
        with_fit_profile(|profile| {
            profile.env_internal_time += started.elapsed();
        });
    }

    Ok(result)
}

// ============================================================================
// FitUpdater: LocalUpdater implementation for fit algorithm
// ============================================================================

/// Fit updater for variational contraction.
///
/// Implements the `LocalUpdater` trait to perform 2-site updates
/// that optimize `C ≈ A * B`.
#[derive(Debug)]
pub struct FitUpdater<'a, T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// First input TreeTN (with sim'd internal indices)
    pub tn_a: TreeTN<T, V>,
    /// Second input TreeTN (with sim'd internal indices)
    pub tn_b: TreeTN<T, V>,
    /// Environment cache
    pub envs: FitEnvironment<T, V>,
    /// Maximum bond dimension
    pub max_bond_dim: Option<usize>,
    /// Explicit SVD truncation policy
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// QR-specific relative tolerance
    pub qr_rtol: Option<f64>,
    /// Factorization algorithm
    pub factorize_alg: FactorizeAlg,
    pub(crate) randomized: tensor4all_core::RangeOptions,
    rng: rand_chacha::ChaCha8Rng,

    /// Leaf execution strategy for this updater's numeric leaves
    /// (`GlobalLeaves` by default; the caller-owned context route installs
    /// `SessionLeaves` through [`Self::with_leaves`]).
    pub(crate) leaves: Box<dyn LeafOps<T> + 'a>,
    truncation_steps: Option<Vec<LocalTruncationStep<V>>>,
}

impl<'a, T, V> FitUpdater<'a, T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Create a new FitUpdater.
    ///
    /// # Arguments
    /// * `tn_a` - First input TreeTN
    /// * `tn_b` - Second input TreeTN
    /// * `max_bond_dim` - Maximum bond dimension for truncation
    /// * `svd_policy` - Explicit SVD truncation policy; `None` leaves the SVD
    ///   factorization at its default behavior unless a bond cap applies.
    pub(crate) fn with_leaves(mut self, leaves: Box<dyn LeafOps<T> + 'a>) -> Self {
        self.leaves = leaves;
        self
    }

    pub fn new(
        tn_a: TreeTN<T, V>,
        tn_b: TreeTN<T, V>,
        max_bond_dim: Option<usize>,
        svd_policy: Option<SvdTruncationPolicy>,
    ) -> Self {
        Self {
            tn_a: tn_a.sim_internal_inds(),
            tn_b: tn_b.sim_internal_inds(),
            envs: FitEnvironment::new(),
            max_bond_dim,
            svd_policy,
            qr_rtol: None,
            factorize_alg: FactorizeAlg::SVD,
            randomized: tensor4all_core::RangeOptions::default(),
            rng: <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(0),

            leaves: Box::new(GlobalLeaves),
            truncation_steps: None,
        }
    }

    /// Set the factorization algorithm.
    pub fn with_factorize_alg(mut self, alg: FactorizeAlg) -> Self {
        self.factorize_alg = alg;
        self
    }

    /// Set the QR-specific relative tolerance used by fit sweeps.
    pub(crate) fn with_qr_rtol(mut self, qr_rtol: Option<f64>) -> Self {
        self.qr_rtol = qr_rtol;
        self
    }
}

impl<T, V> LocalUpdater<T, V> for FitUpdater<'_, T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn update(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
        full_treetn: &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError> {
        if step.nodes.len() != 2 {
            return Err(anyhow::anyhow!(
                "FitUpdater requires exactly 2 nodes, got {}",
                step.nodes.len()
            )
            .into());
        }

        let node_u = &step.nodes[0];
        let node_v = &step.nodes[1];
        with_fit_profile(|profile| {
            profile.step_count += 1;
        });

        if full_treetn.node_index(node_u).is_none() {
            return Err(anyhow::anyhow!("Node {:?} not found in full TreeTN", node_u).into());
        }
        if full_treetn.node_index(node_v).is_none() {
            return Err(anyhow::anyhow!("Node {:?} not found in full TreeTN", node_v).into());
        }
        if full_treetn.edge_between(node_u, node_v).is_none() {
            return Err(anyhow::anyhow!(
                "FitUpdater update step nodes {:?} and {:?} are not adjacent in full TreeTN",
                node_u,
                node_v
            )
            .into());
        }

        let a_u = tensor_at_node(&self.tn_a, node_u, "tn_a")?;
        let a_v = tensor_at_node(&self.tn_a, node_v, "tn_a")?;
        let b_u = tensor_at_node(&self.tn_b, node_u, "tn_b")?;
        let b_v = tensor_at_node(&self.tn_b, node_v, "tn_b")?;

        let mut env_tensors = Vec::new();
        let u_neighbors = self
            .envs
            .sorted_neighbors(full_treetn, node_u, "FitUpdater::update")?;
        let mut left_bond_indices = Vec::new();
        for neighbor in &u_neighbors {
            if neighbor == node_v {
                continue;
            }
            let edge = full_treetn.edge_between(node_u, neighbor).ok_or_else(|| {
                anyhow::anyhow!(
                    "FitUpdater: missing edge between {:?} and {:?} in full TreeTN",
                    node_u,
                    neighbor
                )
            })?;
            let bond = full_treetn.bond_index(edge).ok_or_else(|| {
                anyhow::anyhow!(
                    "FitUpdater: missing bond index for edge between {:?} and {:?}",
                    node_u,
                    neighbor
                )
            })?;
            left_bond_indices.push(bond.clone());
            env_tensors.push(self.envs.get_or_compute(
                neighbor,
                node_u,
                &self.tn_a,
                &self.tn_b,
                full_treetn,
                self.leaves.as_ref(),
            )?);
        }

        let v_neighbors = self
            .envs
            .sorted_neighbors(full_treetn, node_v, "FitUpdater::update")?;
        for neighbor in &v_neighbors {
            if neighbor != node_u {
                env_tensors.push(self.envs.get_or_compute(
                    neighbor,
                    node_v,
                    &self.tn_a,
                    &self.tn_b,
                    full_treetn,
                    self.leaves.as_ref(),
                )?);
            }
        }

        let contract_started = fit_profile_enabled().then(Instant::now);
        let mut tensor_refs = vec![a_u, b_u, a_v, b_v];
        tensor_refs.extend(env_tensors.iter());
        let local_optimum = contract_fit_tensor_refs(&tensor_refs, self.leaves.as_ref())?;
        if let Some(contract_started) = contract_started {
            with_fit_profile(|profile| {
                profile.two_site_contract_time += contract_started.elapsed();
            });
        }

        let mut svd_discarded = DiscardedNorm::default();
        let record_step = self.truncation_steps.is_some();
        let updated = fit_two_site_update(
            subtree,
            step,
            full_treetn,
            local_optimum,
            &left_bond_indices,
            FitFactorizeConfig {
                max_bond_dim: self.max_bond_dim,
                svd_policy: self.svd_policy,
                qr_rtol: self.qr_rtol,
                factorize_alg: self.factorize_alg,
                randomized: self.randomized,
            },
            FitExecution {
                leaves: self.leaves.as_ref(),
                rng: &mut self.rng,
                discarded_norm: None,
                svd_discarded: record_step.then_some(&mut svd_discarded),
            },
        )?;
        if let Some(steps) = &mut self.truncation_steps {
            steps.push(LocalTruncationStep {
                region: [node_u.clone(), node_v.clone()],
                discarded_norm: svd_discarded,
            });
        }
        Ok(updated)
    }

    fn after_step(
        &mut self,
        step: &LocalUpdateStep<V>,
        full_treetn_after: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        // Invalidate all caches affected by the updated region
        let started = fit_profile_enabled().then(Instant::now);
        self.envs.try_invalidate(&step.nodes, full_treetn_after)?;
        if let Some(started) = started {
            with_fit_profile(|profile| {
                profile.invalidate_time += started.elapsed();
            });
        }
        Ok(())
    }
}

// ============================================================================
// Shared Euler-tour sweep loop
// ============================================================================
fn run_fit_sweeps_with_log_norm<T, V, U>(
    treetn: &mut TreeTN<T, V>,
    plan: &LocalUpdateSweepPlan<V>,
    updater: &mut U,
    nfullsweeps: usize,
    convergence_tol: Option<f64>,
    mut log_norm_fn: impl FnMut(&mut TreeTN<T, V>) -> Result<f64>,
) -> Result<()>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    U: LocalUpdater<T, V>,
{
    use super::localupdate::apply_local_update_sweep;

    for _sweep in 0..nfullsweeps {
        with_fit_profile(|profile| {
            profile.sweep_count += 1;
        });
        let log_norm_before = convergence_tol.map(|_| log_norm_fn(treetn)).transpose()?;
        let sweep_started = fit_profile_enabled().then(Instant::now);
        apply_local_update_sweep(treetn, plan, updater)?;
        if let Some(sweep_started) = sweep_started {
            with_fit_profile(|profile| {
                profile.sweep_time += sweep_started.elapsed();
            });
        }

        if let (Some(log_norm_before), Some(tol)) = (log_norm_before, convergence_tol) {
            let log_norm_after = log_norm_fn(treetn)?;
            let relative_change = (f64::exp(log_norm_after - log_norm_before) - 1.0).abs();
            if relative_change < tol {
                break;
            }
        }
    }
    Ok(())
}

fn finish_fit_profile(entry_point: &str) {
    if let Some(profile) = take_fit_profile() {
        eprintln!("=== {entry_point} Profiling ===");
        eprintln!("zipup init:        {:?}", profile.zipup_init_time);
        eprintln!("canonicalize:      {:?}", profile.canonicalize_time);
        eprintln!("sweeps total:      {:?}", profile.sweep_time);
        eprintln!("steps:             {}", profile.step_count);
        eprintln!("sweeps:            {}", profile.sweep_count);
        eprintln!(
            "env get:           {:?} (requests={}, hits={}, misses={})",
            profile.env_get_time, profile.env_requests, profile.env_hits, profile.env_misses
        );
        eprintln!("env leaf compute:  {:?}", profile.env_leaf_time);
        eprintln!("env node compute:  {:?}", profile.env_internal_time);
        eprintln!("2-site contract:   {:?}", profile.two_site_contract_time);
        eprintln!("left_inds:         {:?}", profile.left_inds_time);
        eprintln!("factorize:         {:?}", profile.factorize_time);
        eprintln!("replace/update:    {:?}", profile.replace_time);
        eprintln!("invalidate:        {:?}", profile.invalidate_time);
    }
    print_and_reset_contract_profile();
    print_and_reset_native_einsum_profile();
}

#[derive(Debug)]
struct SumFitUpdater<'a, T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    targets: Vec<TreeTN<T, V>>,
    envs: Vec<SumFitEnvironment<T, V>>,
    factorize_config: FitFactorizeConfig,
    rng: rand_chacha::ChaCha8Rng,
    truncations: Option<Vec<FitTruncation<V>>>,
    leaves: &'a dyn LeafOps<T>,
}

impl<'a, T, V> SumFitUpdater<'a, T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn new(
        targets: Vec<TreeTN<T, V>>,
        max_bond_dim: Option<usize>,
        svd_policy: Option<SvdTruncationPolicy>,
        qr_rtol: Option<f64>,
        factorize_alg: FactorizeAlg,
        leaves: &'a dyn LeafOps<T>,
    ) -> Self {
        let envs = targets.iter().map(|_| SumFitEnvironment::new()).collect();
        Self {
            rng: <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(0),
            targets,
            envs,
            truncations: None,
            leaves,
            factorize_config: FitFactorizeConfig {
                max_bond_dim,
                svd_policy,
                qr_rtol,
                factorize_alg,
                randomized: tensor4all_core::RangeOptions::default(),
            },
        }
    }

    fn prepare(&mut self, psi: &TreeTN<T, V>) -> std::result::Result<(), TreeTNOperationError> {
        for (target_index, (target, env)) in
            self.targets.iter().zip(self.envs.iter_mut()).enumerate()
        {
            env.prepare(target, psi, self.leaves).map_err(|error| {
                anyhow::anyhow!(
                    "fit_sum: target {target_index} initial environment construction failed: {error}"
                )
            })?;
        }
        Ok(())
    }
}

impl<T, V> LocalUpdater<T, V> for SumFitUpdater<'_, T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn update(
        &mut self,
        subtree: TreeTN<T, V>,
        step: &LocalUpdateStep<V>,
        full_treetn: &TreeTN<T, V>,
    ) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError> {
        if step.nodes.len() != 2 {
            return Err(anyhow::anyhow!(
                "fit_sum updater requires exactly 2 nodes, got {}",
                step.nodes.len()
            )
            .into());
        }
        let node_u = &step.nodes[0];
        let node_v = &step.nodes[1];
        if full_treetn.node_index(node_u).is_none() || full_treetn.node_index(node_v).is_none() {
            return Err(anyhow::anyhow!("fit_sum updater step references a missing node").into());
        }
        if full_treetn.edge_between(node_u, node_v).is_none() {
            return Err(anyhow::anyhow!("fit_sum updater step nodes are not adjacent").into());
        }
        with_fit_profile(|profile| {
            profile.step_count += 1;
        });

        let (u_neighbors, v_neighbors) = match self.envs.first_mut() {
            Some(env) => (
                env.sorted_neighbors(full_treetn, node_u, "fit_sum updater")?,
                env.sorted_neighbors(full_treetn, node_v, "fit_sum updater")?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        let mut left_bond_indices = Vec::new();
        for neighbor in &u_neighbors {
            if neighbor == node_v {
                continue;
            }
            let edge = full_treetn.edge_between(node_u, neighbor).ok_or_else(|| {
                anyhow::anyhow!("fit_sum updater: missing edge to a neighboring node")
            })?;
            let bond = full_treetn
                .bond_index(edge)
                .ok_or_else(|| anyhow::anyhow!("fit_sum updater: missing neighboring bond"))?;
            left_bond_indices.push(bond.clone());
        }

        let mut local_sum: Option<T> = None;
        for (target_index, (target, env)) in
            self.targets.iter().zip(self.envs.iter_mut()).enumerate()
        {
            let target_u = tensor_at_node(target, node_u, "sum target")
                .map_err(|error| anyhow::anyhow!("fit_sum: target {target_index}: {error}"))?;
            let target_v = tensor_at_node(target, node_v, "sum target")
                .map_err(|error| anyhow::anyhow!("fit_sum: target {target_index}: {error}"))?;
            let mut env_tensors = Vec::new();
            for neighbor in &u_neighbors {
                if neighbor != node_v {
                    env_tensors.push(
                        env.get_or_compute(neighbor, node_u, target, full_treetn, self.leaves)
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "fit_sum: target {target_index} environment contraction failed: {error}"
                                )
                            })?,
                    );
                }
            }
            for neighbor in &v_neighbors {
                if neighbor != node_u {
                    env_tensors.push(
                        env.get_or_compute(neighbor, node_v, target, full_treetn, self.leaves)
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "fit_sum: target {target_index} environment contraction failed: {error}"
                                )
                            })?,
                    );
                }
            }

            let contract_started = fit_profile_enabled().then(Instant::now);
            let mut tensor_refs = vec![target_u, target_v];
            tensor_refs.extend(env_tensors.iter());
            let contribution =
                contract_fit_tensor_refs(&tensor_refs, self.leaves).map_err(|error| {
                    anyhow::anyhow!(
                    "fit_sum: target {target_index} local contribution contraction failed: {error}"
                )
                })?;
            if let Some(contract_started) = contract_started {
                with_fit_profile(|profile| {
                    profile.two_site_contract_time += contract_started.elapsed();
                });
            }

            local_sum = Some(match local_sum {
                None => contribution,
                Some(accumulated) => self
                    .leaves
                    .axpby(
                        &accumulated,
                        AnyScalar::new_real(1.0),
                        &contribution,
                        AnyScalar::new_real(1.0),
                    )
                    .map_err(|error| {
                        anyhow::anyhow!(
                            "fit_sum: target {target_index} tensor accumulation failed: {error}"
                        )
                    })?,
            });
        }
        let local_sum =
            local_sum.ok_or_else(|| anyhow::anyhow!("fit_sum: no targets to accumulate"))?;
        let mut discarded_norm = 0.0;
        let updated = fit_two_site_update(
            subtree,
            step,
            full_treetn,
            local_sum,
            &left_bond_indices,
            self.factorize_config,
            FitExecution {
                leaves: self.leaves,
                rng: &mut self.rng,
                discarded_norm: self.truncations.as_ref().map(|_| &mut discarded_norm),
                svd_discarded: None,
            },
        )
        .map_err(|error| anyhow::anyhow!("fit_sum: two-site update failed: {error}"))
        .map_err(TreeTNOperationError::from)?;
        if let Some(truncations) = &mut self.truncations {
            truncations.push(FitTruncation {
                region: [node_u.clone(), node_v.clone()],
                discarded_norm,
            });
        }
        Ok(updated)
    }

    fn after_step(
        &mut self,
        step: &LocalUpdateStep<V>,
        full_treetn_after: &TreeTN<T, V>,
    ) -> std::result::Result<(), TreeTNOperationError> {
        let started = fit_profile_enabled().then(Instant::now);
        for (target_index, env) in self.envs.iter_mut().enumerate() {
            env.invalidate(&step.nodes, full_treetn_after)
                .map_err(|error| {
                    anyhow::anyhow!(
                        "fit_sum: target {target_index} environment invalidation failed: {error}"
                    )
                })?;
        }
        if let Some(started) = started {
            with_fit_profile(|profile| {
                profile.invalidate_time += started.elapsed();
            });
        }
        Ok(())
    }
}

// High-level API: contract_fit
// ============================================================================

/// Options for [`fit_sum`] and `contract_fit`.
///
/// The crate-root [`crate::FitOptions`] alias exposes this type for sum fitting.
/// A zero sweep count is valid and returns the validated initial state for
/// [`fit_sum`]. Invalid dimensions or tolerances are rejected before that
/// short-circuit.
///
/// # Examples
///
/// ```
/// use tensor4all_treetn::FitOptions;
///
/// let options = FitOptions::new(0).with_max_bond_dim(2);
/// assert_eq!(options.nfullsweeps, 0);
/// assert_eq!(options.max_bond_dim, Some(2));
/// ```
#[derive(Debug, Clone)]
pub struct FitContractionOptions {
    /// Number of full sweeps to perform.
    ///
    /// A full sweep visits each edge twice (forward and backward) using an Euler tour.
    /// `0` skips fitting after validation; positive values perform that many sweeps
    /// unless `convergence_tol` stops earlier.
    pub nfullsweeps: usize,
    /// Optional maximum output bond dimension. `None` preserves the existing
    /// bond-space cap when no truncation policy overrides it; `Some(0)` is invalid.
    pub max_bond_dim: Option<usize>,
    /// Explicit SVD truncation policy. Its settings are validated before fitting,
    /// including when `nfullsweeps == 0`.
    pub svd_policy: Option<SvdTruncationPolicy>,
    /// QR-specific relative tolerance. It must be finite and non-negative and
    /// must be accepted by the selected factorization algorithm.
    pub qr_rtol: Option<f64>,
    /// Factorization algorithm used for local two-site updates.
    pub factorize_alg: FactorizeAlg,
    /// RSVD sketch options; deterministic algorithms ignore these.
    pub randomized: tensor4all_core::RangeOptions,
    /// Seed for one continuous convenience RSVD stream across initialization and sweeps.
    pub rsvd_seed: u64,

    /// Tolerance for early termination based on relative change.
    /// If `None`, run exactly `nfullsweeps` sweeps. If `Some(tol)`, `tol` must
    /// be finite and non-negative; fitting stops when the relative change in
    /// the network norm is below `tol`.
    pub convergence_tol: Option<f64>,
    /// Bond cap of the zip-up result the sweeps start from; `None` (default) uses `max_bond_dim`.
    ///
    /// A small cap (for example 8 to 16) makes the start cheap: the zip-up then never forms large bonds. The sweeps
    /// grow the bonds beyond the start only as far as `svd_policy` (or `qr_rtol`) or `max_bond_dim` allows; with
    /// neither set they keep the start's bond dimensions. With few sweeps the cap must be large enough for the
    /// requested accuracy. The cap never exceeds `max_bond_dim`. Only used when the fit builds its
    /// own start ([`contract_fit`], [`contract_fit_in`]); [`contract_fit_from_initial`] and [`fit_sum`] take the
    /// start from the caller.
    pub initial_max_bond_dim: Option<usize>,
    /// Residual check after the sweeps; [`ResidualCheck::Off`] (default) runs none and costs nothing.
    ///
    /// [`ResidualCheck::RandomProbe`] estimates `max |⟨z, C⟩ - ⟨z, target⟩| / |⟨z, target⟩|` over `samples` random
    /// tensor trains `z` of bond dimension `rank` on the output's site indices, where `C` is the fitted network and
    /// `target` is `A B` for a Fit contraction or the sum of the terms for [`fit_sum`]. Neither the product nor the
    /// sum is formed: one sample contracts `z` node by node with the operands, as an environment pass of the sweeps
    /// does with `C`, and with `C` itself, and runs no factorization. An entry that returns a report records the
    /// estimate, `tol` and the verdict there and returns the network either way; an entry that returns a bare
    /// network returns [`TreeTNOperationError::FitResidualCheckFailed`] when the estimate is at or above `tol`.
    /// Nothing is retried.
    ///
    /// Choose `tol` above the error the truncation allows: a fit cut by `max_bond_dim` or `svd_policy` has a
    /// nonzero residual by construction, and a `tol` below it always fails. The estimate is not a bound: one probe
    /// whose overlap `|⟨z, target⟩|` is small inflates it, so a failed check is a reason to look at the result, not
    /// a proof that it is wrong. [`ResidualCheck::Full`] is refused, because it would form the exact target.
    pub residual_check: ResidualCheck,
}

impl Default for FitContractionOptions {
    fn default() -> Self {
        Self {
            nfullsweeps: 1,
            max_bond_dim: None,
            svd_policy: None,
            qr_rtol: None,
            factorize_alg: FactorizeAlg::SVD,
            randomized: tensor4all_core::RangeOptions::default(),
            rsvd_seed: 0,

            convergence_tol: None,
            initial_max_bond_dim: None,
            residual_check: ResidualCheck::Off,
        }
    }
}

impl FitContractionOptions {
    /// Create new options with specified number of full sweeps.
    pub fn new(nfullsweeps: usize) -> Self {
        Self {
            nfullsweeps,
            ..Default::default()
        }
    }

    /// Set maximum bond dimension.
    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Set the SVD truncation policy.
    pub fn with_svd_policy(mut self, policy: SvdTruncationPolicy) -> Self {
        self.svd_policy = Some(policy);
        self
    }

    /// Set the QR-specific relative tolerance.
    pub fn with_qr_rtol(mut self, rtol: f64) -> Self {
        self.qr_rtol = Some(rtol);
        self
    }

    /// Set factorization algorithm.
    pub fn with_factorize_alg(mut self, alg: FactorizeAlg) -> Self {
        self.factorize_alg = alg;
        self
    }

    /// Set convergence tolerance for early termination.
    pub fn with_convergence_tol(mut self, tol: f64) -> Self {
        self.convergence_tol = Some(tol);
        self
    }

    /// Cap the bond dimension of the zip-up start (see [`Self::initial_max_bond_dim`]); `0` is rejected when the
    /// contraction runs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::SvdTruncationPolicy;
    /// use tensor4all_treetn::FitOptions;
    ///
    /// // A cheap start of bond dimension 16; the tolerance lets the sweep grow the bonds up to 512.
    /// let options = FitOptions::new(1)
    ///     .with_svd_policy(SvdTruncationPolicy::new(1e-10))
    ///     .with_max_bond_dim(512)
    ///     .with_initial_max_bond_dim(16);
    /// assert_eq!(options.initial_max_bond_dim, Some(16));
    /// assert_eq!(options.max_bond_dim, Some(512));
    /// ```
    pub fn with_initial_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.initial_max_bond_dim = Some(max_bond_dim);
        self
    }

    /// Check the fitted network after the sweeps (see [`Self::residual_check`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_treetn::{FitOptions, ResidualCheck};
    ///
    /// let options = FitOptions::new(2).with_residual_check(ResidualCheck::random_probe(2, 4, 7, 1.0e-6));
    /// assert!(options.residual_check.is_random_probe());
    /// assert!(!FitOptions::default().residual_check.is_enabled());
    /// ```
    pub fn with_residual_check(mut self, check: ResidualCheck) -> Self {
        self.residual_check = check;
        self
    }

    /// The bond cap of the zip-up start: `initial_max_bond_dim`, never above `max_bond_dim`.
    fn start_max_bond_dim(&self) -> Option<usize> {
        match (self.initial_max_bond_dim, self.max_bond_dim) {
            (Some(start), Some(max)) => Some(start.min(max)),
            (start, max) => start.or(max),
        }
    }
}

pub(super) fn validate_fit_sum_options(options: &FitContractionOptions) -> Result<()> {
    if let Some(tol) = options.convergence_tol {
        if !tol.is_finite() || tol < 0.0 {
            return Err(anyhow::anyhow!(
                "convergence tolerance must be finite and non-negative"
            ));
        }
    }
    if let Some(qr_rtol) = options.qr_rtol {
        if !qr_rtol.is_finite() || qr_rtol < 0.0 {
            return Err(anyhow::anyhow!(
                "QR relative tolerance must be finite and non-negative"
            ));
        }
    }
    fit_factorize_options(FitFactorizeConfig {
        max_bond_dim: options.max_bond_dim,
        svd_policy: options.svd_policy,
        qr_rtol: options.qr_rtol,
        factorize_alg: options.factorize_alg,
        randomized: options.randomized,
    })?;
    validate_fit_residual_check(&options.residual_check)?;
    Ok(())
}

/// Fit a TreeTN to the sum of one or more target TreeTNs.
///
/// The `initial` network supplies the output topology, site-index identities,
/// and starting bond spaces. Each target is reindexed to that site space before
/// the variational sweeps; target bonds remain private to their term.
///
/// # Arguments
/// * `targets` - Non-empty target networks with the same named topology and
///   per-node site dimensions as `initial`.
/// * `initial` - The required initial approximation and output topology.
/// * `center` - The node at which canonicalization and the Euler-tour sweeps
///   start.
/// * `options` - Fit sweep, factorization, truncation, and convergence options.
///   `nfullsweeps == 0` returns an unchanged clone of `initial` after validation.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when validation, site reindexing,
/// environment construction, tensor contraction, accumulation, or
/// factorization fails, and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when `options.residual_check` is a random probe whose
/// estimate reaches its `tol`; [`TreeTNOperationError::InvalidConfiguration`] for a
/// [`ResidualCheck::Full`] or invalid probe parameters, before any tensor work.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{fit_sum, FitOptions, TreeTN};
///
/// let site = DynIndex::new_dyn(2);
/// let make = |values| {
///     TreeTN::<IdxTensor, usize>::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], values).unwrap()],
///         vec![0],
///     )
///     .unwrap()
/// };
/// let targets = [make(vec![1.0, 2.0]), make(vec![3.0, 4.0])];
/// let initial = make(vec![0.0, 0.0]);
/// let fitted = fit_sum(&targets, &initial, &0, FitOptions::new(1)).unwrap();
/// assert_eq!(
///     fitted
///         .to_dense()
///         .unwrap()
///         .to_vec::<f64>()
///         .unwrap(),
///     vec![4.0, 6.0]
/// );
/// ```
pub fn fit_sum<T, V>(
    targets: &[TreeTN<T, V>],
    initial: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let (network, residual_check) = fit_sum_impl(
        targets,
        initial,
        center,
        options,
        None,
        FitRoute::new(
            &GlobalLeaves,
            |psi, center: &V| {
                psi.canonicalize_mut(
                    std::iter::once(center.clone()),
                    crate::options::CanonicalizationOptions::forced(),
                )
            },
            |tn| tn.log_norm().map_err(anyhow::Error::from),
        ),
    )?;
    failed_check(residual_check)?;
    Ok(network)
}

/// Truncation loss at one two-node update of [`fit_sum_with_report`].
///
/// Reports follow sweep order, so a region appears twice per full sweep.
/// The norm includes floating-point reconstruction error and is not the
/// residual against the exact sum or the displacement from the seed.
///
/// # Examples
/// ```
/// use tensor4all_treetn::FitTruncation;
/// let report = FitTruncation { region: [0, 1], discarded_norm: 0.25 };
/// assert_eq!(report.region, [0, 1]);
/// assert_eq!(report.discarded_norm, 0.25);
/// ```
#[derive(Debug, Clone)]
pub struct FitTruncation<V> {
    /// Ordered node pair updated by this local step.
    pub region: [V; 2],
    /// Absolute Frobenius norm of the local optimum minus its retained split.
    /// With canonical surroundings this is the whole-network loss introduced
    /// by this split relative to that untruncated local update.
    pub discarded_norm: f64,
}

/// A fitted sum and its regional truncation losses, unlike [`fit_sum`]'s network alone.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{fit_sum_with_report, FitOptions, TreeTN};
/// let term = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap()], vec![0],
/// ).unwrap();
/// let result = fit_sum_with_report(&[term.clone(), term.clone()], &term, &0, FitOptions::new(1)).unwrap();
/// assert_eq!(result.network.to_dense().unwrap().to_vec::<f64>().unwrap(), vec![2.0, 4.0]);
/// assert!(result.truncations.is_empty()); // No bond to truncate.
/// ```
#[derive(Debug, Clone)]
pub struct FitSumResult<T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    /// Fitted network with the seed's named topology and site-index identities.
    pub network: TreeTN<T, V>,
    /// Local split losses in execution order; empty for zero sweeps or one node.
    pub truncations: Vec<FitTruncation<V>>,
    /// The residual check [`FitOptions::residual_check`](crate::FitOptions::residual_check) asked for: the
    /// estimate, the tolerance and whether it passed; `None` when the check is [`ResidualCheck::Off`]. A failed
    /// check is reported here, never as an error, so the fitted network is kept.
    pub residual_check: Option<FitResidualReport>,
}

/// Fit all `targets` from `initial`, reporting the loss of every local split.
///
/// Arguments and validation are those of [`fit_sum`]. `initial` can come from
/// any seed builder; [`TreeTN::fit_sum_with_pairwise_seed`] constructs a cheap pairwise
/// seed. The same seed, topology insertion order and options give deterministic
/// results and ranks on the same backend; cross-backend bitwise equality is
/// not promised.
///
/// If `e_j` are the reported norms, exact-arithmetic least-squares projection
/// with canonical surroundings gives `||sum - output|| <= ||sum - initial|| +
/// sum_j e_j`. The unknown seed residual is essential: the reports alone do
/// not certify accuracy against the exact sum or bound the change from the
/// seed. Roundoff also contributes to the measured local residuals.
///
/// Reporting reconstructs each local two-site tensor once, adding a local
/// contraction, subtraction and norm, plus `O(local two-site tensor size)` workspace and
/// `O(sweeps * edges)` small records. It never materializes the whole sum.
///
/// # Returns
/// The fitted network and reports in sweep order. Zero sweeps return the
/// validated seed unchanged with no reports.
///
/// # Errors
/// Returns [`TreeTNOperationError`] for the validation and numerical failures
/// of [`fit_sum`], or if a local residual contraction or norm fails. A failed
/// residual check is not an error here: it is reported in
/// [`FitSumResult::residual_check`] with the network.
///
/// # Examples
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{fit_sum_with_report, FitOptions, TreeTN};
/// let term = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0, 2.0]).unwrap()], vec![0],
/// ).unwrap();
/// let result = fit_sum_with_report(&[term.clone()], &term, &0, FitOptions::new(0)).unwrap();
/// assert_eq!(result.network.to_dense().unwrap().to_vec::<f64>().unwrap(), vec![1.0, 2.0]);
/// assert!(result.truncations.is_empty());
/// ```
pub fn fit_sum_with_report<T, V>(
    targets: &[TreeTN<T, V>],
    initial: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
) -> std::result::Result<FitSumResult<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let mut truncations = Vec::new();
    let (network, residual_check) = fit_sum_impl(
        targets,
        initial,
        center,
        options,
        Some(&mut truncations),
        FitRoute::new(
            &GlobalLeaves,
            |psi, center: &V| {
                psi.canonicalize_mut(
                    std::iter::once(center.clone()),
                    crate::options::CanonicalizationOptions::forced(),
                )
            },
            |tn| tn.log_norm().map_err(anyhow::Error::from),
        ),
    )?;
    Ok(FitSumResult {
        network,
        truncations,
        residual_check,
    })
}

/// Fit all `targets` from `initial` on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session), reporting the
/// loss of every local split.
///
/// Identical to [`fit_sum_with_report`] except that canonicalization,
/// environment contractions, tensor accumulation, local factorizations,
/// residual norms, and convergence log-norm checks all run on `session`
/// instead of entering the process-global execution backend.
///
/// # Arguments
///
/// * `targets` - Non-empty target networks with the same named topology and
///   per-node site dimensions as `initial`.
/// * `initial` - The required initial approximation and output topology.
/// * `center` - The node at which canonicalization and the Euler-tour sweeps
///   start.
/// * `options` - Fit sweep, factorization, truncation, and convergence options.
/// * `session` - Caller-owned explicit execution session.
///
/// # Returns
///
/// The fitted network and local truncation reports in sweep order.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] under the same validation and numerical
/// failure conditions as [`fit_sum_with_report`], or when a session operation
/// fails.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
/// use tensor4all_treetn::{fit_sum_with_report_on_session, FitOptions, TreeTN};
///
/// let term = TreeTN::<IdxTensor, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![DynIndex::new_dyn(2)], vec![1.0_f64, 2.0])?],
///     vec![0],
/// )?;
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let result = fit_sum_with_report_on_session(
///     &[term.clone(), term.clone()],
///     &term,
///     &0,
///     FitOptions::new(1),
///     &mut session,
/// )?;
/// assert_eq!(result.network.to_dense()?.to_vec::<f64>()?, vec![2.0, 4.0]);
/// assert!(result.truncations.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fit_sum_with_report_on_session<V>(
    targets: &[TreeTN<IdxTensor, V>],
    initial: &TreeTN<IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<FitSumResult<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let session_cell = std::cell::RefCell::new(session);
    let leaves = super::contraction::SharedSessionLeaves::new(&session_cell);
    let mut truncations = Vec::new();
    let (network, residual_check) = fit_sum_impl(
        targets,
        initial,
        center,
        options,
        Some(&mut truncations),
        FitRoute::new(
            &leaves,
            |psi, center: &V| {
                psi.canonicalize_mut_on_session(
                    std::iter::once(center.clone()),
                    crate::options::CanonicalizationOptions::forced(),
                    &mut session_cell.borrow_mut(),
                )
            },
            |tn| {
                tn.log_norm_on_session(&mut session_cell.borrow_mut())
                    .map_err(anyhow::Error::from)
            },
        ),
    )?;
    Ok(FitSumResult {
        network,
        truncations,
        residual_check,
    })
}

/// The execution-route pieces of [`fit_sum_impl`]: the process-global route and the
/// explicit-session route differ only in these three.
struct FitRoute<'a, T, CanonFn, LogNormFn>
where
    T: TensorLike,
{
    /// Per-leaf contraction/factorization strategy.
    leaves: &'a dyn LeafOps<T>,
    /// Canonicalizes the seed towards the center node.
    canonicalize: CanonFn,
    /// Log-norm used by the sweep convergence check.
    log_norm: LogNormFn,
}

impl<'a, T, CanonFn, LogNormFn> FitRoute<'a, T, CanonFn, LogNormFn>
where
    T: TensorLike,
{
    /// Bundle the leaves strategy with the canonicalization and log-norm callbacks of one route.
    fn new<V>(leaves: &'a dyn LeafOps<T>, canonicalize: CanonFn, log_norm: LogNormFn) -> Self
    where
        V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
        CanonFn: FnOnce(&mut TreeTN<T, V>, &V) -> std::result::Result<(), TreeTNOperationError>,
        LogNormFn: FnMut(&mut TreeTN<T, V>) -> Result<f64>,
    {
        Self {
            leaves,
            canonicalize,
            log_norm,
        }
    }
}

fn fit_sum_impl<T, V, CanonFn, LogNormFn>(
    targets: &[TreeTN<T, V>],
    initial: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    truncations: Option<&mut Vec<FitTruncation<V>>>,
    route: FitRoute<'_, T, CanonFn, LogNormFn>,
) -> std::result::Result<(TreeTN<T, V>, Option<FitResidualReport>), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    CanonFn: FnOnce(&mut TreeTN<T, V>, &V) -> std::result::Result<(), TreeTNOperationError>,
    LogNormFn: FnMut(&mut TreeTN<T, V>) -> Result<f64>,
{
    let leaves = route.leaves;
    if fit_profile_enabled() {
        fit_profile_reset();
    }
    reset_contract_profile();
    reset_native_einsum_profile();

    validate_fit_sum_options(&options).context("fit_sum: invalid options")?;
    if targets.is_empty() {
        return Err(anyhow::anyhow!("fit_sum: targets must not be empty").into());
    }
    if initial.node_count() == 0 {
        return Err(anyhow::anyhow!("fit_sum: initial TreeTN must not be empty").into());
    }
    initial
        .verify_internal_consistency()
        .context("fit_sum: initial TreeTN validation failed")?;
    if initial.node_index(center).is_none() {
        return Err(anyhow::anyhow!("fit_sum: center node is not in initial TreeTN").into());
    }

    let mut aligned_targets = Vec::with_capacity(targets.len());
    for (target_index, target) in targets.iter().enumerate() {
        if target.node_count() == 0 {
            return Err(
                anyhow::anyhow!("fit_sum: target {target_index} TreeTN must not be empty").into(),
            );
        }
        target
            .verify_internal_consistency()
            .with_context(|| format!("fit_sum: target {target_index} TreeTN validation failed"))?;
        if !target.same_topology(initial) {
            return Err(anyhow::anyhow!(
                "fit_sum: target {target_index} has an incompatible named topology"
            )
            .into());
        }
        let aligned = target.reindex_site_space_like(initial).with_context(|| {
            format!("fit_sum: target {target_index} site-space validation failed")
        })?;
        aligned_targets.push(aligned.sim_internal_inds());
    }

    let network = if options.nfullsweeps == 0 {
        finish_fit_profile("fit_sum");
        initial.clone()
    } else if initial.node_count() == 1 {
        let node = initial.node_names().into_iter().next().ok_or_else(|| {
            anyhow::anyhow!("fit_sum: initial node disappeared during validation")
        })?;
        let mut local_sum: Option<T> = None;
        for (target_index, target) in aligned_targets.iter().enumerate() {
            let tensor = tensor_at_node(target, &node, "sum target")
                .with_context(|| format!("fit_sum: target {target_index} tensor lookup failed"))?;
            local_sum = Some(match local_sum {
                None => tensor.clone(),
                Some(accumulated) => leaves
                    .axpby(
                        &accumulated,
                        AnyScalar::new_real(1.0),
                        tensor,
                        AnyScalar::new_real(1.0),
                    )
                    .with_context(|| {
                        format!("fit_sum: target {target_index} tensor accumulation failed")
                    })?,
            });
        }
        let local_sum = local_sum.ok_or_else(|| anyhow::anyhow!("fit_sum: no targets to sum"))?;
        let node_index = initial
            .node_index(&node)
            .ok_or_else(|| anyhow::anyhow!("fit_sum: initial node lookup failed"))?;
        let mut result = initial.clone();
        result
            .replace_tensor(node_index, local_sum)
            .context("fit_sum: failed to replace one-node result tensor")?
            .ok_or_else(|| anyhow::anyhow!("fit_sum: one-node result disappeared"))?;
        finish_fit_profile("fit_sum");
        result
    } else {
        fit_aligned_sum(
            aligned_targets,
            initial,
            center,
            &options,
            truncations,
            route,
        )?
    };
    // The sweeps took the aligned terms; the check aligns them again, one at a time.
    let target = FitTarget::Sum(targets);
    let report = check_fit(&network, target, &options.residual_check, leaves)?;
    Ok((network, report))
}

/// The sweeps of [`fit_sum_impl`] over `aligned_targets` from `initial`, for a network of two or more nodes.
fn fit_aligned_sum<T, V, CanonFn, LogNormFn>(
    aligned_targets: Vec<TreeTN<T, V>>,
    initial: &TreeTN<T, V>,
    center: &V,
    options: &FitContractionOptions,
    truncations: Option<&mut Vec<FitTruncation<V>>>,
    route: FitRoute<'_, T, CanonFn, LogNormFn>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    CanonFn: FnOnce(&mut TreeTN<T, V>, &V) -> std::result::Result<(), TreeTNOperationError>,
    LogNormFn: FnMut(&mut TreeTN<T, V>) -> Result<f64>,
{
    let FitRoute {
        leaves,
        canonicalize: canonicalize_fn,
        log_norm: log_norm_fn,
    } = route;
    let canonicalize_started = fit_profile_enabled().then(Instant::now);
    let mut psi = initial.clone();
    canonicalize_fn(&mut psi, center).context("fit_sum: failed to canonicalize initial TreeTN")?;
    if let Some(canonicalize_started) = canonicalize_started {
        with_fit_profile(|profile| {
            profile.canonicalize_time += canonicalize_started.elapsed();
        });
    }

    let mut updater = SumFitUpdater::new(
        aligned_targets,
        options.max_bond_dim,
        options.svd_policy,
        options.qr_rtol,
        options.factorize_alg,
        leaves,
    );
    updater.factorize_config.randomized = options.randomized;
    updater.rng = <rand_chacha::ChaCha8Rng as rand::SeedableRng>::seed_from_u64(options.rsvd_seed);
    updater.truncations = truncations.as_ref().map(|_| Vec::new());
    updater
        .prepare(&psi)
        .context("fit_sum: failed to build initial target environments")?;
    let plan = LocalUpdateSweepPlan::from_treetn(&psi, center, 2)
        .ok_or_else(|| anyhow::anyhow!("fit_sum: failed to create two-site sweep plan"))?;
    run_fit_sweeps_with_log_norm(
        &mut psi,
        &plan,
        &mut updater,
        options.nfullsweeps,
        options.convergence_tol,
        log_norm_fn,
    )?;
    finish_fit_profile("fit_sum");
    if let (Some(output), Some(reports)) = (truncations, updater.truncations) {
        *output = reports;
    }
    Ok(psi)
}

/// Contract two TreeTNs using the fit (variational) algorithm.
///
/// This algorithm minimizes `||A*B - C||²` iteratively by optimizing
/// each local tensor of C while keeping others fixed.
///
/// # Arguments
/// * `tn_a` - First TreeTN
/// * `tn_b` - Second TreeTN
/// * `center` - Node to use as canonical center
/// * `options` - Fit algorithm options
///
/// # Returns
/// A new TreeTN representing the contracted result.
/// # Errors
///
/// Returns [`TreeTNOperationError`] when the two inputs have different topologies, when the
/// initial zip-up contraction fails, when a canonical center cannot be set, or
/// when creating the sweep plan or running the variational sweeps fails, and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when `options.residual_check` is a random probe whose
/// estimate reaches its `tol`; [`TreeTNOperationError::InvalidConfiguration`] for a
/// [`ResidualCheck::Full`] or invalid probe parameters, before any tensor work.
///
pub fn contract_fit<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if options.factorize_alg == FactorizeAlg::RSVD {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        let leaves = super::contraction::randomized::leaves(
            Box::new(GlobalLeaves),
            options.randomized,
            &mut rng,
        );
        validate_fit_sum_options(&options)?;
        return contract_fit_with_leaves(tn_a, tn_b, center, options, leaves);
    }
    contract_fit_with_leaves(tn_a, tn_b, center, options, Box::new(GlobalLeaves))
}

fn require_svd_for_fit_report(
    options: &FitContractionOptions,
) -> std::result::Result<(), TreeTNOperationError> {
    if options.factorize_alg != FactorizeAlg::SVD {
        return Err(TreeTNOperationError::invalid_configuration(
            anyhow::anyhow!(
                "fit contraction report requires FactorizeAlg::SVD; fit without a report for {:?}",
                options.factorize_alg
            ),
        ));
    }
    Ok(())
}

/// Contract two TreeTNs with [`contract_fit`] and record each two-site SVD loss.
///
/// Runs the exact same zip-up initialization and variational sweeps as
/// [`contract_fit`] and returns the same network alongside a
/// [`FitContractionReport`]. See [`FitContractionReport::error_lower_bound`]
/// for why the last step's discarded norm is a lower bound (and never an upper
/// bound) on the Frobenius error.
///
/// # Arguments
///
/// * `tn_a` - First input TreeTN.
/// * `tn_b` - Second input TreeTN (same topology).
/// * `center` - Center node name.
/// * `options` - Fit contraction options; `factorize_alg` must be
///   [`FactorizeAlg::SVD`].
///
/// # Returns
///
/// The fitted TreeTN and its [`FitContractionReport`].
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] under the same conditions as
/// [`contract_fit`], when `options.factorize_alg != FactorizeAlg::SVD`, or if a
/// local SVD omits its discarded norm.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{contract_fit_with_report, FitOptions, TreeTN};
///
/// let s = DynIndex::new_dyn(2);
/// let a = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![s.clone()], vec![1.0_f64, 2.0])?],
///     vec![0usize],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(vec![s], vec![3.0_f64, 4.0])?],
///     vec![0usize],
/// )?;
/// let (product, report) = contract_fit_with_report(&a, &b, &0, FitOptions::new(1))?;
/// assert_eq!(product.to_dense()?.to_vec::<f64>()?, vec![11.0]);
/// assert_eq!(report.error_lower_bound(), None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_fit_with_report<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
) -> std::result::Result<(TreeTN<T, V>, FitContractionReport<V>), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    require_svd_for_fit_report(&options)?;
    let mut report = FitContractionReport::new();
    let network = contract_fit_with_leaves_and_report(
        tn_a,
        tn_b,
        center,
        options,
        Box::new(GlobalLeaves),
        Some(&mut report),
    )?;
    Ok((network, report))
}

/// Fit contraction whose numerical work runs in a caller-owned execution
/// context (issue #859 F7).
///
/// The same algorithm, arguments and validation as [`contract`](crate::contraction::contract); what
/// differs is the resource the initial zip-up, the environment contractions
/// and the per-sweep factorizations run in. They go through the
/// context-scoped core entries (`contract_pair_on_session`, `factorize_in`)
/// instead of the process-global route. Inputs must be host-only or belong to
/// the supplied context (`TreeTN::validate_context`); `LU`/`CI` factorization
/// algorithms and the `factorize_auto` Gram shortcut have no context-scoped
/// twin, so the context route factorizes directly with the same options and
/// agrees with the plain route to tight tolerance.
///
/// # Refusal contract
///
/// The caller-owned route refuses, with a typed factorization error, shapes
/// the plain route happens to factorize: in particular an operand site index
/// that is the *prime* of the other operand's index (same id, different prime
/// level) leaves an unpaired primed site whose context-scoped factorization is
/// refused rather than conflated with its unprimed twin. Refusing is the
/// explicit contract here; the divergence is recorded in
/// `docs/worklogs/2026-10-12-f7-treetn-fit-context.md`.
///
/// # Arguments
/// * `tn_a` - First input TreeTN
/// * `tn_b` - Second input TreeTN
/// * `center` - Center node name
/// * `options` - Fit contraction options
/// * `context` - The caller-owned execution context the numerics run in
///
/// # Returns
/// The contracted TreeTN.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when the topology or options are invalid,
/// when an operand does not validate against `context`, when the
/// context-scoped factorization refuses an operand (see the refusal contract
/// above), or when the caller-owned context refuses a contraction or
/// factorization, and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when `options.residual_check` is a random probe whose
/// estimate reaches its `tol`; [`TreeTNOperationError::InvalidConfiguration`] for a
/// [`ResidualCheck::Full`] or invalid probe parameters, before any tensor work.
pub fn contract_fit_in<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    context: &tensor4all_tensorbackend::ExecutionContext,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    <tensor4all_core::DynIndex as IndexLike>::Id:
        Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
{
    if options.factorize_alg == FactorizeAlg::RSVD {
        super::contraction::randomized::validate_untracked_context_inputs(tn_a, tn_b)?;
    }
    tn_a.validate_context(context)?;
    tn_b.validate_context(context)?;
    if options.factorize_alg == FactorizeAlg::RSVD {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        let leaves = super::contraction::randomized::leaves(
            Box::new(SessionLeaves(context.clone())),
            options.randomized,
            &mut rng,
        );
        validate_fit_sum_options(&options)?;
        return contract_fit_with_leaves(tn_a, tn_b, center, options, leaves);
    }
    contract_fit_with_leaves(
        tn_a,
        tn_b,
        center,
        options,
        Box::new(SessionLeaves(context.clone())),
    )
}

pub(super) fn contract_fit_on_session<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    contract_fit_on_session_with_identity_nodes(
        tn_a,
        tn_b,
        center,
        options,
        &IdentityNodes::new(),
        session,
    )
}

pub(super) fn contract_fit_on_session_with_identity_nodes<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let session_cell = std::cell::RefCell::new(session);
    let shared = super::contraction::SharedSessionLeaves::new(&session_cell);
    contract_fit_on_session_with_leaves(
        tn_a,
        tn_b,
        center,
        options,
        identity_nodes,
        Box::new(shared),
        &shared,
        &session_cell,
    )
}

/// Fit `tn_a` times `tn_b` on `session` and contract `<C | A B>` for the
/// fitted network `C`.
///
/// The overlap is contracted from the three networks without forming `A B`:
/// one environment per node, rooted at the smallest node name and folded in a
/// fixed post order, so the result is deterministic. Its cost is about one fit
/// sweep.
pub(super) fn contract_fit_on_session_with_identity_nodes_and_overlap<V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<(TreeTN<tensor4all_core::IdxTensor, V>, AnyScalar), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let session_cell = std::cell::RefCell::new(session);
    let shared = super::contraction::SharedSessionLeaves::new(&session_cell);
    let fitted = contract_fit_on_session_with_leaves(
        tn_a,
        tn_b,
        center,
        options,
        identity_nodes,
        Box::new(shared),
        &shared,
        &session_cell,
    )?;
    let overlap = contract_fit_target_overlap(tn_a, tn_b, &fitted, &shared)
        .map_err(TreeTNOperationError::from)?;
    Ok((fitted, overlap))
}

/// Contract `<C | A B>` exactly from the three networks, without forming `A B`.
fn contract_fit_target_overlap<V>(
    tn_a: &TreeTN<IdxTensor, V>,
    tn_b: &TreeTN<IdxTensor, V>,
    tn_c: &TreeTN<IdxTensor, V>,
    leaves: &dyn LeafOps<IdxTensor>,
) -> Result<AnyScalar>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    residual_check::overlap(tn_c, &[tn_a, tn_b], leaves).context("fit target overlap")
}

#[allow(clippy::too_many_arguments)] // The identity-node set scopes the partial-operator path.
pub(super) fn contract_fit_on_session_with_leaves<'a, 'b, 'session, V>(
    tn_a: &TreeTN<tensor4all_core::IdxTensor, V>,
    tn_b: &TreeTN<tensor4all_core::IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    identity_nodes: &IdentityNodes<tensor4all_core::DynIndex, V>,
    leaves: Box<dyn LeafOps<tensor4all_core::IdxTensor> + 'a>,
    center_ops: &dyn super::contraction::ZipupCenterOps<tensor4all_core::IdxTensor, V>,
    session_cell: &'a std::cell::RefCell<
        &'b mut tensor4all_tensorbackend::explicit::Session<'session>,
    >,
) -> std::result::Result<TreeTN<tensor4all_core::IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    use crate::CanonicalForm;
    let profile_enabled = fit_profile_enabled();
    if profile_enabled {
        fit_profile_reset();
    }
    reset_contract_profile();
    reset_native_einsum_profile();

    validate_fit_residual_check(&options.residual_check)?;
    if !tn_a.same_topology(tn_b) {
        return Err(
            anyhow::anyhow!("TreeTNs must have the same topology for fit contraction").into(),
        );
    }

    if options.initial_max_bond_dim == Some(0) {
        return Err(anyhow::anyhow!("fit: initial_max_bond_dim must be at least 1").into());
    }

    let zipup_started = profile_enabled.then(Instant::now);
    let tn_c = tn_a.contract_zipup_impl_with_center_ops(
        tn_b,
        center,
        CanonicalForm::Unitary,
        options.svd_policy,
        options.start_max_bond_dim(),
        super::contraction::ContractionTopology::PreserveInputTopology,
        identity_nodes,
        leaves.as_ref(),
        center_ops,
    )?;
    if let Some(zipup_started) = zipup_started {
        with_fit_profile(|profile| {
            profile.zipup_init_time += zipup_started.elapsed();
        });
    }

    run_fit_from_state(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        leaves,
        |tn| session_log_norm(tn, session_cell),
        None,
    )
}

/// The convergence norm of the session routes, evaluated on the caller's session.
fn session_log_norm<V>(
    tn: &mut TreeTN<IdxTensor, V>,
    session_cell: &std::cell::RefCell<&mut tensor4all_tensorbackend::explicit::Session<'_>>,
) -> Result<f64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    tn.log_norm_on_session(&mut session_cell.borrow_mut())
        .map_err(anyhow::Error::from)
}

/// Bring a start to unitary canonical form at `center` on the global route.
fn global_canonicalize<T, V>(
    tn: &mut TreeTN<T, V>,
    center: &V,
) -> std::result::Result<(), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    tn.canonicalize_mut(
        std::iter::once(center.clone()),
        crate::options::CanonicalizationOptions::forced(),
    )
}

/// The convergence norm of the global routes.
fn global_log_norm<T, V>(tn: &mut TreeTN<T, V>) -> Result<f64>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    tn.log_norm().map_err(anyhow::Error::from)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn contract_fit_with_leaves<'a, T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    leaves: Box<dyn LeafOps<T> + 'a>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    contract_fit_with_leaves_and_report(tn_a, tn_b, center, options, leaves, None)
}

#[allow(clippy::too_many_arguments)]
fn contract_fit_with_leaves_and_report<'a, T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    leaves: Box<dyn LeafOps<T> + 'a>,
    report: Option<&mut FitContractionReport<V>>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    use crate::CanonicalForm;
    let profile_enabled = fit_profile_enabled();
    if profile_enabled {
        fit_profile_reset();
    }
    reset_contract_profile();
    reset_native_einsum_profile();

    validate_fit_residual_check(&options.residual_check)?;
    // Validate topologies match
    if !tn_a.same_topology(tn_b) {
        return Err(
            anyhow::anyhow!("TreeTNs must have the same topology for fit contraction").into(),
        );
    }

    if options.initial_max_bond_dim == Some(0) {
        return Err(anyhow::anyhow!("fit: initial_max_bond_dim must be at least 1").into());
    }

    // Initialize C using the SVD-based zipup contraction while preserving
    // the input topology required by variational sweeps.
    let zipup_started = profile_enabled.then(Instant::now);
    let tn_c = tn_a.contract_zipup_preserving_topology_with_leaves(
        tn_b,
        center,
        CanonicalForm::Unitary,
        options.svd_policy,
        options.start_max_bond_dim(),
        leaves.as_ref(),
    )?;
    if let Some(zipup_started) = zipup_started {
        with_fit_profile(|profile| {
            profile.zipup_init_time += zipup_started.elapsed();
        });
    }

    // The zip-up initializer already returns a network centered at `center`.
    run_fit_from_state(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        leaves,
        global_log_norm,
        report,
    )
}

/// Contract two TreeTNs from a caller-supplied initial state, with the contraction leaves owned here.
///
/// The same sweep engine as [`contract_fit_with_leaves`]; what differs is that `C₀` is supplied rather than built
/// from the zip-up contraction. That is what lets a caller start from a small-rank network instead of the exact
/// product bond - see [`contract_fit_from_initial`] and [`low_rank_initializer_tree_tn`]. `canonicalize_fn` brings
/// the start to unitary canonical form at `center` and `log_norm_fn` evaluates the convergence norm, both on the
/// route the caller runs on.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_fit_from_initial_with_leaves<'a, T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    tn_c: TreeTN<T, V>,
    leaves: Box<dyn LeafOps<T> + 'a>,
    canonicalize_fn: impl FnOnce(&mut TreeTN<T, V>, &V) -> std::result::Result<(), TreeTNOperationError>,
    log_norm_fn: impl FnMut(&mut TreeTN<T, V>) -> Result<f64>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    contract_fit_from_initial_with_leaves_and_report(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        leaves,
        canonicalize_fn,
        log_norm_fn,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn contract_fit_from_initial_with_leaves_and_report<'a, T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    mut tn_c: TreeTN<T, V>,
    leaves: Box<dyn LeafOps<T> + 'a>,
    canonicalize_fn: impl FnOnce(&mut TreeTN<T, V>, &V) -> std::result::Result<(), TreeTNOperationError>,
    log_norm_fn: impl FnMut(&mut TreeTN<T, V>) -> Result<f64>,
    report: Option<&mut FitContractionReport<V>>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if fit_profile_enabled() {
        fit_profile_reset();
    }
    reset_contract_profile();
    reset_native_einsum_profile();

    validate_fit_residual_check(&options.residual_check)?;
    ensure_fit_initial_state(tn_a, tn_b, &tn_c)?;
    // The sweeps start from a single unitary canonical center at `center`, as the zip-up start already is; the
    // convergence norm would otherwise canonicalize the start towards another node. Zero sweeps keep it as given.
    if options.nfullsweeps > 0 {
        canonicalize_fn(&mut tn_c, center)
            .context("contract_fit_from_initial: failed to canonicalize the initial TreeTN")?;
    }
    run_fit_from_state(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        leaves,
        log_norm_fn,
        report,
    )
}

/// Refuse a starting state the sweeps cannot fit to `A B`.
///
/// The three networks must share one topology, and every node of the start must carry exactly the output site
/// indices of the contraction there: the site indices of `A` and of `B` at that node that the other operand does
/// not also carry (full index equality, the rule [`low_rank_initializer_tree_tn`] builds with).
fn ensure_fit_initial_state<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    tn_c: &TreeTN<T, V>,
) -> Result<()>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if !tn_a.same_topology(tn_b) {
        anyhow::bail!("TreeTNs must have the same topology for fit contraction");
    }
    if !tn_a.same_topology(tn_c) {
        anyhow::bail!("fit initial TreeTN must have the same topology as the input TreeTNs");
    }
    let no_sites = Default::default();
    for node in tn_c.site_index_network().node_names() {
        let a_sites = tn_a
            .site_index_network()
            .site_space(node)
            .unwrap_or(&no_sites);
        let b_sites = tn_b
            .site_index_network()
            .site_space(node)
            .unwrap_or(&no_sites);
        let c_sites = tn_c
            .site_index_network()
            .site_space(node)
            .unwrap_or(&no_sites);
        let output_sites: FxHashSet<&T::Index> = a_sites.symmetric_difference(b_sites).collect();
        let start_sites: FxHashSet<&T::Index> = c_sites.iter().collect();
        if output_sites != start_sites {
            anyhow::bail!(
                "fit initial TreeTN must carry the contraction's output site indices; node {node:?} differs"
            );
        }
    }
    Ok(())
}

/// Run the variational sweeps on an already-initialized `C₀`.
///
/// One sweep engine for every entry: the initialization and the route of the convergence norm (`log_norm_fn`) are
/// the only differences between them, so the sweeps, the zero-sweep shortcut, the convergence handling and the
/// profile bookkeeping stay in one place.
#[allow(clippy::too_many_arguments)]
fn run_fit_from_state<'a, T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    mut tn_c: TreeTN<T, V>,
    leaves: Box<dyn LeafOps<T> + 'a>,
    log_norm_fn: impl FnMut(&mut TreeTN<T, V>) -> Result<f64>,
    report: Option<&mut FitContractionReport<V>>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    // Zero sweeps means "use the initial state as-is": return before touching the canonical center so a
    // caller-supplied seed keeps its real gauge metadata instead of being relabeled without moving its gauge.
    // Positive sweep counts are honored even when no truncation override is provided, so callers can explicitly
    // exercise the variational update path.
    if options.nfullsweeps == 0 {
        if tn_c.node_index(center).is_none() {
            return Err(TreeTNOperationError::invalid_graph(anyhow::anyhow!(
                "fit: center node {:?} does not exist in the graph",
                center
            )));
        }
        finish_fit_profile("contract_fit");
        let target = FitTarget::Product { a: tn_a, b: tn_b };
        enforce_fit_check(&tn_c, target, &options.residual_check, leaves.as_ref())?;
        return Ok(tn_c);
    }

    // The sweep machinery requires the network to carry a single canonical center at the requested node.
    tn_c.set_canonical_region([center.clone()])?;

    // Create FitUpdater (environments are computed lazily)
    let mut updater = FitUpdater::new(
        tn_a.clone(),
        tn_b.clone(),
        options.max_bond_dim,
        options.svd_policy,
    )
    .with_leaves(leaves)
    .with_qr_rtol(options.qr_rtol)
    .with_factorize_alg(options.factorize_alg);

    updater.randomized = options.randomized;
    if report.is_some() {
        updater.truncation_steps = Some(Vec::new());
    }
    // Create sweep plan
    let plan = LocalUpdateSweepPlan::from_treetn(&tn_c, center, 2)
        .ok_or_else(|| anyhow::anyhow!("Failed to create sweep plan"))?;

    run_fit_sweeps_with_log_norm(
        &mut tn_c,
        &plan,
        &mut updater,
        options.nfullsweeps,
        options.convergence_tol,
        log_norm_fn,
    )?;
    if let (Some(report), Some(steps)) = (report, updater.truncation_steps) {
        report.steps = steps;
    }
    finish_fit_profile("contract_fit");

    let target = FitTarget::Product { a: tn_a, b: tn_b };
    enforce_fit_check(
        &tn_c,
        target,
        &options.residual_check,
        updater.leaves.as_ref(),
    )?;
    Ok(tn_c)
}

/// Contract two TreeTNs using the fit (variational) algorithm, starting from a caller-supplied `C₀`.
///
/// [`contract_fit`] builds its starting state with the SVD-based zip-up contraction, which materializes the full
/// product bond (up to `χ_A·χ_B` per edge) when no truncation policy is supplied. A caller that does not want
/// that can build a small-rank starting state with [`low_rank_initializer_tree_tn`] - or any other network with
/// the input topology - and pass it here. Before the sweeps, `tn_c` is brought to unitary canonical form at
/// `center`, a change of gauge that leaves the network it represents unchanged.
///
/// # Arguments
/// * `tn_a` - First input TreeTN
/// * `tn_b` - Second input TreeTN
/// * `center` - Node to use as canonical center
/// * `options` - Fit algorithm options
/// * `tn_c` - The starting state; it must have the same topology as the inputs and carry, on every node, exactly
///   the output site indices of the contraction there (the site indices of `tn_a` and `tn_b` at that node that the
///   other operand does not carry). It is used as-is when `options.nfullsweeps` is zero
///
/// # Returns
/// A new TreeTN representing the contracted result.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `tn_a`, `tn_b`, and `tn_c` do not share the same
/// topology, when `tn_c` does not carry the output site indices, or when canonicalizing `tn_c`
/// at `center` or running the variational sweeps fails, also when `center` is not a node and
/// `options.nfullsweeps == 0`. Returns [`TreeTNOperationError::FitResidualCheckFailed`] when
/// `options.residual_check` is a random probe whose estimate reaches its `tol`, and
/// [`TreeTNOperationError::InvalidConfiguration`] for a [`ResidualCheck::Full`] or invalid probe
/// parameters, before any tensor work.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_treetn::{contract_fit_from_initial, low_rank_initializer_tree_tn, FitOptions, TreeTN};
///
/// let s0 = DynIndex::new_dyn(2);
/// let s1 = DynIndex::new_dyn(2);
/// let a0 = DynIndex::new_dyn(2);
/// let a1 = DynIndex::new_dyn(2);
/// let b0 = DynIndex::new_dyn(2);
/// let b1 = DynIndex::new_dyn(2);
/// let ba = DynIndex::new_dyn(2);
/// let bb = DynIndex::new_dyn(2);
/// let ta = IdxTensor::from_dense(vec![s0.clone(), a0.clone(), ba.clone()], (1..=8).map(|v| v as f64 / 8.0).collect()).unwrap();
/// let ta2 = IdxTensor::from_dense(vec![ba, s1.clone(), a1], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5]).unwrap();
/// let tb = IdxTensor::from_dense(vec![s0, b0.clone(), bb.clone()], (1..=8).map(|v| (v as f64 - 1.0) / 9.0).collect()).unwrap();
/// let tb2 = IdxTensor::from_dense(vec![bb, s1, b1], vec![1.0, 1.0, 0.0, 0.0, 0.25, 0.5, 0.25, 0.25]).unwrap();
/// let tn_a = TreeTN::from_tensors(vec![ta, ta2], vec![0usize, 1]).unwrap();
/// let tn_b = TreeTN::from_tensors(vec![tb, tb2], vec![0usize, 1]).unwrap();
/// let center = 1usize;
/// let init = low_rank_initializer_tree_tn(&tn_a, &tn_b, 1, 7).unwrap();
/// let c = contract_fit_from_initial(&tn_a, &tn_b, &center, FitOptions::new(2), init).unwrap();
/// assert_eq!(c.node_count(), 2);
/// ```
pub fn contract_fit_from_initial<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    tn_c: TreeTN<T, V>,
) -> std::result::Result<TreeTN<T, V>, TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if options.factorize_alg == FactorizeAlg::RSVD {
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        let leaves = super::contraction::randomized::leaves(
            Box::new(GlobalLeaves),
            options.randomized,
            &mut rng,
        );
        validate_fit_sum_options(&options)?;
        return contract_fit_from_initial_with_leaves(
            tn_a,
            tn_b,
            center,
            options,
            tn_c,
            leaves,
            global_canonicalize,
            global_log_norm,
        );
    }
    contract_fit_from_initial_with_leaves(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        Box::new(GlobalLeaves),
        global_canonicalize,
        global_log_norm,
    )
}

/// Contract two TreeTNs from `tn_c` with [`contract_fit_from_initial`] and
/// record each two-site SVD loss.
///
/// # Arguments
///
/// * `tn_a` - First input TreeTN.
/// * `tn_b` - Second input TreeTN (same topology).
/// * `center` - Center node name.
/// * `options` - Fit contraction options; `factorize_alg` must be
///   [`FactorizeAlg::SVD`].
/// * `tn_c` - Caller-supplied starting state.
///
/// # Returns
///
/// The fitted TreeTN and its [`FitContractionReport`].
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] under the same conditions as
/// [`contract_fit_from_initial`], when `options.factorize_alg != FactorizeAlg::SVD`,
/// or if a local SVD omits its discarded norm.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
/// use tensor4all_treetn::{
///     contract_fit_from_initial_with_report, low_rank_initializer_tree_tn, FitOptions, TreeTN,
/// };
///
/// let index = || DynIndex::new_dyn(2);
/// let (i0, i1, k0, k1, j0, j1, bond_a, bond_b) =
///     (index(), index(), index(), index(), index(), index(), index(), index());
/// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
/// let a = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![i0, k0.clone(), bond_a.clone()], values(0.0))?,
///         IdxTensor::from_dense(vec![bond_a, i1, k1.clone()], values(1.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![k0, j0, bond_b.clone()], values(2.0))?,
///         IdxTensor::from_dense(vec![bond_b, k1, j1], values(3.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// let init = low_rank_initializer_tree_tn(&a, &b, 1, 7)?;
/// let options = FitOptions::new(2).with_svd_policy(SvdTruncationPolicy::new(1e-12));
/// let (product, report) =
///     contract_fit_from_initial_with_report(&a, &b, &1, options, init)?;
/// let exact = a.contract_naive(&b)?;
/// let error = product.to_dense()?.sub(&exact)?.norm()?;
/// assert!(error < 1e-10);
/// assert!(report.error_lower_bound().unwrap() <= error + 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_fit_from_initial_with_report<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    options: FitContractionOptions,
    tn_c: TreeTN<T, V>,
) -> std::result::Result<(TreeTN<T, V>, FitContractionReport<V>), TreeTNOperationError>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + std::hash::Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    require_svd_for_fit_report(&options)?;
    let mut report = FitContractionReport::new();
    let network = contract_fit_from_initial_with_leaves_and_report(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        Box::new(GlobalLeaves),
        global_canonicalize,
        global_log_norm,
        Some(&mut report),
    )?;
    Ok((network, report))
}

/// [`contract_fit_from_initial`] on a caller-owned explicit
/// [`Session`](tensor4all_tensorbackend::explicit::Session).
///
/// The same algorithm, arguments and validation as [`contract_fit_from_initial`]; what differs is the resource the
/// work runs in. The environment contractions, the per-step factorizations (including
/// [`FactorizeAlg::RSVD`], seeded from `options.rsvd_seed`) and the convergence norm all run on `session`, so no
/// stage enters the process-global execution backend. Use it to warm-start a fit from an earlier result (for
/// example the previous iteration of an outer loop) instead of the zip-up start that
/// [`contract_on_session`](crate::contraction::contract_on_session) builds.
///
/// Before the sweeps, `tn_c` is brought to unitary canonical form at `center`, a change of gauge that leaves the
/// network it represents unchanged.
///
/// # Arguments
/// * `tn_a` - First input TreeTN
/// * `tn_b` - Second input TreeTN, with the topology of `tn_a`
/// * `center` - Node to use as canonical center
/// * `options` - Fit algorithm options; `initial_max_bond_dim` is ignored, since there is no zip-up start
/// * `tn_c` - The starting state; it must have the topology of the inputs and carry, on every node, exactly the
///   output site indices of the contraction there. It is returned as-is when `options.nfullsweeps` is zero
/// * `session` - Caller-owned explicit execution session
///
/// # Returns
/// The fitted TreeTN, with its canonical center at `center` (or `tn_c` as-is when `options.nfullsweeps` is zero).
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] when `tn_a`, `tn_b` and `tn_c` do not share one topology, when `tn_c` does not
/// carry the output site indices, when the RSVD options are invalid, when `center` is not a node, or when a
/// contraction or factorization on `session` fails, and
/// [`TreeTNOperationError::FitResidualCheckFailed`] when `options.residual_check` is a random probe whose
/// estimate reaches its `tol`; [`TreeTNOperationError::InvalidConfiguration`] for a
/// [`ResidualCheck::Full`] or invalid probe parameters, before any tensor work.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::{
///     contract_fit_from_initial_on_session, low_rank_initializer_tree_tn, FitOptions, TreeTN,
/// };
///
/// // Two-node chains A (sites i, k) and B (sites k, j); their contraction sums over k.
/// let index = || DynIndex::new_dyn(2);
/// let (i0, i1, k0, k1, j0, j1, bond_a, bond_b) =
///     (index(), index(), index(), index(), index(), index(), index(), index());
/// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
/// let a = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![i0, k0.clone(), bond_a.clone()], values(0.0))?,
///         IdxTensor::from_dense(vec![bond_a, i1, k1.clone()], values(1.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![k0, j0, bond_b.clone()], values(2.0))?,
///         IdxTensor::from_dense(vec![bond_b, k1, j1], values(3.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// // A rank-1 start: the sweeps grow it to the exact product bond.
/// let start = low_rank_initializer_tree_tn(&a, &b, 1, 7)?;
/// let options = FitOptions::new(2).with_svd_policy(SvdTruncationPolicy::new(1e-12));
///
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let c = contract_fit_from_initial_on_session(&a, &b, &1, options, start, &mut session)?;
/// let exact = a.contract_naive(&b)?;
/// assert!(c.to_dense()?.distance(&exact)? < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_fit_from_initial_on_session<V>(
    tn_a: &TreeTN<IdxTensor, V>,
    tn_b: &TreeTN<IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    tn_c: TreeTN<IdxTensor, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<TreeTN<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let session_cell = std::cell::RefCell::new(session);
    let shared = super::contraction::SharedSessionLeaves::new(&session_cell);
    let canonicalize_fn = |tn: &mut TreeTN<IdxTensor, V>, center: &V| {
        tn.canonicalize_mut_on_session(
            std::iter::once(center.clone()),
            crate::options::CanonicalizationOptions::forced(),
            &mut session_cell.borrow_mut(),
        )
    };
    let log_norm_fn = |tn: &mut TreeTN<IdxTensor, V>| session_log_norm(tn, &session_cell);
    if options.factorize_alg == FactorizeAlg::RSVD {
        use rand::SeedableRng;
        validate_fit_sum_options(&options)?;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(options.rsvd_seed);
        let leaves =
            super::contraction::randomized::leaves(Box::new(shared), options.randomized, &mut rng);
        return contract_fit_from_initial_with_leaves(
            tn_a,
            tn_b,
            center,
            options,
            tn_c,
            leaves,
            canonicalize_fn,
            log_norm_fn,
        );
    }
    contract_fit_from_initial_with_leaves(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        Box::new(shared),
        canonicalize_fn,
        log_norm_fn,
    )
}

/// Explicit-session counterpart of [`contract_fit_from_initial_with_report`].
///
/// Runs the exact same schedule and options as
/// [`contract_fit_from_initial_on_session`] on `session` and records each
/// two-site SVD loss in a [`FitContractionReport`].
///
/// # Arguments
///
/// * `tn_a` - First input TreeTN.
/// * `tn_b` - Second input TreeTN (same topology).
/// * `center` - Center node name.
/// * `options` - Fit contraction options; `factorize_alg` must be
///   [`FactorizeAlg::SVD`].
/// * `tn_c` - Caller-supplied starting state.
/// * `session` - Caller-owned explicit execution session.
///
/// # Returns
///
/// The fitted TreeTN and its [`FitContractionReport`].
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] under the same conditions as
/// [`contract_fit_from_initial_on_session`], when
/// `options.factorize_alg != FactorizeAlg::SVD`, or if a local SVD omits its
/// discarded norm.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor, SvdTruncationPolicy};
/// use tensor4all_tensorbackend::explicit::Session;
/// use tensor4all_treetn::{
///     contract_fit_from_initial_with_report_on_session, low_rank_initializer_tree_tn,
///     FitOptions, TreeTN,
/// };
///
/// let index = || DynIndex::new_dyn(2);
/// let (i0, i1, k0, k1, j0, j1, bond_a, bond_b) =
///     (index(), index(), index(), index(), index(), index(), index(), index());
/// let values = |shift: f64| (0..8).map(|v| (v as f64 + shift).sin()).collect::<Vec<f64>>();
/// let a = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![i0, k0.clone(), bond_a.clone()], values(0.0))?,
///         IdxTensor::from_dense(vec![bond_a, i1, k1.clone()], values(1.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// let b = TreeTN::from_tensors(
///     vec![
///         IdxTensor::from_dense(vec![k0, j0, bond_b.clone()], values(2.0))?,
///         IdxTensor::from_dense(vec![bond_b, k1, j1], values(3.0))?,
///     ],
///     vec![0usize, 1],
/// )?;
/// let init = low_rank_initializer_tree_tn(&a, &b, 1, 7)?;
/// let options = FitOptions::new(2).with_svd_policy(SvdTruncationPolicy::new(1e-12));
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let (product, report) = contract_fit_from_initial_with_report_on_session(
///     &a,
///     &b,
///     &1,
///     options,
///     init,
///     &mut session,
/// )?;
/// let exact = a.contract_naive(&b)?;
/// let error = product.to_dense()?.sub(&exact)?.norm()?;
/// assert!(error < 1e-10);
/// assert!(report.error_lower_bound().unwrap() <= error + 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn contract_fit_from_initial_with_report_on_session<V>(
    tn_a: &TreeTN<IdxTensor, V>,
    tn_b: &TreeTN<IdxTensor, V>,
    center: &V,
    options: FitContractionOptions,
    tn_c: TreeTN<IdxTensor, V>,
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
) -> std::result::Result<(TreeTN<IdxTensor, V>, FitContractionReport<V>), TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    require_svd_for_fit_report(&options)?;
    let session_cell = std::cell::RefCell::new(session);
    let shared = super::contraction::SharedSessionLeaves::new(&session_cell);
    let canonicalize_fn = |tn: &mut TreeTN<IdxTensor, V>, center: &V| {
        tn.canonicalize_mut_on_session(
            std::iter::once(center.clone()),
            crate::options::CanonicalizationOptions::forced(),
            &mut session_cell.borrow_mut(),
        )
    };
    let log_norm_fn = |tn: &mut TreeTN<IdxTensor, V>| session_log_norm(tn, &session_cell);
    let mut report = FitContractionReport::new();
    let network = contract_fit_from_initial_with_leaves_and_report(
        tn_a,
        tn_b,
        center,
        options,
        tn_c,
        Box::new(shared),
        canonicalize_fn,
        log_norm_fn,
        Some(&mut report),
    )?;
    Ok((network, report))
}

/// Build a deterministic small-rank starting state for [`contract_fit_from_initial`].
///
/// Every surviving output site index is carried on its node and every edge gets a fresh bond of `bond_dim`, so no
/// exact-product bond of dimension `χ_A·χ_B` is ever formed. `seed` fixes the random fill, and the dtype follows
/// the inputs (a complex operand makes the fill complex).
///
/// The canonical center is not part of this: the network this builds is not canonical, and the fit entry that
/// consumes it (`contract_fit_from_initial`) records and sweeps from the center it is given.
///
/// # Errors
///
/// Returns [`TreeTNOperationError`] for an invalid rank request (`bond_dim == 0`), and when the two inputs' index
/// topology does not match - the same input validation [`contract_fit_from_initial`] applies.
pub fn low_rank_initializer_tree_tn<V>(
    tn_a: &TreeTN<IdxTensor, V>,
    tn_b: &TreeTN<IdxTensor, V>,
    bond_dim: usize,
    seed: u64,
) -> std::result::Result<TreeTN<IdxTensor, V>, TreeTNOperationError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    if bond_dim == 0 {
        return Err(anyhow::anyhow!("fit low-rank initializer requires bond_dim >= 1").into());
    }
    if !tn_a.same_topology(tn_b) {
        return Err(
            anyhow::anyhow!("TreeTNs must have the same topology for fit contraction").into(),
        );
    }

    // Dtype of the random fill follows the input networks.
    let complex = network_tensors_complex(tn_a) || network_tensors_complex(tn_b);
    let mut rng = StdRng::seed_from_u64(seed);

    // 1. Fresh bond indices for each edge, with the requested dimension.
    let mut edges: Vec<(V, V)> = tn_a.site_index_network().edges().collect();
    edges.sort();
    let mut edge_bond: FxHashMap<(V, V), DynIndex> =
        FxHashMap::with_capacity_and_hasher(edges.len(), Default::default());
    for (a, b) in &edges {
        let key = if a < b {
            (a.clone(), b.clone())
        } else {
            (b.clone(), a.clone())
        };
        edge_bond.insert(key, DynIndex::new_dyn(bond_dim));
    }

    // 2. Per-node tensor: surviving site indices (symmetric difference of the
    //    per-node site spaces of A and B) plus the incident bonds.
    let mut node_names: Vec<V> = tn_a
        .site_index_network()
        .node_names()
        .into_iter()
        .cloned()
        .collect();
    node_names.sort();

    let mut tensors: Vec<IdxTensor> = Vec::with_capacity(node_names.len());
    for node in &node_names {
        let a_sites: std::collections::HashSet<DynIndex> = tn_a
            .site_index_network()
            .site_space(node)
            .cloned()
            .unwrap_or_default();
        let b_sites: std::collections::HashSet<DynIndex> = tn_b
            .site_index_network()
            .site_space(node)
            .cloned()
            .unwrap_or_default();
        let shared: std::collections::HashSet<DynIndex> =
            a_sites.intersection(&b_sites).cloned().collect();

        let mut indices: Vec<DynIndex> = Vec::new();
        indices.extend(a_sites.iter().filter(|s| !shared.contains(*s)).cloned());
        indices.extend(b_sites.iter().filter(|s| !shared.contains(*s)).cloned());
        sort_indices_deterministic(&mut indices);

        let mut neighbors: Vec<V> = tn_a.site_index_network().neighbors(node).collect();
        neighbors.sort();
        for neighbor in &neighbors {
            let key = if node < neighbor {
                (node.clone(), neighbor.clone())
            } else {
                (neighbor.clone(), node.clone())
            };
            if let Some(bond) = edge_bond.get(&key) {
                indices.push(bond.clone());
            }
        }

        let tensor = if complex {
            IdxTensor::random::<Complex64, _>(&mut rng, indices.clone())
                .map_err(TreeTNOperationError::from)?
        } else {
            IdxTensor::random::<f64, _>(&mut rng, indices.clone())
                .map_err(TreeTNOperationError::from)?
        };
        tensors.push(tensor);
    }

    let tn_c = TreeTN::from_tensors(tensors, node_names)?;
    Ok(tn_c)
}

fn network_tensors_complex<V>(tn: &TreeTN<IdxTensor, V>) -> bool
where
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut complex = false;
    for node in tn.site_index_network().node_names() {
        let node = node.clone();
        if let Some(idx) = tn.node_index(&node) {
            if let Some(t) = tn.tensor(idx) {
                if t.is_complex() {
                    complex = true;
                    break;
                }
            }
        }
    }
    complex
}

mod residual_check;
pub(crate) use residual_check::validate_fit_residual_check;
pub use residual_check::FitResidualReport;
use residual_check::{check_fit, enforce_fit_check, failed_check, FitTarget};

#[cfg(test)]
mod tests;
