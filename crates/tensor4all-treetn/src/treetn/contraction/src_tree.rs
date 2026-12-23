//! Paper-faithful tree extension of successive randomized compression.
//!
//! Provenance: the per-edge sketch/QR/projection pattern is derived from
//! Algorithm 1 and Sections 3.1-3.5 of Camaño--Epperly--Tropp,
//! [arXiv:2504.06475](https://arxiv.org/abs/2504.06475). The author repository
//! `chriscamano/RandomMPOMPS` contains no tree implementation; its chain
//! reference is `code/tensornetwork/contraction.py::random_contraction_inc`
//! (lines 405--593). Rooting, directed message passing, complement environments,
//! and the center-directed tree assembly are therefore a manual tensor-network
//! derivation and are explicitly marked `[AI-Supplied]` in the audit worklog.

use anyhow::Result;
use rand::Rng;
use rustc_hash::{FxHashMap, FxHashSet};
use std::hash::Hash;

use tensor4all_core::{IndexLike, SvdTruncationPolicy, TensorLike};
use tensor4all_tensorbackend::ExecutionContext;

#[cfg(test)]
use super::src_probe::contract_retaining;
use super::src_probe::{
    connect_result_edge, contract_components_using, contract_retaining_using,
    factorize_probe_batches_using, initial_width, local_output_indices, local_site_pairs,
    mark_result_canonical, maximum_site_width, probe_batch_tensors_using, product_dim,
    ContextSrcOps, ProbeBank, SrcCenterOps, SrcOps,
};
use super::{SrcOptions, TreeTN};

type DirectedEnvironment<T, V> = FxHashMap<(V, V), T>;
/// The edge last served at one exact width: `(batch index, edge, environment)`.
type BatchedEnvironment<T, V> = (<T as tensor4all_core::TensorIndex>::Index, (V, V), T);
/// One growth call's stored result: `(start, width, batch index, per-edge
/// environment)`, covering probe columns `[start, start + width)`.
type EnvironmentSegment<T, V> = (
    usize,
    usize,
    <T as tensor4all_core::TensorIndex>::Index,
    DirectedEnvironment<T, V>,
);

#[allow(clippy::too_many_arguments)]
/// Execute successive randomized compression on a chain or a rooted tree.
pub(super) fn contract<T, V, R>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: usize,
    src_options: &SrcOptions,
    rng: R,
    context: &ExecutionContext,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    contract_using(
        tn_a,
        tn_b,
        center,
        svd_policy,
        max_bond_dim,
        src_options,
        rng,
        &ContextSrcOps(context),
    )
}

// INVARIANT: both execution routes use the same topology dispatch and ordered probe stream.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_using<T, V, R>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    center: &V,
    svd_policy: Option<SvdTruncationPolicy>,
    max_bond_dim: usize,
    src_options: &SrcOptions,
    rng: R,
    ops: &impl SrcCenterOps<T, V>,
) -> Result<TreeTN<T, V>>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    if let Some(chain) = tn_a.chain_order(center) {
        // The chain recurrence produces a left-canonical sweep whose center
        // is the final site. An interior requested center needs the rooted
        // tree recurrence so both sides are compressed towards that center.
        if chain.last() == Some(center) {
            return super::src_chain::contract_using(
                tn_a,
                tn_b,
                center,
                svd_policy,
                max_bond_dim,
                src_options,
                rng,
                ops,
            );
        }
    }
    if !tn_a.same_topology(tn_b) {
        anyhow::bail!("contract_src: networks have incompatible topologies");
    }
    if tn_a.node_index(center).is_none() {
        anyhow::bail!("contract_src: center node is missing");
    }

    let mut nodes = tn_a.node_names();
    if nodes.is_empty() {
        anyhow::bail!("contract_src: empty tree");
    }
    nodes.sort();
    let edges = tn_a
        .edges_to_canonicalize_by_names(center)
        .ok_or_else(|| anyhow::anyhow!("contract_src: cannot root tree at center"))?;
    if edges.len() + 1 != nodes.len() {
        anyhow::bail!(
            "contract_src: expected a connected tree, got {} nodes and {} rooted edges",
            nodes.len(),
            edges.len()
        );
    }

    let check = src_options
        .error_check
        .map(|check| check.resolve(tn_a, tn_b, ops))
        .transpose()?;

    let tn_a_sim = tn_a.sim_internal_inds();
    let tn_b_sim = tn_b.sim_internal_inds();
    let sketch_options = src_options.sketch_options(svd_policy.is_some());
    let local_values = local_site_pairs(&tn_a_sim, &tn_b_sim, &nodes)?;
    let local = nodes
        .iter()
        .cloned()
        .zip(local_values)
        .collect::<FxHashMap<_, _>>();
    let outputs = nodes
        .iter()
        .map(|node| {
            local
                .get(node)
                .ok_or_else(|| anyhow::anyhow!("contract_src: local tensors are missing"))?;
            Ok((
                node.clone(),
                local_output_indices(&tn_a_sim, &tn_b_sim, node)?,
            ))
        })
        .collect::<Result<FxHashMap<_, _>>>()?;

    // Iterate `nodes` (already sorted, so process-stable) rather than
    // `outputs.values()`: `HashMap` iteration order is randomized per
    // process, and the flattened order here is consumed sequentially by
    // `ProbeBank`'s seeded RNG (see `local_output_indices`'s doc comment in
    // `src_probe.rs` for the matching per-node instability this mirrors at
    // the whole-tree level).
    let probe_indices = nodes
        .iter()
        .flat_map(|node| {
            outputs
                .get(node)
                .into_iter()
                .flat_map(|site| site.iter().cloned())
        })
        .collect::<Vec<_>>();
    if outputs
        .values()
        .map(|site| product_dim(site))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .any(|dimension| dimension == 0)
    {
        anyhow::bail!("contract_src: tree output space has zero dimension");
    }
    let mut probes = ProbeBank::new(probe_indices, 1, rng)?;
    let mut environment_cache = EnvironmentCache::new(
        &tn_a_sim,
        &edges,
        &nodes,
        &local,
        &outputs,
        &mut probes,
        sketch_options.rank_increment,
        ops,
    );

    let mut result_tensors = FxHashMap::with_capacity_and_hasher(nodes.len(), Default::default());
    let mut projected_children: FxHashMap<V, Vec<T>> = FxHashMap::default();

    // Rooted edges are in child-to-parent postorder. Every projected child
    // bridge therefore exists before its parent source is assembled.
    for (child, parent) in &edges {
        let (tensor_a, tensor_b) = local
            .get(child)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("contract_src: child local tensors are missing"))?;
        let source_factors = site_factors(
            tensor_a,
            tensor_b,
            projected_children.get(child).map(Vec::as_slice),
        );
        let (parent_bond_a, parent_bond_b) = edge_bonds(&tn_a_sim, &tn_b_sim, child, parent)?;
        let cut_dimension = parent_bond_a
            .dim()
            .checked_mul(parent_bond_b.dim())
            .ok_or_else(|| anyhow::anyhow!("contract_src: tree cut dimension overflow"))?;
        let parent_bonds = [parent_bond_a, parent_bond_b].into_iter().collect();
        let left_indices = uncontracted_indices(&source_factors, &parent_bonds);

        let (factor, projected) = if left_indices.is_empty() {
            // A scalar-only subtree still needs a structural bridge. Its
            // scalar value stays in the projected source absorbed by parent.
            let cap = T::Index::new_link(1)?;
            let factor = ops.ones(std::slice::from_ref(&cap)).map_err(|error| {
                anyhow::anyhow!("contract_src: scalar tree cap construction failed: {error}")
            })?;
            let source = merge_local_pair(
                tensor_a,
                tensor_b,
                projected_children
                    .get(child)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                "contract_src: scalar tree source",
                ops,
            )?;
            let projected = ops.outer(&source, &factor).map_err(|error| {
                anyhow::anyhow!("contract_src: scalar tree projection failed: {error}")
            })?;
            (factor, projected)
        } else {
            let row_dim = product_dim(&left_indices)?;
            let site_max_width =
                maximum_site_width(max_bond_dim, row_dim, cut_dimension, &sketch_options);
            if site_max_width == 0 {
                anyhow::bail!("contract_src: tree sketch row space is empty");
            }
            let site_initial_width = if sketch_options.rtol.is_some() {
                initial_width(site_max_width, &sketch_options)
            } else {
                site_max_width
            };
            let label = format!("tree edge {:?}->{:?}", child, parent);
            let (factor, _cap) = if sketch_options.rtol.is_none() {
                let (environment, batch) =
                    environment_cache.batch(parent, child, site_max_width)?;
                let mut sketch_factors = source_factors.clone();
                sketch_factors.push(&environment);
                let sketch =
                    contract_retaining_using(&sketch_factors, &batch, ops).map_err(|error| {
                        anyhow::anyhow!(
                            "contract_src: tree batched sketch for {:?}->{:?} failed: {error}",
                            child,
                            parent
                        )
                    })?;
                let factorized = ops.factorize(&sketch, &left_indices)
                    .map_err(|error| {
                        anyhow::anyhow!(
                            "contract_src: {label} QR failed: {error}; sketch indices={:?}, left indices={left_indices:?}",
                            sketch.external_indices()
                        )
                    })?;
                (factorized.left, factorized.bond_index)
            } else {
                factorize_probe_batches_using(
                    &left_indices,
                    site_initial_width,
                    site_max_width,
                    &sketch_options,
                    &label,
                    |start, width| {
                        let (environment, batch_index) =
                            environment_cache.request(parent, child, start, width)?;
                        let mut factors = source_factors.clone();
                        factors.push(&environment);
                        contract_retaining_using(&factors, &batch_index, ops)
                            .map(|tensor| (tensor, batch_index))
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "contract_src: tree sketch for {:?}->{:?} failed: {error}",
                                    child,
                                    parent
                                )
                            })
                    },
                    ops,
                )?
            };
            let factor_conj = ops.conjugate(&factor)?;
            let mut projection_factors = Vec::with_capacity(source_factors.len() + 1);
            projection_factors.push(&factor_conj);
            projection_factors.extend(source_factors.iter().copied());
            let projected =
                contract_components_using(&projection_factors, None, ops).map_err(|error| {
                    anyhow::anyhow!(
                        "contract_src: tree projection for {:?}->{:?} failed: {error}",
                        child,
                        parent
                    )
                })?;
            (factor, projected)
        };

        result_tensors.insert(child.clone(), factor);
        projected_children
            .entry(parent.clone())
            .or_default()
            .push(projected);
    }

    let (root_a, root_b) = local
        .get(center)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("contract_src: root local tensors are missing"))?;
    let root_tensor = merge_projected(
        root_a,
        root_b,
        projected_children.get(center).map(Vec::as_slice),
        ops,
    )?;
    if let Some(check) = &check {
        check.verify(&root_tensor, ops)?;
    }
    result_tensors.insert(center.clone(), root_tensor);

    let mut result = TreeTN::new();
    for node in &nodes {
        let tensor = result_tensors
            .remove(node)
            .ok_or_else(|| anyhow::anyhow!("contract_src: result tensor is missing"))?;
        result.add_tensor(node.clone(), tensor)?;
    }
    for (child, parent) in &edges {
        connect_result_edge(&mut result, child, parent)?;
    }

    if src_options.final_svd {
        ops.truncate(
            &mut result,
            center,
            svd_policy,
            max_bond_dim,
            "contract_src: tree final truncate",
        )?;
    } else {
        mark_result_canonical(&mut result, center, &edges)?;
    }
    Ok(result)
}

struct EnvironmentCache<'a, T, V, R>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    tn: &'a TreeTN<T, V>,
    edges: &'a [(V, V)],
    nodes: &'a [V],
    local: &'a FxHashMap<V, (&'a T, &'a T)>,
    outputs: &'a FxHashMap<V, Vec<T::Index>>,
    probes: &'a mut ProbeBank<T::Index, R>,
    batched_environments: FxHashMap<usize, BatchedEnvironment<T, V>>,
    batch_size: usize,
    segments: Vec<EnvironmentSegment<T, V>>,
    segment_total_width: usize,
    /// Probe columns this cache materialized, read only by the incremental
    /// growth test; production builds carry no counter.
    #[cfg(test)]
    columns_computed: usize,
    ops: &'a dyn SrcOps<T>,
}

impl<'a, T, V, R> EnvironmentCache<'a, T, V, R>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
    R: Rng,
{
    #[allow(clippy::too_many_arguments)]
    fn new(
        tn: &'a TreeTN<T, V>,
        edges: &'a [(V, V)],
        nodes: &'a [V],
        local: &'a FxHashMap<V, (&'a T, &'a T)>,
        outputs: &'a FxHashMap<V, Vec<T::Index>>,
        probes: &'a mut ProbeBank<T::Index, R>,
        batch_size: usize,
        ops: &'a dyn SrcOps<T>,
    ) -> Self {
        Self {
            tn,
            edges,
            nodes,
            local,
            outputs,
            probes,
            ops,
            batched_environments: FxHashMap::default(),
            batch_size: batch_size.max(1),
            segments: Vec::new(),
            segment_total_width: 0,
            #[cfg(test)]
            columns_computed: 0,
        }
    }

    /// Return the batched complement environment for one edge at `width`.
    ///
    /// The exact-width entry is the edge last served at that width; any other
    /// edge falls through to [`Self::request`], which reads the cached
    /// segments instead of recomputing anything.
    fn batch(&mut self, parent: &V, child: &V, width: usize) -> Result<(T, T::Index)> {
        if width == 0 {
            anyhow::bail!("contract_src: tree environment batch must be non-empty");
        }
        let edge = (parent.clone(), child.clone());
        if let Some((batch, served_edge, environment)) = self.batched_environments.get(&width) {
            if served_edge == &edge {
                return Ok((environment.clone(), batch.clone()));
            }
        }
        // Grow the missing columns as one segment: this path asks for one wide
        // prefix per edge, so stepping by `batch_size` would pay a fresh batch
        // tensor (and the graph behind it) per step for no column saving.
        if self.segment_total_width < width {
            let next_start = self.segment_total_width;
            self.grow_segment(next_start, width - next_start)?;
        }
        let (environment, batch) = self.request(parent, child, 0, width)?;
        self.batched_environments
            .insert(width, (batch.clone(), edge, environment.clone()));
        Ok((environment, batch))
    }

    /// Compute one new segment covering `[start, start + width)`'s
    /// per-edge environment tensors, without ever materializing a
    /// per-column (`width == 1`) representation.
    fn grow_segment(&mut self, start: usize, width: usize) -> Result<()> {
        let end = start
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: tree segment range overflows"))?;
        #[cfg(test)]
        {
            self.columns_computed += width;
        }
        self.probes.extend_to(end)?;
        let next_total_width = self
            .segment_total_width
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: tree cached width overflows"))?;
        let batch = T::Index::new_link(width)?;
        let probe_batches = self
            .nodes
            .iter()
            .map(|node| {
                let site_outputs = self
                    .outputs
                    .get(node)
                    .ok_or_else(|| anyhow::anyhow!("contract_src: output list is missing"))?;
                Ok((
                    node.clone(),
                    probe_batch_tensors_using::<T, R>(
                        site_outputs,
                        self.probes,
                        start,
                        width,
                        &batch,
                        self.ops,
                    )?,
                ))
            })
            .collect::<Result<FxHashMap<_, _>>>()?;
        // `directed_messages_batched` contracts every message via
        // `contract_retaining_using(&factors, batch, ops)`, which explicitly keeps
        // `batch` in the result -- every tensor in `directed` carries this
        // exact `batch` index, so it is safe to store and hand back later
        // without re-deriving it from any one tensor's own index list.
        let directed = directed_messages_batched_from_factors(
            self.tn,
            self.edges,
            self.local,
            &probe_batches,
            &batch,
            self.ops,
        )?;
        self.segments.push((start, width, batch, directed));
        self.segment_total_width = next_total_width;
        Ok(())
    }

    /// Return the environment tensor for `(parent, child)` covering
    /// `[start, start + width)`, growing new segments first if needed.
    ///
    /// `EnvironmentCache` is shared across every edge in the tree -- unlike
    /// `PrefixCache` (one instance per site), one `EnvironmentCache` serves
    /// every edge's own `site_max_width`. Growth through this method keeps the
    /// `batch_size` grid (only the initial segment may be narrower) so requests
    /// stay aligned even when one edge caps an earlier one; [`Self::batch`]
    /// grows one segment per exact width instead, so the grid can be ragged
    /// when both entry points share a cache. The common case returns one
    /// segment directly. A genuinely partial overlap falls back to assembling
    /// the covering segments' environments.
    fn request(
        &mut self,
        parent: &V,
        child: &V,
        start: usize,
        width: usize,
    ) -> Result<(T, T::Index)> {
        if width == 0 {
            anyhow::bail!("contract_src: tree environment request must be non-empty");
        }
        let requested_end = start
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: requested tree probe range overflows"))?;
        while self.segment_total_width < requested_end {
            let next_start = self.segment_total_width;
            let next_width = if next_start == 0 {
                self.batch_size.min(requested_end)
            } else {
                self.batch_size
            };
            self.grow_segment(next_start, next_width)?;
        }

        for (segment_start, segment_width, batch_index, environments) in &self.segments {
            if *segment_start == start && *segment_width == width {
                let environment = environments
                    .get(&(parent.clone(), child.clone()))
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "contract_src: cached segment environment is missing for {:?}->{:?}",
                            parent,
                            child
                        )
                    })?;
                return Ok((environment, batch_index.clone()));
            }
        }

        // Misaligned fallback: assemble the requested range from the covering
        // segments' `(parent, child)` environment tensors, one piece per
        // segment. A whole segment is reused as it is; a segment the range
        // cuts is split into its requested columns via `select_indices` and
        // re-stacked. `concatenate_along_new_index` then joins the pieces'
        // batch axes in one backend call, so assembling a prefix costs one
        // copy rather than one select per column. Reachable only when
        // `[start, start+width)` doesn't align with a single stored segment's
        // boundaries -- see this method's doc comment.
        let mut pieces = Vec::with_capacity(self.segments.len());
        for (segment_start, segment_width, batch_index, environments) in &self.segments {
            let segment_start = *segment_start;
            let segment_end = segment_start
                .checked_add(*segment_width)
                .ok_or_else(|| anyhow::anyhow!("contract_src: cached tree segment overflows"))?;
            let overlap_start = segment_start.max(start);
            let overlap_end = segment_end.min(requested_end);
            if overlap_start >= overlap_end {
                continue;
            }
            let environment = environments
                .get(&(parent.clone(), child.clone()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: cached segment environment is missing for {:?}->{:?}",
                        parent,
                        child
                    )
                })?;
            if overlap_start == segment_start && overlap_end == segment_end {
                pieces.push((environment.clone(), batch_index.clone()));
                continue;
            }
            let mut columns = Vec::with_capacity(overlap_end - overlap_start);
            for position in (overlap_start - segment_start)..(overlap_end - segment_start) {
                columns.push(
                    self.ops
                        .select(environment, batch_index, position)
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "contract_src: {:?}->{:?} misaligned segment split at position {position} failed: {error}",
                                parent,
                                child
                            )
                        })?,
                );
            }
            let column_refs = columns.iter().collect::<Vec<_>>();
            let piece_batch = T::Index::new_link(columns.len())?;
            let stacked = self
                .ops
                .stack(&column_refs, piece_batch.clone())
                .map_err(|error| {
                    anyhow::anyhow!(
                        "contract_src: {:?}->{:?} misaligned segment split failed: {error}",
                        parent,
                        child
                    )
                })?;
            pieces.push((stacked, piece_batch));
        }
        let found = pieces
            .iter()
            .map(|(_, piece_batch)| piece_batch.dim())
            .sum::<usize>();
        anyhow::ensure!(
            found == width,
            "contract_src: {:?}->{:?} misaligned segment request [{start}, {requested_end}) only found {found} of {width} columns",
            parent,
            child
        );
        let piece_tensors = pieces.iter().map(|(tensor, _)| tensor).collect::<Vec<_>>();
        let piece_batches = pieces
            .iter()
            .map(|(_, piece_batch)| piece_batch.clone())
            .collect::<Vec<_>>();
        let batch_index = T::Index::new_link(width)?;
        let assembled =
            self.ops.concatenate(&piece_tensors, &piece_batches, batch_index.clone())
                .map_err(|error| {
                    anyhow::anyhow!(
                        "contract_src: {:?}->{:?} misaligned segment request [{start}, {requested_end}) failed: {error}",
                        parent,
                        child
                    )
                })?;
        Ok((assembled, batch_index))
    }
}

fn merge_projected<T>(
    tensor_a: &T,
    tensor_b: &T,
    projected: Option<&[T]>,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
{
    merge_local_pair(
        tensor_a,
        tensor_b,
        projected.unwrap_or(&[]),
        "contract_src: projected local merge",
        ops,
    )
}

/// Contract a node's two local operands together with any already-projected
/// child bridges.
///
/// A bridge or projection can touch only one operand. Independent components
/// are joined explicitly by outer product after their local contractions.
fn merge_local_pair<T>(
    tensor_a: &T,
    tensor_b: &T,
    rest: &[T],
    context: &str,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
{
    contract_components_using(&site_factors(tensor_a, tensor_b, Some(rest)), None, ops)
        .map_err(|error| anyhow::anyhow!("{context}: {error}"))
}

fn site_factors<'a, T>(tensor_a: &'a T, tensor_b: &'a T, projected: Option<&'a [T]>) -> Vec<&'a T>
where
    T: TensorLike,
{
    let mut factors = Vec::with_capacity(projected.map_or(2, |items| items.len() + 2));
    factors.push(tensor_a);
    factors.push(tensor_b);
    if let Some(projected) = projected {
        factors.extend(projected.iter());
    }
    factors
}

fn uncontracted_indices<T>(factors: &[&T], excluded: &FxHashSet<T::Index>) -> Vec<T::Index>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    <T::Index as IndexLike>::Id: Ord,
{
    // Order follows each factor's own `external_indices()`, in the order
    // `factors` is given -- not `HashMap`/`sort_indices_deterministic`
    // iteration order. `contract()` re-mints every bond index's random id on
    // every call (`sim_internal_inds()`), so when a physical output index
    // and a same-dimension bond share a tie under `sort_indices_deterministic`,
    // the row order fed to the QR factorization below used to change from
    // one `contract()` call to the next -- even within one process, on the
    // exact same input tensors -- producing small (row-permutation-induced)
    // floating-point rounding differences. See
    // docs/worklogs/2026-08-30-src-probe-order-nondeterminism.md.
    let mut counts: FxHashMap<T::Index, usize> = FxHashMap::default();
    for factor in factors {
        for index in factor.external_indices() {
            *counts.entry(index).or_insert(0usize) += 1;
        }
    }
    let mut seen = FxHashSet::default();
    let mut result = Vec::new();
    for factor in factors {
        for index in factor.external_indices() {
            if counts.get(&index) == Some(&1)
                && !excluded.contains(&index)
                && seen.insert(index.clone())
            {
                result.push(index);
            }
        }
    }
    result
}

fn edge_bonds<T, V>(
    tn_a: &TreeTN<T, V>,
    tn_b: &TreeTN<T, V>,
    child: &V,
    parent: &V,
) -> Result<(T::Index, T::Index)>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let edge_a = tn_a
        .edge_between(child, parent)
        .ok_or_else(|| anyhow::anyhow!("contract_src: A parent edge is missing"))?;
    let edge_b = tn_b
        .edge_between(child, parent)
        .ok_or_else(|| anyhow::anyhow!("contract_src: B parent edge is missing"))?;
    let bond_a = tn_a
        .bond_index(edge_a)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("contract_src: A parent bond is missing"))?;
    let bond_b = tn_b
        .bond_index(edge_b)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("contract_src: B parent bond is missing"))?;
    Ok((bond_a, bond_b))
}

/// Combine a leaf's two local operands and broadcast the retained batch axis
/// into its message.
///
/// The leaf has no output legs, so no probe carries `batch`. For a site-free
/// leaf the two operands share no index and are combined with an explicit
/// outer product of their single bonds, which stays small.
fn leaf_batched_local_pair<T>(
    tensor_a: &T,
    tensor_b: &T,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
{
    let pair = ops.pair(tensor_a, tensor_b).map_err(|error| {
        anyhow::anyhow!("contract_src: site-free local pair merge failed: {error}")
    })?;
    let ones = ops.ones(std::slice::from_ref(batch)).map_err(|error| {
        anyhow::anyhow!("contract_src: site-free batch construction failed: {error}")
    })?;
    ops.outer(&pair, &ones)
        .map_err(|error| anyhow::anyhow!("contract_src: site-free batch broadcast failed: {error}"))
}

fn directed_messages_batched_from_factors<T, V>(
    tn: &TreeTN<T, V>,
    edges: &[(V, V)],
    local: &FxHashMap<V, (&T, &T)>,
    probe_batches: &FxHashMap<V, Vec<T>>,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<FxHashMap<(V, V), T>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut messages = FxHashMap::with_capacity_and_hasher(edges.len() * 2, Default::default());

    for (child, parent) in edges {
        let (tensor_a, tensor_b) = local
            .get(child)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("contract_src: child local tensors are missing"))?;
        let probes = probe_batches
            .get(child)
            .ok_or_else(|| anyhow::anyhow!("contract_src: child probe batch is missing"))?;
        let mut factors = Vec::with_capacity(2 + probes.len() + 4);
        let local_pair;
        if probes.is_empty() && tn.site_index_network().neighbors(child).count() == 1 {
            // A leaf without output legs: no probe or incoming message carries
            // the retained batch axis, so combine its two (small) local
            // operands and broadcast the batch into the message. An internal
            // node gets the batch axis from its incoming messages.
            local_pair = leaf_batched_local_pair(tensor_a, tensor_b, batch, ops)?;
            factors.push(&local_pair);
        } else {
            factors.push(tensor_a);
            factors.push(tensor_b);
            factors.extend(probes.iter());
        }
        for neighbor in tn.site_index_network().neighbors(child) {
            if &neighbor == parent {
                continue;
            }
            let message = messages
                .get(&(neighbor.clone(), child.clone()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: upward batched message is missing for {:?}->{:?}",
                        neighbor,
                        child
                    )
                })?;
            factors.push(message);
        }
        let message = contract_retaining_using(&factors, batch, ops)?;
        messages.insert((child.clone(), parent.clone()), message);
    }

    for (child, parent) in edges.iter().rev() {
        let (tensor_a, tensor_b) = local
            .get(parent)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("contract_src: parent local tensors are missing"))?;
        let probes = probe_batches
            .get(parent)
            .ok_or_else(|| anyhow::anyhow!("contract_src: parent probe batch is missing"))?;
        let mut factors = Vec::with_capacity(2 + probes.len() + 4);
        let local_pair;
        if probes.is_empty() && tn.site_index_network().neighbors(parent).count() == 1 {
            local_pair = leaf_batched_local_pair(tensor_a, tensor_b, batch, ops)?;
            factors.push(&local_pair);
        } else {
            factors.push(tensor_a);
            factors.push(tensor_b);
            factors.extend(probes.iter());
        }
        for neighbor in tn.site_index_network().neighbors(parent) {
            if &neighbor == child {
                continue;
            }
            let message = messages
                .get(&(neighbor.clone(), parent.clone()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: side batched message is missing for {:?} around {:?}",
                        neighbor,
                        parent
                    )
                })?;
            factors.push(message);
        }
        let message = contract_retaining_using(&factors, batch, ops)?;
        messages.insert((parent.clone(), child.clone()), message);
    }

    Ok(messages)
}

#[cfg(test)]
fn directed_messages_batched<T, V>(
    tn: &TreeTN<T, V>,
    edges: &[(V, V)],
    probed: &FxHashMap<V, T>,
    batch: &T::Index,
) -> Result<FxHashMap<(V, V), T>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut messages = FxHashMap::with_capacity_and_hasher(edges.len() * 2, Default::default());

    for (child, parent) in edges {
        let mut factors = vec![probed
            .get(child)
            .ok_or_else(|| anyhow::anyhow!("contract_src: probed child tensor is missing"))?];
        for neighbor in tn.site_index_network().neighbors(child) {
            if &neighbor == parent {
                continue;
            }
            let message = messages
                .get(&(neighbor.clone(), child.clone()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: upward batched message is missing for {:?}->{:?}",
                        neighbor,
                        child
                    )
                })?;
            factors.push(message);
        }
        let message = contract_retaining(&factors, batch)?;
        messages.insert((child.clone(), parent.clone()), message);
    }

    for (child, parent) in edges.iter().rev() {
        let mut factors = vec![probed
            .get(parent)
            .ok_or_else(|| anyhow::anyhow!("contract_src: probed parent tensor is missing"))?];
        for neighbor in tn.site_index_network().neighbors(parent) {
            if &neighbor == child {
                continue;
            }
            let message = messages
                .get(&(neighbor.clone(), parent.clone()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: side batched message is missing for {:?} around {:?}",
                        neighbor,
                        parent
                    )
                })?;
            factors.push(message);
        }
        let message = contract_retaining(&factors, batch)?;
        messages.insert((parent.clone(), child.clone()), message);
    }

    Ok(messages)
}

#[cfg(test)]
mod tests;
