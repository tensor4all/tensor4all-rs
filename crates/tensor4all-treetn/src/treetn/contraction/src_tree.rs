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

use super::src_check::verify_center;
#[cfg(test)]
use super::src_probe::contract_retaining;
use super::src_probe::{
    batch_range_from_segments, connect_result_edge, contract_components_using,
    contract_retaining_using, factorize_probe_batches_using, initial_width, local_output_indices,
    local_site_pairs, mark_result_canonical, maximum_site_width, next_segment_width,
    probe_batch_tensors_using, product_dim, project_terms_using, width_after_request,
    ContextSrcOps, ProbeBank, SrcCenterOps, SrcOps,
};
use super::src_sum::{kept_stride, sum_centers, sum_sketches, Cancellation};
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
/// Execute successive randomized compression of one product on a chain or a
/// rooted tree.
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
    contract_terms_using(
        &[tn_a],
        tn_b,
        center,
        svd_policy,
        max_bond_dim,
        src_options,
        rng,
        &ContextSrcOps(context),
    )
}

/// Compress `sum_p X_p A` for the `states` `X_p` and the shared `operator` `A`.
///
/// Every state has the topology of the operator and the same external indices.
/// One product is a sum of one term.
// INVARIANT: both execution routes use the same topology dispatch and ordered probe stream.
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_terms_using<T, V, R>(
    states: &[&TreeTN<T, V>],
    operator: &TreeTN<T, V>,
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
    let first = states
        .first()
        .ok_or_else(|| anyhow::anyhow!("contract_src: a sum needs at least one term"))?;
    if let Some(chain) = first.chain_order(center) {
        // The chain recurrence produces a left-canonical sweep whose center
        // is the final site. An interior requested center needs the rooted
        // tree recurrence so both sides are compressed towards that center.
        if chain.last() == Some(center) {
            return super::src_chain::contract_terms_using(
                states,
                operator,
                center,
                svd_policy,
                max_bond_dim,
                src_options,
                rng,
                ops,
            );
        }
    }
    if states.iter().any(|state| !state.same_topology(operator)) {
        anyhow::bail!("contract_src: networks have incompatible topologies");
    }
    if first.node_index(center).is_none() {
        anyhow::bail!("contract_src: center node is missing");
    }

    let mut nodes = first.node_names();
    if nodes.is_empty() {
        anyhow::bail!("contract_src: empty tree");
    }
    nodes.sort();
    let edges = first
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
        .map(|check| check.resolve(states, operator, ops))
        .transpose()?;

    let states = states
        .iter()
        .map(|state| state.sim_internal_inds())
        .collect::<Vec<_>>();
    let operator = operator.sim_internal_inds();
    let sketch_options = src_options.sketch_options(svd_policy.is_some());
    let terms = states
        .iter()
        .map(|state| {
            let pairs = local_site_pairs(state, &operator, &nodes)?;
            Ok(nodes
                .iter()
                .cloned()
                .zip(pairs)
                .collect::<FxHashMap<_, _>>())
        })
        .collect::<Result<Vec<_>>>()?;
    // Every term has the same outputs; the order of the first one is used.
    let outputs = nodes
        .iter()
        .map(|node| {
            Ok((
                node.clone(),
                local_output_indices(&states[0], &operator, node)?,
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
    let output_dimensions = outputs
        .iter()
        .map(|(node, indices)| Ok((node, product_dim(indices)?)))
        .collect::<Result<FxHashMap<_, _>>>()?;
    if output_dimensions.values().any(|&dimension| dimension == 0) {
        anyhow::bail!("contract_src: tree output space has zero dimension");
    }
    let opposite_dimensions = (sketch_options.rtol.is_none())
        .then(|| opposite_output_dimensions(&edges, center, &output_dimensions));
    let mut probes = ProbeBank::new(probe_indices, 1, rng)?;
    let mut cancellation = Cancellation::new(terms.len());
    let depths = edge_depths(&edges);
    let height = depths.values().copied().max().unwrap_or(0);
    let cached_terms = src_options.cached_terms.unwrap_or(terms.len());
    let mut environments = terms
        .iter()
        .enumerate()
        .map(|(term, local)| {
            EnvironmentCache::new(
                &operator,
                &edges,
                &nodes,
                local,
                &outputs,
                sketch_options.rank_increment,
            )
            .with_stride(kept_stride(term, cached_terms, height), &depths)
        })
        .collect::<Vec<_>>();

    let mut result_tensors = FxHashMap::with_capacity_and_hasher(nodes.len(), Default::default());
    // Per term and parent: the projections of the children done so far.
    let mut projected = vec![FxHashMap::<V, Vec<T>>::default(); terms.len()];

    // Rooted edges are in child-to-parent postorder. Every projected child
    // bridge therefore exists before its parent source is assembled.
    for (position, (child, parent)) in edges.iter().enumerate() {
        // The projections of the children are used here for the last time.
        let children = projected
            .iter_mut()
            .map(|term| term.remove(child).unwrap_or_default())
            .collect::<Vec<_>>();
        let pairs = node_pairs(&terms, child)?;
        let sources = pairs
            .iter()
            .zip(&children)
            .map(|(pair, children)| site_factors(pair.0, pair.1, Some(children)))
            .collect::<Vec<_>>();
        let (parent_bond_a, parent_bond_b) = edge_bonds(&states[0], &operator, child, parent)?;
        let parent_bonds = [parent_bond_a, parent_bond_b].into_iter().collect();
        let left_indices = uncontracted_indices(&sources[0], &parent_bonds);

        let (factor, projections) = if left_indices.is_empty() {
            // A scalar-only subtree still needs a structural bridge. Its
            // scalar value stays in the projected source absorbed by parent.
            let cap = T::Index::new_link(1)?;
            let factor = ops.ones(std::slice::from_ref(&cap)).map_err(|error| {
                anyhow::anyhow!("contract_src: scalar tree cap construction failed: {error}")
            })?;
            let projections = sources
                .iter()
                .map(|source| {
                    let source = contract_components_using(source, None, ops).map_err(|error| {
                        anyhow::anyhow!("contract_src: scalar tree source: {error}")
                    })?;
                    ops.outer(&source, &factor).map_err(|error| {
                        anyhow::anyhow!("contract_src: scalar tree projection failed: {error}")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (factor, projections)
        } else {
            let row_dim = product_dim(&left_indices)?;
            let cut_dimension = cut_dimension(&states, &operator, child, parent)?;
            let cut_dimension = opposite_dimensions
                .as_ref()
                .map_or(cut_dimension, |dimensions| {
                    cut_dimension.min(dimensions[position])
                });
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
            let (factor, cap) = if sketch_options.rtol.is_none() {
                probes.extend_to(site_max_width)?;
                let (sketch, _, _) = sum_sketches(terms.len(), ops, |term| {
                    let (environment, batch) =
                        environments[term].batch(parent, child, site_max_width, &probes, ops)?;
                    tree_sketch(&sources[term], &environment, &batch, ops)
                        .map(|sketch| (sketch, batch))
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "contract_src: tree batched sketch for {:?}->{:?} failed: {error}",
                                child,
                                parent
                            )
                        })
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
                        probes.extend_to(environments[0].width_after_request(start, width)?)?;
                        sum_sketches(terms.len(), ops, |term| {
                            let (environment, batch) = environments[term]
                                .request(parent, child, start, width, &probes, ops)?;
                            tree_sketch(&sources[term], &environment, &batch, ops)
                                .map(|sketch| (sketch, batch))
                                .map_err(|error| {
                                    anyhow::anyhow!(
                                        "contract_src: tree sketch for {:?}->{:?} failed: {error}",
                                        child,
                                        parent
                                    )
                                })
                        })
                    },
                    &mut cancellation,
                    ops,
                )?
            };
            for cache in &mut environments {
                cache.release(position + 1);
            }
            let projections =
                project_terms_using(&sources, &factor, &cap, ops).map_err(|error| {
                    anyhow::anyhow!(
                        "contract_src: tree projection for {child:?}->{parent:?} failed: {error}"
                    )
                })?;
            (factor, projections)
        };

        result_tensors.insert(child.clone(), factor);
        for (term, projection) in projected.iter_mut().zip(projections) {
            term.entry(parent.clone()).or_default().push(projection);
        }
    }

    let root_pairs = node_pairs(&terms, center)?;
    let root_tensor = sum_centers(terms.len(), &mut cancellation, ops, |term| {
        let (root_a, root_b) = root_pairs[term];
        let children = projected[term].get(center).map(Vec::as_slice);
        contract_components_using(&site_factors(root_a, root_b, children), None, ops)
            .map_err(|error| anyhow::anyhow!("contract_src: projected local merge: {error}"))
    })?;
    verify_center(
        &root_tensor,
        &cancellation,
        src_options,
        check.as_ref(),
        ops,
    )?;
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

    // Recorded first, so that the truncation does not repeat these QRs (#1888).
    mark_result_canonical(&mut result, center, &edges)?;
    if src_options.final_svd {
        ops.truncate(
            &mut result,
            center,
            svd_policy,
            max_bond_dim,
            "contract_src: tree final truncate",
        )?;
    }
    Ok(result)
}

/// Environments of all directed edges for one pair of networks.
///
/// The cache holds only data of this pair. The probes and the numerical
/// operations are arguments of [`Self::request`] and [`Self::batch`], so several
/// caches can read the same probes. The owner of the probes extends them first:
/// to [`Self::width_after_request`], or to the width asked of [`Self::batch`].
struct EnvironmentCache<'a, T, V>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    tn: &'a TreeTN<T, V>,
    edges: &'a [(V, V)],
    nodes: &'a [V],
    local: &'a FxHashMap<V, (&'a T, &'a T)>,
    outputs: &'a FxHashMap<V, Vec<T::Index>>,
    batched_environments: FxHashMap<usize, BatchedEnvironment<T, V>>,
    batch_size: usize,
    segments: Vec<EnvironmentSegment<T, V>>,
    segment_total_width: usize,
    /// How many of `edges` the sweep has passed; see [`Self::release`].
    passed: usize,
    /// Set if the cache stores only part of the environments.
    partial: Option<PartialStorage<'a, V>>,
    /// Probe columns this cache materialized, read only by the incremental
    /// growth test; production builds carry no counter.
    #[cfg(test)]
    columns_computed: usize,
}

/// Rule for a cache that does not store all environments.
///
/// It stores the environments towards the nodes whose depth is a multiple of
/// `stride`, the environment of the edge in work, and the upward messages into
/// nodes with several children, which are the side branches of an environment.
/// The others are computed again from the nearest stored one above.
struct PartialStorage<'a, V> {
    stride: usize,
    depths: &'a FxHashMap<V, usize>,
    parents: FxHashMap<&'a V, &'a V>,
}

impl<'a, T, V> EnvironmentCache<'a, T, V>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    fn new(
        tn: &'a TreeTN<T, V>,
        edges: &'a [(V, V)],
        nodes: &'a [V],
        local: &'a FxHashMap<V, (&'a T, &'a T)>,
        outputs: &'a FxHashMap<V, Vec<T::Index>>,
        batch_size: usize,
    ) -> Self {
        Self {
            tn,
            edges,
            nodes,
            local,
            outputs,
            batched_environments: FxHashMap::default(),
            batch_size: batch_size.max(1),
            segments: Vec::new(),
            segment_total_width: 0,
            passed: 0,
            partial: None,
            #[cfg(test)]
            columns_computed: 0,
        }
    }

    /// Store only part of the environments if `stride` is given; see
    /// [`PartialStorage`]. `depths` are the ones of [`edge_depths`].
    fn with_stride(mut self, stride: Option<usize>, depths: &'a FxHashMap<V, usize>) -> Self {
        self.partial = stride.map(|stride| PartialStorage {
            stride,
            depths,
            parents: self.edges.iter().map(|(c, p)| (c, p)).collect(),
        });
        self
    }

    /// Return the batched complement environment for one edge at `width`.
    ///
    /// The exact-width entry is the edge last served at that width; any other
    /// edge falls through to [`Self::request`], which reads the cached
    /// segments instead of recomputing anything.
    fn batch<R>(
        &mut self,
        parent: &V,
        child: &V,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<(T, T::Index)> {
        if width == 0 {
            anyhow::bail!("contract_src: tree environment batch must be non-empty");
        }
        if self.partial.is_some() {
            if self.segment_total_width < width {
                let next_start = self.segment_total_width;
                self.grow_segment(next_start, width - next_start, probes, ops)?;
            }
            return self.request(parent, child, 0, width, probes, ops);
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
            self.grow_segment(next_start, width - next_start, probes, ops)?;
        }
        let (environment, batch) = self.request(parent, child, 0, width, probes, ops)?;
        self.batched_environments
            .insert(width, (batch.clone(), edge, environment.clone()));
        Ok((environment, batch))
    }

    /// Compute one new segment covering `[start, start + width)`'s
    /// per-edge environment tensors, without ever materializing a
    /// per-column (`width == 1`) representation.
    fn grow_segment<R>(
        &mut self,
        start: usize,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<()> {
        #[cfg(test)]
        {
            self.columns_computed += width;
        }
        let next_total_width = self
            .segment_total_width
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: tree cached width overflows"))?;
        let batch = T::Index::new_link(width)?;
        if self.partial.is_some() {
            let mut messages = self.side_messages(start, width, &batch, probes, ops)?;
            if self.passed > 0 {
                self.keep_unpassed([&mut messages]);
            }
            self.segments.push((start, width, batch, messages));
            self.segment_total_width = next_total_width;
            return Ok(());
        }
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
                        probes,
                        start,
                        width,
                        &batch,
                        ops,
                    )?,
                ))
            })
            .collect::<Result<FxHashMap<_, _>>>()?;
        // `directed_messages_batched` contracts every message via
        // `contract_retaining_using(&factors, batch, ops)`, which explicitly keeps
        // `batch` in the result -- every tensor in `directed` carries this
        // exact `batch` index, so it is safe to store and hand back later
        // without re-deriving it from any one tensor's own index list.
        let mut directed = directed_messages_batched_from_factors(
            self.tn,
            self.edges,
            &self.edges[self.passed..],
            self.local,
            &probe_batches,
            &batch,
            ops,
        )?;
        if self.passed > 0 {
            self.keep_unpassed([&mut directed]);
        }
        self.segments.push((start, width, batch, directed));
        self.segment_total_width = next_total_width;
        Ok(())
    }

    fn is_root(&self, node: &V) -> bool {
        self.edges.last().is_some_and(|(_, root)| root == node)
    }

    /// Upward messages of one new segment that a partial cache stores.
    fn side_messages<R>(
        &self,
        start: usize,
        width: usize,
        batch: &T::Index,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<DirectedEnvironment<T, V>> {
        let mut children = FxHashMap::<&V, Vec<&V>>::default();
        for (child, parent) in self.edges {
            children.entry(parent).or_default().push(child);
        }
        let mut messages = DirectedEnvironment::default();
        for (child, parent) in self.edges {
            // An only child is a side branch of no environment. Its message was
            // needed for the message above it at most.
            if children[parent].len() > 1 || !self.is_root(parent) {
                let message =
                    self.message(child, parent, start, width, batch, &messages, probes, ops)?;
                messages.insert((child.clone(), parent.clone()), message);
            }
            if let Some([only]) = children.get(child).map(Vec::as_slice) {
                messages.remove(&((*only).clone(), child.clone()));
            }
        }
        Ok(messages)
    }

    /// One message of a partial cache for the columns `[start, start + width)`.
    // INVARIANT: the arguments select one message of one segment.
    #[allow(clippy::too_many_arguments)]
    fn message<R>(
        &self,
        from: &V,
        to: &V,
        start: usize,
        width: usize,
        batch: &T::Index,
        messages: &DirectedEnvironment<T, V>,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<T> {
        let site_outputs = self
            .outputs
            .get(from)
            .ok_or_else(|| anyhow::anyhow!("contract_src: output list is missing"))?;
        let probe_batch =
            probe_batch_tensors_using::<T, R>(site_outputs, probes, start, width, batch, ops)?;
        directed_message(
            self.tn,
            from,
            to,
            self.local,
            &probe_batch,
            batch,
            messages,
            ops,
        )
    }

    /// Drop what the edges from position `passed` on, the rest of the sweep, no
    /// longer read (#1917).
    ///
    /// Segments that grow afterwards store no more than that either. Computing
    /// one still needs the upward messages of passed edges for a moment.
    fn release(&mut self, passed: usize) {
        self.passed = passed;
        let mut segments = std::mem::take(&mut self.segments);
        self.keep_unpassed(segments.iter_mut().map(|segment| &mut segment.3));
        self.segments = segments;
        self.batched_environments.clear();
    }

    /// Keep in `segments` only what the edges that are not passed read.
    ///
    /// A full cache reads only their environments: its upward messages were
    /// needed to compute these. A partial cache computes environments later and
    /// also reads the side branches at their parents.
    fn keep_unpassed<'s>(
        &self,
        segments: impl IntoIterator<Item = &'s mut DirectedEnvironment<T, V>>,
    ) where
        T: 's,
        V: 's,
    {
        let later = &self.edges[self.passed..];
        let environments = later
            .iter()
            .map(|(child, parent)| (parent, child))
            .collect::<FxHashSet<_>>();
        let branching = later
            .iter()
            .filter(|_| self.partial.is_some())
            .map(|(_, parent)| parent)
            .collect::<FxHashSet<_>>();
        for messages in segments {
            messages.retain(|(from, to), _| {
                environments.contains(&(from, to)) || branching.contains(to)
            });
        }
    }

    /// Make a partial cache hold the environment `parent -> child` for all
    /// columns below `end`.
    fn compute_environment<R>(
        &mut self,
        parent: &V,
        child: &V,
        end: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<()> {
        let edge = (parent.clone(), child.clone());
        for position in 0..self.segments.len() {
            let mut segment = std::mem::take(&mut self.segments[position].3);
            let (start, width, batch, _) = &self.segments[position];
            if *start < end {
                self.extend_downward(&edge, *start, *width, batch, &mut segment, probes, ops)?;
            }
            self.segments[position].3 = segment;
        }
        Ok(())
    }

    /// Compute the environment `edge` of one segment from the nearest stored
    /// environment above it.
    // INVARIANT: the arguments are one segment and the shared schedule.
    #[allow(clippy::too_many_arguments)]
    fn extend_downward<R>(
        &self,
        edge: &(V, V),
        start: usize,
        width: usize,
        batch: &T::Index,
        messages: &mut DirectedEnvironment<T, V>,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<()> {
        let Some(partial) = &self.partial else {
            return Ok(());
        };
        let mut missing = Vec::new();
        let mut next = Some(edge.clone());
        while let Some(edge) = next.take_if(|edge| !messages.contains_key(edge)) {
            next = partial
                .parents
                .get(&edge.0)
                .map(|above| ((*above).clone(), edge.0.clone()));
            missing.push(edge);
        }
        let mut temporary = None;
        for (from, to) in missing.into_iter().rev() {
            let message = self.message(&from, &to, start, width, batch, messages, probes, ops)?;
            if let Some(used) = temporary.take() {
                messages.remove(&used);
            }
            let stored = partial
                .depths
                .get(&to)
                .is_some_and(|depth| depth.is_multiple_of(partial.stride));
            let key = (from, to);
            if !stored && key != *edge {
                temporary = Some(key.clone());
            }
            messages.insert(key, message);
        }
        Ok(())
    }

    /// Number of columns the cache holds after [`Self::request`] for
    /// `[start, start + width)`, and so the width the probes need for it.
    fn width_after_request(&self, start: usize, width: usize) -> Result<usize> {
        width_after_request(self.segment_total_width, self.batch_size, start, width)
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
    /// segment directly; see [`batch_range_from_segments`] for the others.
    fn request<R>(
        &mut self,
        parent: &V,
        child: &V,
        start: usize,
        width: usize,
        probes: &ProbeBank<T::Index, R>,
        ops: &dyn SrcOps<T>,
    ) -> Result<(T, T::Index)> {
        if width == 0 {
            anyhow::bail!("contract_src: tree environment request must be non-empty");
        }
        let requested_end = start
            .checked_add(width)
            .ok_or_else(|| anyhow::anyhow!("contract_src: requested tree probe range overflows"))?;
        while self.segment_total_width < requested_end {
            let next_start = self.segment_total_width;
            let next_width = next_segment_width(next_start, self.batch_size, requested_end);
            self.grow_segment(next_start, next_width, probes, ops)?;
        }

        if self.partial.is_some() {
            self.compute_environment(parent, child, requested_end, probes, ops)?;
        }
        let edge = (parent.clone(), child.clone());
        let segments = self
            .segments
            .iter()
            .take_while(|segment| segment.0 < requested_end)
            .map(|(_, _, batch, environments)| {
                let environment = environments.get(&edge).ok_or_else(|| {
                    anyhow::anyhow!(
                        "contract_src: cached segment environment is missing for {parent:?}->{child:?}"
                    )
                })?;
                Ok((environment, batch))
            })
            .collect::<Result<Vec<_>>>()?;
        batch_range_from_segments(segments, start, width, ops).map_err(|error| {
            anyhow::anyhow!(
                "contract_src: {parent:?}->{child:?} segment request [{start}, {requested_end}) failed: {error}"
            )
        })
    }
}

/// The local pair `(X_p, A)` of every term at `node`.
fn node_pairs<'a, T, V>(
    terms: &[FxHashMap<V, (&'a T, &'a T)>],
    node: &V,
) -> Result<Vec<(&'a T, &'a T)>>
where
    V: Hash + Eq,
{
    terms
        .iter()
        .map(|local| {
            local
                .get(node)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("contract_src: local tensors are missing"))
        })
        .collect()
}

/// Sketch of one term at one edge: its local factors times its environment.
fn tree_sketch<T: TensorLike>(
    source: &[&T],
    environment: &T,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<T> {
    let mut factors = source.to_vec();
    factors.push(environment);
    contract_retaining_using(&factors, batch, ops)
}

/// Output dimensions on the side opposite each child subtree.
fn opposite_output_dimensions<V: Eq + Hash>(
    edges: &[(V, V)],
    root: &V,
    output_dimensions: &FxHashMap<&V, usize>,
) -> Vec<usize> {
    // DFS postorder makes each subtree a contiguous interval ending at its
    // child endpoint. Multiply the dimensions before and after that interval.
    // These are width bounds, so saturation preserves all representable caps.
    let mut suffix = output_dimensions[root];
    let mut dimensions = vec![(1, 1); edges.len()];
    for ((child, _), (local_dimension, after_subtree)) in edges.iter().zip(&mut dimensions).rev() {
        *local_dimension = output_dimensions[child];
        *after_subtree = suffix;
        suffix = suffix.saturating_mul(*local_dimension);
    }

    let mut prefix = 1_usize;
    let mut before_subtrees = FxHashMap::default();
    edges
        .iter()
        .zip(dimensions)
        .map(|((child, parent), (local_dimension, after_subtree))| {
            let before_subtree = before_subtrees.remove(child).unwrap_or(prefix);
            before_subtrees.entry(parent).or_insert(before_subtree);
            prefix = prefix.saturating_mul(local_dimension);
            before_subtree.saturating_mul(after_subtree)
        })
        .collect()
}

/// Largest rank of the summed product at one edge: the ranks of the terms add.
fn cut_dimension<T, V>(
    states: &[TreeTN<T, V>],
    operator: &TreeTN<T, V>,
    child: &V,
    parent: &V,
) -> Result<usize>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    states.iter().try_fold(0usize, |sum, state| {
        let (bond_a, bond_b) = edge_bonds(state, operator, child, parent)?;
        bond_a
            .dim()
            .checked_mul(bond_b.dim())
            .and_then(|dimension| sum.checked_add(dimension))
            .ok_or_else(|| anyhow::anyhow!("contract_src: tree cut dimension overflow"))
    })
}

/// Distance from the root to the child of every rooted edge, by child.
/// `edges` are `(child, parent)` pairs with children before their parents.
fn edge_depths<V: Clone + Hash + Eq>(edges: &[(V, V)]) -> FxHashMap<V, usize> {
    let mut depths = FxHashMap::default();
    for (child, parent) in edges.iter().rev() {
        let depth = depths.get(parent).copied().unwrap_or(0) + 1;
        depths.insert(child.clone(), depth);
    }
    depths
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

/// The upward messages of all `edges` and the downward ones of `later`, a tail
/// of `edges`. The edges above an edge of `later` are in `later` too.
fn directed_messages_batched_from_factors<T, V>(
    tn: &TreeTN<T, V>,
    edges: &[(V, V)],
    later: &[(V, V)],
    local: &FxHashMap<V, (&T, &T)>,
    probe_batches: &FxHashMap<V, Vec<T>>,
    batch: &T::Index,
    ops: &dyn SrcOps<T>,
) -> Result<DirectedEnvironment<T, V>>
where
    T: TensorLike,
    T::Index: IndexLike + Clone + Hash + Eq,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let mut messages = FxHashMap::with_capacity_and_hasher(edges.len() * 2, Default::default());
    let upward = edges.iter().map(|(child, parent)| (child, parent));
    let downward = later.iter().rev().map(|(child, parent)| (parent, child));
    for (from, to) in upward.chain(downward) {
        let probes = probe_batches
            .get(from)
            .ok_or_else(|| anyhow::anyhow!("contract_src: probe batch is missing"))?;
        let message = directed_message(tn, from, to, local, probes, batch, &messages, ops)?;
        messages.insert((from.clone(), to.clone()), message);
    }
    Ok(messages)
}

/// The message `from -> to`: the probed pair at `from` with the messages from
/// all its other neighbors, which must be in `messages`.
// INVARIANT: the arguments are one node's local data and the shared schedule.
#[allow(clippy::too_many_arguments)]
fn directed_message<T, V>(
    tn: &TreeTN<T, V>,
    from: &V,
    to: &V,
    local: &FxHashMap<V, (&T, &T)>,
    probes: &[T],
    batch: &T::Index,
    messages: &DirectedEnvironment<T, V>,
    ops: &dyn SrcOps<T>,
) -> Result<T>
where
    T: TensorLike,
    V: Clone + Hash + Eq + Send + Sync + std::fmt::Debug,
{
    let (tensor_a, tensor_b) = local
        .get(from)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("contract_src: local tensors are missing"))?;
    let mut factors = Vec::with_capacity(2 + probes.len() + 4);
    let local_pair;
    if probes.is_empty() && tn.site_index_network().neighbors(from).count() == 1 {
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
    for neighbor in tn.site_index_network().neighbors(from) {
        if &neighbor == to {
            continue;
        }
        let message = messages
            .get(&(neighbor.clone(), from.clone()))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "contract_src: batched message is missing for {neighbor:?}->{from:?}"
                )
            })?;
        factors.push(message);
    }
    contract_retaining_using(&factors, batch, ops)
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
