//! Adaptive internal-edge recutting for candidate-matrix requests (#1859).
//!
//! When a caller splits a tree on an edge with little or no Cartesian
//! compression (for example a `1 x N` or `2 x N` leaf split), routing all `N`
//! candidates through that edge can push fresh, cross-batch-volatile keys
//! through the widest interior bonds and thrash the shared message cache.
//! This module scores candidate edge cuts with the evaluator's count model,
//! tracks cross-batch site volatility across calls, and evaluates recut
//! requests by deduplicating directed-edge keys before chunking.

use super::*;

/// Maximum assembled entries per block when re-cutting a candidate request
/// across an internal edge, keeping scratch memory bounded on large requests.
const CANDIDATE_RECUT_BLOCK_ENTRIES: usize = 4_096;

/// Sample cap when scoring candidate cut edges for very large requests.
const CANDIDATE_RECUT_SAMPLE_CAP: usize = 2_048;

/// Require a clear cost win before switching away from the caller's edge.
const CANDIDATE_RECUT_HYSTERESIS: f64 = 0.75;

/// Warm-cut fast path: reuse the last chosen cut without re-scoring when both
/// sides are 100% cached or one side is 100% cached and the other has only a
/// single distinct key (the minimum possible for a volatile side).
const CANDIDATE_WARM_OTHER_MAX_KEYS: usize = 1;

/// Upper bound on the ski-rental multiplier applied to cross-batch-volatile
/// directed edges when comparing one-time cache fill against recurring work.
const CANDIDATE_VOLATILE_WEIGHT_CAP: usize = 256;

/// Last recut edge chosen for a caller split edge, reused on the warm-cut fast
/// path only when the caller repeats the same undirected split edge.
#[derive(Clone, Debug)]
pub(super) struct LastCandidateCut<V> {
    caller_edge: (V, V),
    cut_edge: (V, V),
}

#[cfg(test)]
impl<V> LastCandidateCut<V> {
    pub(super) fn caller_edge(&self) -> &(V, V) {
        &self.caller_edge
    }
}

/// Tracks which sites change across `evaluate_candidates_cached` calls so
/// multi-batch sweeps distinguish stable subtrees (cached once) from volatile
/// subtrees (recomputed on every batch).
#[derive(Clone, Debug)]
pub(super) struct CandidateSiteVolatility {
    prev_constant: Vec<Option<usize>>,
    volatile_sites: Vec<bool>,
    volatile_batches: usize,
    initialized: bool,
}

impl CandidateSiteVolatility {
    pub(super) fn new(n_indices: usize) -> Self {
        Self {
            prev_constant: vec![None; n_indices],
            volatile_sites: vec![false; n_indices],
            volatile_batches: 0,
            initialized: false,
        }
    }

    /// Inspects a strided sample of at most ~513 candidates per side (always
    /// including the first and last selected entry) to detect sites that are
    /// constant within a batch but change across batches. Because this is a
    /// bounded-cost heuristic used only for cut-edge scoring, an unsampled
    /// variation can at worst affect cut selection and never scalar accuracy.
    pub(super) fn observe(
        &mut self,
        left: CandidateSide<'_>,
        left_selected: &[usize],
        right: CandidateSide<'_>,
        right_selected: &[usize],
    ) {
        let n_indices = self.prev_constant.len();
        let mut cur_constant = vec![None; n_indices];
        for (side, selected) in [(left, left_selected), (right, right_selected)] {
            if selected.is_empty() {
                continue;
            }
            let step = (selected.len() / 512).max(1);
            let first = &side.candidates[selected[0]];
            for (local_idx, &site) in side.sites.iter().enumerate() {
                let expected = first[local_idx];
                let mut constant = true;
                let mut pos = step;
                while pos < selected.len() {
                    if side.candidates[selected[pos]][local_idx] != expected {
                        constant = false;
                        break;
                    }
                    pos += step;
                }
                if constant
                    && selected
                        .last()
                        .is_some_and(|&last| side.candidates[last][local_idx] != expected)
                {
                    constant = false;
                }
                if constant {
                    cur_constant[site] = Some(expected);
                }
            }
        }
        if !self.initialized {
            self.prev_constant = cur_constant;
            self.initialized = true;
            return;
        }
        let mut changed = false;
        for ((prev_slot, volatile_slot), cur) in self
            .prev_constant
            .iter_mut()
            .zip(&mut self.volatile_sites)
            .zip(cur_constant)
        {
            if let Some(prev) = *prev_slot {
                if cur != Some(prev) {
                    *volatile_slot = true;
                    changed = true;
                }
            }
            *prev_slot = cur;
        }
        if changed {
            self.volatile_batches = self.volatile_batches.saturating_add(1);
        }
    }
}

impl<'a, V> TreeTNCachedEvaluator<'a, V>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    /// Evaluates a candidate request across a cheaper internal tree edge when
    /// the caller's edge would push far more work (or volatile, uncached work)
    /// through wider bonds than re-cutting elsewhere in the tree.
    ///
    /// Returns `Ok(None)` when the caller's edge `(from, to)` should be used
    /// directly (genuine two-sided candidate matrices or when `(from, to)` is
    /// already competitive).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_evaluate_candidates_via_recut(
        &mut self,
        from: &V,
        to: &V,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        left_selected: &[usize],
        right_selected: &[usize],
        request: Option<&[(usize, usize)]>,
        n_entries: usize,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Option<Vec<CachedScalar>>> {
        if self.plan.inner.sorted_node_names.len() < 3 {
            return Ok(None);
        }
        let n_left = left_selected.len();
        let n_right = right_selected.len();
        // Genuine two-sided candidate matrices (many candidates on both sides
        // with large Cartesian compression) belong on the caller's split edge.
        if n_entries > 8usize.saturating_mul(n_left.saturating_add(n_right))
            && n_left.min(n_right) > 4
        {
            return Ok(None);
        }

        let n_indices = self.layout().n_indices;
        let same_undirected = |a: &V, b: &V, c: &V, d: &V| (a == c && b == d) || (a == d && b == c);

        // Assemble once when the whole request fits a single recut block so the
        // warm-cut probe, edge scoring, and evaluation all share the buffer.
        let mut assembled_all: Option<Vec<usize>> = None;

        // Warm-cut fast path: if the caller repeats the same split edge and the
        // previous recut edge still has one side completely cached and the other
        // side tiny, reuse it without re-scoring.
        if n_entries <= CANDIDATE_RECUT_BLOCK_ENTRIES {
            if let Some(last) = self.last_candidate_cut.clone() {
                let (u, v) = last.cut_edge;
                if same_undirected(&last.caller_edge.0, &last.caller_edge.1, from, to)
                    && !same_undirected(&u, &v, from, to)
                {
                    let data = assemble_candidate_points(
                        n_indices,
                        left,
                        right,
                        left_selected,
                        right_selected,
                        request,
                        0..n_entries,
                    );
                    let shape = [n_indices, n_entries];
                    let values =
                        ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
                    let u_batch = self.build_directed_assignment_batch(&u, &v, values)?;
                    let v_batch = self.build_directed_assignment_batch(&v, &u, values)?;
                    let u_warm = self
                        .message_caches
                        .get(&(u.clone(), v.clone()))
                        .is_some_and(|cache| {
                            cache.key_count() > 0
                                && u_batch.keys.iter().all(|key| cache.contains(key))
                        });
                    let v_warm = self
                        .message_caches
                        .get(&(v.clone(), u.clone()))
                        .is_some_and(|cache| {
                            cache.key_count() > 0
                                && v_batch.keys.iter().all(|key| cache.contains(key))
                        });
                    let fast_reuse = (u_warm && v_warm)
                        || (u_warm && v_batch.keys.len() <= CANDIDATE_WARM_OTHER_MAX_KEYS)
                        || (v_warm && u_batch.keys.len() <= CANDIDATE_WARM_OTHER_MAX_KEYS);
                    if fast_reuse {
                        let out = self.evaluate_assembled_edge_cut(
                            &u,
                            &v,
                            values,
                            Some((u_batch, v_batch)),
                            kind,
                            parallelism,
                            route,
                        )?;
                        return Ok(Some(out));
                    }
                    assembled_all = Some(data);
                }
            }
        }

        // Build the sample points used by the edge-cut cost model.
        if n_entries <= CANDIDATE_RECUT_BLOCK_ENTRIES {
            let data = match assembled_all.take() {
                Some(data) => data,
                None => assemble_candidate_points(
                    n_indices,
                    left,
                    right,
                    left_selected,
                    right_selected,
                    request,
                    0..n_entries,
                ),
            };
            let shape = [n_indices, n_entries];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            let Some((u, v)) = self.choose_candidate_cut_edge(from, to, values, n_entries)? else {
                return Ok(None);
            };
            self.last_candidate_cut = Some(LastCandidateCut {
                caller_edge: (from.clone(), to.clone()),
                cut_edge: (u.clone(), v.clone()),
            });
            let out = self.evaluate_candidates_via_edge_cut(
                &u,
                &v,
                left,
                right,
                left_selected,
                right_selected,
                request,
                n_entries,
                Some(data),
                kind,
                parallelism,
                route,
            )?;
            return Ok(Some(out));
        }

        // Strided sample across the full request, bounded by CANDIDATE_RECUT_SAMPLE_CAP.
        let step = n_entries.div_ceil(CANDIDATE_RECUT_SAMPLE_CAP);
        let sample_iter = (0..n_entries).step_by(step);
        let sample_len = sample_iter.len();
        let data = assemble_candidate_points(
            n_indices,
            left,
            right,
            left_selected,
            right_selected,
            request,
            sample_iter,
        );
        let shape = [n_indices, sample_len];
        let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
        let Some((u, v)) = self.choose_candidate_cut_edge(from, to, values, n_entries)? else {
            return Ok(None);
        };
        self.last_candidate_cut = Some(LastCandidateCut {
            caller_edge: (from.clone(), to.clone()),
            cut_edge: (u.clone(), v.clone()),
        });
        let out = self.evaluate_candidates_via_edge_cut(
            &u,
            &v,
            left,
            right,
            left_selected,
            right_selected,
            request,
            n_entries,
            None,
            kind,
            parallelism,
            route,
        )?;
        Ok(Some(out))
    }

    /// Scores every tree edge as an edge cut for the sampled request points,
    /// combining uncached stable contraction work, cross-batch-volatile
    /// recurring contraction work, and dot-product assembly cost.
    ///
    /// Returns `Ok(Some((u, v)))` only when a different edge `{u, v} != {from, to}`
    /// clearly beats the caller's edge (or fits the cache budget when the caller
    /// edge exceeds it).
    fn choose_candidate_cut_edge(
        &self,
        from: &V,
        to: &V,
        sample_values: ColMajorArrayRef<'_, usize>,
        n_entries: usize,
    ) -> Result<Option<(V, V)>> {
        let sampled = centre_choice::sample_edges(
            self.tree,
            &self.plan.inner,
            sample_values,
            self.batch_point_limit,
        )?;
        let names = &self.plan.inner.sorted_node_names;
        let sample_len = sample_values.shape()[1].max(1);
        let scale = n_entries as f64 / sample_len as f64;
        let bond_product: Vec<f64> = sampled
            .neighbors
            .iter()
            .enumerate()
            .map(|(u, list)| {
                list.iter()
                    .map(|&p| sampled.edges[sampled.edge_of[&(u, p)]].bond)
                    .product()
            })
            .collect();

        let cache_budget = self.options.message_cache_max_bytes;
        // `w_volatile` charges cross-batch-volatile work as recurring: 1 + 8 per volatile batch, capped.
        let w_volatile = if cache_budget == 0 || self.candidate_volatility.volatile_batches == 0 {
            1.0
        } else {
            (1usize
                .saturating_add(8usize.saturating_mul(self.candidate_volatility.volatile_batches)))
            .min(CANDIDATE_VOLATILE_WEIGHT_CAP) as f64
        };
        let scalar_bytes = std::mem::size_of::<CachedScalar>() as f64;
        let volatile_sites = &self.candidate_volatility.volatile_sites;
        let directed_layouts = self.directed_component_layouts();

        // per_edge[e] = [stable_uncached_work, volatile_work, cache_bytes]
        let per_edge: Vec<[f64; 3]> = sampled
            .edges
            .iter()
            .map(|e| {
                let u_name = &names[e.from];
                let v_name = &names[e.to];
                // A sample that is at least 0.9 distinct is taken to keep growing, so scale it up.
                let distinct = if sample_len == n_entries {
                    e.distinct
                } else if e.distinct >= 0.9 * sample_len as f64 {
                    (e.distinct * scale).min(n_entries as f64)
                } else {
                    e.distinct
                };
                // `sampled.edges` contains both directed orientations `(u, v)`
                // and `(v, u)` independently, so each direction tests only the
                // subtree sites on its own `from` side.
                let is_volatile = directed_layouts
                    .get(&(u_name.clone(), v_name.clone()))
                    .is_some_and(|layout| {
                        layout
                            .layout
                            .input_positions
                            .iter()
                            .any(|&site| volatile_sites.get(site).copied().unwrap_or(false))
                    });
                let bytes = distinct * e.bond * scalar_bytes;
                if is_volatile {
                    [0.0, distinct * bond_product[e.from], bytes]
                } else {
                    let cached = if cache_budget == 0 {
                        0.0
                    } else {
                        self.message_caches
                            .get(&(u_name.clone(), v_name.clone()))
                            .map_or(0.0, |cache| cache.key_count() as f64)
                    };
                    let uncached = (distinct - cached).max(0.0);
                    [uncached * bond_product[e.from], 0.0, bytes]
                }
            })
            .collect();

        let toward =
            centre_choice::sums_toward_each_node(&sampled.neighbors, &sampled.edge_of, &per_edge)?;

        let budget_f = cache_budget as f64;
        let n_entries_f = n_entries as f64;
        let is_caller = |u: usize, v: usize| {
            (&names[u] == from && &names[v] == to) || (&names[u] == to && &names[v] == from)
        };

        let mut caller_candidate: Option<(f64, bool)> = None;
        let mut best_fit: Option<(f64, usize, usize)> = None;
        let mut best_any: Option<(f64, usize, usize)> = None;

        for (u, list) in sampled.neighbors.iter().enumerate() {
            for &v in list {
                if u >= v {
                    continue;
                }
                let e_uv = sampled.edge_of[&(u, v)];
                let bond = sampled.edges[e_uv].bond;
                if bond == 0.0 {
                    continue;
                }
                let stable_work = toward[u][0] + per_edge[e_uv][0];
                let volatile_work = toward[u][1] + per_edge[e_uv][1];
                let bytes = toward[u][2] + per_edge[e_uv][2];
                let caller = is_caller(u, v);
                let assembly = centre_choice::weights::CENTRE * n_entries_f * bond
                    + if caller {
                        0.0
                    } else {
                        centre_choice::weights::KEY * n_entries_f * 2.0
                    };
                let cost = stable_work + w_volatile * volatile_work + assembly;
                let fits = cache_budget == 0 || bytes <= budget_f;
                if caller {
                    caller_candidate = Some((cost, fits));
                }
                if fits && best_fit.is_none_or(|(best_cost, _, _)| cost < best_cost) {
                    best_fit = Some((cost, u, v));
                }
                if best_any.is_none_or(|(best_cost, _, _)| cost < best_cost) {
                    best_any = Some((cost, u, v));
                }
            }
        }

        let Some((best_cost, best_u, best_v, best_fits)) = best_fit
            .map(|(c, u, v)| (c, u, v, true))
            .or_else(|| best_any.map(|(c, u, v)| (c, u, v, false)))
        else {
            return Ok(None);
        };
        if is_caller(best_u, best_v) {
            return Ok(None);
        }
        let Some((caller_cost, caller_fits)) = caller_candidate else {
            return Ok(Some((names[best_u].clone(), names[best_v].clone())));
        };
        if (best_fits && !caller_fits) || best_cost < CANDIDATE_RECUT_HYSTERESIS * caller_cost {
            Ok(Some((names[best_u].clone(), names[best_v].clone())))
        } else {
            Ok(None)
        }
    }

    /// Evaluates `n_entries` candidate entries across an arbitrary tree edge
    /// `(u, v)` in bounded entry blocks.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_candidates_via_edge_cut(
        &mut self,
        u: &V,
        v: &V,
        left: CandidateSide<'_>,
        right: CandidateSide<'_>,
        left_selected: &[usize],
        right_selected: &[usize],
        request: Option<&[(usize, usize)]>,
        n_entries: usize,
        assembled_all: Option<Vec<usize>>,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let n_indices = self.layout().n_indices;
        if let Some(data) = assembled_all {
            let shape = [n_indices, n_entries];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            return self.evaluate_assembled_edge_cut(u, v, values, None, kind, parallelism, route);
        }
        let mut out = Vec::with_capacity(n_entries);
        for start in (0..n_entries).step_by(CANDIDATE_RECUT_BLOCK_ENTRIES) {
            let end = (start + CANDIDATE_RECUT_BLOCK_ENTRIES).min(n_entries);
            let data = assemble_candidate_points(
                n_indices,
                left,
                right,
                left_selected,
                right_selected,
                request,
                start..end,
            );
            let shape = [n_indices, end - start];
            let values = ColMajorArrayRef::new(&data, &shape).map_err(anyhow::Error::from)?;
            out.extend(self.evaluate_assembled_edge_cut(
                u,
                v,
                values,
                None,
                kind,
                parallelism,
                route,
            )?);
        }
        Ok(out)
    }

    /// Evaluates a block of assembled points across the edge `(u, v)` by
    /// resolving unique directed messages `u -> v` and `v -> u` and forming
    /// per-point dot products.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_assembled_edge_cut(
        &mut self,
        u: &V,
        v: &V,
        values: ColMajorArrayRef<'_, usize>,
        precomputed_batches: Option<(AssignmentBatch, AssignmentBatch)>,
        kind: ScalarKind,
        parallelism: Parallelism<'_>,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let bond_dim = self.candidate_bond_dim(u, v)?;
        let (u_batch, v_batch) = match precomputed_batches {
            Some(batches) => batches,
            None => (
                self.build_directed_assignment_batch(u, v, values)?,
                self.build_directed_assignment_batch(v, u, values)?,
            ),
        };
        let u_columns =
            self.directed_edge_messages_for_points(u, v, values, &u_batch, bond_dim, route)?;
        let v_columns =
            self.directed_edge_messages_for_points(v, u, values, &v_batch, bond_dim, route)?;
        let n_points = values.shape()[1];
        let u_map = &u_batch.point_to_assignment;
        let v_map = &v_batch.point_to_assignment;
        let out = match kind {
            ScalarKind::F32 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| match value {
                    CachedScalar::F32(value) => Some(*value),
                    _ => None,
                },
            )?
            .into_iter()
            .map(CachedScalar::F32)
            .collect(),
            ScalarKind::F64 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| value.as_real(),
            )?
            .into_iter()
            .map(CachedScalar::F64)
            .collect(),
            ScalarKind::C32 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| match value {
                    CachedScalar::F32(value) => Some(Complex32::new(*value, 0.0)),
                    CachedScalar::C32(value) => Some(*value),
                    _ => None,
                },
            )?
            .into_iter()
            .map(CachedScalar::C32)
            .collect(),
            ScalarKind::C64 => dot_product_mapped_columns(
                &u_columns,
                &v_columns,
                u_map,
                v_map,
                bond_dim,
                n_points,
                parallelism,
                |value| Some(value.as_complex()),
            )?
            .into_iter()
            .map(CachedScalar::C64)
            .collect(),
        };
        self.last_stats.batched_center_contract_count += 1;
        Ok(out)
    }

    /// Resolves one column per distinct assignment of `edge_batch` for directed
    /// edge `from -> to`, serving all cached keys in one pass and chunking only
    /// distinct cache misses by `batch_point_limit`.
    fn directed_edge_messages_for_points(
        &mut self,
        from: &V,
        to: &V,
        values: ColMajorArrayRef<'_, usize>,
        edge_batch: &AssignmentBatch,
        bond_dim: usize,
        route: &mut CachedEvaluationRoute<'_, '_>,
    ) -> Result<Vec<CachedScalar>> {
        let n_unique = edge_batch.keys.len();
        if n_unique == 0 {
            return Ok(Vec::new());
        }
        let directed = (from.clone(), to.clone());
        let total_scalars = bond_dim.checked_mul(n_unique).ok_or_else(|| {
            anyhow::anyhow!("TreeTNCachedEvaluator: recut message column buffer overflows usize")
        })?;
        let mut columns = vec![CachedScalar::F64(0.0); total_scalars];
        let mut missing_indices = Vec::new();
        let mut hit_count = 0usize;

        #[cfg(feature = "diagnostics")]
        let lookup_started = std::time::Instant::now();
        if self
            .message_caches
            .get(&directed)
            .is_some_and(|cache| cache.key_count() > 0)
        {
            let epoch = self.next_message_cache_epoch();
            let cache = self
                .message_caches
                .get_mut(&directed)
                .ok_or_else(|| anyhow::anyhow!("directed message cache disappeared"))?;
            Self::note_message_cache_use(&mut self.message_cache_order, &directed, cache, epoch);
            ensure!(
                cache.bond_dim == bond_dim,
                "TreeTNCachedEvaluator: cached recut message bond dimension {} does not match edge bond dimension {}",
                cache.bond_dim,
                bond_dim
            );
            for (slot, key) in edge_batch.keys.iter().enumerate() {
                if let Some(pos) = cache.position(key) {
                    let col = cache.checked_column(pos)?;
                    let dst = slot * bond_dim;
                    columns[dst..dst + bond_dim].copy_from_slice(col);
                    hit_count += 1;
                } else {
                    missing_indices.push(slot);
                }
            }
            if hit_count > 0 {
                cache.record_hits(hit_count);
            }
        } else {
            missing_indices.extend(0..n_unique);
        }

        if hit_count > 0 {
            self.last_stats.message_cache_hits += hit_count;
            self.last_stats.directed_message_count += hit_count;
        }
        if missing_indices.is_empty() {
            self.last_stats.batched_message_contract_count += 1;
            #[cfg(feature = "diagnostics")]
            {
                let (name, shape) = self.diagnostic_node(from)?;
                diagnostics::record_guard(
                    &name,
                    shape,
                    diagnostics::PhaseMeasurement {
                        elapsed: lookup_started.elapsed(),
                        hits: hit_count as u64,
                        misses: 0,
                        kernel: Default::default(),
                    },
                );
            }
            return Ok(columns);
        }

        let plan = self.rooted_plan_for_center(to)?;
        self.raw_messages = self.can_use_raw_messages(to)?;
        let n_indices = self.layout().n_indices;
        let chunk_len = self.batch_point_limit.max(1);
        let mut chunk_data = Vec::with_capacity(n_indices * chunk_len.min(missing_indices.len()));
        for chunk in missing_indices.chunks(chunk_len) {
            chunk_data.clear();
            for &slot in chunk {
                let point = edge_batch.first_points[slot];
                let start = point * n_indices;
                chunk_data.extend_from_slice(&values.data()[start..start + n_indices]);
            }
            let shape = [n_indices, chunk.len()];
            let chunk_values =
                ColMajorArrayRef::new(&chunk_data, &shape).map_err(anyhow::Error::from)?;
            let assignments = self.build_message_assignment_batches(&plan, chunk_values)?;
            let mut messages = HashMap::default();
            let message = self.get_or_compute_node_message(
                from,
                chunk_values,
                &plan,
                &assignments,
                &mut messages,
                route,
            )?;
            let batch = assignments.get(from).ok_or_else(|| {
                anyhow::anyhow!(
                    "TreeTNCachedEvaluator: missing recut assignments for {:?}",
                    from
                )
            })?;
            let stacked = match message.raw_values {
                Some(values) => values,
                None => tensor_values_cached(message.tensor.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("TreeTNCachedEvaluator: recut message has no values")
                })?)?,
            };
            ensure_typed_message_storage_shape(
                &stacked,
                message.assignment_index.dim(),
                bond_dim,
                "recut message",
            )?;
            ensure!(
                batch.point_to_assignment.len() == chunk.len(),
                "TreeTNCachedEvaluator: recut assignment count {} does not match chunk length {}",
                batch.point_to_assignment.len(),
                chunk.len()
            );
            for (local_point, &slot) in chunk.iter().enumerate() {
                let assignment = batch.point_to_assignment[local_point];
                let src = assignment * bond_dim;
                let dst = slot * bond_dim;
                columns[dst..dst + bond_dim].copy_from_slice(&stacked[src..src + bond_dim]);
            }
        }
        Ok(columns)
    }
}

/// Assembles global points for an arbitrary exact-size iterator of entry
/// positions in column-major layout (`[n_indices, entries.len()]`).
fn assemble_candidate_points(
    n_indices: usize,
    left: CandidateSide<'_>,
    right: CandidateSide<'_>,
    left_selected: &[usize],
    right_selected: &[usize],
    request: Option<&[(usize, usize)]>,
    entries: impl ExactSizeIterator<Item = usize>,
) -> Vec<usize> {
    let n_left = left_selected.len();
    let mut data = vec![0usize; n_indices * entries.len()];
    for (out_idx, entry) in entries.enumerate() {
        let (li, rj) = match request {
            Some(pairs) => pairs[entry],
            None => (entry % n_left, entry / n_left),
        };
        let base = out_idx * n_indices;
        for (&site, &val) in left.sites.iter().zip(&left.candidates[left_selected[li]]) {
            data[base + site] = val;
        }
        for (&site, &val) in right
            .sites
            .iter()
            .zip(&right.candidates[right_selected[rj]])
        {
            data[base + site] = val;
        }
    }
    data
}

/// Per-point dot products of two unique-column tables indexed by
/// `u_map[p]` and `v_map[p]`, sharded across `parallelism` on whole points.
#[allow(clippy::too_many_arguments)]
fn dot_product_mapped_columns<W>(
    u_columns: &[CachedScalar],
    v_columns: &[CachedScalar],
    u_map: &[usize],
    v_map: &[usize],
    bond_dim: usize,
    n_points: usize,
    parallelism: Parallelism<'_>,
    decode: impl Fn(&CachedScalar) -> Option<W>,
) -> Result<Vec<W>>
where
    W: Copy + Default + std::ops::AddAssign + std::ops::Mul<Output = W> + Send + Sync,
{
    ensure!(
        u_map.len() == n_points && v_map.len() == n_points,
        "recut assignment maps do not match point count {n_points}"
    );
    let decode_all = |columns: &[CachedScalar]| {
        columns
            .iter()
            .map(|value| {
                decode(value).ok_or_else(|| {
                    anyhow::anyhow!("recut message scalar kind does not match the tree")
                })
            })
            .collect::<Result<Vec<W>>>()
    };
    let (u_vals, v_vals) = (decode_all(u_columns)?, decode_all(v_columns)?);
    ensure!(
        bond_dim == 0 || (u_vals.len() % bond_dim == 0 && v_vals.len() % bond_dim == 0),
        "recut message columns are not multiples of bond dimension {bond_dim}"
    );
    let u_cols = u_vals.len().checked_div(bond_dim).unwrap_or(0);
    let v_cols = v_vals.len().checked_div(bond_dim).unwrap_or(0);
    ensure!(
        bond_dim == 0 || (u_map.iter().all(|&a| a < u_cols) && v_map.iter().all(|&a| a < v_cols)),
        "recut assignment index out of bounds"
    );
    run_point_shards(n_points, 1, parallelism, |first, end| {
        (first..end)
            .map(|point| {
                let u_start = u_map[point] * bond_dim;
                let v_start = v_map[point] * bond_dim;
                column_dot(
                    &u_vals[u_start..u_start + bond_dim],
                    &v_vals[v_start..v_start + bond_dim],
                    |value| Some(*value),
                )
            })
            .collect()
    })
}
