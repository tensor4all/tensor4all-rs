//! Automatic centre choice (#1835): a count model of the work one batch costs at
//! every node centre and every edge cut, from a sample of the batch.
//!
//! The evaluator walks the batch in chunks. Per chunk it builds the key of every
//! point on every directed edge toward the centre, looks up the distinct keys of
//! the edges it visits, computes the messages of keys it has not cached, and
//! contracts the centre per point. A message key fixes the keys of every edge
//! behind it, so a key is cached exactly when it was seen in an earlier chunk,
//! whatever the centre. Three numbers per directed edge `e` therefore cost every
//! candidate:
//!
//! - `dbar(e)`: distinct keys of `e` in one chunk (the first);
//! - `g(e)`: distinct keys of `e` in the batch, from a spread sample;
//! - `k(e) = min(chunks, ceil(g(e) / dbar(e)))`: chunks that meet a new key of `e`.
//!
//! An edge cut `(c, m)` is the route of [`EvaluationHint::around`]: the
//! environment of `c`, the message `c -> m`, and one dot product per point; `m`
//! is the smallest neighbour of `c`. A chunk whose keys on both directions of
//! the cut are all cached skips the environment entirely.

use super::*;

/// Relative unit costs of the model, in multiply-adds of a cached message.
///
/// Fitted by non-negative least squares on relative error to the measured
/// evaluation time of every node centre and every edge cut of a three-chain
/// quantics comb (13 and 15 levels, six batch shapes each, 552 timed choices).
/// Halving or doubling any one weight leaves every one of those twelve shapes
/// within 1.1x of the better fixed choice at the top or the leaf.
pub(super) mod weights {
    /// One point's key on one directed edge, built for every edge in every chunk.
    pub(in crate::treetn::cached_evaluator) const KEY: f64 = 53.0;
    /// One distinct key looked up and gathered on a visited edge in one chunk.
    pub(super) const LOOKUP: f64 = 1720.0;
    /// One multiply-add of a message computed for a key not cached yet.
    pub(super) const MESSAGE: f64 = 1.0;
    /// One multiply-add of the per-point centre contraction or cut product.
    pub(in crate::treetn::cached_evaluator) const CENTRE: f64 = 3.6;
}

/// Bounds on the points of the spread sample that estimates each edge's
/// distinct keys: a quarter of the batch, raised to at least 512 and capped at
/// 2048, so that a large batch's sample costs a fraction of one pass over it.
/// A batch no larger than the first chunk plus the clamped size is sampled
/// whole.
const SPREAD_SAMPLE_POINTS: std::ops::RangeInclusive<usize> = 512..=2048;

/// The automatic centre: a node and whether it is read through its edge cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CentreChoice<V> {
    pub(super) node: V,
    pub(super) edge_cut: bool,
    /// Every candidate's predicted message cache exceeded the budget, so the
    /// cheapest one was taken anyway and its messages will be evicted.
    pub(super) over_cache_budget: bool,
}

/// Per directed edge `u -> p`: endpoints, bond dimension, and sample statistics.
pub(super) struct DirectedEdge {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) bond: f64,
    /// Distinct keys in the first chunk.
    pub(super) dbar: f64,
    /// Distinct keys in the batch: exact when the sample is the whole batch.
    pub(super) distinct: f64,
    /// Chunks that meet a key of this edge for the first time.
    pub(super) new_key_chunks: f64,
}

/// Chooses the cheapest node centre or edge cut for `values` under the count
/// model, reading `chunk` points per evaluator chunk.
///
/// Candidates whose predicted message cache exceeds `cache_budget` bytes are
/// skipped unless every candidate does; the choice then records it in
/// [`CentreChoice::over_cache_budget`].
///
/// # Errors
///
/// Returns an error when a site value is out of range for its index or the
/// tree's topology is inconsistent with the plan.
pub(super) fn choose_centre<V>(
    tree: &TreeTN<IdxTensor, V>,
    plan: &CachedEvaluatorPlanInner<V>,
    values: ColMajorArrayRef<'_, usize>,
    chunk: usize,
    cache_budget: usize,
) -> Result<CentreChoice<V>>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    let names = &plan.sorted_node_names;
    let Some(first) = names.first() else {
        bail!("TreeTNCachedEvaluator: cannot choose a centre in an empty tree");
    };
    if names.len() == 1 {
        return Ok(CentreChoice {
            node: first.clone(),
            edge_cut: false,
            over_cache_budget: false,
        });
    }
    let SampledEdges {
        neighbors,
        edges,
        edge_of,
        n_points,
        chunks,
    } = sample_edges(tree, plan, values, chunk)?;

    let bond_product: Vec<f64> = neighbors
        .iter()
        .enumerate()
        .map(|(u, list)| list.iter().map(|&p| edges[edge_of[&(u, p)]].bond).product())
        .collect();
    // The lookups and message work an edge triggers, and the cache it fills,
    // summed over the edges oriented toward each node by one rerooting pass.
    let incoming_dbar = |u: usize, except: Option<usize>| -> f64 {
        neighbors[u]
            .iter()
            .filter(|&&y| Some(y) != except)
            .map(|&y| edges[edge_of[&(y, u)]].dbar)
            .sum()
    };
    let scalar_bytes = std::mem::size_of::<CachedScalar>() as f64;
    let per_edge: Vec<[f64; 3]> = edges
        .iter()
        .map(|e| {
            [
                e.new_key_chunks * incoming_dbar(e.from, Some(e.to)),
                e.distinct * bond_product[e.from],
                e.distinct * e.bond * scalar_bytes,
            ]
        })
        .collect();
    let toward = sums_toward_each_node(&neighbors, &edge_of, &per_edge)?;

    let n = n_points as f64;
    let c_chunks = chunks as f64;
    let others = (names.len() - 1) as f64;
    let candidates = neighbors.iter().enumerate().flat_map(|(c, list)| {
        let [lookups, work, bytes] = toward[c];
        let into_c = incoming_dbar(c, None);
        let node = Candidate {
            cost: weights::KEY * n * others
                + weights::LOOKUP * (c_chunks * into_c + lookups)
                + weights::MESSAGE * work
                + weights::CENTRE * n * bond_product[c],
            edge_cut: false,
            node: c,
            bytes,
        };
        let cut = list.first().map(|&m| {
            let out = &edges[edge_of[&(c, m)]];
            let back = &edges[edge_of[&(m, c)]];
            // Chunks with a new key on either side of the cut take the full
            // route; the rest reuse both cached sides.
            let cold = (out.new_key_chunks + back.new_key_chunks).clamp(1.0, c_chunks) / c_chunks;
            let fresh = out.new_key_chunks / c_chunks;
            let keys_built =
                n * (2.0 * (1.0 - cold) + cold * others + fresh * others + (cold - fresh));
            let looked_up = (1.0 - cold) * c_chunks * (out.dbar + back.dbar)
                + cold * c_chunks * (into_c + out.dbar)
                + lookups
                + out.new_key_chunks * incoming_dbar(c, Some(m));
            Candidate {
                cost: weights::KEY * keys_built
                    + weights::LOOKUP * looked_up
                    + weights::MESSAGE * (work + out.distinct * bond_product[c])
                    + weights::CENTRE * n * out.bond,
                edge_cut: true,
                node: c,
                bytes: bytes + out.distinct * out.bond * scalar_bytes,
            }
        });
        std::iter::once(node).chain(cut)
    });
    let (best, over_cache_budget) = cheapest(candidates, cache_budget)
        .ok_or_else(|| anyhow::anyhow!("TreeTNCachedEvaluator: no centre candidate"))?;
    Ok(CentreChoice {
        node: names[best.node].clone(),
        edge_cut: best.edge_cut,
        over_cache_budget,
    })
}

/// One centre candidate of the count model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Candidate {
    pub(super) cost: f64,
    pub(super) edge_cut: bool,
    /// Position of the centre node in the plan's sorted node names.
    pub(super) node: usize,
    /// Predicted message cache, in bytes.
    pub(super) bytes: f64,
}

/// The cheapest candidate whose predicted cache fits `cache_budget` bytes,
/// the first one in order on a tie; when none fits, the cheapest of all,
/// flagged `true` as over the budget. `None` only without candidates.
pub(super) fn cheapest(
    candidates: impl IntoIterator<Item = Candidate>,
    cache_budget: usize,
) -> Option<(Candidate, bool)> {
    let budget = cache_budget as f64;
    let lower = |best: Option<Candidate>, c: Candidate| match best {
        Some(b) if b.cost.total_cmp(&c.cost).is_le() => Some(b),
        _ => Some(c),
    };
    let (fit, any) = candidates.into_iter().fold((None, None), |(fit, any), c| {
        let fit = if c.bytes <= budget {
            lower(fit, c)
        } else {
            fit
        };
        (fit, lower(any, c))
    });
    fit.map(|c| (c, false)).or_else(|| any.map(|c| (c, true)))
}

/// The tree as index lists and the sampled statistics of its directed edges.
pub(super) struct SampledEdges {
    /// Neighbours of each node, by position in the plan's sorted node names.
    pub(super) neighbors: Vec<Vec<usize>>,
    pub(super) edges: Vec<DirectedEdge>,
    /// Id in `edges` of each directed edge `(from, to)`.
    pub(super) edge_of: FxHashMap<(usize, usize), usize>,
    pub(super) n_points: usize,
    pub(super) chunks: usize,
}

/// Samples `values` (its first chunk and a spread over the whole batch) and
/// returns the statistics of every directed edge.
///
/// # Errors
///
/// Returns an error when a site value is out of range for its index or the
/// tree's topology is inconsistent with the plan.
pub(super) fn sample_edges<V>(
    tree: &TreeTN<IdxTensor, V>,
    plan: &CachedEvaluatorPlanInner<V>,
    values: ColMajorArrayRef<'_, usize>,
    chunk: usize,
) -> Result<SampledEdges>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    let names = &plan.sorted_node_names;
    let n_points = values.shape()[1];
    let position: FxHashMap<&V, usize> = names.iter().enumerate().map(|(i, v)| (v, i)).collect();
    let neighbors = names
        .iter()
        .map(|name| {
            plan.neighbors
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("node {name:?} is missing from neighbor map"))?
                .iter()
                .map(|neighbor| {
                    position.get(neighbor).copied().ok_or_else(|| {
                        anyhow::anyhow!("neighbor {neighbor:?} is missing from the node list")
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;

    let chunk = chunk.clamp(1, n_points.max(1));
    let chunks = n_points.div_ceil(chunk);
    let sample = sample_points(n_points, chunk);
    // INVARIANT: `sample_points` returns either the whole batch or a sample
    // shorter than it, so the length tells which.
    let exact = sample.len() == n_points;

    let local = names
        .iter()
        .map(|name| local_keys(plan, name, values, &sample))
        .collect::<Result<Vec<_>>>()?;
    let (edges, edge_of) = directed_edges(tree, names, &neighbors)?;
    let keys = directed_keys(&neighbors, &edge_of, &local, edges.len())?;
    let mut counts = FxHashMap::default();
    let edges = edges
        .into_iter()
        .zip(&keys)
        .map(|((from, to, bond), keys)| {
            edge_statistics(
                from,
                to,
                bond,
                keys,
                chunk,
                chunks,
                n_points,
                exact,
                &mut counts,
            )
        })
        .collect::<Vec<_>>();

    Ok(SampledEdges {
        neighbors,
        edges,
        edge_of,
        n_points,
        chunks,
    })
}

/// The first chunk, then a Weyl sequence `k * p mod n` for `k = 1..=spread`
/// (with `p` coprime to `n`, near the golden ratio of `n`) spread over the
/// whole batch; `k = 0` is left out because it repeats the first point. The
/// whole batch in order when it is no larger than the first chunk plus the
/// spread, so a sample is never larger than the batch.
pub(super) fn sample_points(n_points: usize, chunk: usize) -> Vec<usize> {
    let spread = (n_points / 4).clamp(*SPREAD_SAMPLE_POINTS.start(), *SPREAD_SAMPLE_POINTS.end());
    if n_points <= chunk.saturating_add(spread) {
        return (0..n_points).collect();
    }
    let n = n_points as u128;
    let start = (n * 618_034 / 1_000_000).max(1);
    let step = (start..n).find(|&p| gcd(p, n) == 1).unwrap_or(1);
    (0..chunk)
        .chain((1..=spread as u128).map(|k| ((k * step) % n) as usize))
        .collect()
}

fn gcd(a: u128, b: u128) -> u128 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The key of each sampled point on one node's own sites, and its width: the
/// site values bit-packed when they fit in 64 bits (`Some(width)`), otherwise
/// a dense id of the value tuple (`None`).
fn local_keys<V>(
    plan: &CachedEvaluatorPlanInner<V>,
    node: &V,
    values: ColMajorArrayRef<'_, usize>,
    sample: &[usize],
) -> Result<(Vec<u64>, Option<u32>)>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    let entries = plan
        .layout
        .entries_by_node
        .get(node)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let context = "TreeTNCachedEvaluator::evaluate_batched";
    let site_values = |point: usize| {
        entries.iter().map(move |entry| {
            let value = value_at(values, entry.input_position, point, context)?;
            anyhow::ensure!(
                value < entry.index.dim(),
                "{context}: coordinate {value} is out of range for index {:?} with dim {}",
                entry.index,
                entry.index.dim()
            );
            Ok(value)
        })
    };
    let widths = entries
        .iter()
        .map(|entry| tensor4all_core::index_key::dimension_bits(entry.index.dim()).ok())
        .collect::<Option<Vec<u32>>>();
    let width = widths
        .as_ref()
        .map(|widths| widths.iter().sum::<u32>())
        .filter(|&width| width <= 64);
    if let (Some(widths), Some(width)) = (widths, width) {
        let codes = sample
            .iter()
            .map(|&point| {
                site_values(point)
                    .zip(&widths)
                    .try_fold((0u64, 0u32), |(code, shift), (value, &bits)| {
                        Ok((
                            code | (value? as u64).checked_shl(shift).unwrap_or(0),
                            shift + bits,
                        ))
                    })
                    .map(|(code, _)| code)
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok((codes, Some(width)));
    }
    let mut ids = FxHashMap::<Vec<usize>, u64>::default();
    let codes = sample
        .iter()
        .map(|&point| {
            let key = site_values(point).collect::<Result<Vec<_>>>()?;
            let next = ids.len() as u64;
            Ok(*ids.entry(key).or_insert(next))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((codes, None))
}

/// Every directed edge `(from, to, bond dimension)` and the id of each.
#[allow(clippy::type_complexity)]
fn directed_edges<V>(
    tree: &TreeTN<IdxTensor, V>,
    names: &[V],
    neighbors: &[Vec<usize>],
) -> Result<(Vec<(usize, usize, f64)>, FxHashMap<(usize, usize), usize>)>
where
    V: Clone + Eq + Hash + Ord + Debug + Send + Sync,
{
    let edges = neighbors
        .iter()
        .enumerate()
        .flat_map(|(u, list)| list.iter().map(move |&p| (u, p)))
        .map(|(u, p)| {
            let bond = tree
                .edge_between(&names[u], &names[p])
                .and_then(|edge| tree.bond_index(edge))
                .ok_or_else(|| {
                    anyhow::anyhow!("no bond between {:?} and {:?}", names[u], names[p])
                })?
                .dim();
            Ok((u, p, bond as f64))
        })
        .collect::<Result<Vec<_>>>()?;
    let edge_of = edges
        .iter()
        .enumerate()
        .map(|(id, &(u, p, _))| ((u, p), id))
        .collect();
    Ok((edges, edge_of))
}

/// A key of every sampled point on every directed edge `u -> p`, equal for two
/// points exactly when they agree on every site on `u`'s side of the edge.
///
/// When all sites fit in one 64-bit word, a key is that word masked to the
/// side's sites; otherwise it is a dense id folded pairwise from `u`'s own key
/// and the keys of the edges into `u`.
fn directed_keys(
    neighbors: &[Vec<usize>],
    edge_of: &FxHashMap<(usize, usize), usize>,
    local: &[(Vec<u64>, Option<u32>)],
    edge_count: usize,
) -> Result<Vec<Vec<u64>>> {
    // Edges toward node 0 in post-order, then away from it in pre-order, so
    // every edge's inputs are ready before it.
    let (parent, order) = rooted_order(neighbors)?;
    let parent = parent.as_slice();
    let upward = order
        .iter()
        .rev()
        .filter(|&&u| u != 0)
        .map(|&u| (u, parent[u]));
    let downward = order.iter().flat_map(|&u| {
        neighbors[u]
            .iter()
            .filter(move |&&v| parent[v] == u && v != 0)
            .map(move |&v| (u, v))
    });
    let edge_order = upward.chain(downward).collect::<Vec<_>>();
    let inputs = |u: usize, p: usize| {
        neighbors[u]
            .iter()
            .filter(move |&&y| y != p)
            .map(move |&y| edge_of[&(y, u)])
    };

    let widths = local
        .iter()
        .map(|(_, width)| *width)
        .collect::<Option<Vec<u32>>>();
    if let Some(offsets) = widths.and_then(|widths| {
        widths
            .iter()
            .try_fold((Vec::new(), 0u32), |(mut offsets, total), &width| {
                offsets.push((total, width));
                Some((offsets, total.checked_add(width).filter(|&t| t <= 64)?))
            })
            .map(|(offsets, _)| offsets)
    }) {
        let word_mask = |(offset, width): (u32, u32)| {
            1u64.checked_shl(width)
                .map_or(u64::MAX, |bit| bit - 1)
                .checked_shl(offset)
                .unwrap_or(0)
        };
        let words = (0..local.first().map_or(0, |(codes, _)| codes.len()))
            .map(|point| {
                local
                    .iter()
                    .zip(&offsets)
                    .fold(0u64, |word, ((codes, _), &(offset, _))| {
                        word | codes[point].checked_shl(offset).unwrap_or(0)
                    })
            })
            .collect::<Vec<u64>>();
        let mut masks = vec![0u64; edge_count];
        for &(u, p) in &edge_order {
            masks[edge_of[&(u, p)]] =
                inputs(u, p).fold(word_mask(offsets[u]), |mask, e| mask | masks[e]);
        }
        return Ok(masks
            .iter()
            .map(|&mask| words.iter().map(|&word| word & mask).collect())
            .collect());
    }

    let mut keys: Vec<Vec<u64>> = vec![Vec::new(); edge_count];
    let mut interned = FxHashMap::<(u64, u64), u64>::default();
    for &(u, p) in &edge_order {
        let id = edge_of[&(u, p)];
        // A leaf folds its own key with a constant, so every edge gets ids.
        let mut acc = local[u].0.clone();
        let mut folds = inputs(u, p).peekable();
        let leaf = folds.peek().is_none();
        for input in folds.map(Some).chain(leaf.then_some(None)) {
            interned.clear();
            acc = acc
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    let k = input.map_or(u64::MAX, |e| keys[e][i]);
                    let next = interned.len() as u64;
                    *interned.entry((a, k)).or_insert(next)
                })
                .collect();
        }
        keys[id] = acc;
    }
    Ok(keys)
}

/// `dbar`, the estimated distinct keys and the chunks with a new key of one
/// directed edge, from its sampled keys (first chunk first). `counts` is
/// scratch space, reused across edges.
#[allow(clippy::too_many_arguments)]
pub(super) fn edge_statistics(
    from: usize,
    to: usize,
    bond: f64,
    keys: &[u64],
    chunk: usize,
    chunks: usize,
    n_points: usize,
    exact: bool,
    counts: &mut FxHashMap<u64, u64>,
) -> DirectedEdge {
    let (first, rest) = keys.split_at(chunk.min(keys.len()));
    counts.clear();
    first
        .iter()
        .for_each(|&key| *counts.entry(key).or_default() += 1);
    let dbar = counts.len().max(1) as f64;
    let distinct = if exact {
        rest.iter()
            .for_each(|&key| *counts.entry(key).or_default() += 1);
        counts.len() as f64
    } else {
        // Colliding pairs in the spread part: about s^2 / (2 g) for g keys.
        counts.clear();
        rest.iter()
            .for_each(|&key| *counts.entry(key).or_default() += 1);
        let pairs: u64 = counts.values().map(|&c| c * c.saturating_sub(1) / 2).sum();
        first.iter().for_each(|&key| {
            counts.entry(key).or_default();
        });
        let s = rest.len() as f64;
        let estimate = if pairs == 0 {
            n_points as f64
        } else {
            (s * (s - 1.0) / (2.0 * pairs as f64)).min(n_points as f64)
        };
        estimate.max(counts.len() as f64)
    };
    DirectedEdge {
        from,
        to,
        bond,
        dbar,
        distinct,
        new_key_chunks: (distinct / dbar).ceil().min(chunks as f64),
    }
}

/// For every node `c`, the sum of `per_edge` over the directed edges oriented
/// toward `c`, by rerooting from node 0.
pub(super) fn sums_toward_each_node(
    neighbors: &[Vec<usize>],
    edge_of: &FxHashMap<(usize, usize), usize>,
    per_edge: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    let add = |a: [f64; 3], b: [f64; 3], sign: f64| {
        [a[0] + sign * b[0], a[1] + sign * b[1], a[2] + sign * b[2]]
    };
    let mut sums = vec![[0.0; 3]; neighbors.len()];
    let (parent, order) = rooted_order(neighbors)?;
    sums[0] = order.iter().filter(|&&u| u != 0).fold([0.0; 3], |acc, &u| {
        add(acc, per_edge[edge_of[&(u, parent[u])]], 1.0)
    });
    for &u in &order {
        for &v in neighbors[u].iter().filter(|&&v| parent[v] == u && v != 0) {
            let moved = add(sums[u], per_edge[edge_of[&(v, u)]], -1.0);
            sums[v] = add(moved, per_edge[edge_of[&(u, v)]], 1.0);
        }
    }
    Ok(sums)
}

/// Parents and a pre-order of the tree rooted at node 0 (node 0 is its own parent).
fn rooted_order(neighbors: &[Vec<usize>]) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut parent = vec![usize::MAX; neighbors.len()];
    let mut order = Vec::with_capacity(neighbors.len());
    let mut stack = vec![0usize];
    parent[0] = 0;
    while let Some(u) = stack.pop() {
        order.push(u);
        for &v in &neighbors[u] {
            if parent[v] == usize::MAX {
                parent[v] = u;
                stack.push(v);
            }
        }
    }
    anyhow::ensure!(
        order.len() == neighbors.len(),
        "TreeTN topology is disconnected: reached {} of {} nodes",
        order.len(),
        neighbors.len()
    );
    Ok((parent, order))
}
