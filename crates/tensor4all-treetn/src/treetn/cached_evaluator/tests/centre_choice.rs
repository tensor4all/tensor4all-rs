//! The automatic centre model's sample, per-edge statistics and choice among
//! candidates (#1835).

use super::super::centre_choice::{
    cheapest, edge_statistics, sample_edges, sample_points, Candidate,
};
use super::*;

/// [AI Supplied] A row-major plane read in 256-point chunks: a plain stride of
/// `n / 2048` would sample only `x = 0`; the Weyl sample must see many rows and
/// many columns, after the first chunk in order.
#[test]
fn sample_spreads_over_a_row_major_plane() {
    let side = 512;
    let sample = sample_points(side * side, 256);

    assert_eq!(sample[..256], (0..256).collect::<Vec<_>>()[..]);
    let spread = &sample[256..];
    assert_eq!(spread.len(), 2048);
    assert!(!spread.contains(&0), "the spread repeats the first point");
    let columns: std::collections::BTreeSet<_> = spread.iter().map(|p| p % side).collect();
    let rows: std::collections::BTreeSet<_> = spread.iter().map(|p| p / side).collect();
    assert!(columns.len() > 256, "{} columns", columns.len());
    assert!(rows.len() > 256, "{} rows", rows.len());
}

/// [AI Supplied] The spread part is a quarter of the batch, raised to 512 and
/// capped at 2048 points; a batch no larger than the first chunk plus that is
/// sampled whole, in order, so the sample is never larger than the batch.
#[test]
fn sample_size_follows_the_batch() {
    assert_eq!(sample_points(500, 256), (0..500).collect::<Vec<_>>());
    assert_eq!(sample_points(600, 256), (0..600).collect::<Vec<_>>());
    assert_eq!(sample_points(768, 256), (0..768).collect::<Vec<_>>());
    assert_eq!(sample_points(1000, 256).len(), 256 + 512);
    assert_eq!(sample_points(4000, 256).len(), 256 + 1000);
    assert_eq!(sample_points(100_000, 38).len(), 38 + 2048);
}

/// [AI Supplied] With the whole batch sampled, every directed edge's distinct
/// keys (batch and first chunk) equal a brute-force count of the distinct site
/// assignments on that edge's side of the tree: on a comb whose sites fit one
/// 64-bit word (masked words) and on one with 66 sites (folded ids).
#[test]
fn edge_counts_match_a_brute_force_count_on_a_comb() {
    assert_edge_counts(quantics_comb(3, 4), 300, 64, 60);
    assert_edge_counts(quantics_comb(22, 2), 300, 64, 60);
}

/// [AI Supplied] A batch of exactly the first chunk plus the spread (768
/// points read in chunks of 256) is read whole: its counts are exact, not a
/// first chunk overlapping a spread that misses part of the batch.
#[test]
fn edge_counts_are_exact_at_the_first_chunk_plus_the_spread() {
    assert_edge_counts(quantics_comb(5, 4), 768, 256, 4096);
}

fn assert_edge_counts(
    (tree, indices): (TreeTN<IdxTensor, usize>, Vec<DynIndex>),
    n_points: usize,
    chunk: usize,
    pool_size: usize,
) {
    // Deterministic pseudo-random points drawn with repeats from a pool.
    let mut state = 0x9E37_79B9_u64;
    let mut next = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 33) % bound as u64) as usize
    };
    let pool: Vec<Vec<usize>> = (0..pool_size)
        .map(|_| indices.iter().map(|index| next(index.dim())).collect())
        .collect();
    let values: Vec<usize> = (0..n_points)
        .flat_map(|_| pool[next(pool.len())].clone())
        .collect();
    let shape = [indices.len(), n_points];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let plan = CachedEvaluatorPlan::new(&tree, &indices).unwrap();

    let sampled = sample_edges(&tree, &plan.inner, points, chunk).unwrap();

    let names = &plan.inner.sorted_node_names;
    let side_of = |from: usize, to: usize| {
        let mut side = vec![from];
        let mut stack = vec![from];
        while let Some(u) = stack.pop() {
            for &v in &sampled.neighbors[u] {
                if v != to && !side.contains(&v) {
                    side.push(v);
                    stack.push(v);
                }
            }
        }
        side
    };
    let distinct = |side: &[usize], range: std::ops::Range<usize>| {
        range
            .map(|point| {
                side.iter()
                    .flat_map(|&u| &plan.inner.layout.entries_by_node[&names[u]])
                    .map(|entry| values[point * indices.len() + entry.input_position])
                    .collect::<Vec<_>>()
            })
            .collect::<std::collections::BTreeSet<_>>()
            .len() as f64
    };
    assert_eq!(sampled.edges.len(), 2 * (names.len() - 1));
    for edge in &sampled.edges {
        let side = side_of(edge.from, edge.to);
        assert_eq!(
            edge.distinct,
            distinct(&side, 0..n_points),
            "{}->{}",
            edge.from,
            edge.to
        );
        assert_eq!(
            edge.dbar,
            distinct(&side, 0..chunk),
            "{}->{}",
            edge.from,
            edge.to
        );
    }
    let most = pool_size.min(n_points) as f64;
    assert_eq!(sampled.chunks, n_points.div_ceil(chunk));
    assert!(sampled.edges.iter().any(|edge| edge.distinct > most / 2.0));
    assert!(sampled.edges.iter().all(|edge| edge.distinct <= most));
}

/// [AI Supplied] Beyond the whole batch, a spread sample of `s` points with
/// `pairs` colliding pairs estimates `s (s - 1) / (2 pairs)` distinct keys, at
/// least as many as it saw and at most the batch size; with no collision, every
/// point is taken as distinct.
#[test]
fn distinct_keys_are_estimated_from_colliding_pairs() {
    // First chunk: two keys. Spread: four keys, each twice (four pairs).
    let keys = [0, 1, 0, 0, 1, 1, 2, 2, 3, 3];
    let mut counts = FxHashMap::default();
    let edge = edge_statistics(0, 1, 2.0, &keys, 2, 500, 1000, false, &mut counts);
    assert_eq!(edge.dbar, 2.0);
    assert_eq!(edge.distinct, 7.0);
    assert_eq!(edge.new_key_chunks, 4.0);

    let unique = [0, 1, 2, 3, 4, 5];
    let edge = edge_statistics(0, 1, 2.0, &unique, 2, 500, 1000, false, &mut counts);
    assert_eq!(edge.distinct, 1000.0);
    assert_eq!(edge.new_key_chunks, 500.0);
}

fn candidate(cost: f64, edge_cut: bool, node: usize, bytes: f64) -> Candidate {
    Candidate {
        cost,
        edge_cut,
        node,
        bytes,
    }
}

/// [AI Supplied] The count model's choice: the cheapest candidate over the
/// cache budget is skipped for the cheapest one within it; with none within
/// it, the cheapest of all is taken and flagged.
#[test]
fn cheapest_candidate_within_the_cache_budget_is_taken() {
    let candidates = [
        candidate(3.0, false, 0, 100.0),
        candidate(1.0, true, 0, 900.0),
        candidate(2.0, false, 1, 400.0),
        candidate(2.5, true, 1, 300.0),
    ];

    assert_eq!(cheapest(candidates, 1000), Some((candidates[1], false)));
    assert_eq!(cheapest(candidates, 500), Some((candidates[2], false)));
    assert_eq!(cheapest(candidates, 50), Some((candidates[1], true)));
    assert_eq!(cheapest([], 500), None);
}

/// [AI Supplied] Equal costs go to the first candidate in order: the lower
/// node, and a node before its edge cut.
#[test]
fn equal_costs_go_to_the_first_candidate() {
    let candidates = [
        candidate(1.0, false, 0, 10.0),
        candidate(1.0, true, 0, 10.0),
        candidate(1.0, false, 1, 10.0),
    ];

    assert_eq!(cheapest(candidates, 100), Some((candidates[0], false)));
    assert_eq!(
        cheapest(candidates[1..].to_vec(), 100),
        Some((candidates[1], false))
    );
    assert_eq!(cheapest(candidates, 0), Some((candidates[0], true)));
}
