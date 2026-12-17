//! The automatic centre model's sample and per-edge statistics (#1835).

use super::super::centre_choice::{edge_statistics, sample_edges, sample_points};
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
/// capped at 2048 points; a batch no larger than that is sampled whole, in
/// order.
#[test]
fn sample_size_follows_the_batch() {
    assert_eq!(sample_points(500, 256), (0..500).collect::<Vec<_>>());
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
    assert_edge_counts(quantics_comb(3, 4));
    assert_edge_counts(quantics_comb(22, 2));
}

fn assert_edge_counts((tree, indices): (TreeTN<IdxTensor, usize>, Vec<DynIndex>)) {
    // Deterministic pseudo-random points drawn with repeats from a pool of 60.
    let n_points = 300;
    let mut state = 0x9E37_79B9_u64;
    let mut next = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 33) % bound as u64) as usize
    };
    let pool: Vec<Vec<usize>> = (0..60)
        .map(|_| indices.iter().map(|index| next(index.dim())).collect())
        .collect();
    let values: Vec<usize> = (0..n_points)
        .flat_map(|_| pool[next(pool.len())].clone())
        .collect();
    let shape = [indices.len(), n_points];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let plan = CachedEvaluatorPlan::new(&tree, &indices).unwrap();
    let chunk = 64;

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
    assert_eq!(sampled.chunks, 5);
    assert!(sampled.edges.iter().any(|edge| edge.distinct > 30.0));
    assert!(sampled.edges.iter().all(|edge| edge.distinct <= 60.0));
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
