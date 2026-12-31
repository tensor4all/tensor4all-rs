//! The internal batches of `evaluate_candidates_typed` are sized by the memory
//! their messages allocate (#1961), not by the flat path's point limit.

use super::edge_cut::typed_tree_from_edges;
use super::*;

/// Sites of the first arm and of everything else in [`three_arm_tree`].
const ARM_SITES: [usize; 3] = [1, 2, 3];
const REST_SITES: [usize; 7] = [0, 4, 5, 6, 7, 8, 9];

/// A hub (node 0) with three arms of three nodes, bonds 32, 4 and 2 outwards,
/// every site of dimension 2. The hub's `2 x 32^3` core gives the flat path a
/// limit of a few points, while a message toward an arm needs only
/// `32 x 32` rows per candidate.
fn three_arm_tree<T: CachedEvaluatorTestScalar>() -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let edges = [1, 4, 7]
        .into_iter()
        .flat_map(|top| [(0, top), (top, top + 1), (top + 1, top + 2)])
        .collect::<Vec<_>>();
    typed_tree_from_edges::<T>(&edges, &[32, 4, 2].repeat(3))
}

/// Every assignment of `n_sites` binary sites.
fn all_assignments(n_sites: usize) -> Vec<Vec<usize>> {
    (0..1usize << n_sites)
        .map(|bits| (0..n_sites).map(|site| (bits >> site) & 1).collect())
        .collect()
}

/// The whole matrix of `left` and `right` (sites and candidates each), the
/// call's stats, and whether it was re-cut at another edge.
fn evaluate_split<T: CachedEvaluatorTestScalar>(
    (tree, indices): &(TreeTN<IdxTensor, usize>, Vec<DynIndex>),
    [left, right]: [(&[usize], &[Vec<usize>]); 2],
    max_batch_points: Option<usize>,
) -> (Vec<T>, CachedEvaluationStats, bool) {
    let side = |(sites, candidates)| CandidateSide { sites, candidates };
    let mut evaluator = TreeTNCachedEvaluator::new(
        tree,
        indices,
        CachedEvaluatorOptions {
            max_batch_points,
            ..Default::default()
        },
    )
    .unwrap();
    let values = evaluator
        .evaluate_candidates_typed::<T>(side(left), side(right), CandidateEntries::All)
        .unwrap();
    let recut = evaluator.last_candidate_cut.is_some();
    (values, evaluator.stats_for_test(), recut)
}

fn assert_same_values<T: CachedEvaluatorTestScalar>(actual: &[T], expected: &[T]) {
    let lift = |values: &[T]| {
        values
            .iter()
            .cloned()
            .map(T::into_any_scalar)
            .collect::<Vec<_>>()
    };
    assert_typed_results::<T>(&lift(actual), &lift(expected));
}

/// One batch holds all 128 candidates behind the hub, so each of the ten
/// directed messages toward the caller's edge is contracted once.
fn candidates_that_fit_the_budget_share_one_batch<T: CachedEvaluatorTestScalar>() {
    let fixture = three_arm_tree::<T>();
    let (arm, rest) = (all_assignments(3), all_assignments(7));
    let split = [(&ARM_SITES[..], &arm[..]), (&REST_SITES[..], &rest[..])];
    let (_, stats, recut) = evaluate_split::<T>(&fixture, split, None);
    assert!(!recut);
    assert_eq!(stats.batched_message_contract_count, 10);
}

#[test]
fn candidates_that_fit_the_budget_share_one_batch_for_both_raw_kinds() {
    candidates_that_fit_the_budget_share_one_batch::<f64>();
    candidates_that_fit_the_budget_share_one_batch::<Complex64>();
}

/// The same on an edge the evaluator picks itself. The caller splits off the
/// leaf of an arm whose other sites are constant: the hub then sends 128
/// distinct messages toward that arm but only 32 toward another one, so the
/// request is re-cut there, and those 32 share one batch.
#[test]
fn recut_candidates_that_fit_the_budget_share_one_batch() {
    let fixture = three_arm_tree::<Complex64>();
    let leaf = all_assignments(1);
    let rest = all_assignments(7)
        .into_iter()
        .map(|sites| [vec![0, 0], sites].concat())
        .collect::<Vec<_>>();
    let split = [
        (&[3][..], &leaf[..]),
        (&[1, 2, 0, 4, 5, 6, 7, 8, 9][..], &rest[..]),
    ];
    let (values, stats, recut) = evaluate_split::<Complex64>(&fixture, split, None);
    assert!(recut);
    assert_eq!(stats.batched_message_contract_count, 10);
    let (expected, _, _) = evaluate_split::<Complex64>(&fixture, split, Some(1));
    assert_same_values(&values, &expected);
}

/// `max_batch_points` moves the work between batches, never the values beyond
/// rounding; an explicit limit is still obeyed.
fn values_do_not_depend_on_the_batch_limit<T: CachedEvaluatorTestScalar>() {
    let fixture = three_arm_tree::<T>();
    let (arm, rest) = (all_assignments(3), all_assignments(7));
    let split = [(&ARM_SITES[..], &arm[..]), (&REST_SITES[..], &rest[..])];
    let evaluate = |limit| evaluate_split::<T>(&fixture, split, limit);
    let (expected, single, _) = evaluate(Some(1));
    assert!(single.batched_message_contract_count > 10);
    for limit in [None, Some(5), Some(100), Some(usize::MAX)] {
        let (values, stats, _) = evaluate(limit);
        assert_same_values(&values, &expected);
        assert_eq!(
            stats.batched_message_contract_count > 10,
            limit.is_some_and(|limit| limit < 128),
            "limit {limit:?}"
        );
    }
}

#[test]
fn values_do_not_depend_on_the_batch_limit_for_both_raw_kinds() {
    values_do_not_depend_on_the_batch_limit::<f64>();
    values_do_not_depend_on_the_batch_limit::<Complex64>();
}

/// The batch size toward the first arm (`from` = hub) or away from it.
fn limit_from<T: CachedEvaluatorTestScalar>(
    max_batch_points: Option<usize>,
    (from, to): (usize, usize),
    requested: usize,
) -> (usize, usize) {
    let (tree, indices) = three_arm_tree::<T>();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            max_batch_points,
            ..Default::default()
        },
    )
    .unwrap();
    let plan = evaluator.rooted_plan_for_center(&to).unwrap();
    evaluator.raw_messages = evaluator.can_use_raw_messages(&to).unwrap();
    let limit = evaluator
        .candidate_batch_limit(&plan, &from, requested)
        .unwrap();
    (limit, evaluator.batch_point_limit)
}

#[test]
fn candidate_batch_limit_is_the_budget_over_one_candidates_message_buffers() {
    let budget = 32 * 1024 * 1024;
    // Behind the hub: its own 32-wide message and both other arms' 32 + 4 + 2
    // columns as cached scalars, and the hub's 32 x 32 rows plus the 32-wide
    // shared column in the kernel's scalar.
    let (columns, grouped) = (32 + 2 * 38, 32 * 32 + 32);
    let cached = std::mem::size_of::<CachedScalar>();
    let toward_arm = (0, 1);
    let (real, flat) = limit_from::<f64>(None, toward_arm, usize::MAX);
    assert_eq!(real, budget / (columns * cached + grouped * 8));
    let (complex, _) = limit_from::<Complex64>(None, toward_arm, usize::MAX);
    assert_eq!(complex, budget / (columns * cached + grouped * 16));
    // Neither the core-based estimate nor the 256-point cap of the flat path.
    assert!(flat < 256 && 256 < complex);
    // An arm has no branch node: its columns are the whole charge.
    let (arm, _) = limit_from::<f64>(None, (1, 0), usize::MAX);
    assert_eq!(arm, budget / (38 * cached));
}

#[test]
fn candidate_batch_limit_keeps_the_flat_limit_where_the_budget_does_not_decide() {
    let toward_arm = (0, 1);
    // A request the flat limit already holds.
    let (limit, flat) = limit_from::<f64>(None, toward_arm, 1);
    assert_eq!(limit, flat);
    // An explicit limit.
    assert_eq!(limit_from::<f64>(Some(7), toward_arm, usize::MAX).0, 7);
    // f32 messages take the generic path, which stacks a core slice per point.
    let (limit, flat) = limit_from::<f32>(None, toward_arm, usize::MAX);
    assert_eq!(limit, flat);
}
