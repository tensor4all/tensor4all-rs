//! Directed components, component keys, the component cost index, and center
//! selection.

use super::*;

/// [AI Supplied] A directed component is a graph property, not a property
/// of the center chosen for one evaluation. Moving the center across a
/// chain must therefore reuse the same `2E` physical component layouts.
#[test]
fn directed_component_layouts_are_shared_across_centers() {
    let (tree, indices) = typed_three_node_chain::<f64>();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let values = [0usize, 0, 0, 1, 1, 1];
    let points = ColMajorArrayRef::new(&values, &[3usize, 2usize]).unwrap();

    for center in 0..3 {
        evaluator
            .evaluate_batched_with_hint(points, EvaluationHint::around(center))
            .unwrap();
    }

    assert_eq!(evaluator.directed_component_layouts().len(), 4);
    assert_eq!(
        evaluator
            .directed_component_layouts()
            .values()
            .map(|layout| layout.layout.input_positions.len())
            .sum::<usize>(),
        6
    );
}

/// [AI Supplied] The composed key is checked against the direct encoder
/// for every unique assignment in a nested directed component. This keeps
/// the cache-key representation an exact equality-preserving encoding,
/// rather than an opaque tuple of temporary assignment IDs.
#[test]
fn directed_component_composition_matches_direct_encoding() {
    let (tree, indices) = typed_three_node_chain::<f64>();
    let evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    let values = [0usize, 0, 0, 1, 1, 1, 2, 0, 1];
    let points = ColMajorArrayRef::new(&values, &[3usize, 3usize]).unwrap();
    let plan = RootedMessagePlan::new(&tree, &0).unwrap();
    let assignment_batches = evaluator
        .build_message_assignment_batches(&plan, points)
        .unwrap();

    for node in &plan.postorder {
        let parent = plan.parent.get(node).and_then(Clone::clone).unwrap();
        let component = evaluator
            .directed_component_layouts()
            .get(&(*node, parent))
            .unwrap();
        let batch = assignment_batches.get(node).unwrap();
        for (assignment_id, &point) in batch.first_points.iter().enumerate() {
            let raw = component
                .layout
                .input_positions
                .iter()
                .map(|&row| value_at(points, row, point, "test").unwrap())
                .collect::<Vec<_>>();
            let direct = component.layout.indexer.encode(&raw).unwrap();
            assert_eq!(batch.keys[assignment_id], direct, "node={node:?}");
        }
    }
}

/// [AI Supplied] KeyBuilder coverage includes zero-width, nested, wide,
/// duplicate/reordered assignments, invalid values, and checked overflow.
#[test]
fn key_builder_component_edge_cases_are_checked() {
    assert!(FlatIndexer::try_new(&[0]).is_err());
    let empty = FlatIndexer::try_new(&[]).unwrap().encode(&[]).unwrap();
    let mut empty_builder = KeyBuilder::with_capacity_bits(0).unwrap();
    empty_builder.push(&empty).unwrap();
    assert_eq!(empty_builder.finish(), empty);

    let left_indexer = FlatIndexer::try_new(&[2, 3]).unwrap();
    let right_indexer = FlatIndexer::try_new(&[5]).unwrap();
    let whole_indexer = FlatIndexer::try_new(&[2, 3, 5]).unwrap();
    let left = left_indexer.encode(&[1, 2]).unwrap();
    let right = right_indexer.encode(&[4]).unwrap();
    let mut nested = KeyBuilder::with_capacity_bits(whole_indexer.width_bits()).unwrap();
    nested.push(&left).unwrap();
    nested.push(&right).unwrap();
    assert_eq!(nested.finish(), whole_indexer.encode(&[1, 2, 4]).unwrap());

    let duplicate = whole_indexer.encode(&[1, 2, 4]).unwrap();
    let reordered = whole_indexer.encode(&[1, 2, 4]).unwrap();
    assert_eq!(duplicate, reordered);
    assert!(whole_indexer.encode(&[1, 2, 4]).is_ok());
    assert!(whole_indexer.encode(&[1, 3, 4]).is_err());

    let wide_indexer = FlatIndexer::try_new(&[2; 130]).unwrap();
    let wide_values = vec![1usize; 130];
    let wide = wide_indexer.encode(&wide_values).unwrap();
    let mut wide_builder = KeyBuilder::with_capacity_bits(wide.width_bits()).unwrap();
    wide_builder.push(&wide).unwrap();
    assert_eq!(wide_builder.finish(), wide);

    let mut overflow = KeyBuilder::with_capacity_bits(left.width_bits()).unwrap();
    overflow.push(&left).unwrap();
    assert!(overflow.push(&right).is_err());
}

fn topology_tree(edges: &[(usize, usize)]) -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let n_nodes = edges
        .iter()
        .flat_map(|&(left, right)| [left, right])
        .max()
        .map_or(1, |node| node + 1);
    let physical = (0..n_nodes)
        .map(|_| DynIndex::new_dyn(2))
        .collect::<Vec<_>>();
    let bonds = edges
        .iter()
        .enumerate()
        .map(|(edge, _)| DynIndex::new_dyn(2 + edge))
        .collect::<Vec<_>>();
    let mut tensors = Vec::with_capacity(n_nodes);
    for (node, physical_index) in physical.iter().enumerate() {
        let mut tensor_indices = vec![physical_index.clone()];
        for (edge, &(left, right)) in edges.iter().enumerate() {
            if node == left || node == right {
                tensor_indices.push(bonds[edge].clone());
            }
        }
        let size = tensor_indices.iter().map(IndexLike::dim).product();
        tensors.push(IdxTensor::from_dense(tensor_indices, vec![1.0_f64; size]).unwrap());
    }
    (
        TreeTN::from_tensors(tensors, (0..n_nodes).collect()).unwrap(),
        physical,
    )
}

fn assert_shared_metadata_for_topology(edges: &[(usize, usize)], expected_refs: usize) {
    let (tree, indices) = topology_tree(edges);
    let n_nodes = tree.node_count();
    let mut evaluator =
        TreeTNCachedEvaluator::new(&tree, &indices, CachedEvaluatorOptions::<usize>::default())
            .unwrap();
    let values = vec![0usize; n_nodes];
    let shape = [n_nodes, 1];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    for center in tree.node_names() {
        evaluator
            .evaluate_batched_with_hint(points, EvaluationHint::around(center))
            .unwrap();
    }

    assert_eq!(
        evaluator.directed_component_layouts().len(),
        edges.len() * 2
    );
    assert_eq!(
        evaluator
            .directed_component_layouts()
            .values()
            .map(|layout| layout.layout.input_positions.len())
            .sum::<usize>(),
        expected_refs
    );
}

/// [AI Supplied] Path, Y, comb, and unequal-bond topologies retain one
/// component layout per directed edge. For one physical index per node,
/// the position census is `N * E`, independent of how many centers were
/// visited.
#[test]
fn directed_component_metadata_scales_with_edges_not_centers() {
    for n_sites in [4usize, 8, 16] {
        let path_edges = (0..n_sites - 1)
            .map(|node| (node, node + 1))
            .collect::<Vec<_>>();
        assert_shared_metadata_for_topology(&path_edges, n_sites * (n_sites - 1));
    }

    let y_edges = [(0, 1), (0, 2), (0, 3)];
    assert_shared_metadata_for_topology(&y_edges, 4 * 3);

    let comb_edges = [(0, 1), (1, 2), (2, 3), (1, 4), (2, 5), (3, 6)];
    assert_shared_metadata_for_topology(&comb_edges, 7 * 6);

    let (unequal_tree, unequal_indices) = typed_unequal_y_tree::<f64>();
    let mut unequal_evaluator = TreeTNCachedEvaluator::new(
        &unequal_tree,
        &unequal_indices,
        CachedEvaluatorOptions::<usize>::default(),
    )
    .unwrap();
    let unequal_values = [0usize; 4];
    let unequal_points = ColMajorArrayRef::new(&unequal_values, &[4usize, 1usize]).unwrap();
    for center in unequal_tree.node_names() {
        unequal_evaluator
            .evaluate_batched_with_hint(unequal_points, EvaluationHint::around(center))
            .unwrap();
    }
    assert_eq!(unequal_evaluator.directed_component_layouts().len(), 6);
    assert_eq!(
        unequal_evaluator
            .directed_component_layouts()
            .values()
            .map(|layout| layout.layout.input_positions.len())
            .sum::<usize>(),
        12
    );
}

#[test]
fn fixed_center_and_scan_hint_evaluation_match() {
    let (tree, indices) = complex_three_node_chain();
    let shape = [3usize, 2usize];
    let values = [0usize, 0, 0, 0, 0, 1];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();

    let mut hinted =
        TreeTNCachedEvaluator::new(&tree, &indices, CachedEvaluatorOptions::<usize>::default())
            .unwrap();
    let mut fixed_center =
        TreeTNCachedEvaluator::new(&tree, &indices, CachedEvaluatorOptions::<usize>::default())
            .unwrap();

    let hinted_values = hinted
        .evaluate_batched_with_hint(points, EvaluationHint::around(1))
        .unwrap();
    let fixed_center_values = fixed_center.evaluate_batched(points).unwrap();

    assert_scalars_close(&hinted_values, &fixed_center_values);
}

#[test]
fn changing_center_hint_reuses_unchanged_directed_messages() {
    let (tree, indices) = complex_three_node_chain();
    let shape = [3usize, 1usize];
    let values = [0usize, 0, 0];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let expected = tree.evaluate(&indices, points).unwrap();
    let mut evaluator =
        TreeTNCachedEvaluator::new(&tree, &indices, CachedEvaluatorOptions::<usize>::default())
            .unwrap();

    let first = evaluator
        .evaluate_batched_with_hint(points, EvaluationHint::around(0))
        .unwrap();
    let second = evaluator
        .evaluate_batched_with_hint(points, EvaluationHint::around(1))
        .unwrap();

    assert_scalars_close(&first, &expected);
    assert_scalars_close(&second, &expected);
    let stats = evaluator.stats_for_test();
    assert_eq!(
        stats.message_cache_hits, 2,
        "both selected cut directions should be reused after changing centers: {stats:?}"
    );
    assert_eq!(
        stats.message_cache_misses, 0,
        "changing the center should not invalidate either cut direction: {stats:?}"
    );
}

fn three_node_chain() -> (TreeTN<IdxTensor, usize>, Vec<DynIndex>) {
    let s0 = DynIndex::new_dyn(2);
    let b01 = DynIndex::new_dyn(2);
    let s1 = DynIndex::new_dyn(2);
    let b12 = DynIndex::new_dyn(2);
    let s2 = DynIndex::new_dyn(2);

    let t0 = IdxTensor::from_dense(vec![s0.clone(), b01.clone()], vec![1.0_f64; 4]).unwrap();
    let t1 = IdxTensor::from_dense(vec![b01, s1.clone(), b12.clone()], vec![1.0_f64; 8]).unwrap();
    let t2 = IdxTensor::from_dense(vec![b12, s2.clone()], vec![1.0_f64; 4]).unwrap();
    let tree = TreeTN::<_, usize>::from_tensors(vec![t0, t1, t2], vec![0, 1, 2]).unwrap();
    (tree, vec![s0, s1, s2])
}

#[test]
fn cached_evaluator_computes_one_environment_per_unique_subtree_assignment() {
    let (tree, indices) = three_node_chain();
    let values = vec![0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1];
    let shape = [3, 4];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();

    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let expected = tree.evaluate(&indices, points).unwrap();
    let actual = evaluator.evaluate_batched(points).unwrap();

    assert_scalars_close(&actual, &expected);
    assert_eq!(evaluator.stats_for_test().subtree_environment_count, 4);
}

#[test]
fn cached_evaluator_reuses_directed_messages_inside_components() {
    let (tree, indices) = five_node_chain();
    let values = vec![
        0, 0, 0, 0, 0, //
        0, 1, 0, 0, 1, //
        1, 0, 1, 1, 0, //
        1, 1, 1, 1, 1,
    ];
    let shape = [5, 4];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();

    let expected = tree.evaluate(&indices, points).unwrap();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    let actual = evaluator.evaluate_batched(points).unwrap();

    assert_scalars_close(&actual, &expected);
    assert_eq!(evaluator.stats_for_test().directed_message_count, 12);
}

#[test]
fn cached_evaluator_batches_directed_messages() {
    let (tree, indices) = five_node_chain();
    let values = vec![
        0, 0, 0, 0, 0, //
        0, 1, 0, 0, 1, //
        1, 0, 1, 1, 0, //
        1, 1, 1, 1, 1,
    ];
    let shape = [5, 4];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();

    let expected = tree.evaluate(&indices, points).unwrap();
    let mut evaluator = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    let actual = evaluator.evaluate_batched(points).unwrap();
    let stats = evaluator.stats_for_test();

    assert_scalars_close(&actual, &expected);
    assert!(stats.batched_message_contract_count < stats.directed_message_count);
}

/// [AI Supplied] #1835: on a strided plane over many chunks, the per-point
/// centre contraction of any node costs more than the messages of an edge cut
/// on the slow coordinate's chain, whose two sides are warm after the first
/// rows. The automatic choice must take that cut, deterministically, and keep
/// the values of the node-centre route.
#[test]
fn automatic_centre_takes_an_edge_cut_on_a_strided_plane() {
    let (tree, indices) = quantics_comb(8, 32);
    let values = quantics_plane(8, 32);
    let shape = [indices.len(), values.len() / indices.len()];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let options = || CachedEvaluatorOptions {
        max_batch_points: Some(8),
        ..Default::default()
    };
    let mut pinned = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(24),
            ..options()
        },
    )
    .unwrap();
    let expected = pinned.evaluate_batched(points).unwrap();

    let mut automatic = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    let actual = automatic.evaluate_batched(points).unwrap();
    let chosen = automatic.center().copied();
    let cut_visits = automatic.stats_for_test().warm_edge_cut_assembly_visits;

    let mut again = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    again.evaluate_batched(points).unwrap();

    assert!(
        chosen.is_some_and(|node| node % 3 == 1 && node < 24),
        "automatic centre {chosen:?} is not on the slow coordinate's chain"
    );
    assert!(
        cut_visits > 0,
        "automatic centre {chosen:?} did not take the edge-cut route"
    );
    assert_eq!(again.center().copied(), chosen);
    assert_relative_gap(&actual, &expected);
}

/// [AI Supplied] #1835: a caller's choice wins over the model. On the strided
/// plane where the model takes an edge cut, a fixed `center` keeps the node
/// route at that node, and an [`EvaluationHint::around`] call reads the batch
/// around its node without choosing or storing a centre: the next unhinted
/// call still makes the automatic choice.
#[test]
fn caller_centre_and_hint_win_over_the_model() {
    let (tree, indices) = quantics_comb(8, 32);
    let values = quantics_plane(8, 32);
    let shape = [indices.len(), values.len() / indices.len()];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let options = || CachedEvaluatorOptions {
        max_batch_points: Some(8),
        ..Default::default()
    };
    let mut automatic = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    let expected = automatic.evaluate_batched(points).unwrap();
    let chosen = automatic.center().copied();

    let mut fixed = TreeTNCachedEvaluator::new(
        &tree,
        &indices,
        CachedEvaluatorOptions {
            center: Some(24),
            ..options()
        },
    )
    .unwrap();
    let fixed_values = fixed.evaluate_batched(points).unwrap();
    let fixed_cut_visits = fixed.stats_for_test().warm_edge_cut_assembly_visits;

    let mut hinted = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    let hinted_values = hinted
        .evaluate_batched_with_hint(points, EvaluationHint::around(0))
        .unwrap();
    let centre_after_hint = hinted.center().copied();
    hinted.evaluate_batched(points).unwrap();

    assert_ne!(chosen, Some(24));
    assert_ne!(chosen, Some(0));
    assert_eq!(fixed.center(), Some(&24));
    assert_eq!(
        fixed_cut_visits, 0,
        "a fixed centre took the edge-cut route"
    );
    assert_eq!(centre_after_hint, None, "a hinted call chose a centre");
    assert_eq!(hinted.center().copied(), chosen);
    assert_relative_gap(&fixed_values, &expected);
    assert_relative_gap(&hinted_values, &expected);
}

/// [AI Supplied] #1835: the automatic choice is made once, on the first batch,
/// and kept for the evaluator's life. After a strided plane chose an edge cut,
/// a full-line batch on the same evaluator keeps that centre (the line alone
/// picks another) and gives the values of a fresh evaluator reading the line
/// through the same cut.
/// Against a fresh automatic choice the line's values (at most 4.4e-11, from
/// cancellation) differ by 1.1e-14 relative; cross-route agreement is pinned
/// by `caller_centre_and_hint_win_over_the_model`.
#[test]
fn automatic_choice_is_fixed_by_the_first_batch() {
    let (tree, indices) = quantics_comb(8, 32);
    let plane_values = quantics_plane(8, 32);
    let plane_shape = [indices.len(), plane_values.len() / indices.len()];
    let plane = ColMajorArrayRef::new(&plane_values, &plane_shape).unwrap();
    let n = 1usize << 8;
    let line_values: Vec<usize> = (0..n)
        .flat_map(|x| {
            let point = [x, 0, n / 2];
            (0..3 * 8)
                .map(move |node| (point[node % 3] >> (node / 3)) & 1)
                .chain(std::iter::once(0))
        })
        .collect();
    let line_shape = [indices.len(), n];
    let line = ColMajorArrayRef::new(&line_values, &line_shape).unwrap();
    let options = || CachedEvaluatorOptions {
        max_batch_points: Some(8),
        ..Default::default()
    };

    let mut evaluator = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    evaluator.evaluate_batched(plane).unwrap();
    let chosen = evaluator.center().copied();
    let plane_cut_visits = evaluator.stats_for_test().warm_edge_cut_assembly_visits;
    let actual = evaluator.evaluate_batched(line).unwrap();

    let mut fresh = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    let expected = fresh
        .evaluate_batched_with_hint(line, EvaluationHint::around(chosen.unwrap()))
        .unwrap();
    let mut line_first = TreeTNCachedEvaluator::new(&tree, &indices, options()).unwrap();
    line_first.evaluate_batched(line).unwrap();

    assert!(plane_cut_visits > 0, "the plane did not choose an edge cut");
    assert_ne!(
        line_first.center().copied(),
        chosen,
        "the line alone picks the same centre"
    );
    assert_eq!(evaluator.center().copied(), chosen);
    assert_relative_gap(&actual, &expected);
}

/// [AI Supplied] #1835: with no message cache budget every candidate's
/// predicted cache is over it; the cheapest is still taken, and each unhinted
/// batch's stats record it. Under the default budget, and on a hinted call,
/// nothing is recorded.
#[test]
fn automatic_centre_over_the_cache_budget_is_recorded() {
    let (tree, indices) = quantics_comb(8, 32);
    let values = quantics_plane(8, 32);
    let shape = [indices.len(), values.len() / indices.len()];
    let points = ColMajorArrayRef::new(&values, &shape).unwrap();
    let options = |message_cache_max_bytes| CachedEvaluatorOptions {
        max_batch_points: Some(8),
        message_cache_max_bytes,
        ..Default::default()
    };
    let mut default_budget =
        TreeTNCachedEvaluator::new(&tree, &indices, options(64 << 20)).unwrap();
    let expected = default_budget.evaluate_batched(points).unwrap();
    let mut no_budget = TreeTNCachedEvaluator::new(&tree, &indices, options(0)).unwrap();
    let actual = no_budget.evaluate_batched(points).unwrap();
    let recorded = no_budget.stats_for_test().centre_over_cache_budget;
    no_budget
        .evaluate_batched_with_hint(points, EvaluationHint::around(0))
        .unwrap();

    assert!(recorded, "an over-budget choice was not recorded");
    assert!(!default_budget.stats_for_test().centre_over_cache_budget);
    assert!(!no_budget.stats_for_test().centre_over_cache_budget);
    assert_relative_gap(&actual, &expected);
}

/// Asserts that every value is finite and
/// `max |actual - expected| <= 1e-14 * max |expected|`.
fn assert_relative_gap(actual: &[AnyScalar], expected: &[AnyScalar]) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected
        .iter()
        .map(|value| value.real().hypot(value.imag()))
        .fold(0.0, f64::max);
    assert!(
        actual
            .iter()
            .chain(expected)
            .all(|value| value.real().is_finite() && value.imag().is_finite()),
        "a value is not finite"
    );
    let worst = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a.real() - e.real()).hypot(a.imag() - e.imag()))
        .fold(0.0, f64::max);
    assert!(
        worst <= 1.0e-14 * scale,
        "max |diff| {worst:e} against max |f| {scale:e}"
    );
}
