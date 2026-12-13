use super::*;
use std::num::NonZeroUsize;
use tensor4all_partitionedtreetn::reconstruction::{
    schedule_merge_refine, schedule_merge_refine_on_lanes, MergeRefineResult,
};
use tensor4all_quanticstransform::patched_fourier_transform_on_lanes;
use tensor4all_tensorbackend::CpuBackend;

fn make_lanes(count: usize) -> TenferroLanes {
    TenferroLanes::new((0..count).map(|_| CpuEngine::serial()).collect()).unwrap()
}

fn assert_identical(expected: &MergeRefineResult<usize>, actual: &MergeRefineResult<usize>) {
    // Debug includes all structural and level counters. Compare floating-point
    // fields as bits too, including signed zero and every level's allocation.
    let a = expected.report();
    let b = actual.report();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    for (x, y) in [
        (a.reference_scale, b.reference_scale),
        (a.absolute_tolerance, b.absolute_tolerance),
        (a.error_bound, b.error_bound),
        (a.dropped_error, b.dropped_error),
    ] {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert_eq!(
        a.application_error_bound.map(f64::to_bits),
        b.application_error_bound.map(f64::to_bits)
    );
    for (x, y) in a.levels.iter().zip(&b.levels) {
        for (u, v) in [
            (x.allocated_error, y.allocated_error),
            (x.error_bound, y.error_bound),
            (x.remaining_before, y.remaining_before),
            (x.remaining_after, y.remaining_after),
            (x.budget_spent, y.budget_spent),
            (x.unused_allocation, y.unused_allocation),
        ] {
            assert_eq!(u.to_bits(), v.to_bits());
        }
    }
    let dense = |result: &MergeRefineResult<usize>| {
        result_dense(result)
            .to_vec::<Complex64>()
            .unwrap()
            .into_iter()
            .map(|x| (x.re.to_bits(), x.im.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(dense(expected), dense(actual));

    let expected_items = expected.items().collect::<Vec<_>>();
    let actual_items = actual.items().collect::<Vec<_>>();
    assert_eq!(expected_items.len(), actual_items.len());
    for ((source_a, region_a, term_a), (source_b, region_b, term_b)) in
        expected_items.into_iter().zip(actual_items)
    {
        assert_eq!(source_a, source_b);
        assert_eq!(region_a, region_b);
        let tree_a = term_a.data();
        let tree_b = term_b.data();
        let mut nodes = tree_a.node_names();
        nodes.sort();
        let mut other_nodes = tree_b.node_names();
        other_nodes.sort();
        assert_eq!(nodes, other_nodes);
        for node in nodes {
            let a = tree_a.tensor(tree_a.node_index(&node).unwrap()).unwrap();
            let b = tree_b.tensor(tree_b.node_index(&node).unwrap()).unwrap();
            let bits = |tensor: &IdxTensor| {
                tensor
                    .to_vec::<Complex64>()
                    .unwrap()
                    .into_iter()
                    .map(|x| (x.re.to_bits(), x.im.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(a), bits(b), "tensor at node {node}");
        }
    }
}

#[test]
fn adaptive_leaf_modes_and_axis_products_match_across_lanes() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    for complex_input in [false, true] {
        let input = values(4);
        let tree = if complex_input {
            chain(&sites, &input, &[0, 1, 2, 3])
        } else {
            let real = input.iter().map(|value| value.re).collect::<Vec<_>>();
            chain(&sites, &real, &[0, 1, 2, 3])
        };
        for axis_count in [1, 2] {
            let axes = if axis_count == 1 {
                vec![sites.clone()]
            } else {
                vec![
                    vec![sites[0].clone(), sites[2].clone()],
                    vec![sites[1].clone(), sites[3].clone()],
                ]
            };
            let keys = if axis_count == 1 {
                vec![vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]]
            } else {
                (0..4)
                    .map(|i| vec![(sites[0].clone(), i / 2), (sites[1].clone(), i % 2)])
                    .collect()
            };
            let state = partition(&tree, &keys);
            let modes = if axis_count == 1 {
                vec![
                    OperatorApplication::Exact,
                    OperatorApplication::Measured(ApplyOptions::naive()),
                    OperatorApplication::Measured(ApplyOptions::zipup().with_max_bond_dim(2)),
                    OperatorApplication::Measured(ApplyOptions::fit().with_max_bond_dim(3)),
                    OperatorApplication::Measured(ApplyOptions::src().with_max_bond_dim(3)),
                    OperatorApplication::certified(0.5),
                    OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
                ]
            } else {
                vec![
                    OperatorApplication::certified(0.5),
                    OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
                ]
            };
            for mode in modes {
                let mut options = PatchedFourierOptions::default();
                options.tolerance.rtol = 0.5;
                options.merge_refine.merge_policy = MergePolicy::Tolerance;
                options.merge_refine.application = mode;
                let serial = patched_fourier_transform(
                    &state,
                    &0,
                    &axes,
                    FourierOptions::forward(),
                    &options,
                    &mut CpuEngine::serial(),
                )
                .unwrap();
                assert_eq!(serial.report().applied_operator_count, keys.len());
                for count in [1, 2, 4] {
                    let mut lanes = make_lanes(count);
                    let actual = patched_fourier_transform_on_lanes(
                        &mut lanes,
                        &state,
                        &0,
                        &axes,
                        FourierOptions::forward(),
                        &options,
                    )
                    .unwrap();
                    assert_identical(&serial, &actual);
                    if count == 4 {
                        for limit in [1, 2] {
                            options.merge_refine.max_parallel_leaf_applications =
                                NonZeroUsize::new(limit);
                            let limited = patched_fourier_transform_on_lanes(
                                &mut lanes,
                                &state,
                                &0,
                                &axes,
                                FourierOptions::forward(),
                                &options,
                            )
                            .unwrap();
                            assert_identical(&serial, &limited);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn scheduler_lanes_match_serial_and_preserve_certified_memory_failure() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = chain(&sites, &values(3), &[0, 1, 2]);
    let keys = vec![vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]];
    let state = partition(&tree, &keys);
    let operator = quantics_fourier_operator_multiaxis(
        &(0..3)
            .map(|bit| AxisBit { axis: 0, bit })
            .collect::<Vec<_>>(),
        FourierOptions::forward(),
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let target = ReconstructionTarget::from_partition(&state, &mut engine).unwrap();
    let subset = SubsetOperatorOptions { unitary: true };
    let tolerance = tensor4all_quanticstransform::ReconstructionTolerance {
        rtol: 0.5,
        atol: 0.0,
    };
    let mut options = MergeRefineOptions {
        application: OperatorApplication::certified(0.5),
        ..Default::default()
    };
    let serial = schedule_merge_refine(
        &target,
        &0,
        &operator,
        &sites,
        &subset,
        tolerance,
        &options,
        &mut engine,
    )
    .unwrap();
    for count in [1, 2, 4] {
        let mut lanes = make_lanes(count);
        let actual = schedule_merge_refine_on_lanes(
            &mut lanes, &target, &0, &operator, &sites, &subset, tolerance, &options,
        )
        .unwrap();
        assert_identical(&serial, &actual);
        options.application = OperatorApplication::Certified {
            share: 0.5,
            memory_limit: 1,
        };
        let error = schedule_merge_refine_on_lanes(
            &mut lanes, &target, &0, &operator, &sites, &subset, tolerance, &options,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            PartitionedTreeTNError::CertifiedMemoryLimit { limit_bytes: 1, .. }
        ));
        options.application = OperatorApplication::certified(0.5);
    }
}

#[test]
fn mixed_spectator_refinement_keeps_index_identity_and_lane_parity() {
    let (sites, tree) = spectator_fixture(true, false);
    let state = mixed_spectator_partition(&sites, &tree);
    let axes = vec![vec![sites[0].clone(), sites[2].clone()]];
    let mut options = PatchedFourierOptions::default();
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    let serial = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert!(serial.report().projections > 0);
    for count in [1, 2, 4] {
        let actual = patched_fourier_transform_on_lanes(
            &mut make_lanes(count),
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
        )
        .unwrap();
        assert_identical(&serial, &actual);
    }
}

#[test]
fn parallel_fourier_uses_only_caller_lanes_and_preserves_product_memory_errors() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = chain(&sites, &values(4), &[0, 1, 2, 3]);
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let keys = (0..4)
        .map(|i| vec![(sites[0].clone(), i / 2), (sites[1].clone(), i % 2)])
        .collect::<Vec<_>>();
    let state = partition(&tree, &keys);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 0.1;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    let mut lanes = make_lanes(4);
    let result = with_global_backend_held(|| {
        patched_fourier_transform_on_lanes(
            &mut lanes,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
        )
    })
    .unwrap();
    assert_eq!(result.report().applied_operator_count, 4);
    options.merge_refine.application = OperatorApplication::Certified {
        share: 0.5,
        memory_limit: 1,
    };
    let error = patched_fourier_transform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::CertifiedMemoryLimit { limit_bytes: 1, .. }
        }
    ));
}

#[test]
fn patched_fourier_transform_uniform_on_lanes_rejects_nonserial_multilane_engines() {
    let sites: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = chain(&sites, &values(2), &[0, 1]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let axes = vec![sites];

    let threaded = CpuBackend::with_threads(2).unwrap().into_engine();
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), threaded]).unwrap();
    let err = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidOptions {
                    operation: "schedule_merge_refine_uniform_on_lanes",
                    reason: "parallel merge-refine requires serial CPU engines (num_threads() == 1) on every lane",
                }
            }
        ),
        "expected InvalidOptions for non-serial multi-lane engines, got {err:?}"
    );
}
