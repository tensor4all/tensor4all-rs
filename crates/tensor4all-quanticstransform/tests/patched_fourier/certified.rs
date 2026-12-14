//! Sequential certified Fourier application and its fused-operator reference.

use super::*;
use tensor4all_partitionedtreetn::reconstruction::{schedule_merge_refine, MergeRefineResult};
use tensor4all_tensorbackend::explicit::Session;
use tensor4all_treetn::{
    apply_linear_operator_certified_to_indices_on_session, CertifiedApplyOptions,
};

fn fused_result(
    state: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    axes: &[Vec<DynIndex>],
    fourier: FourierOptions,
    options: &PatchedFourierOptions<usize>,
) -> MergeRefineResult<usize> {
    let selected: Vec<_> = logical_layout(sites, axes)
        .into_iter()
        .zip(sites)
        .filter_map(|(bit, index)| bit.map(|bit| (index.clone(), bit)))
        .collect();
    let operator = quantics_fourier_operator_multiaxis(
        &selected.iter().map(|(_, bit)| *bit).collect::<Vec<_>>(),
        fourier.clone(),
    )
    .unwrap();
    let mut engine = CpuEngine::serial();
    let preimage = ReconstructionTarget::from_partition(state, &mut engine).unwrap();
    let mut schedule = options.merge_refine.clone();
    schedule.coordinate_groups = Some(axes.iter().cloned().map(CoordinateGroup::new).collect());
    schedule_merge_refine(
        &preimage,
        &0,
        &operator,
        &selected
            .into_iter()
            .map(|(index, _)| index)
            .collect::<Vec<_>>(),
        &SubsetOperatorOptions {
            unitary: fourier.normalize,
        },
        options.tolerance,
        &schedule,
        &mut engine,
    )
    .unwrap()
}

/// Independently apply each axis to each original leaf and sum the certificates.
fn individual_certificates(
    state: &PartitionedTreeTN<usize>,
    sites: &[DynIndex],
    axes: &[Vec<DynIndex>],
    fourier: FourierOptions,
    leaf_budget: f64,
) -> (f64, Vec<Vec<f64>>) {
    let layout = logical_layout(sites, axes);
    let mut factors = Vec::new();
    for axis in 0..axes.len() {
        let selected: Vec<_> = layout
            .iter()
            .enumerate()
            .filter_map(|(node, bit)| bit.filter(|bit| bit.axis == axis).map(|bit| (node, bit)))
            .collect();
        let local_layout: Vec<_> = selected
            .iter()
            .map(|(_, bit)| AxisBit {
                axis: 0,
                bit: bit.bit,
            })
            .collect();
        let operator = quantics_fourier_operator_multiaxis(&local_layout, fourier.clone())
            .unwrap()
            .rename_nodes(
                &selected
                    .iter()
                    .enumerate()
                    .map(|(local, (node, _))| (local, *node))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let bindings = |input: bool| {
            selected
                .iter()
                .map(|(node, _)| {
                    let mapping = if input {
                        operator.get_input_mapping(node)
                    } else {
                        operator.get_output_mapping(node)
                    }
                    .unwrap();
                    (mapping.true_index.clone(), sites[*node].clone())
                })
                .collect::<Vec<_>>()
        };
        let inputs = bindings(true);
        let outputs = bindings(false);
        factors.push((operator, inputs, outputs));
    }
    let mut engine = CpuEngine::serial();
    let mut certificates = Vec::new();
    for patch in state.values() {
        let mut data = patch.data().clone();
        let mut spent = 0.0;
        let mut bounds = Vec::new();
        for (position, (operator, inputs, outputs)) in factors.iter().enumerate() {
            let budget = (leaf_budget - spent).max(0.0) / (factors.len() - position) as f64;
            let result = apply_linear_operator_certified_to_indices_on_session(
                operator,
                &data,
                inputs,
                outputs,
                CertifiedApplyOptions::new(budget),
                &mut Session::new(&mut engine),
            )
            .unwrap();
            bounds.push(result.bound());
            spent += result.bound();
            data = result.into_network();
        }
        assert!(spent <= leaf_budget);
        certificates.push(bounds);
    }
    (certificates.iter().flatten().sum(), certificates)
}

fn patch_first_bits(
    tree: &TreeTN<IdxTensor, usize>,
    axes: &[Vec<DynIndex>],
) -> PartitionedTreeTN<usize> {
    let mut prefixes = vec![vec![]];
    for axis in axes {
        prefixes = prefixes
            .iter()
            .flat_map(|prefix| {
                [0, 1].map(|value| {
                    let mut next = prefix.clone();
                    next.push((axis[0].clone(), value));
                    next
                })
            })
            .collect();
    }
    partition(tree, &prefixes)
}

#[test]
fn sequential_certificates_match_individual_passes_and_dense_dft() {
    let mut saw_truncation = false;
    let mut saw_forwarded_allowance_used = false;
    for complex in [false, true] {
        for permuted in [false, true] {
            let first = DynIndex::new_dyn(2);
            let sites = vec![
                first.clone(),
                first.prime(),
                DynIndex::new_dyn(2),
                DynIndex::new_dyn(2),
                DynIndex::new_dyn(2),
            ];
            let axes = if permuted {
                vec![
                    vec![sites[2].clone(), sites[0].clone(), sites[4].clone()],
                    vec![sites[3].clone(), sites[1].clone()],
                ]
            } else {
                vec![
                    vec![sites[0].clone(), sites[2].clone(), sites[4].clone()],
                    vec![sites[1].clone(), sites[3].clone()],
                ]
            };
            let input: Vec<_> = values(sites.len())
                .into_iter()
                .map(|value| {
                    if complex {
                        value
                    } else {
                        Complex64::new(value.re, 0.0)
                    }
                })
                .collect();
            let tree = if complex {
                chain(&sites, &input, &[0, 1, 2, 3, 4])
            } else {
                chain(
                    &sites,
                    &input.iter().map(|value| value.re).collect::<Vec<_>>(),
                    &[0, 1, 2, 3, 4],
                )
            };
            let state = patch_first_bits(&tree, &axes);
            for (fourier, sign) in [
                (FourierOptions::forward(), -1.0),
                (FourierOptions::inverse(), 1.0),
            ] {
                for rtol in [1e-10, 0.4] {
                    let mut options = PatchedFourierOptions::default();
                    options.tolerance.rtol = rtol;
                    options.merge_refine.application = OperatorApplication::certified(0.5);
                    options.merge_refine.output_depth = Some(0);
                    let result = patched_fourier_transform(
                        &state,
                        &0,
                        &axes,
                        fourier.clone(),
                        &options,
                        &mut CpuEngine::serial(),
                    )
                    .unwrap();
                    let report = result.report();
                    let bound = report.application_error_bound.unwrap();
                    assert_eq!(report.applied_operator_count, 4);
                    assert!(bound <= 0.5 * report.absolute_tolerance, "{report:?}");
                    assert_eq!(report.error_bound, bound);
                    let (sum, certificates) = individual_certificates(
                        &state,
                        &sites,
                        &axes,
                        fourier.clone(),
                        0.5 * report.absolute_tolerance / state.len() as f64,
                    );
                    saw_truncation |= sum > 0.0;
                    let initial_axis_budget =
                        0.5 * report.absolute_tolerance / state.len() as f64 / 2.0;
                    saw_forwarded_allowance_used |= certificates
                        .iter()
                        .any(|bounds| bounds[1] > initial_axis_budget);
                    assert!(
                        bound + 1e-12 >= sum && (bound - sum).abs() <= 1e-9 * (1.0 + sum),
                        "{bound:e} != {sum:e}, {certificates:?}"
                    );
                    let expected = IdxTensor::from_dense(
                        sites.clone(),
                        dft(&input, &logical_layout(&sites, &axes), sign, true),
                    )
                    .unwrap();
                    let actual = result_dense(&result);
                    let error = actual.sub(&expected).unwrap().norm().unwrap();
                    assert!(
                        error <= bound + ROUND_OFF,
                        "error={error:e}, bound={bound:e}"
                    );
                    let fused = fused_result(&state, &sites, &axes, fourier.clone(), &options);
                    let difference = actual.sub(&result_dense(&fused)).unwrap().norm().unwrap();
                    let fused_bound = fused.report().application_error_bound.unwrap();
                    assert!(
                        difference <= bound + fused_bound + ROUND_OFF,
                        "difference={difference:e}, sequential={bound:e}, fused={fused_bound:e}",
                    );
                    if rtol < 1e-8 {
                        assert_dense(
                            &actual,
                            &sites,
                            &dft(&input, &logical_layout(&sites, &axes), sign, true),
                            ROUND_OFF,
                        );
                    }
                }
            }
        }
    }
    assert!(
        saw_truncation,
        "the loose-tolerance cases must exercise nonzero certificates"
    );
    assert!(
        saw_forwarded_allowance_used,
        "a later pass must use allowance left by an earlier pass"
    );
}

#[test]
fn three_axis_certified_product_matches_dense_dft() {
    let sites: Vec<_> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let axes: Vec<_> = (0..3)
        .map(|axis| vec![sites[axis].clone(), sites[axis + 3].clone()])
        .collect();
    let input = values(6);
    let tree = chain(&sites, &input, &[0, 1, 2, 3, 4, 5]);
    let state = partition(&tree, &[vec![]]);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-10;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.output_depth = Some(0);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let (sum, _) = individual_certificates(
        &state,
        &sites,
        &axes,
        FourierOptions::forward(),
        0.5 * result.report().absolute_tolerance,
    );
    let app_bound = result.report().application_error_bound.unwrap();
    assert!(
        (app_bound - sum).abs() < 1e-9 * (1.0 + sum),
        "bound={app_bound:e}, sum={sum:e}",
    );
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}

#[test]
fn certified_axes_sharing_one_node_preserve_the_spectator() {
    let sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let input = values(5);
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(sites.clone(), input.clone()).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let state = patch_first_bits(&tree, &axes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-10;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.output_depth = Some(0);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_eq!(result.report().applied_operator_count, 4);
    assert!(
        result.report().application_error_bound.unwrap()
            <= 0.5 * result.report().absolute_tolerance
    );
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}

#[test]
fn certified_product_preserves_constrained_spectator_regions() {
    let sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[3].clone()],
        vec![sites[1].clone(), sites[4].clone()],
    ];
    let input = values(5);
    let tree = chain(&sites, &input, &[0, 1, 2, 3, 4]);
    let prefixes: Vec<_> = (0..8)
        .map(|bits| {
            vec![
                (sites[0].clone(), bits & 1),
                (sites[1].clone(), (bits >> 1) & 1),
                (sites[2].clone(), (bits >> 2) & 1),
            ]
        })
        .collect();
    let state = partition(&tree, &prefixes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-10;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.output_depth = Some(0);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_eq!(result.report().applied_operator_count, 8);
    assert!(result
        .regions()
        .all(|(projector, _)| projector.get(&sites[2]).is_some()));
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}

#[test]
fn certified_product_and_tolerance_merges_share_the_global_allowance() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let state = patch_first_bits(&tree, &axes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 0.4;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();
    assert!(report.level_count > 0);
    assert!(report.application_error_bound.unwrap() <= 0.5 * report.absolute_tolerance);
    assert!(report.error_bound <= report.absolute_tolerance);
    let expected = IdxTensor::from_dense(
        sites.clone(),
        dft(&input, &logical_layout(&sites, &axes), -1.0, true),
    )
    .unwrap();
    let error = result_dense(&result)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        error <= report.error_bound + ROUND_OFF,
        "error={error:e}, {report:?}"
    );
}

#[test]
fn normalization_does_not_make_an_aggressively_compressed_operator_unitary() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut tree = chain(&sites, &values(3), &[0, 1, 2]);
    let options = FourierOptions {
        k: 2,
        max_bond_dim: Some(1),
        ..FourierOptions::forward()
    };
    let operator = quantics_fourier_operator(3, options).unwrap();
    let mut output = apply(&operator, &tree, &sites);
    let norm_difference = (tree.norm().unwrap() - output.norm().unwrap()).abs();
    assert!(
        norm_difference > 1e-3,
        "norm difference={norm_difference:e}"
    );
}

#[test]
fn compressed_fourier_certified_product_bounds_constructed_operator() {
    for (k, max_bond_dim) in [(2, Some(1)), (6, Some(3))] {
        let fourier = FourierOptions {
            k,
            max_bond_dim,
            ..FourierOptions::forward()
        };
        let sites: Vec<_> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
        let axes = vec![
            vec![sites[0].clone(), sites[2].clone(), sites[4].clone()],
            vec![sites[1].clone(), sites[3].clone(), sites[5].clone()],
        ];
        let tree = chain(&sites, &values(6), &[0, 1, 2, 3, 4, 5]);
        let state = patch_first_bits(&tree, &axes);
        let preimage_scale = state.norm().unwrap();
        let expected = constructed_reference(&tree, &sites, &axes, fourier.clone());

        for merge_policy in [MergePolicy::Exact, MergePolicy::Tolerance] {
            let mut options = PatchedFourierOptions::default();
            options.tolerance.rtol = 0.25;
            options.merge_refine.application = OperatorApplication::certified(0.5);
            options.merge_refine.merge_policy = merge_policy;
            if merge_policy == MergePolicy::Exact {
                options.merge_refine.output_depth = Some(0);
            }
            let result = patched_fourier_transform(
                &state,
                &0,
                &axes,
                fourier.clone(),
                &options,
                &mut CpuEngine::serial(),
            )
            .unwrap();
            let report = result.report();
            assert!((report.reference_scale - preimage_scale).abs() < ROUND_OFF);
            assert!(report.application_error_bound.unwrap() <= 0.5 * report.absolute_tolerance);
            assert!(report.error_bound <= report.absolute_tolerance);
            let error = result_dense(&result)
                .sub(&expected)
                .unwrap()
                .norm()
                .unwrap();
            assert!(
                error <= report.error_bound + ROUND_OFF,
                "k={k}, cap={max_bond_dim:?}, policy={merge_policy:?}: error={error:e} > bound={:e}",
                report.error_bound
            );
        }
    }
}

#[test]
fn three_axis_compressed_fourier_certified_product_bounds_constructed_operator() {
    let fourier = FourierOptions {
        k: 2,
        max_bond_dim: Some(1),
        ..FourierOptions::forward()
    };
    let sites: Vec<_> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let axes: Vec<_> = (0..3)
        .map(|axis| vec![sites[axis].clone(), sites[axis + 3].clone()])
        .collect();
    let tree = chain(&sites, &values(6), &[0, 1, 2, 3, 4, 5]);
    let state = patch_first_bits(&tree, &axes);
    let expected = constructed_reference(&tree, &sites, &axes, fourier.clone());
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 0.3;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.merge_policy = MergePolicy::Tolerance;
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        fourier,
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let report = result.report();
    assert!(report.application_error_bound.unwrap() <= 0.5 * report.absolute_tolerance);
    assert!(report.error_bound <= report.absolute_tolerance);
    let error = result_dense(&result)
        .sub(&expected)
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        error <= report.error_bound + ROUND_OFF,
        "3-axis error={error:e} > bound={:e}",
        report.error_bound
    );
}

#[test]
fn large_bond_axis_falls_back_to_fused_and_tight_memory_limit_fires() {
    // R = 10 per axis with uncompressed k = 25 produces a 1D bond dim (~26) whose
    // exact A^H A defect exceeds the 512 MiB cap, so the front end falls back
    // cleanly to the fused path rather than falling back to Frobenius scaling.
    let sites: Vec<_> = (0..20).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        sites.iter().step_by(2).cloned().collect::<Vec<_>>(),
        sites.iter().skip(1).step_by(2).cloned().collect::<Vec<_>>(),
    ];
    let bonds: Vec<_> = (1..sites.len()).map(|_| DynIndex::new_dyn(1)).collect();
    let chain_tensors: Vec<_> = sites
        .iter()
        .enumerate()
        .map(|(i, site)| {
            let mut indices = vec![site.clone()];
            if i > 0 {
                indices.push(bonds[i - 1].clone());
            }
            if i + 1 < sites.len() {
                indices.push(bonds[i].clone());
            }
            IdxTensor::from_dense(indices, vec![1.0, 1.0]).unwrap()
        })
        .collect();
    let tree = TreeTN::from_tensors(chain_tensors, (0..sites.len()).collect()).unwrap();
    let state = partition(&tree, &[vec![]]);
    let fourier = FourierOptions {
        k: 25,
        max_bond_dim: None,
        ..FourierOptions::forward()
    };
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-4;
    options.merge_refine.application = OperatorApplication::certified(0.5);
    options.merge_refine.output_depth = Some(1);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        fourier.clone(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert!(
        result.report().application_error_bound.unwrap()
            <= 0.5 * result.report().absolute_tolerance
    );

    // Caller-supplied CertifiedMemoryLimit must propagate rather than falling back.
    options.merge_refine.application = OperatorApplication::Certified {
        share: 0.5,
        memory_limit: 1,
    };
    let error = patched_fourier_transform(
        &state,
        &0,
        &axes,
        fourier,
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            tensor4all_quanticstransform::QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::CertifiedMemoryLimit { limit_bytes: 1, .. }
            }
        ),
        "{error}"
    );
}

#[test]
fn ineligible_modes_match_the_fused_schedule() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = chain(&sites, &values(4), &[0, 1, 2, 3]);
    let all_axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    for (axes, normalize, application) in [
        (
            vec![all_axes[0].clone()],
            true,
            OperatorApplication::certified(0.5),
        ),
        (all_axes.clone(), false, OperatorApplication::certified(0.5)),
        (all_axes.clone(), true, OperatorApplication::Exact),
        (
            all_axes.clone(),
            true,
            OperatorApplication::Measured(ApplyOptions::zipup().with_max_bond_dim(64)),
        ),
    ] {
        let state = patch_first_bits(&tree, &axes);
        let fourier = FourierOptions {
            normalize,
            ..FourierOptions::forward()
        };
        let mut options = PatchedFourierOptions::default();
        options.tolerance.rtol = 0.1;
        options.merge_refine.application = application;
        options.merge_refine.output_depth = Some(0);
        let actual = patched_fourier_transform(
            &state,
            &0,
            &axes,
            fourier.clone(),
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let reference = fused_result(&state, &sites, &axes, fourier, &options);
        let difference = result_dense(&actual)
            .sub(&result_dense(&reference))
            .unwrap()
            .norm()
            .unwrap();
        assert!(difference < ROUND_OFF, "fused difference={difference:e}");
        assert!(
            (actual.report().application_error_bound.unwrap()
                - reference.report().application_error_bound.unwrap())
            .abs()
                < ROUND_OFF
        );
    }
}
