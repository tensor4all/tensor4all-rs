#![cfg(feature = "partitioned")]
use tensor4all_partitionedtreetn::reconstruction::MergePolicy;
#[path = "patched_fourier/certified.rs"]
mod certified;
#[path = "patched_fourier/isometric.rs"]
mod isometric;
#[path = "patched_fourier/lanes.rs"]
mod lanes;
mod support;
use num_complex::Complex64;
use std::{
    collections::{HashMap, HashSet},
    sync::mpsc,
    thread,
    time::Duration,
};
use support::*;
use tensor4all_core::{DynIndex, IdxTensor, TensorElement};
use tensor4all_partitionedtreetn::{
    contract_adaptive,
    reconstruction::{
        OperatorApplication, OutputRegion, ReconstructionTarget, SubsetOperatorOptions,
    },
    PartitionedTreeTN, PartitionedTreeTNError, PatchingOptions, Projector, SubDomainTreeTN,
};
use tensor4all_quanticstransform::{
    fourier_operator_error_bound, patched_fourier_transform, patched_fourier_transform_uniform,
    patched_fourier_transform_uniform_on_lanes, quantics_fourier_operator,
    quantics_fourier_operator_multiaxis, AxisBit, AxisOrder, CoordinateGroup, FourierOptions,
    MergeRefineOptions, PartitionedContractionOptions, PatchedFourierOptions,
    QuanticsTransformError, SumEngine, TenferroLanes, TruncationOptions, UniformMergeRefineOptions,
};
use tensor4all_tensorbackend::{with_default_backend, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator_to_indices, contraction::ContractionOptions, ApplyOptions,
    RestructureOptions, SiteIndexNetwork, TreeTN,
};

fn asym(axes: &[Vec<DynIndex>]) -> Vec<Vec<(DynIndex, usize)>> {
    let mut prefixes = vec![vec![]];
    for axis in axes {
        let mut local = Vec::new();
        for depth in 1..=axis.len() {
            let mut key: Vec<_> = axis
                .iter()
                .take(depth - 1)
                .cloned()
                .map(|s| (s, 1))
                .collect();
            key.push((axis[depth - 1].clone(), 0));
            local.push(key);
        }
        local.push(axis.iter().cloned().map(|s| (s, 1)).collect());
        prefixes = prefixes
            .iter()
            .flat_map(|prefix| {
                local
                    .iter()
                    .map(move |key| prefix.iter().chain(key).cloned().collect())
            })
            .collect();
    }
    prefixes
}
fn logical_layout(sites: &[DynIndex], axes: &[Vec<DynIndex>]) -> Vec<Option<AxisBit>> {
    sites
        .iter()
        .map(|site| {
            axes.iter().enumerate().find_map(|(axis, bits)| {
                bits.iter()
                    .position(|s| s == site)
                    .map(|bit| AxisBit { axis, bit })
            })
        })
        .collect()
}
fn constructed_reference(
    tree: &TreeTN<IdxTensor, usize>,
    sites: &[DynIndex],
    axes: &[Vec<DynIndex>],
    options: FourierOptions,
) -> IdxTensor {
    let selected: Vec<_> = logical_layout(sites, axes)
        .into_iter()
        .enumerate()
        .filter_map(|(j, b)| b.map(|b| (j, b)))
        .collect();
    let operator = quantics_fourier_operator_multiaxis(
        &selected.iter().map(|(_, b)| *b).collect::<Vec<_>>(),
        options,
    )
    .unwrap();
    let operator = operator
        .rename_nodes(
            &selected
                .iter()
                .enumerate()
                .map(|(j, (physical, _))| (j, *physical))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let inputs: Vec<_> = selected
        .iter()
        .map(|(j, _)| {
            (
                operator.get_input_mapping(j).unwrap().true_index.clone(),
                sites[*j].clone(),
            )
        })
        .collect();
    let outputs: Vec<_> = selected
        .iter()
        .map(|(j, _)| {
            (
                operator.get_output_mapping(j).unwrap().true_index.clone(),
                sites[*j].clone(),
            )
        })
        .collect();
    apply_linear_operator_to_indices(&operator, tree, &inputs, &outputs, ApplyOptions::naive())
        .unwrap()
        .to_dense()
        .unwrap()
}
#[test]
fn nonuniform_patches_match_constructed_operator_and_dft() {
    for n_axes in [1, 2] {
        let n = 2 * n_axes;
        let sites: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
        let axes: Vec<_> = (0..n_axes)
            .map(|a| vec![sites[a].clone(), sites[a + n_axes].clone()])
            .collect();
        let input = values(n);
        let tree = chain(&sites, &input, &(0..n).collect::<Vec<_>>());
        let state = partition(&tree, &asym(&axes));
        for normalize in [true, false] {
            let options = FourierOptions {
                normalize,
                ..Default::default()
            };
            let result = patched_fourier_transform(
                &state,
                &0,
                &axes,
                options.clone(),
                &PatchedFourierOptions::default(),
                &mut CpuEngine::serial(),
            )
            .unwrap();
            let actual = result_dense(&result);
            let reference = constructed_reference(&tree, &sites, &axes, options);
            let error = actual.sub(&reference).unwrap().maxabs().unwrap();
            assert!(
                error <= result.report().error_bound + ROUND_OFF,
                "{error:e}"
            );
            assert_eq!(result.report().applied_operator_count, state.len());
            assert_eq!(result.report().error_bound, 0.0);
            let input_norm = state.norm().unwrap();
            let amplification = if normalize { 1.0 } else { (1usize << n) as f64 };
            assert!(
                (result.report().reference_scale - amplification * input_norm).abs() < ROUND_OFF
            );
            assert_dense(
                &reference,
                &sites,
                &dft(&input, &logical_layout(&sites, &axes), -1.0, normalize),
                ROUND_OFF,
            );
        }
    }
}

fn with_global_backend_held<T>(run: impl FnOnce() -> T) -> T {
    let (ready, held) = mpsc::channel();
    let (release, stop) = mpsc::channel();
    let holder = thread::spawn(move || {
        with_default_backend(|_| {
            ready.send(()).unwrap();
            stop.recv_timeout(Duration::from_secs(30)).is_ok()
        })
    });
    held.recv_timeout(Duration::from_secs(40)).unwrap();
    let result = run();
    let _ = release.send(());
    assert!(
        holder.join().unwrap(),
        "the transform waited for the global backend"
    );
    result
}

#[test]
fn adaptive_patched_fourier_uses_only_the_supplied_engine() {
    fn check<T: TensorElement + Into<Complex64>>(input: Vec<T>) {
        let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
        let axes = vec![vec![sites[0].clone(), sites[2].clone(), sites[1].clone()]];
        let tree = chain(&sites, &input, &[0, 1, 2, 3]);
        let state = partition(
            &tree,
            &[
                vec![(sites[0].clone(), 0)],
                vec![(sites[0].clone(), 1), (sites[3].clone(), 0)],
                vec![(sites[0].clone(), 1), (sites[3].clone(), 1)],
            ],
        );
        let mut adaptive = PatchedFourierOptions::default();
        adaptive.merge_refine.merge_policy = MergePolicy::Tolerance;
        let mut restricted = PatchedFourierOptions::default();
        restricted.merge_refine.output_regions = Some(vec![OutputRegion::new(1, 1)]);
        let forward = FourierOptions::forward();
        let unnormalized = FourierOptions {
            normalize: false,
            ..forward.clone()
        };
        let requests = [(forward, adaptive), (unnormalized, restricted)];
        let input_norm = state.norm().unwrap();

        let mut engine = CpuEngine::serial();
        let results: Vec<_> = with_global_backend_held(|| {
            requests
                .iter()
                .map(|(fourier, policy)| {
                    patched_fourier_transform(
                        &state,
                        &0,
                        &axes,
                        fourier.clone(),
                        policy,
                        &mut engine,
                    )
                })
                .collect()
        });

        let input: Vec<Complex64> = input.into_iter().map(Into::into).collect();
        for ((fourier, _), result) in requests.iter().zip(results) {
            let result = result.unwrap();
            let report = result.report();
            assert_eq!(report.applied_operator_count, 3);
            assert_eq!(report.work_items_per_level[0], 4);
            assert_eq!(report.application_error_bound, Some(0.0));
            assert!(report.additions > 0);
            assert!(report.error_bound <= report.absolute_tolerance);
            let scale = if fourier.normalize {
                input_norm
            } else {
                8.0 * input_norm
            };
            assert!((report.reference_scale - scale).abs() <= ROUND_OFF);

            let mut expected = dft(
                &input,
                &logical_layout(&sites, &axes),
                -1.0,
                fourier.normalize,
            );
            if fourier.normalize {
                assert!(report.compression_attempts > 0);
            } else {
                assert!(report.pruned_regions > 0);
                for (offset, value) in expected.iter_mut().enumerate() {
                    if (offset >> 1) & 1 == 0 {
                        *value = Complex64::new(0.0, 0.0);
                    }
                }
            }
            assert_dense(
                &result_dense(&result),
                &sites,
                &expected,
                report.error_bound + ROUND_OFF,
            );
        }
    }

    let input = values(4);
    check(input.iter().map(|z| z.re).collect());
    check(input);
}

#[test]
// Holding the global backend catches tensor kernels that bypass the supplied
// engine. Host-side norm reads do not enter that backend and are not covered by
// this routing check; the dense residual and reported bounds are checked below.
fn measured_patched_fourier_uses_the_supplied_engine_for_both_applications_and_residual() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(sites.len());
    let axes = [sites.clone()];
    let tree = chain(&sites, &input, &[0, 1, 2]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let mut engine = CpuEngine::serial();
    for application in [
        ApplyOptions::zipup(),
        ApplyOptions::fit(),
        ApplyOptions::src(),
    ] {
        let mut options = PatchedFourierOptions::default();
        options.tolerance.rtol = 0.0;
        options.tolerance.atol = 10.0;
        options.merge_refine.application =
            OperatorApplication::Measured(application.with_max_bond_dim(1));
        let result = with_global_backend_held(|| {
            patched_fourier_transform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &options,
                &mut engine,
            )
        })
        .unwrap();
        let expected = dft(&input, &logical_layout(&sites, &axes), -1.0, true);
        let expected = IdxTensor::from_dense(sites.clone(), expected).unwrap();
        let error = result_dense(&result)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        let report = result.report();
        assert_eq!(report.applied_operator_count, 2);
        assert!(error > ROUND_OFF);
        let app_bound = report.application_error_bound.unwrap();
        assert!(error <= app_bound + ROUND_OFF);
        assert_eq!(report.error_bound, app_bound);
        assert!(report.error_bound <= report.absolute_tolerance);
    }
}

#[test]
fn certified_patched_fourier_uses_the_supplied_engine_and_reports_its_certificate() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(sites.len());
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let mut engine = CpuEngine::serial();
    for selected in [
        sites.clone(),
        vec![sites[0].clone(), sites[2].clone(), sites[3].clone()],
    ] {
        let axes = [selected];
        let mut options = PatchedFourierOptions::default();
        options.tolerance.rtol = 0.0;
        options.tolerance.atol = 10.0;
        options.merge_refine.application = OperatorApplication::certified(0.5);
        let result = with_global_backend_held(|| {
            patched_fourier_transform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &options,
                &mut engine,
            )
        })
        .unwrap();
        let expected = dft(&input, &logical_layout(&sites, &axes), -1.0, true);
        let expected = IdxTensor::from_dense(sites.clone(), expected).unwrap();
        let error = result_dense(&result)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        let report = result.report();
        assert_eq!(report.applied_operator_count, 2);
        assert!(error > ROUND_OFF);
        let app_bound = report.application_error_bound.unwrap();
        assert!(error <= app_bound + ROUND_OFF);
        assert_eq!(report.error_bound, app_bound);
        assert!(app_bound <= 5.0);

        options.merge_refine.application = OperatorApplication::Certified {
            share: 0.5,
            memory_limit: 1,
        };
        assert!(matches!(
            with_global_backend_held(|| patched_fourier_transform(
                &state, &0, &axes, FourierOptions::forward(), &options, &mut engine,
            )),
            Err(QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::CertifiedMemoryLimit {
                    estimated_bytes, limit_bytes: 1, ..
                }
            }) if estimated_bytes > 1
        ));
    }
}

#[test]
fn exact_patched_fourier_on_an_engine_keeps_the_expected_bonds() {
    // The same tensor zipped up at another center has larger bonds (32 instead
    // of 16 at n = 6 when the engine route took the operator's center), so a
    // dense comparison alone does not pin the bonds. The expected profiles are
    // the ones the implicit-backend route produced before it was removed.
    for (n, profile, parameters) in [
        (6, vec![4, 8, 16, 8, 4], 20_992),
        (8, vec![4, 8, 16, 32, 16, 8, 4], 86_528),
    ] {
        let sites: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
        let axes = vec![sites[..4].to_vec()];
        let names: Vec<usize> = (0..n).collect();
        let input = values(n);
        let tree = chain(&sites, &input, &names);
        let state = partition(
            &tree,
            &[
                vec![(sites[0].clone(), 0)],
                vec![(sites[0].clone(), 1), (sites[n - 1].clone(), 0)],
                vec![(sites[0].clone(), 1), (sites[n - 1].clone(), 1)],
            ],
        );
        let explicit = patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let profiles: Vec<_> = explicit
            .regions()
            .flat_map(|(_, terms)| terms.iter().map(|term| term.data().link_dims()))
            .collect();
        assert_eq!(profiles.len(), 32, "n = {n}");
        assert!(
            profiles.iter().all(|bonds| *bonds == profile),
            "n = {n}: {profiles:?}"
        );
        let report = explicit.report();
        assert_eq!(
            (report.max_bond_dim, report.logical_parameters),
            (profile.iter().copied().max().unwrap(), parameters),
            "n = {n}"
        );
        assert_dense(
            &result_dense(&explicit),
            &sites,
            &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
            ROUND_OFF,
        );
    }
}

#[test]
fn measured_and_certified_engine_routes_with_and_without_spectators() {
    // Review of #1608: with a spectator site the operator covers only part of
    // the state, so a compact structured identity fills the gap node. The
    // implicit-backend route accepted these configurations while the engine
    // route failed in the measured Naive, Zip-up and Fit kernels.
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(sites.len());
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    // The spectator geometry fixes s3 in some patches; with every site
    // selected, only a prefix of the selected axes may be fixed.
    let spectator_state = partition(
        &tree,
        &[
            vec![(sites[0].clone(), 0)],
            vec![(sites[0].clone(), 1), (sites[3].clone(), 0)],
            vec![(sites[0].clone(), 1), (sites[3].clone(), 1)],
        ],
    );
    let full_state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let mut engine = CpuEngine::serial();
    for (geometry, state, selected) in [
        ("spectator s3", &spectator_state, sites[..3].to_vec()),
        (
            "adjacent spectators s2 s3",
            &full_state,
            sites[..2].to_vec(),
        ),
        ("full coverage", &full_state, sites.clone()),
        // s1 is a gap node between the selected s0 and s2.
        (
            "gap s1",
            &full_state,
            vec![sites[0].clone(), sites[2].clone()],
        ),
    ] {
        let axes = [selected];
        for (name, application) in [
            (
                "naive",
                OperatorApplication::Measured(ApplyOptions::naive()),
            ),
            (
                "zipup",
                OperatorApplication::Measured(ApplyOptions::zipup().with_max_bond_dim(3)),
            ),
            (
                "fit",
                OperatorApplication::Measured(ApplyOptions::fit().with_max_bond_dim(3)),
            ),
            (
                "src",
                OperatorApplication::Measured(ApplyOptions::src().with_max_bond_dim(3)),
            ),
            ("certified", OperatorApplication::certified(0.5)),
        ] {
            let label = format!("{geometry}, {name}");
            let mut options = PatchedFourierOptions::default();
            options.tolerance.rtol = 0.0;
            options.tolerance.atol = 10.0;
            options.merge_refine.application = application;
            let explicit = with_global_backend_held(|| {
                patched_fourier_transform(
                    state,
                    &0,
                    &axes,
                    FourierOptions::forward(),
                    &options,
                    &mut engine,
                )
            })
            .unwrap_or_else(|error| panic!("{label}: engine route failed: {error}"));
            let report = explicit.report();
            assert!(
                report.error_bound <= report.absolute_tolerance,
                "{label}: bound {} above the allowance {}",
                report.error_bound,
                report.absolute_tolerance
            );
            let expected = dft(&input, &logical_layout(&sites, &axes), -1.0, true);
            let expected = IdxTensor::from_dense(sites.clone(), expected).unwrap();
            let error = result_dense(&explicit)
                .sub(&expected)
                .unwrap()
                .norm()
                .unwrap();
            assert!(
                error <= explicit.report().error_bound + ROUND_OFF,
                "{label}: error {error} above bound {}",
                explicit.report().error_bound
            );
        }
    }
}

/// A chain whose nodes hold two sites each (the last may hold one), so a
/// one-site-per-node operator must be fused onto it by contraction.
fn grouped_chain(sites: &[DynIndex], values: &[Complex64]) -> TreeTN<IdxTensor, usize> {
    let dense = IdxTensor::from_dense(sites.to_vec(), values.to_vec()).unwrap();
    let tree = TreeTN::from_tensors(vec![dense], vec![0usize]).unwrap();
    let mut target = SiteIndexNetwork::new();
    let groups: Vec<_> = sites.chunks(2).collect();
    for (name, group) in groups.iter().enumerate() {
        target
            .add_node(name, group.iter().cloned().collect::<HashSet<_>>())
            .unwrap();
    }
    for name in 1..groups.len() {
        target.add_edge(&(name - 1), &name).unwrap();
    }
    tree.restructure_to(&target, &RestructureOptions::default())
        .unwrap()
}

#[test]
fn exact_patched_fourier_fuses_the_operator_on_the_supplied_engine() {
    let n = 5;
    let sites: Vec<_> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![sites[..4].to_vec()];
    let input = values(n);
    let state = partition(
        &grouped_chain(&sites, &input),
        &[
            vec![(sites[0].clone(), 0)],
            vec![(sites[0].clone(), 1), (sites[n - 1].clone(), 0)],
            vec![(sites[0].clone(), 1), (sites[n - 1].clone(), 1)],
        ],
    );
    let options = PatchedFourierOptions::default();
    let mut engine = CpuEngine::serial();
    let explicit = with_global_backend_held(|| {
        patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
            &mut engine,
        )
    })
    .unwrap();
    // The bond and size the implicit-backend route produced before it was removed.
    assert_eq!(
        (
            explicit.report().max_bond_dim,
            explicit.report().logical_parameters
        ),
        (8, 5_376)
    );
    assert_dense(
        &result_dense(&explicit),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}

#[test]
fn adaptive_patched_fourier_rejects_tracked_input() {
    let bits = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let tensor = IdxTensor::from_dense(bits.clone(), vec![1.0; 4])
        .unwrap()
        .enable_grad()
        .unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let state =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(tree).unwrap()).unwrap();
    let mut engine = CpuEngine::serial();
    let axes = [bits];
    assert!(matches!(
        patched_fourier_transform(
            &state, &0, &axes, FourierOptions::forward(), &PatchedFourierOptions::default(),
            &mut engine,
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { reason, .. },
        }) if reason.contains("untracked tensors")
    ));
}

#[test]
fn tolerance_full_depth_refines_two_axis_outputs_onto_a_shared_layout() {
    let mut sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    sites[4] = sites[0].prime();
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let prefixes: Vec<_> = asym(&axes)
        .into_iter()
        .flat_map(|prefix| {
            (0..2)
                .map(|bit| {
                    let mut prefix = prefix.clone();
                    prefix.push((sites[4].clone(), bit));
                    prefix
                })
                .collect::<Vec<_>>()
        })
        .collect();
    // Output significance reverses within each axis. Include spectator cells
    // so this layout refines every constraint in either transformed partition.
    let layout: Vec<_> = (0..8)
        .map(|cell| {
            Projector::from_pairs([
                (sites[2].clone(), cell & 1),
                (sites[3].clone(), (cell >> 1) & 1),
                (sites[4].clone(), (cell >> 2) & 1),
            ])
            .unwrap()
        })
        .collect();
    let expected_keys: HashSet<_> = layout.iter().cloned().collect();
    for complex in [false, true] {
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
        let tree = chain(&sites, &input, &[0, 1, 2, 3, 4]);
        let state = partition(&tree, &prefixes);
        let mut options = PatchedFourierOptions::default();
        options.merge_refine.merge_policy = MergePolicy::Tolerance;
        // Execute every input-merge level, even if output splitting stops early.
        options.merge_refine.output_depth = Some(2);
        let result = patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let report = result.report().clone();
        assert_eq!(report.level_count, 2);
        assert_eq!(report.term_count, report.region_count);
        assert!(report.error_bound <= report.absolute_tolerance);
        let output = result.into_partition().unwrap();
        let before = output.to_treetn().unwrap().to_dense().unwrap();
        let aligned = output.refine_to(&layout).unwrap();
        assert_eq!(
            aligned.projectors().cloned().collect::<HashSet<_>>(),
            expected_keys
        );
        let after = aligned.to_treetn().unwrap().to_dense().unwrap();
        let refinement_error = after.sub(&before).unwrap().maxabs().unwrap();
        assert!(
            refinement_error <= ROUND_OFF,
            "refinement error={refinement_error:e}"
        );
        let oracle = IdxTensor::from_dense(
            sites.clone(),
            dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        )
        .unwrap();
        let residual = after.sub(&oracle).unwrap().norm().unwrap();
        assert!(
            residual <= report.error_bound + ROUND_OFF,
            "L2 residual={residual:e}, {report:?}"
        );
        // Refinement cannot remove existing boundaries to make a coarser layout.
        let coarse = aligned.refine_to(&[Projector::default()]).unwrap();
        assert_eq!(
            coarse.projectors().cloned().collect::<HashSet<_>>(),
            expected_keys
        );
    }
}

#[test]
fn fourier_operator_applies_through_adaptive_contraction() {
    let operator = quantics_fourier_operator(3, FourierOptions::forward()).unwrap();
    let sites: Vec<_> = (0..3)
        .map(|j| operator.get_input_mapping(&j).unwrap().true_index.clone())
        .collect();
    let input = values(sites.len());
    let tree = chain(&sites, &input, &[0, 1, 2]);
    let axes = vec![sites];
    let state = partition(&tree, &asym(&axes));

    let (mpo, output_legs) = operator
        .to_state_network(tree.site_index_network())
        .unwrap()
        .into_parts();
    let operator_partition =
        PartitionedTreeTN::from_subdomain(SubDomainTreeTN::from_treetn(mpo).unwrap()).unwrap();
    let result = contract_adaptive(
        &operator_partition,
        &state,
        &0,
        &ContractionOptions::default(),
        &PatchingOptions {
            cutoff: 0.0,
            max_bond_dim: None,
            ..Default::default()
        },
    )
    .unwrap();

    let actual = result
        .values()
        .map(|patch| patch.data().to_dense().unwrap())
        .reduce(|total, patch| total.add(&patch).unwrap())
        .unwrap();
    let output_legs: HashMap<_, _> = output_legs.into_iter().collect();
    let outputs: Vec<_> = (0..3)
        .map(|j| &operator.get_output_mapping(&j).unwrap().true_index)
        .map(|index| output_legs[index].clone())
        .collect();
    let expected = dft(&input, &logical_layout(&axes[0], &axes), -1.0, true);
    assert_dense(&actual, &outputs, &expected, ROUND_OFF);
}

#[test]
fn spectator_and_single_patch_preserve_dense_application() {
    let sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[3].clone()],
        vec![sites[1].clone(), sites[4].clone()],
    ];
    let input = values(5);
    let tree = chain(&sites, &input, &[0, 1, 2, 3, 4]);
    for prefixes in [vec![vec![]], asym(&axes)] {
        let state = partition(&tree, &prefixes);
        let result = patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let reference = constructed_reference(&tree, &sites, &axes, FourierOptions::forward());
        assert!(
            result_dense(&result)
                .sub(&reference)
                .unwrap()
                .maxabs()
                .unwrap()
                < ROUND_OFF
        );
        assert_dense(
            &reference,
            &sites,
            &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
            ROUND_OFF,
        );
        assert!(result.regions().all(|(p, terms)| p.get(&sites[2]).is_none()
            && terms
                .iter()
                .all(|t| t.data().site_index_network().find_node_by_index(&sites[2]) == Some(&2))));
    }
}
#[test]
fn mixed_spectator_constraints_match_manual_grouping_and_dft() {
    // One two-bit axis on sites 0 and 2; site 1 is a spectator.
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![vec![sites[0].clone(), sites[2].clone()]];
    let spectator = &sites[1];
    let input = values(3);
    let tree = chain(&sites, &input, &[0, 1, 2]);
    // A producer split on the spectator below k0 = 0 but not below k0 = 1.
    let state = partition(
        &tree,
        &[
            vec![(sites[0].clone(), 0), (spectator.clone(), 0)],
            vec![(sites[0].clone(), 0), (spectator.clone(), 1)],
            vec![(sites[0].clone(), 1)],
        ],
    );
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_eq!(result.report().applied_operator_count, 3);
    assert_eq!(result.report().work_items_per_level[0], 4);
    assert_eq!(result.report().error_bound, 0.0);
    let output = result.clone().into_partition().unwrap();
    assert_eq!(output.len(), 8);
    assert!(result
        .regions()
        .all(|(p, terms)| p.get(spectator).is_some() && terms.iter().all(|t| t.projector() == p)));
    let actual = result_dense(&result);

    // The remedy: refine to a common spectator layout, then transform each
    // spectator group on its own. The groups sum to the whole transform.
    let layout: Vec<_> = [0, 1]
        .into_iter()
        .flat_map(|k0| [0, 1].into_iter().map(move |s| (k0, s)))
        .map(|(k0, s)| {
            Projector::from_pairs([(sites[0].clone(), k0), (spectator.clone(), s)]).unwrap()
        })
        .collect();
    let refined = state.refine_to(&layout).unwrap();
    let reference = constructed_reference(&tree, &sites, &axes, FourierOptions::forward());
    let mut total: Option<IdxTensor> = None;
    for s in 0..2 {
        let group = PartitionedTreeTN::from_subdomains(
            refined
                .iter()
                .filter(|(projector, _)| projector.get(spectator) == Some(s))
                .map(|(_, patch)| patch.clone())
                .collect(),
        )
        .unwrap();
        let result = patched_fourier_transform(
            &group,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        // Each output term keeps its group's spectator constraint.
        assert!(result
            .regions()
            .flat_map(|(_, terms)| terms)
            .all(|term| term.projector().get(spectator) == Some(s)));
        let dense = result_dense(&result);
        total = Some(match total {
            None => dense,
            Some(sum) => sum.add(&dense).unwrap(),
        });
    }
    let total = total.unwrap();
    assert!(total.sub(&reference).unwrap().maxabs().unwrap() < ROUND_OFF);
    assert!(actual.sub(&total).unwrap().maxabs().unwrap() < ROUND_OFF);
    assert_dense(
        &reference,
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}

fn spectator_fixture(complex: bool, branched: bool) -> (Vec<DynIndex>, TreeTN<IdxTensor, usize>) {
    let selected = DynIndex::new_dyn(2);
    // The selected bit and spectator have the same ID, but different primes.
    let sites = vec![
        selected.clone(),
        selected.prime(),
        DynIndex::new_dyn(2),
        DynIndex::new_dyn(2),
    ];
    let payload = values(4);
    let dense = if complex {
        IdxTensor::from_dense(sites.clone(), payload).unwrap()
    } else {
        IdxTensor::from_dense(sites.clone(), payload.iter().map(|z| z.re).collect()).unwrap()
    };
    let source = TreeTN::from_tensors(vec![dense], vec![0usize]).unwrap();
    let mut topology = SiteIndexNetwork::new();
    for (node, site) in sites.iter().enumerate() {
        topology
            .add_node(node, HashSet::from([site.clone()]))
            .unwrap();
    }
    let edges = if branched {
        [(0, 1), (1, 2), (1, 3)]
    } else {
        [(0, 1), (1, 2), (2, 3)]
    };
    for (a, b) in edges {
        topology.add_edge(&a, &b).unwrap();
    }
    (
        sites,
        source
            .restructure_to(&topology, &RestructureOptions::default())
            .unwrap(),
    )
}

fn mixed_spectator_partition(
    sites: &[DynIndex],
    tree: &TreeTN<IdxTensor, usize>,
) -> PartitionedTreeTN<usize> {
    partition(
        tree,
        &[
            vec![(sites[0].clone(), 0), (sites[1].clone(), 0)],
            vec![
                (sites[0].clone(), 0),
                (sites[1].clone(), 1),
                (sites[3].clone(), 0),
            ],
            vec![
                (sites[0].clone(), 0),
                (sites[1].clone(), 1),
                (sites[3].clone(), 1),
            ],
            vec![(sites[0].clone(), 1)],
        ],
    )
}

#[test]
fn spectator_refinement_on_chains_and_degree_three_trees_matches_dft_and_bounds() {
    for complex in [false, true] {
        for branched in [false, true] {
            let (sites, tree) = spectator_fixture(complex, branched);
            let axes = vec![vec![sites[0].clone(), sites[2].clone()]];
            let state = mixed_spectator_partition(&sites, &tree);
            let input = values(4)
                .into_iter()
                .map(|z| {
                    if complex {
                        z
                    } else {
                        Complex64::new(z.re, 0.0)
                    }
                })
                .collect::<Vec<_>>();
            let oracle = IdxTensor::from_dense(
                sites.clone(),
                dft(&input, &logical_layout(&sites, &axes), -1.0, true),
            )
            .unwrap();
            for adaptive in [false, true] {
                let mut policy = PatchedFourierOptions::default();
                if adaptive {
                    policy.tolerance.rtol = 0.05;
                    policy.merge_refine.merge_policy =
                        MergePolicy::RankGoal(1_usize.try_into().unwrap());
                }
                let result = patched_fourier_transform(
                    &state,
                    &0,
                    &axes,
                    FourierOptions::forward(),
                    &policy,
                    &mut CpuEngine::serial(),
                )
                .unwrap();
                let report = result.report();
                let actual = result_dense(&result);
                let residual = actual.sub(&oracle).unwrap().norm().unwrap();
                assert!(
                    residual <= report.error_bound + ROUND_OFF,
                    "{residual:e}, {report:?}"
                );
                assert!(report.error_bound <= report.absolute_tolerance);
                assert_eq!(report.applied_operator_count, 4);
                assert_eq!(report.work_items_per_level[0], 8);
                let regions: Vec<_> = result.regions().map(|(p, _)| p.clone()).collect();
                assert!(Projector::are_disjoint(&regions));
                assert!(result.regions().all(|(p, terms)| {
                    p.get(&sites[1]).is_some()
                        && p.get(&sites[3]).is_some()
                        && terms.iter().all(|term| {
                            term.projector() == p
                                && term.data().same_topology(&tree)
                                && sites.iter().all(|site| {
                                    term.site_index_network().find_node_by_index(site)
                                        == tree.site_index_network().find_node_by_index(site)
                                })
                        })
                }));
                if !adaptive {
                    assert_eq!(report.error_bound, 0.0);
                    assert_eq!(result.clone().into_partition().unwrap().len(), 16);
                }
            }
        }
    }
}

#[test]
fn patched_elementwise_with_all_sites_in_patch_order_feeds_fourier_directly() {
    use tensor4all_partitionedtreetn::{
        adaptive_interpolation::{
            patched_elementwise, PatchedInterpolationOptions, VerificationOptions,
        },
        ErrorNorm, ErrorTolerance, L2Reference,
    };
    use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
    use tensor4all_treetci::TreeTciInterpolator;
    use tensor4all_treetn::interpolation::{
        EvalContext, Parallelism, PointwiseElementwise, Product,
    };

    for branched in [false, true] {
        let (sites, tree) = spectator_fixture(false, branched);
        let input = mixed_spectator_partition(&sites, &tree);
        let options = PatchedInterpolationOptions::new(8)
            .with_patch_order(sites.clone())
            .with_seed(1299)
            .with_tolerance(ErrorTolerance {
                rtol: 1e-12,
                atol: 0.0,
            })
            .with_error_norm(ErrorNorm::l2(L2Reference::Given(input.norm().unwrap())))
            .with_verification(VerificationOptions::new().with_max_exhaustive_points(16));
        let mut backend = CpuBackend::with_threads(1).unwrap();
        let mut context = EvalContext::new(Session::new(backend.engine_mut()), Parallelism::Serial);
        let produced = patched_elementwise::<f64, _, _, _, _>(
            &PointwiseElementwise(TreeTciInterpolator::default()),
            &TreeTciInterpolator::default(),
            &[&input],
            &Product,
            &mut context,
            &options,
        )
        .unwrap()
        .partition;
        let spectator_keys: HashSet<_> = produced.projectors().map(|p| p.get(&sites[1])).collect();
        assert!(spectator_keys.contains(&None) && spectator_keys.contains(&Some(0)));
        let axes = vec![vec![sites[0].clone(), sites[2].clone()]];
        let result = patched_fourier_transform(
            &produced,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let expected = constructed_reference(&tree, &sites, &axes, FourierOptions::forward());
        assert!(
            result_dense(&result)
                .sub(&expected)
                .unwrap()
                .maxabs()
                .unwrap()
                < ROUND_OFF
        );
        assert_eq!(result.report().applied_operator_count, produced.len());
    }
}

#[test]
fn spectator_cells_compose_with_selected_output_regions() {
    let (sites, tree) = spectator_fixture(true, true);
    let state = mixed_spectator_partition(&sites, &tree);
    let axes = vec![vec![sites[0].clone(), sites[2].clone()]];
    let mut options = PatchedFourierOptions::default();
    options.merge_refine.output_depth = Some(1);
    options.merge_refine.output_regions = Some(vec![OutputRegion::new(1, 1)]);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_eq!(result.report().region_count, 4);
    assert_eq!(result.report().applied_operator_count, state.len());
    assert!(result.regions().all(|(p, _)| p.get(&sites[2]) == Some(1)
        && p.get(&sites[1]).is_some()
        && p.get(&sites[3]).is_some()));
    let expected = constructed_reference(&tree, &sites, &axes, FourierOptions::forward())
        .mask_index(&sites[2], 1)
        .unwrap();
    assert!(
        result_dense(&result)
            .sub(&expected)
            .unwrap()
            .maxabs()
            .unwrap()
            < ROUND_OFF
    );
}
#[test]
fn reversed_axes_inverse_restores_input_and_same_order_does_not() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let state = partition(&tree, &asym(&axes));
    let mut bounded = PatchedFourierOptions::default();
    bounded.tolerance.rtol = 1e-12;
    bounded.merge_refine.merge_policy = MergePolicy::RankGoal(4_usize.try_into().unwrap());
    let forward = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &bounded,
        &mut CpuEngine::serial(),
    )
    .unwrap()
    .into_partition()
    .unwrap();
    let inverse_axes: Vec<_> = axes
        .iter()
        .map(|axis| axis.iter().rev().cloned().collect())
        .collect();
    let restored = patched_fourier_transform(
        &forward,
        &0,
        &inverse_axes,
        FourierOptions::inverse(),
        &bounded,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_dense(&result_dense(&restored), &sites, &input, ROUND_OFF);
    let wrong = patched_fourier_transform(
        &forward,
        &0,
        &axes,
        FourierOptions::inverse(),
        &bounded,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let oracle = IdxTensor::from_dense(sites, input).unwrap();
    assert!(result_dense(&wrong).sub(&oracle).unwrap().maxabs().unwrap() > 0.1);
}
#[test]
fn output_regions_restrict_the_returned_transform() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![sites.clone()];
    let input = values(3);
    let tree = chain(&sites, &input, &[0, 1, 2]);
    let state = partition(&tree, &asym(&axes));
    let mut options = PatchedFourierOptions::default();
    options.merge_refine.output_regions = Some(vec![OutputRegion::new(1, 1)]);
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_eq!(result.regions().count(), 4);
    assert!(result.regions().all(|(p, _)| p.get(&sites[2]) == Some(1)));
    let mut expected = dft(&input, &logical_layout(&sites, &axes), -1.0, true);
    for (j, value) in expected.iter_mut().enumerate() {
        if (j >> 2) & 1 == 0 {
            *value = Complex64::new(0.0, 0.0);
        }
    }
    assert_dense(&result_dense(&result), &sites, &expected, ROUND_OFF);
}
#[test]
fn adaptive_bound_covers_constructed_operator_error() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![sites.clone()];
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let prefixes = (0..16)
        .map(|j| {
            sites
                .iter()
                .enumerate()
                .map(|(bit, s)| (s.clone(), (j >> bit) & 1))
                .collect()
        })
        .collect::<Vec<_>>();
    let state = partition(&tree, &prefixes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 0.3;
    options.merge_refine.merge_policy = MergePolicy::RankGoal(2_usize.try_into().unwrap());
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
    assert!(report.compressions > 0, "{report:?}");
    assert!(report.error_bound > 0.0, "{report:?}");
    assert!(report.error_bound <= report.absolute_tolerance);
    let reference = constructed_reference(&tree, &sites, &axes, FourierOptions::forward());
    let error = result_dense(&result)
        .sub(&reference)
        .unwrap()
        .maxabs()
        .unwrap();
    assert!(
        error <= report.error_bound + ROUND_OFF,
        "{error:e} > {}",
        report.error_bound
    );
}
#[test]
fn generic_names_and_multiple_bits_on_one_node() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(3);
    let axes = vec![sites[..2].to_vec()];
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(sites.clone(), input.clone()).unwrap()],
        vec![()],
    )
    .unwrap();
    let state = partition(&tree, &asym(&axes));
    let result = patched_fourier_transform(
        &state,
        &(),
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
    // The canonical reconstruction entry point accepts independent node types too.
    let target = ReconstructionTarget::from_partition(&state, &mut CpuEngine::serial()).unwrap();
    let operator = quantics_fourier_operator(2, FourierOptions::forward()).unwrap();
    let image = ReconstructionTarget::from_subset_operator(
        &target,
        &(),
        &operator,
        &axes[0],
        &SubsetOperatorOptions { unitary: true },
    )
    .unwrap();
    assert!((image.reference_scale() - target.reference_scale()).abs() < ROUND_OFF);
    let tree = chain(&sites, &input, &["zeta", "alpha", "mu"]);
    let result = patched_fourier_transform(
        &partition(&tree, &[vec![]]),
        &"alpha",
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
}
#[test]
fn path_on_branched_tree_is_accepted_but_branching_selection_is_rejected() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(4);
    let source = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(sites.clone(), input.clone()).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let mut topology = SiteIndexNetwork::new();
    for (j, site) in sites.iter().enumerate() {
        topology.add_node(j, HashSet::from([site.clone()])).unwrap();
    }
    for j in 1..4 {
        topology.add_edge(&0, &j).unwrap();
    }
    let tree = source
        .restructure_to(&topology, &RestructureOptions::default())
        .unwrap();
    let state = partition(&tree, &[vec![]]);
    let axes = vec![vec![sites[1].clone(), sites[2].clone()]];
    let result = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    assert_dense(
        &result_dense(&result),
        &sites,
        &dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        ROUND_OFF,
    );
    let error = patched_fourier_transform(
        &state,
        &0,
        &[sites[1..].to_vec()],
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        QuanticsTransformError::InvalidConfiguration { .. }
    ));
    assert!(error.to_string().contains("one tree path"));
}
#[test]
fn validation_and_scheduler_sources_are_preserved() {
    let sites: Vec<_> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let tree = chain(&sites, &values(3), &[0, 1, 2]);
    let state = partition(&tree, &[vec![]]);
    let axes = vec![sites.clone()];
    for invalid_axes in [
        vec![],
        vec![vec![sites[0].clone()]],
        vec![vec![sites[0].clone(); 2]],
        vec![vec![sites[0].clone(), DynIndex::new_dyn(2)]],
        vec![vec![sites[0].clone(), DynIndex::new_dyn(3)]],
    ] {
        assert!(matches!(
            patched_fourier_transform(
                &state,
                &0,
                &invalid_axes,
                FourierOptions::forward(),
                &PatchedFourierOptions::default(),
                &mut CpuEngine::serial()
            ),
            Err(QuanticsTransformError::InvalidConfiguration { .. })
        ));
    }
    let mut options = PatchedFourierOptions::default();
    options.merge_refine.coordinate_groups = Some(vec![CoordinateGroup::new(sites.clone())]);
    assert!(patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial()
    )
    .unwrap_err()
    .to_string()
    .contains("leave it unset"));
    assert!(patched_fourier_transform(
        &state,
        &99,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial()
    )
    .is_err());
    assert!(patched_fourier_transform(
        &PartitionedTreeTN::<usize>::new(),
        &0,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial()
    )
    .is_err());
    let mut options = PatchedFourierOptions::default();
    options.merge_refine.max_work_items = 0;
    let error = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. }
        }
    ));
    assert!(std::error::Error::source(&error).is_some());
    let sparse = partition(&tree, &[vec![(sites[0].clone(), 0)]]);
    assert!(matches!(
        patched_fourier_transform(
            &sparse,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial()
        ),
        Err(QuanticsTransformError::Reconstruction { .. })
    ));
}

#[test]
fn patched_fourier_uniform_matches_exact_and_lanes_bit_identical() {
    let sites: Vec<DynIndex> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[1].clone()],
        vec![sites[2].clone(), sites[3].clone()],
    ];
    let values: Vec<Complex64> = (0..(1usize << sites.len()))
        .map(|k| {
            let x = (k as f64) * 0.17;
            Complex64::new(x.cos(), 0.5 * x.sin())
        })
        .collect();
    let names: Vec<usize> = (0..sites.len()).collect();
    let tree = chain(&sites, &values, &names);
    let mut keys = Vec::new();
    for code in 0..16usize {
        keys.push(vec![
            (sites[0].clone(), (code >> 3) & 1),
            (sites[1].clone(), (code >> 2) & 1),
            (sites[2].clone(), (code >> 1) & 1),
            (sites[3].clone(), code & 1),
        ]);
    }
    let state = partition(&tree, &keys);

    let exact_ref = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    )
    .unwrap();
    let ref_dense = exact_ref
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();

    let uniform_opts = UniformMergeRefineOptions {
        contraction: PartitionedContractionOptions {
            group_sum: tensor4all_partitionedtreetn::GroupSum::Exact(SumEngine::Nary),
            ..Default::default()
        },
        ..Default::default()
    };
    let serial = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &uniform_opts,
    )
    .unwrap();
    assert_eq!(serial.report().stopped_regions, 0);
    assert_eq!(serial.report().region_count, 16);
    let serial_dense = serial
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap();
    assert!(serial_dense.sub(&ref_dense).unwrap().maxabs().unwrap() < 1e-12);

    let make_lanes = |n: usize| {
        TenferroLanes::new((0..n).map(|_| CpuEngine::serial()).collect())
            .expect("one serial CpuEngine per lane")
    };
    let mut l1 = make_lanes(1);
    let mut l2 = make_lanes(2);
    let mut l4 = make_lanes(4);
    let r1 = patched_fourier_transform_uniform_on_lanes(
        &mut l1,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &uniform_opts,
        None,
    )
    .unwrap();
    let r2 = patched_fourier_transform_uniform_on_lanes(
        &mut l2,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &uniform_opts,
        None,
    )
    .unwrap();
    let r4 = patched_fourier_transform_uniform_on_lanes(
        &mut l4,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &uniform_opts,
        None,
    )
    .unwrap();
    let d1 = r1
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    let d2 = r2
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    let d4 = r4
        .into_partition()
        .unwrap()
        .to_treetn()
        .unwrap()
        .to_dense()
        .unwrap()
        .to_vec::<Complex64>()
        .unwrap();
    let d_serial = serial_dense.to_vec::<Complex64>().unwrap();
    let bits = |v: &[Complex64]| -> Vec<(u64, u64)> {
        v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    assert_eq!(bits(&d_serial), bits(&d1));
    assert_eq!(bits(&d1), bits(&d2));
    assert_eq!(bits(&d1), bits(&d4));

    // Truncated uniform patched Fourier transform: error_bound > 0 and bounds actual L2 error.
    let trunc_opts = UniformMergeRefineOptions {
        truncation: tensor4all_treetn::TruncationOptions::default().with_max_bond_dim(2),
        ..Default::default()
    };
    let trunc_serial = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &trunc_opts,
    )
    .unwrap();
    let trunc_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut l2,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &trunc_opts,
        None,
    )
    .unwrap();
    assert!(trunc_serial.report().error_bound > 0.0);
    assert_eq!(
        trunc_serial.report().error_bound.to_bits(),
        trunc_lanes.report().error_bound.to_bits()
    );
    let trunc_dense = result_dense(&trunc_serial);
    let exact_dense = result_dense(
        &patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &PatchedFourierOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap(),
    );
    let actual_err = trunc_dense.distance(&exact_dense).unwrap();
    assert!(
        actual_err <= trunc_serial.report().error_bound + 1e-12,
        "actual_err={actual_err} exceeded error_bound={}",
        trunc_serial.report().error_bound
    );

    // Reversed DynIndex allocation order must give the same transform.
    let mut rev_sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    rev_sites.reverse();
    let rev_tree = chain(&rev_sites, &values[..16], &[0, 1, 2, 3]);
    let rev_state = partition(
        &rev_tree,
        &[
            vec![(rev_sites[0].clone(), 0)],
            vec![(rev_sites[0].clone(), 1)],
        ],
    );
    let rev_axes = vec![rev_sites[0..2].to_vec(), rev_sites[2..4].to_vec()];
    let rev_res = patched_fourier_transform_uniform(
        &rev_state,
        &0,
        &rev_axes,
        FourierOptions::forward(),
        &uniform_opts,
    )
    .unwrap();
    assert_dense(
        &result_dense(&rev_res),
        &rev_sites,
        &dft(
            &values[..16],
            &logical_layout(&rev_sites, &rev_axes),
            -1.0,
            true,
        ),
        ROUND_OFF,
    );

    // Caller-supplied coordinate_groups must be rejected.
    let bad = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            coordinate_groups: Some(vec![CoordinateGroup::new(sites[0..2].to_vec())]),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &bad),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        patched_fourier_transform_uniform_on_lanes(
            &mut l1,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &bad,
            None,
        ),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));

    // Ignored adaptive merge_policy must be rejected.
    let bad_policy = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            merge_policy: MergePolicy::Tolerance,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &bad_policy
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. }
        })
    ));
}

#[test]
fn patched_fourier_transform_uniform_on_lanes_zero_global_engine_entry() {
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    // 4-site chain with 1 leaf spectator (sites[3]):
    // - monotone axis [sites[0], sites[1], sites[2]]
    // - non-monotone axis [sites[0], sites[2], sites[1]]
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let mono_axes = vec![vec![sites[0].clone(), sites[1].clone(), sites[2].clone()]];
    let nonmono_axes = vec![vec![sites[0].clone(), sites[2].clone(), sites[1].clone()]];
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    let entered = Arc::new(Barrier::new(2));
    let entered_bg = Arc::clone(&entered);
    let hold_duration = Duration::from_millis(600);
    let holder = std::thread::spawn(move || {
        tensor4all_tensorbackend::with_default_backend(|_ctx| {
            entered_bg.wait();
            std::thread::sleep(hold_duration);
        });
    });

    entered.wait();
    let start = Instant::now();

    let res_mono = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &mono_axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap();
    let res_nonmono = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &nonmono_axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
        None,
    )
    .unwrap();

    let elapsed = start.elapsed();
    holder.join().unwrap();

    assert!(
        elapsed < hold_duration,
        "patched_fourier_transform_uniform_on_lanes blocked on global backend ({elapsed:?} >= {hold_duration:?})"
    );
    assert_dense(
        &result_dense(&res_mono),
        &sites,
        &dft(&input, &logical_layout(&sites, &mono_axes), -1.0, true),
        ROUND_OFF,
    );
    assert_dense(
        &result_dense(&res_nonmono),
        &sites,
        &dft(&input, &logical_layout(&sites, &nonmono_axes), -1.0, true),
        ROUND_OFF,
    );
}

#[test]
fn patched_fourier_refuses_derived_regions() {
    use tensor4all_partitionedtreetn::{
        DerivationKind, DerivedRegion, DerivedTag, PartitionedTreeTNError,
    };

    let sites = vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)];
    let tree = TreeTN::from_tensors(
        vec![IdxTensor::from_dense(sites.clone(), vec![1.0_f64; 4]).unwrap()],
        vec![0usize],
    )
    .unwrap();
    let axes = vec![sites.clone()];
    let p0 = Projector::from_pairs([(sites[0].clone(), 0)]).unwrap();
    let p1 = Projector::from_pairs([(sites[0].clone(), 1)]).unwrap();
    let state = partition(&tree, &[vec![(sites[0].clone(), 0)]])
        .with_derived_regions(vec![DerivedRegion {
            target: p1.clone(),
            sources: vec![p0],
            tag: DerivedTag(17),
            tag_name: "fourier_sym".to_string(),
            kind: DerivationKind::Exact,
        }])
        .unwrap();

    let assert_refused = |res: Result<_, QuanticsTransformError>| {
        let err = res.expect_err("expected DerivedRegion refusal");
        match err {
            QuanticsTransformError::Reconstruction {
                source:
                    PartitionedTreeTNError::DerivedRegion {
                        projector,
                        tag,
                        tag_name,
                        kind,
                    },
            } => {
                assert_eq!(projector, p1);
                assert_eq!(tag, DerivedTag(17));
                assert_eq!(tag_name, "fourier_sym");
                assert_eq!(kind, DerivationKind::Exact);
            }
            other => panic!("expected Reconstruction(DerivedRegion), got {other:?}"),
        }
    };

    assert_refused(patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &PatchedFourierOptions::default(),
        &mut CpuEngine::serial(),
    ));
    assert_refused(patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
    ));
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    assert_refused(patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
        None,
    ));
}

#[test]
fn uniform_stage0_leaf_qft_respects_truncation_bound() {
    use tensor4all_core::SvdTruncationPolicy;
    use tensor4all_treetn::TruncationOptions;

    // 2D state with R = 3 bits per axis (6 sites total), patched on the MSB of
    // each axis (patch_depth = 1), leaving m = 2 free bits per axis (2m = 4
    // free sites per patch).
    let sites: Vec<DynIndex> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let axis0 = vec![sites[0].clone(), sites[1].clone(), sites[2].clone()];
    let axis1 = vec![sites[3].clone(), sites[4].clone(), sites[5].clone()];
    let axes = vec![axis0.clone(), axis1.clone()];

    // Non-trivial smooth-ish 2D signal so both exact QFT and truncated QFT are
    // well-conditioned while exact Stage 0 leaf MPO application inflates bonds
    // well above `cap = 4`.
    let n = 1usize << 6;
    let data: Vec<Complex64> = (0..n)
        .map(|idx| {
            let x = (idx & 0b111) as f64 / 8.0;
            let y = ((idx >> 3) & 0b111) as f64 / 8.0;
            let re = (2.0 * std::f64::consts::PI * (x + 0.3 * y)).cos()
                + 0.4 * (4.0 * std::f64::consts::PI * x * y).sin()
                + 0.25 * (x - y).powi(2);
            let im = 0.5 * (2.0 * std::f64::consts::PI * (y - 0.2 * x)).sin();
            Complex64::new(re, im)
        })
        .collect();
    let names: Vec<usize> = (0..6).collect();
    let tree = chain(&sites, &data, &names);

    let mut prefixes = Vec::new();
    for b0 in 0..2 {
        for b1 in 0..2 {
            prefixes.push(vec![(axis0[0].clone(), b0), (axis1[0].clone(), b1)]);
        }
    }
    let state = partition(&tree, &prefixes);

    let cap = 4usize;
    let policy = SvdTruncationPolicy::new(1e-12)
        .with_squared_values()
        .with_discarded_tail_sum();
    let trunc = TruncationOptions::default()
        .with_svd_policy(policy)
        .with_max_bond_dim(cap);

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();

    // Negative control: default `TruncationOptions::default()` keeps Stage 0
    // leaf QFT exact (uncapped rank 8 on this 2D R = 3, m = 2 fixture).
    let stage0_exact_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let stage0_exact = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &stage0_exact_opts,
    )
    .unwrap();
    assert_eq!(
        stage0_exact.report().max_bond_dim,
        8,
        "expected exact default Stage 0 leaf QFT rank 8"
    );

    // (a) Stage 0 only (output_depth = 0): leaf QFT MPO application must stay
    // bounded by `cap` on both serial and `_on_lanes`.
    let stage0_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(0),
            ..Default::default()
        },
        truncation: trunc,
        ..Default::default()
    };
    let stage0_serial = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &stage0_opts,
    )
    .unwrap();
    assert!(
        stage0_serial.report().max_bond_dim <= cap,
        "Stage 0 leaf QFT exceeded max_bond_dim={cap}: got {}",
        stage0_serial.report().max_bond_dim
    );

    let stage0_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &stage0_opts,
        None,
    )
    .unwrap();
    assert!(
        stage0_lanes.report().max_bond_dim <= cap,
        "Stage 0 leaf QFT (_on_lanes) exceeded max_bond_dim={cap}: got {}",
        stage0_lanes.report().max_bond_dim
    );
    assert_eq!(
        stage0_serial.report().max_bond_dim,
        stage0_lanes.report().max_bond_dim
    );

    // (a1) Stage 0 with `max_bond_dim` only (`svd_policy: None`).
    let cap_only_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(0),
            ..Default::default()
        },
        truncation: TruncationOptions::default().with_max_bond_dim(cap),
        ..Default::default()
    };
    let stage0_cap_only = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &cap_only_opts,
    )
    .unwrap();
    assert!(
        stage0_cap_only.report().max_bond_dim <= cap,
        "Stage 0 leaf QFT with max_bond_dim-only exceeded {cap}: got {}",
        stage0_cap_only.report().max_bond_dim
    );

    // (a2) Stage 0 with `svd_policy` only (`max_bond_dim: None`): verify that
    // `truncation.svd_policy()` alone bounds Stage 0 leaf QFT rank below the
    // uncapped rank (8) on both serial and `_on_lanes`.
    let policy_only_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(0),
            ..Default::default()
        },
        truncation: TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-1)),
        ..Default::default()
    };
    let stage0_policy_only = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &policy_only_opts,
    )
    .unwrap();
    let stage0_policy_only_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &policy_only_opts,
        None,
    )
    .unwrap();
    assert!(
        stage0_policy_only.report().max_bond_dim < 8,
        "Stage 0 leaf QFT with svd_policy-only (max_bond_dim: None) did not truncate below uncapped rank 8: got {}",
        stage0_policy_only.report().max_bond_dim
    );
    assert_eq!(
        stage0_policy_only.report().max_bond_dim,
        stage0_policy_only_lanes.report().max_bond_dim
    );

    // (b) Full transform accuracy vs exact uncapped uniform reference on the
    // same `state`, plus (c) serial vs `_on_lanes` parity.
    let exact_uniform = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions::default(),
    )
    .unwrap();
    let exact_ref = result_dense(&exact_uniform);
    let exact_ref_norm = exact_ref.norm().unwrap();

    let accurate_trunc = TruncationOptions::default()
        .with_svd_policy(policy)
        .with_max_bond_dim(16);
    let full_opts = UniformMergeRefineOptions {
        truncation: accurate_trunc,
        ..Default::default()
    };
    let full_serial =
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &full_opts)
            .unwrap();
    let full_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &full_opts,
        None,
    )
    .unwrap();
    assert!(full_serial.report().max_bond_dim <= 16);
    assert_eq!(
        full_serial.report().max_bond_dim,
        full_lanes.report().max_bond_dim
    );

    let dense_serial = result_dense(&full_serial);
    let dense_lanes = result_dense(&full_lanes);
    let rel_err = dense_serial.sub(&exact_ref).unwrap().norm().unwrap() / exact_ref_norm;
    assert!(
        rel_err < 1e-10,
        "bounded uniform patched Fourier relative error too large: {rel_err}"
    );
    let parity_diff = dense_serial.sub(&dense_lanes).unwrap().norm().unwrap();
    assert!(
        parity_diff == 0.0,
        "serial vs _on_lanes parity diff expected 0.0, got {parity_diff}"
    );

    // Tightly capped full-depth run (`max_bond_dim = 4`): stays bounded,
    // preserves bit-for-bit serial vs `_on_lanes` parity, and stays within
    // a finite relative deviation of the exact uncapped uniform reference.
    let tight_opts = UniformMergeRefineOptions {
        truncation: trunc,
        ..Default::default()
    };
    let tight_serial = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &tight_opts,
    )
    .unwrap();
    let tight_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &tight_opts,
        None,
    )
    .unwrap();
    assert!(tight_serial.report().max_bond_dim <= cap);
    assert_eq!(
        tight_serial.report().max_bond_dim,
        tight_lanes.report().max_bond_dim
    );
    let tight_dense_serial = result_dense(&tight_serial);
    let tight_dense_lanes = result_dense(&tight_lanes);
    let tight_rel_err =
        tight_dense_serial.sub(&exact_ref).unwrap().norm().unwrap() / exact_ref_norm;
    assert!(
        tight_rel_err.is_finite() && tight_rel_err < 1.0,
        "tightly capped uniform patched Fourier relative error out of range: {tight_rel_err}"
    );
    assert_eq!(
        tight_dense_serial
            .sub(&tight_dense_lanes)
            .unwrap()
            .norm()
            .unwrap(),
        0.0,
        "tightly capped serial vs _on_lanes parity diff expected 0.0"
    );
}

#[test]
fn patched_fourier_transform_uniform_separable_triangular_spectator_filter() {
    use std::collections::HashMap;
    use tensor4all_quanticstransform::OutputRegion;

    // 2D state with 3 bits per axis: axis 0 = sites[0..3], axis 1 = sites[3..6].
    // Pass 1 transforms axis 0 with output_depth = 2 (n_p = 4 patches on axis 0).
    // Pass 2 transforms axis 1 with output_depth = 2 and a spectator-keyed filter
    // selecting the triangular region 0 <= p_0 <= p_1 < 4 (10 patches vs 16 full).
    let sites: Vec<_> = (0..6).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(6);
    let tree = chain(&sites, &input, &[0, 1, 2, 3, 4, 5]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let axis0 = sites[0..3].to_vec();
    let axis1 = sites[3..6].to_vec();
    let depth = 2usize;
    let n_p = 1usize << depth;
    let expected_triangular = n_p * (n_p + 1) / 2;

    let pass1_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(depth),
            ..Default::default()
        },
        ..Default::default()
    };
    let pass1 = patched_fourier_transform_uniform(
        &state,
        &0,
        std::slice::from_ref(&axis0),
        FourierOptions::forward(),
        &pass1_opts,
    )
    .unwrap()
    .into_partition()
    .unwrap();
    assert_eq!(pass1.len(), n_p);

    // Full-box pass 2 reference (16 patches).
    let full_pass2 = patched_fourier_transform_uniform(
        &pass1,
        &0,
        std::slice::from_ref(&axis1),
        FourierOptions::forward(),
        &pass1_opts,
    )
    .unwrap();
    assert_eq!(full_pass2.report().region_count, n_p * n_p);

    // Build spectator-keyed triangular filter over axis 0's reversed output bits
    // (axis0[2] is MSB of p_0, axis0[1] is next bit).
    let mut by_spectator: HashMap<Projector, Vec<OutputRegion>> = HashMap::new();
    let mut triangular_projectors: Vec<Projector> = Vec::new();
    for p0 in 0..n_p {
        let b0 = (p0 >> 1) & 1;
        let b1 = p0 & 1;
        let spec_proj =
            Projector::from_pairs([(axis0[2].clone(), b0), (axis0[1].clone(), b1)]).unwrap();
        let regions: Vec<OutputRegion> = (p0..n_p).map(|p1| OutputRegion::new(depth, p1)).collect();
        by_spectator.insert(spec_proj, regions);

        for p1 in p0..n_p {
            let c0 = (p1 >> 1) & 1;
            let c1 = p1 & 1;
            triangular_projectors.push(
                Projector::from_pairs([
                    (axis0[2].clone(), b0),
                    (axis0[1].clone(), b1),
                    (axis1[2].clone(), c0),
                    (axis1[1].clone(), c1),
                ])
                .unwrap(),
            );
        }
    }

    let tri_opts = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(depth),
            ..Default::default()
        },
        output_regions_by_spectator: Some(by_spectator),
        ..Default::default()
    };
    let tri_serial = patched_fourier_transform_uniform(
        &pass1,
        &0,
        std::slice::from_ref(&axis1),
        FourierOptions::forward(),
        &tri_opts,
    )
    .unwrap();
    assert_eq!(tri_serial.report().region_count, expected_triangular);
    assert_eq!(tri_serial.report().work_items_per_level, vec![4, 6, 10]);
    assert!(tri_serial.report().peak_work_items < n_p * n_p);

    let full_restricted_part = full_pass2
        .into_partition()
        .unwrap()
        .restrict(&triangular_projectors)
        .unwrap();
    let full_restricted = full_restricted_part
        .iter()
        .map(|(_, sd)| sd.data().to_dense().unwrap())
        .reduce(|acc, t| acc.add(&t).unwrap())
        .unwrap();
    let tri_dense = result_dense(&tri_serial);
    let diff = tri_dense.sub(&full_restricted).unwrap().norm().unwrap();
    assert!(
        diff < 1e-12,
        "separable triangular patched Fourier diverged from restricted full-box: diff={diff}"
    );

    for n_lanes in [1usize, 2, 4] {
        let mut lanes =
            TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        let tri_lanes = patched_fourier_transform_uniform_on_lanes(
            &mut lanes,
            &pass1,
            &0,
            std::slice::from_ref(&axis1),
            FourierOptions::forward(),
            &tri_opts,
            None,
        )
        .unwrap();
        assert_eq!(tri_lanes.report().region_count, expected_triangular);
        assert_eq!(
            tri_lanes.report().work_items_per_level,
            tri_serial.report().work_items_per_level
        );
        let lane_dense = result_dense(&tri_lanes);
        assert_eq!(
            tri_dense.sub(&lane_dense).unwrap().norm().unwrap(),
            0.0,
            "lane parity mismatch for n_lanes={n_lanes}"
        );
    }
}

fn deterministic_complex_values(len: usize, seed: u64) -> Vec<Complex64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    (0..len).map(|_| Complex64::new(next(), next())).collect()
}

fn build_partitioned_chain(
    sites: &[DynIndex],
    prefixes: &[Vec<(DynIndex, usize)>],
    seed: u64,
) -> PartitionedTreeTN<usize> {
    let n_sites = sites.len();
    let bond = 3usize;
    let bonds: Vec<DynIndex> = (0..n_sites.saturating_sub(1))
        .map(|_| DynIndex::new_dyn(bond))
        .collect();
    let mut tensors = Vec::with_capacity(n_sites);
    for i in 0..n_sites {
        let mut inds = Vec::new();
        if i > 0 {
            inds.push(bonds[i - 1].clone());
        }
        inds.push(sites[i].clone());
        if i + 1 < n_sites {
            inds.push(bonds[i].clone());
        }
        let len: usize = inds.iter().map(|idx| idx.dim).product();
        let vals = deterministic_complex_values(len, seed + i as u64);
        tensors.push(IdxTensor::from_dense(inds, vals).unwrap());
    }
    let nodes: Vec<usize> = (0..n_sites).collect();
    let tree = TreeTN::from_tensors(tensors, nodes).unwrap();
    let base = SubDomainTreeTN::from_treetn(tree).unwrap();
    let mut subdomains = Vec::with_capacity(prefixes.len());
    for prefix in prefixes {
        let proj = Projector::from_pairs(prefix.iter().cloned()).unwrap();
        if let Some(sd) = base.project(&proj).unwrap() {
            subdomains.push(sd);
        }
    }
    PartitionedTreeTN::from_subdomains(subdomains).unwrap()
}

#[test]
fn uniform_sequential_agrees_with_fused_two_and_three_axes_with_and_without_spectators() {
    use tensor4all_core::SvdTruncationPolicy;

    let cases: Vec<(&str, Vec<usize>, usize, u64)> = vec![
        ("2d_no_spec", vec![3, 3], 0, 101),
        ("2d_with_spec", vec![2, 3], 2, 202),
        ("3d_no_spec", vec![2, 2, 2], 0, 303),
        ("3d_with_spec", vec![2, 2, 2], 1, 404),
    ];

    for (label, axis_lens, n_spec, seed) in cases {
        let mut all_sites = Vec::new();
        let mut axes = Vec::new();
        for &len in &axis_lens {
            let axis: Vec<DynIndex> = (0..len).map(|_| DynIndex::new_dyn(2)).collect();
            all_sites.extend(axis.iter().cloned());
            axes.push(axis);
        }
        let spec_sites: Vec<DynIndex> = (0..n_spec).map(|_| DynIndex::new_dyn(2)).collect();
        all_sites.extend(spec_sites.iter().cloned());

        let mut prefixes = asym(&axes);
        if n_spec > 0 {
            let mut expanded = Vec::new();
            for p in &prefixes {
                for s_val in 0..2usize {
                    let mut entry = p.clone();
                    entry.push((spec_sites[0].clone(), s_val));
                    expanded.push(entry);
                }
            }
            prefixes = expanded;
        }
        let state = build_partitioned_chain(&all_sites, &prefixes, seed);

        // Exact and truncated comparisons for both normalize=true and normalize=false.
        for normalize in [true, false] {
            let f_opts = FourierOptions {
                normalize,
                ..FourierOptions::forward()
            };
            let fused_exact = patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                f_opts.clone(),
                &UniformMergeRefineOptions::default(),
            )
            .unwrap();
            let seq_exact = patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                f_opts.clone(),
                &UniformMergeRefineOptions {
                    axis_order: AxisOrder::Sequential,
                    ..Default::default()
                },
            )
            .unwrap();
            let exact_ref = result_dense(&fused_exact);
            let diff_exact = exact_ref
                .sub(&result_dense(&seq_exact))
                .unwrap()
                .norm()
                .unwrap();
            assert!(
                diff_exact < 1e-10 * exact_ref.norm().unwrap().max(1.0),
                "{label} (normalize={normalize}) exact Fused vs Sequential diverged: diff={diff_exact}"
            );

            // Truncated comparison on a multi-site chain: verify SVD truncation actually runs.
            let trunc = TruncationOptions::default()
                .with_svd_policy(SvdTruncationPolicy::new(1e-2))
                .with_max_bond_dim(3);
            let fused_trunc = patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                f_opts.clone(),
                &UniformMergeRefineOptions {
                    truncation: trunc,
                    ..Default::default()
                },
            )
            .unwrap();
            let seq_trunc = patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                f_opts,
                &UniformMergeRefineOptions {
                    truncation: trunc,
                    axis_order: AxisOrder::Sequential,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                fused_trunc.report().error_bound > 0.0,
                "{label} (normalize={normalize}) expected nonzero fused error_bound"
            );
            assert!(
                seq_trunc.report().error_bound > 0.0,
                "{label} (normalize={normalize}) expected nonzero sequential error_bound"
            );
            let diff_trunc = result_dense(&fused_trunc)
                .sub(&result_dense(&seq_trunc))
                .unwrap()
                .norm()
                .unwrap();
            // Stage 0 leaf truncation is unmeasured in uniform mode; check agreement within
            // combined butterfly bounds plus a small relative margin for Stage 0.
            let bound = fused_trunc.report().error_bound
                + seq_trunc.report().error_bound
                + 0.1 * exact_ref.norm().unwrap();
            assert!(
                diff_trunc <= bound,
                "{label} (normalize={normalize}) truncated Fused vs Sequential exceeded bound: diff={diff_trunc}, bound={bound}"
            );
        }

        // Verify unnormalized error_bound includes remaining-axis amplification.
        let trunc_amp = TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1e-2))
            .with_max_bond_dim(3);
        let seq_norm = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                truncation: trunc_amp,
                axis_order: AxisOrder::Sequential,
                ..Default::default()
            },
        )
        .unwrap();
        let seq_unnorm = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions {
                normalize: false,
                ..FourierOptions::forward()
            },
            &UniformMergeRefineOptions {
                truncation: trunc_amp,
                axis_order: AxisOrder::Sequential,
                ..Default::default()
            },
        )
        .unwrap();
        let total_bits: usize = axis_lens.iter().sum();
        let expected_scale = 2.0_f64.powf(0.5 * total_bits as f64);
        let ratio = seq_unnorm.report().error_bound / seq_norm.report().error_bound;
        assert!(
            (ratio - expected_scale).abs() / expected_scale < 0.1,
            "{label} unnormalized/normalized error_bound ratio={ratio}, expected={expected_scale}"
        );
    }
}

#[test]
fn uniform_sequential_output_regions_per_axis_matches_fused() {
    let axis0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = Vec::new();
    all_sites.extend(axis0.iter().cloned());
    all_sites.extend(axis1.iter().cloned());
    let axes = vec![axis0, axis1];
    let prefixes = asym(&axes);
    let state = build_partitioned_chain(&all_sites, &prefixes, 505);

    let regions = vec![OutputRegion::per_axis([(1, 0), (2, 0b10)])];
    let fused = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_regions: Some(regions.clone()),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let seq = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_regions: Some(regions),
                ..Default::default()
            },
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();

    // 3 bits each -> full box has 64 regions; (1,0) x (2,0b10) has 4 * 2 = 8 regions.
    assert_eq!(fused.report().region_count, 8);
    assert_eq!(seq.report().region_count, 8);
    let diff = result_dense(&fused)
        .sub(&result_dense(&seq))
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        diff < 1e-11,
        "per-axis output_regions Fused vs Sequential diverged: diff={diff}"
    );
}

#[test]
fn uniform_sequential_on_lanes_bit_identical_across_lane_counts() {
    use tensor4all_core::SvdTruncationPolicy;

    let axis0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let spec = DynIndex::new_dyn(2);
    let mut all_sites = Vec::new();
    all_sites.extend(axis0.iter().cloned());
    all_sites.extend(axis1.iter().cloned());
    all_sites.push(spec.clone());
    let axes = vec![axis0, axis1];
    let mut prefixes = Vec::new();
    for p in asym(&axes) {
        for s in 0..2usize {
            let mut entry = p.clone();
            entry.push((spec.clone(), s));
            prefixes.push(entry);
        }
    }
    let state = build_partitioned_chain(&all_sites, &prefixes, 707);
    let opts = UniformMergeRefineOptions {
        truncation: TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1e-2))
            .with_max_bond_dim(3),
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };

    let mut lanes1 = TenferroLanes::new(vec![CpuEngine::serial()]).unwrap();
    let ref_res = patched_fourier_transform_uniform_on_lanes(
        &mut lanes1,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &opts,
        None,
    )
    .unwrap();
    assert!(
        ref_res.report().error_bound > 0.0,
        "expected nonzero truncation error_bound in on_lanes bit-identity test"
    );
    let ref_dense = result_dense(&ref_res);

    for n_lanes in [2usize, 4] {
        let mut lanes =
            TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
        let res = patched_fourier_transform_uniform_on_lanes(
            &mut lanes,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &opts,
            None,
        )
        .unwrap();
        assert_eq!(res.report().region_count, ref_res.report().region_count);
        assert_eq!(
            res.report().error_bound.to_bits(),
            ref_res.report().error_bound.to_bits(),
            "error_bound not bit-identical for n_lanes={n_lanes}"
        );
        let diff = ref_dense.sub(&result_dense(&res)).unwrap().norm().unwrap();
        assert_eq!(
            diff, 0.0,
            "sequential uniform on_lanes not bit-identical for n_lanes={n_lanes}"
        );
    }
}

#[test]
fn uniform_sequential_validation_rejects_invalid_options() {
    let axis0: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = Vec::new();
    all_sites.extend(axis0.iter().cloned());
    all_sites.extend(axis1.iter().cloned());
    let axes = vec![axis0, axis1];
    let state = build_partitioned_chain(&all_sites, &asym(&axes), 808);

    // Wrong number of axes in OutputRegion::new (1 instead of 2).
    let bad_region = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_regions: Some(vec![OutputRegion::new(1, 0)]),
            ..Default::default()
        },
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &bad_region
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // Empty output_regions.
    let empty_regions = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_regions: Some(vec![]),
            ..Default::default()
        },
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &empty_regions,
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // output_regions_by_spectator with Sequential is rejected.
    let by_spec = UniformMergeRefineOptions {
        output_regions_by_spectator: Some(HashMap::new()),
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &by_spec),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // Setting both output_regions and output_regions_by_spectator is rejected.
    let both_filters = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_regions: Some(vec![OutputRegion::per_axis([(1, 0), (1, 0)])]),
            ..Default::default()
        },
        output_regions_by_spectator: Some(HashMap::new()),
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &both_filters,
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // Non-Cartesian multi-region output_regions (diagonal quadrants) is rejected upfront.
    let non_cartesian = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_regions: Some(vec![
                OutputRegion::per_axis([(1, 0), (1, 0)]),
                OutputRegion::per_axis([(1, 1), (1, 1)]),
            ]),
            ..Default::default()
        },
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &non_cartesian,
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // output_depth exceeding max axis length is rejected upfront.
    let too_deep = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(3),
            ..Default::default()
        },
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };
    assert!(matches!(
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &too_deep),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // Partial output_depth below an intermediate axis's input prefix depth is rejected upfront.
    for depth in [0usize, 1usize] {
        let partial = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(depth),
                ..Default::default()
            },
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        };
        assert!(
            matches!(
                patched_fourier_transform_uniform(
                    &state,
                    &0,
                    &axes,
                    FourierOptions::forward(),
                    &partial,
                ),
                Err(QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::InvalidOptions { .. },
                })
            ),
            "expected InvalidOptions for partial output_depth={depth}"
        );
    }
    // Out-of-bounds output_regions (depth > axis_len and prefix >= 2^depth) are
    // rejected consistently in both Fused and Sequential via shared validation.
    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        let too_deep_region = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_regions: Some(vec![OutputRegion::per_axis([(3, 0), (1, 0)])]),
                ..Default::default()
            },
            axis_order,
            ..Default::default()
        };
        assert!(matches!(
            patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &too_deep_region,
            ),
            Err(QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidOptions { .. },
            })
        ));

        let bad_prefix_region = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_regions: Some(vec![OutputRegion::per_axis([(1, 2), (1, 0)])]),
                ..Default::default()
            },
            axis_order,
            ..Default::default()
        };
        assert!(matches!(
            patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &bad_prefix_region,
            ),
            Err(QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidOptions { .. },
            })
        ));
    }
}

#[test]
fn uniform_sequential_rejects_certified_and_accepts_valid_variants() {
    use tensor4all_quanticstransform::ReconstructionTolerance;

    // Regression fixture from #1728: 2-axis [3, 3] bond-3 chain,
    // normalize = true, rtol = 0.2, share = 0.5, max_bond_dim = 1.
    let axis0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = Vec::new();
    all_sites.extend(axis0.iter().cloned());
    all_sites.extend(axis1.iter().cloned());
    let axes = vec![axis0.clone(), axis1];
    let state = build_partitioned_chain(&all_sites, &asym(&axes), 101);
    let exact_norm = state.norm().unwrap();

    let certified_seq = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            application: OperatorApplication::certified(0.5),
            ..Default::default()
        },
        truncation: TruncationOptions::default().with_max_bond_dim(1),
        tolerance: Some(ReconstructionTolerance {
            rtol: 0.2,
            atol: 0.0,
        }),
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    for normalize in [true, false] {
        let fourier = FourierOptions {
            normalize,
            ..FourierOptions::forward()
        };
        assert!(
            matches!(
                patched_fourier_transform_uniform(
                    &state,
                    &0,
                    &axes,
                    fourier.clone(),
                    &certified_seq,
                ),
                Err(QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::InvalidOptions { .. },
                })
            ),
            "expected InvalidOptions for Sequential + Certified (normalize={normalize})"
        );
        assert!(
            matches!(
                patched_fourier_transform_uniform_on_lanes(
                    &mut lanes,
                    &state,
                    &0,
                    &axes,
                    fourier,
                    &certified_seq,
                    None,
                ),
                Err(QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::InvalidOptions { .. },
                })
            ),
            "expected InvalidOptions on lanes for Sequential + Certified (normalize={normalize})"
        );
    }

    // Single-axis Sequential + Certified is also rejected up front.
    let single_state = build_partitioned_chain(
        &all_sites,
        &[vec![(axis0[0].clone(), 0)], vec![(axis0[0].clone(), 1)]],
        101,
    );
    assert!(matches!(
        patched_fourier_transform_uniform(
            &single_state,
            &0,
            std::slice::from_ref(&axis0),
            FourierOptions::forward(),
            &certified_seq,
        ),
        Err(QuanticsTransformError::Reconstruction {
            source: PartitionedTreeTNError::InvalidOptions { .. },
        })
    ));

    // Accepted variants still run on the same fixture:
    // 1. Sequential + Exact (both exact and truncated)
    let exact_seq = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(exact_seq.report().error_bound, 0.0);
    let exact_dense = result_dense(&exact_seq);

    let trunc_seq = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: TruncationOptions::default().with_max_bond_dim(1),
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(trunc_seq.report().error_bound > 0.0);
    assert_eq!(trunc_seq.report().application_error_bound, None);

    // Single-axis Sequential + Exact falls through to the fused scheduler cleanly.
    let single_seq = patched_fourier_transform_uniform(
        &single_state,
        &0,
        std::slice::from_ref(&axis0),
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(single_seq.report().error_bound, 0.0);

    // 2. Fused + Certified still runs and keeps absolute_tolerance pinned to 0.2 * exact_norm.
    let certified_fused = UniformMergeRefineOptions {
        axis_order: AxisOrder::Fused,
        ..certified_seq
    };
    let fused_res = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &certified_fused,
    )
    .unwrap();
    let expected_tol = 0.2 * exact_norm;
    assert!(
        (fused_res.report().absolute_tolerance - expected_tol).abs() < 1e-12 * expected_tol,
        "Fused Certified absolute_tolerance={}, expected {expected_tol}",
        fused_res.report().absolute_tolerance
    );
    assert!(fused_res.report().application_error_bound.is_some());
    assert!(
        fused_res.report().error_bound <= fused_res.report().absolute_tolerance,
        "Fused Certified error_bound={} exceeded absolute_tolerance={}",
        fused_res.report().error_bound,
        fused_res.report().absolute_tolerance
    );
    let dense_err = result_dense(&fused_res)
        .sub(&exact_dense)
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        dense_err <= fused_res.report().error_bound + 1e-10 * exact_norm,
        "Fused Certified dense error {dense_err} exceeded error_bound {}",
        fused_res.report().error_bound
    );

    // 3. Measured remains rejected under both Fused and Sequential.
    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        let measured = UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                application: OperatorApplication::Measured(ApplyOptions::zipup()),
                ..Default::default()
            },
            axis_order,
            ..Default::default()
        };
        assert!(matches!(
            patched_fourier_transform_uniform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &measured,
            ),
            Err(QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidOptions { .. },
            })
        ));
    }
}

#[test]
fn uniform_sequential_unequal_axes_output_depth_clamp_and_partial_depth() {
    // (a) Per-pass output_depth clamp on unequal-length axes:
    //     [3, 2] with output_depth: Some(3) clamps pass 1 (axis 1, len 2) to depth 2;
    //     [2, 3] with output_depth: Some(3) clamps pass 0 (axis 0, len 2) to depth 2.
    for (axis_lens, expected_final_levels, seed) in [
        ([3usize, 2usize], 2usize, 611u64),
        ([2usize, 3usize], 3usize, 612u64),
    ] {
        let axis0: Vec<DynIndex> = (0..axis_lens[0]).map(|_| DynIndex::new_dyn(2)).collect();
        let axis1: Vec<DynIndex> = (0..axis_lens[1]).map(|_| DynIndex::new_dyn(2)).collect();
        let mut all_sites = Vec::new();
        all_sites.extend(axis0.iter().cloned());
        all_sites.extend(axis1.iter().cloned());
        let axes = vec![axis0, axis1];
        let state = build_partitioned_chain(&all_sites, &asym(&axes), seed);

        let fused = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(3),
                    ..Default::default()
                },
                axis_order: AxisOrder::Fused,
                ..Default::default()
            },
        )
        .unwrap();
        let seq = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(3),
                    ..Default::default()
                },
                axis_order: AxisOrder::Sequential,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(fused.report().region_count, 32);
        assert_eq!(seq.report().region_count, 32);
        assert_eq!(seq.report().level_count, expected_final_levels);
        let diff = result_dense(&fused)
            .sub(&result_dense(&seq))
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            diff < 1e-11,
            "axis_lens={axis_lens:?} output_depth=Some(3) Fused vs Sequential diverged: diff={diff}"
        );
        assert_eq!(seq.into_partition().unwrap().len(), 32);
    }

    // (b) Accepted partial output_depth cases (including depth-clamped shorter axis
    //     and shallower-than-axis-length intermediate depth).
    let axis0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    let mut all_sites = Vec::new();
    all_sites.extend(axis0.iter().cloned());
    all_sites.extend(axis1.iter().cloned());
    let axes = vec![axis0.clone(), axis1.clone()];

    // Shallow input partition: depth 1 on axis 0, depth 1 on axis 1 (4 leaves).
    let mut shallow_prefixes = Vec::new();
    for b0 in 0..2 {
        for b1 in 0..2 {
            shallow_prefixes.push(vec![(axis0[0].clone(), b0), (axis1[0].clone(), b1)]);
        }
    }
    let shallow_state = build_partitioned_chain(&all_sites, &shallow_prefixes, 613);

    for (depth, expected_regions) in [(1usize, 4usize), (2usize, 16usize)] {
        let fused = patched_fourier_transform_uniform(
            &shallow_state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(depth),
                    ..Default::default()
                },
                axis_order: AxisOrder::Fused,
                ..Default::default()
            },
        )
        .unwrap();
        let seq = patched_fourier_transform_uniform(
            &shallow_state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(depth),
                    ..Default::default()
                },
                axis_order: AxisOrder::Sequential,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fused.report().region_count, expected_regions);
        assert_eq!(seq.report().region_count, expected_regions);
        assert_eq!(seq.report().level_count, depth);
        let diff = result_dense(&fused)
            .sub(&result_dense(&seq))
            .unwrap()
            .norm()
            .unwrap();
        assert!(
            diff < 1e-11,
            "shallow [3, 2] output_depth=Some({depth}) Fused vs Sequential diverged: diff={diff}"
        );
        assert_eq!(seq.into_partition().unwrap().len(), expected_regions);
    }

    // Accepted partial output_depth where the final axis retains multiple terms per region:
    // depth 1 on intermediate axis 0, depth 2 on final axis 1, output_depth = Some(1).
    let mut deep_final_prefixes = Vec::new();
    for b0 in 0..2 {
        for c0 in 0..2 {
            for c1 in 0..2 {
                deep_final_prefixes.push(vec![
                    (axis0[0].clone(), b0),
                    (axis1[0].clone(), c0),
                    (axis1[1].clone(), c1),
                ]);
            }
        }
    }
    let deep_final_state = build_partitioned_chain(&all_sites, &deep_final_prefixes, 614);
    let fused_multi = patched_fourier_transform_uniform(
        &deep_final_state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(1),
                ..Default::default()
            },
            axis_order: AxisOrder::Fused,
            ..Default::default()
        },
    )
    .unwrap();
    let seq_multi = patched_fourier_transform_uniform(
        &deep_final_state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: MergeRefineOptions {
                output_depth: Some(1),
                ..Default::default()
            },
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fused_multi.report().region_count, 4);
    assert_eq!(seq_multi.report().region_count, 4);
    assert_eq!(seq_multi.report().term_count, 8);
    let diff = result_dense(&fused_multi)
        .sub(&result_dense(&seq_multi))
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        diff < 1e-11,
        "partial output_depth with multi-term final pass diverged: diff={diff}"
    );
}

#[test]
fn uniform_sequential_differs_from_fused_under_truncation() {
    use tensor4all_core::SvdTruncationPolicy;

    let axis0: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    let mut sites = Vec::with_capacity(6);
    for bit in 0..3 {
        sites.push(axis0[bit].clone());
        sites.push(axis1[bit].clone());
    }
    let axes = vec![axis0, axis1];
    let state = build_partitioned_chain(&sites, &asym(&axes), 909);

    let trunc = TruncationOptions::default()
        .with_svd_policy(SvdTruncationPolicy::new(1e-2))
        .with_max_bond_dim(3);
    let fused = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: trunc,
            axis_order: AxisOrder::Fused,
            ..Default::default()
        },
    )
    .unwrap();
    let seq = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: trunc,
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();

    assert_ne!(
        seq.report().error_bound.to_bits(),
        fused.report().error_bound.to_bits(),
        "Sequential and Fused must execute distinct schedules under truncation"
    );
    let diff = result_dense(&seq)
        .sub(&result_dense(&fused))
        .unwrap()
        .norm()
        .unwrap();
    assert!(
        diff > 1e-12,
        "Sequential and Fused truncated dense outputs should not be bit-identical (diff={diff})"
    );
}

#[test]
#[ignore = "measurement benchmark for Fused vs Sequential two-axis uniform patched Fourier"]
fn measure_uniform_two_axis_fused_vs_sequential() {
    use std::time::Instant;
    use tensor4all_core::SvdTruncationPolicy;

    // 2 axes x 4 bits = 8 sites in a chain (one bit per site) so bond dims are non-trivial.
    let r = 4usize;
    let axis0: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let axis1: Vec<DynIndex> = (0..r).map(|_| DynIndex::new_dyn(2)).collect();
    let mut sites = Vec::with_capacity(2 * r);
    for bit in 0..r {
        sites.push(axis0[bit].clone());
        sites.push(axis1[bit].clone());
    }
    let n_sites = sites.len();
    let bond = 3usize;
    let mut bonds = Vec::with_capacity(n_sites - 1);
    for _ in 0..(n_sites - 1) {
        bonds.push(DynIndex::new_dyn(bond));
    }
    let mut tensors = Vec::with_capacity(n_sites);
    for i in 0..n_sites {
        let mut inds = Vec::new();
        if i > 0 {
            inds.push(bonds[i - 1].clone());
        }
        inds.push(sites[i].clone());
        if i + 1 < n_sites {
            inds.push(bonds[i].clone());
        }
        let len: usize = inds.iter().map(|idx| idx.dim).product();
        let vals = deterministic_complex_values(len, 1712 + i as u64);
        tensors.push(IdxTensor::from_dense(inds, vals).unwrap());
    }
    let nodes: Vec<usize> = (0..n_sites).collect();
    let tree = TreeTN::from_tensors(tensors, nodes).unwrap();
    let base = SubDomainTreeTN::from_treetn(tree).unwrap();
    let axes = vec![axis0.clone(), axis1.clone()];
    let mut subdomains = Vec::new();
    for p in asym(&axes) {
        let proj = Projector::from_pairs(p).unwrap();
        if let Some(sd) = base.project(&proj).unwrap() {
            subdomains.push(sd);
        }
    }
    let state = PartitionedTreeTN::from_subdomains(subdomains).unwrap();

    let trunc = TruncationOptions::default().with_svd_policy(SvdTruncationPolicy::new(1e-8));

    let max_link_dim = |res: &tensor4all_quanticstransform::MergeRefineResult<usize>| -> usize {
        res.items()
            .flat_map(|(_, _, sd)| sd.data().link_dims())
            .max()
            .unwrap_or(1)
    };

    // Measure peak intermediate bond dimension across output depths for Fused.
    let mut fused_peak_bond = 1usize;
    for depth in 0..=r {
        let res = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(depth),
                    ..Default::default()
                },
                truncation: trunc,
                axis_order: AxisOrder::Fused,
                ..Default::default()
            },
        )
        .unwrap();
        fused_peak_bond = fused_peak_bond.max(max_link_dim(&res));
    }

    // Measure peak intermediate bond dimension across output depths for Sequential (pass 0 + pass 1).
    let mut seq_peak_bond = 1usize;
    for depth in 0..=r {
        let res = patched_fourier_transform_uniform(
            &state,
            &0,
            std::slice::from_ref(&axis0),
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(depth),
                    ..Default::default()
                },
                truncation: trunc,
                ..Default::default()
            },
        )
        .unwrap();
        seq_peak_bond = seq_peak_bond.max(max_link_dim(&res));
    }
    let after_axis0 = patched_fourier_transform_uniform(
        &state,
        &0,
        std::slice::from_ref(&axis0),
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: trunc,
            ..Default::default()
        },
    )
    .unwrap()
    .into_partition()
    .unwrap();
    for depth in 0..=r {
        let res = patched_fourier_transform_uniform(
            &after_axis0,
            &0,
            std::slice::from_ref(&axis1),
            FourierOptions::forward(),
            &UniformMergeRefineOptions {
                merge_refine: MergeRefineOptions {
                    output_depth: Some(depth),
                    ..Default::default()
                },
                truncation: trunc,
                ..Default::default()
            },
        )
        .unwrap();
        seq_peak_bond = seq_peak_bond.max(max_link_dim(&res));
    }

    // Time full Fused vs Sequential.
    let t0 = Instant::now();
    let fused_full = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: trunc,
            axis_order: AxisOrder::Fused,
            ..Default::default()
        },
    )
    .unwrap();
    let fused_time = t0.elapsed();

    let t1 = Instant::now();
    let seq_full = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            truncation: trunc,
            axis_order: AxisOrder::Sequential,
            ..Default::default()
        },
    )
    .unwrap();
    let seq_time = t1.elapsed();

    eprintln!(
        "2-axis (R={r}, interleaved 8-site chain, initial bond={bond}, svd_tol=1e-8): \
         Fused peak_bond={fused_peak_bond} wall={fused_time:?} (regions={}); \
         Sequential peak_bond={seq_peak_bond} wall={seq_time:?} (regions={})",
        fused_full.report().region_count,
        seq_full.report().region_count,
    );
}

#[test]
fn patched_fourier_transform_uniform_on_lanes_item_sites_parity_and_validation() {
    let sites: Vec<DynIndex> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let axis = vec![sites[0].clone(), sites[1].clone()];
    let spec0 = sites[2].clone();
    let spec1 = sites[3].clone();

    let values: Vec<f64> = (0..(1usize << 4))
        .map(|i| (i as f64 + 1.0) * 0.25)
        .collect();
    let tensor = IdxTensor::from_dense(sites.clone(), values).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let full = SubDomainTreeTN::from_treetn(tree).unwrap();

    let mut patches = Vec::new();
    for b0 in 0..2 {
        for s0 in 0..2 {
            for s1 in 0..2 {
                let proj = Projector::from_pairs([
                    (sites[0].clone(), b0),
                    (spec0.clone(), s0),
                    (spec1.clone(), s1),
                ])
                .unwrap();
                patches.push(full.project(&proj).unwrap().unwrap());
            }
        }
    }
    let state = PartitionedTreeTN::from_subdomains(patches).unwrap();
    let uniform = UniformMergeRefineOptions::default();

    let serial = patched_fourier_transform_uniform(
        &state,
        &0,
        std::slice::from_ref(&axis),
        FourierOptions::forward(),
        &uniform,
    )
    .unwrap();
    let serial_dense = result_dense(&serial);

    let groupings: Vec<Option<Vec<DynIndex>>> = vec![
        None,
        Some(vec![spec0.clone()]),
        Some(vec![spec1.clone(), spec0.clone()]),
        Some(vec![]),
    ];

    for n_lanes in [1usize, 2, 4] {
        for item_sites in &groupings {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let res = patched_fourier_transform_uniform_on_lanes(
                &mut lanes,
                &state,
                &0,
                std::slice::from_ref(&axis),
                FourierOptions::forward(),
                &uniform,
                item_sites.as_deref(),
            )
            .unwrap();
            let lane_dense = result_dense(&res);
            assert_eq!(
                serial_dense.sub(&lane_dense).unwrap().norm().unwrap(),
                0.0,
                "patched_fourier_transform_uniform_on_lanes mismatch for n_lanes={n_lanes}, item_sites={item_sites:?}"
            );
        }
    }

    // Transformed-axis site in item_sites -> ItemSitesNotSpectators.
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let err = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        std::slice::from_ref(&axis),
        FourierOptions::forward(),
        &uniform,
        Some(std::slice::from_ref(&sites[0])),
    )
    .expect_err("transformed-axis site in item_sites must be rejected");
    assert!(
        matches!(
            err,
            QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::ItemSitesNotSpectators { ref index },
            } if *index == sites[0]
        ),
        "expected ItemSitesNotSpectators(sites[0]), got {err:?}"
    );

    // Outside-layout site in item_sites -> InvalidItemSites.
    let foreign = DynIndex::new_dyn(2);
    let err = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        std::slice::from_ref(&axis),
        FourierOptions::forward(),
        &uniform,
        Some(std::slice::from_ref(&foreign)),
    )
    .expect_err("outside-layout site in item_sites must be rejected");
    assert!(
        matches!(
            err,
            QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidItemSites { ref index },
            } if *index == foreign
        ),
        "expected InvalidItemSites(foreign), got {err:?}"
    );
}

/// Seven binary sites on one node: axes `[s0, s1]` and `[s2, s3]`, spectators
/// `s4` and `s5`, and `s6`, which no patch projects. There is one patch per
/// assignment of the sites at positions `fixed`; `value(i)` gives the dense
/// entry at column-major position `i`.
fn sequential_spectator_partition(
    fixed: &[usize],
    value: impl Fn(usize) -> f64,
) -> (Vec<DynIndex>, Vec<Vec<DynIndex>>, PartitionedTreeTN<usize>) {
    let sites: Vec<DynIndex> = (0..7).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[1].clone()],
        vec![sites[2].clone(), sites[3].clone()],
    ];
    let values: Vec<f64> = (0..(1usize << 7)).map(value).collect();
    let tensor = IdxTensor::from_dense(sites.clone(), values).unwrap();
    let tree = TreeTN::from_tensors(vec![tensor], vec![0usize]).unwrap();
    let full = SubDomainTreeTN::from_treetn(tree).unwrap();
    let patches = (0..1usize << fixed.len())
        .map(|bits| {
            let proj = Projector::from_pairs(
                fixed
                    .iter()
                    .enumerate()
                    .map(|(k, &site)| (sites[site].clone(), (bits >> k) & 1)),
            )
            .unwrap();
            full.project(&proj).unwrap().unwrap()
        })
        .collect();
    let state = PartitionedTreeTN::from_subdomains(patches).unwrap();
    (sites, axes, state)
}

/// #1812: multi-axis `AxisOrder::Sequential` on lanes forwards `item_sites` to
/// every pass and refuses a transformed site of any axis before the first pass.
#[test]
fn patched_fourier_transform_uniform_on_lanes_sequential_forwards_item_sites() {
    let (sites, axes, state) =
        sequential_spectator_partition(&[0, 4, 5], |i| ((i * 7 % 11) as f64 + 1.0) * 0.125);
    let spec0 = sites[4].clone();
    let spec1 = sites[5].clone();
    // In the layout, but projected by no patch.
    let unprojected = sites[6].clone();
    let uniform = UniformMergeRefineOptions {
        axis_order: AxisOrder::Sequential,
        ..Default::default()
    };

    let serial =
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &uniform)
            .unwrap();
    let serial_dense = result_dense(&serial);

    let groupings: Vec<Option<Vec<DynIndex>>> = vec![
        None,
        Some(vec![spec0.clone()]),
        Some(vec![spec1.clone(), spec0.clone()]),
        Some(vec![]),
    ];
    for n_lanes in [1usize, 2, 4] {
        for item_sites in &groupings {
            let mut lanes =
                TenferroLanes::new((0..n_lanes).map(|_| CpuEngine::serial()).collect()).unwrap();
            let res = patched_fourier_transform_uniform_on_lanes(
                &mut lanes,
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &uniform,
                item_sites.as_deref(),
            )
            .unwrap();
            assert_eq!(
                serial_dense
                    .sub(&result_dense(&res))
                    .unwrap()
                    .norm()
                    .unwrap(),
                0.0,
                "Sequential on lanes mismatch for n_lanes={n_lanes}, item_sites={item_sites:?}"
            );
        }
    }

    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    // A site of the second axis is a spectator in the first pass only.
    for transformed in [&sites[0], &sites[2]] {
        let err = patched_fourier_transform_uniform_on_lanes(
            &mut lanes,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &uniform,
            Some(&[spec0.clone(), transformed.clone()]),
        )
        .expect_err("a transformed site in item_sites must be rejected");
        assert!(
            matches!(
                err,
                QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::ItemSitesNotSpectators { ref index },
                } if index == transformed
            ),
            "expected ItemSitesNotSpectators({transformed:?}), got {err:?}"
        );
    }

    // Before #1812 the Sequential path dropped item_sites, so this returned Ok.
    let foreign = DynIndex::new_dyn(2);
    let err = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &uniform,
        Some(std::slice::from_ref(&foreign)),
    )
    .expect_err("an outside-layout site in item_sites must be rejected");
    assert!(
        matches!(
            err,
            QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::InvalidItemSites { ref index },
            } if *index == foreign
        ),
        "expected InvalidItemSites(foreign), got {err:?}"
    );

    // As on the fused path, an unknown site is reported before a transformed
    // one, and a site no patch projects is refused too.
    for (item_sites, expected) in [
        (vec![foreign.clone(), sites[2].clone()], &foreign),
        (vec![unprojected.clone()], &unprojected),
    ] {
        let err = patched_fourier_transform_uniform_on_lanes(
            &mut lanes,
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &uniform,
            Some(&item_sites),
        )
        .expect_err("an invalid item site must be rejected");
        assert!(
            matches!(
                err,
                QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::InvalidItemSites { ref index },
                } if index == expected
            ),
            "expected InvalidItemSites({expected:?}) for {item_sites:?}, got {err:?}"
        );
    }
}

/// Volume-budget options for the `merge_budget_sites` tests of #1820.
fn volume_budget_options(
    axis_order: AxisOrder,
    merge_budget_sites: Vec<DynIndex>,
) -> UniformMergeRefineOptions<usize> {
    use tensor4all_core::SvdTruncationPolicy;
    use tensor4all_partitionedtreetn::reconstruction::MergeBudget;

    let cutoff = 1.0e-10;
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum();
    UniformMergeRefineOptions {
        truncation: TruncationOptions::default().with_svd_policy(policy),
        merge_budget: MergeBudget::Volume {
            cutoff,
            reference_norm_squared: None,
        },
        merge_budget_sites: Some(merge_budget_sites),
        axis_order,
        ..Default::default()
    }
}

/// Run the two-lane entry, and the serial entry when `item_sites` is `None`,
/// and check that each returns an error that `expected` accepts.
fn assert_uniform_entries_refuse(
    state: &PartitionedTreeTN<usize>,
    axes: &[Vec<DynIndex>],
    uniform: &UniformMergeRefineOptions<usize>,
    item_sites: Option<&[DynIndex]>,
    expected: impl Fn(&PartitionedTreeTNError) -> bool,
) {
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()]).unwrap();
    let on_lanes = patched_fourier_transform_uniform_on_lanes(
        &mut lanes,
        state,
        &0,
        axes,
        FourierOptions::forward(),
        uniform,
        item_sites,
    )
    .expect_err("the lane entry must refuse these options");
    let mut errors = vec![on_lanes];
    if item_sites.is_none() {
        errors.push(
            patched_fourier_transform_uniform(state, &0, axes, FourierOptions::forward(), uniform)
                .expect_err("the serial entry must refuse these options"),
        );
    }
    for err in errors {
        match &err {
            QuanticsTransformError::Reconstruction { source } if expected(source) => {}
            _ => panic!(
                "unexpected error for axis_order={:?}, merge_budget_sites={:?}, item_sites={item_sites:?}: {err:?}",
                uniform.axis_order, uniform.merge_budget_sites
            ),
        }
    }
}

fn is_not_spectator(site: &DynIndex) -> impl Fn(&PartitionedTreeTNError) -> bool + '_ {
    move |err| matches!(err, PartitionedTreeTNError::ItemSitesNotSpectators { index } if index == site)
}

fn is_invalid_item_site(site: &DynIndex) -> impl Fn(&PartitionedTreeTNError) -> bool + '_ {
    move |err| matches!(err, PartitionedTreeTNError::InvalidItemSites { index } if index == site)
}

/// #1820: multi-axis `AxisOrder::Sequential` refuses a `merge_budget_sites`
/// site of any transformed axis before the first pass, with the error and in
/// the order of checks of the fused path.
#[test]
fn patched_fourier_transform_uniform_sequential_refuses_transformed_merge_budget_sites() {
    let (sites, axes, state) =
        sequential_spectator_partition(&[0, 4, 5], |i| ((i * 7 % 11) as f64 + 1.0) * 0.125);
    let spec0 = sites[4].clone();
    let unprojected = sites[6].clone();
    let foreign = DynIndex::new_dyn(2);

    // Spectator budget sites run on both axis orders.
    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        let result = patched_fourier_transform_uniform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &volume_budget_options(axis_order, vec![spec0.clone()]),
        )
        .unwrap();
        assert!(result.regions().next().is_some(), "{axis_order:?}");
    }

    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        // A site of either axis, the second one included, is refused.
        for transformed in [&sites[0], &sites[2]] {
            assert_uniform_entries_refuse(
                &state,
                &axes,
                &volume_budget_options(axis_order, vec![spec0.clone(), transformed.clone()]),
                None,
                is_not_spectator(transformed),
            );
        }
        // Every site is looked up before any is checked against the axes, and
        // a site no patch projects is refused.
        for (budget_sites, site) in [
            (vec![sites[2].clone(), foreign.clone()], &foreign),
            (vec![unprojected.clone()], &unprojected),
        ] {
            assert_uniform_entries_refuse(
                &state,
                &axes,
                &volume_budget_options(axis_order, budget_sites),
                None,
                is_invalid_item_site(site),
            );
        }
        // item_sites is checked before merge_budget_sites.
        assert_uniform_entries_refuse(
            &state,
            &axes,
            &volume_budget_options(axis_order, vec![sites[2].clone()]),
            Some(std::slice::from_ref(&sites[3])),
            is_not_spectator(&sites[3]),
        );
    }
}

/// #1820: when the first `AxisOrder::Sequential` pass drops every region, the
/// later passes never run; a `merge_budget_sites` site of a later axis must
/// still be refused rather than returning `Ok`. Every patch fixes `s2`, the
/// first bit of the second axis, so the first pass alone accepts it.
#[test]
fn patched_fourier_transform_uniform_sequential_refuses_merge_budget_sites_after_early_return() {
    let (sites, axes, zero) = sequential_spectator_partition(&[0, 2, 4, 5], |_| 0.0);
    let early = patched_fourier_transform_uniform(
        &zero,
        &0,
        &axes,
        FourierOptions::forward(),
        &volume_budget_options(AxisOrder::Sequential, vec![sites[4].clone()]),
    )
    .unwrap();
    assert!(
        early.regions().next().is_none(),
        "the first pass must return no regions for this case to reach the early return"
    );
    assert_uniform_entries_refuse(
        &zero,
        &axes,
        &volume_budget_options(
            AxisOrder::Sequential,
            vec![sites[4].clone(), sites[2].clone()],
        ),
        None,
        is_not_spectator(&sites[2]),
    );
}

// ---------------------------------------------------------------------------
// Volume-weighted merge budget on the uniform butterfly merges (#1738)
// ---------------------------------------------------------------------------

/// Broad two-axis Gaussian plus a low-amplitude background: the transform's
/// output concentrates in a few dominant cells while the remaining cells stay
/// small, so a per-output-cell volume budget can spend less bond on them than a
/// per-tree relative policy.
fn peak_background_partition_two_axes(
    bits_per_axis: usize,
    patch_bits: usize,
    background: f64,
) -> (Vec<DynIndex>, Vec<Vec<DynIndex>>, PartitionedTreeTN<usize>) {
    let n = 2 * bits_per_axis;
    let sites: Vec<DynIndex> = (0..n).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        sites[0..bits_per_axis].to_vec(),
        sites[bits_per_axis..n].to_vec(),
    ];
    let len = 1usize << n;
    let mut values = Vec::with_capacity(len);
    for flat in 0..len {
        let bit = |k: usize| ((flat >> k) & 1) as f64;
        let mut x = 0.0;
        let mut y = 0.0;
        for k in 0..bits_per_axis {
            x += bit(k) * 2f64.powi(k as i32);
            y += bit(bits_per_axis + k) * 2f64.powi(k as i32);
        }
        let center = 2f64.powi(bits_per_axis as i32 - 1) - 0.5;
        // A broad, non-separable input dome (the cross term couples the axes,
        // so the merge trees carry genuine tensor-train rank) transforms to a
        // sharp output peak with rapidly decaying far cells, the regime a
        // per-output-cell budget targets.
        let radius = 3.0 * bits_per_axis as f64;
        let dx = x - center;
        let dy = y - center;
        let gaussian = f64::exp(-(dx * dx + dy * dy + 0.8 * dx * dy) / (2.0 * radius * radius));
        let ripple = 1.0 + 0.5 * (0.9 * flat as f64).cos();
        values.push(Complex64::new(gaussian + background * ripple, 0.0));
    }
    let names: Vec<usize> = (0..n).collect();
    let tree = chain(&sites, &values, &names);
    // Patches fix the leading `patch_bits` sites of each axis, so each patch
    // holds `2^patch_bits x 2^patch_bits` points and the output cells at
    // `output_depth = patch_bits` carry real tensor-train structure.
    let mut keys = Vec::new();
    for code in 0..(1usize << (2 * patch_bits)) {
        let mut key: Vec<(DynIndex, usize)> = Vec::new();
        for (axis_index, axis_sites) in axes.iter().enumerate() {
            for (bit, site) in axis_sites.iter().take(patch_bits).enumerate() {
                let value = (code >> (axis_index * patch_bits + bit)) & 1;
                key.push((site.clone(), value));
            }
        }
        keys.push(key);
    }
    (sites, axes, partition(&tree, &keys))
}

/// Per-output-cell dense sums of a uniform result, keyed by region projector.
fn region_dense_sums(
    result: &tensor4all_quanticstransform::MergeRefineResult<usize>,
) -> std::collections::HashMap<Projector, IdxTensor> {
    let mut sums = std::collections::HashMap::new();
    for (projector, terms) in result.regions() {
        let dense = terms
            .iter()
            .map(|term| term.data().to_dense().unwrap())
            .reduce(|a, b| a.add(&b).unwrap())
            .expect("nonempty region");
        sums.insert(projector.clone(), dense);
    }
    sums
}

/// The largest per-output-cell L2 error against `reference`, counting regions
/// the run dropped as fully erroneous, plus the total L2 error.
fn per_cell_and_total_errors(
    result: &tensor4all_quanticstransform::MergeRefineResult<usize>,
    reference: &std::collections::HashMap<Projector, IdxTensor>,
) -> (f64, f64) {
    let cells = region_dense_sums(result);
    let mut worst = 0.0_f64;
    let mut total = 0.0_f64;
    for (projector, expected) in reference {
        let err = match cells.get(projector) {
            Some(actual) => actual.sub(expected).unwrap().norm().unwrap(),
            None => expected.norm().unwrap(),
        };
        worst = worst.max(err);
        total += err * err;
    }
    (worst, total.sqrt())
}

fn mean_result_bond_dim(result: &tensor4all_quanticstransform::MergeRefineResult<usize>) -> f64 {
    let mut total = 0usize;
    let mut count = 0usize;
    for (_, terms) in result.regions() {
        for term in terms {
            total += term.max_bond_dim();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}

#[test]
fn patched_fourier_uniform_volume_merge_budget_keeps_error_at_lower_bond() {
    use tensor4all_core::SvdTruncationPolicy;
    use tensor4all_partitionedtreetn::reconstruction::MergeBudget;

    let (_sites, axes, state) = peak_background_partition_two_axes(4, 2, 1.0e-6);
    let cutoff = 1.0e-8;
    let cap = 4usize;
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum();
    let trunc = TruncationOptions::default()
        .with_svd_policy(policy)
        .with_max_bond_dim(cap);
    let knobs = MergeRefineOptions {
        output_depth: Some(2),
        ..Default::default()
    };

    let exact = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: knobs.clone(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(exact.report().region_count, 16);
    let reference = region_dense_sums(&exact);
    let total_norm = reference
        .values()
        .map(|dense| dense.norm().unwrap())
        .map(|n| n * n)
        .sum::<f64>()
        .sqrt();

    let baseline = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: knobs.clone(),
            truncation: trunc,
            ..Default::default()
        },
    )
    .unwrap();
    let volume = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            merge_refine: knobs,
            truncation: trunc,
            merge_budget: MergeBudget::Volume {
                cutoff,
                reference_norm_squared: None,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let (baseline_cell, baseline_total) = per_cell_and_total_errors(&baseline, &reference);
    let (volume_cell, volume_total) = per_cell_and_total_errors(&volume, &reference);
    // The same final error: both runs agree per output cell and in total norm
    // (the errors are dominated by the shared dominant-cell truncation), while
    // the volume budget spends strictly less bond to reach it.
    assert!(
        volume_total <= baseline_total * (1.0 + 1.0e-3),
        "volume total error {volume_total:e} exceeded baseline {baseline_total:e} (norm {total_norm:e})"
    );
    assert!(
        volume_cell <= baseline_cell * (1.0 + 1.0e-3),
        "volume per-cell error {volume_cell:e} exceeded baseline {baseline_cell:e} (norm {total_norm:e})"
    );
    let baseline_mean = mean_result_bond_dim(&baseline);
    let volume_mean = mean_result_bond_dim(&volume);
    assert!(
        volume_mean < baseline_mean,
        "volume mean bond {volume_mean} not below baseline {baseline_mean}"
    );
    assert!(
        volume.report().max_bond_dim <= baseline.report().max_bond_dim,
        "volume max bond {} exceeded baseline {}",
        volume.report().max_bond_dim,
        baseline.report().max_bond_dim
    );
    assert!(
        volume.report().logical_parameters < baseline.report().logical_parameters,
        "volume logical parameters {} not below baseline {}",
        volume.report().logical_parameters,
        baseline.report().logical_parameters
    );
}

#[test]
fn patched_fourier_uniform_volume_merge_budget_matches_fused_and_sequential() {
    use tensor4all_core::SvdTruncationPolicy;
    use tensor4all_partitionedtreetn::reconstruction::MergeBudget;

    let (_sites, axes, state) = peak_background_partition_two_axes(2, 1, 1.0e-3);
    let cutoff = 1.0e-10;
    let policy = SvdTruncationPolicy::new(cutoff)
        .with_squared_values()
        .with_discarded_tail_sum();
    let trunc = TruncationOptions::default()
        .with_svd_policy(policy)
        .with_max_bond_dim(3);
    let volume = UniformMergeRefineOptions {
        merge_refine: MergeRefineOptions {
            output_depth: Some(1),
            ..Default::default()
        },
        truncation: trunc,
        merge_budget: MergeBudget::Volume {
            cutoff,
            reference_norm_squared: None,
        },
        ..Default::default()
    };
    let fused =
        patched_fourier_transform_uniform(&state, &0, &axes, FourierOptions::forward(), &volume)
            .unwrap();
    let sequential = patched_fourier_transform_uniform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &UniformMergeRefineOptions {
            axis_order: AxisOrder::Sequential,
            ..volume.clone()
        },
    )
    .unwrap();
    assert!(
        fused.report().error_bound > 0.0,
        "expected nonzero fused error_bound under the volume budget"
    );
    assert!(
        sequential.report().error_bound > 0.0,
        "expected nonzero sequential error_bound under the volume budget"
    );
    let fused_dense = result_dense(&fused);
    let reference_norm = fused_dense.norm().unwrap();
    let diff = fused_dense
        .sub(&result_dense(&sequential))
        .unwrap()
        .norm()
        .unwrap();
    let bound = fused.report().error_bound + sequential.report().error_bound + 0.1 * reference_norm;
    assert!(
        diff <= bound,
        "volume-budget Fused vs Sequential diverged: diff={diff:e}, bound={bound:e}"
    );
}
