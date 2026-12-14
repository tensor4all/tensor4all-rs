//! Isometric Fourier application (#184): per-axis fits with overlap-measured
//! errors, checked against the dense DFT.

use super::*;

fn two_axis_fixture(complex: bool) -> (Vec<DynIndex>, Vec<Vec<DynIndex>>, Vec<Complex64>) {
    let sites: Vec<_> = (0..5).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![
        vec![sites[0].clone(), sites[2].clone(), sites[4].clone()],
        vec![sites[1].clone(), sites[3].clone()],
    ];
    let input = values(sites.len())
        .into_iter()
        .map(|value| {
            if complex {
                value
            } else {
                Complex64::new(value.re, 0.0)
            }
        })
        .collect();
    (sites, axes, input)
}

fn tree_of(sites: &[DynIndex], input: &[Complex64], complex: bool) -> TreeTN<IdxTensor, usize> {
    let order: Vec<usize> = (0..sites.len()).collect();
    if complex {
        chain(sites, input, &order)
    } else {
        let real: Vec<f64> = input.iter().map(|value| value.re).collect();
        chain(sites, &real, &order)
    }
}

fn first_bit_patches(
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
fn isometric_axis_products_match_the_dense_dft_within_their_share() {
    let mut saw_truncation = false;
    for complex in [false, true] {
        let (sites, axes, input) = two_axis_fixture(complex);
        let tree = tree_of(&sites, &input, complex);
        let state = first_bit_patches(&tree, &axes);
        for (fourier, sign) in [
            (FourierOptions::forward(), -1.0),
            (FourierOptions::inverse(), 1.0),
        ] {
            // 1e-4 is near the floor the certified defect sets: each pass is
            // charged sqrt(m^2 + defect ||x||^2), and with eps ~ 1e-12 per axis
            // sqrt(defect) is about 1.4e-6 of a leaf's norm, against
            // 0.5e-4 / 8 of the norm per pass.
            for rtol in [1e-4, 0.4] {
                let mut options = PatchedFourierOptions::default();
                options.tolerance.rtol = rtol;
                options.merge_refine.application =
                    OperatorApplication::isometric(ApplyOptions::fit(), 0.5);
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
                let measured = report.application_error_bound.unwrap();
                assert_eq!(report.applied_operator_count, 4);
                assert_eq!(report.error_bound, measured);
                assert!(measured <= 0.5 * report.absolute_tolerance, "{report:?}");
                let expected = IdxTensor::from_dense(
                    sites.clone(),
                    dft(&input, &logical_layout(&sites, &axes), sign, true),
                )
                .unwrap();
                let error = result_dense(&result)
                    .sub(&expected)
                    .unwrap()
                    .norm()
                    .unwrap();
                // The certified defect is charged, so this also covers the
                // operator's distance from the DFT (far below ROUND_OFF here).
                assert!(
                    error <= measured + ROUND_OFF,
                    "error={error:e}, measured={measured:e}"
                );
                saw_truncation |= error > 1e-6 * report.reference_scale;
            }
        }
    }
    assert!(
        saw_truncation,
        "the loose-tolerance cases must truncate, or the measurement is not exercised"
    );
}

#[test]
fn one_axis_isometric_fourier_matches_the_dense_dft() {
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let axes = vec![sites.clone()];
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let mut options = PatchedFourierOptions::default();
    // Above the certified-defect floor of about sqrt(2 eps) ~ 2e-6 per leaf.
    options.tolerance.rtol = 1e-4;
    options.merge_refine.application = OperatorApplication::isometric(ApplyOptions::fit(), 0.5);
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
    let report = result.report();
    let measured = report.application_error_bound.unwrap();
    assert_eq!(report.applied_operator_count, 2);
    assert!(measured <= 0.5 * report.absolute_tolerance, "{report:?}");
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
        error <= measured + ROUND_OFF,
        "error={error:e}, measured={measured:e}"
    );
}

#[test]
fn isometric_fourier_requires_the_normalized_transform() {
    let (sites, axes, input) = two_axis_fixture(false);
    let tree = tree_of(&sites, &input, false);
    let state = first_bit_patches(&tree, &axes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-3;
    options.merge_refine.application = OperatorApplication::isometric(ApplyOptions::fit(), 0.5);
    for axes in [axes.clone(), vec![axes[0].clone()]] {
        let error = patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions {
                normalize: false,
                ..FourierOptions::forward()
            },
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap_err();
        assert!(
            matches!(
                &error,
                QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::InvalidOptions { reason, .. }
                } if reason.contains("normalized")
            ),
            "{error}"
        );
    }
}

#[test]
fn an_unreachable_isometric_axis_budget_is_reported_not_fused() {
    // A 1e-12 relative allowance is below the overlap's resolution, so every
    // pass fails its budget. The certified mode would fall back to the fused
    // operator on InvalidOptions; the isometric mode reports the failure.
    let (sites, axes, input) = two_axis_fixture(true);
    let tree = tree_of(&sites, &input, true);
    let state = first_bit_patches(&tree, &axes);
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-12;
    options.merge_refine.application = OperatorApplication::isometric(ApplyOptions::fit(), 1.0);
    options.merge_refine.output_depth = Some(0);
    let error = patched_fourier_transform(
        &state,
        &0,
        &axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            QuanticsTransformError::Reconstruction {
                source: PartitionedTreeTNError::IsometricBudgetUnreachable { .. }
            }
        ),
        "{error}"
    );
}

fn isometric_run(
    state: &PartitionedTreeTN<usize>,
    axes: &[Vec<DynIndex>],
    application: OperatorApplication<usize>,
) -> Result<tensor4all_quanticstransform::MergeRefineResult<usize>, QuanticsTransformError> {
    let mut options = PatchedFourierOptions::default();
    options.tolerance.rtol = 1e-3;
    options.merge_refine.application = application;
    options.merge_refine.output_depth = Some(0);
    patched_fourier_transform(
        state,
        &0,
        axes,
        FourierOptions::forward(),
        &options,
        &mut CpuEngine::serial(),
    )
}

/// #1777: the transform charges `max_i eta_i` exactly, keeps
/// `prod_i (1 + eps_i) - 1` out of `error_bound`, and the two together bound
/// the distance from the exact DFT.
#[test]
fn isometric_charges_the_certified_defect_and_keeps_the_approximation_separate() {
    let (sites, two_axes, input) = two_axis_fixture(true);
    let tree = tree_of(&sites, &input, true);
    for axes in [two_axes.clone(), vec![sites.clone()]] {
        let state = first_bit_patches(&tree, &axes);
        let bits: Vec<usize> = axes.iter().map(Vec::len).collect();
        let bound = fourier_operator_error_bound(
            &bits,
            &FourierOptions::forward(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        assert_eq!(bound.axis_eps.len(), axes.len());
        assert!(bound.defect > 0.0 && bound.approximation_error > 0.0);

        let automatic = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
        )
        .unwrap();
        // Charging the reported defect by hand gives the same run bit for bit,
        // so exactly `defect` was charged, and nothing else.
        let explicit = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 0.5, bound.defect),
        )
        .unwrap();
        let report = automatic.report();
        assert_eq!(
            report.error_bound.to_bits(),
            explicit.report().error_bound.to_bits()
        );
        // And not 0: each leaf is charged at least sqrt(defect) ||x_l||, and
        // the leaf norms sum to at least ||x|| (the reference scale).
        assert_eq!(report.error_bound, report.application_error_bound.unwrap());
        let floor = bound.defect.sqrt() * report.reference_scale * (1.0 - 1e-12);
        assert!(report.error_bound >= floor, "{report:?}");

        // A larger caller defect wins.
        let larger = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric_with_defect(
                ApplyOptions::fit(),
                0.5,
                100.0 * bound.defect,
            ),
        )
        .unwrap();
        assert!(larger.report().error_bound > report.error_bound);

        // error_bound + approximation_error ||x|| bounds the distance from the
        // exact DFT; the scale of x is the reference scale (amplification 1).
        let expected = IdxTensor::from_dense(
            sites.clone(),
            dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        )
        .unwrap();
        let error = result_dense(&automatic)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        let total = report.error_bound + bound.approximation_error * report.reference_scale;
        assert!(
            error <= total + ROUND_OFF,
            "error={error:e}, total={total:e}"
        );
        eprintln!(
            "axes={bits:?}: eps={:?} defect={:.3e} approximation={:.3e} error_bound={:.3e} observed={error:.3e}",
            bound.axis_eps, bound.defect, bound.approximation_error, report.error_bound
        );
    }
}

#[test]
fn isometric_refuses_an_axis_it_cannot_certify() {
    // Bits listed out of path order are restructured by site swaps, which the
    // certified bound does not cover.
    let sites: Vec<_> = (0..4).map(|_| DynIndex::new_dyn(2)).collect();
    let input = values(4);
    let tree = chain(&sites, &input, &[0, 1, 2, 3]);
    let axes = vec![vec![
        sites[0].clone(),
        sites[2].clone(),
        sites[1].clone(),
        sites[3].clone(),
    ]];
    let state = partition(
        &tree,
        &[vec![(sites[0].clone(), 0)], vec![(sites[0].clone(), 1)]],
    );
    let error = isometric_run(
        &state,
        &axes,
        OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            QuanticsTransformError::InvalidConfiguration { message }
                if message.contains("axis 0") && message.contains("monotone")
        ),
        "{error}"
    );
    // The certified application needs no Fourier bound and still runs.
    isometric_run(&state, &axes, OperatorApplication::certified(0.5)).unwrap();
}

#[test]
fn fourier_operator_error_bound_refuses_what_it_cannot_certify() {
    let mut engine = CpuEngine::serial();
    let unnormalized = FourierOptions {
        normalize: false,
        ..FourierOptions::forward()
    };
    assert!(matches!(
        fourier_operator_error_bound(&[4], &unnormalized, &mut engine),
        Err(QuanticsTransformError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        fourier_operator_error_bound(&[4, 1], &FourierOptions::forward(), &mut engine),
        Err(QuanticsTransformError::InvalidConfiguration { message }) if message.contains("axis 1")
    ));
    // The bound overflows long before the construction does.
    assert!(matches!(
        fourier_operator_error_bound(&[3, 300], &FourierOptions::forward(), &mut engine),
        Err(QuanticsTransformError::InvalidConfiguration { message })
            if message.contains("axis 1") && message.contains("overflows")
    ));
    // An empty product is the identity.
    let empty = fourier_operator_error_bound(&[], &FourierOptions::forward(), &mut engine).unwrap();
    assert_eq!((empty.defect, empty.approximation_error), (0.0, 0.0));
}

#[test]
fn an_invalid_caller_defect_is_still_rejected() {
    let (sites, two_axes, input) = two_axis_fixture(true);
    let tree = tree_of(&sites, &input, true);
    for axes in [two_axes.clone(), vec![sites.clone()]] {
        let state = first_bit_patches(&tree, &axes);
        for defect in [f64::NAN, -1.0, f64::INFINITY] {
            let error = isometric_run(
                &state,
                &axes,
                OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 0.5, defect),
            )
            .unwrap_err();
            assert!(
                matches!(
                    &error,
                    QuanticsTransformError::Reconstruction {
                        source: PartitionedTreeTNError::InvalidOptions { reason, .. }
                    } if reason.contains("defect")
                ),
                "defect={defect}: {error}"
            );
        }
    }
}
