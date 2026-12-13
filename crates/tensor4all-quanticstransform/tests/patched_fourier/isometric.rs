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
            // 1e-5 is near the overlap's floor: each of the eight passes gets
            // 0.5e-5 / 8 of the norm, against a roundoff charge of about
            // 2.4e-7 of a leaf's norm.
            for rtol in [1e-5, 0.4] {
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
                // The Fourier MPO's own isometry defect is not charged; at this
                // size it is below ROUND_OFF.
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
    options.tolerance.rtol = 1e-6;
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
