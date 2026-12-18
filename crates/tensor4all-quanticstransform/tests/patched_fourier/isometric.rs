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

/// #1777: the explicit path (a positive caller defect) charges
/// `max(defect, max_i eta_i)`, keeps `prod_i (1 + eps_i) - 1` out of
/// `error_bound`, and the two together bound the distance from the exact DFT.
/// The default `isometric()` charges nothing.
#[test]
fn the_explicit_path_charges_the_certified_defect_and_keeps_the_approximation_separate() {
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

        let with_defect = |defect: f64| {
            isometric_run(
                &state,
                &axes,
                OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 0.5, defect),
            )
            .unwrap()
        };
        let explicit = with_defect(bound.defect);
        // Any smaller positive caller defect is raised to the proved one, so
        // the runs agree bit for bit: exactly `defect` was charged.
        for smaller in [0.5 * bound.defect, f64::MIN_POSITIVE] {
            assert_eq!(
                with_defect(smaller).report().error_bound.to_bits(),
                explicit.report().error_bound.to_bits(),
                "caller defect {smaller:e}"
            );
        }
        let report = explicit.report();
        // Each leaf is charged at least sqrt(defect) ||x_l||, and the leaf
        // norms sum to at least ||x|| (the reference scale).
        assert_eq!(report.error_bound, report.application_error_bound.unwrap());
        let floor = bound.defect.sqrt() * report.reference_scale * (1.0 - 1e-12);
        assert!(report.error_bound >= floor, "{report:?}");
        assert!(
            report.error_bound <= report.absolute_tolerance,
            "{report:?}"
        );

        // The default charges no Fourier defect, so its bound is smaller.
        let default = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
        )
        .unwrap();
        assert!(default.report().error_bound < report.error_bound);

        // A larger caller defect wins.
        let larger = with_defect(100.0 * bound.defect);
        assert!(larger.report().error_bound > report.error_bound);

        // error_bound + approximation_error ||x|| bounds the distance from the
        // exact DFT; the scale of x is the reference scale (amplification 1).
        let expected = IdxTensor::from_dense(
            sites.clone(),
            dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        )
        .unwrap();
        let error = result_dense(&explicit)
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
            "axes={bits:?}: eps={:?} defect={:.3e} approximation={:.3e} error_bound={:.3e} default={:.3e} observed={error:.3e}",
            bound.axis_eps,
            bound.defect,
            bound.approximation_error,
            report.error_bound,
            default.report().error_bound
        );
    }
}

/// A product state on `n_axes * bits` sites, axes interleaved, split into
/// `2^(n_axes * depth)` leaves by the first `depth` bits of every axis.
fn product_state_leaves(
    n_axes: usize,
    bits: usize,
    depth: usize,
) -> (PartitionedTreeTN<usize>, Vec<Vec<DynIndex>>) {
    let sites: Vec<_> = (0..n_axes * bits).map(|_| DynIndex::new_dyn(2)).collect();
    let links: Vec<_> = (1..sites.len()).map(|_| DynIndex::new_dyn(1)).collect();
    let tensors = (0..sites.len())
        .map(|j| {
            let mut indices = Vec::new();
            if j > 0 {
                indices.push(links[j - 1].clone());
            }
            indices.push(sites[j].clone());
            if j + 1 < sites.len() {
                indices.push(links[j].clone());
            }
            let a = Complex64::new(0.6 + 0.3 * (j as f64).sin(), 0.2 * (j as f64).cos());
            IdxTensor::from_dense(indices, vec![Complex64::new(1.0, 0.0), a]).unwrap()
        })
        .collect();
    let tree = TreeTN::from_tensors(tensors, (0..sites.len()).collect()).unwrap();
    let axes: Vec<Vec<DynIndex>> = (0..n_axes)
        .map(|a| (0..bits).map(|b| sites[b * n_axes + a].clone()).collect())
        .collect();
    let mut prefixes = vec![vec![]];
    for axis in &axes {
        for bit in &axis[..depth] {
            prefixes = prefixes
                .iter()
                .flat_map(|prefix: &Vec<(DynIndex, usize)>| {
                    [0, 1].map(|value| {
                        let mut next = prefix.clone();
                        next.push((bit.clone(), value));
                        next
                    })
                })
                .collect();
        }
    }
    (partition(&tree, &prefixes), axes)
}

/// #1777 regression: charging the proved defect by default rejected splits
/// that `isometric()` accepts at `rtol = 1e-4`. The default must keep
/// accepting them. The explicit path rejects the one-axis split, which shows
/// that it would have caught the automatic charge; it is the cost the explicit
/// path states.
#[test]
fn the_default_isometric_keeps_accepting_many_leaves_at_rtol_1e_4() {
    // (axes, bits per axis, split bits per axis, whether the charged path is
    // run): 32 and 4 leaves. The charged path rejected 4 leaves on two axes
    // until the tighter bound of #1798 (it now passes them with about a third
    // of the budget, which takes long to run here); it still rejects 32
    // leaves on one axis.
    for (n_axes, bits, depth, charged) in [(1, 10, 5, true), (2, 10, 1, false)] {
        let (state, axes) = product_state_leaves(n_axes, bits, depth);
        let run = |application| {
            let mut options = PatchedFourierOptions::default();
            options.tolerance.rtol = 1e-4;
            options.merge_refine.application = application;
            options.merge_refine.output_depth = Some(0);
            patched_fourier_transform(
                &state,
                &0,
                &axes,
                FourierOptions::forward(),
                &options,
                &mut CpuEngine::serial(),
            )
        };
        let result = run(OperatorApplication::isometric(ApplyOptions::fit(), 0.5)).unwrap();
        let report = result.report();
        assert!(
            report.error_bound <= report.absolute_tolerance,
            "{report:?}"
        );
        if !charged {
            continue;
        }

        let bound = fourier_operator_error_bound(
            &vec![bits; n_axes],
            &FourierOptions::forward(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
        let error = run(OperatorApplication::isometric_with_defect(
            ApplyOptions::fit(),
            0.5,
            bound.defect,
        ))
        .unwrap_err();
        assert!(
            matches!(
                &error,
                QuanticsTransformError::Reconstruction {
                    source: PartitionedTreeTNError::IsometricBudgetUnreachable { .. }
                }
            ),
            "axes={n_axes}: {error}"
        );

        // #1797: measuring ||A x||^2 removes the defect from the leaf charge,
        // so the proved defect is included and the split passes again.
        let measured = run(OperatorApplication::isometric_measured(
            ApplyOptions::fit(),
            0.5,
            bound.defect,
        ))
        .unwrap();
        let report = measured.report();
        assert!(
            report.error_bound <= report.absolute_tolerance,
            "axes={n_axes}: {report:?}"
        );
    }
}

/// #1797: with `isometric_measured` and the proved defect, the certified
/// operators are applied, every leaf is charged `||A x - y||` measured on
/// them (no defect term), and `error_bound + approximation_error ||x||`
/// still bounds the distance from the exact DFT.
#[test]
fn the_measured_norm_charges_the_certified_operators_without_their_defect() {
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
        let charged = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 0.5, bound.defect),
        )
        .unwrap();
        let measured = isometric_run(
            &state,
            &axes,
            OperatorApplication::isometric_measured(ApplyOptions::fit(), 0.5, bound.defect),
        )
        .unwrap();
        let report = measured.report();
        assert_eq!(report.error_bound, report.application_error_bound.unwrap());
        // The defect charge is at least sqrt(defect) ||x||; the measured one
        // is not.
        let defect_floor = bound.defect.sqrt() * report.reference_scale;
        assert!(charged.report().error_bound >= defect_floor * (1.0 - 1e-12));
        assert!(
            report.error_bound < defect_floor,
            "measured {:e}, defect term {defect_floor:e}",
            report.error_bound
        );

        let expected = IdxTensor::from_dense(
            sites.clone(),
            dft(&input, &logical_layout(&sites, &axes), -1.0, true),
        )
        .unwrap();
        let error = result_dense(&measured)
            .sub(&expected)
            .unwrap()
            .norm()
            .unwrap();
        let total = report.error_bound + bound.approximation_error * report.reference_scale;
        assert!(
            error <= total + ROUND_OFF,
            "error={error:e}, total={total:e}"
        );
    }
}

#[test]
fn only_the_explicit_path_refuses_an_axis_it_cannot_certify() {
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
        OperatorApplication::isometric_with_defect(ApplyOptions::fit(), 0.5, 1e-12),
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
    // The default asks for no certificate and runs as before, and so does the
    // certified application.
    isometric_run(
        &state,
        &axes,
        OperatorApplication::isometric(ApplyOptions::fit(), 0.5),
    )
    .unwrap();
    isometric_run(&state, &axes, OperatorApplication::certified(0.5)).unwrap();
}

#[test]
fn the_uniform_schedule_rejects_isometric_application() {
    let (sites, two_axes, input) = two_axis_fixture(true);
    let tree = tree_of(&sites, &input, true);
    let state = first_bit_patches(&tree, &two_axes);
    for axis_order in [AxisOrder::Fused, AxisOrder::Sequential] {
        for defect in [0.0, 1e-12] {
            let uniform = UniformMergeRefineOptions {
                axis_order,
                merge_refine: MergeRefineOptions {
                    application: OperatorApplication::isometric_with_defect(
                        ApplyOptions::fit(),
                        0.5,
                        defect,
                    ),
                    ..Default::default()
                },
                ..Default::default()
            };
            let error = patched_fourier_transform_uniform(
                &state,
                &0,
                &two_axes,
                FourierOptions::forward(),
                &uniform,
            )
            .unwrap_err();
            assert!(
                matches!(
                    &error,
                    QuanticsTransformError::Reconstruction {
                        source: PartitionedTreeTNError::InvalidOptions { reason, .. }
                    } if reason.contains("Isometric")
                ),
                "{axis_order:?}, defect={defect}: {error}"
            );
        }
    }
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
    // Each axis of 250 bits has a finite bound (about 7e26; a per-axis
    // failure would name the axis), but twelve of them overflow the product.
    // Equal axes share one certificate.
    assert!(matches!(
        fourier_operator_error_bound(&[250; 12], &FourierOptions::forward(), &mut engine),
        Err(QuanticsTransformError::InvalidConfiguration { message })
            if message.contains("combined bound overflows")
    ));
    // An empty product is the identity, for valid options only: the options
    // are checked before the axis loop, so `&[]` rejects what `&[2]` does.
    for options in [FourierOptions::forward(), FourierOptions::inverse()] {
        let empty = fourier_operator_error_bound(&[], &options, &mut engine).unwrap();
        assert!(empty.axis_eps.is_empty());
        assert_eq!((empty.defect, empty.approximation_error), (0.0, 0.0));
    }
    for invalid in [
        FourierOptions {
            sign: 0.0,
            ..FourierOptions::forward()
        },
        unnormalized.clone(),
        FourierOptions {
            tolerance: f64::NAN,
            ..FourierOptions::forward()
        },
        FourierOptions {
            k: 0,
            ..FourierOptions::forward()
        },
        FourierOptions {
            max_bond_dim: Some(0),
            ..FourierOptions::forward()
        },
    ] {
        for bits in [&[][..], &[2][..]] {
            assert!(
                matches!(
                    fourier_operator_error_bound(bits, &invalid, &mut engine),
                    Err(QuanticsTransformError::InvalidConfiguration { .. })
                ),
                "{invalid:?} with {bits:?}"
            );
        }
    }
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

/// `1 / (i pi T + 2 cos kx + 2 cos ky + 1)` at `T = 0.1` on `2^bits` points
/// per axis, in the column-major order of `sites`. Site `2 l + a` carries bit
/// `l` (most significant first) of `k_a`.
fn square_lattice_green(bits: usize) -> Vec<Complex64> {
    let n = 1usize << bits;
    (0..1usize << (2 * bits))
        .map(|flat| {
            let mut k = [0usize; 2];
            for site in 0..2 * bits {
                let (level, axis) = (site / 2, site % 2);
                k[axis] |= ((flat >> site) & 1) << (bits - 1 - level);
            }
            let cos = |j: usize| (2.0 * std::f64::consts::PI * j as f64 / n as f64).cos();
            Complex64::new(
                2.0 * (cos(k[0]) + cos(k[1])) + 1.0,
                std::f64::consts::PI * 0.1,
            )
            .inv()
        })
        .collect()
}

/// A fit that needs retries ends near its budget with about the rank an SVD
/// truncation at that budget keeps (#1845). Each leaf's two axis fits start
/// from a zip-up of bond 2, too small for one sweep to converge. A retry that
/// tightened the SVD threshold tenfold accepted images far below their
/// budget and far above the needed rank.
#[test]
fn isometric_retries_keep_the_rank_their_budget_needs() {
    let bits = 5;
    let sites: Vec<_> = (0..2 * bits).map(|_| DynIndex::new_dyn(2)).collect();
    let axes: Vec<Vec<DynIndex>> = (0..2)
        .map(|a| (0..bits).map(|l| sites[2 * l + a].clone()).collect())
        .collect();
    let order: Vec<usize> = (0..sites.len()).collect();
    let tree = chain(&sites, &square_lattice_green(bits), &order);
    let state = first_bit_patches(&tree, &axes);
    let leaves = state.len();
    let run = |application| {
        let mut options = PatchedFourierOptions::default();
        options.tolerance.rtol = 1e-4;
        options.merge_refine.application = application;
        options.merge_refine.output_depth = Some(0);
        patched_fourier_transform(
            &state,
            &0,
            &axes,
            FourierOptions::forward(),
            &options,
            &mut CpuEngine::serial(),
        )
        .unwrap()
    };
    let share = 0.5;
    let fit = ApplyOptions {
        initial_max_bond_dim: Some(2),
        ..ApplyOptions::fit()
    };
    let isometric = run(OperatorApplication::isometric(fit, share));
    let report = isometric.report();
    let allowance = share * report.absolute_tolerance;
    let charged = report.application_error_bound.unwrap();
    assert!(charged <= allowance, "{report:?}");

    // The reference: the exact image of every leaf, truncated once by SVD
    // within the leaf's share of the allowance.
    let exact = run(OperatorApplication::Exact);
    let budget = allowance / leaves as f64;
    let edges = (sites.len() - 1) as f64;
    let policy = tensor4all_core::SvdTruncationPolicy::new(budget * budget / edges)
        .with_absolute()
        .with_squared_values()
        .with_discarded_tail_sum();
    let mut svd_bonds: Vec<usize> = exact
        .regions()
        .flat_map(|(_, terms)| terms.iter())
        .map(|term| {
            let cut = term
                .data()
                .clone()
                .truncate([0], TruncationOptions::new().with_svd_policy(policy))
                .unwrap();
            cut.link_dims().into_iter().max().unwrap_or(1)
        })
        .collect();
    let mut fit_bonds: Vec<usize> = isometric
        .regions()
        .flat_map(|(_, terms)| terms.iter().map(SubDomainTreeTN::max_bond_dim))
        .collect();
    svd_bonds.sort_unstable();
    fit_bonds.sort_unstable();
    assert_eq!(fit_bonds.len(), leaves);
    // Measured on this input: the tenfold tightening kept bonds 23 against
    // the SVD's 21-22 and charged 1.9% of the allowance; growing only the
    // start cap keeps bonds 21-22 and charges 35% of it.
    for (fit, svd) in fit_bonds.iter().zip(&svd_bonds) {
        assert!(
            *fit as f64 <= 1.25 * *svd as f64,
            "fit bonds {fit_bonds:?}, SVD bonds {svd_bonds:?}"
        );
    }
    assert!(
        charged >= 0.25 * allowance,
        "charged {charged:e} of {allowance:e}: the accepted fits ended far below their budget"
    );
}
