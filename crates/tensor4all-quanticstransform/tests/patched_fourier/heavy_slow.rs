//! Slow patched-Fourier witnesses moved out of the default suite (#1977).

use super::*;

#[test]
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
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
        // With two sites per axis only a bond cap of one truncates; without a
        // truncation both bounds are roundoff and their ratio means nothing.
        let amp_cap = if axis_lens.len() == 3 { 1 } else { 3 };
        let trunc_amp = TruncationOptions::default()
            .with_svd_policy(SvdTruncationPolicy::new(1e-2))
            .with_max_bond_dim(amp_cap);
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
        assert!(
            seq_norm.report().error_bound > 1e-6 * state.norm().unwrap(),
            "{label} the amplification check needs a real truncation"
        );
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
#[ignore = "heavy: runs in the scheduled heavy-tests workflow (see CONTRIBUTING.md)"]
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
