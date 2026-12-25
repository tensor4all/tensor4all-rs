use super::*;

fn resolved(limit: f64, image_norm: f64, given: bool) -> ResolvedSrcCheck {
    ResolvedSrcCheck {
        limit,
        image_norm,
        given,
        single_precision: false,
    }
}

fn resolved_f32(limit: f64, image_norm: f64, given: bool) -> ResolvedSrcCheck {
    ResolvedSrcCheck {
        limit,
        image_norm,
        given,
        single_precision: true,
    }
}

fn class(result: Result<()>) -> TreeTNOperationError {
    TreeTNOperationError::from(result.unwrap_err())
}

#[test]
fn the_error_is_the_square_root_of_the_lost_norm() {
    // ||AX|| = 5 and ||Y|| = 4 leave ||AX - Y|| = 3.
    resolved(0.601, 5.0, true).verify_norm(4.0, 1.0).unwrap();
    let error = class(resolved(0.599, 5.0, true).verify_norm(4.0, 1.0));
    let TreeTNOperationError::SrcErrorAboveLimit { payload, context } = error else {
        panic!("wrong variant");
    };
    assert!((payload.relative_error - 0.6).abs() < 1.0e-15);
    assert_eq!((payload.limit, context.as_str()), (0.599, ""));
    assert_eq!((payload.image_norm, payload.result_norm), (5.0, 4.0));
}

#[test]
fn a_slightly_negative_difference_counts_as_zero() {
    resolved(1.0e-6, 1.0, true)
        .verify_norm(1.0 + 4.0 * f64::EPSILON, 1.0)
        .unwrap();
    resolved(1.0e-6, 0.0, true).verify_norm(0.0, 1.0).unwrap();
}

#[test]
fn a_few_ulps_of_roundoff_pass_at_the_smallest_limit() {
    for given in [true, false] {
        let check = resolved(MIN_RELATIVE_ERROR, 1.0, given);
        for ulps in [-4.0, -1.0, 1.0, 4.0] {
            check.verify_norm(1.0 + ulps * f64::EPSILON, 1.0).unwrap();
        }
        // A squared loss of 2e-12 is far above roundoff, in both directions.
        assert!(matches!(
            class(check.verify_norm(1.0 - 1.0e-12, 1.0)),
            TreeTNOperationError::SrcErrorAboveLimit { .. }
        ));
        check.verify_norm(1.0 + 1.0e-12, 1.0).unwrap_err();
    }
}

#[test]
fn an_image_norm_below_the_result_norm_is_not_accepted() {
    for image_norm in [0.0, 0.9] {
        assert!(matches!(
            class(resolved(1.0e-2, image_norm, true).verify_norm(1.0, 1.0)),
            TreeTNOperationError::InvalidConfiguration { .. }
        ));
        // A computed norm is not the caller's mistake.
        assert!(matches!(
            class(resolved(1.0e-2, image_norm, false).verify_norm(1.0, 1.0)),
            TreeTNOperationError::Operation { .. }
        ));
    }
    // The square of this limit overflows.
    assert!(matches!(
        class(resolved(1.0e200, 0.0, true).verify_norm(1.0, 1.0)),
        TreeTNOperationError::InvalidConfiguration { .. }
    ));
}

#[test]
fn a_result_norm_that_is_not_finite_is_an_error() {
    for norm in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            class(resolved(0.5, 1.0, true).verify_norm(norm, 1.0)),
            TreeTNOperationError::Operation { .. }
        ));
    }
}

#[test]
fn invalid_limits_and_norms_are_rejected() {
    SrcErrorCheck::given(f64::EPSILON.sqrt(), 0.0)
        .validate()
        .unwrap();
    for check in [
        SrcErrorCheck::given(0.0, 1.0),
        SrcErrorCheck::given(1.0e-8, 1.0),
        SrcErrorCheck::given(f64::NAN, 1.0),
        SrcErrorCheck::computed(f64::INFINITY),
        SrcErrorCheck::given(0.1, -1.0),
        SrcErrorCheck::given(0.1, f64::NAN),
        SrcErrorCheck::given(0.1, f64::INFINITY),
    ] {
        assert!(
            matches!(
                class(check.validate()),
                TreeTNOperationError::InvalidConfiguration { .. }
            ),
            "{check:?}"
        );
    }
}

#[test]
fn single_precision_roundoff_tracks_f32_without_widening_f64_or_given() {
    // `1.6_f32 * 1.6_f32` rounds up by ~0.5 ULP in f32, giving a squared
    // relative loss of ~4.1e-8 (apparent relative error ~2.02e-4).
    let x = 1.6_f32;
    let computed_image_norm = f64::from(x * x).sqrt();
    let result_norm = f64::from(x);

    // Computed single precision treats this f32 squaring roundoff as zero.
    resolved_f32(1.0e-6, computed_image_norm, false)
        .verify_norm(result_norm, 1.0)
        .unwrap();

    // `Given` never applies the f32 roundoff allowance, even if flagged single
    // precision, and double precision does not widen its roundoff floor.
    assert!(matches!(
        class(resolved(1.0e-6, computed_image_norm, true).verify_norm(result_norm, 1.0)),
        TreeTNOperationError::SrcErrorAboveLimit { .. }
    ));
    assert!(matches!(
        class(resolved_f32(1.0e-6, computed_image_norm, true).verify_norm(result_norm, 1.0)),
        TreeTNOperationError::SrcErrorAboveLimit { .. }
    ));
    assert!(matches!(
        class(resolved(1.0e-6, computed_image_norm, false).verify_norm(result_norm, 1.0)),
        TreeTNOperationError::SrcErrorAboveLimit { .. }
    ));

    // A genuine error well above f32 roundoff is still rejected.
    assert!(matches!(
        class(resolved_f32(1.0e-3, 1.0, false).verify_norm(0.99, 1.0)),
        TreeTNOperationError::SrcErrorAboveLimit { .. }
    ));
    assert!(matches!(
        class(resolved_f32(1.0e-3, 1.0, false).verify_norm(1.01, 1.0)),
        TreeTNOperationError::Operation { .. }
    ));
}

#[test]
fn roundoff_cutoff_boundaries_per_precision_path() {
    let lost_of = |ratio: f64| (1.0 - ratio) * (1.0 + ratio);

    // Double-precision cutoff (`16 * f64::EPSILON`), shared by `Computed` in
    // f64 and unconditionally by `Given` (even when flagged single precision).
    let f64_cutoff = ROUNDOFF_EPSILONS * f64::EPSILON;
    let f64_in_below = 1.0 - 8.0 * f64::EPSILON;
    let f64_out_below = 1.0 - 8.5 * f64::EPSILON;
    let f64_in_above = 1.0 + 7.0 * f64::EPSILON;
    let f64_out_above = 1.0 + 8.0 * f64::EPSILON;
    assert!(lost_of(f64_in_below) > 0.0 && lost_of(f64_in_below).abs() <= f64_cutoff);
    assert!(lost_of(f64_out_below) > 0.0 && lost_of(f64_out_below).abs() > f64_cutoff);
    assert!(lost_of(f64_in_above) < 0.0 && lost_of(f64_in_above).abs() <= f64_cutoff);
    assert!(lost_of(f64_out_above) < 0.0 && lost_of(f64_out_above).abs() > f64_cutoff);

    for (given, single_precision) in [(false, false), (true, false), (true, true)] {
        let check = ResolvedSrcCheck {
            limit: MIN_RELATIVE_ERROR,
            image_norm: 1.0,
            given,
            single_precision,
        };
        check.verify_norm(f64_in_below, 1.0).unwrap();
        check.verify_norm(f64_in_above, 1.0).unwrap();
        assert!(matches!(
            class(check.verify_norm(f64_out_below, 1.0)),
            TreeTNOperationError::SrcErrorAboveLimit { .. }
        ));
        let above_err = class(check.verify_norm(f64_out_above, 1.0));
        if given {
            assert!(
                matches!(above_err, TreeTNOperationError::InvalidConfiguration { .. }),
                "{above_err:?}"
            );
        } else {
            assert!(
                matches!(above_err, TreeTNOperationError::Operation { .. }),
                "{above_err:?}"
            );
        }
    }

    // Single-precision cutoff (`16 * f32::EPSILON`), used when `Computed`
    // contracts in single precision.
    let e32 = f64::from(f32::EPSILON);
    let f32_cutoff = ROUNDOFF_EPSILONS * e32;
    let step = 2.0_f64.powi(-40);
    let f32_in_below = 1.0 - 8.0 * e32;
    let f32_out_below = 1.0 - 8.0 * e32 - step;
    let f32_in_above = 1.0 + 8.0 * e32 - step;
    let f32_out_above = 1.0 + 8.0 * e32;
    assert!(lost_of(f32_in_below) > 0.0 && lost_of(f32_in_below).abs() <= f32_cutoff);
    assert!(lost_of(f32_out_below) > 0.0 && lost_of(f32_out_below).abs() > f32_cutoff);
    assert!(lost_of(f32_in_above) < 0.0 && lost_of(f32_in_above).abs() <= f32_cutoff);
    assert!(lost_of(f32_out_above) < 0.0 && lost_of(f32_out_above).abs() > f32_cutoff);

    let f32_check = resolved_f32(MIN_RELATIVE_ERROR, 1.0, false);
    f32_check.verify_norm(f32_in_below, 1.0).unwrap();
    f32_check.verify_norm(f32_in_above, 1.0).unwrap();
    assert!(matches!(
        class(f32_check.verify_norm(f32_out_below, 1.0)),
        TreeTNOperationError::SrcErrorAboveLimit { .. }
    ));
    assert!(matches!(
        class(f32_check.verify_norm(f32_out_above, 1.0)),
        TreeTNOperationError::Operation { .. }
    ));
}

#[test]
fn power_of_two_scaling_covers_extreme_exponents() {
    for &value in &[
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0e-170,
        1.0e-300,
        1.0,
        1.0e170,
        1.0e300,
        f64::MAX,
    ] {
        let exp = binary_exponent(value);
        let scaled = scale_by_pow2(value, -i64::from(exp));
        assert!(
            (1.0..2.0).contains(&scaled),
            "value {value:e}, exp {exp}, scaled {scaled:e}"
        );
        assert_eq!(scale_by_pow2(scaled, i64::from(exp)), value);
    }
    assert_eq!(scale_by_pow2(0.0, 10_000), 0.0);
    assert_eq!(scale_by_pow2(0.0, -10_000), 0.0);
    assert_eq!(scale_by_pow2(1.0, 2_000), f64::INFINITY);
    assert_eq!(scale_by_pow2(1.0, -2_000), 0.0);
    // Single IEEE-754 rounding into subnormals (no double rounding at -1024 then -1).
    assert_eq!(
        scale_by_pow2(1.0 + 3.0 * f64::EPSILON, -1025),
        f64::from_bits(1_u64 << 49)
    );
    // Odd and even squared scale exponents, including near `f64::MAX` and `f64::MIN_POSITIVE`.
    assert_eq!(sqrt_scaled_pow2(0.0, 1001), 0.0);
    assert!(sqrt_scaled_pow2(f64::NAN, 1).is_nan());
    assert_eq!(sqrt_scaled_pow2(f64::INFINITY, -1001), f64::INFINITY);
    assert_eq!(sqrt_scaled_pow2(2.0, 1), 2.0);
    assert_eq!(sqrt_scaled_pow2(0.5, 1), 1.0);
    assert_eq!(
        sqrt_scaled_pow2(f64::MIN_POSITIVE / 2.0, -1021),
        f64::MIN_POSITIVE
    );
    assert!(
        (sqrt_scaled_pow2(f64::MAX, 1023) - (0.5 * f64::MAX).sqrt() * pow2_f64(512)).abs() == 0.0
    );
}

#[test]
fn computed_image_norm_handles_extreme_scales_and_non_finite_guards() {
    use tensor4all_core::legacy::default_cpu_execution_context;
    use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor};

    use crate::treetn::contraction::src_probe::ContextSrcOps;

    let context = ExecutionContext::Cpu(default_cpu_execution_context().unwrap());
    let ops = ContextSrcOps(&context);
    let single_site = |state_vals: Vec<f64>, op_vals: Vec<f64>| {
        let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
        let state = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i.clone()], state_vals).unwrap()],
            vec![0],
        )
        .unwrap();
        let op = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i, o], op_vals).unwrap()],
            vec![0],
        )
        .unwrap();
        (state, op)
    };
    let identity = vec![1.0, 0.0, 0.0, 1.0];

    for &target in &[
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        1.0e-170,
        1.0e170,
        1.0e308,
        f64::MAX,
    ] {
        let (state, op) = single_site(vec![target, 0.0], identity.clone());
        let (norm, single) =
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
        assert!(!single);
        assert_eq!(norm, target);
    }

    // Extreme scale on the operator rather than the state works symmetrically.
    let (state, op) = single_site(vec![1.0, 0.0], vec![1.0e-170, 0.0, 0.0, 1.0e-170]);
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, 1.0e-170);

    let (state, op) = single_site(vec![1.0, 0.0], vec![1.0e170, 0.0, 0.0, 1.0e170]);
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, 1.0e170);

    // Opposing extreme scales whose product is mid-range must neither underflow
    // nor overflow when the bra operator is absorbed.
    let (state, op) = single_site(
        vec![pow2_f64(770), 0.0],
        vec![pow2_f64(-1000), 0.0, 0.0, pow2_f64(-1000)],
    );
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, pow2_f64(-230));

    let (state, op) = single_site(
        vec![pow2_f64(-770), 0.0],
        vec![pow2_f64(1000), 0.0, 0.0, pow2_f64(1000)],
    );
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, pow2_f64(230));

    // Upscaling a tiny intermediate must stay below 1.0 so multiplying by a
    // `f64::MAX` bra state on the final step cannot overflow.
    let (state, op) = single_site(
        vec![f64::MAX, 0.0],
        vec![pow2_f64(-1001), 0.0, 0.0, pow2_f64(-1001)],
    );
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, f64::MAX * pow2_f64(-1001));

    // Subnormal one-site scalar state `2^-1074` with operator `2^1000` has true
    // norm `2^-74`; pre-scaling the bra state prevents the final contraction
    // from underflowing to zero.
    {
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let state = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i.clone()], vec![f64::from_bits(1)]).unwrap()],
            vec![0],
        )
        .unwrap();
        let op = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i, o], vec![pow2_f64(1000)]).unwrap()],
            vec![0],
        )
        .unwrap();
        let (norm, single) =
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
        assert!(!single);
        assert_eq!(norm, pow2_f64(-74));
    }

    // Earlier-pair overflow on a one-site network (`2^-1010 * 2^1022 = 2^12` on
    // step 1, then `2^12 * 2^1022 = 2^1034` on step 2 without pre-scaling).
    let (state, op) = single_site(
        vec![pow2_f64(-1010), 0.0],
        vec![pow2_f64(1022), 0.0, 0.0, pow2_f64(1022)],
    );
    let (norm, single) =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
    assert!(!single);
    assert_eq!(norm, pow2_f64(12));

    // Earlier-pair overflow (and underflow mirror) on a two-site network where
    // site 0's unscaled local product `2^600 * 2^600 = 2^1200` overflows (or
    // `2^-600 * 2^-600 = 2^-1200` underflows) before the callback could rescale
    // the product, while site 1 cancels it to true norm `1.0`.
    for &(e_site0, e_site1) in &[(600_i32, -600_i32), (-600_i32, 600_i32)] {
        let [s0, s1, o0, o1, sb, ob] = [(); 6].map(|_| DynIndex::new_dyn(1));
        let state = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![
                IdxTensor::from_dense(vec![s0.clone(), sb.clone()], vec![pow2_f64(e_site0)])
                    .unwrap(),
                IdxTensor::from_dense(vec![sb, s1.clone()], vec![pow2_f64(e_site1)]).unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap();
        let op = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![
                IdxTensor::from_dense(vec![s0, o0, ob.clone()], vec![pow2_f64(e_site0)]).unwrap(),
                IdxTensor::from_dense(vec![ob, s1, o1], vec![pow2_f64(e_site1)]).unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap();
        let (norm, single) =
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
        assert!(!single);
        assert_eq!(norm, 1.0);
    }

    // Extreme scale split across a two-site network stays finite and normal.
    for &(e0, e1) in &[(-120_i32, -850_i32), (120_i32, 850_i32)] {
        let [s0, s1, o0, o1, sb, ob] = [(); 6].map(|_| DynIndex::new_dyn(1));
        let state = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![
                IdxTensor::from_dense(vec![s0.clone(), sb.clone()], vec![pow2_f64(e0)]).unwrap(),
                IdxTensor::from_dense(vec![sb, s1.clone()], vec![pow2_f64(e1)]).unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap();
        let op = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![
                IdxTensor::from_dense(vec![s0, o0, ob.clone()], vec![1.0]).unwrap(),
                IdxTensor::from_dense(vec![ob, s1, o1], vec![1.0]).unwrap(),
            ],
            vec![0, 1],
        )
        .unwrap();
        let (norm, single) =
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
        assert!(!single);
        assert_eq!(norm, pow2_f64(e0 + e1));
    }

    // Extreme f32 scales rescale safely while still tracking single precision.
    for &target in &[1.0e-25_f32, 1.0e25_f32] {
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let state = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i.clone()], vec![target]).unwrap()],
            vec![0],
        )
        .unwrap();
        let op = TreeTN::<IdxTensor, usize>::from_tensors(
            vec![IdxTensor::from_dense(vec![i, o], vec![1.0_f32]).unwrap()],
            vec![0],
        )
        .unwrap();
        let (norm, single) =
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap();
        assert!(single);
        assert!(
            (norm - f64::from(target)).abs() <= 4.0 * f64::from(f32::EPSILON) * f64::from(target),
            "norm {norm:e} != {target:e}"
        );
    }

    // Overflowing true product norm (1e200 * 1e200 > f64::MAX) is still rejected as non-finite.
    let (state, op) = single_site(vec![1.0e200, 0.0], vec![1.0e200, 0.0, 0.0, 1.0e200]);
    let err =
        computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).unwrap_err();
    assert!(err.to_string().contains("not finite"), "{err}");

    // NaN / Inf inputs are rejected as non-finite operations.
    for bad in [f64::NAN, f64::INFINITY] {
        let (state, op) = single_site(vec![bad, 0.0], identity.clone());
        let err = class(
            computed_image_norm(&state, &op, SrcImageNorm::DEFAULT_MEMORY_LIMIT, &ops).map(|_| ()),
        );
        assert!(
            matches!(err, TreeTNOperationError::Operation { .. }),
            "{err:?}"
        );
    }

    // Memory limit check still triggers before contraction on extreme norms.
    let (state, op) = single_site(vec![1.0e-170, 0.0], identity);
    let err = class(computed_image_norm(&state, &op, 8, &ops).map(|_| ()));
    assert!(
        matches!(err, TreeTNOperationError::InvalidConfiguration { .. }),
        "{err:?}"
    );
}

mod exact_rescaling {
    use tensor4all_core::legacy::default_cpu_execution_context;
    use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, TensorElement};
    use tensor4all_tensorbackend::explicit::Session;
    use tensor4all_tensorbackend::CpuEngine;

    use super::super::*;
    use crate::treetn::contraction::src_probe::{ContextSrcOps, SrcOps};
    use crate::treetn::contraction::SessionViewLeaves;

    type Network = TreeTN<IdxTensor, usize>;

    fn network(tensors: Vec<IdxTensor>) -> Network {
        let names = (0..tensors.len()).collect();
        TreeTN::from_tensors(tensors, names).unwrap()
    }

    fn dense<T: TensorElement>(indices: &[&DynIndex], data: Vec<T>) -> IdxTensor {
        IdxTensor::from_dense(indices.iter().map(|&i| i.clone()).collect(), data).unwrap()
    }

    /// The computed image norm on the context and on the session operations.
    fn on_both_routes(state: &Network, op: &Network) -> [anyhow::Result<f64>; 2] {
        let limit = SrcImageNorm::DEFAULT_MEMORY_LIMIT;
        let context = ExecutionContext::Cpu(default_cpu_execution_context().unwrap());
        let by_context = computed_image_norm(state, op, limit, &ContextSrcOps(&context));
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let by_session =
            computed_image_norm(state, op, limit, &SessionViewLeaves::new(&mut session));
        [by_context, by_session].map(|result| result.map(|(norm, _)| norm))
    }

    fn assert_norm(state: &Network, op: &Network, expected: f64) {
        for result in on_both_routes(state, op) {
            assert_eq!(result.unwrap(), expected);
        }
    }

    fn assert_refused(state: &Network, op: &Network) {
        for result in on_both_routes(state, op) {
            let message = result.unwrap_err().to_string();
            assert!(message.contains("SrcImageNorm::Given"), "{message}");
        }
    }

    #[test]
    fn rescaling_keeps_an_entry_far_below_the_largest() {
        // The operator selects the small entry, so `A x = 2^-600 * 2^600`.
        let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(1));
        let state = network(vec![dense(&[&i], vec![pow2_f64(600), pow2_f64(-600)])]);
        let op = network(vec![dense(&[&i, &o], vec![0.0, pow2_f64(600)])]);
        assert_norm(&state, &op, 1.0);
    }

    #[test]
    fn a_range_too_wide_for_any_scale_is_refused() {
        let (i, o) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
        let state = network(vec![dense(&[&i], vec![pow2_f64(600), pow2_f64(-600)])]);
        let op = network(vec![dense(
            &[&i, &o],
            vec![pow2_f64(600), 0.0, 0.0, pow2_f64(-600)],
        )]);
        assert_refused(&state, &op);

        // Scaling down would round the small imaginary part of one entry.
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let value = num_complex::Complex64::new(pow2_f64(1000), pow2_f64(-1000));
        let state = network(vec![dense(&[&i], vec![value])]);
        let op = network(vec![dense(&[&i, &o], vec![pow2_f64(100)])]);
        assert_refused(&state, &op);
    }

    /// Two sites whose local factors are `2^exps[0]` and `2^exps[1]`, in `T`.
    fn scalar_pair<T: TensorElement + Copy>(values: [T; 2]) -> (Network, Network) {
        let [s0, s1, o0, o1, sb, ob] = [(); 6].map(|_| DynIndex::new_dyn(1));
        let state = network(vec![
            dense(&[&s0, &sb], vec![values[0]]),
            dense(&[&sb, &s1], vec![values[1]]),
        ]);
        let op = network(vec![
            dense(&[&s0, &o0, &ob], vec![values[0]]),
            dense(&[&ob, &s1, &o1], vec![values[1]]),
        ]);
        (state, op)
    }

    #[test]
    fn mirrored_sites_neither_overflow_nor_underflow() {
        for values in [
            [pow2_f64(600), pow2_f64(-600)],
            [pow2_f64(-600), pow2_f64(600)],
        ] {
            let (state, op) = scalar_pair(values);
            assert_norm(&state, &op, 1.0);
        }
        for values in [
            [2.0_f32.powi(100), 2.0_f32.powi(-100)],
            [2.0_f32.powi(-100), 2.0_f32.powi(100)],
        ] {
            let (state, op) = scalar_pair(values);
            assert_norm(&state, &op, 1.0);
        }
    }

    #[test]
    fn a_compact_diagonal_operand_is_rescaled_not_contracted_unchanged() {
        let [s0, o0, sb] = [(); 3].map(|_| DynIndex::new_dyn(1));
        let [s1, o1, ob] = [(); 3].map(|_| DynIndex::new_dyn(2));
        // Leaf: `16 * 2^1022` overflows; the root factor `2^-1026` brings the
        // exact image norm back to 1.
        let state = network(vec![
            dense(&[&s0, &sb], vec![pow2_f64(-513) * pow2_f64(-513)]),
            dense(&[&sb, &s1], vec![16.0, 16.0]),
        ]);
        let diagonal = IdxTensor::from_diag(
            vec![s1.clone(), o1.clone(), ob.clone()],
            vec![pow2_f64(1022), pow2_f64(1022)],
        )
        .unwrap();
        assert!(diagonal.is_diag());
        let op = network(vec![dense(&[&s0, &o0, &ob], vec![1.0, 0.0]), diagonal]);
        assert_norm(&state, &op, 1.0);
    }

    /// `A x` cancels in the real part and leaves `i * 2^-1200` from parts whose
    /// entry moduli are unremarkable; a second site carries `2^600`.
    #[test]
    fn a_tiny_imaginary_part_that_survives_cancellation_is_not_lost() {
        let [s0, s1, o0, o1, sb, ob] = [2, 1, 1, 1, 1, 1].map(DynIndex::new_dyn);
        let tiny = pow2_f64(-600);
        let state = network(vec![
            dense(
                &[&s0, &sb],
                vec![
                    num_complex::Complex64::new(1.0, tiny),
                    num_complex::Complex64::new(1.0, 0.0),
                ],
            ),
            dense(&[&sb, &s1], vec![pow2_f64(600)]),
        ]);
        let op = network(vec![
            dense(&[&s0, &o0, &ob], vec![tiny, -tiny]),
            dense(&[&ob, &s1, &o1], vec![1.0]),
        ]);
        assert_norm(&state, &op, tiny);
    }

    #[test]
    fn a_part_too_small_for_any_common_scale_is_refused() {
        // The product of the two imaginary parts cannot be kept next to the
        // product of the real parts.
        for (real, factor) in [(1.0, pow2_f64(1022)), (pow2_f64(500), pow2_f64(16))] {
            let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
            let value = num_complex::Complex64::new(real, f64::from_bits(1));
            let state = network(vec![dense(&[&i], vec![value])]);
            let op = network(vec![dense(&[&i, &o], vec![factor])]);
            assert_refused(&state, &op);
        }
    }

    #[test]
    fn a_part_that_cannot_be_scaled_down_leaves_the_shift_to_the_other_operand() {
        // Parts `1` and `2^-1074` against `2^1022`: the first operand cannot be
        // scaled down exactly, the second one can.
        let double = Precision::of(false);
        let (a, b) = pair_shifts((-1074, 0), double, (1022, 1022), double, 2, double).unwrap();
        assert_eq!((a, b), (0, -25));
    }

    /// Operations whose Frobenius norm squares the entries without scaling, as
    /// the CUDA reduction of `norm_in` does.
    struct SquaringNorm<'a>(ContextSrcOps<'a>);

    impl SrcOps<IdxTensor> for SquaringNorm<'_> {
        fn component_range(&self, tensor: &IdxTensor) -> anyhow::Result<(f64, Option<f64>)> {
            self.0.component_range(tensor)
        }

        fn norm(&self, tensor: &IdxTensor) -> anyhow::Result<f64> {
            let values = tensor.to_vec::<f64>()?;
            Ok(values.iter().map(|value| value * value).sum::<f64>().sqrt())
        }
    }

    #[test]
    fn the_squared_image_norm_is_not_squared_again() {
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let state = network(vec![dense(&[&i], vec![1.0e-100])]);
        let op = network(vec![dense(&[&i, &o], vec![1.0])]);
        let context = ExecutionContext::Cpu(default_cpu_execution_context().unwrap());
        let (norm, _) = computed_image_norm(
            &state,
            &op,
            SrcImageNorm::DEFAULT_MEMORY_LIMIT,
            &SquaringNorm(ContextSrcOps(&context)),
        )
        .unwrap();
        assert_eq!(norm, 1.0e-100);
    }

    #[test]
    fn scale_underflow_to_zero_is_rejected() {
        // One-site scalar product `X = A = 2^-600`: exact `||AX|| = 2^-1200` is
        // nonzero, so the rescaled squared contraction is positive, but
        // restoring the scale rounds to 0.0 in f64. Must error rather than
        // returning 0.0 and triggering the zero/zero success path.
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let state = network(vec![dense(&[&i], vec![pow2_f64(-600)])]);
        let op = network(vec![dense(&[&i, &o], vec![pow2_f64(-600)])]);
        for result in on_both_routes(&state, &op) {
            let err = result.unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains("underflow"),
                "expected scale underflow error, got: {message}"
            );
        }
    }

    #[test]
    fn first_pair_shift_promotes_f32_contraction_to_f64_precision() {
        // One-site dense f32 state `2^125` with f32 identity: the first pair
        // requires a power-of-two shift, whose f64 scalar factor promotes the
        // shifted operand to f64. Every executed pair then runs in mixed
        // f64/f32 -> f64 precision, so `computed_image_norm` must report f64
        // precision (`single_precision == false`) and keep the f64 allowance.
        let (i, o) = (DynIndex::new_dyn(1), DynIndex::new_dyn(1));
        let scale = 2.0_f32.powi(125);
        let state = network(vec![dense(&[&i], vec![scale])]);
        let op = network(vec![dense(&[&i, &o], vec![1.0_f32])]);

        let limit = SrcImageNorm::DEFAULT_MEMORY_LIMIT;
        let context = ExecutionContext::Cpu(default_cpu_execution_context().unwrap());
        let ctx_ops = ContextSrcOps(&context);
        let mut engine = CpuEngine::serial();
        let mut session = Session::new(&mut engine);
        let session_ops = SessionViewLeaves::new(&mut session);

        let expected_norm = f64::from(scale);
        for (route, (norm, single)) in [
            (
                "context",
                computed_image_norm(&state, &op, limit, &ctx_ops).unwrap(),
            ),
            (
                "session",
                computed_image_norm(&state, &op, limit, &session_ops).unwrap(),
            ),
        ] {
            assert_eq!(norm, expected_norm, "{route}");
            assert!(
                !single,
                "{route}: shifted first pair ran in f64, must not select f32 allowance"
            );
        }

        // End-to-end resolved check: a 5e-7 norm drop (~1e-3 relative error,
        // inside 16 * f32::EPSILON squared loss but far above 16 * f64::EPSILON)
        // must be rejected with `SrcErrorAboveLimit`.
        let check = SrcErrorCheck::computed(1.0e-6);
        let resolved_ctx = check.resolve(&[&state], &op, &ctx_ops).unwrap();
        let resolved_sess = check.resolve(&[&state], &op, &session_ops).unwrap();
        let perturbed = expected_norm * (1.0 - 5.0e-7);
        for resolved in [resolved_ctx, resolved_sess] {
            assert!(matches!(
                TreeTNOperationError::from(resolved.verify_norm(perturbed, 1.0).unwrap_err()),
                TreeTNOperationError::SrcErrorAboveLimit { .. }
            ));
        }
    }
}
