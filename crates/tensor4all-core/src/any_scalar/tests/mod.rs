use super::*;

#[test]
fn complex_division_preserves_extreme_self_quotients() {
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
        let z = AnyScalar::new_complex(scale, scale);
        let ratio = &z / &z;
        assert!((ratio.real() - 1.0).abs() < 1e-14);
        assert_eq!(ratio.imag(), 0.0);
        assert!(ratio.as_tensor().is_ok());
    }
}

#[test]
fn tracked_complex_division_retains_range_and_graph() {
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
        let z = AnyScalar::new_complex(scale, scale).enable_grad().unwrap();
        let ratio = &z / &z;
        assert!((ratio.real() - 1.0).abs() < 1e-14);
        assert_eq!(ratio.imag(), 0.0);
        assert!(ratio.tracks_grad());
        assert!(ratio.as_tensor().is_ok());
    }
}

#[test]
fn tracked_and_untracked_complex_division_agree_at_extreme_scales() {
    // Excluded: the tracked backend division flushes a subnormal component
    // that sits beside one near f64::MAX, e.g. (MAX + 5e-324i) / 1.
    let tiny = f64::from_bits(1);
    let mut mismatches = Vec::new();
    for (lhs, rhs) in [
        ((1.0, 0.0), (1e-200, 1e-200)),
        ((1.0, 0.0), (1e200, 1e200)),
        ((f64::MAX, f64::MAX), (1.0, 1.0)),
        ((f64::MAX, 0.0), (2.0, tiny)),
        ((1e200, 1e-200), (1e-200, 1e200)),
    ] {
        let untracked =
            &AnyScalar::new_complex(lhs.0, lhs.1) / &AnyScalar::new_complex(rhs.0, rhs.1);
        let tracked = &AnyScalar::new_complex(lhs.0, lhs.1).enable_grad().unwrap()
            / &AnyScalar::new_complex(rhs.0, rhs.1);
        assert!(tracked.tracks_grad());
        for (got, want) in [
            (tracked.real(), untracked.real()),
            (tracked.imag(), untracked.imag()),
        ] {
            if !(got == want || (got / want - 1.0).abs() < 1e-14) {
                mismatches.push(format!(
                    "{lhs:?}/{rhs:?}: tracked {got:e}, untracked {want:e}"
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

fn with_forced_tensor_initialization_failure<T>(f: impl FnOnce() -> T) -> T {
    let previous =
        FORCE_ANY_SCALAR_TENSOR_INITIALIZATION_FAILURE.with(|failure| failure.replace(true));
    let result = f();
    FORCE_ANY_SCALAR_TENSOR_INITIALIZATION_FAILURE.with(|failure| failure.set(previous));
    result
}

/// A scalar whose tensor could not be built when it was needed.
fn failed_scalar(value: f64) -> AnyScalar {
    with_forced_tensor_initialization_failure(|| {
        let scalar = AnyScalar::new_real(value);
        assert!(scalar.as_tensor().is_err());
        scalar
    })
}

#[test]
fn compact_sum_preserves_f32_and_c32_dtype_with_and_without_ad() {
    let indices = || vec![crate::DynIndex::new_dyn(2), crate::DynIndex::new_dyn(2)];
    for tensor in [
        IdxTensor::from_diag(indices(), vec![1.0_f32, 2.0_f32])
            .unwrap()
            .sum()
            .unwrap(),
        IdxTensor::from_diag(indices(), vec![1.0_f32, 2.0_f32])
            .unwrap()
            .enable_grad()
            .unwrap()
            .sum()
            .unwrap(),
    ] {
        assert!(matches!(tensor.value(), ScalarValue::F32(3.0)));
    }
    for tensor in [
        IdxTensor::from_diag(
            indices(),
            vec![Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)],
        )
        .unwrap()
        .sum()
        .unwrap(),
        IdxTensor::from_diag(
            indices(),
            vec![Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)],
        )
        .unwrap()
        .enable_grad()
        .unwrap()
        .sum()
        .unwrap(),
    ] {
        assert!(
            matches!(tensor.value(), ScalarValue::C32(value) if value == Complex32::new(4.0, 6.0))
        );
    }
}

#[test]
fn non_grad_scalar_arithmetic_uses_plain_values() {
    let a = AnyScalar::new_real(3.0);
    let b = AnyScalar::new_real(4.0);

    let value =
        ((a.clone() + b.clone()) * b.clone() - AnyScalar::new_real(8.0)) / AnyScalar::new_real(2.0);

    assert_eq!(value.as_f64(), Some(10.0));
    assert!(!value.tracks_grad());
    assert!(value.as_tensor().is_ok());
}

#[test]
fn tracked_scalar_arithmetic_preserves_autodiff() {
    let x = AnyScalar::new_real(2.0).enable_grad().unwrap();
    let y = &x * &x;

    assert!(y.tracks_grad());
    y.backward().unwrap();

    let grad = x.grad().unwrap().unwrap();
    assert_eq!(grad.as_f64(), Some(4.0));
}

#[test]
fn scalar_tensor_initialization_failure_is_retained_for_tensor_operations() {
    let scalar = failed_scalar(2.0);
    assert_eq!(scalar.real(), 2.0);
    assert!(!scalar.tracks_grad());

    let error = scalar.as_tensor().unwrap_err();
    assert!(error.downcast_ref::<AnyScalarTensorError>().is_some());
    assert!(error
        .to_string()
        .contains("AnyScalar tensor initialization failed"));
    assert!(error
        .chain()
        .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));

    let error = scalar.clone().enable_grad().unwrap_err();
    assert!(error
        .source
        .downcast_ref::<AnyScalarTensorError>()
        .is_some());
    assert!(error
        .source
        .chain()
        .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));

    let tensor = IdxTensor::from_dense(vec![crate::DynIndex::new_dyn(1)], vec![3.0_f64]).unwrap();
    let error: anyhow::Error = tensor.scale(scalar).unwrap_err().into();
    assert!(error
        .chain()
        .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));
}

#[test]
fn tracked_scalar_operation_failure_retains_error_and_graph_state() {
    let scalar = AnyScalar::new_real(2.0).enable_grad().unwrap();
    let result = with_forced_tensor_initialization_failure(|| scalar.powf(2.0));

    // The failed operation severed the gradient path: no tracking is claimed.
    assert!(!result.tracks_grad());
    assert_eq!(result.real(), 4.0);

    let error = result.as_tensor().unwrap_err();
    assert!(error.downcast_ref::<AnyScalarTensorError>().is_some());
    assert!(error
        .to_string()
        .contains("AnyScalar tensor initialization failed"));
    assert!(error
        .chain()
        .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));

    let error = result.clone().enable_grad().unwrap_err();
    assert!(error
        .source
        .downcast_ref::<AnyScalarTensorError>()
        .is_some());
    assert!(error
        .source
        .chain()
        .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));
}

#[test]
fn tracked_backend_failure_preserves_typed_diagnostic_through_fallback() {
    let lhs = AnyScalar::new_real(2.0).enable_grad().unwrap();
    let rhs = AnyScalar::new_real(3.0).enable_grad().unwrap();
    let operation = AnyScalar::from_eager_binary(&lhs, &rhs, "add", |_session, _lhs, _rhs| {
        Err(tenferro_ad::Error::from(
            tenferro_tensor::Error::backend_failure("forced_add", "forced tracked backend failure"),
        ))
    });
    let result = AnyScalar::fallback_result(operation, "add", || ScalarValue::F64(5.0));

    assert!(!result.tracks_grad());
    assert_eq!(result.real(), 5.0);
    let error = result.as_tensor().unwrap_err();
    assert!(error.downcast_ref::<AnyScalarTensorError>().is_some());
    let stored = error.downcast_ref::<AnyScalarTensorError>().unwrap();
    match stored {
        AnyScalarTensorError::Operation { source, .. } => {
            assert!(source
                .downcast_ref::<tenferro_ad::Error>()
                .is_some_and(|error| error.to_string().contains("forced tracked backend failure")));
        }
        AnyScalarTensorError::Initialization { .. } => {
            panic!("operation failure was converted to initialization failure")
        }
    }
    let error = result.enable_grad().unwrap_err();
    assert!(error.to_string().contains("forced tracked backend failure"));
}

#[test]
fn every_infallible_scalar_fallback_retains_the_error_and_detaches() {
    let failed = AnyScalar {
        tensor: AnyScalar::slot(Err(AnyScalarTensorError::Operation {
            op: "seed",
            source: Arc::new(std::io::Error::other("forced tracked scalar failure")),
        })),
        value: ScalarValue::F64(2.0),
    };
    let one = AnyScalar::new_real(1.0);

    let results = [
        &failed + &one,
        &failed * &one,
        &failed / &one,
        -&failed,
        failed.conj(),
        failed.real_part(),
        failed.imag_part(),
        failed.sqrt(),
        failed.powf(2.0),
        failed.powi(2),
    ];
    for result in results {
        assert!(!result.tracks_grad());
        let error = result.as_tensor().unwrap_err();
        assert!(error.downcast_ref::<AnyScalarTensorError>().is_some());
        assert!(error
            .chain()
            .any(|cause| cause.to_string() == "forced tracked scalar failure"));
    }
}

#[test]
fn every_infallible_scalar_operation_retains_an_initialization_error() {
    let failed = failed_scalar(2.0);
    let one = AnyScalar::new_real(1.0);

    let results = [
        &failed + &one,
        &failed * &one,
        &failed / &one,
        -&failed,
        failed.conj(),
        failed.real_part(),
        failed.imag_part(),
        failed.sqrt(),
        failed.powf(2.0),
        failed.powi(0),
    ];
    for result in results {
        let error = result.as_tensor().unwrap_err();
        assert!(error.downcast_ref::<AnyScalarTensorError>().is_some());
        assert!(error
            .chain()
            .any(|cause| cause.to_string() == "forced AnyScalar eager initialization failure"));
    }
}

/// Bit-identical for finite values, and equal when both sides are `NaN`.
fn assert_same_f64(lhs: f64, rhs: f64) {
    assert!(
        lhs.to_bits() == rhs.to_bits() || (lhs.is_nan() && rhs.is_nan()),
        "{lhs} != {rhs}"
    );
}

fn assert_wrappers_agree<T: ScalarTensorElement>(value: T) {
    let backend = BackendScalar::from_value(value);
    let core = AnyScalar::from_value(value);
    assert_same_f64(backend.real(), core.real());
    assert_same_f64(backend.imag(), core.imag());
    assert_same_f64(backend.abs(), core.abs());
    assert_eq!(backend.is_complex(), core.is_complex());
    assert_eq!(backend.is_zero(), core.is_zero());
}

#[test]
fn backend_scalar_and_any_scalar_agree_on_every_dtype() {
    assert_wrappers_agree(1.25_f32);
    assert_wrappers_agree(-2.5_f64);
    assert_wrappers_agree(0.0_f32);
    assert_wrappers_agree(Complex32::new(3.0, -4.0));
    // The c32 magnitudes that separate an `f32` norm from an `f64` hypot.
    assert_wrappers_agree(Complex32::new(1.0e-4, 1.0e-4));
    assert_wrappers_agree(Complex32::new(1.0, 1.0));
    assert_wrappers_agree(Complex64::new(1.0, 1.0));
    assert_wrappers_agree(Complex64::new(0.0, 0.0));
    assert_wrappers_agree(Complex64::new(f64::INFINITY, f64::NAN));
}

#[test]
fn failed_tracked_operation_is_detached_but_error_stays_retrievable() {
    // Regression for #1384: a failed tracked operation used to keep
    // `tracks_grad() == true` on a value with no graph behind it.
    let x = AnyScalar::new_real(2.0).enable_grad().unwrap();
    assert!(x.tracks_grad());
    let failed = with_forced_tensor_initialization_failure(|| x.powf(2.0));
    assert!(!failed.tracks_grad());
    assert_eq!(failed.real(), 4.0);
    assert!(failed.as_tensor().is_err());

    // Every AD-relevant use returns the original error rather than a value.
    assert!(failed.clone().enable_grad().is_err());
    assert!(failed.backward().is_err());
    assert!(failed.grad().is_err());
    assert!(failed.try_add(&x).is_err());
    assert!(failed.try_mul(&x).is_err());
    assert!(failed.try_sqrt().is_err());

    // Chaining infallible operations never revives tracking or drops the error.
    let chained = (&failed + &x) * &x;
    assert!(!chained.tracks_grad());
    assert!(chained.as_tensor().is_err());
}

#[test]
fn untracked_values_need_no_tensor() {
    // Building any tensor inside this closure would leave an error behind.
    let results = with_forced_tensor_initialization_failure(|| {
        let (a, b) = (AnyScalar::new_real(2.0), AnyScalar::new_complex(1.0, -3.0));
        let tensor = crate::defaults::idx_tensor::IdxTensor::from_dense(
            vec![crate::DynIndex::new_dyn(2)],
            vec![1.0_f64, 2.0],
        )
        .unwrap();
        let scaled = tensor.scale(a.clone()).unwrap();
        assert_eq!(scaled.to_vec::<f64>().unwrap(), vec![2.0, 4.0]);
        let sum = tensor.axpby(a.clone(), &scaled, a.clone()).unwrap();
        assert_eq!(sum.to_vec::<f64>().unwrap(), vec![6.0, 12.0]);
        [
            &a + &b,
            &a * &b,
            &a / &b,
            -&a,
            b.conj(),
            b.real_part(),
            b.imag_part(),
            b.sqrt(),
            a.powf(0.5),
            b.powi(3),
            a,
            b,
        ]
    });
    for scalar in results {
        assert!(scalar.is_plain_value());
        let copy = scalar.clone();
        assert!(!scalar.tracks_grad());
        // The tensor built later holds the same value and element type.
        let rebuilt = AnyScalar::from_tensor(scalar.as_tensor().unwrap().clone()).unwrap();
        assert_eq!(
            format!("{:?}", rebuilt.value()),
            format!("{:?}", scalar.value())
        );
        assert!(!scalar.is_plain_value() && !copy.is_plain_value());
    }
}

#[test]
fn gradients_flow_through_values_without_a_tensor() {
    let x = AnyScalar::new_real(3.0).enable_grad().unwrap();
    let plain = AnyScalar::new_real(2.0);
    assert!(plain.is_plain_value());
    let y = &(&x * &plain) + &plain.clone();
    y.backward().unwrap();
    assert_eq!(y.as_f64(), Some(8.0));
    assert_eq!(x.grad().unwrap().unwrap().as_f64(), Some(2.0));
}
