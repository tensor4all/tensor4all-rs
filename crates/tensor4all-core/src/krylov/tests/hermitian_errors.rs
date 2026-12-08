use super::*;

const LANCZOS: &str = "hermitian_lanczos_lowest_eigenpair";
const EXPM: &str = "hermitian_krylov_expm_multiply";

fn assert_invalid(error: KrylovError, expected_solver: &str, expected_reason: &str) {
    match error {
        KrylovError::InvalidOptions { solver, reason } => {
            assert_eq!(solver, expected_solver);
            assert_eq!(reason, expected_reason);
        }
        other => panic!("expected InvalidOptions, got {other:?}"),
    }
}

fn lanczos_invalid(options: &HermitianLanczosOptions, expected_reason: &str) {
    let initial = PlainVector { data: vec![1.0] };
    let error = hermitian_lanczos_lowest_eigenpair(
        |_: &PlainVector| -> Result<PlainVector> {
            panic!("invalid options must be rejected first")
        },
        &initial,
        options,
    )
    .unwrap_err();
    assert_invalid(error, LANCZOS, expected_reason);
}

fn expm_invalid(options: &HermitianKrylovExpmOptions, expected_reason: &str) {
    let initial = PlainVector { data: vec![1.0] };
    let error = hermitian_krylov_expm_multiply(
        |_: &PlainVector| -> Result<PlainVector> {
            panic!("invalid options must be rejected first")
        },
        Complex64::new(1.0, 0.0),
        &initial,
        options,
    )
    .unwrap_err();
    assert_invalid(error, EXPM, expected_reason);
}

#[test]
fn all_lanczos_invalid_options_have_typed_reasons() {
    lanczos_invalid(
        &HermitianLanczosOptions {
            max_iter: 0,
            ..Default::default()
        },
        "max_iter must be greater than zero",
    );

    type Setter = fn(&mut HermitianLanczosOptions, f64);
    let fields: [(&str, Setter); 4] = [
        ("rtol", |options, value| options.rtol = value),
        ("atol", |options, value| options.atol = value),
        ("breakdown_tol", |options, value| {
            options.breakdown_tol = value
        }),
        ("hermitian_tol", |options, value| {
            options.hermitian_tol = value
        }),
    ];
    for (name, set) in fields {
        for value in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut options = HermitianLanczosOptions::default();
            set(&mut options, value);
            lanczos_invalid(&options, &format!("{name} must be finite and non-negative"));
        }
    }
}

#[test]
fn all_expm_invalid_options_have_typed_reasons() {
    expm_invalid(
        &HermitianKrylovExpmOptions {
            max_iter: 0,
            ..Default::default()
        },
        "max_iter must be greater than zero",
    );
    expm_invalid(
        &HermitianKrylovExpmOptions {
            max_time_splits: 0,
            ..Default::default()
        },
        "max_time_splits must be greater than zero",
    );

    type Setter = fn(&mut HermitianKrylovExpmOptions, f64);
    let fields: [(&str, Setter); 3] = [
        ("tol", |options, value| options.tol = value),
        ("breakdown_tol", |options, value| {
            options.breakdown_tol = value
        }),
        ("hermitian_tol", |options, value| {
            options.hermitian_tol = value
        }),
    ];
    for (name, set) in fields {
        for value in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut options = HermitianKrylovExpmOptions::default();
            set(&mut options, value);
            expm_invalid(&options, &format!("{name} must be finite and non-negative"));
        }
    }
}

#[test]
fn zero_and_negative_zero_tolerances_are_valid() {
    let initial = PlainVector { data: vec![1.0] };
    let lanczos = hermitian_lanczos_lowest_eigenpair(
        |x: &PlainVector| Ok(x.clone()),
        &initial,
        &HermitianLanczosOptions {
            max_iter: 1,
            rtol: -0.0,
            atol: 0.0,
            breakdown_tol: -0.0,
            hermitian_tol: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(lanczos.eigenvalue, 1.0);
    assert_eq!(lanczos.residual_norm, 0.0);

    let expm = hermitian_krylov_expm_multiply(
        |x: &PlainVector| Ok(x.clone()),
        Complex64::new(0.5, 0.0),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 1,
            tol: -0.0,
            breakdown_tol: 0.0,
            hermitian_tol: -0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((expm.output.data[0] - 0.5_f64.exp()).abs() < 1.0e-14);
}

fn assert_non_hermitian(error: KrylovError, expected_solver: &str) {
    match error {
        KrylovError::NonHermitian { solver, source } => {
            assert_eq!(solver, expected_solver);
            assert!(matches!(
                source.downcast_ref::<HermitianEigenError>(),
                Some(HermitianEigenError::NonHermitian { .. })
            ));
        }
        other => panic!("expected NonHermitian, got {other:?}"),
    }
}

#[test]
fn both_hermitian_solvers_preserve_non_hermitian_projection_errors() {
    let initial = PlainVector {
        data: vec![1.0, 1.0],
    };
    let apply = |x: &PlainVector| -> Result<PlainVector> {
        Ok(PlainVector {
            data: vec![x.data[1], 0.0],
        })
    };
    let lanczos = hermitian_lanczos_lowest_eigenpair(
        apply,
        &initial,
        &HermitianLanczosOptions {
            max_iter: 2,
            rtol: 0.0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_non_hermitian(lanczos, LANCZOS);

    let expm = hermitian_krylov_expm_multiply(
        apply,
        Complex64::new(0.1, 0.0),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 2,
            max_time_splits: 1,
            tol: 0.0,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_non_hermitian(expm, EXPM);
}

#[test]
fn projected_backend_errors_remain_operations_with_the_original_source() {
    for solver in [LANCZOS, EXPM] {
        let backend = HermitianEigenError::Backend {
            source: Box::new(std::io::Error::other("eigensolver failed")),
        };
        let error = projected_eigen_error(solver, backend)
            .downcast::<KrylovError>()
            .unwrap();
        match error {
            KrylovError::Operation {
                solver: actual,
                source,
            } => {
                assert_eq!(actual, solver);
                assert!(matches!(
                    source.downcast_ref::<HermitianEigenError>(),
                    Some(HermitianEigenError::Backend { .. })
                ));
                assert!(source
                    .chain()
                    .any(|cause| cause.downcast_ref::<std::io::Error>().is_some()));
            }
            other => panic!("expected Operation, got {other:?}"),
        }
    }
}

#[test]
fn operator_failures_and_exhausted_expm_retries_remain_operations() {
    let initial = PlainVector {
        data: vec![1.0, 1.0],
    };
    let fail = |_: &PlainVector| -> Result<PlainVector> {
        Err(anyhow::Error::new(std::io::Error::other("operator failed")))
    };
    let errors = [
        hermitian_lanczos_lowest_eigenpair(fail, &initial, &Default::default()).unwrap_err(),
        hermitian_krylov_expm_multiply(
            fail,
            Complex64::new(0.1, 0.0),
            &initial,
            &Default::default(),
        )
        .unwrap_err(),
    ];
    for error in errors {
        match error {
            KrylovError::Operation { source, .. } => {
                assert_eq!(
                    source.downcast_ref::<std::io::Error>().unwrap().to_string(),
                    "operator failed"
                );
            }
            other => panic!("expected Operation, got {other:?}"),
        }
    }

    let error = hermitian_krylov_expm_multiply(
        |x: &PlainVector| {
            Ok(PlainVector {
                data: vec![x.data[0], 2.0 * x.data[1]],
            })
        },
        Complex64::new(0.1, 0.0),
        &initial,
        &HermitianKrylovExpmOptions {
            max_iter: 1,
            max_time_splits: 1,
            tol: 0.0,
            ..Default::default()
        },
    )
    .unwrap_err();
    match error {
        KrylovError::Operation { source, .. } => {
            assert!(source.to_string().contains("did not converge"))
        }
        other => panic!("expected Operation, got {other:?}"),
    }
}
