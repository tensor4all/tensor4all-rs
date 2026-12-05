use super::*;
use crate::contraction::ContractionMethod;
use num_complex::Complex64;
use tensor4all_core::SvdTruncationPolicy;

#[test]
fn test_default_options() {
    let opts = LinsolveOptions::default();
    assert_eq!(opts.nfullsweeps, 5);
    assert_eq!(opts.a0, AnyScalar::new_real(0.0));
    assert_eq!(opts.a1, AnyScalar::new_real(1.0));
    assert_eq!(opts.gmres_tolerance_mode, GmresToleranceMode::Relative);
    assert!(opts.convergence_tol.is_none());
    assert!(opts.residual_check.is_enabled());
    assert!(matches!(
        opts.residual_check,
        ResidualCheck::Full { ref apply } if apply.method == ContractionMethod::Naive
    ));
}

#[test]
fn test_builder_pattern() {
    let policy = SvdTruncationPolicy::new(1e-9)
        .with_squared_values()
        .with_discarded_tail_sum();
    let opts = LinsolveOptions::new(5)
        .with_max_bond_dim(100)
        .with_svd_policy(policy)
        .with_gmres_tol(1e-8)
        .with_gmres_absolute_tolerance()
        .with_coefficients(1.0, -1.0)
        .with_convergence_tol(1e-6)
        .with_residual_check(ResidualCheck::Off);

    assert_eq!(opts.nfullsweeps, 5);
    assert_eq!(opts.truncation.max_bond_dim(), Some(100));
    assert_eq!(opts.truncation.svd_policy(), Some(policy));
    assert_eq!(opts.gmres_tol, 1e-8);
    assert_eq!(opts.gmres_tolerance_mode, GmresToleranceMode::Absolute);
    assert_eq!(opts.a0, AnyScalar::new_real(1.0));
    assert_eq!(opts.a1, AnyScalar::new_real(-1.0));
    assert_eq!(opts.convergence_tol, Some(1e-6));
    assert!(!opts.residual_check.is_enabled());

    let trunc = LinsolveOptions::default().with_residual_check(ResidualCheck::full(
        ApplyOptions::zipup().with_max_bond_dim(16),
    ));
    assert!(matches!(
        trunc.residual_check,
        ResidualCheck::Full { ref apply }
            if apply.method == ContractionMethod::Zipup && apply.max_bond_dim == Some(16)
    ));
}

#[test]
fn test_complex_coefficients() {
    let opts = LinsolveOptions::default().with_coefficients(
        Complex64::new(0.5, -0.25),
        AnyScalar::new_complex(-1.0, 2.0),
    );

    assert_eq!(opts.a0, AnyScalar::new_complex(0.5, -0.25));
    assert_eq!(opts.a1, AnyScalar::new_complex(-1.0, 2.0));
}

#[test]
fn convergence_tol_must_be_finite_and_nonnegative() {
    LinsolveOptions::default()
        .validate_convergence_tol()
        .unwrap();
    LinsolveOptions::default()
        .with_convergence_tol(0.0)
        .validate_convergence_tol()
        .unwrap();
    for tol in [f64::NAN, f64::INFINITY, -1e-12] {
        let error = LinsolveOptions::default()
            .with_convergence_tol(tol)
            .validate_convergence_tol()
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("convergence_tol must be finite and nonnegative"),
            "{error}"
        );
    }
}

#[test]
fn random_probe_builder_and_validation() {
    let probe = ResidualCheck::random_probe(2, 8, 42, 1.0e-8);
    assert!(probe.is_enabled());
    assert!(probe.is_random_probe());
    assert!(!probe.is_full());
    assert!(matches!(
        probe,
        ResidualCheck::RandomProbe {
            rank: 2,
            samples: 8,
            seed: 42,
            tol,
        } if tol == 1.0e-8
    ));
    probe.validate().unwrap();

    assert_eq!(
        ResidualCheck::random_probe(0, 1, 0, 1.0e-8).validate(),
        Err(ResidualCheckError::ZeroRank)
    );
    assert_eq!(
        ResidualCheck::random_probe(1, 0, 0, 1.0e-8).validate(),
        Err(ResidualCheckError::ZeroSamples)
    );
    for tol in [f64::NAN, f64::INFINITY, -1.0] {
        match ResidualCheck::random_probe(1, 1, 0, tol).validate() {
            Err(ResidualCheckError::InvalidTol { tol: got }) => {
                assert_eq!(got.to_bits(), tol.to_bits());
            }
            other => panic!("tol {tol}: unexpected {other:?}"),
        }
    }
}
