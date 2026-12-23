use super::*;

fn resolved(limit: f64, image_norm: f64, given: bool) -> ResolvedSrcCheck {
    ResolvedSrcCheck {
        limit,
        image_norm,
        given,
    }
}

fn class(result: Result<()>) -> TreeTNOperationError {
    TreeTNOperationError::from(result.unwrap_err())
}

#[test]
fn the_error_is_the_square_root_of_the_lost_norm() {
    // ||AX|| = 5 and ||Y|| = 4 leave ||AX - Y|| = 3.
    resolved(0.601, 5.0, true).verify_norm(4.0).unwrap();
    let error = class(resolved(0.599, 5.0, true).verify_norm(4.0));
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
        .verify_norm(1.0 + 4.0 * f64::EPSILON)
        .unwrap();
    resolved(1.0e-6, 0.0, true).verify_norm(0.0).unwrap();
}

#[test]
fn an_image_norm_below_the_result_norm_is_not_accepted() {
    for image_norm in [0.0, 0.9] {
        assert!(matches!(
            class(resolved(1.0e-2, image_norm, true).verify_norm(1.0)),
            TreeTNOperationError::InvalidConfiguration { .. }
        ));
        // A computed norm is not the caller's mistake.
        assert!(matches!(
            class(resolved(1.0e-2, image_norm, false).verify_norm(1.0)),
            TreeTNOperationError::Operation { .. }
        ));
    }
}

#[test]
fn a_result_norm_that_is_not_finite_is_an_error() {
    for norm in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            class(resolved(0.5, 1.0, true).verify_norm(norm)),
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
