use super::*;
use crate::CpuEngine;
use num_complex::{Complex32, Complex64, ComplexFloat};

fn estimate(
    rank: usize,
    width: usize,
    values: &[f64],
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError> {
    let factor = Matrix::from_col_major_vec(rank, width, values.to_vec());
    src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
}

fn estimate_values<T>(values: &[T]) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let factor = Matrix::from_col_major_vec(1, 2, values.to_vec());
    src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 4)
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    let relative_error = (actual / expected - 1.0).abs();
    assert!(
        relative_error <= tolerance,
        "actual {actual:e}, expected {expected:e}, relative error {relative_error:e}"
    );
}

fn check_scale_equivariance<T>(tiny: T, one: T, large: T, tiny_scale: f64, large_scale: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let reference = estimate_values(&[one, one]).unwrap();
    let tiny = estimate_values(&[tiny, tiny]).unwrap();
    let large = estimate_values(&[large, large]).unwrap();
    assert!(tiny.error.is_finite() && tiny.norm.is_finite());
    assert_relative(tiny.norm / tiny_scale, reference.norm, 2e-6);
    assert_relative(large.norm / large_scale, reference.norm, 2e-6);
    assert_relative(large.error / large_scale, reference.error, 2e-6);
}

#[test]
fn rejects_factors_without_dropped_columns_or_finite_scale() {
    assert!(estimate(0, 2, &[]).is_err());
    assert!(estimate(2, 2, &[1.0, 0.0, 0.0, 1.0]).is_err());
    assert!(estimate(2, 1, &[1.0, 0.0]).is_err());
    assert!(estimate(1, 2, &[0.0, 0.0]).is_err());
    assert!(estimate(1, 2, &[1.0, f64::NAN]).is_err());
    assert!(estimate(1, 2, &[1.0, f64::INFINITY]).is_err());
}

#[test]
fn scales_with_the_factor_and_accepts_a_zero_column() {
    let values = [3.0, 0.0, 1.0, 0.5, 6.0, 0.0, 0.0, 0.0];
    let reference = estimate(2, 4, &values).unwrap();
    // Only column 1 has a distance, 0.5, from the span of the others.
    assert!((reference.error - 0.25).abs() < 1e-10);
    for scale in [1e-100, 1e-12, 1e12, 1e100] {
        let scaled = estimate(2, 4, &values.map(|value| scale * value)).unwrap();
        assert!((scaled.error / scale - reference.error).abs() < 1e-10);
        assert!((scaled.norm / scale - reference.norm).abs() < 1e-10);
    }
}

#[test]
fn rank_deficient_estimator_accepts_issue_tiny_scale_and_all_scalar_types() {
    let tiny = 1.0e-310_f64;
    let estimate = estimate(1, 2, &[tiny, tiny]).unwrap();
    assert!(estimate.error.is_finite());
    assert_relative(estimate.norm / tiny, 1.0, 2e-6);

    check_scale_equivariance(1.0e-310_f64, 1.0, 1.0e200, 1.0e-310, 1.0e200);
    check_scale_equivariance(1.0e-30_f32, 1.0, 1.0e20, 1.0e-30, 1.0e20);
    check_scale_equivariance(
        Complex64::new(1.0e-310, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0e200, 0.0),
        1.0e-310,
        1.0e200,
    );
    check_scale_equivariance(
        Complex32::new(1.0e-30, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0e20, 0.0),
        1.0e-30,
        1.0e20,
    );
}

#[cfg(feature = "global-defaults")]
#[test]
fn implicit_and_explicit_rank_deficient_paths_agree_on_tiny_scale() {
    let factor = Matrix::from_col_major_vec(1, 2, vec![1.0e-310_f64, 1.0e-310]);
    let explicit =
        src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 4).unwrap();
    let implicit = super::src_error_estimate_rank_deficient(&factor, 4).unwrap();
    assert_relative(explicit.norm, implicit.norm, 2e-6);
    assert!(explicit.error.is_finite() && implicit.error.is_finite());
}

fn assert_tiny_column_accepted<T>(one: T, tiny: T)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let factor = Matrix::from_col_major_vec(1, 2, vec![one, tiny]);
    let estimate = src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
        .expect("a finite tiny second column must be accepted");
    assert!(estimate.error.is_finite() && estimate.error >= 0.0);
    assert_relative(estimate.norm, 0.5_f64.sqrt(), 1e-12);
}

#[test]
fn rank_deficient_estimator_accepts_columns_of_different_scales() {
    assert_tiny_column_accepted(1.0_f32, 1.0e-26_f32);
    assert_tiny_column_accepted(1.0_f32, 1.0e-30_f32);
    assert_tiny_column_accepted(1.0_f32, 1.0e-35_f32);
    assert_tiny_column_accepted(1.0_f64, 1.0e-300_f64);
    assert_tiny_column_accepted(1.0_f64, 1.0e-310_f64);
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-26, 0.0));
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-30, 0.0));
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-35, 0.0));
    assert_tiny_column_accepted(Complex64::new(1.0, 0.0), Complex64::new(1.0e-300, 0.0));
    assert_tiny_column_accepted(Complex64::new(1.0, 0.0), Complex64::new(1.0e-310, 0.0));
}
