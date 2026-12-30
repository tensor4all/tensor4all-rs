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

/// Closed form of the rank-one estimator, returned as `(error, norm)`.
fn rank_one_closed_form<T>(values: &[T], rows: usize) -> (f64, f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let width = values.len();
    let factor = src_rank_tolerance(rows, width) * ((width - 1) as f64).sqrt();
    let norms: Vec<f64> = values
        .iter()
        .map(|value| {
            let (real, imaginary) = scalar_components(*value);
            real.hypot(imaginary)
        })
        .collect();
    let largest = norms.iter().copied().fold(0.0, f64::max);
    let unit_norms: Vec<f64> = norms.iter().map(|norm| norm / largest).collect();
    let effective: Vec<f64> = unit_norms
        .iter()
        .map(|&norm| if norm == 0.0 { 1.0 } else { norm })
        .collect();
    let nonzero = unit_norms.iter().filter(|&&norm| norm != 0.0).count();
    let mut distance_sq_sum = 0.0;
    for j in 0..width {
        let others = nonzero - usize::from(unit_norms[j] != 0.0);
        let denominator = 1.0 + others as f64 / (factor * factor);
        let threshold_sq = (factor * effective[j]).powi(2);
        let column_sq = unit_norms[j] * unit_norms[j];
        distance_sq_sum += threshold_sq + column_sq / denominator;
    }
    let norm_sq_sum: f64 = unit_norms.iter().map(|norm| norm * norm).sum();
    (
        largest * (distance_sq_sum / width as f64).sqrt(),
        largest * (norm_sq_sum / width as f64).sqrt(),
    )
}

fn assert_rank_one_closed_form<T>(values: &[T], rows: usize, tolerance: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let factor = Matrix::from_col_major_vec(1, values.len(), values.to_vec());
    let label = format!(
        "{} {:?}",
        std::any::type_name::<T>(),
        values
            .iter()
            .map(|value| {
                let (real, imaginary) = scalar_components(*value);
                (real, imaginary)
            })
            .collect::<Vec<_>>()
    );
    let estimate = src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, rows)
        .unwrap_or_else(|error| panic!("{label}: {error:?}"));
    let (expected_error, expected_norm) = rank_one_closed_form(values, rows);
    assert_relative(estimate.error, expected_error, tolerance);
    assert_relative(estimate.norm, expected_norm, tolerance);
}

fn assert_tiny_column_accepted<T>(one: T, tiny: T, tolerance: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    assert_rank_one_closed_form(&[one, tiny], 8, tolerance);
}

#[test]
fn rank_deficient_estimator_accepts_columns_of_different_scales() {
    assert_tiny_column_accepted(1.0_f32, 1.0e-26_f32, 1e-2);
    assert_tiny_column_accepted(1.0_f32, 1.0e-30_f32, 1e-2);
    assert_tiny_column_accepted(1.0_f32, 1.0e-35_f32, 1e-2);
    assert_tiny_column_accepted(1.0_f64, 1.0e-300_f64, 1e-9);
    assert_tiny_column_accepted(1.0_f64, 1.0e-310_f64, 1e-9);
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-26, 0.0), 1e-2);
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-30, 0.0), 1e-2);
    assert_tiny_column_accepted(Complex32::new(1.0, 0.0), Complex32::new(1.0e-35, 0.0), 1e-2);
    assert_tiny_column_accepted(
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0e-300, 0.0),
        1e-9,
    );
    assert_tiny_column_accepted(
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0e-310, 0.0),
        1e-9,
    );
}

#[test]
fn rank_deficient_estimator_handles_wide_graded_columns() {
    assert_rank_one_closed_form(&[1.0e-44_f32, 1.0e-29, 1.0], 8, 1e-2);
    assert_rank_one_closed_form(&[1.0e-35_f32, 1.0e-3, 1.0], 8, 1e-2);
    assert_rank_one_closed_form(&[4.45e-285_f64, 7.5e-141, 1.7e-283, 2.8e-34, 1.0], 8, 1e-9);
    assert_rank_one_closed_form(
        &[
            Complex32::new(1.0e-44, 0.0),
            Complex32::new(1.0e-29, 0.0),
            Complex32::new(1.0, 0.0),
        ],
        8,
        1e-2,
    );
    assert_rank_one_closed_form(
        &[
            Complex32::new(1.0e-35, 0.0),
            Complex32::new(1.0e-3, 0.0),
            Complex32::new(1.0, 0.0),
        ],
        8,
        1e-2,
    );
    assert_rank_one_closed_form(
        &[
            Complex64::new(4.45e-285, 0.0),
            Complex64::new(7.5e-141, 0.0),
            Complex64::new(1.7e-283, 0.0),
            Complex64::new(2.8e-34, 0.0),
            Complex64::new(1.0, 0.0),
        ],
        8,
        1e-9,
    );
    assert_rank_one_closed_form(
        &[
            1.0e-300_f64,
            1.0e-250,
            1.0e-200,
            1.0e-150,
            1.0e-100,
            1.0e-50,
            1.0,
        ],
        8,
        1e-9,
    );
}

#[test]
fn rank_deficient_estimator_accepts_multi_row_graded_f32_columns() {
    let factor = Matrix::from_col_major_vec(
        2,
        5,
        vec![
            1.0e-35_f32,
            0.0, // column 0
            0.0,
            1.0, // column 1
            1.0,
            1.0, // column 2
            1.0e-3,
            1.0e-30, // column 3
            1.0e-20,
            1.0e-20, // column 4
        ],
    );
    let estimate = src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
        .expect("a finite graded multi-row factor must be accepted");
    assert_relative(estimate.error, 1.0191133656509488e-13, 1e-7);
    assert_relative(estimate.norm, 0.7745967983409175, 1e-9);
}

#[test]
fn rank_deficient_estimator_keeps_tiny_column_in_multi_row_factor() {
    let f32_factor =
        Matrix::from_col_major_vec(2, 3, vec![1.0e10_f32, 0.0, 1.0e10, 1.0e10, 0.0, 1.0e-37]);
    let f32_estimate =
        src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &f32_factor, 8).unwrap();
    let f64_factor =
        Matrix::from_col_major_vec(2, 3, vec![1.0e10_f64, 0.0, 1.0e10, 1.0e10, 0.0, 1.0e-37]);
    let f64_estimate =
        src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &f64_factor, 8).unwrap();
    assert_relative(f32_estimate.error, f64_estimate.error, 1e-5);
    assert_relative(f32_estimate.norm, f64_estimate.norm, 1e-5);

    let extreme_factor =
        Matrix::from_col_major_vec(2, 3, vec![1.0e300_f64, 0.0, 1.0e300, 1.0e300, 0.0, 1.0e-30]);
    let extreme =
        src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &extreme_factor, 8).unwrap();
    assert_relative(extreme.error, f64_estimate.error * 1.0e290, 1e-9);
    assert_relative(extreme.norm, f64_estimate.norm * 1.0e290, 1e-9);
}

#[test]
fn rank_deficient_estimator_accepts_column_norm_above_f64_max() {
    let factor =
        Matrix::from_col_major_vec(2, 3, vec![1.7e308_f64, 1.7e308, 0.0, 1.0e300, 1.0e300, 0.0]);
    let estimate = src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
        .expect("a finite column whose 2-norm exceeds f64::MAX must be accepted");
    assert_relative(estimate.error, 1.1158311481521694e295, 1e-12);
    assert_relative(estimate.norm, 1.3880441875771346e308, 1e-12);
}

#[test]
fn rank_deficient_estimator_accepts_complex_column_norm_above_f64_max() {
    let factor = Matrix::from_col_major_vec(
        1,
        2,
        vec![
            Complex64::new(1.5e308, 1.5e308),
            Complex64::new(1.0e308, 0.0),
        ],
    );
    let estimate = src_error_estimate_rank_deficient_in(&mut CpuEngine::serial(), &factor, 8)
        .expect("a finite complex column whose 2-norm exceeds f64::MAX must be accepted");
    assert_relative(estimate.error, 1.3330963383348917e295, 1e-12);
    assert_relative(estimate.norm, 1.6583123951777001e308, 1e-12);
}
