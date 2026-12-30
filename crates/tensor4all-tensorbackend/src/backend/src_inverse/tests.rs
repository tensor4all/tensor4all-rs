use num_complex::{Complex32, Complex64, ComplexFloat};
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::*;
use crate::{src_error_estimate_general_in, CpuEngine};

fn diagonal<T: MatrixScalar>(left: T, right: T) -> Matrix<T> {
    Matrix::from_col_major_vec(2, 2, vec![left, T::zero(), T::zero(), right])
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    let relative_error = (actual / expected - 1.0).abs();
    assert!(
        relative_error <= tolerance,
        "actual {actual:e}, expected {expected:e}, relative error {relative_error:e}"
    );
}

fn assert_diagonal_estimate<T>(value: T, expected: f64, tolerance: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let factor = diagonal(value, value);
    let estimate = src_error_estimate_general_in(&mut CpuEngine::serial(), &factor).unwrap();
    assert_relative(estimate.error, expected, tolerance);
    assert_relative(estimate.norm, expected, tolerance);
}

fn assert_old_diagonal_rounding<T>(left: T, right: T, tolerance: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let left_sq = left.matrix_abs_sq();
    let right_sq = right.matrix_abs_sq();
    let expected_norm = ((left_sq + right_sq) / 2.0).sqrt();
    let estimate =
        src_error_estimate_general_in(&mut CpuEngine::serial(), &diagonal(left, right)).unwrap();
    // For a diagonal factor the inverse-adjoint column norms are 1/|a| and
    // 1/|b|, so the estimator's reciprocal RMS returns the factor RMS again.
    assert_relative(estimate.error, expected_norm, tolerance);
    assert_relative(estimate.norm, expected_norm, tolerance);
}

fn check_general_scale_equivariance<T>(tiny: T, one: T, large: T, tiny_scale: f64, large_scale: f64)
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let estimate = |value| {
        src_error_estimate_general_in(&mut CpuEngine::serial(), &diagonal(value, value)).unwrap()
    };
    let reference = estimate(one);
    let tiny = estimate(tiny);
    let large = estimate(large);
    for (actual, scale) in [(tiny, tiny_scale), (large, large_scale)] {
        assert_relative(actual.error / scale, reference.error, 2e-6);
        assert_relative(actual.norm / scale, reference.norm, 2e-6);
    }
}

#[test]
fn general_estimator_accepts_issue_scale_reproductions_in_all_scalar_families() {
    assert_diagonal_estimate(1.0e154_f64, 1.0e154, 2e-12);
    assert_diagonal_estimate(1.0e20_f32, 1.0e20, 2e-6);
    assert_diagonal_estimate(1.0e-30_f32, 1.0e-30, 2e-6);
    assert_diagonal_estimate(Complex64::new(0.6e154, 0.8e154), 1.0e154, 2e-12);
    assert_diagonal_estimate(Complex32::new(0.6e20, 0.8e20), 1.0e20, 2e-6);
    assert_diagonal_estimate(Complex32::new(0.6e-30, 0.8e-30), 1.0e-30, 2e-6);
}

#[test]
fn general_estimator_keeps_normal_input_rounding_for_real_and_complex_types() {
    assert_old_diagonal_rounding(3.0_f64, 4.0_f64, 2e-14);
    assert_old_diagonal_rounding(3.0_f32, 4.0_f32, 2e-6);
    assert_old_diagonal_rounding(Complex64::new(3.0, 4.0), Complex64::new(5.0, 12.0), 2e-14);
    assert_old_diagonal_rounding(Complex32::new(3.0, 4.0), Complex32::new(5.0, 12.0), 2e-6);
}

#[test]
fn general_estimator_is_scale_equivariant_for_real_and_complex_types() {
    check_general_scale_equivariance(1e-300_f64, 1.0, 1e300, 1e-300, 1e300);
    check_general_scale_equivariance(1e-30_f32, 1.0, 1e20, 1e-30, 1e20);
    check_general_scale_equivariance(
        Complex64::new(0.6e-300, 0.8e-300),
        Complex64::new(0.6, 0.8),
        Complex64::new(0.6e300, 0.8e300),
        1e-300,
        1e300,
    );
    check_general_scale_equivariance(
        Complex32::new(0.6e-30, 0.8e-30),
        Complex32::new(0.6, 0.8),
        Complex32::new(0.6e20, 0.8e20),
        1e-30,
        1e20,
    );
}

#[test]
fn general_estimator_rejects_nonfinite_zero_and_singular_factors() {
    let mut engine = CpuEngine::serial();
    for factor in [
        diagonal(f64::NAN, 1.0),
        diagonal(f64::INFINITY, 1.0),
        diagonal(0.0, 0.0),
        diagonal(1.0, 0.0),
    ] {
        assert!(src_error_estimate_general_in(&mut engine, &factor).is_err());
    }
    let complex_nan = diagonal(Complex64::new(1.0, f64::NAN), Complex64::new(1.0, 0.0));
    assert!(src_error_estimate_general_in(&mut engine, &complex_nan).is_err());
}

#[cfg(feature = "global-defaults")]
#[test]
fn triangular_estimator_accepts_extreme_and_tiny_nonzero_diagonals() {
    let huge = diagonal(1.0e154_f64, 1.0e154);
    let tiny = diagonal(1.0e-200_f64, 1.0e-200);
    for (factor, expected) in [(huge, 1.0e154), (tiny, 1.0e-200)] {
        let estimate = crate::src_error_estimate(&factor).unwrap();
        assert_relative(estimate.error, expected, 3e-12);
        assert_relative(estimate.norm, expected, 3e-12);
    }

    // Squaring this lower-triangular value underflows, but the entry itself is
    // nonzero and must still be rejected by the triangular path.
    let mut lower = diagonal(1.0_f64, 1.0);
    lower[[1, 0]] = f64::from_bits(1);
    assert!(crate::src_error_estimate(&lower).is_err());
}

#[cfg(feature = "global-defaults")]
#[test]
fn implicit_and_explicit_general_paths_agree_at_extreme_scales() {
    fn agrees<T>(factor: Matrix<T>)
    where
        T: MatrixSolveScalar + ComplexFloat,
    {
        let explicit = src_error_estimate_general_in(&mut CpuEngine::serial(), &factor).unwrap();
        let implicit = crate::src_error_estimate_general(&factor).unwrap();
        assert_relative(explicit.error, implicit.error, 2e-6);
        assert_relative(explicit.norm, implicit.norm, 2e-6);
    }

    agrees(diagonal(1e154_f64, 1e154));
    agrees(diagonal(1e20_f32, 1e20));
    agrees(diagonal(1e-30_f32, 1e-30));
    agrees(diagonal(
        Complex64::new(0.6e154, 0.8e154),
        Complex64::new(0.6e154, 0.8e154),
    ));
    agrees(diagonal(
        Complex32::new(0.6e-30, 0.8e-30),
        Complex32::new(0.6e-30, 0.8e-30),
    ));
}

/// The columns of a random block upper-triangular factor whose block `k` has the
/// size `scales[k]`. The diagonal blocks are full, as after a pivoted QR.
fn factor<T>(blocks: &[(usize, f64)], value: impl Fn(f64, f64) -> T) -> Matrix<T>
where
    T: MatrixScalar,
{
    let mut rng = StdRng::seed_from_u64(1918);
    let size = blocks.iter().map(|block| block.0).sum();
    let mut matrix = Matrix::zeros(size, size);
    let mut start = 0;
    for &(width, scale) in blocks {
        for column in start..start + width {
            for row in 0..start + width {
                let size = if row < start { 1.0 } else { scale };
                let [re, im] = [(); 2].map(|()| size * rng.random_range(-1.0..1.0));
                matrix[[row, column]] = value(re, im);
            }
            if scale != 0.0 {
                // Keep the diagonal block well conditioned.
                matrix[[column, column]] = value(3.0 * scale * width as f64, 0.0);
            }
        }
        start += width;
    }
    matrix
}

fn leading<T: MatrixScalar>(matrix: &Matrix<T>, size: usize) -> Matrix<T> {
    let mut block = Matrix::zeros(size, size);
    for column in 0..size {
        for row in 0..size {
            block[[row, column]] = matrix[[row, column]];
        }
    }
    block
}

fn updates_equal_the_whole_solve<T>(value: impl Fn(f64, f64) -> T)
where
    T: MatrixSolveScalar + BlasMul + ComplexFloat,
{
    let blocks = [(3, 1.0), (1, 1e-3), (5, 1e-5), (4, 1e-6)];
    let whole = factor(&blocks, value);
    let mut engine = CpuEngine::serial();
    let (mut size, mut inverse) = (0, None);
    for (width, _) in blocks {
        size += width;
        let current = leading(&whole, size);
        if let Some(previous) = &inverse {
            let updated = updated_inverse_adjoint(&mut engine, &current, previous).unwrap();
            assert!(inverse_adjoint_is_accurate(&current, &updated));
        }
        let (estimate, next) =
            src_error_estimate_updated_in(&mut engine, &current, inverse.as_ref()).unwrap();
        let expected = src_error_estimate_general_in(&mut engine, &current).unwrap();
        assert!((estimate.error / expected.error - 1.0).abs() < 1e-10);
        assert_eq!(estimate.norm, expected.norm);
        inverse = Some(next);
    }
    // Without new columns the stored inverse serves again.
    let expected = src_error_estimate_general_in(&mut engine, &whole).unwrap();
    let (again, _) = src_error_estimate_updated_in(&mut engine, &whole, inverse.as_ref()).unwrap();
    assert!((again.error / expected.error - 1.0).abs() < 1e-10);
}

#[test]
fn updates_equal_the_whole_solve_for_both_scalars() {
    updates_equal_the_whole_solve(|re, _| re);
    updates_equal_the_whole_solve(Complex64::new);
}

/// A stored inverse that does not fit gives the estimate of the whole solve.
#[test]
fn unusable_inverses_fall_back_to_the_whole_solve() {
    let whole = factor(&[(3, 1.0), (2, 1.0)], |re, _| re);
    let mut engine = CpuEngine::serial();
    let expected = src_error_estimate_general_in(&mut engine, &whole).unwrap();
    let (_, inverse) =
        src_error_estimate_updated_in(&mut engine, &leading(&whole, 3), None).unwrap();

    let mut foreign = inverse.clone();
    foreign[[0, 0]] *= 1.0 + 1e-6;
    let mut infinite = inverse.clone();
    infinite[[0, 0]] = f64::NAN;
    for unusable in [
        foreign,
        infinite,
        Matrix::zeros(3, 3),
        Matrix::zeros(0, 0),
        Matrix::zeros(3, 2),
        Matrix::zeros(6, 6),
    ] {
        let (estimate, _) =
            src_error_estimate_updated_in(&mut engine, &whole, Some(&unusable)).unwrap();
        assert_eq!(estimate, expected);
    }

    // The leading columns gained an entry below the leading block.
    let mut coupled = whole.clone();
    coupled[[4, 0]] = 0.5;
    assert!(updated_inverse_adjoint(&mut engine, &coupled, &inverse).is_none());
    let expected = src_error_estimate_general_in(&mut engine, &coupled).unwrap();
    let (estimate, _) =
        src_error_estimate_updated_in(&mut engine, &coupled, Some(&inverse)).unwrap();
    assert_eq!(estimate, expected);
}

#[test]
fn invalid_factors_are_refused_with_a_stored_inverse() {
    let singular = factor(&[(3, 1.0), (2, 0.0)], |re, _| re);
    let mut engine = CpuEngine::serial();
    let (_, inverse) =
        src_error_estimate_updated_in(&mut engine, &leading(&singular, 3), None).unwrap();
    let mut infinite = factor(&[(3, 1.0), (2, 1.0)], |re, _| re);
    infinite[[0, 4]] = f64::INFINITY;
    for refused in [singular, infinite, Matrix::zeros(3, 5), Matrix::zeros(0, 0)] {
        assert!(src_error_estimate_updated_in(&mut engine, &refused, Some(&inverse)).is_err());
    }
}
