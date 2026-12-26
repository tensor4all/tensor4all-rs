use num_complex::Complex64;
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::*;
use crate::{src_error_estimate_general_in, CpuEngine};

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
