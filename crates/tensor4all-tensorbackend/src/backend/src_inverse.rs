//! Updating the inverse adjoint of a growing SRC factor.

use num_complex::ComplexFloat;

use super::{src_error_estimate_from_inverse_adjoint, src_error_estimate_general_with};
use super::{BackendLinalgError, MatrixSolveScalar, SrcErrorEstimate};
use crate::matrix::{mat_mul_in, BlasMul, Matrix, MatrixScalar};

/// Largest entry of `R^H G 1 - 1` for which an updated `G` is used.
const INVERSE_TOLERANCE: f64 = 1.0e-8;

/// SRC error estimate of a factor that grew since the last estimate.
///
/// The estimator needs `G = R^{-H}`. Adaptive SRC only appends to `R`:
/// `[R, C; 0, D]`. `inverse_adjoint` is the `G` that this function returned for
/// the leading block `R`. Then only the rows of the new columns are computed, in
/// `O(r^2 b)` operations for rank `r` and `b` new columns instead of `O(r^3)`.
///
/// The result is the one of [`src_error_estimate_general_in`]. `G` is computed
/// from all of `factor`, as there, if `inverse_adjoint` is `None` or does not
/// belong to a leading block of `factor`, if `D` is singular, or if the updated
/// `G` is not accurate, which an `O(r^2)` check decides.
///
/// Returns the estimate and the `G` of `factor` for the next call.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] when `factor` is empty, non-square, singular,
/// contains non-finite values, or when the solve on `session` fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     src_error_estimate_general_in, src_error_estimate_updated_in, CpuEngine, Matrix,
/// };
///
/// let mut engine = CpuEngine::serial();
/// let first = Matrix::from_col_major_vec(1, 1, vec![2.0_f64]);
/// let (_, inverse) = src_error_estimate_updated_in(&mut engine, &first, None)?;
/// let grown = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 0.0, 1.0, 4.0]);
/// let (estimate, inverse) =
///     src_error_estimate_updated_in(&mut engine, &grown, Some(&inverse))?;
/// assert_eq!(inverse.as_col_major_slice(), &[0.5, -0.125, 0.0, 0.25]);
/// let whole = src_error_estimate_general_in(&mut engine, &grown)?;
/// assert!((estimate.error - whole.error).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// [`src_error_estimate_general_in`]: crate::src_error_estimate_general_in
pub fn src_error_estimate_updated_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    factor: &Matrix<T>,
    inverse_adjoint: Option<&Matrix<T>>,
) -> std::result::Result<(SrcErrorEstimate, Matrix<T>), BackendLinalgError>
where
    T: MatrixSolveScalar + BlasMul + ComplexFloat,
{
    let updated = inverse_adjoint
        .and_then(|previous| updated_inverse_adjoint(session, factor, previous))
        .filter(|updated| inverse_adjoint_is_accurate(factor, updated))
        .and_then(|updated| {
            let estimate = src_error_estimate_from_inverse_adjoint(factor, &updated).ok()?;
            Some((estimate, updated))
        });
    if let Some(updated) = updated {
        return Ok(updated);
    }
    src_error_estimate_general_with(factor, None, |a, b| {
        T::solve_matrix_in_impl(session, a, b).map_err(BackendLinalgError::from)
    })
}

/// `[G, 0; -D^{-H} C^H G, D^{-H}]` for `factor = [R, C; 0, D]` and the inverse
/// adjoint `G` of `R`, or `None` if the factor has another form or `D` cannot be
/// inverted.
fn updated_inverse_adjoint<T>(
    session: &mut dyn tenferro_tensor::Engine,
    factor: &Matrix<T>,
    previous: &Matrix<T>,
) -> Option<Matrix<T>>
where
    T: MatrixSolveScalar + BlasMul + ComplexFloat,
{
    let (size, old) = (factor.nrows(), previous.nrows());
    if factor.ncols() != size || previous.ncols() != old || old == 0 || old > size {
        return None;
    }
    if old == size {
        return Some(previous.clone());
    }
    let zero = <T as num_traits::Zero>::zero();
    if (0..old).any(|column| (old..size).any(|row| factor[[row, column]] != zero)) {
        return None;
    }
    let new = size - old;
    let mut coupling = Matrix::zeros(new, old);
    let mut diagonal = Matrix::zeros(new, new);
    for column in 0..new {
        for row in 0..old {
            coupling[[column, row]] = -factor[[row, old + column]].conj();
        }
        for row in 0..new {
            diagonal[[column, row]] = factor[[old + row, old + column]].conj();
        }
    }
    let product = mat_mul_in(session, &coupling, previous).ok()?;
    let mut right = Matrix::zeros(new, size);
    for row in 0..new {
        for column in 0..old {
            right[[row, column]] = product[[row, column]];
        }
        right[[row, old + row]] = <T as num_traits::One>::one();
    }
    let rows = T::solve_matrix_in_impl(session, &diagonal, &right).ok()?;
    let mut updated = Matrix::zeros(size, size);
    for column in 0..size {
        if column < old {
            for row in 0..old {
                updated[[row, column]] = previous[[row, column]];
            }
        }
        for row in 0..new {
            updated[[old + row, column]] = rows[[row, column]];
        }
    }
    Some(updated)
}

/// Whether `R^H G 1 = 1` holds to [`INVERSE_TOLERANCE`]. Rounding errors of the
/// updates add up in `G` if the factor is badly conditioned.
pub(crate) fn inverse_adjoint_is_accurate<T>(
    factor: &Matrix<T>,
    inverse_adjoint: &Matrix<T>,
) -> bool
where
    T: MatrixScalar + ComplexFloat,
{
    let size = factor.nrows();
    let zero = <T as num_traits::Zero>::zero();
    let mut sums = vec![zero; size];
    for column in inverse_adjoint
        .as_col_major_slice()
        .chunks_exact(size.max(1))
    {
        for (sum, &value) in sums.iter_mut().zip(column) {
            *sum = *sum + value;
        }
    }
    factor
        .as_col_major_slice()
        .chunks_exact(size.max(1))
        .all(|column| {
            let product = column
                .iter()
                .zip(&sums)
                .fold(zero, |sum, (&value, &other)| sum + value.conj() * other);
            // False for NaN too.
            (product - <T as num_traits::One>::one()).matrix_abs_sq() <= INVERSE_TOLERANCE.powi(2)
        })
}

#[cfg(test)]
mod tests;
