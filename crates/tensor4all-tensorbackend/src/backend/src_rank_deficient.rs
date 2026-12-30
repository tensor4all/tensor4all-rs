//! SRC error estimate for a sketch with dropped columns.

use anyhow::anyhow;
use num_complex::ComplexFloat;

use super::{
    qr_backend_in, scalar_components, src_error_estimate_general_with, unscaled_sumsq_is_safe,
};
use super::{BackendLinalgError, MatrixSolveScalar, SrcErrorEstimate};
use crate::matrix::Matrix;
use crate::ScaledSumSquares;
use tenferro::TypedTensor;

/// Relative rank threshold of the QR of a `rows x width` SRC sketch: a remainder
/// is dropped if it is not above this factor times the norm of its column.
pub(crate) fn src_rank_tolerance(rows: usize, width: usize) -> f64 {
    32.0 * f64::EPSILON * rows.max(width) as f64
}

/// Compute the Appendix C SRC estimates from a factor with fewer rows than
/// columns, on a caller-held engine.
///
/// The factor `R` (`r x w`, `r < w`) belongs to a sketch `Y = Q R + E`, whose QR
/// dropped the remainders `e_k` of `d = w - r` columns. They are orthogonal to
/// `Q`, and `|e_k| <= t_k`, the rank threshold times the norm of column `k`. The
/// estimate is the root mean square distance of a column `y_j` from the span of
/// the others, where `x` runs over the other columns and `x_j = -1`:
///
/// ```text
/// min_x |Y x|^2 = min_x (|R x|^2 + |E x|^2) <= min_x (|R x|^2 + d sum_k t_k^2 |x_k|^2)
/// ```
///
/// by the Cauchy--Schwarz inequality for the `d` nonzero columns of `E`. The
/// right-hand side is the same distance for the full-rank matrix
/// `[R; sqrt(d) diag(t)]`. So the result is not below the estimate from the
/// complete sketch, and it is close to it unless that is as small as the
/// thresholds.
///
/// # Arguments
/// * `factor` - Right factor `R`; it need not be triangular.
/// * `rows` - Number of rows of the sketch, which enters the rank threshold.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] when `factor` has no row, does not have fewer
/// rows than columns, is zero, or has a non-finite entry, or when the backend QR
/// or solve fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{src_error_estimate_rank_deficient_in, CpuEngine, Matrix};
///
/// // Three probes of a range of dimension one: nothing is left to find.
/// let factor = Matrix::from_col_major_vec(1, 3, vec![1.0_f64, 2.0, -2.0]);
/// let mut engine = CpuEngine::serial();
/// let estimate = src_error_estimate_rank_deficient_in(&mut engine, &factor, 8)?;
/// assert!(estimate.error < 1.0e-12);
/// assert!((estimate.norm - 3.0_f64.sqrt()).abs() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn src_error_estimate_rank_deficient_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    factor: &Matrix<T>,
    rows: usize,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let (stacked, scale, weights, norm) = with_dropped_rows(factor, rows)?;
    let shape = vec![stacked.nrows(), stacked.ncols()];
    let stacked = T::into_tensor(shape, stacked.into_col_major_vec())
        .map_err(|error| anyhow!("SRC estimator QR input failed: {error}"))?;
    let (_, square) = qr_backend_in::<T>(session, stacked)?;
    estimate_square(square, scale, &weights, norm, |a, b| {
        T::solve_matrix_in_impl(session, a, b).map_err(BackendLinalgError::from)
    })
}

/// `[R; sqrt(d) diag(t)]` with every column scaled to unit norm, divided by the
/// largest entry of `R`; also returns that entry, the column weights and the
/// RMS norm of the factor.
fn with_dropped_rows<T>(
    factor: &Matrix<T>,
    rows: usize,
) -> std::result::Result<(Matrix<T>, f64, Vec<f64>, f64), BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let (rank, width) = (factor.nrows(), factor.ncols());
    if rank == 0 || rank >= width {
        return Err(anyhow!(
            "rank-deficient SRC estimator requires 0 < rows < columns, got {rank}x{width}"
        )
        .into());
    }
    let entries = factor.as_col_major_slice();
    let size = |value: &T| {
        let (real, imaginary) = scalar_components(*value);
        real.abs().max(imaginary.abs())
    };
    if entries.iter().any(|value| {
        let (real, imaginary) = scalar_components(*value);
        !real.is_finite() || !imaginary.is_finite()
    }) {
        return Err(anyhow!("SRC estimator requires finite entries in its factor").into());
    }
    let scale = entries.iter().map(size).fold(0.0, f64::max);
    if scale == 0.0 {
        return Err(anyhow!("SRC estimator requires a nonzero factor").into());
    }
    // Keep the existing single multiply for ordinary scales. When its
    // reciprocal is outside the scalar range, two square-root factors normalize
    // without forming `1 / scale`.
    let reciprocal = scale.recip();
    let unit = reciprocal
        .is_finite()
        .then(|| <T as num_traits::NumCast>::from(reciprocal))
        .flatten()
        .filter(|unit| {
            let (real, imaginary) = scalar_components(*unit);
            real.is_finite() && imaginary.is_finite()
        });
    let root_unit = if unit.is_none() {
        let root = scale.sqrt().recip();
        <T as num_traits::NumCast>::from(root)
            .filter(|_| root.is_finite())
            .filter(|root_unit| {
                let (real, imaginary) = scalar_components(*root_unit);
                real.is_finite() && imaginary.is_finite()
            })
    } else {
        None
    };
    if unit.is_none() && root_unit.is_none() {
        return Err(anyhow!("SRC estimator scale cannot be represented").into());
    }

    let total = rank
        .checked_add(width)
        .ok_or_else(|| anyhow!("SRC estimator size overflows"))?;
    let mut stacked = Matrix::try_zeros(total, width)
        .map_err(|error| anyhow!("SRC estimator allocation failed: {error}"))?;
    let mut norms = Vec::with_capacity(width);
    for (column, values) in entries.chunks_exact(rank).enumerate() {
        let mut norm_sq = 0.0;
        for (row, &value) in values.iter().enumerate() {
            let normalized = if let Some(unit) = unit {
                value * unit
            } else if let Some(root_unit) = root_unit {
                value * root_unit * root_unit
            } else {
                return Err(anyhow!("SRC estimator scale cannot be represented").into());
            };
            stacked[[row, column]] = normalized;
            norm_sq += normalized.matrix_abs_sq();
        }
        let norm = if unscaled_sumsq_is_safe(norm_sq, rank) {
            norm_sq.sqrt()
        } else {
            let mut norm_squares = ScaledSumSquares::default();
            for row in 0..rank {
                let (real, imaginary) = scalar_components(stacked[[row, column]]);
                norm_squares.add_components(real, imaginary);
            }
            norm_squares.norm()
        };
        norms.push(norm);
    }
    let norm = scale * (norms.iter().map(|norm| norm * norm).sum::<f64>() / width as f64).sqrt();
    let largest = norms.iter().copied().fold(0.0, f64::max);
    let factor = src_rank_tolerance(rows, width) * ((width - rank) as f64).sqrt();
    let threshold = <T as num_traits::NumCast>::from(factor)
        .ok_or_else(|| anyhow!("SRC rank threshold is not representable"))?;
    let mut weights = Vec::with_capacity(width);
    for (column, norm) in norms.into_iter().enumerate() {
        // Any positive bound does for a zero column.
        let norm = if norm == 0.0 { largest } else { norm };
        let reciprocal = norm.recip();
        let unit = reciprocal
            .is_finite()
            .then(|| <T as num_traits::NumCast>::from(reciprocal))
            .flatten()
            .filter(|unit| {
                let (real, imaginary) = scalar_components(*unit);
                real.is_finite() && imaginary.is_finite()
            });
        let root_unit = if unit.is_none() {
            let root = norm.sqrt().recip();
            <T as num_traits::NumCast>::from(root)
                .filter(|_| root.is_finite())
                .filter(|root_unit| {
                    let (real, imaginary) = scalar_components(*root_unit);
                    real.is_finite() && imaginary.is_finite()
                })
        } else {
            None
        };
        if unit.is_none() && root_unit.is_none() {
            return Err(anyhow!("SRC column norm cannot be represented").into());
        }
        for row in 0..rank {
            let value = stacked[[row, column]];
            stacked[[row, column]] = if let Some(unit) = unit {
                value * unit
            } else if let Some(root_unit) = root_unit {
                value * root_unit * root_unit
            } else {
                return Err(anyhow!("SRC column norm cannot be represented").into());
            };
        }
        stacked[[rank + column, column]] = threshold;
        weights.push(norm);
    }
    Ok((stacked, scale, weights, norm))
}

/// The estimate from the square QR factor of [`with_dropped_rows`].
fn estimate_square<T>(
    square: TypedTensor<T>,
    scale: f64,
    weights: &[f64],
    norm: f64,
    solve: impl FnOnce(&Matrix<T>, &Matrix<T>) -> std::result::Result<Matrix<T>, BackendLinalgError>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let square = Matrix::try_from_typed_tensor(square)
        .map_err(|error| anyhow!("SRC estimator QR conversion failed: {error}"))?;
    let (estimate, _) = src_error_estimate_general_with(&square, Some(weights), solve)?;
    Ok(SrcErrorEstimate {
        error: scale * estimate.error,
        norm,
    })
}

/// [`src_error_estimate_rank_deficient_in`] on the process-global CPU context.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions, or when the global
/// context is not available.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{src_error_estimate_rank_deficient, Matrix};
///
/// let factor = Matrix::from_col_major_vec(1, 2, vec![3.0_f64, 3.0]);
/// let estimate = src_error_estimate_rank_deficient(&factor, 4)?;
/// assert!(estimate.error < 1.0e-12);
/// assert!((estimate.norm - 3.0).abs() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "global-defaults")]
pub fn src_error_estimate_rank_deficient<T>(
    factor: &Matrix<T>,
    rows: usize,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let (stacked, scale, weights, norm) = with_dropped_rows(factor, rows)?;
    let (_, square) = super::qr_backend(stacked.into_typed_tensor())?;
    estimate_square(square, scale, &weights, norm, |a, b| {
        super::solve_matrix(a, b)
    })
}

#[cfg(test)]
mod tests;
