//! SRC error estimate for a sketch with dropped columns.

use anyhow::anyhow;
use num_complex::ComplexFloat;

use super::{qr_backend_in, scalar_components, src_error_estimate_general_with};
use super::{BackendLinalgError, MatrixSolveScalar, SrcErrorEstimate};
use crate::matrix::Matrix;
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

/// A scalar multiplier that normalizes a column by `norm`, using two
/// square-root multiplications when `1 / norm` is not representable in `T`.
enum Normalizer<T> {
    Direct(T),
    Root(T),
}

impl<T> Normalizer<T>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    fn new(norm: f64, message: &'static str) -> std::result::Result<Self, BackendLinalgError> {
        let reciprocal = norm.recip();
        if let Some(unit) = reciprocal
            .is_finite()
            .then(|| <T as num_traits::NumCast>::from(reciprocal))
            .flatten()
            .filter(|unit| {
                let (real, imaginary) = scalar_components(*unit);
                real.is_finite() && imaginary.is_finite()
            })
        {
            return Ok(Self::Direct(unit));
        }
        let root = norm.sqrt().recip();
        if let Some(root_unit) = root
            .is_finite()
            .then(|| <T as num_traits::NumCast>::from(root))
            .flatten()
            .filter(|root_unit| {
                let (real, imaginary) = scalar_components(*root_unit);
                real.is_finite() && imaginary.is_finite()
            })
        {
            return Ok(Self::Root(root_unit));
        }
        Err(anyhow!(message).into())
    }

    fn scale(&self, value: T) -> T {
        match self {
            Self::Direct(unit) => value * *unit,
            Self::Root(root_unit) => value * *root_unit * *root_unit,
        }
    }
}

/// `[R; sqrt(d) diag(t)]` with every column scaled to unit norm and the
/// scaled rank threshold on its dropped row; also returns the largest entry of
/// `R`, the column weights (original column norms relative to that entry) and
/// the RMS norm of the factor.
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

    // Column norms as `(largest component, norm / largest component)`: the norm
    // itself can exceed `f64::MAX` for finite entries.
    let mut norms = Vec::with_capacity(width);
    for values in entries.chunks_exact(rank) {
        let peak = values.iter().map(size).fold(0.0, f64::max);
        let relative_sq = values
            .iter()
            .filter(|_| peak != 0.0)
            .map(|value| {
                let (real, imaginary) = scalar_components(*value);
                (real / peak).powi(2) + (imaginary / peak).powi(2)
            })
            .sum::<f64>();
        norms.push((peak, relative_sq.sqrt()));
    }
    let relative = |&(peak, ratio): &(f64, f64)| peak / scale * ratio;
    let norm = scale
        * (norms.iter().map(|norm| relative(norm).powi(2)).sum::<f64>() / width as f64).sqrt();
    let largest = norms.iter().map(relative).fold(0.0, f64::max);
    let factor = src_rank_tolerance(rows, width) * ((width - rank) as f64).sqrt();
    let threshold = <T as num_traits::NumCast>::from(factor)
        .ok_or_else(|| anyhow!("SRC rank threshold is not representable"))?;

    let total = rank
        .checked_add(width)
        .ok_or_else(|| anyhow!("SRC estimator size overflows"))?;
    let mut stacked = Matrix::try_zeros(total, width)
        .map_err(|error| anyhow!("SRC estimator allocation failed: {error}"))?;
    let mut weights = Vec::with_capacity(width);
    for (column, values) in entries.chunks_exact(rank).enumerate() {
        stacked[[rank + column, column]] = threshold;
        let (peak, ratio) = norms[column];
        if peak == 0.0 {
            // Any positive bound does for a zero column.
            weights.push(largest);
            continue;
        }
        let normalizer = Normalizer::<T>::new(peak, "SRC column norm cannot be represented")?;
        let unit = <T as num_traits::NumCast>::from(ratio.recip())
            .ok_or_else(|| anyhow!("SRC column norm cannot be represented"))?;
        for (row, &value) in values.iter().enumerate() {
            stacked[[row, column]] = normalizer.scale(value) * unit;
        }
        weights.push(relative(&norms[column]));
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
