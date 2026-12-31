//! Backend-native incremental QR factorization for column-major dense matrices.
//!
//! The block update is independently derived from Appendix C.3 of
//! Camaño--Epperly--Tropp,
//! [arXiv:2504.06475](https://arxiv.org/abs/2504.06475). For an existing
//! factorization `Y = Q R` and appended columns `Y'`, it projects `Y'` out of
//! `Q`, factorizes the residual with the backend QR, and projects the new basis
//! vectors once more. The second pass comes after the factorization, because
//! normalizing a small residual column amplifies its rounding error in the range
//! of `Q` (#1968). Only if that error was not small are they factorized again. No scalar reflector kernels are needed.

use anyhow::anyhow;
use num_complex::{Complex64, ComplexFloat};
use num_traits::{Float, Zero};

use crate::backend::{
    inverse_adjoint_is_accurate, qr_backend, src_error_estimate,
    src_error_estimate_from_inverse_adjoint, src_error_estimate_rank_deficient,
    src_inverse_adjoint, src_rank_tolerance, BackendLinalgError, BackendLinalgScalar,
    MatrixSolveScalar, MatrixTriangularSolveScalar,
};
use crate::matrix::{mat_mul, mat_mul_strided_rhs_in, Matrix, MatrixScalar};

mod workspace;
use workspace::GrowthMatrix;

/// Scalar operations required by [`IncrementalQr`].
///
/// The implementation is provided for the two scalar types supported by the
/// backend, `f64` and `Complex64`. The conjugation hook keeps the update
/// correct for complex matrices while using the same column-major algorithm
/// for real matrices.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::IncrementalQrScalar;
/// assert_eq!(<f64 as IncrementalQrScalar>::conjugate(2.0), 2.0);
/// ```
pub trait IncrementalQrScalar:
    BackendLinalgScalar + MatrixScalar + MatrixSolveScalar + MatrixTriangularSolveScalar + ComplexFloat
{
    /// Return the Hermitian conjugate of one scalar.
    fn conjugate(self) -> Self;

    /// Convert a non-negative real norm into this scalar type.
    fn from_real(value: f64) -> Self;
}

impl IncrementalQrScalar for f64 {
    fn conjugate(self) -> Self {
        self
    }

    fn from_real(value: f64) -> Self {
        value
    }
}

impl IncrementalQrScalar for Complex64 {
    fn conjugate(self) -> Self {
        self.conj()
    }

    fn from_real(value: f64) -> Self {
        Self::new(value, 0.0)
    }
}

/// Thin QR state that can append columns without refactorizing the old block.
///
/// The state stores an explicit thin `Q` factor and an upper-trapezoidal
/// `R` factor. Appending a full-rank block projects and factorizes only the new
/// columns, twice, through the configured backend and updates the
/// block-triangular `R`.
///
/// The matrix layout is column-major throughout. The current state must have
/// at least as many rows as columns, and appends are accepted only while the
/// resulting factorization remains thin.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{IncrementalQr, Matrix, mat_mul};
///
/// let first = Matrix::from_col_major_vec(3, 1, vec![1.0_f64, 2.0, 3.0]);
/// let appended = Matrix::from_col_major_vec(3, 1, vec![2.0, 0.0, 1.0]);
/// let mut qr = IncrementalQr::new(first).unwrap();
/// qr.append(&appended).unwrap();
/// let reconstructed = mat_mul(&qr.q(), &qr.r()).unwrap();
/// assert!(reconstructed
///     .as_col_major_slice()
///     .iter()
///     .zip([1.0, 2.0, 3.0, 2.0, 0.0, 1.0])
///     .all(|(actual, expected)| (actual - expected).abs() < 1.0e-12));
/// ```
#[derive(Debug, Clone)]
pub struct IncrementalQr<T> {
    /// Thin `Q`; appended columns extend the flat column-major buffer in
    /// place, reusing its spare `Vec` capacity.
    q: Matrix<T>,
    /// Upper-trapezoidal `R` in a private growth workspace with spare row
    /// capacity, so an append writes only the new block (#696).
    r: GrowthMatrix<T>,
    /// `R^{-†}` for the current square full-rank QR block, in the same growth
    /// workspace. `None` denotes a rank-deficient or rectangular state for
    /// which the Appendix C estimate is not defined.
    inverse_adjoint: Option<GrowthMatrix<T>>,
}

impl<T> IncrementalQr<T>
where
    T: IncrementalQrScalar,
{
    fn from_compact_factors(q: Matrix<T>, r: Matrix<T>) -> Self {
        let inverse_adjoint = try_inverse_adjoint(&r).map(GrowthMatrix::from_matrix);
        Self {
            q,
            r: GrowthMatrix::from_matrix(r),
            inverse_adjoint,
        }
    }

    /// Resume an incremental QR update from compatible thin factors.
    ///
    /// # Arguments
    /// * `q` - Existing column-major `m × p` thin factor.
    /// * `r` - Existing column-major `p × n` upper-trapezoidal factor, where
    ///   `n >= p`.
    ///
    /// # Returns
    /// An update state whose next append extends the represented factorization.
    ///
    /// # Errors
    /// Returns a backend error when the factors are empty, have incompatible
    /// dimensions, are not thin, or backend QR/multiplication fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let state = IncrementalQr::from_factors(
    ///     Matrix::from_col_major_vec(2, 1, vec![1.0_f64, 0.0]),
    ///     Matrix::from_col_major_vec(1, 1, vec![2.0]),
    /// )
    /// .unwrap();
    /// assert_eq!(state.q().ncols(), 1);
    /// assert_eq!(state.r().nrows(), 1);
    /// ```
    pub fn from_factors(
        q: Matrix<T>,
        r: Matrix<T>,
    ) -> std::result::Result<Self, BackendLinalgError> {
        if q.nrows() == 0 || q.ncols() == 0 {
            return Err(anyhow!("incremental QR factors must be non-empty").into());
        }
        if q.nrows() < q.ncols() {
            return Err(anyhow!(
                "incremental QR factors must be thin, got Q {}x{}",
                q.nrows(),
                q.ncols()
            )
            .into());
        }
        if r.nrows() != q.ncols() || r.ncols() < q.ncols() {
            return Err(anyhow!(
                "incremental QR factor dimensions are incompatible: Q {}x{}, R {}x{}",
                q.nrows(),
                q.ncols(),
                r.nrows(),
                r.ncols()
            )
            .into());
        }

        let (q, q_r) = factorize_backend(q)?;
        let r = mat_mul(&q_r, &r)
            .map_err(|error| anyhow!("incremental QR factor conversion failed: {error}"))?;
        Ok(Self::from_compact_factors(q, r))
    }

    /// Factorize a non-empty tall-or-square matrix into thin `Q` and square `R`.
    ///
    /// # Arguments
    /// * `input` - Column-major `m × n` matrix with `m >= n` and `n > 0`.
    ///
    /// # Returns
    /// A state containing factors satisfying `input = Q R` up to backend
    /// floating-point error.
    ///
    /// # Errors
    /// Returns a backend error when the input dimensions are invalid because
    /// the matrix is empty or wide, or when backend QR conversion or
    /// factorization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     2,
    ///     1,
    ///     vec![1.0_f64, 2.0],
    /// ))
    /// .unwrap();
    /// assert_eq!(qr.q().nrows(), 2);
    /// assert_eq!(qr.r().ncols(), 1);
    /// ```
    pub fn new(input: Matrix<T>) -> std::result::Result<Self, BackendLinalgError> {
        if input.nrows() == 0 || input.ncols() == 0 {
            return Err(anyhow!("incremental QR requires a non-empty matrix").into());
        }
        if input.nrows() < input.ncols() {
            return Err(anyhow!(
                "incremental QR requires a tall-or-square matrix, got {}x{}",
                input.nrows(),
                input.ncols()
            )
            .into());
        }

        let (q, r) = factorize_backend(input)?;
        Ok(Self::from_compact_factors(q, r))
    }

    /// Append a column block using the existing QR state.
    ///
    /// # Arguments
    /// * `new_columns` - Column-major `m × k` block with the same row count as
    ///   the initial matrix and `k > 0`.
    ///
    /// # Returns
    /// Updates this state in place so that `Q R` represents the original
    /// matrix followed by `new_columns`.
    ///
    /// # Errors
    /// Returns a backend error when the input dimensions are invalid because
    /// row counts differ, the append is empty, or the resulting matrix would
    /// be wide; when a rank or column count overflows; or when backend matrix
    /// multiplication, conversion, or QR factorization fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let mut qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     3,
    ///     1,
    ///     vec![1.0_f64, 2.0, 3.0],
    /// ))
    /// .unwrap();
    /// qr.append(&Matrix::from_col_major_vec(
    ///     3,
    ///     1,
    ///     vec![3.0_f64, 2.0, 1.0],
    /// ))
    /// .unwrap();
    /// assert_eq!(qr.r().ncols(), 2);
    /// ```
    pub fn append(
        &mut self,
        new_columns: &Matrix<T>,
    ) -> std::result::Result<(), BackendLinalgError> {
        if new_columns.nrows() != self.q.nrows() {
            return Err(anyhow!(
                "incremental QR append row count {} does not match {}",
                new_columns.nrows(),
                self.q.nrows()
            )
            .into());
        }
        if new_columns.ncols() == 0 {
            return Err(anyhow!("incremental QR append requires at least one column").into());
        }
        let maximum_new_rank = self
            .q
            .ncols()
            .checked_add(new_columns.ncols())
            .ok_or_else(|| anyhow!("incremental QR rank overflow"))?;
        if maximum_new_rank > self.q.nrows() {
            return Err(anyhow!(
                "incremental QR append would produce a wide factorization: {} rows, {} columns",
                self.q.nrows(),
                maximum_new_rank
            )
            .into());
        }

        let column_norms = new_columns
            .as_col_major_slice()
            .chunks_exact(new_columns.nrows())
            .map(column_norm)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if column_norms.iter().all(|&norm| norm == 0.0) {
            self.r.push_zero_columns(new_columns.ncols())?;
            self.inverse_adjoint = None;
            return Ok(());
        }

        let width = self
            .r
            .ncols()
            .checked_add(new_columns.ncols())
            .ok_or_else(|| anyhow!("incremental QR R column count overflow"))?;
        // A column is dependent if its residual is rounding of that column. Its
        // norm, not the largest one, sets the scale: sketch columns can differ
        // by many orders of magnitude, and a small one can hold the only trace
        // of a direction (#1968).
        let tolerance = src_rank_tolerance(self.q.nrows(), width);
        let thresholds = column_norms
            .iter()
            .map(|norm| tolerance * norm)
            .collect::<Vec<_>>();

        let (projection, residual) = project_out(&self.q, new_columns)?;
        let (appended_q, appended_r) = factorize_backend(residual)?;
        if diagonal_is_full_rank(&appended_r, &thresholds) {
            // The rank test bounds how much of `Q` rounding can leave in
            // `appended_q`, so one more pass makes it orthogonal.
            let (correction, residual) = project_out(&self.q, &appended_q)?;
            let product = |left, right| {
                mat_mul(left, right)
                    .map_err(|error| anyhow!("incremental QR R correction failed: {error}"))
            };
            let projection = matrix_add(&projection, &product(&correction, &appended_r)?)?;
            // The Gram matrix of `residual` is `1 - C^H C`, with `C` the
            // correction. Below rounding it needs no second factorization.
            if frobenius_norm_sq(&correction) <= f64::EPSILON {
                return self.commit_full_rank_block(projection, residual, appended_r);
            }
            let (orthogonal_q, correction_r) = factorize_backend(residual)?;
            let appended_r = product(&correction_r, &appended_r)?;
            return self.commit_full_rank_block(projection, orthogonal_q, appended_r);
        }

        for (column, &threshold) in thresholds.iter().enumerate() {
            let column = matrix_column(new_columns, column)?;
            let (projection, residual) = project_twice(&self.q, &column)?;
            let residual_norm = column_norm(residual.as_col_major_slice())?;
            if residual_norm <= threshold {
                self.commit_dependent_column(projection)?;
                continue;
            }
            let (appended_q, appended_r) = factorize_backend(residual)?;
            self.commit_full_rank_block(projection, appended_q, appended_r)?;
        }
        Ok(())
    }

    fn commit_full_rank_block(
        &mut self,
        projection: Matrix<T>,
        appended_q: Matrix<T>,
        appended_r: Matrix<T>,
    ) -> std::result::Result<(), BackendLinalgError> {
        let old_rank = self.q.ncols();
        let old_column_count = self.r.ncols();
        let appended_rank = appended_q.ncols();
        if projection.nrows() != old_rank
            || projection.ncols() != appended_rank
            || appended_q.nrows() != self.q.nrows()
            || appended_r.nrows() != appended_rank
            || appended_r.ncols() != appended_rank
        {
            return Err(anyhow!(
                "incremental QR backend update returned incompatible blocks: projection {}x{}, Q' {}x{}, R'' {}x{}",
                projection.nrows(),
                projection.ncols(),
                appended_q.nrows(),
                appended_q.ncols(),
                appended_r.nrows(),
                appended_r.ncols()
            )
            .into());
        }

        let new_rank = old_rank
            .checked_add(appended_rank)
            .ok_or_else(|| anyhow!("incremental QR rank overflow"))?;
        let new_column_count = old_column_count
            .checked_add(appended_rank)
            .ok_or_else(|| anyhow!("incremental QR R column count overflow"))?;
        let square = new_rank == new_column_count;

        // Every fallible backend step runs before the state is mutated.
        let inverse_adjoint_update = match self.inverse_adjoint.as_ref() {
            Some(previous) if square && old_rank == old_column_count => Some(
                inverse_adjoint_update_blocks(previous, &projection, &appended_r)?,
            ),
            _ => None,
        };

        append_r_block(&mut self.r, &projection, &appended_r)?;
        self.inverse_adjoint = if !square {
            None
        } else if let Some((residual_inverse_adjoint, lower)) = inverse_adjoint_update {
            let mut inverse_adjoint = self.inverse_adjoint.take().ok_or_else(|| {
                anyhow!("incremental QR inverse-adjoint state disappeared during update")
            })?;
            append_inverse_adjoint_block(&mut inverse_adjoint, &residual_inverse_adjoint, &lower)?;
            Some(inverse_adjoint)
        } else {
            try_inverse_adjoint(&self.r.to_matrix()).map(GrowthMatrix::from_matrix)
        };

        self.q
            .append_columns(&appended_q)
            .map_err(|error| anyhow!("incremental QR Q append failed: {error}"))?;
        Ok(())
    }

    fn commit_dependent_column(
        &mut self,
        projection: Matrix<T>,
    ) -> std::result::Result<(), BackendLinalgError> {
        if projection.nrows() != self.q.ncols() || projection.ncols() != 1 {
            return Err(anyhow!(
                "incremental QR dependent-column projection has shape {}x{}, expected {}x1",
                projection.nrows(),
                projection.ncols(),
                self.q.ncols()
            )
            .into());
        }
        let column = self.r.push_zero_columns(1)?;
        for row in 0..self.r.nrows() {
            self.r.set(row, column, projection[[row, 0]]);
        }
        self.inverse_adjoint = None;
        Ok(())
    }

    /// Return a copy of the current thin `Q` factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     2,
    ///     1,
    ///     vec![1.0_f64, 0.0],
    /// ))
    /// .unwrap();
    /// assert_eq!(qr.q().ncols(), 1);
    /// ```
    pub fn q(&self) -> Matrix<T> {
        self.q.clone()
    }

    /// Return the current thin factor width.
    ///
    /// This is the number of columns in both `Q` and the row count of `R`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     2,
    ///     1,
    ///     vec![1.0_f64, 0.0],
    /// ))
    /// .unwrap();
    /// assert_eq!(qr.rank(), 1);
    /// ```
    pub fn rank(&self) -> usize {
        self.q.ncols()
    }

    /// Return a contiguous range of columns from the current thin `Q` factor.
    ///
    /// # Arguments
    /// * `start` - Zero-based column in the current `Q` factor.
    /// * `count` - Number of columns to materialize.
    ///
    /// # Returns
    /// The requested column-major `m × count` block of `Q`.
    ///
    /// # Errors
    /// Returns a backend error when the requested range overflows or is out of
    /// bounds for the current thin-factor width, or when the output shape is
    /// invalid because its element count overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     3,
    ///     2,
    ///     vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0],
    /// ))
    /// .unwrap();
    /// let second = qr.q_columns(1, 1).unwrap();
    /// assert_eq!(second.nrows(), 3);
    /// assert_eq!(second.ncols(), 1);
    /// assert!((second[[1, 0]].abs() - 1.0).abs() < 1.0e-12);
    /// ```
    pub fn q_columns(
        &self,
        start: usize,
        count: usize,
    ) -> std::result::Result<Matrix<T>, BackendLinalgError> {
        let end = start
            .checked_add(count)
            .ok_or_else(|| anyhow!("incremental QR Q-column range overflows usize"))?;
        if end > self.q.ncols() {
            return Err(anyhow!(
                "incremental QR Q-column range {start}..{end} exceeds width {}",
                self.q.ncols()
            )
            .into());
        }
        let mut q = Matrix::try_zeros(self.q.nrows(), count)
            .map_err(|error| anyhow!("incremental QR Q-column allocation failed: {error}"))?;
        for column in 0..count {
            for row in 0..self.q.nrows() {
                q[[row, column]] = self.q[[row, start + column]];
            }
        }
        Ok(q)
    }

    /// Return a copy of the current upper-trapezoidal `R` factor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     2,
    ///     1,
    ///     vec![1.0_f64, 0.0],
    /// ))
    /// .unwrap();
    /// assert_eq!(qr.r().nrows(), 1);
    /// ```
    pub fn r(&self) -> Matrix<T> {
        self.r.to_matrix()
    }

    /// Compute the Appendix C SRC estimate from the current `R` factor.
    ///
    /// # Returns
    /// The randomized residual and norm estimates associated with the current
    /// sketch width. If dependent columns were dropped, the residual estimate
    /// includes a bound for the dropped remainders.
    ///
    /// # Errors
    /// Returns a backend error when the current factor is zero or contains
    /// invalid values.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::{IncrementalQr, Matrix};
    ///
    /// let qr = IncrementalQr::new(Matrix::from_col_major_vec(
    ///     2,
    ///     1,
    ///     vec![1.0_f64, 0.0],
    /// ))
    /// .unwrap();
    /// let estimate = qr.error_estimate().unwrap();
    /// assert!(estimate.error.is_finite());
    /// assert!(estimate.norm.is_finite());
    /// ```
    pub fn error_estimate(
        &self,
    ) -> std::result::Result<crate::SrcErrorEstimate, BackendLinalgError> {
        let r = self.r.to_matrix();
        if r.nrows() < r.ncols() {
            return src_error_estimate_rank_deficient(&r, self.q.nrows());
        }
        // Rounding errors of the updates add up in the stored inverse.
        let stored = self.inverse_adjoint.as_ref().map(GrowthMatrix::to_matrix);
        match stored.filter(|inverse| inverse_adjoint_is_accurate(&r, inverse)) {
            Some(inverse) => src_error_estimate_from_inverse_adjoint(&r, &inverse),
            None => src_error_estimate(&r),
        }
    }
}

fn factorize_backend<T>(
    input: Matrix<T>,
) -> std::result::Result<(Matrix<T>, Matrix<T>), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let (q, r) = qr_backend(input.into_typed_tensor())?;
    let q = Matrix::try_from_typed_tensor(q)
        .map_err(|error| anyhow!("incremental QR backend Q conversion failed: {error}"))?;
    let r = Matrix::try_from_typed_tensor(r)
        .map_err(|error| anyhow!("incremental QR backend R conversion failed: {error}"))?;
    Ok((q, r))
}

/// `Q^H X` and `X - Q (Q^H X)`.
fn project_out<T>(
    q: &Matrix<T>,
    columns: &Matrix<T>,
) -> std::result::Result<(Matrix<T>, Matrix<T>), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let projection = mat_mul(&matrix_adjoint(q)?, columns)
        .map_err(|error| anyhow!("incremental QR projection failed: {error}"))?;
    let reconstruction = mat_mul(q, &projection)
        .map_err(|error| anyhow!("incremental QR reconstruction failed: {error}"))?;
    let residual = matrix_subtract(columns, &reconstruction)?;
    Ok((projection, residual))
}

fn frobenius_norm_sq<T: MatrixScalar>(matrix: &Matrix<T>) -> f64 {
    matrix
        .as_col_major_slice()
        .iter()
        .map(|value| value.matrix_abs_sq())
        .sum()
}

/// [`project_out`] applied twice. This is enough for one column, whose residual
/// is not mixed with others by a factorization.
fn project_twice<T>(
    q: &Matrix<T>,
    column: &Matrix<T>,
) -> std::result::Result<(Matrix<T>, Matrix<T>), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let (projection, residual) = project_out(q, column)?;
    let (correction, residual) = project_out(q, &residual)?;
    Ok((matrix_add(&projection, &correction)?, residual))
}

fn matrix_adjoint<T>(matrix: &Matrix<T>) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let mut adjoint = Matrix::try_zeros(matrix.ncols(), matrix.nrows())
        .map_err(|error| anyhow!("incremental QR adjoint allocation failed: {error}"))?;
    for column in 0..matrix.ncols() {
        for row in 0..matrix.nrows() {
            adjoint[[column, row]] = matrix[[row, column]].conjugate();
        }
    }
    Ok(adjoint)
}

fn matrix_add<T>(
    left: &Matrix<T>,
    right: &Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    ensure_same_shape("addition", left, right)?;
    let values = left
        .as_col_major_slice()
        .iter()
        .zip(right.as_col_major_slice())
        .map(|(left, right)| *left + *right)
        .collect();
    Matrix::try_from_col_major_vec(left.nrows(), left.ncols(), values)
        .map_err(|error| anyhow!("incremental QR addition result is invalid: {error}").into())
}

fn matrix_subtract<T>(
    left: &Matrix<T>,
    right: &Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    ensure_same_shape("subtraction", left, right)?;
    let values = left
        .as_col_major_slice()
        .iter()
        .zip(right.as_col_major_slice())
        .map(|(left, right)| *left - *right)
        .collect();
    Matrix::try_from_col_major_vec(left.nrows(), left.ncols(), values)
        .map_err(|error| anyhow!("incremental QR subtraction result is invalid: {error}").into())
}

fn ensure_same_shape<T>(
    operation: &str,
    left: &Matrix<T>,
    right: &Matrix<T>,
) -> std::result::Result<(), BackendLinalgError> {
    if left.nrows() != right.nrows() || left.ncols() != right.ncols() {
        return Err(anyhow!(
            "incremental QR {operation} shape mismatch: {}x{} and {}x{}",
            left.nrows(),
            left.ncols(),
            right.nrows(),
            right.ncols()
        )
        .into());
    }
    Ok(())
}

fn matrix_column<T>(
    matrix: &Matrix<T>,
    column: usize,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    if column >= matrix.ncols() {
        return Err(anyhow!(
            "incremental QR column {column} exceeds width {}",
            matrix.ncols()
        )
        .into());
    }
    let start = column
        .checked_mul(matrix.nrows())
        .ok_or_else(|| anyhow!("incremental QR column offset overflow"))?;
    let end = start
        .checked_add(matrix.nrows())
        .ok_or_else(|| anyhow!("incremental QR column range overflow"))?;
    Matrix::try_from_col_major_vec(
        matrix.nrows(),
        1,
        matrix.as_col_major_slice()[start..end].to_vec(),
    )
    .map_err(|error| anyhow!("incremental QR column extraction failed: {error}").into())
}

fn column_norm<T: IncrementalQrScalar>(
    column: &[T],
) -> std::result::Result<f64, BackendLinalgError> {
    let mut scale = <T as ComplexFloat>::Real::zero();
    for value in column {
        let (re, im) = (value.re(), value.im());
        if !Float::is_finite(re) || !Float::is_finite(im) {
            return Err(anyhow!("incremental QR encountered a non-finite column").into());
        }
        scale = scale.max(Float::abs(re)).max(Float::abs(im));
    }
    if scale.is_zero() {
        return Ok(0.0);
    }
    let sum = column
        .iter()
        .map(|value| {
            let (re, im) = (value.re() / scale, value.im() / scale);
            re * re + im * im
        })
        .fold(<T as ComplexFloat>::Real::zero(), |a, b| a + b);
    let norm = num_traits::cast::<_, f64>(scale * Float::sqrt(sum)).unwrap_or(f64::NAN);
    if !norm.is_finite() {
        return Err(anyhow!("incremental QR produced a non-finite column norm").into());
    }
    Ok(norm)
}

fn diagonal_is_full_rank<T>(r: &Matrix<T>, thresholds: &[f64]) -> bool
where
    T: IncrementalQrScalar,
{
    r.nrows() == r.ncols()
        && thresholds.iter().enumerate().all(|(diagonal, &threshold)| {
            let value = r[[diagonal, diagonal]];
            let magnitude =
                num_traits::cast::<_, f64>(value.re().hypot(value.im())).unwrap_or(f64::NAN);
            magnitude.is_finite() && magnitude > threshold
        })
}

/// Extend `R` in place with the block column `[projection; residual_r]`.
///
/// Only the new block is written: the old columns gain zero rows from the
/// workspace padding, matching the block-upper-triangular update.
fn append_r_block<T>(
    r: &mut GrowthMatrix<T>,
    projection: &Matrix<T>,
    residual_r: &Matrix<T>,
) -> std::result::Result<(), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    if projection.nrows() != r.nrows()
        || residual_r.nrows() != residual_r.ncols()
        || projection.ncols() != residual_r.ncols()
    {
        return Err(anyhow!(
            "incremental QR R blocks are incompatible: R {}x{}, projection {}x{}, residual R {}x{}",
            r.nrows(),
            r.ncols(),
            projection.nrows(),
            projection.ncols(),
            residual_r.nrows(),
            residual_r.ncols()
        )
        .into());
    }
    let old_rows = r.nrows();
    let new_rows = old_rows
        .checked_add(residual_r.nrows())
        .ok_or_else(|| anyhow!("incremental QR R row count overflow"))?;
    r.grow_rows(new_rows)?;
    let first = r.push_zero_columns(residual_r.ncols())?;
    for column in 0..projection.ncols() {
        let target_column = first + column;
        for row in 0..projection.nrows() {
            r.set(row, target_column, projection[[row, column]]);
        }
        for row in 0..residual_r.nrows() {
            r.set(old_rows + row, target_column, residual_r[[row, column]]);
        }
    }
    Ok(())
}

fn try_inverse_adjoint<T>(r: &Matrix<T>) -> Option<Matrix<T>>
where
    T: IncrementalQrScalar,
{
    src_inverse_adjoint(r).ok()
}

/// Compute the new blocks of `R^{-†}` for an appended full-rank block.
///
/// Returns `(R''^{-†}, lower)`; the updated inverse adjoint is
/// `[[G, 0], [-lower, R''^{-†}]]` for the previous `G`. The previous `G` is
/// read in place from its growth workspace.
fn inverse_adjoint_update_blocks<T>(
    previous: &GrowthMatrix<T>,
    projection: &Matrix<T>,
    residual_r: &Matrix<T>,
) -> std::result::Result<(Matrix<T>, Matrix<T>), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let old_rank = previous.nrows();
    let appended_rank = residual_r.nrows();
    if previous.ncols() != old_rank
        || projection.nrows() != old_rank
        || projection.ncols() != appended_rank
        || residual_r.ncols() != appended_rank
    {
        return Err(anyhow!(
            "incremental QR inverse-adjoint blocks are incompatible: G {}x{}, projection {}x{}, R'' {}x{}",
            previous.nrows(),
            previous.ncols(),
            projection.nrows(),
            projection.ncols(),
            residual_r.nrows(),
            residual_r.ncols()
        )
        .into());
    }

    let projection_adjoint = matrix_adjoint(projection)?;
    let residual_inverse_adjoint = src_inverse_adjoint(residual_r)?;
    // The legacy process-global session, the same route the `mat_mul` calls
    // of this state take.
    let coupling = crate::context::with_default_session(|session| {
        Ok(mat_mul_strided_rhs_in(
            session,
            &projection_adjoint,
            previous.as_padded_slice(),
            old_rank,
            old_rank,
            previous.ld(),
        ))
    })
    .map_err(anyhow::Error::from)
    .and_then(std::convert::identity)
    .map_err(|error| anyhow!("incremental QR inverse-adjoint coupling failed: {error}"))?;
    let lower = mat_mul(&residual_inverse_adjoint, &coupling)
        .map_err(|error| anyhow!("incremental QR inverse-adjoint update failed: {error}"))?;
    Ok((residual_inverse_adjoint, lower))
}

/// Extend `R^{-†}` in place with the blocks from
/// [`inverse_adjoint_update_blocks`].
fn append_inverse_adjoint_block<T>(
    inverse_adjoint: &mut GrowthMatrix<T>,
    residual_inverse_adjoint: &Matrix<T>,
    lower: &Matrix<T>,
) -> std::result::Result<(), BackendLinalgError>
where
    T: IncrementalQrScalar,
{
    let old_rank = inverse_adjoint.nrows();
    let appended_rank = residual_inverse_adjoint.nrows();
    let new_rank = old_rank
        .checked_add(appended_rank)
        .ok_or_else(|| anyhow!("incremental QR inverse-adjoint rank overflow"))?;
    inverse_adjoint.grow_rows(new_rank)?;
    inverse_adjoint.push_zero_columns(appended_rank)?;
    for column in 0..appended_rank {
        for row in 0..appended_rank {
            inverse_adjoint.set(
                old_rank + row,
                old_rank + column,
                residual_inverse_adjoint[[row, column]],
            );
        }
        for row in 0..old_rank {
            inverse_adjoint.set(old_rank + column, row, -lower[[column, row]]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
