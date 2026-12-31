//! Dense column-major matrix type and utility functions.
//!
//! [`Matrix<T>`] is a simple dense 2D matrix in column-major layout, indexed
//! by `m[[row, col]]`. It is the shared dense matrix boundary for tensor4all
//! crates that need flat buffers and backend-backed matrix multiplication.
//!
//! # Examples
//!
//! ```
//! use tensor4all_tensorbackend::{from_vec2d, Matrix};
//!
//! let m = from_vec2d(vec![
//!     vec![1.0_f64, 2.0],
//!     vec![3.0, 4.0],
//! ]);
//! assert_eq!(m.nrows(), 2);
//! assert_eq!(m.ncols(), 2);
//! assert_eq!(m[[0, 1]], 2.0);
//! assert_eq!(m[[1, 0]], 3.0);
//! ```

use anyhow::{ensure, Context, Result};
use num_complex::{Complex32, Complex64};
use num_traits::{One, Zero};
use std::cmp::Ordering;
use std::ops::{Index, IndexMut};
use std::sync::Arc;
use tenferro::{DType, Tensor, TensorScalar, TypedTensor};
use tenferro_ad::EagerRuntime;
use tenferro_linalg::{EagerLinalgOps, Eigh};

/// A dense 2D matrix in column-major layout.
///
/// Access elements with `m[[row, col]]` syntax. Data is stored contiguously
/// in column-major order, so flat buffers use `row + nrows * col`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::Matrix;
///
/// let mut m = Matrix::zeros(2, 3);
/// m[[0, 1]] = 5.0_f64;
/// assert_eq!(m[[0, 1]], 5.0);
/// assert_eq!(m[[0, 0]], 0.0);
/// assert_eq!(m.nrows(), 2);
/// assert_eq!(m.ncols(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct Matrix<T> {
    data: Vec<T>,
    nrows: usize,
    ncols: usize,
}

/// Element count of an `nrows x ncols` matrix, or `None` when the shape cannot
/// be represented: the product overflows `usize`, or an extent exceeds
/// `isize::MAX` (tenferro stores extents and strides as `isize`).
fn checked_matrix_len(nrows: usize, ncols: usize) -> Option<usize> {
    let max_extent = isize::MAX as usize;
    if nrows > max_extent || ncols > max_extent {
        return None;
    }
    nrows.checked_mul(ncols)
}

/// Error returned when converting a [`TypedTensor`] into a [`Matrix`].
///
/// Use this when accepting dynamic tensor-shaped values at a dense-matrix
/// boundary. It reports whether conversion failed because the tensor was not a
/// rank-2 matrix or because its host buffer could not be consumed.
///
/// # Examples
///
/// ```
/// use tenferro::TypedTensor;
/// use tensor4all_tensorbackend::Matrix;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
///
/// let tensor = TypedTensor::from_vec_col_major(vec![2, 1, 1], vec![1.0_f64, 2.0])?;
/// let err = Matrix::try_from_typed_tensor(tensor).unwrap_err();
/// assert!(err.to_string().contains("rank-2 tensor"));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, thiserror::Error)]
pub enum MatrixTensorConversionError {
    /// The input tensor rank was not two.
    #[error("expected a rank-2 tensor, got shape {shape:?}")]
    Rank {
        /// Tensor shape that failed the rank check.
        shape: Vec<usize>,
    },
    /// The tensor did not contain an owned host buffer that can be consumed.
    #[error("failed to consume typed tensor host buffer: {message}")]
    HostBuffer {
        /// Backend conversion error reported by tenferro.
        message: String,
    },
}

/// Error returned when matrix shape or index validation fails.
///
/// Constructors use this type for malformed dimensions or payloads. In-place
/// mutation helpers use it to reject caller-supplied indices before changing
/// any matrix values.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{try_from_vec2d, MatrixShapeError};
///
/// let err = try_from_vec2d(vec![vec![1.0_f64, 2.0], vec![3.0]]).unwrap_err();
/// assert!(matches!(
///     err,
///     MatrixShapeError::RaggedRows {
///         row: 1,
///         expected: 2,
///         actual: 1,
///     }
/// ));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MatrixShapeError {
    /// A later row had a different length than the first row.
    #[error("row {row} has length {actual}, expected {expected}")]
    RaggedRows {
        /// Zero-based row number with the mismatched length.
        row: usize,
        /// Column count established by the first row.
        expected: usize,
        /// Actual number of entries in `row`.
        actual: usize,
    },
    /// The matrix shape is not representable: the element count overflows
    /// `usize` or an extent exceeds `isize::MAX`.
    #[error(
        "matrix shape {nrows}x{ncols} is not representable (overflows usize or exceeds isize::MAX)"
    )]
    ShapeOverflow {
        /// Number of rows.
        nrows: usize,
        /// Number of columns.
        ncols: usize,
    },
    /// The requested row index is outside the matrix.
    #[error("row index {index} is out of bounds for {nrows} rows")]
    RowIndexOutOfBounds {
        /// Rejected zero-based row index.
        index: usize,
        /// Number of rows in the matrix.
        nrows: usize,
    },
    /// The requested column index is outside the matrix.
    #[error("column index {index} is out of bounds for {ncols} columns")]
    ColumnIndexOutOfBounds {
        /// Rejected zero-based column index.
        index: usize,
        /// Number of columns in the matrix.
        ncols: usize,
    },
    /// The flat data length did not match the matrix shape.
    #[error("matrix data has length {actual}, expected {expected}")]
    DataLengthMismatch {
        /// Number of supplied elements.
        actual: usize,
        /// Number of elements implied by the shape.
        expected: usize,
    },
}

/// Error returned by matrix multiplication entry points.
///
/// Wraps the backend/einsum diagnostic, preserving its source chain.
#[derive(Debug, thiserror::Error)]
#[error("matrix multiplication failed: {source}")]
pub struct MatrixMulError {
    /// Original backend or einsum diagnostic.
    #[source]
    pub source: anyhow::Error,
}

impl From<anyhow::Error> for MatrixMulError {
    fn from(source: anyhow::Error) -> Self {
        Self { source }
    }
}

/// Error returned by `lowest_hermitian_eigenpair`.
///
/// The eigensolver is intended for small Rayleigh-Ritz projected matrices; it validates shape and Hermitian structure before calling the backend Hermitian
/// eigendecomposition, symmetrizing only roundoff that is within the requested
/// tolerance. Non-Hermitian effective operators are rejected explicitly instead
/// of silently taking a real part.
#[derive(Debug, thiserror::Error)]
pub enum HermitianEigenError {
    /// The matrix has zero rows and columns, so it has no eigenpair.
    #[error("Hermitian eigenpair requires a non-empty matrix")]
    Empty,
    /// The input is not square.
    #[error("Hermitian eigenpair requires a square matrix, got {nrows}x{ncols}")]
    NonSquare {
        /// Number of matrix rows.
        nrows: usize,
        /// Number of matrix columns.
        ncols: usize,
    },
    /// The Hermitian validation tolerance was negative or not finite.
    #[error("Hermitian tolerance must be finite and non-negative, got {tolerance}")]
    InvalidTolerance {
        /// Rejected tolerance value.
        tolerance: f64,
    },
    /// A matrix entry violates `A[i, j] = conj(A[j, i])` within tolerance.
    #[error(
        "matrix is not Hermitian at ({row}, {col}): difference {difference} exceeds tolerance {tolerance}"
    )]
    NonHermitian {
        /// Row of the first offending entry.
        row: usize,
        /// Column of the first offending entry.
        col: usize,
        /// Absolute Hermitian residual for the offending pair.
        difference: f64,
        /// Effective tolerance used for this entry pair.
        tolerance: f64,
    },
    /// The backend returned an output with an unexpected dtype.
    #[error("{output} output dtype mismatch: expected {expected}, got {actual}")]
    DType {
        /// Output tensor name.
        output: &'static str,
        /// Expected dtype string.
        expected: String,
        /// Actual dtype string.
        actual: String,
    },
    /// The backend returned an output with an unexpected shape.
    #[error("{output} output shape mismatch: expected {expected:?}, got {actual:?}")]
    Shape {
        /// Output tensor name.
        output: &'static str,
        /// Expected shape.
        expected: Vec<usize>,
        /// Actual shape.
        actual: Vec<usize>,
    },
    /// A Hermitian backend eigenvalue had a non-negligible imaginary part.
    #[error(
        "Hermitian eigenvalue {index} has imaginary part {imaginary}, exceeding tolerance {tolerance}"
    )]
    NonRealEigenvalue {
        /// Eigenvalue position in the backend output.
        index: usize,
        /// Absolute imaginary part.
        imaginary: f64,
        /// Tolerance used for validation.
        tolerance: f64,
    },
    /// The tenferro backend rejected or failed the eigendecomposition.
    #[error("Hermitian eigendecomposition failed: {source}")]
    Backend {
        /// Original backend diagnostic.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
}

/// Small Hermitian eigenpair returned by `lowest_hermitian_eigenpair`.
///
/// `eigenvector` stores the Ritz vector coefficients in ordinary vector order.
/// It has length equal to the input matrix dimension and is normalized according
/// to the backend eigendecomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct HermitianEigenpair<T> {
    /// Smallest eigenvalue of the Hermitian matrix.
    pub eigenvalue: f64,
    /// Corresponding eigenvector coefficients.
    pub eigenvector: Vec<T>,
}

/// Full eigendecomposition of a small Hermitian projected matrix.
///
/// `eigenvectors` stores one normalized eigenvector per column in column-major
/// [`Matrix`] layout. Eigenvalues are returned in the backend's ascending
/// Hermitian eigensolver order.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     hermitian_eigendecomposition_in, CpuBackend, CpuExecutionContext, Matrix,
/// };
///
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![1.0, 0.0, 0.0, 2.0]);
/// let decomp = hermitian_eigendecomposition_in(&ctx, &matrix, 1.0e-12).unwrap();
/// assert_eq!(decomp.eigenvalues, vec![1.0, 2.0]);
/// assert_eq!(decomp.eigenvectors.nrows(), 2);
/// assert_eq!(decomp.eigenvectors.ncols(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct HermitianEigendecomposition<T> {
    /// Real eigenvalues of the Hermitian matrix.
    pub eigenvalues: Vec<f64>,
    /// Eigenvector matrix with one eigenvector in each column.
    pub eigenvectors: Matrix<T>,
}

/// Scalar types supported by `lowest_hermitian_eigenpair`.
///
/// The current backend path is used for `f64` and `Complex64`, which are the
/// scalar types needed by tensor4all's Hermitian Krylov and DMRG algorithms.
pub trait HermitianEigenScalar: TensorScalar + MatrixScalar {
    #[doc(hidden)]
    fn hermitian_difference(a_ij: Self, a_ji: Self) -> f64;

    #[doc(hidden)]
    fn hermitian_scale(a_ij: Self, a_ji: Self) -> f64;

    #[doc(hidden)]
    fn symmetrized_hermitian_pair(a_ij: Self, a_ji: Self) -> (Self, Self);

    #[doc(hidden)]
    fn eigenvalues_from_tensor(
        tensor: Tensor,
        tolerance: f64,
    ) -> std::result::Result<(Vec<usize>, Vec<f64>), HermitianEigenError>;

    #[doc(hidden)]
    fn to_complex64(value: Self) -> Complex64;
}

impl HermitianEigenScalar for f64 {
    fn hermitian_difference(a_ij: Self, a_ji: Self) -> f64 {
        (a_ij - a_ji).abs()
    }

    fn hermitian_scale(a_ij: Self, a_ji: Self) -> f64 {
        a_ij.abs().max(a_ji.abs()).max(1.0)
    }

    fn symmetrized_hermitian_pair(a_ij: Self, a_ji: Self) -> (Self, Self) {
        let value = 0.5 * (a_ij + a_ji);
        (value, value)
    }

    fn eigenvalues_from_tensor(
        tensor: Tensor,
        _tolerance: f64,
    ) -> std::result::Result<(Vec<usize>, Vec<f64>), HermitianEigenError> {
        let values = typed_eigh_output::<f64>("eigenvalues", tensor)?;
        Ok((
            values.shape().to_vec(),
            values
                .as_slice()
                .map_err(|source| HermitianEigenError::Backend {
                    source: Box::new(source),
                })?
                .to_vec(),
        ))
    }

    fn to_complex64(value: Self) -> Complex64 {
        Complex64::new(value, 0.0)
    }
}

impl HermitianEigenScalar for Complex64 {
    fn hermitian_difference(a_ij: Self, a_ji: Self) -> f64 {
        (a_ij - a_ji.conj()).norm()
    }

    fn hermitian_scale(a_ij: Self, a_ji: Self) -> f64 {
        a_ij.norm().max(a_ji.norm()).max(1.0)
    }

    fn symmetrized_hermitian_pair(a_ij: Self, a_ji: Self) -> (Self, Self) {
        let value = 0.5 * (a_ij + a_ji.conj());
        (value, value.conj())
    }

    fn eigenvalues_from_tensor(
        tensor: Tensor,
        tolerance: f64,
    ) -> std::result::Result<(Vec<usize>, Vec<f64>), HermitianEigenError> {
        if tensor.dtype() == DType::F64 {
            let values = typed_eigh_output::<f64>("eigenvalues", tensor)?;
            let values_slice =
                values
                    .as_slice()
                    .map_err(|source| HermitianEigenError::Backend {
                        source: Box::new(source),
                    })?;
            return Ok((values.shape().to_vec(), values_slice.to_vec()));
        }

        let values = typed_eigh_output::<Complex64>("eigenvalues", tensor)?;
        let values_slice = values
            .as_slice()
            .map_err(|source| HermitianEigenError::Backend {
                source: Box::new(source),
            })?;
        let mut real_values = Vec::with_capacity(values_slice.len());
        for (index, value) in values_slice.iter().copied().enumerate() {
            let imaginary = value.im.abs();
            let allowed = tolerance * value.norm().max(1.0);
            if imaginary > allowed {
                return Err(HermitianEigenError::NonRealEigenvalue {
                    index,
                    imaginary,
                    tolerance: allowed,
                });
            }
            real_values.push(value.re);
        }
        Ok((values.shape().to_vec(), real_values))
    }

    fn to_complex64(value: Self) -> Complex64 {
        value
    }
}

impl<T> Matrix<T> {
    /// Fallibly create a matrix from column-major data after checked shape validation.
    ///
    /// # Errors
    /// Returns [`MatrixShapeError::ShapeOverflow`] when the shape overflows
    /// `usize` or an extent exceeds `isize::MAX`, or [`MatrixShapeError::DataLengthMismatch`] when the payload
    /// length does not match the shape.
    pub fn try_from_col_major_vec(
        nrows: usize,
        ncols: usize,
        data: Vec<T>,
    ) -> std::result::Result<Self, MatrixShapeError> {
        let expected = checked_matrix_len(nrows, ncols)
            .ok_or(MatrixShapeError::ShapeOverflow { nrows, ncols })?;
        if data.len() != expected {
            return Err(MatrixShapeError::DataLengthMismatch {
                actual: data.len(),
                expected,
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Create a matrix from raw column-major data.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows or if `data.len() != nrows * ncols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let m = Matrix::from_col_major_vec(2, 2, vec![1.0, 3.0, 2.0, 4.0]);
    /// assert_eq!(m[[0, 0]], 1.0);
    /// assert_eq!(m[[0, 1]], 2.0);
    /// assert_eq!(m[[1, 0]], 3.0);
    /// assert_eq!(m[[1, 1]], 4.0);
    /// ```
    pub fn from_col_major_vec(nrows: usize, ncols: usize, data: Vec<T>) -> Self {
        let expected = checked_matrix_len(nrows, ncols);
        assert!(
            expected.is_some(),
            "matrix shape product overflow: {nrows} rows * {ncols} columns"
        );
        let expected = expected.unwrap_or(0);
        assert_eq!(data.len(), expected);
        Self { data, nrows, ncols }
    }

    /// View the underlying column-major data as a contiguous slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let m = Matrix::from_col_major_vec(2, 2, vec![1, 3, 2, 4]);
    /// assert_eq!(m.as_col_major_slice(), &[1, 3, 2, 4]);
    /// ```
    pub fn as_col_major_slice(&self) -> &[T] {
        &self.data
    }

    /// View the underlying column-major data as a mutable contiguous slice.
    ///
    /// The slice uses `row + nrows * col` ordering. This is useful for kernels
    /// that validate dimensions once and then operate over contiguous columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let mut m = Matrix::from_col_major_vec(2, 2, vec![1, 3, 2, 4]);
    /// m.as_col_major_mut_slice()[1] = 30;
    /// assert_eq!(m[[1, 0]], 30);
    /// ```
    pub fn as_col_major_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consume the matrix and return its owned column-major buffer.
    ///
    /// The returned buffer uses `row + nrows * col` ordering. Use this when
    /// transferring matrix storage to another column-major dense container
    /// without cloning.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let m = Matrix::from_col_major_vec(2, 2, vec![1.0, 3.0, 2.0, 4.0]);
    /// let data = m.into_col_major_vec();
    /// assert_eq!(data, vec![1.0, 3.0, 2.0, 4.0]);
    /// ```
    pub fn into_col_major_vec(self) -> Vec<T> {
        self.data
    }

    /// Appends `right`'s columns to the end of this matrix in place, in
    /// column-major order.
    ///
    /// Reuses existing spare `Vec` capacity via amortized-doubling growth
    /// (`Vec::extend_from_slice`) instead of always reallocating and copying
    /// every existing element the way building a fresh concatenated `Matrix`
    /// via [`Matrix::try_from_col_major_vec`] would. Column-major layout
    /// makes appending columns an append-to-the-end operation on the flat
    /// buffer, so no existing element moves.
    ///
    /// # Errors
    /// Returns [`MatrixShapeError::ShapeOverflow`] when the combined column
    /// count would overflow `usize`.
    ///
    /// # Panics
    /// Panics in debug builds if `right`'s row count differs from `self`'s.
    /// Callers must guarantee matching row counts.
    #[cfg(feature = "global-defaults")]
    pub(crate) fn append_columns(
        &mut self,
        right: &Matrix<T>,
    ) -> std::result::Result<(), MatrixShapeError>
    where
        T: Clone,
    {
        debug_assert_eq!(
            self.nrows(),
            right.nrows(),
            "append_columns requires matching row counts: {} vs {}",
            self.nrows(),
            right.nrows()
        );
        let new_ncols = self.ncols().checked_add(right.ncols()).ok_or(
            // The true combined column count is exactly what overflows here, so
            // it cannot be reported without fabricating a value (a saturating
            // add would always read back as `usize::MAX`, which carries no
            // information about the actual operands). Report the current,
            // real shape of `self` instead.
            MatrixShapeError::ShapeOverflow {
                nrows: self.nrows(),
                ncols: self.ncols(),
            },
        )?;
        if checked_matrix_len(self.nrows(), new_ncols).is_none() {
            return Err(MatrixShapeError::ShapeOverflow {
                nrows: self.nrows(),
                ncols: new_ncols,
            });
        }
        self.data.extend_from_slice(right.as_col_major_slice());
        self.ncols = new_ncols;
        Ok(())
    }

    /// Borrow this matrix as an owned tenferro [`TypedTensor`].
    ///
    /// This clones the matrix buffer and preserves column-major layout. Use
    /// [`Matrix::into_typed_tensor`] when the matrix can be consumed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///
    /// let m = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 3.0, 2.0, 4.0]);
    /// let tensor = m.to_typed_tensor();
    /// assert_eq!(tensor.shape(), &[2, 2]);
    /// assert_eq!(tensor.as_slice()?, &[1.0, 3.0, 2.0, 4.0]);
    /// assert_eq!(m.as_col_major_slice(), &[1.0, 3.0, 2.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn to_typed_tensor(&self) -> TypedTensor<T>
    where
        T: TensorScalar,
    {
        TypedTensor::from_vec_col_major(vec![self.nrows, self.ncols], self.data.clone())
            .unwrap_or_else(|error| {
                crate::invariant_violated("validated matrix rejected by tenferro", error)
            })
    }

    /// Consume this matrix as a tenferro [`TypedTensor`] without cloning.
    ///
    /// The tensor shape is `[nrows, ncols]`, and the owned data remains in
    /// column-major layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///
    /// let m = Matrix::from_col_major_vec(2, 2, vec![1.0_f64, 3.0, 2.0, 4.0]);
    /// let tensor = m.into_typed_tensor();
    /// assert_eq!(tensor.shape(), &[2, 2]);
    /// assert_eq!(tensor.as_slice()?, &[1.0, 3.0, 2.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn into_typed_tensor(self) -> TypedTensor<T>
    where
        T: TensorScalar,
    {
        TypedTensor::from_vec_col_major(vec![self.nrows, self.ncols], self.data).unwrap_or_else(
            |error| crate::invariant_violated("validated matrix rejected by tenferro", error),
        )
    }

    /// Consume a rank-2 tenferro [`TypedTensor`] as a [`Matrix`].
    ///
    /// The input tensor must have shape `[nrows, ncols]` and an owned host
    /// buffer. The buffer is reused without cloning and interpreted as
    /// column-major matrix storage.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixTensorConversionError::Rank`] if the tensor is not
    /// rank-2, or [`MatrixTensorConversionError::HostBuffer`] if tenferro
    /// cannot export the tensor as an owned host buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro::TypedTensor;
    /// use tensor4all_tensorbackend::Matrix;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///
    /// let tensor = TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0])?;
    /// let m = Matrix::try_from_typed_tensor(tensor)?;
    /// assert_eq!(m.nrows(), 2);
    /// assert_eq!(m.ncols(), 2);
    /// assert_eq!(m[[0, 1]], 2.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_from_typed_tensor(
        tensor: TypedTensor<T>,
    ) -> std::result::Result<Self, MatrixTensorConversionError>
    where
        T: TensorScalar + Clone,
    {
        let (shape, data) = tensor.into_vec_col_major().map_err(|source| {
            MatrixTensorConversionError::HostBuffer {
                message: source.to_string(),
            }
        })?;
        if shape.len() != 2 {
            return Err(MatrixTensorConversionError::Rank { shape });
        }
        Ok(Self::from_col_major_vec(shape[0], shape[1], data))
    }

    fn offset(&self, row: usize, col: usize) -> usize {
        assert!(
            row < self.nrows,
            "matrix row index {row} out of bounds (bound: {})",
            self.nrows
        );
        assert!(
            col < self.ncols,
            "matrix column index {col} out of bounds (bound: {})",
            self.ncols
        );
        row + self.nrows * col
    }

    /// Number of rows
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

/// Compute the smallest eigenpair of a small Hermitian projected matrix.
///
/// This function validates that `matrix` is square, non-empty, and Hermitian
/// within `hermitian_tol`, symmetrizes accepted roundoff as `(A + A†) / 2`,
/// then calls tenferro's Hermitian eigendecomposition. It is intended for
/// Rayleigh-Ritz projected Krylov matrices, whose dimension is bounded by the
/// Krylov subspace size. It must not be used to materialize a full
/// tensor-network effective Hamiltonian.
///
/// # Arguments
/// * `matrix` - Small dense Hermitian matrix in column-major [`Matrix`] layout.
/// * `hermitian_tol` - Relative tolerance for `A[i, j] = conj(A[j, i])`,
///
///   applied as `hermitian_tol * max(1, |A[i,j]|, |A[j,i]|)`.
///   Typical values are `1e-12` for `f64`/`Complex64` projected matrices.
///
/// # Returns
/// The smallest real eigenvalue and the corresponding normalized eigenvector
/// coefficients.
///
/// # Errors
/// Returns [`HermitianEigenError`] if the matrix is empty, non-square,
/// non-Hermitian within `hermitian_tol`, or if the backend eigendecomposition
/// fails or returns an unexpected dtype/shape.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{lowest_hermitian_eigenpair, Matrix};
///
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 1.0, 1.0, 2.0]);
/// let pair = lowest_hermitian_eigenpair(&matrix, 1.0e-12).unwrap();
///
/// assert!((pair.eigenvalue - 1.0).abs() < 1.0e-12);
/// assert_eq!(pair.eigenvector.len(), 2);
/// ```
#[cfg(feature = "global-defaults")]
pub fn lowest_hermitian_eigenpair<T>(
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<HermitianEigenpair<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    lowest_from_decomposition(hermitian_eigendecomposition(matrix, hermitian_tol)?)
}

/// Compute the lowest Hermitian eigenpair on a caller-supplied context.
///
/// Same validation, kernel and result as `lowest_hermitian_eigenpair`, run in
/// `ctx` instead of the process-global context.
///
/// # Errors
///
/// Returns [`HermitianEigenError`] under the same conditions as
/// `lowest_hermitian_eigenpair`, or when `ctx` cannot provide its eager
/// runtime or session.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     lowest_hermitian_eigenpair_in, CpuBackend, CpuExecutionContext, Matrix,
/// };
///
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 1.0, 1.0, 2.0]);
/// let pair = lowest_hermitian_eigenpair_in(&ctx, &matrix, 1.0e-12).unwrap();
/// assert!((pair.eigenvalue - 1.0).abs() < 1.0e-12);
/// ```
pub fn lowest_hermitian_eigenpair_in<T>(
    ctx: &crate::context::CpuExecutionContext,
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<HermitianEigenpair<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    lowest_from_decomposition(hermitian_eigendecomposition_in(ctx, matrix, hermitian_tol)?)
}

fn lowest_from_decomposition<T>(
    decomp: HermitianEigendecomposition<T>,
) -> std::result::Result<HermitianEigenpair<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    let (min_col, eigenvalue) = decomp
        .eigenvalues
        .iter()
        .copied()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or(HermitianEigenError::Empty)?;

    let n = decomp.eigenvalues.len();
    let vector_data = decomp.eigenvectors.as_col_major_slice();
    let start = n * min_col;
    let eigenvector = vector_data[start..start + n].to_vec();

    Ok(HermitianEigenpair {
        eigenvalue,
        eigenvector,
    })
}

/// Compute all eigenpairs of a small Hermitian projected matrix.
///
/// This validates Hermitian structure and symmetrizes accepted roundoff before
/// calling the backend. It is meant for bounded Krylov/Rayleigh-Ritz matrices,
/// not full tensor-network materialization.
///
/// # Arguments
///
/// * `matrix` - Square Hermitian matrix in column-major [`Matrix`] layout.
/// * `hermitian_tol` - Relative tolerance for checking `A = A†`, applied per
///
///   entry pair with scale `max(1, |A[i,j]|, |A[j,i]|)`.
///
/// # Returns
///
/// All real eigenvalues and all eigenvectors of `matrix`.
///
/// # Errors
///
/// Returns [`HermitianEigenError`] if `matrix` is not square, is not Hermitian
/// within `hermitian_tol`, or the backend eigensolver fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{hermitian_eigendecomposition, Matrix};
///
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![3.0, 0.0, 0.0, 5.0]);
/// let decomp = hermitian_eigendecomposition(&matrix, 1.0e-12).unwrap();
/// assert_eq!(decomp.eigenvalues, vec![3.0, 5.0]);
/// assert_eq!(decomp.eigenvectors.as_col_major_slice().len(), 4);
/// ```
#[cfg(feature = "global-defaults")]
pub fn hermitian_eigendecomposition<T>(
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<HermitianEigendecomposition<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    hermitian_eigendecomposition_with(
        crate::context::default_context(),
        || {
            crate::default_eager_ctx().map_err(|source| HermitianEigenError::Backend {
                source: Box::new(source),
            })
        },
        matrix,
        hermitian_tol,
    )
}

/// Compute all eigenpairs of a small Hermitian projected matrix on a caller-supplied context.
///
/// Same validation, kernel and result as `hermitian_eigendecomposition`, run in
/// the engine and eager runtime of `ctx` instead of the process-global context.
///
/// # Errors
///
/// Returns [`HermitianEigenError`] under the same conditions as
/// `hermitian_eigendecomposition`, or when `ctx` cannot provide its eager
/// runtime or session.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{
///     hermitian_eigendecomposition_in, CpuBackend, CpuExecutionContext, Matrix,
/// };
///
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![3.0, 0.0, 0.0, 5.0]);
/// let decomp = hermitian_eigendecomposition_in(&ctx, &matrix, 1.0e-12).unwrap();
/// assert_eq!(decomp.eigenvalues, vec![3.0, 5.0]);
/// ```
pub fn hermitian_eigendecomposition_in<T>(
    ctx: &crate::context::CpuExecutionContext,
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<HermitianEigendecomposition<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    hermitian_eigendecomposition_with(
        ctx,
        || {
            ctx.eager_runtime()
                .map_err(|source| HermitianEigenError::Backend {
                    source: Box::new(source),
                })
        },
        matrix,
        hermitian_tol,
    )
}

/// Shared body: `eager_runtime` resolves the eager runtime of `ctx` after validation.
fn hermitian_eigendecomposition_with<T>(
    ctx: &crate::context::CpuExecutionContext,
    eager_runtime: impl FnOnce() -> std::result::Result<Arc<EagerRuntime>, HermitianEigenError>,
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<HermitianEigendecomposition<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    let matrix = validate_and_symmetrize_hermitian_matrix(matrix, hermitian_tol)?;

    let n = matrix.nrows();
    let input_tensor =
        T::into_tensor(vec![n, n], matrix.into_col_major_vec()).map_err(|source| {
            HermitianEigenError::Backend {
                source: Box::new(source),
            }
        })?;
    let eager_ctx = eager_runtime()?;
    let input =
        eager_ctx
            .constant_from(input_tensor)
            .map_err(|source| HermitianEigenError::Backend {
                source: Box::new(source),
            })?;
    // One entry on the context's engine: the eager session runs the
    // decomposition and the same engine materializes both results.
    let (values, vectors) = ctx
        .with_session(|engine| {
            eager_ctx.with_eager_session(engine, |session| {
                let Eigh { values, vectors } = session.eigh(&input)?;
                Ok::<_, tenferro_ad::Error>((
                    session.duplicate_value(&values)?,
                    session.duplicate_value(&vectors)?,
                ))
            })
        })
        .map_err(|source| HermitianEigenError::Backend {
            source: Box::new(source),
        })?
        .map_err(|source| HermitianEigenError::Backend {
            source: Box::new(source),
        })?;

    let (values_shape, eigenvalues) = T::eigenvalues_from_tensor(values, hermitian_tol)?;
    ensure_eigh_shape("eigenvalues", &values_shape, &[n])?;
    let vectors = typed_eigh_output::<T>("eigenvectors", vectors)?;
    ensure_eigh_shape("eigenvectors", vectors.shape(), &[n, n])?;

    Ok(HermitianEigendecomposition {
        eigenvalues,
        eigenvectors: Matrix::from_col_major_vec(
            n,
            n,
            vectors
                .as_slice()
                .map_err(|source| HermitianEigenError::Backend {
                    source: Box::new(source),
                })?
                .to_vec(),
        ),
    })
}

/// Compute the first column of `exp(exponent * A)` for a small Hermitian matrix.
///
/// Krylov exponential routines use this for the projected matrix action on the
/// first basis vector. The returned coefficients are complex even when `A` is
/// real because real-time evolution has complex phases.
///
/// # Arguments
///
/// * `matrix` - Square Hermitian matrix in column-major [`Matrix`] layout.
/// * `exponent` - Scalar multiplier in `exp(exponent * A)`.
/// * `hermitian_tol` - Relative tolerance for checking `A = A†`; accepted
///
///   roundoff is symmetrized before eigensolving.
///
/// # Returns
///
/// The first column of the matrix exponential.
///
/// # Errors
///
/// Returns [`HermitianEigenError`] if Hermitian validation or eigensolving
/// fails.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_tensorbackend::{hermitian_exponential_first_column, Matrix};
///
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![1.0, 0.0, 0.0, 2.0]);
/// let column = hermitian_exponential_first_column(
///     &matrix,
///     Complex64::new(0.0, -0.5),
///     1.0e-12,
/// ).unwrap();
/// let expected = Complex64::new(0.5_f64.cos(), -0.5_f64.sin());
/// assert!((column[0] - expected).norm() < 1.0e-12);
/// assert!(column[1].norm() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn hermitian_exponential_first_column<T>(
    matrix: &Matrix<T>,
    exponent: Complex64,
    hermitian_tol: f64,
) -> std::result::Result<Vec<Complex64>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    exponential_first_column_from_decomposition(
        hermitian_eigendecomposition(matrix, hermitian_tol)?,
        exponent,
    )
}

/// Compute the first column of `exp(exponent * A)` on a caller-supplied context.
///
/// Same validation, kernel and result as `hermitian_exponential_first_column`,
/// run in `ctx` instead of the process-global context.
///
/// # Errors
///
/// Returns [`HermitianEigenError`] under the same conditions as
/// `hermitian_exponential_first_column`, or when `ctx` cannot provide its
/// eager runtime or session.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tensor4all_tensorbackend::{
///     hermitian_exponential_first_column_in, CpuBackend, CpuExecutionContext, Matrix,
/// };
///
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let matrix = Matrix::from_col_major_vec(2, 2, vec![1.0, 0.0, 0.0, 2.0]);
/// let column = hermitian_exponential_first_column_in(
///     &ctx,
///     &matrix,
///     Complex64::new(0.0, -0.5),
///     1.0e-12,
/// )
/// .unwrap();
/// let expected = Complex64::new(0.5_f64.cos(), -0.5_f64.sin());
/// assert!((column[0] - expected).norm() < 1.0e-12);
/// ```
pub fn hermitian_exponential_first_column_in<T>(
    ctx: &crate::context::CpuExecutionContext,
    matrix: &Matrix<T>,
    exponent: Complex64,
    hermitian_tol: f64,
) -> std::result::Result<Vec<Complex64>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    exponential_first_column_from_decomposition(
        hermitian_eigendecomposition_in(ctx, matrix, hermitian_tol)?,
        exponent,
    )
}

fn exponential_first_column_from_decomposition<T>(
    decomp: HermitianEigendecomposition<T>,
    exponent: Complex64,
) -> std::result::Result<Vec<Complex64>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    let n = decomp.eigenvalues.len();
    let vectors = decomp.eigenvectors.as_col_major_slice();
    let mut result = vec![Complex64::new(0.0, 0.0); n];

    for col in 0..n {
        let lambda = decomp.eigenvalues[col];
        let phase = (exponent * lambda).exp();
        let first_component = T::to_complex64(vectors[col * n]).conj();
        for row in 0..n {
            result[row] += T::to_complex64(vectors[row + col * n]) * phase * first_component;
        }
    }

    Ok(result)
}

fn validate_and_symmetrize_hermitian_matrix<T>(
    matrix: &Matrix<T>,
    hermitian_tol: f64,
) -> std::result::Result<Matrix<T>, HermitianEigenError>
where
    T: HermitianEigenScalar,
{
    if !hermitian_tol.is_finite() || hermitian_tol < 0.0 {
        return Err(HermitianEigenError::InvalidTolerance {
            tolerance: hermitian_tol,
        });
    }
    if matrix.nrows() != matrix.ncols() {
        return Err(HermitianEigenError::NonSquare {
            nrows: matrix.nrows(),
            ncols: matrix.ncols(),
        });
    }
    if matrix.nrows() == 0 {
        return Err(HermitianEigenError::Empty);
    }

    let n = matrix.nrows();
    let mut data = matrix.as_col_major_slice().to_vec();
    for col in 0..matrix.ncols() {
        for row in 0..=col {
            let row_col = matrix[[row, col]];
            let col_row = matrix[[col, row]];
            let difference = T::hermitian_difference(row_col, col_row);
            let tolerance = hermitian_tol * T::hermitian_scale(row_col, col_row);
            if difference > tolerance {
                return Err(HermitianEigenError::NonHermitian {
                    row,
                    col,
                    difference,
                    tolerance,
                });
            }
            let (row_col, col_row) = T::symmetrized_hermitian_pair(row_col, col_row);
            data[row + n * col] = row_col;
            data[col + n * row] = col_row;
        }
    }
    Ok(Matrix::from_col_major_vec(n, n, data))
}

fn typed_eigh_output<T>(
    output: &'static str,
    tensor: Tensor,
) -> std::result::Result<TypedTensor<T>, HermitianEigenError>
where
    T: TensorScalar,
{
    let actual = tensor.dtype();
    T::into_typed(tensor).map_err(|_| HermitianEigenError::DType {
        output,
        expected: format!("{:?}", T::dtype()),
        actual: format!("{actual:?}"),
    })
}

fn ensure_eigh_shape(
    output: &'static str,
    actual: &[usize],
    expected: &[usize],
) -> std::result::Result<(), HermitianEigenError> {
    if actual != expected {
        return Err(HermitianEigenError::Shape {
            output,
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

impl<T: Clone> Matrix<T> {
    /// Create a new matrix filled with a constant value.
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let m = Matrix::from_elem(2, 3, 7.0);
    /// assert_eq!(m[[0, 0]], 7.0);
    /// assert_eq!(m[[1, 2]], 7.0);
    /// ```
    pub fn from_elem(nrows: usize, ncols: usize, elem: T) -> Self {
        let len = checked_matrix_len(nrows, ncols);
        assert!(
            len.is_some(),
            "matrix shape product overflow: {nrows} rows * {ncols} columns"
        );
        let len = len.unwrap_or(0);
        Self {
            data: vec![elem; len],
            nrows,
            ncols,
        }
    }
}

impl<T: Clone + Zero> Matrix<T> {
    /// Fallibly create a zero-filled matrix after checked shape validation.
    ///
    /// # Errors
    /// Returns [`MatrixShapeError::ShapeOverflow`] when the shape overflows
    /// `usize` or an extent exceeds `isize::MAX`.
    pub fn try_zeros(nrows: usize, ncols: usize) -> std::result::Result<Self, MatrixShapeError> {
        let len = checked_matrix_len(nrows, ncols)
            .ok_or(MatrixShapeError::ShapeOverflow { nrows, ncols })?;
        Self::try_from_col_major_vec(nrows, ncols, vec![T::zero(); len])
    }

    /// Create a zeros matrix
    ///
    /// # Panics
    ///
    /// Panics if `nrows * ncols` overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_tensorbackend::Matrix;
    ///
    /// let m = Matrix::<f64>::zeros(2, 3);
    /// assert_eq!(m.nrows(), 2);
    /// assert_eq!(m.ncols(), 3);
    /// assert_eq!(m[[0, 0]], 0.0);
    /// assert_eq!(m[[1, 2]], 0.0);
    /// ```
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        let len = checked_matrix_len(nrows, ncols);
        assert!(
            len.is_some(),
            "matrix shape product overflow: {nrows} rows * {ncols} columns"
        );
        let len = len.unwrap_or(0);
        Self {
            data: vec![T::zero(); len],
            nrows,
            ncols,
        }
    }
}

impl<T> Index<[usize; 2]> for Matrix<T> {
    type Output = T;

    fn index(&self, idx: [usize; 2]) -> &Self::Output {
        &self.data[self.offset(idx[0], idx[1])]
    }
}

impl<T> IndexMut<[usize; 2]> for Matrix<T> {
    fn index_mut(&mut self, idx: [usize; 2]) -> &mut Self::Output {
        let offset = self.offset(idx[0], idx[1]);
        &mut self.data[offset]
    }
}

/// Create a matrix from a 2D vector, returning an error for ragged rows.
///
/// Each inner `Vec` is one row. The resulting matrix is stored internally in
/// column-major order.
///
/// # Errors
///
/// Returns [`MatrixShapeError::RaggedRows`] when any row has a different length
/// than the first row.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::try_from_vec2d;
///
/// let m = try_from_vec2d(vec![
///     vec![1.0, 2.0],
///     vec![3.0, 4.0],
/// ])?;
/// assert_eq!(m.nrows(), 2);
/// assert_eq!(m.ncols(), 2);
/// assert_eq!(m[[0, 1]], 2.0);
/// assert_eq!(m[[1, 0]], 3.0);
/// # Ok::<(), tensor4all_tensorbackend::MatrixShapeError>(())
/// ```
pub fn try_from_vec2d<T: Clone + Zero>(
    data: Vec<Vec<T>>,
) -> std::result::Result<Matrix<T>, MatrixShapeError> {
    let nrows = data.len();
    let ncols = data.first().map_or(0, Vec::len);
    for (row, values) in data.iter().enumerate() {
        let actual = values.len();
        if actual != ncols {
            return Err(MatrixShapeError::RaggedRows {
                row,
                expected: ncols,
                actual,
            });
        }
    }
    let mut m = Matrix::zeros(nrows, ncols);
    for j in 0..ncols {
        for i in 0..nrows {
            m[[i, j]] = data[i][j].clone();
        }
    }
    Ok(m)
}

/// Create a matrix from a rectangular 2D vector.
///
/// Each inner `Vec` is one row. The resulting matrix is stored internally in
/// column-major order.
///
/// # Panics
///
/// Panics if the row lengths are not all equal or if the rectangular shape's
/// element count overflows `usize`. Use [`try_from_vec2d`] when row-shaped
/// input comes from users, files, or other fallible boundaries to receive a
/// typed error for ragged rows.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::from_vec2d;
///
/// let m = from_vec2d(vec![
///     vec![1.0, 2.0],
///     vec![3.0, 4.0],
/// ]);
/// assert_eq!(m.nrows(), 2);
/// assert_eq!(m.ncols(), 2);
/// assert_eq!(m[[0, 1]], 2.0);
/// assert_eq!(m[[1, 0]], 3.0);
/// ```
pub fn from_vec2d<T: Clone + Zero>(data: Vec<Vec<T>>) -> Matrix<T> {
    let result = try_from_vec2d(data);
    let error_message = match &result {
        Ok(_) => String::new(),
        Err(error) => error.to_string(),
    };
    assert!(result.is_ok(), "{error_message}");
    match result {
        Ok(matrix) => matrix,
        Err(_) => Matrix {
            data: Vec::new(),
            nrows: 0,
            ncols: 0,
        },
    }
}

/// Get a submatrix by selecting specific rows and columns.
///
/// # Panics
///
/// Panics if any row is not less than `m.nrows()` or any column is not less
/// than `m.ncols()`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, submatrix};
///
/// let m = from_vec2d(vec![
///     vec![1.0, 2.0, 3.0],
///     vec![4.0, 5.0, 6.0],
///     vec![7.0, 8.0, 9.0],
/// ]);
/// let sub = submatrix(&m, &[0, 2], &[1, 2]);
/// assert_eq!(sub.nrows(), 2);
/// assert_eq!(sub.ncols(), 2);
/// assert_eq!(sub[[0, 0]], 2.0); // m[0, 1]
/// assert_eq!(sub[[1, 1]], 9.0); // m[2, 2]
/// ```
pub fn submatrix<T: Clone + Zero>(m: &Matrix<T>, rows: &[usize], cols: &[usize]) -> Matrix<T> {
    assert!(
        rows.iter().all(|&row| row < m.nrows),
        "submatrix row index out of bounds"
    );
    assert!(
        cols.iter().all(|&col| col < m.ncols),
        "submatrix column index out of bounds"
    );

    let mut data = Vec::with_capacity(rows.len() * cols.len());
    let source = m.as_col_major_slice();
    for &col in cols {
        let col_start = col * m.nrows;
        for &row in rows {
            let offset = col_start + row;
            // SAFETY: rows and cols are range-checked above, and Matrix stores
            // exactly nrows * ncols values in column-major order.
            data.push(unsafe { source.get_unchecked(offset).clone() });
        }
    }
    Matrix::from_col_major_vec(rows.len(), cols.len(), data)
}

/// Swap two rows in a matrix in-place.
///
/// No-op if `a == b`, after validating that the index exists.
///
/// # Errors
///
/// Returns [`MatrixShapeError::RowIndexOutOfBounds`] if either index is not
/// less than `m.nrows()`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, swap_rows};
///
/// let mut m = from_vec2d(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
/// swap_rows(&mut m, 0, 1).unwrap();
/// assert_eq!(m[[0, 0]], 3.0);
/// assert_eq!(m[[1, 0]], 1.0);
/// ```
pub fn swap_rows<T>(m: &mut Matrix<T>, a: usize, b: usize) -> Result<(), MatrixShapeError> {
    for index in [a, b] {
        if index >= m.nrows {
            return Err(MatrixShapeError::RowIndexOutOfBounds {
                index,
                nrows: m.nrows,
            });
        }
    }
    if a == b {
        return Ok(());
    }
    let nrows = m.nrows;
    let ncols = m.ncols;
    let data = m.as_col_major_mut_slice();
    for j in 0..ncols {
        data.swap(a + nrows * j, b + nrows * j);
    }
    Ok(())
}

/// Swap two columns in a matrix in-place.
///
/// No-op if `a == b`, after validating that the index exists.
///
/// # Errors
///
/// Returns [`MatrixShapeError::ColumnIndexOutOfBounds`] if either index is not
/// less than `m.ncols()`.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, swap_cols};
///
/// let mut m = from_vec2d(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
/// swap_cols(&mut m, 0, 1).unwrap();
/// assert_eq!(m[[0, 0]], 2.0);
/// assert_eq!(m[[0, 1]], 1.0);
/// ```
pub fn swap_cols<T>(m: &mut Matrix<T>, a: usize, b: usize) -> Result<(), MatrixShapeError> {
    for index in [a, b] {
        if index >= m.ncols {
            return Err(MatrixShapeError::ColumnIndexOutOfBounds {
                index,
                ncols: m.ncols,
            });
        }
    }
    if a == b {
        return Ok(());
    }
    let nrows = m.nrows;
    let start_a = nrows * a;
    let start_b = nrows * b;
    let data = m.as_col_major_mut_slice();
    if start_a < start_b {
        let (left, right) = data.split_at_mut(start_b);
        left[start_a..start_a + nrows].swap_with_slice(&mut right[..nrows]);
    } else {
        let (left, right) = data.split_at_mut(start_a);
        right[..nrows].swap_with_slice(&mut left[start_b..start_b + nrows]);
    }
    Ok(())
}

/// Transpose the matrix, preserving its column-major layout.
///
/// Uses 16-by-16 cache tiles for square/wide matrices with more than 4096
/// elements. Tall inputs use contiguous reads up to 2 MiB of payload, then
/// 16-by-4 tiles; small inputs keep the simple traversal and single-axis
/// inputs clone their flat buffer. Thresholds were measured on the recorded
/// transpose ladder and rrLU orientation conversions.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, transpose};
///
/// let m = from_vec2d(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
/// let mt = transpose(&m);
/// assert_eq!(mt.nrows(), 3);
/// assert_eq!(mt.ncols(), 2);
/// assert_eq!(mt[[0, 0]], 1.0);
/// assert_eq!(mt[[2, 1]], 6.0);
/// ```
pub fn transpose<T: Clone + Zero>(m: &Matrix<T>) -> Matrix<T> {
    if m.nrows <= 1 || m.ncols <= 1 {
        return Matrix {
            data: m.data.clone(),
            nrows: m.ncols,
            ncols: m.nrows,
        };
    }
    // Small inputs favor the original contiguous-read traversal.
    // Threshold and tile selection: benchmarks/results/2026-10-07-matrix-transpose.md.
    if m.data.len() <= 4096 {
        return transpose_simple(m);
    }
    if std::mem::needs_drop::<T>() {
        transpose_blocked::<T, true>(m)
    } else {
        transpose_blocked::<T, false>(m)
    }
}

#[inline(never)]
fn transpose_simple<T: Clone + Zero>(m: &Matrix<T>) -> Matrix<T> {
    let mut result = Matrix::zeros(m.ncols, m.nrows);
    for j in 0..m.ncols {
        for i in 0..m.nrows {
            result[[j, i]] = m[[i, j]].clone();
        }
    }
    result
}

// Initialized slots are tracked only for types with destructors, preserving
// the public Clone contract if cloning unwinds partway through a tile. Numeric
// monomorphizations have no bitmap allocation or per-element bookkeeping.
struct TransposeBuffer<T, const TRACK_DROPS: bool> {
    values: Vec<std::mem::MaybeUninit<T>>,
    initialized: Vec<bool>,
}

impl<T, const TRACK_DROPS: bool> TransposeBuffer<T, TRACK_DROPS> {
    fn new(len: usize) -> Self {
        let mut values = Vec::with_capacity(len);
        values.resize_with(len, std::mem::MaybeUninit::uninit);
        Self {
            values,
            initialized: if TRACK_DROPS {
                vec![false; len]
            } else {
                Vec::new()
            },
        }
    }

    // SAFETY: Every slot must hold one initialized T before calling this.
    unsafe fn into_initialized(mut self) -> Vec<T> {
        let mut values = std::mem::ManuallyDrop::new(std::mem::take(&mut self.values));
        self.initialized.clear();
        // SAFETY: The caller initialized every slot. MaybeUninit<T> and T have
        // identical layout; ownership of this exact allocation is transferred
        // once, with unchanged length/capacity. The guard now owns no values.
        unsafe {
            Vec::from_raw_parts(
                values.as_mut_ptr().cast::<T>(),
                values.len(),
                values.capacity(),
            )
        }
    }
}

impl<T, const TRACK_DROPS: bool> Drop for TransposeBuffer<T, TRACK_DROPS> {
    fn drop(&mut self) {
        for (slot, initialized) in self.values.iter_mut().zip(&self.initialized) {
            if *initialized {
                // SAFETY: A flag is set only after the matching slot is written.
                // This guard owns the allocation and drops each live slot once.
                unsafe { slot.assume_init_drop() };
            }
        }
    }
}

#[inline(never)]
fn transpose_blocked<T: Clone, const TRACK_DROPS: bool>(m: &Matrix<T>) -> Matrix<T> {
    const TILE: usize = 16;
    const TALL_LINEAR_BYTES: usize = 2 * 1024 * 1024;
    let mut output = TransposeBuffer::<T, TRACK_DROPS>::new(m.data.len());
    if m.nrows > m.ncols
        && m.data.len().saturating_mul(std::mem::size_of::<T>()) <= TALL_LINEAR_BYTES
    {
        // Tall matrices favor contiguous source-column reads. Use the same
        // fully-written buffer without an otherwise redundant zero fill.
        for j in 0..m.ncols {
            for i in 0..m.nrows {
                let index = j + m.ncols * i;
                output.values[index].write(m[[i, j]].clone());
                if TRACK_DROPS {
                    output.initialized[index] = true;
                }
            }
        }
    } else {
        let column_tile = if m.nrows > m.ncols { 4 } else { TILE };
        for i0 in (0..m.nrows).step_by(TILE) {
            for j0 in (0..m.ncols).step_by(column_tile) {
                let i_end = i0.saturating_add(TILE).min(m.nrows);
                let j_end = j0.saturating_add(column_tile).min(m.ncols);
                for i in i0..i_end {
                    let column = &mut output.values[i * m.ncols..(i + 1) * m.ncols];
                    for (j, slot) in column.iter_mut().enumerate().take(j_end).skip(j0) {
                        slot.write(m.data[j * m.nrows + i].clone());
                        if TRACK_DROPS {
                            output.initialized[i * m.ncols + j] = true;
                        }
                    }
                }
            }
        }
    }
    // SAFETY: Matrix construction validates rows*cols == data.len(). The tile
    // ranges (or source-column traversal) partition all rows and columns;
    // each output slot j + cols*i has
    // been written exactly once, including partial tiles at both boundaries.
    let data = unsafe { output.into_initialized() };
    Matrix {
        data,
        nrows: m.ncols,
        ncols: m.nrows,
    }
}

/// Find the position and value of the maximum absolute value in a submatrix.
///
/// Searches within the rectangular region defined by `rows x cols` ranges.
/// Returns `(row, col, value)` of the element with the largest `|value|^2`.
///
/// # Panics
///
/// Panics if either range is empty or either end is out of bounds (`rows.end > a.nrows()` or `cols.end > a.ncols()`).
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, submatrix_argmax};
///
/// let m = from_vec2d(vec![
///     vec![1.0_f64, 2.0, 3.0],
///     vec![4.0, 9.0, 6.0],
///     vec![7.0, 8.0, 5.0],
/// ]);
/// let (row, col, val) = submatrix_argmax(&m, 0..3, 0..3);
/// assert_eq!(row, 1);
/// assert_eq!(col, 1);
/// assert_eq!(val, 9.0);
/// ```
#[inline]
pub fn submatrix_argmax<T: MatrixScalar>(
    a: &Matrix<T>,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) -> (usize, usize, T) {
    assert!(!rows.is_empty(), "rows must not be empty");
    assert!(!cols.is_empty(), "cols must not be empty");
    assert!(rows.end <= a.nrows, "row range out of bounds");
    assert!(cols.end <= a.ncols, "column range out of bounds");

    let data = a.as_col_major_slice();
    let first_offset = rows.start + a.nrows * cols.start;
    // SAFETY: the non-empty ranges are checked against the matrix shape above.
    let first = unsafe { *data.get_unchecked(first_offset) };
    let mut max_val: f64 = first.matrix_abs_sq();
    let mut max_row = rows.start;
    let mut max_col = cols.start;
    let row_start = rows.start;
    let row_end = rows.end;
    let col_start = cols.start;
    let col_end = cols.end;

    for c in col_start..col_end {
        let col_offset = a.nrows * c;
        for r in row_start..row_end {
            let offset = col_offset + r;
            // SAFETY: row and column loops stay within the checked ranges.
            let value = unsafe { *data.get_unchecked(offset) };
            let val: f64 = value.matrix_abs_sq();
            if val > max_val {
                max_val = val;
                max_row = r;
                max_col = c;
            }
        }
    }

    if !max_val.is_finite() || max_val < f64::MIN_POSITIVE {
        return submatrix_argmax_extreme(a, &rows, &cols);
    }

    let max_offset = max_row + a.nrows * max_col;
    // SAFETY: max_row/max_col were selected from the checked ranges.
    (max_row, max_col, unsafe { *data.get_unchecked(max_offset) })
}

#[cold]
#[inline(never)]
fn submatrix_argmax_extreme<T: MatrixScalar>(
    a: &Matrix<T>,
    rows: &std::ops::Range<usize>,
    cols: &std::ops::Range<usize>,
) -> (usize, usize, T) {
    let data = a.as_col_major_slice();
    let first_offset = rows.start + a.nrows * cols.start;
    // SAFETY: the public entry checked the non-empty ranges against the matrix.
    let first = unsafe { *data.get_unchecked(first_offset) };
    let mut stable_value = first;
    let mut stable_sq = first.matrix_abs_sq();
    let mut stable_row = rows.start;
    let mut stable_col = cols.start;
    for c in cols.start..cols.end {
        let col_offset = a.nrows * c;
        for r in rows.start..rows.end {
            let offset = col_offset + r;
            // SAFETY: the public entry checked these ranges against the matrix.
            let value = unsafe { *data.get_unchecked(offset) };
            let value_sq = value.matrix_abs_sq();
            if value.matrix_abs_sq_is_greater(value_sq, stable_value, stable_sq, f64::MIN_POSITIVE)
            {
                stable_value = value;
                stable_sq = value_sq;
                stable_row = r;
                stable_col = c;
            }
        }
    }
    (stable_row, stable_col, stable_value)
}

/// BLAS-backed matrix multiplication dispatch.
///
/// Implemented for all scalar types supported by tenferro einsum
/// (f64, f32, Complex64, Complex32). This trait is sealed — external
/// types cannot implement it.
pub trait BlasMul: Sized {
    #[cfg(feature = "global-defaults")]
    #[doc(hidden)]
    fn blas_mat_mul(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>>;

    #[cfg(feature = "global-defaults")]
    #[doc(hidden)]
    fn blas_mat_mul_owned(a: Matrix<Self>, b: Matrix<Self>) -> Result<Matrix<Self>>;

    /// Matrix multiplication `A * B` on a caller-held engine.
    ///
    /// Same kernel, validation and result container as [`BlasMul::blas_mat_mul`],
    /// entered through the given engine instead of the process-global context.
    #[doc(hidden)]
    fn blas_mat_mul_in(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>>;
}

/// Multiply an owned operand pair on the process-global context.
#[cfg(feature = "global-defaults")]
fn dot_general_matrices<T>(
    a_tensor: Tensor,
    b_tensor: Tensor,
    m: usize,
    n: usize,
    expected_len: usize,
) -> Result<Matrix<T>>
where
    T: TensorScalar,
{
    use crate::context::with_default_session;
    use tenferro::CoreOps;

    let c = with_default_session(|session| a_tensor.matmul(&b_tensor, session))
        .context("matrix multiplication failed")?;
    dot_general_matrices_from::<T>(c, m, n, expected_len)
}

/// Dispatch `a * b` from borrowed operands without copying either buffer.
///
/// Both operands enter the engine as [`TensorRead::View`] over the matrix
/// buffers, so the engine reads them in place instead of staging an owned copy.
fn dot_general_borrowed<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
    m: usize,
    n: usize,
) -> tenferro_tensor::Result<Tensor>
where
    T: TensorScalar,
{
    use tenferro_tensor::validate::matmul_config_for_shapes;
    use tenferro_tensor::{TensorRead, TypedTensorView};

    let k = a.ncols();
    let config = matmul_config_for_shapes("matmul", &[m, k], &[b.nrows(), n])?;
    let lhs = T::tensor_view(TypedTensorView::from_col_major(
        &[m, k],
        a.as_col_major_slice(),
    )?);
    let rhs = T::tensor_view(TypedTensorView::from_col_major(
        &[b.nrows(), n],
        b.as_col_major_slice(),
    )?);
    session.dot_general_read(
        TensorRead::from_view(lhs),
        TensorRead::from_view(rhs),
        &config,
    )
}

/// Multiply `a * B` on the caller's engine, where `B` is a `b_rows x b_cols`
/// column-major block stored with leading dimension `b_ld` (column `j` starts
/// at `b[j * b_ld]`).
///
/// The right operand enters the engine as a strided borrowed view, so a block
/// that lives inside a larger padded buffer (the incremental-QR growth
/// workspace) is read in place instead of being compacted first. The product
/// equals [`mat_mul`] on the compacted block bit for bit (the engine consumes
/// the view's strides directly).
#[cfg(feature = "global-defaults")] // only caller: the incremental-QR state
pub(crate) fn mat_mul_strided_rhs_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &[T],
    b_rows: usize,
    b_cols: usize,
    b_ld: usize,
) -> Result<Matrix<T>>
where
    T: TensorScalar,
{
    use tenferro_tensor::validate::matmul_config_for_shapes;
    use tenferro_tensor::{TensorRead, TypedTensorView};

    let m = a.nrows();
    let k = a.ncols();
    ensure!(
        b_rows == k,
        "matrix dimensions must agree for multiplication: left is {m}x{k}, right is {b_rows}x{b_cols}"
    );
    ensure!(
        b_ld >= b_rows,
        "strided right operand leading dimension {b_ld} is smaller than its row count {b_rows}"
    );
    let reach = match b_cols.checked_sub(1) {
        Some(last) => last
            .checked_mul(b_ld)
            .and_then(|offset| offset.checked_add(b_rows))
            .ok_or_else(|| anyhow::anyhow!("strided right operand extent overflows usize"))?,
        None => 0,
    };
    ensure!(
        reach <= b.len(),
        "strided right operand reaches {reach} values but the buffer holds {}",
        b.len()
    );
    let ld = isize::try_from(b_ld)
        .map_err(|_| anyhow::anyhow!("strided right operand leading dimension overflows isize"))?;
    let expected_len = m.checked_mul(b_cols).ok_or_else(|| {
        anyhow::anyhow!("matrix multiplication output shape {m}x{b_cols} overflows usize")
    })?;

    let c = (|| {
        let config = matmul_config_for_shapes("matmul", &[m, k], &[b_rows, b_cols])?;
        let lhs = T::tensor_view(TypedTensorView::from_col_major(
            &[m, k],
            a.as_col_major_slice(),
        )?);
        let rhs = T::tensor_view(TypedTensorView::from_slice(
            vec![b_rows, b_cols],
            vec![1, ld],
            0,
            b,
        )?);
        session.dot_general_read(
            TensorRead::from_view(lhs),
            TensorRead::from_view(rhs),
            &config,
        )
    })()
    .context("matrix multiplication failed")?;
    dot_general_matrices_from::<T>(c, m, b_cols, expected_len)
}

/// Validate and adopt one multiplication result, shared by both entries.
fn dot_general_matrices_from<T>(
    c: Tensor,
    m: usize,
    n: usize,
    expected_len: usize,
) -> Result<Matrix<T>>
where
    T: TensorScalar,
{
    let c = T::into_typed(c)
        .map_err(|error| anyhow::anyhow!("matrix multiplication returned wrong dtype: {error}"))?;
    let result = Matrix::try_from_typed_tensor(c)?;
    ensure!(
        result.nrows() == m && result.ncols() == n,
        "matrix multiplication returned shape {}x{} for expected shape {}x{}",
        result.nrows(),
        result.ncols(),
        m,
        n
    );
    ensure!(
        result.as_col_major_slice().len() == expected_len,
        "matrix multiplication returned {} values for expected shape {}x{}",
        result.as_col_major_slice().len(),
        m,
        n
    );
    Ok(result)
}

macro_rules! impl_blas_mul {
    ($($t:ty),*) => {
        $(
        impl BlasMul for $t {
            #[cfg(feature = "global-defaults")]
            fn blas_mat_mul(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>> {
                let m = a.nrows();
                let k = a.ncols();
                let n = b.ncols();
                ensure!(
                    b.nrows() == k,
                    "matrix dimensions must agree for multiplication: left is {}x{}, right is {}x{}",
                    m,
                    k,
                    b.nrows(),
                    n
                );
                // Reject an overflowing output element count before any tensor
                // conversion or backend call, matching the constructor contract.
                let expected_len = m.checked_mul(n).ok_or_else(|| {
                    anyhow::anyhow!(
                        "matrix multiplication output shape {m}x{n} overflows usize"
                    )
                })?;

                use crate::context::with_default_session;

                let c = with_default_session(|session| dot_general_borrowed(session, a, b, m, n))
                    .context("matrix multiplication failed")?;
                dot_general_matrices_from::<$t>(c, m, n, expected_len)
            }

            #[cfg(feature = "global-defaults")]
            fn blas_mat_mul_owned(a: Matrix<Self>, b: Matrix<Self>) -> Result<Matrix<Self>> {
                let m = a.nrows();
                let k = a.ncols();
                let n = b.ncols();
                ensure!(
                    b.nrows() == k,
                    "matrix dimensions must agree for multiplication: left is {}x{}, right is {}x{}",
                    m,
                    k,
                    b.nrows(),
                    n
                );
                let expected_len = m.checked_mul(n).ok_or_else(|| {
                    anyhow::anyhow!(
                        "matrix multiplication output shape {m}x{n} overflows usize"
                    )
                })?;

                let a_tensor: Tensor = a.into_typed_tensor().into();
                let b_tensor: Tensor = b.into_typed_tensor().into();
                dot_general_matrices::<$t>(a_tensor, b_tensor, m, n, expected_len)
            }

            fn blas_mat_mul_in(
                session: &mut dyn tenferro_tensor::Engine,
                a: &Matrix<Self>,
                b: &Matrix<Self>,
            ) -> Result<Matrix<Self>> {
                let m = a.nrows();
                let k = a.ncols();
                let n = b.ncols();
                ensure!(
                    b.nrows() == k,
                    "matrix dimensions must agree for multiplication: left is {}x{}, right is {}x{}",
                    m,
                    k,
                    b.nrows(),
                    n
                );
                let expected_len = m.checked_mul(n).ok_or_else(|| {
                    anyhow::anyhow!(
                        "matrix multiplication output shape {m}x{n} overflows usize"
                    )
                })?;

                let c = dot_general_borrowed(session, a, b, m, n)
                    .context("matrix multiplication failed")?;
                dot_general_matrices_from::<$t>(c, m, n, expected_len)
            }
        }
        )*
    };
}

impl_blas_mul!(f64, f32, num_complex::Complex64, num_complex::Complex32);

/// Scalar bound for dense backend matrix utilities.
///
/// This is the storage/linalg-layer scalar trait. Higher-level crates may
/// extend it with domain-specific methods, but matrix utilities only rely on
/// these algebraic operations and absolute-value comparisons.
pub trait MatrixScalar:
    Clone
    + Copy
    + Zero
    + One
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
    + Default
    + Send
    + Sync
    + BlasMul
    + 'static
{
    /// Squared absolute value as `f64`.
    fn matrix_abs_sq(self) -> f64;

    /// Absolute magnitude as `f64`.
    #[doc(hidden)]
    #[inline]
    fn matrix_abs_val(self) -> f64 {
        self.matrix_abs_sq().sqrt()
    }

    /// Compare absolute magnitudes. Built-in complex implementations use a
    /// scaled comparison so finite component magnitudes do not overflow.
    #[doc(hidden)]
    #[inline]
    fn matrix_abs_cmp(self, other: Self) -> Ordering {
        self.matrix_abs_val()
            .partial_cmp(&other.matrix_abs_val())
            .unwrap_or(Ordering::Equal)
    }

    /// Whether this value is greater under squared-magnitude ordering in the
    /// normal range, using a robust comparison when either key is exceptional.
    #[doc(hidden)]
    #[inline]
    fn matrix_abs_sq_is_greater(
        self,
        self_sq: f64,
        other: Self,
        other_sq: f64,
        min_positive: f64,
    ) -> bool {
        if self_sq.is_nan() || other_sq.is_nan() {
            return false;
        }
        if self_sq.is_finite()
            && self_sq >= min_positive
            && other_sq.is_finite()
            && other_sq >= min_positive
        {
            self_sq > other_sq
        } else {
            stable_matrix_abs_cmp(self, other).is_gt()
        }
    }

    /// Whether this value is greater under square-rooted squared-magnitude
    /// ordering in the normal range, using a robust comparison when either
    /// squared key is exceptional.
    #[doc(hidden)]
    #[inline]
    fn matrix_abs_val_is_greater(
        self,
        self_sq: f64,
        self_abs: f64,
        other: Self,
        other_sq: f64,
        other_abs: f64,
        min_positive: f64,
    ) -> bool {
        if self_sq.is_nan() || other_sq.is_nan() {
            return false;
        }
        if self_sq.is_finite()
            && self_sq >= min_positive
            && other_sq.is_finite()
            && other_sq >= min_positive
        {
            self_abs > other_abs
        } else {
            stable_matrix_abs_cmp(self, other).is_gt()
        }
    }

    /// Return the historical square-rooted squared magnitude in its normal
    /// range, and a stable magnitude when squaring lost range information.
    #[doc(hidden)]
    #[inline]
    fn matrix_abs_val_from_sq(self, squared: f64, min_positive: f64) -> f64 {
        if squared.is_finite() && squared >= min_positive {
            squared.sqrt()
        } else {
            self.matrix_abs_val()
        }
    }
}

#[cold]
#[inline(never)]
fn stable_matrix_abs_cmp<T: MatrixScalar>(a: T, b: T) -> Ordering {
    a.matrix_abs_cmp(b)
}

impl MatrixScalar for f64 {
    #[inline]
    fn matrix_abs_sq(self) -> f64 {
        self * self
    }

    #[inline]
    fn matrix_abs_val(self) -> f64 {
        self.abs()
    }

    #[inline]
    fn matrix_abs_cmp(self, other: Self) -> Ordering {
        self.abs()
            .partial_cmp(&other.abs())
            .unwrap_or(Ordering::Equal)
    }
}

impl MatrixScalar for f32 {
    #[inline]
    fn matrix_abs_sq(self) -> f64 {
        let value = self as f64;
        value * value
    }

    #[inline]
    fn matrix_abs_val(self) -> f64 {
        self.abs() as f64
    }

    #[inline]
    fn matrix_abs_cmp(self, other: Self) -> Ordering {
        self.abs()
            .partial_cmp(&other.abs())
            .unwrap_or(Ordering::Equal)
    }
}

impl MatrixScalar for Complex64 {
    #[inline]
    fn matrix_abs_sq(self) -> f64 {
        self.norm_sqr()
    }

    #[inline]
    fn matrix_abs_val(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    fn matrix_abs_cmp(self, other: Self) -> Ordering {
        complex_abs_cmp(self.re, self.im, other.re, other.im)
    }
}

impl MatrixScalar for Complex32 {
    #[inline]
    fn matrix_abs_sq(self) -> f64 {
        let real = self.re as f64;
        let imaginary = self.im as f64;
        real * real + imaginary * imaginary
    }

    #[inline]
    fn matrix_abs_val(self) -> f64 {
        (self.re as f64).hypot(self.im as f64)
    }

    #[inline]
    fn matrix_abs_cmp(self, other: Self) -> Ordering {
        complex_abs_cmp(
            self.re as f64,
            self.im as f64,
            other.re as f64,
            other.im as f64,
        )
    }
}

#[inline]
fn complex_abs_cmp(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> Ordering {
    let a_scale = a_re.abs().max(a_im.abs());
    let b_scale = b_re.abs().max(b_im.abs());

    match (a_scale.is_infinite(), b_scale.is_infinite()) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        (false, false) => {}
    }

    let Some(scale_order) = a_scale.partial_cmp(&b_scale) else {
        return Ordering::Equal;
    };
    if scale_order == Ordering::Equal {
        if a_scale == 0.0 {
            return Ordering::Equal;
        }
        let a_norm = (a_re / a_scale).hypot(a_im / a_scale);
        let b_norm = (b_re / b_scale).hypot(b_im / b_scale);
        return a_norm.partial_cmp(&b_norm).unwrap_or(Ordering::Equal);
    }

    if scale_order == Ordering::Greater {
        if b_scale == 0.0 {
            return Ordering::Greater;
        }
        let a_norm = (a_re / a_scale).hypot(a_im / a_scale);
        let b_norm = (b_re / b_scale).hypot(b_im / b_scale);
        a_norm
            .partial_cmp(&((b_scale / a_scale) * b_norm))
            .unwrap_or(Ordering::Equal)
    } else {
        if a_scale == 0.0 {
            return Ordering::Less;
        }
        let a_norm = (a_re / a_scale).hypot(a_im / a_scale);
        let b_norm = (b_re / b_scale).hypot(b_im / b_scale);
        ((a_scale / b_scale) * a_norm)
            .partial_cmp(&b_norm)
            .unwrap_or(Ordering::Equal)
    }
}

/// Matrix multiplication: A * B.
///
/// Uses BLAS-backed einsum via tenferro for high performance. Both operands are
/// read in place: they enter the engine as borrowed views, so no operand buffer
/// is copied (#1096). Use [`mat_mul_owned`] only when the caller owns the
/// matrices and prefers to hand over their buffers.
///
/// # Errors
///
/// Returns a [`MatrixMulError`] when `a.ncols() != b.nrows()`, when the
/// output element count overflows `usize`, when the backend multiplication
/// fails, or when the backend returns an unexpected dtype or shape.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, mat_mul};
///
/// let a = from_vec2d(vec![vec![1.0_f64, 2.0], vec![3.0, 4.0]]);
/// let b = from_vec2d(vec![vec![5.0, 6.0], vec![7.0, 8.0]]);
/// let c = mat_mul(&a, &b).unwrap();
/// assert!((c[[0, 0]] - 19.0).abs() < 1e-10);
/// assert!((c[[0, 1]] - 22.0).abs() < 1e-10);
/// assert!((c[[1, 0]] - 43.0).abs() < 1e-10);
/// assert!((c[[1, 1]] - 50.0).abs() < 1e-10);
/// ```
#[cfg(feature = "global-defaults")]
pub fn mat_mul<T: BlasMul>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, MatrixMulError> {
    T::blas_mat_mul(a, b).map_err(MatrixMulError::from)
}

/// Matrix multiplication: consume `A` and `B`, returning `A * B`.
///
/// Uses BLAS-backed einsum via tenferro. Compared with [`mat_mul`], this hands
/// the input matrix buffers to tenferro instead of borrowing them; neither
/// entry copies an operand, so ownership is the only difference.
///
/// # Errors
///
/// Returns a [`MatrixMulError`] when `a.ncols() != b.nrows()`, when the
/// output element count overflows `usize`, when the backend multiplication
/// fails, or when the backend returns an unexpected dtype or shape.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, mat_mul_owned};
///
/// let a = from_vec2d(vec![vec![1.0_f64, 2.0], vec![3.0, 4.0]]);
/// let b = from_vec2d(vec![vec![5.0, 6.0], vec![7.0, 8.0]]);
/// let c = mat_mul_owned(a, b).unwrap();
/// assert_eq!(c.as_col_major_slice(), &[19.0, 43.0, 22.0, 50.0]);
/// ```
#[cfg(feature = "global-defaults")]
pub fn mat_mul_owned<T: BlasMul>(a: Matrix<T>, b: Matrix<T>) -> Result<Matrix<T>, MatrixMulError> {
    T::blas_mat_mul_owned(a, b).map_err(MatrixMulError::from)
}

/// Matrix multiplication `A * B` on a caller-held engine.
///
/// Same kernel, shape validation and result container as `mat_mul`, entered through
/// the given session instead of the process-global one.
///
/// # Errors
///
/// Returns [`MatrixMulError`] when the shapes disagree or the engine operation fails.
///
/// # Examples
///
/// [`mat_mul_in`] is usually reached through
/// [`explicit::Session::mat_mul`](crate::explicit::Session::mat_mul), which holds the
/// session for the whole stage.
pub fn mat_mul_in<T: BlasMul>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
) -> Result<Matrix<T>, MatrixMulError> {
    T::blas_mat_mul_in(session, a, b).map_err(MatrixMulError::from)
}

/// Batched matrix multiplication for column-major matrices with one shared shape.
///
/// Computes `C[p] = A[p] * B[p]` for `batch` matrices. Each `A[p]` is an
/// `m x k` column-major matrix and each `B[p]` is a `k x n` column-major
/// matrix. The input buffers store complete matrices consecutively, and the
/// returned buffer stores `batch` consecutive `m x n` column-major outputs.
///
/// # Errors
///
/// Returns an error if the input buffer lengths do not match the declared
/// shapes or if the backend rejects the batched GEMM.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::batched_mat_mul_same_shape;
///
/// let a = vec![1.0_f64, 3.0, 2.0, 4.0];
/// let b = vec![5.0_f64, 7.0, 6.0, 8.0];
/// let out = batched_mat_mul_same_shape(1, 2, 2, 2, &a, &b).unwrap();
/// assert_eq!(out, vec![19.0, 43.0, 22.0, 50.0]);
/// ```
#[cfg(feature = "global-defaults")]
pub fn batched_mat_mul_same_shape<T>(
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a: &[T],
    b: &[T],
) -> Result<Vec<T>, MatrixMulError>
where
    T: tenferro::TensorScalar + Copy,
{
    batched_mat_mul_same_shape_owned(batch, m, k, n, a.to_vec(), b.to_vec())
}

/// Batched matrix multiplication while consuming column-major input buffers.
///
/// This is the owned-buffer counterpart of [`batched_mat_mul_same_shape`].
/// It avoids cloning the two input batches when callers have just built the
/// contiguous buffers for a backend call.
///
/// # Errors
///
/// Returns an error if the input buffer lengths do not match the declared
/// shapes or if the backend rejects the batched GEMM.
#[cfg(feature = "global-defaults")]
pub fn batched_mat_mul_same_shape_owned<T>(
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a: Vec<T>,
    b: Vec<T>,
) -> Result<Vec<T>, MatrixMulError>
where
    T: tenferro::TensorScalar + Copy,
{
    validate_batched_mat_mul_inputs(batch, m, k, n, a.len(), b.len())?;

    let a_tensor = T::into_tensor(vec![m, k, batch], a)
        .map_err(|error| MatrixMulError::from(anyhow::Error::new(error)))?;
    let b_tensor = T::into_tensor(vec![k, n, batch], b)
        .map_err(|error| MatrixMulError::from(anyhow::Error::new(error)))?;
    // CoreOps exposes rank-2 matmul but not arbitrary batched dot.
    // Keep one backend execution by expressing [m,k,b] × [k,n,b] as einsum.
    let c = crate::tenferro_bridge::einsum_native_tensors_owned(
        vec![(a_tensor, vec![0, 1, 2]), (b_tensor, vec![1, 3, 2])],
        &[0, 3, 2],
    )
    .context("batched matrix multiplication failed")?;
    let c = T::into_typed(c).map_err(|error| {
        MatrixMulError::from(anyhow::anyhow!(
            "batched matrix multiplication returned wrong dtype: {error}"
        ))
    })?;
    let (_shape, data) = c
        .into_vec_col_major()
        .map_err(|error| MatrixMulError::from(anyhow::Error::new(error)))?;
    let expected_len = batch
        .checked_mul(m)
        .and_then(|value| value.checked_mul(n))
        .ok_or_else(|| {
            MatrixMulError::from(anyhow::anyhow!(
                "batched matrix multiplication output shape overflows"
            ))
        })?;
    if data.len() != expected_len {
        return Err(MatrixMulError::from(anyhow::anyhow!(
            "batched matrix multiplication returned {} values for expected shape {}x{}x{}",
            data.len(),
            m,
            n,
            batch
        )));
    }
    Ok(data)
}

pub(crate) fn validate_batched_mat_mul_inputs(
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a_len: usize,
    b_len: usize,
) -> Result<()> {
    let expected_a_len = batch
        .checked_mul(m)
        .and_then(|value| value.checked_mul(k))
        .ok_or_else(|| anyhow::anyhow!("batched matrix multiplication left shape overflows"))?;
    let expected_b_len = batch
        .checked_mul(k)
        .and_then(|value| value.checked_mul(n))
        .ok_or_else(|| anyhow::anyhow!("batched matrix multiplication right shape overflows"))?;
    ensure!(
        a_len == expected_a_len,
        "batched matrix multiplication left buffer has length {}, expected {}",
        a_len,
        expected_a_len
    );
    ensure!(
        b_len == expected_b_len,
        "batched matrix multiplication right buffer has length {}, expected {}",
        b_len,
        expected_b_len
    );
    Ok(())
}

#[cfg(all(test, feature = "global-defaults"))]
mod tests;
