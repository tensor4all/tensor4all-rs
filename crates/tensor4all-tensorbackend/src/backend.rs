//! Backend dispatch helpers for linear algebra operations.
//!
//! This module keeps tensor4all's typed factorization entry points thin while
//! routing the actual work through the shared tenferro CPU backend.

use anyhow::{anyhow, Result};
use num_complex::{Complex32, Complex64, ComplexFloat};
use tenferro::{CoreOps, DType, Tensor, TensorScalar, TypedTensor};
use tenferro_linalg::{FullPivLu, LinalgOps, Qr, Svd};

#[cfg(feature = "global-defaults")]
use crate::context::with_default_session;
use crate::context::CpuExecutionContext;
use crate::matrix::Matrix;
use crate::{CompensatedSum, ScaledSumSquares};

mod src_inverse;
mod src_rank_deficient;
#[cfg(feature = "global-defaults")]
pub(crate) use src_inverse::inverse_adjoint_is_accurate;
pub use src_inverse::src_error_estimate_updated_in;
#[cfg(feature = "global-defaults")]
pub use src_rank_deficient::src_error_estimate_rank_deficient;
pub use src_rank_deficient::src_error_estimate_rank_deficient_in;
#[cfg(feature = "global-defaults")]
pub(crate) use src_rank_deficient::src_rank_tolerance;

/// Result of SVD decomposition `A = U * diag(S) * Vt`.
/// The singular values are stored in a real-valued typed tensor, even when the
/// input matrix is complex.
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{svd_backend_in, CpuBackend, CpuExecutionContext};
/// use tenferro::Tensor;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])?;
/// let result = ctx.with_session(|engine| svd_backend_in::<f64>(engine, a))??;
/// assert_eq!(result.u().shape(), &[2, 2]);
/// assert_eq!(result.s().shape(), &[2]);
/// assert_eq!(result.vt().shape(), &[2, 2]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct SvdResult<T: TensorScalar> {
    u: TypedTensor<T>,
    s: TypedTensor<T::Real>,
    vt: TypedTensor<T>,
}

/// Result of complete-pivoting LU decomposition `P A Q^T = L U`.
/// The parity output from tenferro is intentionally omitted because current
/// tensor4all callers only need the permutation matrices and the upper
/// triangular factor for pivot selection.
#[derive(Debug)]
pub struct FullPivLuResult<T: TensorScalar> {
    p: TypedTensor<T>,
    l: TypedTensor<T>,
    u: TypedTensor<T>,
    q: TypedTensor<T>,
}

fn clone_linalg_tensor<T: TensorScalar>(tensor: &TypedTensor<T>) -> TypedTensor<T> {
    tensor.duplicate().unwrap_or_else(|error| {
        crate::invariant_violated("linalg result duplication failed", error)
    })
}

impl<T: TensorScalar> SvdResult<T> {
    /// Borrow the left singular vectors.
    pub fn u(&self) -> &TypedTensor<T> {
        &self.u
    }

    /// Borrow the singular values.
    pub fn s(&self) -> &TypedTensor<T::Real> {
        &self.s
    }

    /// Borrow the transposed right singular vectors.
    pub fn vt(&self) -> &TypedTensor<T> {
        &self.vt
    }

    /// Consume the decomposition into `(U, S, Vt)`.
    pub fn into_parts(self) -> (TypedTensor<T>, TypedTensor<T::Real>, TypedTensor<T>) {
        (self.u, self.s, self.vt)
    }
}

impl<T: TensorScalar> FullPivLuResult<T> {
    /// Borrow the left permutation matrix.
    pub fn p(&self) -> &TypedTensor<T> {
        &self.p
    }

    /// Borrow the lower triangular factor.
    pub fn l(&self) -> &TypedTensor<T> {
        &self.l
    }

    /// Borrow the upper triangular factor.
    pub fn u(&self) -> &TypedTensor<T> {
        &self.u
    }

    /// Borrow the right permutation matrix.
    pub fn q(&self) -> &TypedTensor<T> {
        &self.q
    }

    /// Consume the decomposition into `(P, L, U, Q)`.
    pub fn into_parts(
        self,
    ) -> (
        TypedTensor<T>,
        TypedTensor<T>,
        TypedTensor<T>,
        TypedTensor<T>,
    ) {
        (self.p, self.l, self.u, self.q)
    }
}

impl<T: TensorScalar> Clone for SvdResult<T> {
    fn clone(&self) -> Self {
        Self {
            u: clone_linalg_tensor(&self.u),
            s: clone_linalg_tensor(&self.s),
            vt: clone_linalg_tensor(&self.vt),
        }
    }
}

impl<T: TensorScalar> Clone for FullPivLuResult<T> {
    fn clone(&self) -> Self {
        Self {
            p: clone_linalg_tensor(&self.p),
            l: clone_linalg_tensor(&self.l),
            u: clone_linalg_tensor(&self.u),
            q: clone_linalg_tensor(&self.q),
        }
    }
}

/// Result of complete-pivoting LU decomposition on [`Matrix`] values.
/// This is the matrix-shaped counterpart of [`FullPivLuResult`]. It exists so
/// downstream crates can use backend linalg without hand-writing
/// `TypedTensor` conversion code.
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, full_piv_lu_matrix_in, CpuBackend, CpuExecutionContext};
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let matrix = from_vec2d(vec![vec![0.0_f64, 1.0], vec![2.0, 3.0]]);
/// let factors = ctx
///     .with_session(|engine| full_piv_lu_matrix_in(engine, &matrix))
///     .unwrap()
///     .unwrap();
/// assert_eq!(factors.u.nrows(), 2);
/// assert_eq!(factors.u.ncols(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct FullPivLuMatrixResult<T> {
    /// Left permutation matrix.
    pub p: Matrix<T>,
    /// Lower triangular factor.
    pub l: Matrix<T>,
    /// Upper triangular factor.
    pub u: Matrix<T>,
    /// Right permutation matrix.
    pub q: Matrix<T>,
}

/// Scalar bound accepted by tensor4all's typed linalg wrappers.
pub trait BackendLinalgScalar: TensorScalar {}

/// Scalar types that can solve `T * P = Pi1` via a right full-pivoting LU
/// solve on the tenferro backend.
///
/// This is the foundational seam for matrix cross-interpolation (CI)
/// materialization: it lets an algorithm layer ask for the backend's
/// full-pivot LU solve without depending on any higher crate. The four
/// supported scalar types (f32, f64, Complex32, Complex64) are implemented
/// here; the backend solves each in its own scalar type along its own kernel
/// route, and this trait adds no promotion of its own.
///
/// # Errors
///
/// Returns an error when the pivot matrix is not square, the shapes are
/// incompatible, or the backend solve fails.
pub trait FullPivLuScalar: BackendLinalgScalar {
    /// Solve `T * P = Pi1` for `T`, where `P` is the pivot matrix (column-major).
    ///
    /// # Errors
    ///
    /// Returns a [`BackendLinalgError`] when the pivot matrix is not square
    /// (a shape mismatch), when the shapes are incompatible (`lhs_cols !=
    /// pivot_rows`, a shape mismatch), or when the backend full-pivot LU solve
    /// fails (a backend failure).
    #[cfg(feature = "global-defaults")]
    fn solve_right_full_piv_lu(
        lhs_values: &[Self],
        lhs_rows: usize,
        lhs_cols: usize,
        pivot_values: &[Self],
        pivot_rows: usize,
        pivot_cols: usize,
    ) -> std::result::Result<Vec<Self>, BackendLinalgError>;

    /// Same solve, in a caller-owned execution context.
    ///
    /// The shapes and values are interpreted exactly as in
    /// `Self::solve_right_full_piv_lu`; only the engine that performs the
    /// solve is the caller's, so the work runs on the caller's backend instead
    /// of the process-global one. The context is entered after the operands are
    /// prepared and validated; a caller that must avoid an entry for a
    /// degenerate input decides that before calling this method (the
    /// materialization layer's all-zero pivot shortcut is one such caller).
    ///
    /// # Errors
    ///
    /// Returns a [`BackendLinalgError`] when the pivot matrix is not square
    /// (a shape mismatch), when the shapes are incompatible (`lhs_cols !=
    /// pivot_rows`, a shape mismatch), when the context rejects the entry (a
    /// nested session on this thread, with the original entry error kept as the
    /// source), or when the backend full-pivot LU solve fails (a backend
    /// failure).
    fn solve_right_full_piv_lu_in(
        context: &CpuExecutionContext,
        lhs_values: &[Self],
        lhs_rows: usize,
        lhs_cols: usize,
        pivot_values: &[Self],
        pivot_rows: usize,
        pivot_cols: usize,
    ) -> std::result::Result<Vec<Self>, BackendLinalgError>;

    /// Same solve, on an engine the caller already holds.
    ///
    /// Neither this method nor the backend enters a context, and nothing
    /// consults the process-global one. The shapes and values are interpreted
    /// exactly as in `Self::solve_right_full_piv_lu`, and they are validated
    /// before the engine is used.
    ///
    /// # Errors
    ///
    /// Returns a [`BackendLinalgError`] when the pivot matrix is not square
    /// (a shape mismatch), when the shapes are incompatible (`lhs_cols !=
    /// pivot_rows`, a shape mismatch), or when the backend full-pivot LU solve
    /// fails on the supplied engine (a backend failure).
    fn solve_right_full_piv_lu_on_session(
        session: &mut dyn tenferro_tensor::Engine,
        lhs_values: &[Self],
        lhs_rows: usize,
        lhs_cols: usize,
        pivot_values: &[Self],
        pivot_rows: usize,
        pivot_cols: usize,
    ) -> std::result::Result<Vec<Self>, BackendLinalgError>;
}

macro_rules! impl_full_piv_lu_scalar {
    ($t:ty) => {
        impl FullPivLuScalar for $t {
            #[cfg(feature = "global-defaults")]
            fn solve_right_full_piv_lu(
                lhs_values: &[Self],
                lhs_rows: usize,
                lhs_cols: usize,
                pivot_values: &[Self],
                pivot_rows: usize,
                pivot_cols: usize,
            ) -> std::result::Result<Vec<Self>, BackendLinalgError> {
                let inputs = FullPivLuSolveInputs::new(
                    lhs_values,
                    lhs_rows,
                    lhs_cols,
                    pivot_values,
                    pivot_rows,
                    pivot_cols,
                )?;
                let solved_t =
                    with_default_session(|session| inputs.solve(session)).map_err(|e| {
                        BackendLinalgError::from(anyhow::anyhow!("full_piv_lu_solve failed: {e}"))
                    })?;
                inputs.finish::<Self>(solved_t)
            }

            fn solve_right_full_piv_lu_in(
                context: &CpuExecutionContext,
                lhs_values: &[Self],
                lhs_rows: usize,
                lhs_cols: usize,
                pivot_values: &[Self],
                pivot_rows: usize,
                pivot_cols: usize,
            ) -> std::result::Result<Vec<Self>, BackendLinalgError> {
                let inputs = FullPivLuSolveInputs::new(
                    lhs_values,
                    lhs_rows,
                    lhs_cols,
                    pivot_values,
                    pivot_rows,
                    pivot_cols,
                )?;
                // A rejected entry keeps its own error as the source: the
                // caller asked for its context, so a worker refusal must stay
                // visible as a refusal rather than as text. Validation stays
                // before the entry: a malformed operand must fail without
                // waiting for the caller's engine.
                let solved_t = context
                    .with_concrete_session(|session| inputs.solve(session.engine()))
                    .map_err(|error| BackendLinalgError::from(anyhow::Error::new(error)))?
                    .map_err(|error| {
                        BackendLinalgError::from(anyhow::anyhow!(
                            "full_piv_lu_solve failed: {error}"
                        ))
                    })?;
                inputs.finish::<Self>(solved_t)
            }

            fn solve_right_full_piv_lu_on_session(
                session: &mut dyn tenferro_tensor::Engine,
                lhs_values: &[Self],
                lhs_rows: usize,
                lhs_cols: usize,
                pivot_values: &[Self],
                pivot_rows: usize,
                pivot_cols: usize,
            ) -> std::result::Result<Vec<Self>, BackendLinalgError> {
                let inputs = FullPivLuSolveInputs::new(
                    lhs_values,
                    lhs_rows,
                    lhs_cols,
                    pivot_values,
                    pivot_rows,
                    pivot_cols,
                )?;
                let solved_t = inputs.solve(session).map_err(|error| {
                    BackendLinalgError::from(anyhow::anyhow!("full_piv_lu_solve failed: {error}"))
                })?;
                inputs.finish::<Self>(solved_t)
            }
        }
    };
}

/// Validated, transposed operands for a right full-pivot LU solve.
///
/// Preparing them is engine-free on purpose: an invalid shape must fail
/// before any context is entered.
struct FullPivLuSolveInputs {
    pivot_tensor: tenferro_tensor::Tensor,
    lhs_tensor: tenferro_tensor::Tensor,
    lhs_cols: usize,
    lhs_rows: usize,
}

impl FullPivLuSolveInputs {
    fn new<T: BackendLinalgScalar + num_traits::Zero>(
        lhs_values: &[T],
        lhs_rows: usize,
        lhs_cols: usize,
        pivot_values: &[T],
        pivot_rows: usize,
        pivot_cols: usize,
    ) -> std::result::Result<Self, BackendLinalgError> {
        if pivot_rows != pivot_cols {
            return Err(BackendLinalgError::from(anyhow::anyhow!(
                "full-pivot solve requires a square pivot matrix, got {}x{}",
                pivot_rows,
                pivot_cols
            )));
        }
        if lhs_cols != pivot_rows {
            return Err(BackendLinalgError::from(anyhow::anyhow!(
                "cannot solve T * P = Pi1 with Pi1 shape {}x{} and P shape {}x{}",
                lhs_rows,
                lhs_cols,
                pivot_rows,
                pivot_cols
            )));
        }

        let lhs_t = transpose_column_major(lhs_values, lhs_rows, lhs_cols);
        let pivot_t = transpose_column_major(pivot_values, pivot_rows, pivot_cols);
        let pivot_tensor =
            tenferro_tensor::Tensor::from_vec_col_major(vec![pivot_cols, pivot_rows], pivot_t)
                .map_err(|e| BackendLinalgError::from(anyhow::Error::new(e)))?;
        let lhs_tensor =
            tenferro_tensor::Tensor::from_vec_col_major(vec![lhs_cols, lhs_rows], lhs_t)
                .map_err(|e| BackendLinalgError::from(anyhow::Error::new(e)))?;
        Ok(Self {
            pivot_tensor,
            lhs_tensor,
            lhs_cols,
            lhs_rows,
        })
    }

    fn solve(
        &self,
        session: &mut dyn tenferro_tensor::Engine,
    ) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
        self.pivot_tensor
            .full_piv_lu_solve(&self.lhs_tensor, session)
    }

    fn finish<T: BackendLinalgScalar + num_traits::Zero>(
        &self,
        solved_t: tenferro_tensor::Tensor,
    ) -> std::result::Result<Vec<T>, BackendLinalgError> {
        let solved_t_values = solved_t.as_slice::<T>().map_err(|e| {
            BackendLinalgError::from(anyhow::anyhow!(
                "full_piv_lu_solve returned unexpected dtype: {e}"
            ))
        })?;
        Ok(transpose_column_major(
            solved_t_values,
            self.lhs_cols,
            self.lhs_rows,
        ))
    }
}

impl_full_piv_lu_scalar!(f32);
impl_full_piv_lu_scalar!(f64);
impl_full_piv_lu_scalar!(num_complex::Complex32);
impl_full_piv_lu_scalar!(num_complex::Complex64);

/// Transpose a column-major flat buffer.
fn transpose_column_major<T: Copy + num_traits::Zero>(
    values: &[T],
    nrows: usize,
    ncols: usize,
) -> Vec<T> {
    let mut out = vec![T::zero(); nrows * ncols];
    for col in 0..ncols {
        for row in 0..nrows {
            out[col + ncols * row] = values[row + nrows * col];
        }
    }
    out
}

impl<T: TensorScalar> BackendLinalgScalar for T {}

/// Scalar types supported by `solve_matrix`.
/// `f64` and `Complex64` are solved directly. `f32` and `Complex32` are
/// promoted to the corresponding 64-bit dtype for the backend solve and then
/// converted back, because the current tenferro CPU LU solve is double
/// precision only.
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, solve_matrix_in, CpuBackend, CpuExecutionContext};
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let a = from_vec2d(vec![vec![2.0_f32, 1.0], vec![1.0, 2.0]]);
/// let b = from_vec2d(vec![vec![1.0_f32], vec![0.0]]);
/// let x = ctx
///     .with_session(|engine| solve_matrix_in(engine, &a, &b))
///     .unwrap()
///     .unwrap();
/// assert!((x[[0, 0]] - 2.0 / 3.0).abs() < 1.0e-6);
/// ```
pub trait MatrixSolveScalar: BackendLinalgScalar + crate::matrix::MatrixScalar {
    #[doc(hidden)]
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_impl(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>>;

    #[doc(hidden)]
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_owned_impl(a: Matrix<Self>, b: Matrix<Self>) -> Result<Matrix<Self>> {
        Self::solve_matrix_impl(&a, &b)
    }

    /// Solve `a * x = b` on an engine the caller already holds.
    ///
    /// The engine-taking counterpart of [`Self::solve_matrix_impl`], for
    /// callers that own their execution domain rather than a context they may
    /// enter themselves.
    ///
    /// # Errors
    ///
    /// Returns the backend's solve failure: a non-square factor, an
    /// incompatible right-hand side, a singular factor, or an engine-level
    /// execution failure.
    #[doc(hidden)]
    fn solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>>;
}

/// Error returned by the CPU backend linear-algebra dispatch helpers.
///
/// Wraps the underlying tenferro or shape diagnostic, preserving its source
/// chain.
///
/// # Remedies
/// - Shape/dtype mismatch: verify matrix dims and scalar dtypes against the
///   operation contract before calling.
/// - Singular or invalid input: check matrix conditioning and finite values
///   before solve/factorization operations.
/// - Backend failure: the wrapped source chain identifies the failing stage.
#[derive(Debug, thiserror::Error)]
#[error("backend linear algebra failed: {source}")]
pub struct BackendLinalgError {
    /// Original backend or shape diagnostic.
    #[source]
    pub source: anyhow::Error,
}

impl From<anyhow::Error> for BackendLinalgError {
    fn from(source: anyhow::Error) -> Self {
        Self { source }
    }
}

/// Scalar types supported by `triangular_solve_matrix` and
/// [`triangular_solve_matrix_in`].
/// `f64` and `Complex64` are solved directly. `f32` and `Complex32` are
/// promoted to the corresponding 64-bit dtype for the backend solve and then
/// converted back, because the current tenferro CPU triangular solve is double
/// precision only. The process-global and the session route apply the same
/// promotion, so they return bitwise identical results for every scalar type.
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{
///     from_vec2d, triangular_solve_matrix_in, CpuBackend, CpuExecutionContext,
/// };
/// let ctx = CpuExecutionContext::from_backend(CpuBackend::with_threads(1).unwrap());
/// let a = from_vec2d(vec![vec![2.0_f64, 0.0], vec![1.0, 3.0]]);
/// let b = from_vec2d(vec![vec![2.0_f64], vec![7.0]]);
/// let x = ctx
///     .with_session(|engine| {
///         triangular_solve_matrix_in(engine, &a, &b, true, true, false, false)
///     })
///     .unwrap()
///     .unwrap();
/// assert!((x[[0, 0]] - 1.0).abs() < 1.0e-12);
/// assert!((x[[1, 0]] - 2.0).abs() < 1.0e-12);
/// ```
pub trait MatrixTriangularSolveScalar: BackendLinalgScalar + crate::matrix::MatrixScalar {
    #[doc(hidden)]
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_impl(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>>;

    #[doc(hidden)]
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_owned_impl(
        a: Matrix<Self>,
        b: Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        Self::triangular_solve_matrix_impl(&a, &b, left_side, lower, transpose_a, unit_diagonal)
    }

    /// Solve a triangular system on an engine the caller already holds.
    ///
    /// The engine-taking counterpart of [`Self::triangular_solve_matrix_impl`],
    /// with the same scalar promotion, so both routes agree bit for bit.
    ///
    /// # Errors
    ///
    /// Returns the backend's triangular-solve failure: incompatible shapes,
    /// inconsistent triangular flags, or an engine-level execution failure.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn triangular_solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>>;
}

/// Small-matrix diagnostics produced by the successive randomized compression
/// stopping estimator.
///
/// `error` is the Appendix C randomized residual estimate and `norm` is the
/// corresponding Frobenius norm estimate. Both values use the sketch width as
/// their normalization factor.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::SrcErrorEstimate;
///
/// let estimate = SrcErrorEstimate { error: 2.0, norm: 2.0 };
/// assert!((estimate.error - 2.0).abs() < 1.0e-12);
/// assert!((estimate.norm - 2.0).abs() < 1.0e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SrcErrorEstimate {
    /// Estimated residual magnitude from the inverse-adjoint QR factor.
    pub error: f64,
    /// Estimated norm of the sketched tensor from the QR factor.
    pub norm: f64,
}

/// Compute the Appendix C SRC error and norm estimates from an upper-triangular
/// QR factor `R`.
///
/// Provenance: the formulas are Eq. (err-est) and Eq. (norm-est) in Appendix C
/// of Camaño--Epperly--Tropp, [arXiv:2504.06475](https://arxiv.org/abs/2504.06475),
/// cross-checked against `chriscamano/RandomMPOMPS/code/tensornetwork/incrementalqr.cpp::get_error_estimate`
/// (lines 106--119). The use of actual `R` plus an `R†` solve is an equivalent
/// representation derived in the audit; it is not a literal port of the
/// author's inverse-`R` storage.
///
/// The helper explicitly builds `R†` before solving `R† G = I`, so complex
/// inputs use the Hermitian adjoint rather than a plain transpose. The solve is
/// delegated to the configured tensor4all backend and is restricted to the
/// small sketch matrix; no general dense inverse routine is used.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] when `r` is empty, non-square,
/// non-triangular, singular, or contains non-finite values, or when the backend
/// triangular solve fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{src_error_estimate, Matrix};
///
/// let r = Matrix::from_col_major_vec(2, 2, vec![2.0_f64, 0.0, 1.0, 3.0]);
/// let estimate = src_error_estimate(&r).unwrap();
/// assert!(estimate.error.is_finite());
/// assert!(estimate.norm.is_finite());
/// ```
#[cfg(feature = "global-defaults")]
pub fn src_error_estimate<T>(
    r: &Matrix<T>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixTriangularSolveScalar + ComplexFloat,
{
    let inverse_adjoint = src_inverse_adjoint(r)?;
    src_error_estimate_from_inverse_adjoint(r, &inverse_adjoint)
}

/// Compute the Appendix C SRC estimates from a general square sketch factor.
///
/// This variant is equivalent to [`src_error_estimate`] but uses a general
/// solve for factors whose columns have been restored from pivoted QR order.
/// The matrix is a small SRC sketch factor, not a full tensor materialization.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] when `factor` is empty, non-square, singular,
/// contains non-finite values, or when the configured general solve fails.
///
/// # Examples
///
/// ```
/// use tensor4all_tensorbackend::{src_error_estimate_general, Matrix};
///
/// let factor = Matrix::from_col_major_vec(2, 2, vec![0.0_f64, 3.0, 2.0, 1.0]);
/// let estimate = src_error_estimate_general(&factor).unwrap();
/// assert!(estimate.error.is_finite());
/// assert!((estimate.norm - (14.0_f64 / 2.0).sqrt()).abs() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn src_error_estimate_general<T>(
    factor: &Matrix<T>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    src_error_estimate_general_with(factor, None, |a, b| solve_matrix(a, b))
        .map(|(estimate, _)| estimate)
}

/// [`src_error_estimate_general`] on an engine the caller already holds.
///
/// The estimator is the same; only the small general solve `R† G = I` runs on
/// `session` instead of the process-global context.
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
///     src_error_estimate_general_in, CpuBackend, CpuExecutionContext, Matrix,
/// };
///
/// let context = CpuExecutionContext::from_backend(CpuBackend::with_threads(1)?);
/// let factor = Matrix::from_col_major_vec(2, 2, vec![0.0_f64, 3.0, 2.0, 1.0]);
/// let estimate = context.with_session(|engine| src_error_estimate_general_in(engine, &factor))??;
/// assert!(estimate.error.is_finite());
/// assert!((estimate.norm - (14.0_f64 / 2.0).sqrt()).abs() < 1.0e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn src_error_estimate_general_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    factor: &Matrix<T>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    src_error_estimate_general_with(factor, None, |a, b| {
        T::solve_matrix_in_impl(session, a, b).map_err(BackendLinalgError::from)
    })
    .map(|(estimate, _)| estimate)
}

/// Shared body of the general SRC estimator; `solve` performs `R† G = I`.
/// Returns `G` with the estimate.
fn src_error_estimate_general_with<T>(
    factor: &Matrix<T>,
    column_weights: Option<&[f64]>,
    solve: impl FnOnce(&Matrix<T>, &Matrix<T>) -> std::result::Result<Matrix<T>, BackendLinalgError>,
) -> std::result::Result<(SrcErrorEstimate, Matrix<T>), BackendLinalgError>
where
    T: MatrixSolveScalar + ComplexFloat,
{
    let nrows = factor.nrows();
    let ncols = factor.ncols();
    if nrows != ncols {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires a square factor, got {nrows}x{ncols}"
        )));
    }
    if nrows == 0 {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires a non-empty factor"
        )));
    }
    if factor.as_col_major_slice().iter().any(|value| {
        let (real, imaginary) = scalar_components(*value);
        !real.is_finite() || !imaginary.is_finite()
    }) {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires finite entries in its factor"
        )));
    }
    let mut adjoint = Matrix::zeros(nrows, ncols);
    let mut identity = Matrix::zeros(nrows, ncols);
    for col in 0..ncols {
        for row in 0..nrows {
            adjoint[[row, col]] = factor[[col, row]].conj();
        }
        identity[[col, col]] = T::one();
    }
    let inverse_adjoint = solve(&adjoint, &identity).map_err(|error| {
        BackendLinalgError::from(anyhow!("SRC inverse-adjoint general solve failed: {error}"))
    })?;
    let estimate =
        src_error_estimate_from_inverse_adjoint_weighted(factor, &inverse_adjoint, column_weights)?;
    Ok((estimate, inverse_adjoint))
}

/// Compute the inverse adjoint `R^{-†}` used by the Appendix C estimator.
///
/// This is crate-visible so incremental QR can initialize the stored
/// estimator state once and then update it with the block formula from
/// Appendix C.3 instead of solving the same triangular system after every
/// appended sketch block.
#[cfg(feature = "global-defaults")]
pub(crate) fn src_inverse_adjoint<T>(
    r: &Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixTriangularSolveScalar + ComplexFloat,
{
    let nrows = r.nrows();
    let ncols = r.ncols();
    if nrows != ncols {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires a square R, got {nrows}x{ncols}"
        )));
    }
    if nrows == 0 {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires a non-empty R"
        )));
    }

    // Only the diagonal is checked here; the full-R Frobenius-norm
    // finiteness check lives solely in `src_error_estimate_from_inverse_adjoint`,
    // which every `src_error_estimate` call already runs immediately after
    // this function returns. Duplicating that O(rank^2) accumulation here
    // would recompute the identical sum for nothing on SRC's adaptive
    // stopping-test hot path.
    for col in 0..ncols {
        let (real, imaginary) = scalar_components(r[[col, col]]);
        if !real.is_finite() || !imaginary.is_finite() || (real == 0.0 && imaginary == 0.0) {
            return Err(BackendLinalgError::from(anyhow!(
                "SRC estimator requires a finite, nonzero diagonal in R at ({col}, {col})"
            )));
        }
        for row in col + 1..nrows {
            let (real, imaginary) = scalar_components(r[[row, col]]);
            if real != 0.0 || imaginary != 0.0 {
                return Err(BackendLinalgError::from(anyhow!(
                    "SRC triangular estimator requires upper-triangular R; entry ({row}, {col}) is nonzero"
                )));
            }
        }
    }

    let mut adjoint = Matrix::zeros(nrows, ncols);
    for col in 0..ncols {
        for row in 0..nrows {
            adjoint[[row, col]] = r[[col, row]].conj();
        }
    }
    let mut identity = Matrix::zeros(nrows, ncols);
    for diagonal in 0..nrows {
        identity[[diagonal, diagonal]] = T::one();
    }

    let inverse_adjoint = triangular_solve_matrix(&adjoint, &identity, true, true, false, false)
        .map_err(|error| {
            BackendLinalgError::from(anyhow!(
                "SRC inverse-adjoint triangular solve failed: {error}"
            ))
        })?;
    Ok(inverse_adjoint)
}

/// Evaluate the Appendix C estimator from a previously computed `R^{-†}`.
///
/// The inverse-adjoint argument is intentionally separate from
/// [`src_error_estimate`] so incremental QR can reuse its updated triangular
/// solve state. This helper performs only norm accumulation and validation.
pub(crate) fn src_error_estimate_from_inverse_adjoint<T>(
    r: &Matrix<T>,
    inverse_adjoint: &Matrix<T>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: crate::matrix::MatrixScalar + ComplexFloat,
{
    src_error_estimate_from_inverse_adjoint_weighted(r, inverse_adjoint, None)
}

/// [`src_error_estimate_from_inverse_adjoint`] with an optional weight per
/// column of `r`. A weight multiplies that column's distance `1 / |g_j|`.
pub(crate) fn src_error_estimate_from_inverse_adjoint_weighted<T>(
    r: &Matrix<T>,
    inverse_adjoint: &Matrix<T>,
    column_weights: Option<&[f64]>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: crate::matrix::MatrixScalar + ComplexFloat,
{
    let nrows = r.nrows();
    let ncols = r.ncols();
    if nrows != ncols || inverse_adjoint.nrows() != nrows || inverse_adjoint.ncols() != ncols {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires matching square R and inverse-adjoint factors"
        )));
    }
    if nrows == 0 {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator requires a non-empty R"
        )));
    }

    let mut norm_sq = 0.0_f64;
    for &value in r.as_col_major_slice() {
        norm_sq += value.matrix_abs_sq();
    }
    let norm_is_safe = unscaled_sumsq_is_safe(norm_sq, r.as_col_major_slice().len());

    let mut inverse_column_error_sq = 0.0_f64;
    let mut columns_are_safe = true;
    for col in 0..ncols {
        let column_norm_sq = (0..nrows)
            .map(|row| inverse_adjoint[[row, col]].matrix_abs_sq())
            .sum::<f64>();
        if !unscaled_sumsq_is_safe(column_norm_sq, nrows) {
            columns_are_safe = false;
            continue;
        }
        let weight = column_weights.map_or(1.0, |weights| weights[col]);
        let weighted = weight / column_norm_sq.sqrt();
        inverse_column_error_sq += weighted * weighted;
        columns_are_safe &= inverse_column_error_sq.is_finite();
    }

    if norm_is_safe && columns_are_safe {
        let sketch_width = ncols as f64;
        let error = (inverse_column_error_sq / sketch_width).sqrt();
        let norm = (norm_sq / sketch_width).sqrt();
        if error.is_finite() && norm.is_finite() {
            return Ok(SrcErrorEstimate { error, norm });
        }
    }

    scale_safe_src_error_estimate(r, inverse_adjoint, column_weights)
}

/// Real and imaginary components widened to `f64` for finite checks and norm
/// accumulation.
pub(crate) fn scalar_components<T: ComplexFloat>(value: T) -> (f64, f64) {
    (
        num_traits::cast::<_, f64>(value.re()).unwrap_or(f64::NAN),
        num_traits::cast::<_, f64>(value.im()).unwrap_or(f64::NAN),
    )
}

fn unscaled_sumsq_is_safe(squared: f64, len: usize) -> bool {
    // This leaves enough margin that subnormal component squares cannot lose a
    // material share of the result. Unusual scales use the shared scaled path.
    squared.is_finite() && squared >= f64::MIN_POSITIVE * 2.0 * len.max(1) as f64
}

fn scale_safe_src_error_estimate<T>(
    r: &Matrix<T>,
    inverse_adjoint: &Matrix<T>,
    column_weights: Option<&[f64]>,
) -> std::result::Result<SrcErrorEstimate, BackendLinalgError>
where
    T: crate::matrix::MatrixScalar + ComplexFloat,
{
    let mut r_squares = ScaledSumSquares::default();
    for &value in r.as_col_major_slice() {
        let (real, imaginary) = scalar_components(value);
        if !real.is_finite() || !imaginary.is_finite() {
            return Err(BackendLinalgError::from(anyhow!(
                "SRC estimator requires finite entries in R"
            )));
        }
        r_squares.add_components(real, imaginary);
    }

    let mut column_squares = Vec::with_capacity(r.ncols());
    for col in 0..r.ncols() {
        let mut squares = ScaledSumSquares::default();
        for row in 0..r.nrows() {
            let (real, imaginary) = scalar_components(inverse_adjoint[[row, col]]);
            if !real.is_finite() || !imaginary.is_finite() {
                return Err(BackendLinalgError::from(anyhow!(
                    "SRC inverse-adjoint solve returned an invalid column norm at column {col}"
                )));
            }
            squares.add_components(real, imaginary);
        }
        if squares.is_zero() {
            return Err(BackendLinalgError::from(anyhow!(
                "SRC inverse-adjoint solve returned an invalid column norm at column {col}"
            )));
        }
        column_squares.push(squares);
    }

    let mut smallest_column = &column_squares[0];
    for column in &column_squares[1..] {
        if column.is_less_than(smallest_column) {
            smallest_column = column;
        }
    }
    let mut relative_inverse_squares = CompensatedSum::default();
    for (col, column) in column_squares.iter().enumerate() {
        let ratio = smallest_column.ratio_to(column).min(1.0);
        let weight = column_weights.map_or(1.0, |weights| weights[col]);
        let weighted_ratio = ratio * weight;
        relative_inverse_squares.add(weighted_ratio * weighted_ratio);
    }

    let width = r.ncols() as f64;
    let error_factor = (relative_inverse_squares.value() / width).sqrt();
    let estimate = SrcErrorEstimate {
        error: smallest_column.factor_over_norm(error_factor),
        norm: r_squares.root_mean_square(width),
    };
    if !estimate.error.is_finite() || !estimate.norm.is_finite() {
        return Err(BackendLinalgError::from(anyhow!(
            "SRC estimator produced a non-finite estimate"
        )));
    }
    Ok(estimate)
}

#[cfg(feature = "global-defaults")]
fn solve_matrix_direct<T>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    with_default_session(|session| Ok(solve_matrix_direct_in(session, a, b)))
        .map_err(|e| anyhow!("linear solve failed via tenferro-tensor: {e}"))?
}

fn solve_matrix_direct_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    solve_matrix_direct_owned_in(session, a.clone(), b.clone())
}

#[cfg(feature = "global-defaults")]
fn solve_matrix_direct_owned<T>(a: Matrix<T>, b: Matrix<T>) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    with_default_session(|session| Ok(solve_matrix_direct_owned_in(session, a, b)))
        .map_err(|e| anyhow!("linear solve failed via tenferro-tensor: {e}"))?
}

fn solve_matrix_direct_owned_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: Matrix<T>,
    b: Matrix<T>,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    let a_tensor: Tensor = a.into_typed_tensor().into();
    let b_tensor: Tensor = b.into_typed_tensor().into();
    let result = a_tensor
        .solve(&b_tensor, session)
        .map_err(|e| anyhow!("linear solve failed via tenferro-tensor: {e}"))?;
    let x = try_into_typed_result::<T>("solve", result)?;
    typed_tensor_to_matrix("solve", x)
}

/// Solve `A X = B` on a caller-held engine.
///
/// Same kernel and validation as `solve_matrix`, entered through the given session
/// instead of the process-global one. The scalar conversion differs for the narrow
/// types: `f64` and `Complex64` are solved directly on both routes, so the results
/// agree bit for bit, but this entry solves `f32` and `Complex32` in their own
/// precision, while `solve_matrix` promotes them to `f64` / `Complex64` and narrows
/// the result. For the narrow types the two routes can therefore differ in the last
/// bits; [`MatrixSolveScalar`]'s session hook applies the global route's promotion.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as `solve_matrix`.
pub fn solve_matrix_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    solve_matrix_direct_in(session, a, b).map_err(BackendLinalgError::from)
}

#[cfg(feature = "global-defaults")]
fn triangular_solve_matrix_direct<T>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    with_default_session(|session| {
        Ok(triangular_solve_matrix_direct_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        ))
    })
    .map_err(|e| anyhow!("triangular solve failed via tenferro-tensor: {e}"))?
}

#[allow(clippy::too_many_arguments)]
fn triangular_solve_matrix_direct_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    triangular_solve_matrix_direct_owned_in(
        session,
        a.clone(),
        b.clone(),
        left_side,
        lower,
        transpose_a,
        unit_diagonal,
    )
}

#[cfg(feature = "global-defaults")]
fn triangular_solve_matrix_direct_owned<T>(
    a: Matrix<T>,
    b: Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    with_default_session(|session| {
        Ok(triangular_solve_matrix_direct_owned_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        ))
    })
    .map_err(|e| anyhow!("triangular solve failed via tenferro-tensor: {e}"))?
}

/// The tenferro options for this crate's `(left_side, lower, transpose_a, unit_diagonal)`
/// flags. `transpose_a` is a plain transpose, never an adjoint.
pub(crate) fn triangular_solve_options(
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> tenferro_linalg::TriangularSolveOptions {
    use tenferro_linalg::{Diag, MatOp, Side, TriangularSolveOptions, Uplo};
    TriangularSolveOptions::default()
        .side(if left_side { Side::Left } else { Side::Right })
        .uplo(if lower { Uplo::Lower } else { Uplo::Upper })
        .op(if transpose_a {
            MatOp::Transpose
        } else {
            MatOp::None
        })
        .diag(if unit_diagonal {
            Diag::Unit
        } else {
            Diag::NonUnit
        })
}

#[allow(clippy::too_many_arguments)]
fn triangular_solve_matrix_direct_owned_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: Matrix<T>,
    b: Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: BackendLinalgScalar + Copy,
    Tensor: From<TypedTensor<T>>,
{
    let a_tensor: Tensor = a.into_typed_tensor().into();
    let b_tensor: Tensor = b.into_typed_tensor().into();
    let result = a_tensor
        .triangular_solve_with(
            &b_tensor,
            &triangular_solve_options(left_side, lower, transpose_a, unit_diagonal),
            session,
        )
        .map_err(|e| anyhow!("triangular solve failed via tenferro-tensor: {e}"))?;
    let x = try_into_typed_result::<T>("triangular_solve", result)?;
    typed_tensor_to_matrix("triangular_solve", x)
}

/// Solve a triangular system on a caller-held engine.
///
/// Same kernel, conversion and validation as `triangular_solve_matrix`, entered
/// through the given engine instead of the process-global context. Per scalar type:
/// `f64` and `Complex64` are solved directly; `f32` and `Complex32` are promoted to
/// `f64` / `Complex64`, solved, and narrowed back, exactly as on the global route.
/// The two routes therefore return bitwise identical results for all four types.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as
/// `triangular_solve_matrix`.
#[allow(clippy::too_many_arguments)]
pub fn triangular_solve_matrix_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixTriangularSolveScalar,
{
    T::triangular_solve_matrix_in_impl(session, a, b, left_side, lower, transpose_a, unit_diagonal)
        .map_err(BackendLinalgError::from)
}

/// Narrow scalar whose triangular solve runs in its 64-bit counterpart.
trait WidenedTriangularSolveScalar: Copy + Send + Sync {
    type Wide: BackendLinalgScalar + Copy;

    fn widen(self) -> Self::Wide;

    fn narrow(wide: Self::Wide) -> Self;
}

impl WidenedTriangularSolveScalar for f32 {
    type Wide = f64;

    fn widen(self) -> f64 {
        f64::from(self)
    }

    fn narrow(wide: f64) -> Self {
        wide as f32
    }
}

impl WidenedTriangularSolveScalar for Complex32 {
    type Wide = Complex64;

    fn widen(self) -> Complex64 {
        Complex64::new(f64::from(self.re), f64::from(self.im))
    }

    fn narrow(wide: Complex64) -> Self {
        Complex32::new(wide.re as f32, wide.im as f32)
    }
}

/// The one triangular solve for `f32` / `Complex32`: promote both operands, solve
/// on `session`, narrow the result. The process-global route enters it through
/// [`triangular_solve_matrix_widened`], the session route directly.
#[allow(clippy::too_many_arguments)]
fn triangular_solve_matrix_widened_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: WidenedTriangularSolveScalar,
    Tensor: From<TypedTensor<T::Wide>>,
{
    let widen = |m: &Matrix<T>| {
        Matrix::from_col_major_vec(
            m.nrows(),
            m.ncols(),
            m.as_col_major_slice().iter().map(|&v| v.widen()).collect(),
        )
    };
    let x = triangular_solve_matrix_direct_in(
        session,
        &widen(a),
        &widen(b),
        left_side,
        lower,
        transpose_a,
        unit_diagonal,
    )?;
    Ok(Matrix::from_col_major_vec(
        x.nrows(),
        x.ncols(),
        x.as_col_major_slice()
            .iter()
            .map(|&v| T::narrow(v))
            .collect(),
    ))
}

/// [`triangular_solve_matrix_widened_in`] on the process-global session.
#[cfg(feature = "global-defaults")]
fn triangular_solve_matrix_widened<T>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Matrix<T>>
where
    T: WidenedTriangularSolveScalar,
    Tensor: From<TypedTensor<T::Wide>>,
{
    with_default_session(|session| {
        Ok(triangular_solve_matrix_widened_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        ))
    })
    .map_err(|e| anyhow!("triangular solve failed via tenferro-tensor: {e}"))?
}

impl MatrixSolveScalar for f64 {
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_impl(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>> {
        solve_matrix_direct(a, b)
    }

    fn solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        solve_matrix_direct_in(session, a, b)
    }

    #[cfg(feature = "global-defaults")]
    fn solve_matrix_owned_impl(a: Matrix<Self>, b: Matrix<Self>) -> Result<Matrix<Self>> {
        solve_matrix_direct_owned(a, b)
    }
}

impl MatrixTriangularSolveScalar for f64 {
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_impl(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_owned_impl(
        a: Matrix<Self>,
        b: Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct_owned(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    fn triangular_solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
}

impl MatrixSolveScalar for Complex64 {
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_impl(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>> {
        solve_matrix_direct(a, b)
    }

    fn solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        solve_matrix_direct_in(session, a, b)
    }

    #[cfg(feature = "global-defaults")]
    fn solve_matrix_owned_impl(a: Matrix<Self>, b: Matrix<Self>) -> Result<Matrix<Self>> {
        solve_matrix_direct_owned(a, b)
    }
}

impl MatrixTriangularSolveScalar for Complex64 {
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_impl(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_owned_impl(
        a: Matrix<Self>,
        b: Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct_owned(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    fn triangular_solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_direct_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
}

impl MatrixSolveScalar for f32 {
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_impl(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>> {
        let a64 = Matrix::from_col_major_vec(
            a.nrows(),
            a.ncols(),
            a.as_col_major_slice()
                .iter()
                .map(|&value| value as f64)
                .collect(),
        );
        let b64 = Matrix::from_col_major_vec(
            b.nrows(),
            b.ncols(),
            b.as_col_major_slice()
                .iter()
                .map(|&value| value as f64)
                .collect(),
        );
        let x64 = solve_matrix_direct(&a64, &b64)?;
        Ok(Matrix::from_col_major_vec(
            x64.nrows(),
            x64.ncols(),
            x64.as_col_major_slice()
                .iter()
                .map(|&value| value as f32)
                .collect(),
        ))
    }

    fn solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        // Same narrow-scalar promotion as the global route: solve in double precision on the caller's session and
        // narrow the result.
        let a64 = Matrix::from_col_major_vec(
            a.nrows(),
            a.ncols(),
            a.as_col_major_slice()
                .iter()
                .map(|&value| value as f64)
                .collect(),
        );
        let b64 = Matrix::from_col_major_vec(
            b.nrows(),
            b.ncols(),
            b.as_col_major_slice()
                .iter()
                .map(|&value| value as f64)
                .collect(),
        );
        let x64 = solve_matrix_direct_in(session, &a64, &b64)?;
        Ok(Matrix::from_col_major_vec(
            x64.nrows(),
            x64.ncols(),
            x64.as_col_major_slice()
                .iter()
                .map(|&value| value as f32)
                .collect(),
        ))
    }
}

impl MatrixTriangularSolveScalar for f32 {
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_impl(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_widened(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    fn triangular_solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_widened_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
}

impl MatrixSolveScalar for Complex32 {
    #[cfg(feature = "global-defaults")]
    fn solve_matrix_impl(a: &Matrix<Self>, b: &Matrix<Self>) -> Result<Matrix<Self>> {
        let a64 = Matrix::from_col_major_vec(
            a.nrows(),
            a.ncols(),
            a.as_col_major_slice()
                .iter()
                .map(|&value| Complex64::new(value.re as f64, value.im as f64))
                .collect(),
        );
        let b64 = Matrix::from_col_major_vec(
            b.nrows(),
            b.ncols(),
            b.as_col_major_slice()
                .iter()
                .map(|&value| Complex64::new(value.re as f64, value.im as f64))
                .collect(),
        );
        let x64 = solve_matrix_direct(&a64, &b64)?;
        Ok(Matrix::from_col_major_vec(
            x64.nrows(),
            x64.ncols(),
            x64.as_col_major_slice()
                .iter()
                .map(|&value| Complex32::new(value.re as f32, value.im as f32))
                .collect(),
        ))
    }

    fn solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        // Same narrow-scalar promotion as the global route: solve in double precision on the caller's session and
        // narrow the result.
        let a64 = Matrix::from_col_major_vec(
            a.nrows(),
            a.ncols(),
            a.as_col_major_slice()
                .iter()
                .map(|&value| Complex64::new(value.re as f64, value.im as f64))
                .collect(),
        );
        let b64 = Matrix::from_col_major_vec(
            b.nrows(),
            b.ncols(),
            b.as_col_major_slice()
                .iter()
                .map(|&value| Complex64::new(value.re as f64, value.im as f64))
                .collect(),
        );
        let x64 = solve_matrix_direct_in(session, &a64, &b64)?;
        Ok(Matrix::from_col_major_vec(
            x64.nrows(),
            x64.ncols(),
            x64.as_col_major_slice()
                .iter()
                .map(|&value| Complex32::new(value.re as f32, value.im as f32))
                .collect(),
        ))
    }
}

impl MatrixTriangularSolveScalar for Complex32 {
    #[cfg(feature = "global-defaults")]
    fn triangular_solve_matrix_impl(
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_widened(a, b, left_side, lower, transpose_a, unit_diagonal)
    }

    fn triangular_solve_matrix_in_impl(
        session: &mut dyn tenferro_tensor::Engine,
        a: &Matrix<Self>,
        b: &Matrix<Self>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> Result<Matrix<Self>> {
        triangular_solve_matrix_widened_in(
            session,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        )
    }
}

fn tensor_scalar_dtype<T: TensorScalar>() -> DType {
    T::dtype()
}

fn try_into_typed_result<T: TensorScalar>(
    op: &'static str,
    tensor: Tensor,
) -> Result<TypedTensor<T>> {
    let actual = tensor.dtype();
    T::into_typed(tensor).map_err(|source| {
        anyhow!(
            "{op}: dtype mismatch lhs={actual:?} rhs={:?}: {source}",
            tensor_scalar_dtype::<T>()
        )
    })
}

/// Convert a backend result to `T`, on the caller's `session` when a dtype change is needed.
fn convert_for_typed<T: TensorScalar>(
    session: &mut dyn tenferro_tensor::Engine,
    op: &'static str,
    tensor: Tensor,
) -> Result<TypedTensor<T>> {
    let expected = tensor_scalar_dtype::<T>();
    let tensor = if tensor.dtype() == expected {
        tensor
    } else {
        tensor
            .convert(expected, session)
            .map_err(|e| anyhow!("{op}: dtype conversion to {expected:?} failed: {e}"))?
    };
    try_into_typed_result::<T>(op, tensor)
}

fn matrix_to_typed_tensor<T>(matrix: &Matrix<T>) -> TypedTensor<T>
where
    T: TensorScalar + Copy,
{
    TypedTensor::from_vec_col_major(
        vec![matrix.nrows(), matrix.ncols()],
        matrix.as_col_major_slice().to_vec(),
    )
    .unwrap_or_else(|error| {
        crate::invariant_violated("validated matrix rejected by tenferro", error)
    })
}

fn typed_tensor_to_matrix<T>(op: &'static str, tensor: TypedTensor<T>) -> Result<Matrix<T>>
where
    T: TensorScalar + Copy,
{
    Matrix::try_from_typed_tensor(tensor).map_err(|err| anyhow!("{op}: {err}"))
}

fn require_host_linalg_tensor<T: TensorScalar>(
    op: &'static str,
    tensor: TypedTensor<T>,
) -> Result<TypedTensor<T>> {
    tensor
        .host_data()
        .map_err(|error| anyhow!("{op}: result must be host-backed: {error}"))?;
    Ok(tensor)
}

/// Compute a thin/economy SVD on a typed tensor.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when `a` is not host-backed, when the
/// context rejects the entry, or when the backend SVD fails.
///
#[cfg(feature = "global-defaults")]
pub fn svd_backend<T>(a: &TypedTensor<T>) -> std::result::Result<SvdResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let tensor = T::into_tensor(
        a.shape().to_vec(),
        a.host_data()
            .map_err(|e| anyhow!("SVD input host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("SVD input tensor construction failed: {e}"))?;
    with_default_session(|session| Ok(svd_backend_in(session, tensor)))
        .map_err(|e| anyhow!("SVD computation failed via tenferro-tensor: {e}"))?
}

/// SVD of a typed tensor on a caller-held engine.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as `svd_backend`.
pub fn svd_backend_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    tensor: Tensor,
) -> std::result::Result<SvdResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let Svd { u, s, vh: vt } = tensor
        .svd(session)
        .map_err(|e| anyhow!("SVD computation failed via tenferro-tensor: {e}"))?;
    Ok(SvdResult {
        u: require_host_linalg_tensor("svd", convert_for_typed::<T>(session, "svd", u)?)?,
        s: require_host_linalg_tensor("svd", convert_for_typed::<T::Real>(session, "svd", s)?)?,
        vt: require_host_linalg_tensor("svd", convert_for_typed::<T>(session, "svd", vt)?)?,
    })
}

/// Compute a thin/economy QR decomposition, consuming the input tensor so its
/// column-major storage can be transferred to the backend without copying.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when `a` is not host-backed, when the
/// context rejects the entry, or when the backend QR fails.
///
#[cfg(feature = "global-defaults")]
pub fn qr_backend<T>(
    a: TypedTensor<T>,
) -> std::result::Result<(TypedTensor<T>, TypedTensor<T>), BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let (shape, data) = a
        .into_vec_col_major()
        .map_err(|e| anyhow!("QR input host access failed: {e}"))?;
    let tensor = T::into_tensor(shape, data)
        .map_err(|e| anyhow!("QR input tensor construction failed: {e}"))?;
    with_default_session(|session| Ok(qr_backend_in(session, tensor)))
        .map_err(|e| anyhow!("QR computation failed via tenferro-tensor: {e}"))?
}

/// QR of a typed tensor on a caller-held engine.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as `qr_backend`.
pub fn qr_backend_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    tensor: Tensor,
) -> std::result::Result<(TypedTensor<T>, TypedTensor<T>), BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let Qr { q, r } = tensor
        .qr(session)
        .map_err(|e| anyhow!("QR computation failed via tenferro-tensor: {e}"))?;
    Ok((
        convert_for_typed::<T>(session, "qr", q)?,
        convert_for_typed::<T>(session, "qr", r)?,
    ))
}

/// Solve `A X = B` with the configured tenferro backend.
/// # Errors
/// Returns a [`BackendLinalgError`] when `a` or `b` is not host-backed, when
/// the context rejects the entry, or when the solve fails (for example a
/// singular `a`).
#[cfg(feature = "global-defaults")]
pub fn solve_backend<T>(
    a: &TypedTensor<T>,
    b: &TypedTensor<T>,
) -> std::result::Result<TypedTensor<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let a_tensor = T::into_tensor(
        a.shape().to_vec(),
        a.host_data()
            .map_err(|e| anyhow!("solve input host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("solve lhs tensor construction failed: {e}"))?;
    let b_tensor = T::into_tensor(
        b.shape().to_vec(),
        b.host_data()
            .map_err(|e| anyhow!("solve rhs host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("solve rhs tensor construction failed: {e}"))?;
    let result = with_default_session(|session| a_tensor.solve(&b_tensor, session))
        .map_err(|e| anyhow!("linear solve failed via tenferro-tensor: {e}"))?;
    try_into_typed_result::<T>("solve", result).map_err(BackendLinalgError::from)
}

/// Solve a triangular system with the configured tenferro backend.
/// If `left_side` is true, this solves `op(A) X = B`; otherwise it solves
/// `X op(A) = B`. `lower` selects the triangular half, `transpose_a` applies
/// a transpose to `A`, and `unit_diagonal` treats the diagonal of `A` as ones.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when `a` or `b` is not host-backed, when
/// the context rejects the entry, or when the triangular solve fails
/// (for example a singular `a` or inconsistent triangular flags).
///
#[cfg(feature = "global-defaults")]
pub fn triangular_solve_backend<T>(
    a: &TypedTensor<T>,
    b: &TypedTensor<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> std::result::Result<TypedTensor<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let a_tensor = T::into_tensor(
        a.shape().to_vec(),
        a.host_data()
            .map_err(|e| anyhow!("triangular solve input host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("triangular solve lhs tensor construction failed: {e}"))?;
    let b_tensor = T::into_tensor(
        b.shape().to_vec(),
        b.host_data()
            .map_err(|e| anyhow!("triangular solve rhs host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("triangular solve rhs tensor construction failed: {e}"))?;
    let result = with_default_session(|session| {
        a_tensor.triangular_solve_with(
            &b_tensor,
            &triangular_solve_options(left_side, lower, transpose_a, unit_diagonal),
            session,
        )
    })
    .map_err(|e| anyhow!("triangular solve failed via tenferro-tensor: {e}"))?;
    try_into_typed_result::<T>("triangular_solve", result).map_err(BackendLinalgError::from)
}

/// Solve `A X = B` for column-major [`Matrix`] values.
/// This routes the operation through the configured tenferro backend and keeps
/// matrix-to-tensor conversion centralized in `tensor4all-tensorbackend`.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when the context rejects the entry
/// or the solve fails (for example a singular `a`).
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, solve_matrix};
/// let a = from_vec2d(vec![vec![2.0_f64, 1.0], vec![1.0, 2.0]]);
/// let b = from_vec2d(vec![vec![1.0_f64], vec![0.0]]);
/// let x = solve_matrix(&a, &b).unwrap();
/// assert!((x[[0, 0]] - 2.0 / 3.0).abs() < 1.0e-12);
/// assert!((x[[1, 0]] + 1.0 / 3.0).abs() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn solve_matrix<T>(
    a: &Matrix<T>,
    b: &Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixSolveScalar,
{
    T::solve_matrix_impl(a, b).map_err(BackendLinalgError::from)
}

/// Solve `A X = B` while consuming column-major [`Matrix`] values.
/// This routes the operation through the configured tenferro backend and reuses
/// the input buffers when constructing backend tensors for directly supported
/// scalar types.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when the context rejects the entry
/// or the solve fails (for example a singular `a`).
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, solve_matrix_owned};
/// let a = from_vec2d(vec![vec![2.0_f64, 1.0], vec![1.0, 2.0]]);
/// let b = from_vec2d(vec![vec![1.0_f64], vec![0.0]]);
/// let x = solve_matrix_owned(a, b).unwrap();
/// assert!((x[[0, 0]] - 2.0 / 3.0).abs() < 1.0e-12);
/// assert!((x[[1, 0]] + 1.0 / 3.0).abs() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn solve_matrix_owned<T>(
    a: Matrix<T>,
    b: Matrix<T>,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixSolveScalar,
{
    T::solve_matrix_owned_impl(a, b).map_err(BackendLinalgError::from)
}

/// Solve a triangular system for column-major [`Matrix`] values.
/// If `left_side` is true, this solves `op(A) X = B`; otherwise it solves
/// `X op(A) = B`. `lower` selects the triangular half, `transpose_a` applies
/// a transpose to `A`, and `unit_diagonal` treats the diagonal of `A` as ones.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when the context rejects the entry
/// or the triangular solve fails (for example a singular `a` or inconsistent
/// triangular flags).
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, triangular_solve_matrix};
/// let a = from_vec2d(vec![vec![2.0_f64, 1.0], vec![0.0, 3.0]]);
/// let b = from_vec2d(vec![vec![2.0_f64, 7.0]]);
/// let x = triangular_solve_matrix(&a, &b, false, false, false, false).unwrap();
/// assert!((x[[0, 0]] - 1.0).abs() < 1.0e-12);
/// assert!((x[[0, 1]] - 2.0).abs() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn triangular_solve_matrix<T>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixTriangularSolveScalar,
{
    T::triangular_solve_matrix_impl(a, b, left_side, lower, transpose_a, unit_diagonal)
        .map_err(BackendLinalgError::from)
}

/// Solve a triangular system while consuming column-major [`Matrix`] values.
/// If `left_side` is true, this solves `op(A) X = B`; otherwise it solves
/// `X op(A) = B`. `lower` selects the triangular half, `transpose_a` applies
/// a transpose to `A`, and `unit_diagonal` treats the diagonal of `A` as ones.
/// # Errors
///
/// Returns a [`BackendLinalgError`] when the context rejects the entry
/// or the triangular solve fails (for example a singular `a` or inconsistent
/// triangular flags).
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, triangular_solve_matrix_owned};
/// let a = from_vec2d(vec![vec![2.0_f64, 0.0], vec![1.0, 3.0]]);
/// let b = from_vec2d(vec![vec![2.0_f64], vec![7.0]]);
/// let x = triangular_solve_matrix_owned(a, b, true, true, false, false).unwrap();
/// assert!((x[[0, 0]] - 1.0).abs() < 1.0e-12);
/// assert!((x[[1, 0]] - 2.0).abs() < 1.0e-12);
/// ```
#[cfg(feature = "global-defaults")]
pub fn triangular_solve_matrix_owned<T>(
    a: Matrix<T>,
    b: Matrix<T>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> std::result::Result<Matrix<T>, BackendLinalgError>
where
    T: MatrixTriangularSolveScalar,
{
    T::triangular_solve_matrix_owned_impl(a, b, left_side, lower, transpose_a, unit_diagonal)
        .map_err(BackendLinalgError::from)
}

#[cfg(feature = "global-defaults")]
fn full_piv_lu_tensor<T>(
    tensor: Tensor,
) -> std::result::Result<FullPivLuResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    with_default_session(|session| Ok(full_piv_lu_tensor_in(session, tensor)))
        .map_err(|e| anyhow!("complete-pivoting LU failed via tenferro-tensor: {e}"))?
}

/// Complete-pivoting LU on a caller-held engine.
fn full_piv_lu_tensor_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    tensor: Tensor,
) -> std::result::Result<FullPivLuResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let FullPivLu { p, l, u, q, .. } = tensor
        .full_piv_lu(session)
        .map_err(|e| anyhow!("complete-pivoting LU failed via tenferro-tensor: {e}"))?;
    Ok(FullPivLuResult {
        p: require_host_linalg_tensor(
            "full_piv_lu",
            convert_for_typed::<T>(session, "full_piv_lu", p)?,
        )?,
        l: require_host_linalg_tensor(
            "full_piv_lu",
            convert_for_typed::<T>(session, "full_piv_lu", l)?,
        )?,
        u: require_host_linalg_tensor(
            "full_piv_lu",
            convert_for_typed::<T>(session, "full_piv_lu", u)?,
        )?,
        q: require_host_linalg_tensor(
            "full_piv_lu",
            convert_for_typed::<T>(session, "full_piv_lu", q)?,
        )?,
    })
}

/// Compute complete-pivoting LU with the configured tenferro backend.
///
/// `a` may be square or rectangular; the factor shapes are those documented on
/// [`full_piv_lu_matrix_owned`].
///
/// # Errors
///
/// Returns a [`BackendLinalgError`] when `a` is not host-backed or has fewer
/// than two axes, when the context rejects the entry, or when the
/// factorization fails.
///
#[cfg(feature = "global-defaults")]
pub fn full_piv_lu_backend<T>(
    a: &TypedTensor<T>,
) -> std::result::Result<FullPivLuResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let tensor = T::into_tensor(
        a.shape().to_vec(),
        a.host_data()
            .map_err(|e| anyhow!("LU input host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("LU input tensor construction failed: {e}"))?;
    full_piv_lu_tensor(tensor)
}

/// Complete-pivoting LU of a typed tensor on a caller-held engine.
///
/// Same kernel and conversion as [`full_piv_lu_backend`], entered through the given
/// session instead of the process-global one.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as
/// [`full_piv_lu_backend`].
pub fn full_piv_lu_backend_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &TypedTensor<T>,
) -> std::result::Result<FullPivLuResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar,
{
    let tensor = T::into_tensor(
        a.shape().to_vec(),
        a.host_data()
            .map_err(|e| anyhow!("LU input host access failed: {e}"))?
            .to_vec(),
    )
    .map_err(|e| anyhow!("LU input tensor construction failed: {e}"))?;
    full_piv_lu_tensor_in(session, tensor)
}

/// Compute complete-pivoting LU for a column-major [`Matrix`].
/// This is a convenience wrapper over [`full_piv_lu_backend`] for callers that
/// use [`Matrix`] as their dense boundary type. The matrix may be rectangular;
/// the factor shapes are those documented on [`full_piv_lu_matrix_owned`].
/// # Errors
///
/// Returns a [`BackendLinalgError`] when the context rejects the entry
/// or the full-pivoting LU factorization fails.
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, full_piv_lu_matrix};
/// let matrix = from_vec2d(vec![vec![0.0_f64, 1.0], vec![2.0, 3.0]]);
/// let factors = full_piv_lu_matrix(&matrix).unwrap();
/// assert_eq!(factors.p.nrows(), 2);
/// assert_eq!(factors.q.ncols(), 2);
/// ```
#[cfg(feature = "global-defaults")]
pub fn full_piv_lu_matrix<T>(
    a: &Matrix<T>,
) -> std::result::Result<FullPivLuMatrixResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar + Copy,
{
    let tensor = matrix_to_typed_tensor(a);
    let decomp = full_piv_lu_backend(&tensor)?;
    Ok(FullPivLuMatrixResult {
        p: typed_tensor_to_matrix("full_piv_lu", decomp.p)?,
        l: typed_tensor_to_matrix("full_piv_lu", decomp.l)?,
        u: typed_tensor_to_matrix("full_piv_lu", decomp.u)?,
        q: typed_tensor_to_matrix("full_piv_lu", decomp.q)?,
    })
}

/// Complete-pivoting LU for a column-major [`Matrix`] on a caller-held engine.
///
/// Same kernel and conversion as `full_piv_lu_matrix`, entered through the given
/// session instead of the process-global one.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] under the same conditions as
/// `full_piv_lu_matrix`.
pub fn full_piv_lu_matrix_in<T>(
    session: &mut dyn tenferro_tensor::Engine,
    a: &Matrix<T>,
) -> std::result::Result<FullPivLuMatrixResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar + Copy,
{
    let tensor = matrix_to_typed_tensor(a);
    let decomp = full_piv_lu_backend_in(session, &tensor)?;
    Ok(FullPivLuMatrixResult {
        p: typed_tensor_to_matrix("full_piv_lu", decomp.p)?,
        l: typed_tensor_to_matrix("full_piv_lu", decomp.l)?,
        u: typed_tensor_to_matrix("full_piv_lu", decomp.u)?,
        q: typed_tensor_to_matrix("full_piv_lu", decomp.q)?,
    })
}

/// Compute complete-pivoting LU for an owned column-major [`Matrix`].
///
/// This is the owned-buffer counterpart of [`full_piv_lu_matrix`]. It consumes
/// the matrix so its column-major buffer can be transferred to tenferro without
/// cloning the input before factorization.
/// The returned factors satisfy `P * A * Qᵀ = L * U` when interpreted as
/// column-major matrices. The input may be rectangular: for an `m x n` matrix
/// with `k = min(m, n)`, `P` is `m x m`, `L` is `m x k`, `U` is `k x n` and `Q`
/// is `n x n`.
///
/// # Errors
///
/// Returns [`BackendLinalgError`] when the configured backend rejects the
/// scalar dtype, the complete-pivoting factorization fails, or a factor
/// produced by the backend cannot be converted back to a matrix.
///
/// # Examples
/// ```
/// use tensor4all_tensorbackend::{from_vec2d, full_piv_lu_matrix_owned, Matrix};
///
/// fn matmul(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
///     let mut out = Matrix::zeros(a.nrows(), b.ncols());
///     for col in 0..b.ncols() {
///         for k in 0..a.ncols() {
///             for row in 0..a.nrows() {
///                 out[[row, col]] += a[[row, k]] * b[[k, col]];
///             }
///         }
///     }
///     out
/// }
///
/// fn transpose(a: &Matrix<f64>) -> Matrix<f64> {
///     let mut out = Matrix::zeros(a.ncols(), a.nrows());
///     for col in 0..a.ncols() {
///         for row in 0..a.nrows() {
///             out[[col, row]] = a[[row, col]];
///         }
///     }
///     out
/// }
///
/// let matrix = from_vec2d(vec![vec![2.0_f64, 1.0], vec![1.0, 2.0]]);
/// let factors = full_piv_lu_matrix_owned(matrix.clone()).unwrap();
/// let lhs = matmul(&factors.p, &matmul(&matrix, &transpose(&factors.q)));
/// let rhs = matmul(&factors.l, &factors.u);
/// for row in 0..2 {
///     for col in 0..2 {
///         assert!((lhs[[row, col]] - rhs[[row, col]]).abs() < 1.0e-12);
///     }
/// }
/// ```
#[cfg(feature = "global-defaults")]
pub fn full_piv_lu_matrix_owned<T>(
    a: Matrix<T>,
) -> std::result::Result<FullPivLuMatrixResult<T>, BackendLinalgError>
where
    T: BackendLinalgScalar + Copy,
{
    let tensor = T::typed_tensor_into_tensor(a.into_typed_tensor());
    let decomp = full_piv_lu_tensor(tensor)?;
    Ok(FullPivLuMatrixResult {
        p: typed_tensor_to_matrix("full_piv_lu", decomp.p)?,
        l: typed_tensor_to_matrix("full_piv_lu", decomp.l)?,
        u: typed_tensor_to_matrix("full_piv_lu", decomp.u)?,
        q: typed_tensor_to_matrix("full_piv_lu", decomp.q)?,
    })
}

#[cfg(all(test, feature = "global-defaults"))]
mod tests;
