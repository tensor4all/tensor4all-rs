//! QR decomposition for tensors.
//!
//! This module works with concrete types (`DynIndex`, `IdxTensor`) only.

use super::eager_session::{with_eager_session, EngineRoute};
use crate::defaults::idx_tensor::{unfold_index_sets, unfold_split_inner, unfold_split_inner_in};
use crate::defaults::DynIndex;
use crate::global_default::GlobalDefault;
use crate::{ExecutionContext, IdxTensor, TensorElement};
use num_complex::{Complex64, ComplexFloat};
use tenferro::DType;
use tenferro_ad::EagerTensor;
use tenferro_linalg::EagerLinalgOps;
use thiserror::Error;

/// Error type for QR operations in tensor4all-linalg.
#[derive(Debug, Error)]
pub enum QrError {
    /// QR computation failed.
    #[error("QR computation failed: {0}")]
    ComputationError(#[from] anyhow::Error),
    /// Invalid relative tolerance value (must be finite and non-negative).
    #[error("Invalid rtol value: {0}. rtol must be finite and non-negative.")]
    InvalidRtol(f64),
    /// The operand storage cannot enter the runtime-free explicit-session route.
    ///
    /// The session routes publish plain host factors, so an AD-tracked operand would lose its graph;
    /// they refuse it instead.
    #[error("Unsupported storage type: {0}")]
    UnsupportedStorage(
        /// Description of the unsupported operand storage
        &'static str,
    ),
}

/// Options for QR decomposition with truncation control.
///
/// # Examples
///
/// ```
/// use tensor4all_core::qr::{QrOptions, qr_with};
/// use tensor4all_core::{DynIndex, TensorContractionLike, IdxTensor};
///
/// let i = DynIndex::new_dyn(3);
/// let j = DynIndex::new_dyn(3);
/// let data: Vec<f64> = (0..9).map(|x| x as f64).collect();
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// let opts = QrOptions::new().with_rtol(1e-10);
/// let (q, r) = qr_with::<f64>(&tensor, &[i], &opts).unwrap();
///
/// // Q * R recovers the original tensor
/// let recovered = q.contract_pair(&r).unwrap();
/// assert!(tensor.distance(&recovered).unwrap() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct QrOptions {
    /// Relative tolerance for QR row-norm truncation.
    /// If `None`, uses the global default.
    pub rtol: Option<f64>,
    truncate: bool,
}

impl Default for QrOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl QrOptions {
    /// Create new QR options with no overrides.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rtol: None,
            truncate: true,
        }
    }

    /// Set the QR truncation tolerance.
    #[must_use]
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = Some(rtol);
        self
    }

    pub(crate) fn full_rank() -> Self {
        Self {
            rtol: None,
            truncate: false,
        }
    }
}

// Global default rtol using the unified GlobalDefault type
// Default value: 1e-15 (very strict, near machine precision)
static DEFAULT_QR_RTOL: GlobalDefault = GlobalDefault::new(1e-15);

/// Get the global default rtol for QR truncation.
///
/// The default value is 1e-15 (very strict, near machine precision).
pub fn default_qr_rtol() -> f64 {
    DEFAULT_QR_RTOL.get()
}

/// Set the global default rtol for QR truncation.
///
/// # Arguments
/// * `rtol` - Relative tolerance (must be finite and non-negative)
///
/// # Errors
/// Returns `QrError::InvalidRtol` if rtol is not finite or is negative.
pub fn set_default_qr_rtol(rtol: f64) -> Result<(), QrError> {
    DEFAULT_QR_RTOL
        .set(rtol)
        .map_err(|e| QrError::InvalidRtol(e.0))
}

fn compute_retained_rows_qr_from_dense<T>(
    r_full: &[T],
    k: usize,
    n: usize,
    rtol: f64,
) -> Result<Vec<usize>, QrError>
where
    T: ComplexFloat,
    <T as ComplexFloat>::Real: Into<f64>,
{
    if k == 0 || n == 0 {
        return Ok(vec![0]);
    }

    let max_diag = k.min(n);
    // Compute row norms of R (upper triangular: row i has entries from column i..n),
    // scaling each row by its own largest component magnitude (`|re|` or `|im|`).
    // Checking and scaling components per row before forming squares or magnitudes:
    // - refuses any NaN or infinite component rather than dropping its row;
    // - accepts finite complex entries like `1.3e308 + 1.3e308i` whose `hypot`
    //   would overflow `f64::MAX`;
    // - avoids squaring a cross-row ratio, which would underflow a smaller row such
    //   as `diag(1e100, 1e-100)` at `rtol = 1e-201`.
    // Non-pivoted QR does not order diagonal elements or row norms, so retained
    // rows are selected individually against `rtol * max_row_norm`, never as a prefix.
    let mut parts = Vec::with_capacity(max_diag);
    for i in 0..max_diag {
        let mut row_scale = 0.0_f64;
        for j in i..n {
            let entry = r_full[i + j * k];
            let re: f64 = entry.re().into();
            let im: f64 = entry.im().into();
            if !re.is_finite() || !im.is_finite() {
                return Err(QrError::ComputationError(anyhow::anyhow!(
                    "QR factor R has a non-finite entry ({re}, {im}) in row {i}, column {j}"
                )));
            }
            row_scale = row_scale.max(re.abs()).max(im.abs());
        }
        let unit_norm = if row_scale > 0.0 {
            (i..n)
                .map(|j| {
                    let entry = r_full[i + j * k];
                    let re = entry.re().into() / row_scale;
                    let im = entry.im().into() / row_scale;
                    re * re + im * im
                })
                .sum::<f64>()
                .sqrt()
        } else {
            0.0
        };
        parts.push((row_scale, unit_norm));
    }

    retained_rows_from_scaled_parts(&parts, rtol)
}

/// Non-negative real value represented either as zero or in normalized binary
/// scientific form `mantissa * 2^exp2` with `mantissa in [1.0, 2.0)`.
///
/// Storing `exp2` in `i64` keeps products `row_scale * unit_norm` and thresholds
/// `rtol * max_row_norm` exact in exponent across the entire `f64` range — from
/// the smallest positive subnormal (`2^-1074`) up to complex row norms exceeding
/// `f64::MAX` (such as `|1.3e308 + 1.3e308i|`) — without squaring cross-row ratios
/// or underflowing subnormal thresholds to zero.
#[derive(Clone, Copy, Debug)]
enum ScaledNonNeg {
    Zero,
    Positive { exp2: i64, mantissa: f64 },
}

impl PartialEq for ScaledNonNeg {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for ScaledNonNeg {}

impl Ord for ScaledNonNeg {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (*self, *other) {
            (Self::Zero, Self::Zero) => std::cmp::Ordering::Equal,
            (Self::Zero, Self::Positive { .. }) => std::cmp::Ordering::Less,
            (Self::Positive { .. }, Self::Zero) => std::cmp::Ordering::Greater,
            (
                Self::Positive {
                    exp2: e1,
                    mantissa: m1,
                },
                Self::Positive {
                    exp2: e2,
                    mantissa: m2,
                },
            ) => e1.cmp(&e2).then_with(|| m1.total_cmp(&m2)),
        }
    }
}

impl PartialOrd for ScaledNonNeg {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl ScaledNonNeg {
    fn from_nonneg_f64(x: f64) -> Self {
        debug_assert!(x.is_finite() && x >= 0.0);
        if x == 0.0 {
            return Self::Zero;
        }
        const EXP_MASK: u64 = 0x7ff;
        const FRAC_MASK: u64 = (1_u64 << 52) - 1;
        const BIAS: i64 = 1023;
        const TWO_POW_54: f64 = (1_u64 << 54) as f64;

        let (normal, exp_offset) = if x.to_bits() < (1_u64 << 52) {
            (x * TWO_POW_54, -54_i64)
        } else {
            (x, 0_i64)
        };
        let bits = normal.to_bits();
        let biased_exp = ((bits >> 52) & EXP_MASK) as i64;
        let exp2 = biased_exp - BIAS + exp_offset;
        let mantissa = f64::from_bits((bits & FRAC_MASK) | ((BIAS as u64) << 52));
        Self::Positive { exp2, mantissa }
    }

    fn mul(self, other: Self) -> Self {
        match (self, other) {
            (
                Self::Positive {
                    exp2: e1,
                    mantissa: m1,
                },
                Self::Positive {
                    exp2: e2,
                    mantissa: m2,
                },
            ) => {
                let prod = m1 * m2;
                if prod >= 2.0 {
                    Self::Positive {
                        exp2: e1 + e2 + 1,
                        mantissa: prod * 0.5,
                    }
                } else {
                    Self::Positive {
                        exp2: e1 + e2,
                        mantissa: prod,
                    }
                }
            }
            _ => Self::Zero,
        }
    }
}

/// Select the retained rows of the upper-triangular QR factor from per-row
/// `(row_scale, unit_norm)` pairs.
///
/// Returns the increasing indices of the rows whose Euclidean norm
/// `row_scale * unit_norm` is at least `rtol * max_row_norm`; at least one row
/// (row 0 for an all-zero factor) is kept. Dropping row `i` of `R` together with
/// column `i` of `Q` changes `Q R` by at most that row's norm, wherever the row sits.
///
/// Shared by the host dense path and the device path (which reduces per-row scales
/// and scaled sums of squares on-device and reads back only the `2 * k`-element
/// decision vector). Comparing in [`ScaledNonNeg`] `(exp2, mantissa)` form avoids
/// both overflow near `f64::MAX` and threshold underflow on subnormal rows.
///
/// # Errors
///
/// Returns [`QrError::InvalidRtol`] if `rtol` is negative or not finite, and
/// [`QrError::ComputationError`] when any `(row_scale, unit_norm)` is negative
/// or not finite (for example from a NaN or infinite entry of `R`).
fn retained_rows_from_scaled_parts(parts: &[(f64, f64)], rtol: f64) -> Result<Vec<usize>, QrError> {
    if !options_rtol_is_valid(rtol) {
        return Err(QrError::InvalidRtol(rtol));
    }
    if parts.is_empty() {
        return Ok(vec![0]);
    }
    let mut norms = Vec::with_capacity(parts.len());
    for (row, &(row_scale, unit_norm)) in parts.iter().enumerate() {
        if !row_scale.is_finite() || !unit_norm.is_finite() || row_scale < 0.0 || unit_norm < 0.0 {
            return Err(QrError::ComputationError(anyhow::anyhow!(
                "QR factor R has a non-finite norm (scale {row_scale}, unit norm {unit_norm}) in row {row}"
            )));
        }
        norms.push(
            ScaledNonNeg::from_nonneg_f64(row_scale).mul(ScaledNonNeg::from_nonneg_f64(unit_norm)),
        );
    }

    let max_row_norm = norms
        .iter()
        .copied()
        .fold(ScaledNonNeg::Zero, ScaledNonNeg::max);
    if max_row_norm == ScaledNonNeg::Zero {
        return Ok(vec![0]);
    }

    let threshold = ScaledNonNeg::from_nonneg_f64(rtol).mul(max_row_norm);
    let mut retained: Vec<usize> = norms
        .iter()
        .enumerate()
        .filter(|&(_, &norm)| norm >= threshold)
        .map(|(row, _)| row)
        .collect();
    if retained.is_empty() {
        // `rtol > 1` puts the threshold above every row norm, so the filter
        // above keeps nothing. The documented contract still keeps at least
        // one row: fall back to the first maximum-norm row instead of
        // assembling a rank-0 factor (this mirrors the SVD policy).
        let mut best_row = 0;
        let mut best_norm = norms[0];
        for (row, &norm) in norms.iter().enumerate().skip(1) {
            if norm > best_norm {
                best_row = row;
                best_norm = norm;
            }
        }
        retained.push(best_row);
    }
    Ok(retained)
}

#[cfg(test)]
fn retained_rows_from_row_norms(row_norms: &[f64], rtol: f64) -> Result<Vec<usize>, QrError> {
    let parts: Vec<(f64, f64)> = row_norms.iter().map(|&norm| (norm, 1.0)).collect();
    retained_rows_from_scaled_parts(&parts, rtol)
}

/// Read the `k` upper-triangular `(row_scale, unit_norm)` pairs of a resident `R` factor.
///
/// All arithmetic stays in the operand's owning runtime: each row is scaled by
/// its largest component magnitude (`|re|` or `|im|`) on-device before summing
/// squares, and only the `2 * k`-element `(row_scale, unit_sum_squares)` decision
/// vector crosses the explicit readback boundary through `context`.
#[cfg(any(feature = "tenferro-cuda", test))]
fn resident_row_norms(
    r_inner: &EagerTensor,
    k: usize,
    context: &ExecutionContext,
) -> Result<Vec<(f64, f64)>, QrError> {
    let &[rows, n] = r_inner.shape() else {
        return Err(QrError::ComputationError(anyhow::anyhow!(
            "device QR factor R has shape {:?}, expected [{k}, n]",
            r_inner.shape()
        )));
    };
    if rows != k {
        return Err(QrError::ComputationError(anyhow::anyhow!(
            "device QR factor R has {rows} rows, expected {k}"
        )));
    }
    if k == 0 || n == 0 {
        return Ok(vec![(0.0, 0.0); k]);
    }
    let is_complex = match r_inner.dtype() {
        DType::F64 => false,
        DType::C64 => true,
        other => {
            return Err(QrError::ComputationError(anyhow::anyhow!(
                "native QR returned unsupported scalar type {other:?}"
            )));
        }
    };
    // The resident factor's own runtime runs the per-row scaling and reduction in one eager
    // session, as the neighbouring CUDA-only paths do; only the decision vector crosses back
    // through `context`.
    let packed = with_eager_session(
        r_inner.runtime(),
        EngineRoute::Context(context),
        |session| {
            let upper = session.triu(r_inner, 0)?;
            let (abs_re, abs_im) = if is_complex {
                let re = session.cast(&upper, DType::F64)?;
                let shifted = session.scale_complex(&upper, Complex64::new(0.0, -1.0))?;
                let im = session.cast(&shifted, DType::F64)?;
                (session.abs(&re)?, Some(session.abs(&im)?))
            } else {
                (session.abs(&upper)?, None)
            };
            let comp_max = match &abs_im {
                Some(abs_im) => session.maximum(&abs_re, abs_im)?,
                None => abs_re.clone(),
            };
            let row_scale = session.reduce_max(&comp_max, Some(&[1]))?;
            let zero = session.zeros(DType::F64, [k])?;
            let one = session.ones(DType::F64, [k])?;
            let is_zero = session.compare(&row_scale, &zero, tenferro_ad::CompareDir::Eq)?;
            let safe_scale = session.select(&is_zero, &one, &row_scale)?;
            let divisor = session.broadcast_in_dim(&safe_scale, &[k, n], &[0])?;
            let scaled_re = session.div(&abs_re, &divisor)?;
            let mut unit_sum_squares = session.reduce_sum_squares(&scaled_re, Some(&[1]))?;
            if let Some(abs_im) = &abs_im {
                let scaled_im = session.div(abs_im, &divisor)?;
                let im_sum_squares = session.reduce_sum_squares(&scaled_im, Some(&[1]))?;
                unit_sum_squares = session.add(&unit_sum_squares, &im_sum_squares)?;
            }
            session.concatenate(&[&row_scale, &unit_sum_squares], 0)
        },
    )
    .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    if packed.shape() != [2 * k] {
        return Err(QrError::ComputationError(anyhow::anyhow!(
            "device QR row-norm reduction returned shape {:?}, expected [{}]",
            packed.shape(),
            2 * k
        )));
    }
    let decision = IdxTensor::from_inner(vec![DynIndex::new_dyn(2 * k)], packed)
        .map_err(QrError::ComputationError)?;
    let values = decision
        .read_decision_data(context)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let (scales, unit_sums) = values.split_at(k);
    Ok(scales
        .iter()
        .zip(unit_sums)
        .map(|(&scale, &sum_sq)| (scale, sum_sq.sqrt()))
        .collect())
}

/// Compute QR decomposition of a tensor with arbitrary rank, returning (Q, R).
///
/// This function uses the global default rtol for truncation.
/// See `qr_with` for per-call rtol control.
///
/// This function computes the thin QR decomposition, where for an unfolded matrix A (m×n),
/// we return Q (m×k) and R (k×n) with k = min(m, n).
///
/// The input tensor can have any rank >= 2, and indices are split into left and right groups.
/// The tensor is unfolded into a matrix by grouping left indices as rows and right indices as columns.
///
/// Truncation is performed based on R's row norms: rows whose norm is below
/// `rtol * max_row_norm` are discarded.
///
/// For the mathematical convention:
/// \[ A = Q * R \]
/// where Q is orthogonal (or unitary for complex) and R is upper triangular.
///
/// # Arguments
/// * `t` - Input tensor with DenseF64 or DenseC64 storage
/// * `left_inds` - Indices to place on the left (row) side of the unfolded matrix
///
/// # Returns
/// A tuple `(Q, R)` where:
/// - `Q` is a tensor with indices `[left_inds..., bond_index]` and dimensions `[left_dims..., r]`
/// - `R` is a tensor with indices `[bond_index, right_inds...]` and dimensions `[r, right_dims...]`
///
///   where `r` is the retained rank (≤ min(m, n)) determined by rtol truncation.
///
/// # Errors
/// Returns `QrError` if:
/// - The tensor rank is < 2
/// - Storage is not DenseF64 or DenseC64
/// - `left_inds` is empty or contains all indices
/// - `left_inds` contains indices not in the tensor or duplicates
/// - The QR computation fails
/// - The truncation finds a NaN or infinite entry in `R`
///   ([`QrError::ComputationError`]); it refuses such a row instead of dropping it
///
/// # Examples
///
/// ```
/// use tensor4all_core::{IdxTensor, DynIndex, qr};
///
/// // Create a 4x3 matrix
/// let i = DynIndex::new_dyn(4);
/// let j = DynIndex::new_dyn(3);
/// // Identity-like data (4x3 column-major)
/// let data: Vec<f64> = (0..12).map(|x| x as f64).collect();
/// let t = IdxTensor::from_dense(vec![i.clone(), j.clone()], data).unwrap();
///
/// let (q, r) = qr::<f64>(&t, &[i.clone()]).unwrap();
///
/// // Q has shape (4, bond) and R has shape (bond, 3)
/// assert_eq!(q.dims()[0], 4);
/// assert_eq!(r.dims()[r.dims().len() - 1], 3);
/// ```
pub fn qr<T>(t: &IdxTensor, left_inds: &[DynIndex]) -> Result<(IdxTensor, IdxTensor), QrError> {
    qr_with::<T>(t, left_inds, &QrOptions::default())
}

/// Compute QR decomposition of a tensor with arbitrary rank, returning (Q, R).
///
/// This function allows per-call control of the truncation tolerance via `QrOptions`.
/// If `options.rtol` is `None`, uses the global default rtol.
///
/// This function computes the thin QR decomposition, where for an unfolded matrix A (m×n),
/// we return Q (m×k) and R (k×n) with k = min(m, n).
///
/// The input tensor can have any rank >= 2, and indices are split into left and right groups.
/// The tensor is unfolded into a matrix by grouping left indices as rows and right indices as columns.
///
/// Truncation is performed based on R's row norms: rows whose norm is below
/// `rtol * max_row_norm` are discarded. A NaN or infinite entry of `R` is refused,
/// because its row cannot be compared with the others.
///
/// For the mathematical convention:
/// \[ A = Q * R \]
/// where Q is orthogonal (or unitary for complex) and R is upper triangular.
///
/// # Arguments
/// * `t` - Input tensor with DenseF64 or DenseC64 storage
/// * `left_inds` - Indices to place on the left (row) side of the unfolded matrix
/// * `options` - QR options including rtol for truncation control
///
/// # Returns
/// A tuple `(Q, R)` where:
/// - `Q` is a tensor with indices `[left_inds..., bond_index]` and dimensions `[left_dims..., r]`
/// - `R` is a tensor with indices `[bond_index, right_inds...]` and dimensions `[r, right_dims...]`
///
///   where `r` is the retained rank (≤ min(m, n)) determined by rtol truncation.
///
/// # Errors
/// Returns `QrError` if:
/// - The tensor rank is < 2
/// - Storage is not DenseF64 or DenseC64
/// - `left_inds` is empty or contains all indices
/// - `left_inds` contains indices not in the tensor or duplicates
/// - The QR computation fails
/// - `options.rtol` is invalid (not finite or negative)
/// - The truncation finds a NaN or infinite entry in `R`
///   ([`QrError::ComputationError`]); it refuses such a row instead of dropping it
pub fn qr_with<T>(
    t: &IdxTensor,
    left_inds: &[DynIndex],
    options: &QrOptions,
) -> Result<(IdxTensor, IdxTensor), QrError> {
    if t.is_cuda_resident() {
        return Err(QrError::ComputationError(anyhow::anyhow!(
            "CUDA-resident input requires qr_with_in with the owning execution context"
        )));
    }
    // Unfold tensor into an eager rank-2 tensor so linalg AD nodes stay connected.
    let (matrix_inner, _, m, n, left_indices, right_indices) = unfold_split_inner(t, left_inds)
        .map_err(|e| anyhow::anyhow!("Failed to unfold tensor: {}", e))
        .map_err(QrError::ComputationError)?;
    let k = m.min(n);
    let tenferro_linalg::Qr {
        q: q_inner,
        r: r_inner,
    } = with_eager_session(matrix_inner.runtime(), EngineRoute::Legacy, |session| {
        session.qr(&matrix_inner)
    })
    .map_err(|e| QrError::ComputationError(anyhow::anyhow!("{e}")))?;

    let keep = qr_retained_rows(&r_inner, k, n, options, None)?;
    qr_assemble(q_inner, r_inner, k, keep, left_indices, right_indices, None)
}

/// Compute QR decomposition in a caller-owned execution context.
///
/// The factorization, truncation slicing, and result assembly all execute in
/// `context`. With a CUDA context the retained-rank decision reads back only
/// the `2 * k`-element row-scale and scaled-sum-of-squares vector through
/// [`IdxTensor::read_decision_data`]; with a CPU context the rank decision
/// uses the same host read as [`qr_with`].
///
/// # Arguments
///
/// * `t` - Input tensor, which must belong to `context`.
/// * `left_inds` - Indices to place on the left (row) side of the unfolded matrix.
/// * `options` - QR options including rtol for truncation control.
/// * `context` - Caller-owned execution context owning the input and results.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tensor4all_core::qr::{QrOptions, qr_with_in};
/// use tensor4all_core::{DynIndex, ExecutionContext, IdxTensor, TensorContractionLike};
/// use tensor4all_tensorbackend::CpuExecutionContext;
/// use tensor4all_tensorbackend::CpuBackend;
///
/// let context = ExecutionContext::Cpu(Arc::new(
///     CpuExecutionContext::from_backend(CpuBackend::new()),
/// ));
/// let i = DynIndex::new_dyn(4);
/// let j = DynIndex::new_dyn(3);
/// let data: Vec<f64> = (0..12).map(|x| x as f64).collect();
/// let t = IdxTensor::from_dense_in(&context, vec![i.clone(), j.clone()], data)?;
/// let (q, r) = qr_with_in::<f64>(&t, &[i.clone()], &QrOptions::default(), &context)?;
/// let recovered = q.contract_pair(&r)?;
/// let expected = t.to_vec::<f64>()?;
/// let actual = recovered.to_vec::<f64>()?;
/// let residual = expected
///     .iter()
///     .zip(actual.iter())
///     .map(|(a, b)| (a - b).abs())
///     .fold(0.0_f64, f64::max);
/// assert!(residual < 1e-12, "QR reconstruction residual {residual}");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns `QrError` when the tensor does not belong to `context`, when the
/// indices, storage, or options are invalid, or when the factorization or
/// explicit decision readback fails. The truncation refuses a NaN or infinite
/// entry of `R` as [`QrError::ComputationError`]. When this build cannot
/// execute in `context`, the rejection carries
/// [`IdxTensorError::UnsupportedExecutionContext`](crate::IdxTensorError::UnsupportedExecutionContext)
/// as its source.
pub fn qr_with_in<T>(
    t: &IdxTensor,
    left_inds: &[DynIndex],
    options: &QrOptions,
    context: &ExecutionContext,
) -> Result<(IdxTensor, IdxTensor), QrError> {
    t.validate_context(context)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let (matrix_inner, _, m, n, left_indices, right_indices) =
        unfold_split_inner_in(t, left_inds, context)
            .map_err(|e| anyhow::anyhow!("Failed to unfold tensor: {}", e))
            .map_err(QrError::ComputationError)?;
    let k = m.min(n);
    let tenferro_linalg::Qr {
        q: q_inner,
        r: r_inner,
    } = with_eager_session(
        matrix_inner.runtime(),
        EngineRoute::Context(context),
        |session| session.qr(&matrix_inner),
    )
    .map_err(|e| QrError::ComputationError(anyhow::anyhow!("{e}")))?;

    let keep = qr_retained_rows(&r_inner, k, n, options, Some(context))?;
    qr_assemble(
        q_inner,
        r_inner,
        k,
        keep,
        left_indices,
        right_indices,
        Some(context),
    )
}

/// Select the retained rows of `R`, reading the decision payload through `context`
/// for device-resident factors and directly from host memory otherwise.
fn qr_retained_rows(
    r_inner: &EagerTensor,
    k: usize,
    n: usize,
    options: &QrOptions,
    context: Option<&ExecutionContext>,
) -> Result<Vec<usize>, QrError> {
    if !options.truncate {
        return Ok((0..k).collect());
    }
    // Determine rtol to use; validate upfront across host and device routes.
    let rtol = options.rtol.unwrap_or(default_qr_rtol());
    if !options_rtol_is_valid(rtol) {
        return Err(QrError::InvalidRtol(rtol));
    }

    #[cfg(feature = "tenferro-cuda")]
    if let Some(context) = context {
        if matches!(context, ExecutionContext::Cuda(_)) {
            let parts = resident_row_norms(r_inner, k, context)?;
            return retained_rows_from_scaled_parts(&parts, rtol);
        }
    }
    #[cfg(not(feature = "tenferro-cuda"))]
    let _ = context;

    let value = r_inner
        .value()
        .map_err(|source| QrError::ComputationError(anyhow::Error::new(source)))?;
    match r_inner.dtype() {
        DType::F64 => {
            let values = value
                .as_slice::<f64>()
                .map_err(|source| QrError::ComputationError(anyhow::Error::new(source)))?;
            retain_rows_from_payload(values, k, n, rtol)
        }
        DType::C64 => {
            let values = value
                .as_slice::<Complex64>()
                .map_err(|source| QrError::ComputationError(anyhow::Error::new(source)))?;
            retain_rows_from_payload(values, k, n, rtol)
        }
        other => Err(QrError::ComputationError(anyhow::anyhow!(
            "native QR returned unsupported scalar type {other:?}"
        ))),
    }
}

/// The retained-row decision on a host `R` payload.
///
/// This is the one place the QR truncation policy is applied; the eager, context-scoped and
/// explicit-session QR routes all funnel their `R` payload through it, so a policy change cannot
/// diverge between the frontends.
fn retain_rows_from_payload<T>(
    r_full: &[T],
    k: usize,
    n: usize,
    rtol: f64,
) -> Result<Vec<usize>, QrError>
where
    T: ComplexFloat,
    <T as ComplexFloat>::Real: Into<f64>,
{
    if !options_rtol_is_valid(rtol) {
        return Err(QrError::InvalidRtol(rtol));
    }
    compute_retained_rows_qr_from_dense(r_full, k, n, rtol)
}

/// `rtol` validity shared by every QR route.
fn options_rtol_is_valid(rtol: f64) -> bool {
    rtol.is_finite() && rtol >= 0.0
}

/// Truncated QR on a caller-held explicit session.
///
/// The runtime-free counterpart of [`qr_with`]: the index bookkeeping, the retained-row decision and
/// the factor assembly are the same code paths, while the decomposition runs on `session` and the
/// factors are published as plain host-storage [`IdxTensor`]s. Nothing here enters a session or the
/// eager runtime, so this is the route a scheduler-owned lane uses.
///
/// # Errors
///
/// Returns [`QrError`] when the split is invalid, when `options.rtol` is not finite and nonnegative,
/// when the operand is AD-tracked ([`QrError::UnsupportedStorage`] - this route publishes plain host
/// factors and would silently sever the graph), when the session rejects the decomposition, when the
/// truncation finds a NaN or infinite entry in `R` ([`QrError::ComputationError`]; the row is refused,
/// not dropped), or when a factor cannot be published.
///
/// # Examples
///
/// ```
/// use tensor4all_core::{qr::QrOptions, DynIndex, IdxTensor};
/// use tensor4all_core::qr_with_on_session;
/// use tensor4all_tensorbackend::{explicit::Session, CpuBackend};
///
/// let i = DynIndex::new_dyn(4);
/// let j = DynIndex::new_dyn(3);
/// let data: Vec<f64> = (0..12).map(|x| x as f64).collect();
/// let tensor = IdxTensor::from_dense(vec![i.clone(), j.clone()], data)?;
///
/// let mut backend = CpuBackend::with_threads(1)?;
/// let mut session = Session::new(backend.engine_mut());
/// let (q, r) =
///     qr_with_on_session::<f64>(&mut session, &tensor, std::slice::from_ref(&i), &QrOptions::new())?;
/// assert_eq!(q.dims()[0], 4);
/// assert_eq!(r.dims()[1], 3);
/// assert_eq!(q.dims()[1], r.dims()[0], "the shared bond dimension");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn qr_with_on_session<T>(
    session: &mut tensor4all_tensorbackend::explicit::Session<'_>,
    t: &IdxTensor,
    left_inds: &[DynIndex],
    options: &QrOptions,
) -> Result<(IdxTensor, IdxTensor), QrError>
where
    T: TensorElement + ComplexFloat + tensor4all_tensorbackend::StorageScalar,
    <T as ComplexFloat>::Real: Into<f64>,
{
    if t.tracks_grad() {
        return Err(QrError::UnsupportedStorage(
            crate::defaults::idx_tensor::TRACKED_SESSION_OPERAND_REFUSAL,
        ));
    }
    let (left_indices, right_indices, order) =
        unfold_index_sets(t, left_inds).map_err(|error| {
            QrError::ComputationError(anyhow::anyhow!("Failed to unfold tensor: {error}"))
        })?;
    // Read and reorder the operand's own host payload: entering the eager
    // runtime for a transpose would be a second session entry on this thread.
    let (dims, data) = t
        .host_dense_permuted::<T>(&order)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let left_len = left_indices.len();
    let m = crate::defaults::idx_tensor::checked_product(&dims[..left_len])
        .map_err(QrError::ComputationError)?;
    let n = crate::defaults::idx_tensor::checked_product(&dims[left_len..])
        .map_err(QrError::ComputationError)?;
    let k = m.min(n);
    let matrix = tenferro::Tensor::from_vec_col_major(vec![m, n], data)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let (q_value, r_value) = session
        .qr(&matrix)
        .map_err(|error| QrError::ComputationError(anyhow::anyhow!("{error}")))?;
    let keep = if options.truncate {
        let r_payload = r_value
            .as_slice::<T>()
            .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
        let rtol = options.rtol.unwrap_or(default_qr_rtol());
        retain_rows_from_payload(r_payload, k, n, rtol)?
    } else {
        (0..k).collect()
    };
    let rank = keep.len();
    let q_payload = q_value
        .as_slice::<T>()
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let r_payload = r_value
        .as_slice::<T>()
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let bond_index = DynIndex::new_bond(rank).map_err(|error| {
        QrError::ComputationError(anyhow::anyhow!("Failed to create Link index: {error:?}"))
    })?;

    // `Q` is column-major `[m, k]`: kept columns are the bond axis of the left factor.
    let mut q_data = Vec::with_capacity(m * rank);
    for &column in &keep {
        let start = column.checked_mul(m).ok_or_else(|| {
            QrError::ComputationError(anyhow::anyhow!("QR Q column offset overflows usize"))
        })?;
        let end = start.checked_add(m).ok_or_else(|| {
            QrError::ComputationError(anyhow::anyhow!("QR Q column end overflows usize"))
        })?;
        q_data.extend_from_slice(q_payload.get(start..end).ok_or_else(|| {
            QrError::ComputationError(anyhow::anyhow!("QR Q column {column} is out of bounds"))
        })?);
    }
    // `R` is column-major `[k, n]`: kept rows are gathered within every right column.
    let mut r_data = Vec::with_capacity(rank * n);
    for column in 0..n {
        let base = column.checked_mul(k).ok_or_else(|| {
            QrError::ComputationError(anyhow::anyhow!("QR R column offset overflows usize"))
        })?;
        for &row in &keep {
            let value = r_payload.get(base + row).ok_or_else(|| {
                QrError::ComputationError(anyhow::anyhow!("QR R row {row} is out of bounds"))
            })?;
            r_data.push(*value);
        }
    }

    let mut q_indices = left_indices;
    q_indices.push(bond_index.clone());
    let mut r_indices = vec![bond_index];
    r_indices.extend(right_indices);
    let q = IdxTensor::from_host_dense(q_indices, q_data)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    let r = IdxTensor::from_host_dense(r_indices, r_data)
        .map_err(|error| QrError::ComputationError(anyhow::Error::new(error)))?;
    Ok((q, r))
}

/// Slice the thin factors to the retained rows of `R` (and the matching columns
/// of `Q`) and wrap them as [`IdxTensor`]s.
fn qr_assemble(
    mut q_inner: EagerTensor,
    mut r_inner: EagerTensor,
    k: usize,
    keep: Vec<usize>,
    left_indices: Vec<DynIndex>,
    right_indices: Vec<DynIndex>,
    context: Option<&ExecutionContext>,
) -> Result<(IdxTensor, IdxTensor), QrError> {
    let r = keep.len();
    if r < k {
        q_inner = with_eager_session(
            q_inner.runtime(),
            EngineRoute::context_or_legacy(context),
            |session| session.take_axis(&q_inner, 1, &keep),
        )
        .map_err(|e| QrError::ComputationError(anyhow::anyhow!("{e}")))?;
        r_inner = with_eager_session(
            r_inner.runtime(),
            EngineRoute::context_or_legacy(context),
            |session| session.take_axis(&r_inner, 0, &keep),
        )
        .map_err(|e| QrError::ComputationError(anyhow::anyhow!("{e}")))?;
    }

    let bond_index = DynIndex::new_bond(r)
        .map_err(|e| anyhow::anyhow!("Failed to create Link index: {:?}", e))
        .map_err(QrError::ComputationError)?;

    let mut q_indices = left_indices.clone();
    q_indices.push(bond_index.clone());
    let q_dims: Vec<usize> = q_indices.iter().map(|idx| idx.dim).collect();
    let q_reshaped = with_eager_session(
        q_inner.runtime(),
        EngineRoute::context_or_legacy(context),
        |session| session.reshape(&q_inner, &q_dims),
    )
    .map_err(|e| QrError::ComputationError(anyhow::anyhow!("eager QR Q reshape failed: {e}")))?;
    let q = IdxTensor::from_inner(q_indices, q_reshaped).map_err(QrError::ComputationError)?;

    let mut r_indices = vec![bond_index.clone()];
    r_indices.extend_from_slice(&right_indices);
    let r_dims: Vec<usize> = r_indices.iter().map(|idx| idx.dim).collect();
    let r_reshaped = with_eager_session(
        r_inner.runtime(),
        EngineRoute::context_or_legacy(context),
        |session| session.reshape(&r_inner, &r_dims),
    )
    .map_err(|e| QrError::ComputationError(anyhow::anyhow!("eager QR R reshape failed: {e}")))?;
    let r = IdxTensor::from_inner(r_indices, r_reshaped).map_err(QrError::ComputationError)?;

    Ok((q, r))
}

#[cfg(test)]
mod tests;
