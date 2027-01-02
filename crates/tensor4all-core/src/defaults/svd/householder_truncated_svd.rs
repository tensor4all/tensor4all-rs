//! Truncated SVD of a tall or wide host matrix that orthogonalizes only the kept vectors.
//!
//! For an `m x n` matrix with `n` columns much fewer than `m` rows, a thin SVD factors `A = Q R`
//! with Householder reflectors, takes the SVD `R = U_R S V^H` of the small `n x n` triangle, and
//! multiplies `Q` into every column of `U_R` to form `U = Q U_R`. A truncation that keeps `r < n`
//! singular directions then throws away `n - r` of those products. [`householder_truncated_svd`]
//! picks the rank from `S` first and applies the stored reflectors to the `r` kept columns of `U_R`
//! only, so it never materializes `Q` and does not backtransform discarded directions. At `r = n` it
//! applies the reflectors to the same number of columns (`n`) as a thin SVD, though total work and
//! wall time need not match (for example, a wide matrix forms explicit host adjoints). A wide
//! matrix is factored through its adjoint `A^H`.
//!
//! Up to floating-point rounding, `S` holds the singular values of `A`. For distinct singular
//! values, the kept columns of `U` and rows of `V^H` match those of a thin SVD up to the phase of
//! each vector; repeated singular values allow unitary rotations within their degenerate subspace,
//! and a truncation cut through a tie need not select the same subspace.

use num_complex::{Complex64, ComplexFloat};
use tenferro::{DType, TensorScalar};
use tenferro_linalg::{LinalgOps, QrOptions, Svd};
use tenferro_tensor::{Engine, Tensor, TensorRead};

use super::{descending_order, SvdError};

/// Aspect ratio `long / short` above which the Householder route serves an operand.
///
/// faer's thin SVD runs a QR first on its own above `11/6`; at or below this ratio it reduces the
/// matrix directly and no orthogonal factor is applied afterwards, so there is nothing to save.
const ASPECT_RATIO_NUMERATOR: u128 = 11;
const ASPECT_RATIO_DENOMINATOR: u128 = 6;

/// Minimum shorter side `min(m, n)` for which [`householder_truncated_svd`] serves an operand.
///
/// `64` is the smallest short side measured without a full-rank loss in the `#1830` release
/// benchmark (`min(m, n) = 32` is up to ~11% slower at full rank); the crossover between `32` and
/// `64` is not measured.
const MIN_SHORT_DIM: usize = 64;

/// The kept part of a truncated SVD as host factors.
pub(super) struct HostTruncatedSvd {
    /// `U[:, :rank]`, column-major `[m, rank]`.
    pub(super) u: Tensor,
    /// The kept singular values, nonincreasing, in the operand's real dtype, shape `[rank]`.
    pub(super) s: Tensor,
    /// `V^H[:rank, :]`, column-major `[rank, n]`.
    pub(super) vh: Tensor,
    /// The kept singular values as `f64`, the same values as `s`.
    pub(super) singular_values: Vec<f64>,
}

/// Whether [`householder_truncated_svd`] serves an `m x n` operand of `dtype`.
///
/// It serves real `f64` and `Complex64` operands with `min(m, n) >= 64` whose longer side exceeds
/// `11/6` times the shorter one. Every other operand keeps the thin SVD.
pub(super) fn householder_truncated_svd_applies(m: usize, n: usize, dtype: DType) -> bool {
    let (short, long) = (m.min(n), m.max(n));
    matches!(dtype, DType::F64 | DType::C64)
        && short >= MIN_SHORT_DIM
        && ASPECT_RATIO_DENOMINATOR * (long as u128) > ASPECT_RATIO_NUMERATOR * (short as u128)
}

/// [`householder_truncated_svd`] at the scalar type `T` of `matrix`.
fn householder_truncated_svd_typed<T>(
    matrix: TensorRead<'_>,
    engine: &mut dyn Engine,
    rank_of: impl FnOnce(&[f64], usize) -> Result<usize, SvdError>,
) -> Result<HostTruncatedSvd, SvdError>
where
    T: TensorScalar + ComplexFloat,
    <T as TensorScalar>::Real: TensorScalar + Into<f64>,
{
    let (m, n) = match matrix.shape() {
        &[m, n] => (m, n),
        shape => {
            return Err(SvdError::ComputationError(anyhow::anyhow!(
                "Householder truncated SVD needs a matrix, got shape {shape:?}"
            )))
        }
    };
    let k = m.min(n);
    // A wide `A` is factored through `A^H = Q R`, so `A = R^H Q^H` and the roles of `U` and `V^H`
    // swap below.
    let tall = m >= n;
    let adjoint;
    let operand = if tall {
        matrix
    } else {
        let values = matrix.as_slice::<T>().map_err(computation_error)?;
        adjoint = Tensor::from_vec_col_major(vec![n, m], adjoint_col_major(values, m, n))
            .map_err(computation_error)?;
        TensorRead::from_tensor(&adjoint)
    };

    #[cfg(test)]
    let operand_shape = [operand.shape()[0], operand.shape()[1]];
    let options = QrOptions::default();
    let qr = operand.householder_qr(engine).map_err(computation_error)?;
    let r_factor = qr.r(options, engine).map_err(computation_error)?;
    let Svd {
        u: u_r,
        s: s_r,
        vh: vh_r,
    } = r_factor.svd(engine).map_err(computation_error)?;

    let KeptDirections {
        u: u_r_kept,
        s,
        vh: vh_r_kept,
        singular_values,
    } = keep_leading_directions::<T>(u_r, s_r, vh_r, rank_of)?;
    let rank = singular_values.len();

    let u_r_kept = Tensor::from_vec_col_major([k, rank], u_r_kept).map_err(computation_error)?;
    #[cfg(test)]
    REFLECTOR_WORK.with(|work| work.set([operand_shape[0], operand_shape[1], u_r_kept.shape()[1]]));
    let q_u_r_kept = qr
        .apply_q_left(&u_r_kept, options, engine)
        .map_err(computation_error)?;

    let (u, vh) = if tall {
        // `A = (Q U_R) S V_R^H`.
        let vh = Tensor::from_vec_col_major([rank, n], vh_r_kept).map_err(computation_error)?;
        (q_u_r_kept, vh)
    } else {
        // `A = R^H Q^H = V_R S (Q U_R)^H`: `U = V_R` and `V^H = (Q U_R)^H`.
        let u = Tensor::from_vec_col_major([m, rank], adjoint_col_major(&vh_r_kept, rank, m))
            .map_err(computation_error)?;
        let q_u_r = q_u_r_kept.as_slice::<T>().map_err(computation_error)?;
        let vh = Tensor::from_vec_col_major([rank, n], adjoint_col_major(q_u_r, n, rank))
            .map_err(computation_error)?;
        (u, vh)
    };
    let s = Tensor::from_vec_col_major([rank], s).map_err(computation_error)?;

    Ok(HostTruncatedSvd {
        u,
        s,
        vh,
        singular_values,
    })
}

/// The leading directions of a thin SVD whose factors are moved out of owned host tensors.
struct KeptDirections<T: TensorScalar> {
    /// The kept columns of `U`, column-major `[rows of U, rank]`.
    u: Vec<T>,
    /// The kept singular values, nonincreasing, in the backend's real dtype.
    s: Vec<<T as TensorScalar>::Real>,
    /// The kept rows of `V^H`, column-major `[rank, columns of V^H]`.
    vh: Vec<T>,
    /// The kept singular values as `f64`, the same values as `s`.
    singular_values: Vec<f64>,
}

/// The leading directions of a thin SVD copied from borrowed host tensors so their backing
/// pool leases return to the backend when dropped.
pub(super) struct CopiedDirections<T> {
    /// The kept columns of `U`, column-major `[rows of U, rank]`.
    pub(super) u: Vec<T>,
    /// The kept rows of `V^H`, column-major `[rank, columns of V^H]`.
    pub(super) vh: Vec<T>,
    /// The kept singular values as `f64`, nonincreasing.
    pub(super) singular_values: Vec<f64>,
}

/// Shared shape check, descending order, and retained-rank decision for a thin SVD.
struct LeadingDirectionPlan {
    u_rows: usize,
    k: usize,
    vh_cols: usize,
    rank: usize,
    singular_values: Vec<f64>,
    sorted: Option<Vec<usize>>,
}

fn plan_leading_directions<T>(
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
    rank_of: impl FnOnce(&[f64], usize) -> Result<usize, SvdError>,
) -> Result<LeadingDirectionPlan, SvdError>
where
    T: TensorScalar,
    <T as TensorScalar>::Real: Into<f64>,
{
    let &[u_rows, u_cols] = u.shape() else {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "SVD factor U must be a matrix, got shape {:?}",
            u.shape()
        )));
    };
    let &[k] = s.shape() else {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "SVD singular values S must be a vector, got shape {:?}",
            s.shape()
        )));
    };
    let &[vh_rows, vh_cols] = vh.shape() else {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "SVD factor V^H must be a matrix, got shape {:?}",
            vh.shape()
        )));
    };
    if u_cols != k || vh_rows != k {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "SVD factor shapes U [{u_rows}, {u_cols}], S [{k}], V^H [{vh_rows}, {vh_cols}] do not share width {k}"
        )));
    }
    let backend_values: Vec<f64> = s
        .as_slice::<<T as TensorScalar>::Real>()
        .map_err(computation_error)?
        .iter()
        .map(|&value| value.into())
        .collect();
    let sorted = descending_order(&backend_values);
    let mut singular_values = match &sorted {
        Some(order) => order.iter().map(|&i| backend_values[i]).collect(),
        None => backend_values,
    };
    let rank = checked_retained_rank(rank_of(&singular_values, k)?, k)?;
    singular_values.truncate(rank);
    Ok(LeadingDirectionPlan {
        u_rows,
        k,
        vh_cols,
        rank,
        singular_values,
        sorted,
    })
}

fn copy_leading_rows<T: Copy>(values: &[T], rows: usize, cols: usize, rank: usize) -> Vec<T> {
    let mut gathered = Vec::with_capacity(rank.saturating_mul(cols));
    for column in values.chunks_exact(rows.max(1)).take(cols) {
        gathered.extend_from_slice(&column[..rank]);
    }
    gathered
}

/// Sorts the thin SVD `u: [m, k]`, `s: [k]`, `vh: [k, n]` by nonincreasing singular value and keeps
/// the leading directions, moving owned host buffers in place when already ordered.
///
/// A backend may return the singular values out of order (#1028), so the rank is chosen on the
/// sorted values and each kept value takes its own column of `U` and row of `V^H` with it.
///
/// # Errors
///
/// Returns the error of `rank_of`, and [`SvdError::ComputationError`] for a rank outside `1..=k` or
/// when a factor is not a host tensor of the matching dtype and shape.
fn keep_leading_directions<T>(
    u: Tensor,
    s: Tensor,
    vh: Tensor,
    rank_of: impl FnOnce(&[f64], usize) -> Result<usize, SvdError>,
) -> Result<KeptDirections<T>, SvdError>
where
    T: TensorScalar,
    <T as TensorScalar>::Real: Into<f64>,
{
    let plan = plan_leading_directions::<T>(&u, &s, &vh, rank_of)?;
    let Some(sorted) = plan.sorted else {
        // Ordered fast path: move U and S in place, and move V^H as well when keeping all `k`
        // directions so `r = k` copies neither factor.
        let mut backend_s = into_col_major_vec::<<T as TensorScalar>::Real>(s)?;
        backend_s.truncate(plan.rank);
        let mut u_kept = into_col_major_vec::<T>(u)?;
        u_kept.truncate(plan.u_rows.checked_mul(plan.rank).ok_or_else(|| {
            SvdError::ComputationError(anyhow::anyhow!("SVD U prefix length overflows usize"))
        })?);
        let vh_kept = if plan.rank == plan.k {
            into_col_major_vec::<T>(vh)?
        } else {
            let vh_values = vh.as_slice::<T>().map_err(computation_error)?;
            copy_leading_rows(vh_values, plan.k, plan.vh_cols, plan.rank)
        };
        return Ok(KeptDirections {
            u: u_kept,
            s: backend_s,
            vh: vh_kept,
            singular_values: plan.singular_values,
        });
    };
    // Unsorted fallback (#1028): permute each kept value with its own column of U and row of V^H.
    let kept = &sorted[..plan.rank];
    let s_values = s
        .as_slice::<<T as TensorScalar>::Real>()
        .map_err(computation_error)?;
    Ok(KeptDirections {
        u: gather_columns(
            u.as_slice::<T>().map_err(computation_error)?,
            plan.u_rows,
            kept,
        )?,
        s: kept.iter().map(|&i| s_values[i]).collect(),
        vh: gather_rows(vh.as_slice::<T>().map_err(computation_error)?, plan.k, kept)?,
        singular_values: plan.singular_values,
    })
}

/// Borrowed counterpart of [`keep_leading_directions`] that copies the kept prefix from `&Tensor`
/// slices without taking ownership of the backend's pooled factor allocations.
///
/// # Errors
///
/// Returns the error of `rank_of`, and [`SvdError::ComputationError`] for a rank outside `1..=k` or
/// when a factor is not a host tensor of the matching dtype and shape.
pub(super) fn copy_leading_directions<T>(
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
    rank_of: impl FnOnce(&[f64], usize) -> Result<usize, SvdError>,
) -> Result<CopiedDirections<T>, SvdError>
where
    T: TensorScalar,
    <T as TensorScalar>::Real: Into<f64>,
{
    let plan = plan_leading_directions::<T>(u, s, vh, rank_of)?;
    let u_values = u.as_slice::<T>().map_err(computation_error)?;
    let vh_values = vh.as_slice::<T>().map_err(computation_error)?;
    let Some(sorted) = plan.sorted else {
        let u_prefix = plan.u_rows.checked_mul(plan.rank).ok_or_else(|| {
            SvdError::ComputationError(anyhow::anyhow!("SVD U prefix length overflows usize"))
        })?;
        let u_kept = u_values
            .get(..u_prefix)
            .ok_or_else(|| {
                SvdError::ComputationError(anyhow::anyhow!("SVD U prefix out of bounds"))
            })?
            .to_vec();
        let vh_kept = if plan.rank == plan.k {
            let vh_len = plan.k.checked_mul(plan.vh_cols).ok_or_else(|| {
                SvdError::ComputationError(anyhow::anyhow!("SVD V^H length overflows usize"))
            })?;
            vh_values
                .get(..vh_len)
                .ok_or_else(|| {
                    SvdError::ComputationError(anyhow::anyhow!("SVD V^H payload out of bounds"))
                })?
                .to_vec()
        } else {
            copy_leading_rows(vh_values, plan.k, plan.vh_cols, plan.rank)
        };
        return Ok(CopiedDirections {
            u: u_kept,
            vh: vh_kept,
            singular_values: plan.singular_values,
        });
    };
    let kept = &sorted[..plan.rank];
    Ok(CopiedDirections {
        u: gather_columns(u_values, plan.u_rows, kept)?,
        vh: gather_rows(vh_values, plan.k, kept)?,
        singular_values: plan.singular_values,
    })
}

/// Move the owned column-major host buffer out of `tensor` without copying its elements.
pub(super) fn into_col_major_vec<T: TensorScalar>(tensor: Tensor) -> Result<Vec<T>, SvdError> {
    match tensor.into_vec_col_major::<T>() {
        Ok((_, values)) => Ok(values),
        Err(failure) => Err(computation_error(failure.into_parts().1)),
    }
}

/// `rank` when it lies in `1..=k`, the range a truncated SVD of width `k > 0` can keep.
///
/// # Errors
///
/// Returns [`SvdError::ComputationError`] for a rank outside that range.
fn checked_retained_rank(rank: usize, k: usize) -> Result<usize, SvdError> {
    if rank > k || (rank == 0 && k > 0) {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "retained SVD rank {rank} is outside 1..={k}"
        )));
    }
    Ok(rank)
}

/// The columns `columns` of the column-major `[rows, _]` matrix `values`, in that order.
///
/// # Errors
///
/// Returns [`SvdError::ComputationError`] when a column lies outside `values`.
fn gather_columns<T: Copy>(
    values: &[T],
    rows: usize,
    columns: &[usize],
) -> Result<Vec<T>, SvdError> {
    let mut gathered = Vec::with_capacity(rows.saturating_mul(columns.len()));
    for &column in columns {
        let start = column.checked_mul(rows).ok_or_else(|| {
            SvdError::ComputationError(anyhow::anyhow!("SVD column offset overflows usize"))
        })?;
        let column_values = start
            .checked_add(rows)
            .and_then(|end| values.get(start..end))
            .ok_or_else(|| {
                SvdError::ComputationError(anyhow::anyhow!("SVD column {column} is out of bounds"))
            })?;
        gathered.extend_from_slice(column_values);
    }
    Ok(gathered)
}

/// The rows `row_indices` of the column-major `[rows, _]` matrix `values`, in that order, as a
/// column-major `[row_indices.len(), _]` matrix.
///
/// # Errors
///
/// Returns [`SvdError::ComputationError`] when a row lies outside the matrix or `values` is not a
/// whole number of columns.
fn gather_rows<T: Copy>(
    values: &[T],
    rows: usize,
    row_indices: &[usize],
) -> Result<Vec<T>, SvdError> {
    if row_indices.iter().any(|&row| row >= rows)
        || (rows > 0 && !values.len().is_multiple_of(rows))
    {
        return Err(SvdError::ComputationError(anyhow::anyhow!(
            "SVD rows {row_indices:?} do not fit a matrix of {rows} rows and {} values",
            values.len()
        )));
    }
    let columns = values.len().checked_div(rows).unwrap_or(0);
    let mut gathered = Vec::with_capacity(row_indices.len().saturating_mul(columns));
    for column in values.chunks_exact(rows.max(1)).take(columns) {
        gathered.extend(row_indices.iter().map(|&row| column[row]));
    }
    Ok(gathered)
}

/// The conjugate transpose `[columns, rows]` of the column-major `[rows, columns]` matrix.
fn adjoint_col_major<T: ComplexFloat>(values: &[T], rows: usize, columns: usize) -> Vec<T> {
    let mut adjoint = Vec::with_capacity(values.len());
    for row in 0..rows {
        adjoint.extend((0..columns).map(|column| values[row + rows * column].conj()));
    }
    adjoint
}

fn computation_error(error: impl std::error::Error + Send + Sync + 'static) -> SvdError {
    SvdError::ComputationError(anyhow::Error::new(error))
}

/// Truncated SVD of the `m x n` host matrix `matrix`, with the rank chosen by `rank_of`.
///
/// `rank_of` receives the nonincreasing singular values and the full width `k = min(m, n)`, and
/// returns the number of leading singular directions to keep, in `1..=k`. The operand must be one
/// that [`householder_truncated_svd_applies`] accepts, resident on the host, and `engine` a CPU
/// engine: the reflectors are applied by the CPU provider only.
///
/// # Errors
///
/// Returns the error of `rank_of`, and [`SvdError::ComputationError`] for a dtype other than `F64`
/// and `C64`, for a rank outside `1..=k`, and when the QR, the SVD of `R`, the application of `Q`
/// or a host read of a factor fails.
pub(super) fn householder_truncated_svd(
    matrix: TensorRead<'_>,
    engine: &mut dyn Engine,
    rank_of: impl FnOnce(&[f64], usize) -> Result<usize, SvdError>,
) -> Result<HostTruncatedSvd, SvdError> {
    #[cfg(test)]
    HOUSEHOLDER_ROUTE_CALLS.with(|calls| calls.set(calls.get() + 1));
    match matrix.dtype() {
        DType::F64 => householder_truncated_svd_typed::<f64>(matrix, engine, rank_of),
        DType::C64 => householder_truncated_svd_typed::<Complex64>(matrix, engine, rank_of),
        other => Err(SvdError::ComputationError(anyhow::anyhow!(
            "Householder truncated SVD serves F64 and C64 operands, not {other:?}"
        ))),
    }
}

#[cfg(test)]
thread_local! {
    /// Calls of [`householder_truncated_svd`] on this thread, so a test can tell which route ran:
    /// both routes return the same factors up to rounding.
    pub(super) static HOUSEHOLDER_ROUTE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };

    /// `[rows, columns]` of the matrix the last call on this thread factored by QR, and the number
    /// of columns it applied the reflectors to. Extra columns, or the QR of a wide matrix, give the
    /// same factors and only cost time.
    static REFLECTOR_WORK: std::cell::Cell<[usize; 3]> = const { std::cell::Cell::new([0; 3]) };
}

#[cfg(test)]
mod tests;
