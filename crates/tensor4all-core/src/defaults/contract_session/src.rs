//! Explicit host operations for SRC sketch growth.

use anyhow::{anyhow, ensure, Result};
use num_complex::{Complex64, ComplexFloat};
use tenferro::{Tensor, TensorRead};
use tenferro_linalg::{LinalgOps, RankRevealingQrOptions};
use tenferro_tensor::SliceConfig;
use tensor4all_tensorbackend::{
    explicit::{field_factor, kernel, note_sketch, phase, qr_operations, Session},
    Matrix, NativeTensorReadInput, SrcErrorEstimate,
};

use super::{
    dense_values_on_session, materialize_on_session, permute_indices_on_session, read_operand,
    session_error, with_dense_payload_on_session,
};
use crate::{DynIndex, FactorizeError, FactorizeResult, IdxTensor, IdxTensorError, IndexLike};

/// Concatenate host tensors along corresponding indices on `session`.
///
/// `sources` supplies one input index per tensor. `index` replaces that axis in
/// the result and its dimension is the sum of the input axis dimensions. A
/// diagonal or structured tensor is expanded first; the result is dense.
///
/// # Errors
/// Returns [`IdxTensorError::Operation`] if the tensor list is empty, the
/// source count differs from the tensor count, or a source index is absent.
/// The same variant covers source axes at different positions, mismatched
/// indices on other axes, and an output index that duplicates a retained index
/// or has the wrong dimension. It also covers a source dimension sum that
/// overflows, tracked operands, device-resident operands,
/// and session concatenation failures. [`IdxTensorError::Storage`] preserves
/// an existing deferred storage error or a failure to construct output storage.
///
/// # Examples
/// ```
/// use tensor4all_core::{concatenate_along_index_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// let a = DynIndex::new_dyn(1);
/// let b = DynIndex::new_dyn(2);
/// let x = IdxTensor::from_dense(vec![a.clone()], vec![1.0_f64])?;
/// let y = IdxTensor::from_dense(vec![b.clone()], vec![2.0_f64, 3.0])?;
/// let mut engine = CpuEngine::serial();
/// let result = concatenate_along_index_on_session(
///     &mut Session::new(&mut engine), &[&x, &y], &[a, b], DynIndex::new_dyn(3),
/// )?;
/// assert_eq!(result.dense_host_values::<f64>()?, vec![1.0, 2.0, 3.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn concatenate_along_index_on_session(
    session: &mut Session<'_>,
    tensors: &[&IdxTensor],
    sources: &[DynIndex],
    index: DynIndex,
) -> std::result::Result<IdxTensor, IdxTensorError> {
    const OP: &str = "concatenate_along_index_on_session";
    let (axis, indices) = super::super::idx_tensor::concatenation_layout(tensors, sources, index)?;
    // Admit every operand before the session expands any of them.
    for tensor in tensors {
        tensor.validate_session_payload_operand(OP)?;
    }
    let dense = tensors
        .iter()
        .map(|tensor| with_dense_payload_on_session(OP, session, tensor))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let operands = dense
        .iter()
        .map(|tensor| tensor.session_dense_operand(OP))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let inputs = operands
        .iter()
        .map(|operand| read_operand(OP, operand))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let refs = inputs
        .iter()
        .map(NativeTensorReadInput::as_read)
        .collect::<Vec<_>>();
    let value = session
        .engine()
        .concatenate_read(&refs, axis)
        .map_err(|error| session_error(OP, error))?;
    IdxTensor::publish_dense_session_result_owned(indices, value)
}

/// Factorize an SRC sketch after appending a batch of probe columns on `session`.
///
/// `left` gives the sketch rows in order. `batch` labels the appended columns.
/// When provided, `previous` supplies the existing sketch as a product of its
/// factors, whose left factor must be an isometry from `left` to the bond, as
/// this function returns it. The result extends that basis: its leading columns
/// are the previous left factor, and only the part of the new columns outside
/// its range is factorized, by rank-revealing QR. The right factor is in the
/// original probe-column order. An all-zero sketch gives factors of rank 0,
/// which are a valid `previous`. A `batch` with zero columns returns the factors
/// of `previous`.
///
/// # Errors
/// Returns [`FactorizeError::UnsupportedStorage`] if `sketch` has a scalar type
/// other than `f64` or `Complex64`. [`FactorizeError::ComputationError`]
/// carries the cause if `batch` has zero columns and there is no `previous`,
/// the sketch axes or previous factors do not match the requested layout, the
/// row dimension overflows, the sketch is too large to decide its rank or to
/// store its factors, an operand cannot be read as a dense host tensor or
/// has a NaN or infinite entry, or a factor of `previous` and `sketch` have
/// different scalar types. It also covers session or QR failures.
///
/// # Examples
/// ```
/// use tensor4all_core::{contract_pair_on_session, factorize_src_batch_on_session, DynIndex, IdxTensor, PairwiseContractionOptions};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// let rows = DynIndex::new_dyn(2);
/// let batch = DynIndex::new_dyn(2);
/// let sketch = IdxTensor::from_dense(vec![rows.clone(), batch.clone()], vec![2.0_f64, 0.0, 0.0, 3.0])?;
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let qr = factorize_src_batch_on_session(&mut session, None, &sketch, &batch, &[rows])?;
/// assert_eq!(qr.rank, 2);
/// let reconstructed = contract_pair_on_session(&mut session, &qr.left, &qr.right, PairwiseContractionOptions::new())?;
/// assert_eq!(reconstructed.dense_host_values::<f64>()?, vec![2.0, 0.0, 0.0, 3.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn factorize_src_batch_on_session(
    session: &mut Session<'_>,
    previous: Option<&FactorizeResult<IdxTensor>>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> std::result::Result<FactorizeResult<IdxTensor>, FactorizeError> {
    if !(sketch.is_f64() || sketch.is_c64()) {
        return Err(FactorizeError::UnsupportedStorage(
            "incremental SRC factorization currently supports f64 and Complex64 tensors",
        ));
    }
    factorize_src_batch(session, previous, sketch, batch, left)
        .map_err(FactorizeError::ComputationError)
}

fn factorize_src_batch(
    session: &mut Session<'_>,
    previous: Option<&FactorizeResult<IdxTensor>>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>> {
    const OP: &str = "factorize_src_batch_on_session";
    fn matrix(
        session: &mut Session<'_>,
        name: &str,
        ordered: &IdxTensor,
        rows: usize,
        columns: usize,
    ) -> Result<Tensor> {
        let value = materialize_on_session(OP, session, ordered.session_dense_operand(OP)?)?;
        let finite = if ordered.is_c64() {
            all_finite::<Complex64>(&value)?
        } else {
            all_finite::<f64>(&value)?
        };
        ensure!(finite, "{name} has a NaN or infinite entry");
        Ok(session.reshape(&value, &[rows, columns])?)
    }
    let old_rank = previous.map_or(0, |previous| previous.rank);
    let rows = left
        .iter()
        .try_fold(1usize, |n, index| n.checked_mul(index.dim()))
        .ok_or_else(|| anyhow!("SRC sketch row dimension overflows"))?;
    let with_last = |last: &DynIndex| {
        let mut order = left.to_vec();
        order.push(last.clone());
        order
    };
    ensure!(
        batch.dim() != 0 || previous.is_some(),
        "incremental SRC factorization requires at least one column"
    );
    // Layouts and scalar types first: every operand is read only after all passed.
    let appended = permute_indices_on_session(session, sketch, &with_last(batch))?;
    let factors = if let Some(previous) = previous {
        for (name, factor) in [("left", &previous.left), ("right", &previous.right)] {
            ensure!(
                (factor.is_f64(), factor.is_c64()) == (sketch.is_f64(), sketch.is_c64()),
                "previous SRC {name} factor and the sketch have different scalar types"
            );
        }
        let cap = &previous.bond_index;
        let previous_batch = previous
            .right
            .indices()
            .last()
            .ok_or_else(|| anyhow!("previous SRC factor has no batch index"))?;
        let right_order = [cap.clone(), previous_batch.clone()];
        let q = permute_indices_on_session(session, &previous.left, &with_last(cap))?;
        let r = permute_indices_on_session(session, &previous.right, &right_order)?;
        ensure!(
            cap.dim() <= rows,
            "previous SRC basis has {} columns for {rows} rows",
            cap.dim()
        );
        let q = matrix(session, "previous SRC left factor", &q, rows, cap.dim())?;
        let columns = previous_batch.dim();
        let r = matrix(session, "previous SRC right factor", &r, cap.dim(), columns)?;
        Some((q, r))
    } else {
        None
    };
    let appended = matrix(session, "SRC sketch", &appended, rows, batch.dim())?;
    if let (Some(previous), 0) = (previous, batch.dim()) {
        // Nothing to append; the operands passed the checks of every other batch.
        return Ok(previous.clone());
    }
    let (q, right) = if sketch.is_c64() {
        grow_factors::<Complex64>(session, factors, &appended)?
    } else {
        grow_factors::<f64>(session, factors, &appended)?
    };
    let (rank, width) = (q.shape()[1], right.shape()[1]);
    note_sketch([rows, old_rank, appended.shape()[1], rank]);
    let cap = DynIndex::new_bond(rank)?;
    let batch = DynIndex::new_link(width)?;
    let indices = with_last(&cap);
    let dims = indices.iter().map(IndexLike::dim).collect::<Vec<_>>();
    let left = IdxTensor::publish_dense_session_result_owned(indices, session.reshape(&q, &dims)?)?;
    let right = IdxTensor::publish_dense_session_result_owned(vec![cap.clone(), batch], right)?;
    Ok(FactorizeResult::new(left, right, cap, None, rank))
}

/// Factors of the sketch `[q r, block]`, or of `block` alone without `previous`.
fn grow_factors<T>(
    session: &mut Session<'_>,
    previous: Option<(Tensor, Tensor)>,
    block: &Tensor,
) -> Result<(Tensor, Tensor)>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let old_width = match previous {
        Some((q, r)) if q.shape()[1] > 0 => return append_src_block::<T>(session, q, &r, block),
        // Every column so far is zero.
        Some((_, r)) => r.shape()[1],
        None => 0,
    };
    let rows = block.shape()[0];
    let width = checked_width(old_width, block)?;
    if rows == 0 {
        // Nothing to factorize, at any number of columns.
        return Ok((
            Tensor::from_vec_col_major(vec![0, 0], Vec::<T>::new())?,
            Tensor::from_vec_col_major(vec![0, width], Vec::<T>::new())?,
        ));
    }
    let options = RankRevealingQrOptions::default().rtol(rank_tolerance(rows, width)?);
    let (q, rank) = pivoted_basis(session, block, options)?;
    // Q^H A is the right factor in the original column order.
    let coefficients = phase("qr right", || adjoint_product(session, &q, block))?;
    if old_width == 0 {
        return Ok((q, coefficients));
    }
    let mut right = reserve_entries::<T>(rank, width)?;
    // At most the reserved `rank * width`.
    right.resize(rank * old_width, <T as num_traits::Zero>::zero());
    right.extend_from_slice(coefficients.as_slice::<T>()?);
    Ok((q, Tensor::from_vec_col_major(vec![rank, width], right)?))
}

/// Append `block` to the sketch `q * r` without factorizing the old columns again.
///
/// Returns `[q, q_new]` and `[r, q^H block; 0, q_new^H block]`. `q_new` spans the
/// part of `block` outside the range of `q`: a pivoted QR of the projected block
/// finds its rank, and a second projection removes the rounding error that a
/// block nearly inside the range of `q` leaves in its small remainder. For `m`
/// rows, `p` old and `b` new columns this costs `O(m b (p + b))`.
///
/// The rank threshold is the one of a pivoted QR of the whole sketch, whose
/// leading pivot is the largest column norm of the sketch. `q` has at least one
/// column.
fn append_src_block<T>(
    session: &mut Session<'_>,
    q: Tensor,
    r: &Tensor,
    block: &Tensor,
) -> Result<(Tensor, Tensor)>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let (rows, old_rank, old_width) = (q.shape()[0], q.shape()[1], r.shape()[1]);
    let width = checked_width(old_width, block)?;
    let tolerance = rank_tolerance(rows, width)?;
    // Q is an isometry, so the columns of R have the norms of the old columns.
    let threshold =
        scaled_column_norm::<T>(r, tolerance)?.max(scaled_column_norm::<T>(block, tolerance)?);

    let remainder = phase("qr project", || project_out::<T>(session, &q, block))?;
    let options = RankRevealingQrOptions::default().atol(threshold);
    let (found, found_rank) = pivoted_basis(session, &remainder, options)?;
    // At most `rows - old_rank` directions are left; more can only be rounding.
    let new_rank = found_rank.min(rows - old_rank);
    let q = if new_rank == 0 {
        q
    } else {
        let found = leading_columns(session, found, new_rank)?;
        let found = phase("qr project", || project_out::<T>(session, &q, &found))?;
        let found = phase("qr factor", || session.qr(&found))?.0;
        session.engine().concatenate_read(
            &[TensorRead::from_tensor(&q), TensorRead::from_tensor(&found)],
            1,
        )?
    };

    let rank = old_rank + new_rank;
    let coefficients = phase("qr right", || adjoint_product(session, &q, block))?;
    let mut right = reserve_entries::<T>(rank, width)?;
    for column in r.as_slice::<T>()?.chunks_exact(old_rank) {
        right.extend_from_slice(column);
        right.resize(right.len() + new_rank, <T as num_traits::Zero>::zero());
    }
    right.extend_from_slice(coefficients.as_slice::<T>()?);
    Ok((q, Tensor::from_vec_col_major(vec![rank, width], right)?))
}

/// Columns of the sketch after `block` is appended to `old_width` columns.
fn checked_width(old_width: usize, block: &Tensor) -> Result<usize> {
    old_width
        .checked_add(block.shape()[1])
        .filter(|&width| isize::try_from(width).is_ok())
        .ok_or_else(|| anyhow!("SRC sketch column dimension overflows"))
}

/// [`src_rank_tolerance`], or an error if it would drop every column.
fn rank_tolerance(rows: usize, width: usize) -> Result<f64> {
    let tolerance = src_rank_tolerance(rows, width);
    ensure!(
        tolerance < 1.0,
        "a {rows} x {width} SRC sketch is too large to decide its rank"
    );
    Ok(tolerance)
}

/// Empty storage for a `rank x width` matrix.
fn reserve_entries<T>(rank: usize, width: usize) -> Result<Vec<T>> {
    let entries = rank
        .checked_mul(width)
        .ok_or_else(|| anyhow!("SRC right factor size overflows"))?;
    let mut values = Vec::new();
    values.try_reserve_exact(entries)?;
    Ok(values)
}

fn all_finite<T>(matrix: &Tensor) -> Result<bool>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let values = matrix.as_slice::<T>()?;
    Ok(values.iter().all(|value| value.is_finite()))
}

/// Orthonormal basis of the numerical range of `matrix` and its rank.
fn pivoted_basis(
    session: &mut Session<'_>,
    matrix: &Tensor,
    options: RankRevealingQrOptions,
) -> Result<(Tensor, usize)> {
    let operations =
        field_factor(matrix.dtype()) * qr_operations(matrix.shape()[0], matrix.shape()[1]);
    let decomposition = phase("qr factor", || {
        kernel(1, operations, || {
            matrix.rank_revealing_qr_with(&options, session.engine())
        })
    })?;
    let [rank] = decomposition.rank.as_slice::<i64>()? else {
        anyhow::bail!("SRC RRQR did not return one rank value");
    };
    let rank = usize::try_from(*rank)?;
    ensure!(
        rank <= decomposition.q.shape()[1],
        "SRC RRQR rank exceeds the sketch dimensions"
    );
    Ok((leading_columns(session, decomposition.q, rank)?, rank))
}

fn leading_columns(session: &mut Session<'_>, matrix: Tensor, columns: usize) -> Result<Tensor> {
    if matrix.shape()[1] == columns {
        return Ok(matrix);
    }
    Ok(session.engine().slice_read(
        TensorRead::from_tensor(&matrix),
        &SliceConfig {
            starts: vec![0, 0],
            limits: vec![matrix.shape()[0], columns],
            strides: vec![1, 1],
        },
    )?)
}

/// `q^H x`, conjugating the narrower `x` instead of `q`.
fn adjoint_product(session: &mut Session<'_>, q: &Tensor, x: &Tensor) -> Result<Tensor> {
    let conjugate = session.conj(x)?;
    let product = session.contraction(q, &[0], &conjugate, &[0])?;
    Ok(session.conj(&product)?)
}

/// `x - q (q^H x)`.
fn project_out<T>(session: &mut Session<'_>, q: &Tensor, x: &Tensor) -> Result<Tensor>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let coefficients = adjoint_product(session, q, x)?;
    let inside = session.contraction(q, &[1], &coefficients, &[0])?;
    let outside = x
        .as_slice::<T>()?
        .iter()
        .zip(inside.as_slice::<T>()?)
        .map(|(&value, &inside)| value - inside)
        .collect();
    Ok(Tensor::from_vec_col_major(x.shape().to_vec(), outside)?)
}

/// `factor` times the largest Euclidean column norm of a finite matrix. The norm
/// itself may exceed the range of `f64`.
fn scaled_column_norm<T>(matrix: &Tensor, factor: f64) -> Result<f64>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let values = matrix.as_slice::<T>()?;
    // The larger component, because `abs` of a huge complex entry overflows.
    let size = |value: &T| value.re().abs().max(value.im().abs());
    let scale = values.iter().map(size).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(0.0);
    }
    let largest = values
        .chunks_exact(matrix.shape()[0])
        .map(|column| {
            column
                .iter()
                .map(|value| (value.re() / scale).powi(2) + (value.im() / scale).powi(2))
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    Ok(factor * scale * largest.sqrt())
}

pub(crate) fn src_rank_tolerance(rows: usize, width: usize) -> f64 {
    32.0 * f64::EPSILON * rows.max(width) as f64
}

/// Evaluate the adaptive SRC stopping estimate for a square probe factor.
///
/// The factor's indexed axes are its column-major row and column axes. The
/// general solve uses the caller's session and accepts restored column order.
///
/// # Errors
/// Returns a typed error for a nonsquare or singular factor, unsupported host
/// dtype or storage, or a failed solve.
///
/// # Examples
/// ```
/// use tensor4all_core::{src_error_estimate_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// let tensor = IdxTensor::from_dense(
///     vec![DynIndex::new_dyn(2), DynIndex::new_dyn(2)], vec![2.0_f64, 0.0, 0.0, 3.0],
/// )?;
/// let mut engine = CpuEngine::serial();
/// let estimate = src_error_estimate_on_session(&mut Session::new(&mut engine), &tensor)?;
/// assert!((estimate.norm - 6.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn src_error_estimate_on_session(
    session: &mut Session<'_>,
    factor: &IdxTensor,
) -> std::result::Result<SrcErrorEstimate, FactorizeError> {
    fn estimate<T>(
        session: &mut Session<'_>,
        factor: &IdxTensor,
        rows: usize,
        cols: usize,
    ) -> Result<SrcErrorEstimate>
    where
        T: tensor4all_tensorbackend::MatrixSolveScalar
            + num_complex::ComplexFloat
            + tenferro::TensorScalar,
    {
        let values = dense_values_on_session::<T>(session, factor, factor.indices())?;
        let matrix = Matrix::from_col_major_vec(rows, cols, values);
        // LU and a solve with as many right-hand sides as rows.
        let field = if factor.is_c64() { 4.0 } else { 1.0 };
        let operations = field * (8.0 / 3.0) * (rows as f64).powi(3);
        Ok(kernel(3, operations, || {
            tensor4all_tensorbackend::src_error_estimate_general_in(session.engine(), &matrix)
        })?)
    }
    let [rows, cols] = factor.indices() else {
        return Err(FactorizeError::ComputationError(anyhow!(
            "SRC QR factor must have rank 2, got {}",
            factor.indices().len(),
        )));
    };
    let result = if factor.is_f64() {
        estimate::<f64>(session, factor, rows.dim(), cols.dim())
    } else if factor.is_c64() {
        estimate::<Complex64>(session, factor, rows.dim(), cols.dim())
    } else {
        return Err(FactorizeError::UnsupportedStorage(
            "SRC adaptive estimation currently supports f64 and Complex64 QR factors",
        ));
    };
    result.map_err(FactorizeError::ComputationError)
}
