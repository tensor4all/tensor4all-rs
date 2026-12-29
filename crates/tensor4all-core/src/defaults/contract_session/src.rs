//! Explicit host operations for SRC sketch growth.

use anyhow::{anyhow, ensure, Result};
use num_complex::{Complex64, ComplexFloat};
use tenferro::{DType, Tensor, TensorRead};
use tenferro_linalg::{LinalgOps, RankRevealingQrOptions};
use tenferro_tensor::SliceConfig;
use tensor4all_tensorbackend::{
    explicit::Session, Matrix, NativeTensorReadInput, SrcErrorEstimate,
};

use super::{
    contiguous_input, dense_values_on_session, materialize_on_session, permute_indices_on_session,
    read_operand, session_error, with_dense_payload_on_session,
};
use crate::tensor_like::{BasisValues, InverseAdjoint, SessionBasis};
use crate::{
    DynIndex, FactorizeError, FactorizeResult, IdxTensor, IdxTensorError, IndexLike,
    ProbeBatchGrowth, TensorFactorizationLike,
};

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
    ensure_supported(sketch)?;
    let mut step = || {
        let factors = match previous {
            Some(previous) => {
                let cap = &previous.bond_index;
                let q = read_basis(session, &previous.left, cap, left)?;
                Some((q, &previous.right, cap))
            }
            None => None,
        };
        match (
            append_batch(session, factors, sketch, batch, left)?,
            previous,
        ) {
            ((q, Some(right)), _) => Ok(IdxTensor::finish_probe_batch(
                deferred_growth(q, right, left)?,
                left,
            )?),
            // Nothing was appended.
            ((_, None), Some(previous)) => Ok(previous.clone()),
            ((_, None), None) => Err(no_columns()),
        }
    };
    step().map_err(FactorizeError::ComputationError)
}

/// Grow an adaptive SRC factorization by a batch of probe columns on `session`,
/// taking over the previous growth value.
///
/// The factorization is the one of [`factorize_src_batch_on_session`], which
/// returns a complete left factor and therefore copies it in every step. This
/// function keeps the left factor in one buffer inside the growth value and
/// appends the new columns there. Use it for a loop over many batches that needs
/// only [`ProbeBatchGrowth::right`] between steps, and call
/// [`TensorFactorizationLike::finish_probe_batch`] after the last one.
///
/// `left` gives the sketch rows in order and `batch` labels the appended
/// columns. The left factor of a `previous` from another growth route, or grown
/// with another order of `left`, is copied once. A `batch` with zero columns
/// returns the factors of `previous`.
///
/// # Errors
/// The errors of [`factorize_src_batch_on_session`]. A failed step also consumes
/// `previous`.
///
/// # Examples
/// ```
/// use tensor4all_core::{contract_pair_on_session, grow_src_batch_on_session, DynIndex, IdxTensor, PairwiseContractionOptions, TensorFactorizationLike};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// let rows = [DynIndex::new_dyn(2)];
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let mut growth = None;
/// for column in [vec![2.0_f64, 0.0], vec![0.0, 3.0]] {
///     let batch = DynIndex::new_dyn(1);
///     let sketch = IdxTensor::from_dense(vec![rows[0].clone(), batch.clone()], column)?;
///     growth = Some(grow_src_batch_on_session(&mut session, growth, &sketch, &batch, &rows)?);
/// }
/// let qr = IdxTensor::finish_probe_batch(growth.unwrap(), &rows)?;
/// assert_eq!(qr.rank, 2);
/// let product = contract_pair_on_session(&mut session, &qr.left, &qr.right, PairwiseContractionOptions::new())?;
/// let values = product.dense_host_values::<f64>()?;
/// assert!(values.iter().zip([2.0, 0.0, 0.0, 3.0]).all(|(a, b)| (a - b).abs() < 1e-14));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn grow_src_batch_on_session(
    session: &mut Session<'_>,
    previous: Option<ProbeBatchGrowth<IdxTensor>>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> std::result::Result<ProbeBatchGrowth<IdxTensor>, FactorizeError> {
    ensure_supported(sketch)?;
    let mut previous = previous;
    let inverse_adjoint = previous
        .as_mut()
        .and_then(ProbeBatchGrowth::take_inverse_adjoint);
    let step = || {
        let (previous, q) = match previous {
            Some(previous) => {
                let (previous, q) = take_basis(session, previous, left)?;
                (Some(previous), Some(q))
            }
            None => (None, None),
        };
        let factors = previous
            .as_ref()
            .zip(q)
            .map(|(previous, q)| (q, &previous.right, &previous.bond_index));
        match (
            append_batch(session, factors, sketch, batch, left)?,
            previous,
        ) {
            ((q, Some(right)), _) => deferred_growth(q, right, left),
            ((q, None), Some(previous)) => Ok(previous.with_session_basis(session_basis(q, left)?)),
            ((_, None), None) => Err(no_columns()),
        }
    };
    let mut growth = step().map_err(FactorizeError::ComputationError)?;
    growth.set_inverse_adjoint(inverse_adjoint);
    Ok(growth)
}

const APPEND: &str = "factorize_src_batch_on_session";

fn ensure_supported(sketch: &IdxTensor) -> std::result::Result<(), FactorizeError> {
    if sketch.is_f64() || sketch.is_c64() {
        return Ok(());
    }
    Err(FactorizeError::UnsupportedStorage(
        "incremental SRC factorization currently supports f64 and Complex64 tensors",
    ))
}

fn no_columns() -> anyhow::Error {
    anyhow!("incremental SRC factorization requires at least one column")
}

/// `left` followed by `last`, the axis order of a sketch and of its left factor.
fn with_last(left: &[DynIndex], last: &DynIndex) -> Vec<DynIndex> {
    let mut order = left.to_vec();
    order.push(last.clone());
    order
}

fn row_count(left: &[DynIndex]) -> Result<usize> {
    left.iter()
        .try_fold(1usize, |n, index| n.checked_mul(index.dim()))
        .ok_or_else(|| anyhow!("SRC sketch row dimension overflows"))
}

/// Move the values of `tensor` into a tensor of another shape, without a copy.
fn into_shape<T: tenferro::TensorScalar>(tensor: Tensor, shape: Vec<usize>) -> Result<Tensor> {
    Ok(Tensor::from_vec_col_major(
        shape,
        into_values::<T>(tensor)?,
    )?)
}

fn into_values<T: tenferro::TensorScalar>(tensor: Tensor) -> Result<Vec<T>> {
    match tensor.into_vec_col_major::<T>() {
        Ok((_, values)) => Ok(values),
        Err(failure) => Err(failure.into_parts().1.into()),
    }
}

/// Copy a tensor whose last axis labels the columns into a finite matrix.
fn read_matrix(
    session: &mut Session<'_>,
    name: &str,
    ordered: &IdxTensor,
    rows: usize,
    columns: usize,
) -> Result<Tensor> {
    fn finite_matrix<T>(value: Tensor, name: &str, shape: Vec<usize>) -> Result<Tensor>
    where
        T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
    {
        ensure_finite(value.as_slice::<T>()?, name)?;
        into_shape::<T>(value, shape)
    }
    let value = materialize_on_session(APPEND, session, ordered.session_dense_operand(APPEND)?)?;
    let shape = vec![rows, columns];
    if ordered.is_c64() {
        finite_matrix::<Complex64>(value, name, shape)
    } else {
        finite_matrix::<f64>(value, name, shape)
    }
}

/// Copy the left factor of a previous step into a matrix.
fn read_basis(
    session: &mut Session<'_>,
    factor: &IdxTensor,
    cap: &DynIndex,
    left: &[DynIndex],
) -> Result<Tensor> {
    ensure!(
        factor.is_f64() || factor.is_c64(),
        "previous SRC left factor and the sketch have different scalar types"
    );
    let rows = row_count(left)?;
    let ordered = permute_indices_on_session(session, factor, &with_last(left, cap))?;
    ensure!(
        cap.dim() <= rows,
        "previous SRC basis has {} columns for {rows} rows",
        cap.dim()
    );
    read_matrix(
        session,
        "previous SRC left factor",
        &ordered,
        rows,
        cap.dim(),
    )
}

/// Split the left factor off `growth` as a matrix with the rows `left`.
fn take_basis(
    session: &mut Session<'_>,
    growth: ProbeBatchGrowth<IdxTensor>,
    left: &[DynIndex],
) -> Result<(ProbeBatchGrowth<IdxTensor>, Tensor)> {
    let growth = match growth.take_session_basis() {
        (growth, Some(basis)) if basis.left == left => {
            let q = basis_tensor(basis.q, vec![row_count(left)?, growth.bond_index.dim()])?;
            return Ok((growth, q));
        }
        (growth, Some(basis)) => growth.with_session_basis(basis),
        (growth, None) => growth,
    };
    let factors = IdxTensor::finish_probe_batch(growth, left)?;
    let q = read_basis(session, &factors.left, &factors.bond_index, left)?;
    Ok((ProbeBatchGrowth::from_factorization(factors), q))
}

/// A growth value that keeps `q` as its buffer.
fn deferred_growth(
    q: Tensor,
    right: Tensor,
    left: &[DynIndex],
) -> Result<ProbeBatchGrowth<IdxTensor>> {
    let (rank, width) = (q.shape()[1], right.shape()[1]);
    let cap = DynIndex::new_bond(rank)?;
    let batch = DynIndex::new_link(width)?;
    let right = IdxTensor::publish_dense_session_result_owned(vec![cap.clone(), batch], right)?;
    let basis = session_basis(q, left)?;
    Ok(ProbeBatchGrowth::on_session(right, cap, rank, basis))
}

/// Move the matrix `q` into the buffer of a growth value.
fn session_basis(q: Tensor, left: &[DynIndex]) -> Result<SessionBasis> {
    let q = if q.dtype() == DType::C64 {
        BasisValues::C64(into_values(q)?)
    } else {
        BasisValues::F64(into_values(q)?)
    };
    let left = left.to_vec();
    Ok(SessionBasis { q, left })
}

/// Move the buffer of a growth value into a tensor.
fn basis_tensor(values: BasisValues, shape: Vec<usize>) -> Result<Tensor> {
    Ok(match values {
        BasisValues::F64(values) => Tensor::from_vec_col_major(shape, values)?,
        BasisValues::C64(values) => Tensor::from_vec_col_major(shape, values)?,
    })
}

/// Publish the left factor of a finished growth without copying it.
pub(crate) fn publish_basis(basis: SessionBasis, cap: &DynIndex) -> Result<IdxTensor> {
    let SessionBasis { mut q, left } = basis;
    // The buffer may hold room for batches that never came.
    match &mut q {
        BasisValues::F64(values) => values.shrink_to_fit(),
        BasisValues::C64(values) => values.shrink_to_fit(),
    }
    let indices = with_last(&left, cap);
    let shape = indices.iter().map(IndexLike::dim).collect::<Vec<_>>();
    let q = basis_tensor(q, shape)?;
    Ok(IdxTensor::publish_dense_session_result_owned(indices, q)?)
}

/// Append a batch to the previous basis, right factor and bond index.
///
/// Returns the grown basis and right factor, or the unchanged basis alone if
/// `batch` has no columns.
fn append_batch(
    session: &mut Session<'_>,
    previous: Option<(Tensor, &IdxTensor, &DynIndex)>,
    sketch: &IdxTensor,
    batch: &DynIndex,
    left: &[DynIndex],
) -> Result<(Tensor, Option<Tensor>)> {
    let rows = row_count(left)?;
    ensure!(batch.dim() != 0 || previous.is_some(), no_columns());
    let appended = permute_indices_on_session(session, sketch, &with_last(left, batch))?;
    let Some((q, right, cap)) = previous else {
        let block = read_matrix(session, "SRC sketch", &appended, rows, batch.dim())?;
        let (q, right) = grow(session, None, &block)?;
        return Ok((q, Some(right)));
    };
    for (name, dtype) in [("left", Some(q.dtype())), ("right", scalar_type(right))] {
        ensure!(
            dtype == scalar_type(sketch),
            "previous SRC {name} factor and the sketch have different scalar types"
        );
    }
    let previous_batch = right
        .indices()
        .last()
        .ok_or_else(|| anyhow!("previous SRC factor has no batch index"))?;
    let right_order = [cap.clone(), previous_batch.clone()];
    let right = permute_indices_on_session(session, right, &right_order)?;
    ensure!(
        q.shape() == [rows, cap.dim()],
        "previous SRC basis has shape {:?} for {rows} rows and rank {}",
        q.shape(),
        cap.dim()
    );
    let operand = right.session_dense_operand(APPEND)?;
    let input = contiguous_input(APPEND, session, &operand)?;
    let r = input.as_read();
    if sketch.is_c64() {
        ensure_finite(r.as_slice::<Complex64>()?, "previous SRC right factor")?;
    } else {
        ensure_finite(r.as_slice::<f64>()?, "previous SRC right factor")?;
    }
    let block = read_matrix(session, "SRC sketch", &appended, rows, batch.dim())?;
    if batch.dim() == 0 {
        return Ok((q, None));
    }
    let (q, right) = grow(session, Some((q, r)), &block)?;
    Ok((q, Some(right)))
}

/// The scalar type of a tensor this module supports, or `None`.
fn scalar_type(tensor: &IdxTensor) -> Option<DType> {
    if tensor.is_f64() {
        Some(DType::F64)
    } else {
        tensor.is_c64().then_some(DType::C64)
    }
}

fn grow(
    session: &mut Session<'_>,
    previous: Option<(Tensor, TensorRead<'_>)>,
    block: &Tensor,
) -> Result<(Tensor, Tensor)> {
    if block.dtype() == DType::C64 {
        grow_factors::<Complex64>(session, previous, block)
    } else {
        grow_factors::<f64>(session, previous, block)
    }
}

/// Factors of the sketch `[q r, block]`, or of `block` alone without `previous`.
fn grow_factors<T>(
    session: &mut Session<'_>,
    previous: Option<(Tensor, TensorRead<'_>)>,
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
    let options = RankRevealingQrOptions::default().atol(rank_tolerance(rows, width)?);
    let unit = per_column_norm::<T>(block, block)?;
    let (q, rank) = pivoted_basis(session, &unit, options)?;
    // Q^H A is the right factor in the original column order.
    let coefficients = adjoint_product(session, &q, block)?;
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
/// Appends to the buffer of `q`, so the old columns are not copied again (#1900).
/// Returns `[q, q_new]` and `[r, q^H block; 0, q_new^H block]`. `q_new` spans the
/// part of `block` outside the range of `q`: a pivoted QR of the projected block
/// finds its rank, and a second projection removes the rounding error that a
/// block nearly inside the range of `q` leaves in its small remainder. For `m`
/// rows, `p` old and `b` new columns this costs `O(m b (p + b))`.
///
/// A column is dependent if its remainder is rounding of that column. Its norm,
/// not the largest one, sets the scale: sketch columns can differ by many orders
/// of magnitude, and a small one can hold the only trace of a direction (#1968).
/// `q` has at least one column.
fn append_src_block<T>(
    session: &mut Session<'_>,
    q: Tensor,
    r: &TensorRead<'_>,
    block: &Tensor,
) -> Result<(Tensor, Tensor)>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let (rows, old_rank, old_width) = (q.shape()[0], q.shape()[1], r.shape()[1]);
    let width = checked_width(old_width, block)?;
    let tolerance = rank_tolerance(rows, width)?;
    let (coefficients, remainder) = project_out::<T>(session, &q, block)?;
    let options = RankRevealingQrOptions::default().atol(tolerance);
    let remainder = per_column_norm::<T>(&remainder, block)?;
    let (found, found_rank) = pivoted_basis(session, &remainder, options)?;
    // At most `rows - old_rank` directions are left; more can only be rounding.
    let new_rank = found_rank.min(rows - old_rank);
    let (q, new_coefficients) = if new_rank == 0 {
        (q, None)
    } else {
        let found = leading_columns(session, found, new_rank)?;
        let (_, found) = project_out::<T>(session, &q, &found)?;
        let found = session.qr(&found)?.0;
        let new_coefficients = adjoint_product(session, &found, block)?;
        let found = found.as_slice::<T>()?;
        let mut values = into_values::<T>(q)?;
        // Room grows geometrically, so all batches together move each column a
        // bounded number of times.
        values.try_reserve(found.len())?;
        values.extend_from_slice(found);
        let q = Tensor::from_vec_col_major(vec![rows, old_rank + new_rank], values)?;
        (q, Some(new_coefficients))
    };

    let rank = old_rank + new_rank;
    let mut right = reserve_entries::<T>(rank, width)?;
    for column in r.as_slice::<T>()?.chunks_exact(old_rank) {
        right.extend_from_slice(column);
        right.resize(right.len() + new_rank, <T as num_traits::Zero>::zero());
    }
    let new_coefficients = match &new_coefficients {
        Some(values) => values.as_slice::<T>()?,
        None => &[],
    };
    for (column, values) in coefficients
        .as_slice::<T>()?
        .chunks_exact(old_rank)
        .enumerate()
    {
        right.extend_from_slice(values);
        right.extend_from_slice(&new_coefficients[column * new_rank..(column + 1) * new_rank]);
    }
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

fn ensure_finite<T: ComplexFloat>(values: &[T], name: &str) -> Result<()> {
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "{name} has a NaN or infinite entry"
    );
    Ok(())
}

/// Orthonormal basis of the numerical range of `matrix` and its rank.
fn pivoted_basis(
    session: &mut Session<'_>,
    matrix: &Tensor,
    options: RankRevealingQrOptions,
) -> Result<(Tensor, usize)> {
    let decomposition = matrix.rank_revealing_qr_with(&options, session.engine())?;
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

/// `q^H x` and `x - q (q^H x)`.
fn project_out<T>(session: &mut Session<'_>, q: &Tensor, x: &Tensor) -> Result<(Tensor, Tensor)>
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
    let outside = Tensor::from_vec_col_major(x.shape().to_vec(), outside)?;
    Ok((coefficients, outside))
}

/// Divide each column of `matrix` by the norm of the same column of `reference`.
/// The entries are finite; the norm itself may exceed the range of `f64`. A
/// column with a zero reference stays as it is.
fn per_column_norm<T>(matrix: &Tensor, reference: &Tensor) -> Result<Tensor>
where
    T: tenferro::TensorScalar + ComplexFloat<Real = f64>,
{
    let rows = reference.shape()[0];
    let mut values = matrix.as_slice::<T>()?.to_vec();
    let columns = reference.as_slice::<T>()?.chunks_exact(rows);
    for (values, reference) in values.chunks_exact_mut(rows).zip(columns) {
        // The larger component, because `abs` of a huge complex entry overflows.
        let size = |value: &T| value.re().abs().max(value.im().abs());
        let scale = reference.iter().map(size).fold(0.0, f64::max);
        if scale == 0.0 {
            continue;
        }
        let part = |value: f64| (value / scale).powi(2);
        let norm = reference
            .iter()
            .map(|value| part(value.re()) + part(value.im()))
            .sum::<f64>()
            .sqrt();
        let real = |value: f64| {
            <T as num_traits::NumCast>::from(value)
                .ok_or_else(|| anyhow!("SRC column norm is not representable"))
        };
        // The root keeps the reciprocal finite, and complex division would
        // square the scale.
        let root = real(scale.sqrt().recip())?;
        let norm = real(norm.recip())?;
        for value in values {
            *value = *value * root * root * norm;
        }
    }
    Ok(Tensor::from_vec_col_major(matrix.shape().to_vec(), values)?)
}

pub(crate) fn src_rank_tolerance(rows: usize, width: usize) -> f64 {
    32.0 * f64::EPSILON * rows.max(width) as f64
}

/// Evaluate the adaptive SRC stopping estimate for the current step of `growth`.
///
/// The estimate needs the inverse of [`ProbeBatchGrowth::right`]. It is kept in
/// `growth`, and [`grow_src_batch_on_session`] hands it to the next step, whose
/// estimate then computes only the part of the new columns. An inverse that has
/// lost accuracy is computed again.
///
/// # Errors
/// Returns [`FactorizeError::ComputationError`] for a right factor that is zero,
/// singular or that cannot be read as a dense host tensor, and for a failed
/// solve. A rank below the number of probe columns is allowed: the estimate then
/// includes a bound for the dropped columns and is computed from scratch.
/// Returns [`FactorizeError::UnsupportedStorage`] for a scalar type other than
/// `f64` or `Complex64`.
///
/// # Examples
/// ```
/// use tensor4all_core::{grow_src_batch_on_session, src_batch_error_estimate_on_session, DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// let rows = [DynIndex::new_dyn(3)];
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let mut growth = None;
/// for (column, expected) in [(vec![2.0_f64, 0.0, 0.0], 2.0), (vec![0.0, 3.0, 0.0], 6.5_f64.sqrt())] {
///     let batch = DynIndex::new_dyn(1);
///     let sketch = IdxTensor::from_dense(vec![rows[0].clone(), batch.clone()], column)?;
///     let mut next = grow_src_batch_on_session(&mut session, growth, &sketch, &batch, &rows)?;
///     let estimate = src_batch_error_estimate_on_session(&mut session, &mut next)?;
///     assert!((estimate.error - expected).abs() < 1e-12);
///     assert!((estimate.norm - expected).abs() < 1e-12);
///     growth = Some(next);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn src_batch_error_estimate_on_session(
    session: &mut Session<'_>,
    growth: &mut ProbeBatchGrowth<IdxTensor>,
) -> std::result::Result<SrcErrorEstimate, FactorizeError> {
    fn estimate<T>(
        session: &mut Session<'_>,
        factor: &IdxTensor,
        sketch_rows: Option<usize>,
        inverse_adjoint: Option<Matrix<T>>,
    ) -> Result<(SrcErrorEstimate, Option<Matrix<T>>)>
    where
        T: tensor4all_tensorbackend::MatrixSolveScalar
            + tensor4all_tensorbackend::BlasMul
            + ComplexFloat
            + tenferro::TensorScalar,
    {
        let [rows, cols] = factor.indices() else {
            return Err(anyhow!(
                "SRC QR factor must have rank 2, got {}",
                factor.indices().len(),
            ));
        };
        let values = dense_values_on_session::<T>(session, factor, factor.indices())?;
        let matrix = Matrix::from_col_major_vec(rows.dim(), cols.dim(), values);
        if let Some(sketch_rows) = sketch_rows.filter(|_| rows.dim() < cols.dim()) {
            let estimate = tensor4all_tensorbackend::src_error_estimate_rank_deficient_in(
                session.engine(),
                &matrix,
                sketch_rows,
            )?;
            return Ok((estimate, None));
        }
        let (estimate, inverse) = tensor4all_tensorbackend::src_error_estimate_updated_in(
            session.engine(),
            &matrix,
            inverse_adjoint.as_ref(),
        )?;
        Ok((estimate, Some(inverse)))
    }
    let sketch_rows = growth.sketch_rows();
    let kept = growth.take_inverse_adjoint();
    let result = if growth.right.is_f64() {
        let kept = match kept {
            Some(InverseAdjoint::F64(kept)) => Some(kept),
            _ => None,
        };
        estimate(session, &growth.right, sketch_rows, kept)
            .map(|(estimate, inverse)| (estimate, inverse.map(InverseAdjoint::F64)))
    } else if growth.right.is_c64() {
        let kept = match kept {
            Some(InverseAdjoint::C64(kept)) => Some(kept),
            _ => None,
        };
        estimate(session, &growth.right, sketch_rows, kept)
            .map(|(estimate, inverse)| (estimate, inverse.map(InverseAdjoint::C64)))
    } else {
        return Err(FactorizeError::UnsupportedStorage(
            "SRC adaptive estimation currently supports f64 and Complex64 QR factors",
        ));
    };
    let (estimate, inverse) = result.map_err(FactorizeError::ComputationError)?;
    growth.set_inverse_adjoint(inverse);
    Ok(estimate)
}

#[cfg(test)]
mod tests;
