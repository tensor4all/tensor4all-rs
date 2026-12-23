//! Explicit host operations for SRC sketch growth.

use anyhow::{anyhow, ensure, Result};
use num_complex::Complex64;
use tenferro::{Tensor, TensorRead};
use tenferro_linalg::{LinalgOps, RankRevealingQrOptions};
use tenferro_tensor::SliceConfig;
use tensor4all_tensorbackend::{
    explicit::{field_factor, kernel, note_sketch, phase, qr_operations, Session},
    Matrix, SrcErrorEstimate,
};

use super::{
    dense_values_on_session, materialize_on_session, permute_indices_on_session, session_error,
};
use crate::{DynIndex, FactorizeError, FactorizeResult, IdxTensor, IdxTensorError, IndexLike};

/// Concatenate dense host tensors along corresponding indices on `session`.
///
/// `sources` supplies one input index per tensor. `index` replaces that axis in
/// the result and its dimension is the sum of the input axis dimensions.
///
/// # Errors
/// Returns [`IdxTensorError::Operation`] if the tensor list is empty, the
/// source count differs from the tensor count, or a source index is absent.
/// The same variant covers source axes at different positions, mismatched
/// indices on other axes, and an output index that duplicates a retained index
/// or has the wrong dimension. It also covers a source dimension sum that
/// overflows, tracked or non-dense host operands, device-resident operands,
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
    let operands = tensors
        .iter()
        .map(|tensor| tensor.session_dense_operand(OP))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let values = operands
        .into_iter()
        .map(|operand| materialize_on_session(OP, session, operand))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let refs = values
        .iter()
        .map(TensorRead::from_tensor)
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
/// factors. Rank-revealing QR returns a basis and a right factor in the original
/// probe-column order.
///
/// # Errors
/// Returns [`FactorizeError::UnsupportedStorage`] if `sketch` has a scalar type
/// other than `f64` or `Complex64`. [`FactorizeError::ComputationError`]
/// carries the cause if `batch` has zero columns, the sketch axes or previous
/// factors do not match the requested layout, the row dimension overflows,
/// or an operand cannot be read as a dense host tensor. It also covers session
/// or QR failures and a computed rank below `previous.rank` or above the
/// smaller dimension of the combined sketch.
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
        tensor: &IdxTensor,
        indices: &[DynIndex],
        rows: usize,
        columns: usize,
    ) -> Result<Tensor> {
        let ordered = permute_indices_on_session(session, tensor, indices)?;
        let value = materialize_on_session(OP, session, ordered.session_dense_operand(OP)?)?;
        Ok(session.reshape(&value, &[rows, columns])?)
    }
    let rows = left
        .iter()
        .try_fold(1usize, |n, index| n.checked_mul(index.dim()))
        .ok_or_else(|| anyhow!("SRC sketch row dimension overflows"))?;
    ensure!(
        batch.dim() != 0,
        "incremental SRC factorization requires at least one column"
    );
    let mut order = left.to_vec();
    order.push(batch.clone());
    let appended = matrix(session, sketch, &order, rows, batch.dim())?;
    let full = if let Some(previous) = previous {
        let cap = &previous.bond_index;
        let previous_batch = previous
            .right
            .indices()
            .last()
            .ok_or_else(|| anyhow!("previous SRC factor has no batch index"))?;
        *order
            .last_mut()
            .ok_or_else(|| anyhow!("SRC sketch has no batch index"))? = cap.clone();
        let q = matrix(session, &previous.left, &order, rows, cap.dim())?;
        let r = matrix(
            session,
            &previous.right,
            &[cap.clone(), previous_batch.clone()],
            cap.dim(),
            previous_batch.dim(),
        )?;
        let reconstructed = phase("qr rebuild", || session.contraction(&q, &[1], &r, &[0]))?;
        session.engine().concatenate_read(
            &[
                TensorRead::from_tensor(&reconstructed),
                TensorRead::from_tensor(&appended),
            ],
            1,
        )?
    } else {
        appended
    };
    let width = full.shape()[1];
    let operations = field_factor(full.dtype()) * qr_operations(rows, width);
    let decomposition = phase("qr factor", || {
        kernel(1, operations, || {
            full.rank_revealing_qr_with(
                &RankRevealingQrOptions::default().rtol(src_rank_tolerance(rows, width)),
                session.engine(),
            )
        })
    })?;
    let [rank] = decomposition.rank.as_slice::<i64>()? else {
        anyhow::bail!("SRC RRQR did not return one rank value");
    };
    let rank = usize::try_from(*rank)?;
    note_sketch([
        rows,
        previous.map_or(0, |previous| previous.rank),
        batch.dim(),
        rank,
    ]);
    ensure!(
        rank <= rows.min(width),
        "SRC RRQR rank exceeds the sketch dimensions"
    );
    if let Some(previous) = previous {
        ensure!(
            rank >= previous.rank,
            "resident SRC RRQR rank decreased from {} to {rank}",
            previous.rank
        );
    }
    let q = if decomposition.q.shape()[1] == rank {
        decomposition.q
    } else {
        session.engine().slice_read(
            TensorRead::from_tensor(&decomposition.q),
            &SliceConfig {
                starts: vec![0, 0],
                limits: vec![rows, rank],
                strides: vec![1, 1],
            },
        )?
    };
    // As in the context route, Q^H A restores the original column order.
    let adjoint = session.conj(&q)?;
    let right = phase("qr right", || {
        session.contraction(&adjoint, &[0], &full, &[0])
    })?;
    let cap = DynIndex::new_bond(rank)?;
    let batch = DynIndex::new_link(width)?;
    let mut indices = left.to_vec();
    indices.push(cap.clone());
    let dims = indices.iter().map(IndexLike::dim).collect::<Vec<_>>();
    let left = IdxTensor::publish_dense_session_result_owned(indices, session.reshape(&q, &dims)?)?;
    let right = IdxTensor::publish_dense_session_result_owned(vec![cap.clone(), batch], right)?;
    Ok(FactorizeResult::new(left, right, cap, None, rank))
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
        let factor_dtype = if factor.is_c64() {
            tenferro_tensor::DType::C64
        } else {
            tenferro_tensor::DType::F64
        };
        let values = dense_values_on_session::<T>(session, factor, factor.indices())?;
        let matrix = Matrix::from_col_major_vec(rows, cols, values);
        // LU and a solve with as many right-hand sides as rows.
        let n = rows as f64;
        let operations = field_factor(factor_dtype) * (8.0 / 3.0) * n * n * n;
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
