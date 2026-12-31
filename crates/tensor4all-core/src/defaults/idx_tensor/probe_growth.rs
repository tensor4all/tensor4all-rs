//! Owned adaptive-SRC growth for `IdxTensor` (#696).
//!
//! [`TensorFactorizationLike::grow_probe_batch`] hands the host
//! [`IncrementalQr`] state from step to step by value, so a growth step appends
//! into the state's private workspace instead of deep-cloning it, and the left
//! (`Q`) factor stays inside the state until [`finish_probe_batch_host`]
//! materializes it once. The represented factorization, and every value it
//! materializes, is the one the borrowed
//! [`TensorFactorizationLike::factorize_probe_batch_incremental`] path
//! produces.

use super::IdxTensor;
use crate::defaults::DynIndex;
use crate::tensor_like::{
    FactorizeError, FactorizeResult, ProbeBatchGrowth, TensorFactorizationLike,
};
#[cfg(feature = "global-defaults")]
use crate::{index_like::IndexLike, tensor_like::IncrementalQrState};
use num_complex::Complex64;
use tenferro::DType;
use tenferro_ad::{CompareDir, EagerSession, EagerTensor};
use tensor4all_tensorbackend::SrcErrorEstimate;
#[cfg(feature = "global-defaults")]
use tensor4all_tensorbackend::{IncrementalQr, Matrix};

#[cfg(feature = "global-defaults")]
fn computation_error<E>(error: E) -> FactorizeError
where
    anyhow::Error: From<E>,
{
    FactorizeError::ComputationError(anyhow::Error::from(error))
}

/// Grow `previous` by the columns of `batch_tensor` on the host
/// [`IncrementalQr`] path.
#[cfg(feature = "global-defaults")]
pub(super) fn grow_probe_batch_host(
    previous: Option<ProbeBatchGrowth<IdxTensor>>,
    batch_tensor: &IdxTensor,
    batch_index: &DynIndex,
    left_inds: &[DynIndex],
) -> Result<ProbeBatchGrowth<IdxTensor>, FactorizeError> {
    if batch_tensor.is_f64() {
        grow_typed::<f64>(previous, batch_tensor, batch_index, left_inds)
    } else if batch_tensor.is_c64() {
        grow_typed::<Complex64>(previous, batch_tensor, batch_index, left_inds)
    } else {
        Err(FactorizeError::UnsupportedStorage(
            "incremental SRC factorization currently supports f64 and Complex64 tensors",
        ))
    }
}

/// Explicit-only build: the host path needs the process-global context, like
/// [`super::factorize_probe_batch_incremental_impl`].
#[cfg(not(feature = "global-defaults"))]
pub(super) fn grow_probe_batch_host(
    _previous: Option<ProbeBatchGrowth<IdxTensor>>,
    _batch_tensor: &IdxTensor,
    _batch_index: &DynIndex,
    _left_inds: &[DynIndex],
) -> Result<ProbeBatchGrowth<IdxTensor>, FactorizeError> {
    Err(FactorizeError::ComputationError(
        crate::implicit_route::refusal(),
    ))
}

#[cfg(feature = "global-defaults")]
fn grow_typed<S>(
    previous: Option<ProbeBatchGrowth<IdxTensor>>,
    batch_tensor: &IdxTensor,
    batch_index: &DynIndex,
    left_inds: &[DynIndex],
) -> Result<ProbeBatchGrowth<IdxTensor>, FactorizeError>
where
    S: super::IncrementalQrStateScalar,
{
    let appended = || super::probe_batch_matrix::<S>(batch_tensor, batch_index, left_inds);
    let Some(previous) = previous else {
        let state = IncrementalQr::new(appended()?).map_err(computation_error)?;
        return deferred_growth::<S>(state, None);
    };
    if batch_index.dim() == 0 {
        return Ok(previous);
    }
    let previous_rank = previous.rank;
    let (previous, state) = previous.take_incremental_qr_state();
    match state.map(S::take) {
        Some(Ok(mut state)) => {
            state.append(&appended()?).map_err(computation_error)?;
            let rank = state.rank();
            if rank < previous_rank {
                return Err(FactorizeError::ComputationError(anyhow::anyhow!(
                    "incremental SRC QR rank decreased from {previous_rank} to {rank}"
                )));
            }
            let cap = (rank == previous_rank).then_some(previous.bond_index);
            deferred_growth::<S>(state, cap)
        }
        // No resumable state of this scalar type: re-derive it from the
        // materialized factors exactly like the borrowed path does.
        other => {
            let previous = match other {
                Some(Err(state)) => previous.with_incremental_qr_state(*state),
                _ => previous,
            };
            let previous = finish_probe_batch_host(previous, left_inds)?;
            super::incremental_probe_factorize_batch_typed::<S>(
                Some(&previous),
                batch_tensor,
                batch_index,
                left_inds,
            )
            .map(ProbeBatchGrowth::from_factorization)
        }
    }
}

/// Publish the current `R` and keep `Q` inside `state`.
#[cfg(feature = "global-defaults")]
fn deferred_growth<S>(
    state: IncrementalQr<S>,
    cap: Option<DynIndex>,
) -> Result<ProbeBatchGrowth<IdxTensor>, FactorizeError>
where
    S: super::IncrementalQrStateScalar,
{
    let rank = state.rank();
    let cap = match cap {
        Some(cap) => cap,
        None => DynIndex::new_bond(rank).map_err(computation_error)?,
    };
    let r = state.r();
    let batch = DynIndex::new_link(r.ncols()).map_err(computation_error)?;
    let right = IdxTensor::from_dense(vec![cap.clone(), batch], r.into_col_major_vec())
        .map_err(computation_error)?;
    Ok(ProbeBatchGrowth::deferred(
        right,
        cap,
        rank,
        S::store(state),
    ))
}

/// Divide each column of a resident `rows x columns` matrix by its norm. Zero
/// columns stay zero, and the squares cannot overflow.
pub(super) fn unit_columns(
    session: &mut EagerSession<'_>,
    matrix: &EagerTensor,
    rows: usize,
    columns: usize,
) -> tenferro_ad::Result<EagerTensor> {
    let shape = [rows, columns];
    let parts = if matrix.dtype() == DType::C64 {
        let rotated = session.scale_complex(matrix, Complex64::new(0.0, -1.0))?;
        vec![
            session.cast(matrix, DType::F64)?,
            session.cast(&rotated, DType::F64)?,
        ]
    } else {
        vec![matrix.clone()]
    };
    let mut scale = session.zeros(DType::F64, [columns])?;
    for part in &parts {
        let size = session.abs(part)?;
        let largest = session.reduce_max(&size, Some(&[0]))?;
        scale = session.maximum(&scale, &largest)?;
    }
    let one = session.ones(DType::F64, [columns])?;
    let zero = session.zeros(DType::F64, [columns])?;
    let is_zero = session.compare(&scale, &zero, CompareDir::Eq)?;
    let scale = session.select(&is_zero, &one, &scale)?;
    let divisor = session.broadcast_in_dim(&scale, &shape, &[1])?;
    let mut squares = session.zeros(DType::F64, [columns])?;
    for part in &parts {
        let part = session.div(part, &divisor)?;
        let sum = session.reduce_sum_squares(&part, Some(&[0]))?;
        squares = session.add(&squares, &sum)?;
    }
    let norm = session.sqrt(&squares)?;
    let norm = session.select(&is_zero, &one, &norm)?;
    // The root keeps the reciprocal finite, and complex division would square
    // the scale.
    let root = session.sqrt(&scale)?;
    let root = session.div(&one, &root)?;
    let norm = session.div(&one, &norm)?;
    let mut unit = matrix.clone();
    for factor in [&root, &root, &norm] {
        let factor = session.cast(factor, matrix.dtype())?;
        let factor = session.broadcast_in_dim(&factor, &shape, &[1])?;
        unit = session.mul(&unit, &factor)?;
    }
    Ok(unit)
}

/// Estimate from the inverse that the host update state keeps, if there is one.
pub(super) fn error_estimate_host(
    growth: &ProbeBatchGrowth<IdxTensor>,
) -> Result<SrcErrorEstimate, FactorizeError> {
    #[cfg(feature = "global-defaults")]
    if let Some(state) = growth.incremental_qr_state() {
        return match state {
            IncrementalQrState::F64(state) => state.error_estimate(),
            IncrementalQrState::C64(state) => state.error_estimate(),
        }
        .map_err(computation_error);
    }
    match growth.sketch_rows() {
        Some(rows) => growth.right.src_error_estimate_on_host(rows),
        None => growth.right.src_error_estimate(),
    }
}

/// Materialize the left factor of `growth` if it is still deferred.
pub(super) fn finish_probe_batch_host(
    growth: ProbeBatchGrowth<IdxTensor>,
    left_inds: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>, FactorizeError> {
    let (growth, basis) = growth.take_session_basis();
    let Some(basis) = basis else {
        return finish_host_state(growth, left_inds);
    };
    let left = crate::defaults::contract_session::publish_basis(basis, &growth.bond_index)
        .map_err(FactorizeError::ComputationError)?;
    Ok(FactorizeResult::new(
        left,
        growth.right,
        growth.bond_index,
        None,
        growth.rank,
    ))
}

/// Materialize a left factor that is deferred in the host update state.
#[cfg(feature = "global-defaults")]
fn finish_host_state(
    growth: ProbeBatchGrowth<IdxTensor>,
    left_inds: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>, FactorizeError> {
    if growth.left().is_some() {
        return growth.into_materialized();
    }
    let (growth, state) = growth.take_incremental_qr_state();
    let Some(state) = state else {
        return growth.into_materialized();
    };
    let left = match &state {
        IncrementalQrState::F64(state) => left_from_q(state.q(), left_inds, &growth.bond_index),
        IncrementalQrState::C64(state) => left_from_q(state.q(), left_inds, &growth.bond_index),
    }?;
    Ok(
        FactorizeResult::new(left, growth.right, growth.bond_index, None, growth.rank)
            .with_incremental_qr_state(state),
    )
}

/// Explicit-only build: there is no host update state.
#[cfg(not(feature = "global-defaults"))]
fn finish_host_state(
    growth: ProbeBatchGrowth<IdxTensor>,
    _left_inds: &[DynIndex],
) -> Result<FactorizeResult<IdxTensor>, FactorizeError> {
    growth.into_materialized()
}

#[cfg(feature = "global-defaults")]
fn left_from_q<S>(
    q: Matrix<S>,
    left_inds: &[DynIndex],
    cap: &DynIndex,
) -> Result<IdxTensor, FactorizeError>
where
    S: crate::TensorElement,
{
    if q.ncols() != cap.dim() {
        return Err(FactorizeError::ComputationError(anyhow::anyhow!(
            "incremental SRC Q has {} columns but its bond index has dimension {}",
            q.ncols(),
            cap.dim()
        )));
    }
    let mut indices = left_inds.to_vec();
    indices.push(cap.clone());
    IdxTensor::from_dense(indices, q.into_col_major_vec()).map_err(computation_error)
}

#[cfg(all(test, feature = "global-defaults"))]
mod tests;
