//! `||A x||^2 = <x | A^H A | x>` for an operator applied to selected state
//! indices, contracted leaf to root without forming the image `A x` (#1797).
//!
//! The contraction and its memory estimate are in
//! `treetn::contraction::product_norm`.

use std::hash::Hash;

use tensor4all_core::{
    contract_pair_on_session, DynIndex, IdxTensor, PairwiseContractionOptions,
    TensorConstructionLike,
};
use tensor4all_tensorbackend::explicit::Session;

use super::{
    bind_linear_operator_indices, prepare_session_application, PreparedSessionApplication,
};
use crate::error::{format_anyhow_error, LinearOperatorIndexApplyError, TreeTNOperationError};
use crate::operator::linear_operator::LinearOperator;
use crate::treetn::contraction::product_norm::Layers;
use crate::treetn::contraction::ContractionMethod;
use crate::TreeTN;

const OPERATION: &str = "linear_operator_image_norm_squared_on_session";

/// Compute `||A x||^2 = <x | A^H A | x>` for `operator` applied to `state`,
/// without forming the image `A x`.
///
/// The operator is bound to the state exactly as in
/// [`apply_linear_operator_to_indices_on_session`](crate::apply_linear_operator_to_indices_on_session):
/// `input_pairs` and `output_pairs` rebind its true indices, and nodes of the
/// state that the operator does not cover are extended by the identity. The
/// four layers `x`, `A`, `conj(A)` and `conj(x)` are contracted from the
/// leaves of the state's tree to its smallest node name, in a fixed pairwise
/// order, so the result is reproducible bit for bit on one host and build.
///
/// Before contracting, the peak memory of that order is computed from the
/// index dimensions, counting every live environment (including the
/// siblings of a child being absorbed), twice each pairwise operand (for a
/// possible transposed or conjugated copy) and the result, at 16 bytes per
/// entry. The estimate is exact integer arithmetic; when it exceeds
/// `memory_limit` bytes, including when it does not fit in `u128`, nothing is
/// contracted and the function returns `Ok(None)`.
///
/// The value is a floating-point contraction: its rounding error is not
/// bounded here. A negative rounding result (possible when `A x` is close to
/// zero) is returned as `0.0`.
///
/// # Arguments
/// * `operator` - Operator `A`.
/// * `state` - State `x`.
/// * `input_pairs`, `output_pairs` - Explicit true-index bindings, as for
///   [`bind_linear_operator_indices`](crate::bind_linear_operator_indices).
/// * `memory_limit` - Largest estimated peak, in bytes, the contraction may
///   use.
/// * `session` - Caller-owned explicit session that runs every contraction.
///
/// # Returns
/// `Some(||A x||^2)`, or `None` when the estimated peak exceeds
/// `memory_limit`.
///
/// # Errors
/// [`LinearOperatorIndexApplyError::BindIndices`] when the bindings are
/// invalid, and [`LinearOperatorIndexApplyError::ApplyFailed`] when the
/// operator does not fit the state, the state is not a connected tree, a
/// contraction fails, or the result is not finite.
///
/// # Examples
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
/// use tensor4all_treetn::{
///     linear_operator_image_norm_squared_on_session, IndexMapping, LinearOperator, TreeTN,
/// };
///
/// // x = (3, 4) and A = diag(1, 2): ||A x||^2 = 9 + 64.
/// let site = DynIndex::new_dyn(2);
/// let state = TreeTN::<_, usize>::from_tensors(
///     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0_f64, 4.0])?],
///     vec![0],
/// )?;
/// let (input, output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let mpo = TreeTN::<_, usize>::from_tensors(
///     vec![IdxTensor::from_dense(
///         vec![input.clone(), output.clone()],
///         vec![1.0_f64, 0.0, 0.0, 2.0],
///     )?],
///     vec![0],
/// )?;
/// let mapping = |internal: &DynIndex| {
///     HashMap::from([(0, IndexMapping {
///         true_index: site.clone(),
///         internal_index: internal.clone(),
///     })])
/// };
/// let operator = LinearOperator::new(mpo, mapping(&input), mapping(&output))?;
///
/// let mut engine = CpuEngine::serial();
/// let mut session = Session::new(&mut engine);
/// let norm_sq = linear_operator_image_norm_squared_on_session(
///     &operator, &state, &[], &[], 1 << 20, &mut session,
/// )?;
/// assert!((norm_sq.unwrap() - 73.0).abs() < 1e-12);
///
/// // A limit below the estimated peak contracts nothing.
/// let refused = linear_operator_image_norm_squared_on_session(
///     &operator, &state, &[], &[], 8, &mut session,
/// )?;
/// assert_eq!(refused, None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn linear_operator_image_norm_squared_on_session<V>(
    operator: &LinearOperator<IdxTensor, V>,
    state: &TreeTN<IdxTensor, V>,
    input_pairs: &[(DynIndex, DynIndex)],
    output_pairs: &[(DynIndex, DynIndex)],
    memory_limit: usize,
    session: &mut Session<'_>,
) -> std::result::Result<Option<f64>, LinearOperatorIndexApplyError>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    let failed = |error: anyhow::Error| LinearOperatorIndexApplyError::ApplyFailed {
        message: format_anyhow_error(error.context(OPERATION)),
    };
    let rebound = bind_linear_operator_indices(operator, input_pairs, output_pairs)?;
    let PreparedSessionApplication {
        full_operator,
        transformed_state,
        ..
    } = prepare_session_application(
        &rebound,
        state,
        ContractionMethod::Fit,
        None,
        OPERATION,
        session,
    )
    .map_err(|error: TreeTNOperationError| failed(anyhow::Error::new(error)))?;
    let layers = Layers::new(full_operator.mpo(), &transformed_state).map_err(failed)?;
    let order = layers.order(&transformed_state).map_err(failed)?;
    // `usize` always fits in `u128`; an estimate that overflows `u128` is
    // `u128::MAX` and therefore refused too.
    if layers.estimated_peak(&order).map_err(failed)? > memory_limit as u128 {
        return Ok(None);
    }
    // Conjugation is an operand option of the pairwise contraction, which also
    // covers structured payloads such as the identity extension and the bridge
    // deltas of a partial operator.
    let total = layers
        .contract(&order, |lhs, rhs, conj| {
            let options = PairwiseContractionOptions::new().with_rhs_conj(conj);
            contract_pair_on_session(session, lhs, rhs, options)
                .map_err(|error| anyhow::anyhow!("contraction failed: {error}"))
        })
        .map_err(failed)?;
    let value = total
        .to_scalar()
        .map_err(|error| failed(anyhow::Error::new(error)))?;
    let (real, imag) = (value.real(), value.imag());
    // Checked before the clamp below: `f64::max` would turn NaN and -inf
    // into 0.0.
    if !real.is_finite() || !imag.is_finite() {
        return Err(failed(anyhow::anyhow!(
            "the contraction is not finite ({real} + {imag}i)"
        )));
    }
    // <x|A^H A|x> is real and nonnegative; the imaginary part and a negative
    // value near zero are rounding only.
    Ok(Some(real.max(0.0)))
}

#[cfg(test)]
mod tests;
