//! Explicit-session contraction helpers for compact uniform identity factors.

use anyhow::Result;
use tensor4all_core::{
    contract_pair_on_session, contract_with_options_on_session, ContractionOptions, DynIndex,
    IdxTensor, IndexLike, PairwiseContractionOptions, TensorIndex,
};
use tensor4all_tensorbackend::{explicit::Session, StorageKind};

#[derive(Clone, Copy)]
enum StructuredDeltaScale {
    Real32(f32),
    Real64(f64),
    Complex32(num_complex::Complex32),
    Complex64(num_complex::Complex64),
}

impl StructuredDeltaScale {
    /// A dense factor holding this scale, in the delta's own scalar type, over
    /// `legs` (each of dimension 1; none gives a rank-0 factor).
    ///
    /// Contracting it on the session applies the scale and promotes the
    /// neighbour's dtype exactly as a dense contraction with the delta would.
    fn dense_factor(self, legs: Vec<DynIndex>) -> Result<IdxTensor> {
        Ok(match self {
            Self::Real32(value) => IdxTensor::from_dense_compact(legs, vec![value]),
            Self::Real64(value) => IdxTensor::from_dense_compact(legs, vec![value]),
            Self::Complex32(value) => IdxTensor::from_dense_compact(legs, vec![value]),
            Self::Complex64(value) => IdxTensor::from_dense_compact(legs, vec![value]),
        }?)
    }
}

/// The single value of a payload whose entries all equal it, or `None`.
fn uniform_payload_value<T: Copy + PartialEq>(values: Vec<T>) -> Option<T> {
    let value = *values.first()?;
    values
        .iter()
        .all(|&candidate| candidate == value)
        .then_some(value)
}

/// The axis-class groups and the uniform scale of a structured tensor that is
/// a scaled product of Kronecker deltas, or `None`.
///
/// Dense, gradient-tracked and non-uniform payloads are not deltas: a tracked
/// factor must be contracted so its gradient survives, as in
/// [`IdxTensor::delta_index_groups`].
fn idx_tensor_uniform_structured_delta(
    tensor: &IdxTensor,
) -> Option<(Vec<Vec<tensor4all_core::DynIndex>>, StructuredDeltaScale)> {
    if tensor.storage_kind() == StorageKind::Dense || tensor.tracks_grad() {
        return None;
    }
    // Read the payload once, as its stored scalar type.
    let scale = if tensor.is_f64() {
        StructuredDeltaScale::Real64(uniform_payload_value(tensor.payload_to_vec().ok()?)?)
    } else if tensor.is_c64() {
        StructuredDeltaScale::Complex64(uniform_payload_value(tensor.payload_to_vec().ok()?)?)
    } else if tensor.is_f32() {
        StructuredDeltaScale::Real32(uniform_payload_value(tensor.payload_to_vec().ok()?)?)
    } else if tensor.is_c32() {
        StructuredDeltaScale::Complex32(uniform_payload_value(tensor.payload_to_vec().ok()?)?)
    } else {
        return None;
    };
    let layout = tensor.compact_layout().ok()?;
    let classes = layout.axis_classes();
    let inds = tensor.external_indices();
    if classes.len() != inds.len() {
        return None;
    }
    let n_classes = classes.iter().copied().max().map_or(0, |m| m + 1);
    let mut groups: Vec<Vec<tensor4all_core::DynIndex>> = vec![Vec::new(); n_classes];
    for (idx, &cls) in inds.into_iter().zip(classes.iter()) {
        groups[cls].push(idx);
    }
    Some((groups, scale))
}

/// Whether `tensor` can absorb a delta with `classes`: it is a dense factor
/// and holds exactly one leg of every two-leg class. Legs are matched by full
/// index equality, as contraction pairs them.
///
/// Only dense neighbours absorb a delta, so two compact factors are never
/// merged here and reach the session contraction, which refuses them, in
/// either order.
fn can_contract_structured_delta_into(classes: &[Vec<DynIndex>], tensor: &IdxTensor) -> bool {
    if tensor.storage_kind() != StorageKind::Dense {
        return false;
    }
    let indices = tensor.external_indices();
    classes.iter().all(|group| match group.as_slice() {
        [u, v] if u.dim() == v.dim() => indices.contains(u) != indices.contains(v),
        [index] => index.dim() == 1,
        _ => false,
    })
}

/// Contract `scale * delta(classes)` into `tensor` exactly.
///
/// Each two-leg class renames the neighbour's leg to the other leg. The scale
/// and the dimension-1 single-leg classes then enter through one session
/// contraction with a small dense factor of the delta's scalar type, so the
/// neighbour is always checked for session admission (tracking, residency,
/// payload) and its dtype is promoted as a dense contraction would.
fn contract_structured_delta_into(
    mut tensor: IdxTensor,
    scale: StructuredDeltaScale,
    classes: &[Vec<DynIndex>],
    session: &mut Session<'_>,
) -> Result<IdxTensor> {
    let mut single_legs = Vec::new();
    for group in classes {
        match group.as_slice() {
            [u, v] => {
                let indices = tensor.external_indices();
                let (has_u, has_v) = (indices.contains(u), indices.contains(v));
                if has_u && !has_v {
                    tensor = tensor.replaceind(u, v)?;
                } else if has_v && !has_u {
                    tensor = tensor.replaceind(v, u)?;
                } else {
                    return Err(anyhow::anyhow!(
                        "session contraction cannot apply a structured delta class with {has_u} and {has_v} matching legs"
                    ));
                }
            }
            [leg] if leg.dim() == 1 => single_legs.push(leg.clone()),
            _ => {
                return Err(anyhow::anyhow!(
                    "session contraction cannot apply a structured delta class of size {}",
                    group.len()
                ));
            }
        }
    }
    let factor = scale.dense_factor(single_legs)?;
    Ok(contract_pair_on_session(
        session,
        &factor,
        &tensor,
        PairwiseContractionOptions::new(),
    )?)
}

pub(in crate::treetn) fn contract_pair_on_session_with_structured_delta(
    session: &mut Session<'_>,
    lhs: &IdxTensor,
    rhs: &IdxTensor,
) -> Result<IdxTensor> {
    if let Some((classes, scale)) = idx_tensor_uniform_structured_delta(lhs) {
        if can_contract_structured_delta_into(&classes, rhs) {
            return contract_structured_delta_into(rhs.clone(), scale, &classes, session);
        }
    }
    if let Some((classes, scale)) = idx_tensor_uniform_structured_delta(rhs) {
        if can_contract_structured_delta_into(&classes, lhs) {
            return contract_structured_delta_into(lhs.clone(), scale, &classes, session);
        }
    }
    contract_pair_on_session(session, lhs, rhs, PairwiseContractionOptions::new())
        .map_err(anyhow::Error::from)
}

/// Contract `tensors` on `session`, first absorbing every uniform structured
/// factor (a scaled Kronecker delta, such as a spectator identity) into a
/// dense neighbouring factor as an exact identity.
///
/// A delta is absorbed only when none of its legs is in `retained` and each
/// leg appears in at most one other factor, so renaming the neighbour's leg is
/// the same contraction. Any other factor, including a delta that cannot be
/// absorbed, goes to the session contraction unchanged and is refused there
/// when its payload is not admitted.
pub(in crate::treetn) fn contract_with_structured_deltas_on_session(
    session: &mut Session<'_>,
    tensors: &[&IdxTensor],
    retained: &[DynIndex],
) -> Result<IdxTensor> {
    let contract = |session: &mut Session<'_>, tensors: &[&IdxTensor]| {
        contract_with_options_on_session(
            session,
            tensors,
            ContractionOptions::new().with_retain_indices(retained),
        )
        .map_err(anyhow::Error::from)
    };
    if tensors
        .iter()
        .all(|tensor| tensor.storage_kind() == StorageKind::Dense)
    {
        return contract(session, tensors);
    }
    let mut factors: Vec<IdxTensor> = tensors.iter().map(|&tensor| tensor.clone()).collect();
    while let Some((delta, target, classes, scale)) = absorbable_delta(&factors, retained) {
        let absorbed =
            contract_structured_delta_into(factors[target].clone(), scale, &classes, session)?;
        factors[target] = absorbed;
        factors.remove(delta);
    }
    let refs: Vec<&IdxTensor> = factors.iter().collect();
    contract(session, &refs)
}

type AbsorbableDelta = (usize, usize, Vec<Vec<DynIndex>>, StructuredDeltaScale);

/// The first uniform structured factor of `factors` that can be absorbed into
/// another factor, with that factor's position, its classes and its scale.
fn absorbable_delta(factors: &[IdxTensor], retained: &[DynIndex]) -> Option<AbsorbableDelta> {
    factors.iter().enumerate().find_map(|(position, factor)| {
        let (classes, scale) = idx_tensor_uniform_structured_delta(factor)?;
        let legs_are_private = classes.iter().flatten().all(|leg| {
            !retained.contains(leg)
                && factors
                    .iter()
                    .enumerate()
                    .filter(|&(other, tensor)| {
                        other != position && tensor.external_indices().contains(leg)
                    })
                    .count()
                    <= 1
        });
        if !legs_are_private {
            return None;
        }
        let target = factors.iter().enumerate().position(|(other, tensor)| {
            other != position && can_contract_structured_delta_into(&classes, tensor)
        })?;
        Some((position, target, classes, scale))
    })
}
