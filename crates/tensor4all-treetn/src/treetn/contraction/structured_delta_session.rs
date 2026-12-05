//! Explicit-session contraction helpers for compact uniform identity factors.

use anyhow::Result;
use tensor4all_core::{
    contract_pair_on_session, contract_with_options_on_session, scale_on_session, AnyScalar,
    ContractionOptions, DynIndex, IdxTensor, IndexLike, PairwiseContractionOptions, TensorIndex,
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
    fn is_one(self) -> bool {
        match self {
            Self::Real32(value) => value == 1.0,
            Self::Real64(value) => value == 1.0,
            Self::Complex32(value) => value == num_complex::Complex32::new(1.0, 0.0),
            Self::Complex64(value) => value == num_complex::Complex64::new(1.0, 0.0),
        }
    }

    fn scalar(self) -> AnyScalar {
        match self {
            Self::Real32(value) => AnyScalar::from(value),
            Self::Real64(value) => AnyScalar::from(value),
            Self::Complex32(value) => AnyScalar::from(value),
            Self::Complex64(value) => AnyScalar::from(value),
        }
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

fn can_contract_structured_delta_into(
    classes: &[Vec<tensor4all_core::DynIndex>],
    tensor: &IdxTensor,
) -> bool {
    let indices = tensor.external_indices();
    classes.iter().all(|group| match group.as_slice() {
        [u, v] if u.dim() == v.dim() => {
            let has_u = indices.iter().any(|index| index.same_id(u));
            let has_v = indices.iter().any(|index| index.same_id(v));
            has_u ^ has_v
        }
        [index] => index.dim() == 1,
        _ => false,
    })
}

fn contract_structured_delta_into(
    mut tensor: IdxTensor,
    scale: StructuredDeltaScale,
    classes: &[Vec<tensor4all_core::DynIndex>],
    session: &mut Session<'_>,
) -> Result<IdxTensor> {
    if !scale.is_one() {
        tensor = scale_on_session(session, &tensor, scale.scalar())?;
    }
    for group in classes {
        match group.as_slice() {
            [u, v] => {
                let indices = tensor.external_indices();
                let has_u = indices.iter().any(|index| index.same_id(u));
                let has_v = indices.iter().any(|index| index.same_id(v));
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
            [leg] if leg.dim() == 1 => {
                let ones = IdxTensor::from_dense_compact(vec![leg.clone()], vec![1.0_f64])?;
                tensor = contract_pair_on_session(
                    session,
                    &ones,
                    &tensor,
                    PairwiseContractionOptions::new(),
                )?;
            }
            _ => {
                return Err(anyhow::anyhow!(
                    "session contraction cannot apply a structured delta class of size {}",
                    group.len()
                ));
            }
        }
    }
    Ok(tensor)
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
/// neighbouring factor as an exact identity.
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
            !retained.iter().any(|index| index.same_id(leg))
                && factors
                    .iter()
                    .enumerate()
                    .filter(|&(other, tensor)| {
                        other != position
                            && tensor
                                .external_indices()
                                .iter()
                                .any(|index| index.same_id(leg))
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
