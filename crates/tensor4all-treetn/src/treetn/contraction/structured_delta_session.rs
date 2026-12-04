//! Explicit-session contraction helpers for compact uniform identity factors.

use anyhow::Result;
use tensor4all_core::{
    contract_pair_on_session, scale_on_session, AnyScalar, IdxTensor, IndexLike,
    PairwiseContractionOptions, TensorIndex,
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

fn idx_tensor_uniform_structured_delta(
    tensor: &IdxTensor,
) -> Option<(Vec<Vec<tensor4all_core::DynIndex>>, StructuredDeltaScale)> {
    if tensor.storage_kind() == StorageKind::Dense {
        return None;
    }
    let storage = tensor.storage().ok()?;
    let scale = if let Ok(Some(slice)) = storage.payload_f64_col_major_view_if_contiguous() {
        let value = *slice.first()?;
        slice
            .iter()
            .all(|&candidate| candidate == value)
            .then_some(StructuredDeltaScale::Real64(value))?
    } else if let Ok(Some(slice)) = storage.payload_c64_col_major_view_if_contiguous() {
        let value = *slice.first()?;
        slice
            .iter()
            .all(|&candidate| candidate == value)
            .then_some(StructuredDeltaScale::Complex64(value))?
    } else if let Ok(Some(slice)) = storage.payload_f32_col_major_view_if_contiguous() {
        let value = *slice.first()?;
        slice
            .iter()
            .all(|&candidate| candidate == value)
            .then_some(StructuredDeltaScale::Real32(value))?
    } else if let Ok(Some(slice)) = storage.payload_c32_col_major_view_if_contiguous() {
        let value = *slice.first()?;
        slice
            .iter()
            .all(|&candidate| candidate == value)
            .then_some(StructuredDeltaScale::Complex32(value))?
    } else {
        return None;
    };
    let classes = storage.axis_classes();
    let inds = tensor.external_indices();
    if classes.len() != inds.len() {
        return None;
    }
    let n_classes = classes.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let mut groups: Vec<Vec<tensor4all_core::DynIndex>> = vec![Vec::new(); n_classes];
    for (idx, &cls) in inds.into_iter().zip(classes.iter()) {
        groups[cls].push(idx);
    }
    Some((groups, scale))
}

pub(super) fn idx_tensor_structured_delta_classes(
    tensor: &IdxTensor,
) -> Option<Vec<Vec<tensor4all_core::DynIndex>>> {
    let (classes, scale) = idx_tensor_uniform_structured_delta(tensor)?;
    scale.is_one().then_some(classes)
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
