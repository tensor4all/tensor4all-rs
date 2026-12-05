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

    /// A dense unit identity over `u` and `v` (equal dimensions) in the
    /// delta's own scalar type, so it promotes nothing.
    fn dense_identity(self, u: &DynIndex, v: &DynIndex) -> Result<IdxTensor> {
        fn eye<T: Copy>(dim: usize, zero: T, one: T) -> Vec<T> {
            let mut values = vec![zero; dim * dim];
            for diagonal in 0..dim {
                values[diagonal * (dim + 1)] = one;
            }
            values
        }
        let legs = vec![u.clone(), v.clone()];
        let dim = u.dim();
        Ok(match self {
            Self::Real32(_) => IdxTensor::from_dense_compact(legs, eye(dim, 0.0_f32, 1.0)),
            Self::Real64(_) => IdxTensor::from_dense_compact(legs, eye(dim, 0.0_f64, 1.0)),
            Self::Complex32(_) => IdxTensor::from_dense_compact(
                legs,
                eye(
                    dim,
                    num_complex::Complex32::new(0.0, 0.0),
                    num_complex::Complex32::new(1.0, 0.0),
                ),
            ),
            Self::Complex64(_) => IdxTensor::from_dense_compact(
                legs,
                eye(
                    dim,
                    num_complex::Complex64::new(0.0, 0.0),
                    num_complex::Complex64::new(1.0, 0.0),
                ),
            ),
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
    if lhs.storage_kind() != StorageKind::Dense || rhs.storage_kind() != StorageKind::Dense {
        // A delta whose classes do not all meet the other factor, such as a
        // gap identity bridging two operator bonds, is applied class by class.
        return contract_with_structured_deltas_on_session(session, &[lhs, rhs], &[]);
    }
    contract_pair_on_session(session, lhs, rhs, PairwiseContractionOptions::new())
        .map_err(anyhow::Error::from)
}

/// Contract `tensors` on `session`, first applying every uniform structured
/// factor (a scaled Kronecker delta, such as a spectator identity) exactly.
///
/// Each two-leg class `[u, v]` of a delta is applied on its own: when one leg
/// is held by exactly one other factor, which is dense and does not hold the
/// other leg, that factor's leg is renamed; when neither leg is held by any
/// other factor (a bond identity bridging a gap, whose result is an outer
/// product), the class becomes a dense identity of the delta's scalar type,
/// provided another class of the same delta is renamed.
/// The scale and the dimension-1 single-leg classes enter through one small
/// dense factor, so every remaining factor is dense and the session checks
/// each for admission and promotes dtypes as a dense contraction would.
///
/// A delta is applied only when none of its legs is in `retained` and each leg
/// appears in at most one other factor. Any other factor, including a delta
/// that cannot be applied this way, goes to the session contraction unchanged
/// and is refused there when its payload is not admitted.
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
    while let Some((delta, plan)) = applicable_delta(&factors, retained) {
        let mut carried = vec![plan.scale.dense_factor(plan.single_legs)?];
        let mut targets: Vec<usize> = Vec::new();
        for action in &plan.actions {
            match action {
                DeltaClassAction::Rename { target, from, to } => {
                    factors[*target] = factors[*target].replaceind(from, to)?;
                    if !targets.contains(target) {
                        targets.push(*target);
                    }
                }
                DeltaClassAction::Bridge { u, v } => {
                    carried.push(plan.scale.dense_identity(u, v)?);
                }
            }
        }
        // The delta joined its renamed factors; with it gone they may share no
        // leg, so they are joined pairwise (an outer product when they share
        // none). The scale and any bridge identities share no leg through which
        // a planner could route them either, so they enter the same way. Each
        // pairwise contraction still admits its operands on the session and
        // promotes dtypes as a dense contraction would.
        let carrier = targets
            .first()
            .copied()
            .or_else(|| (0..factors.len()).find(|&other| other != delta));
        let mut removed = vec![delta];
        match carrier {
            Some(carrier) => {
                for &other in targets.iter().skip(1) {
                    factors[carrier] = join_keeping_retained(
                        session,
                        &factors[carrier],
                        &factors[other],
                        retained,
                    )?;
                    removed.push(other);
                }
                for factor in carried {
                    factors[carrier] = contract_pair_on_session(
                        session,
                        &factor,
                        &factors[carrier],
                        PairwiseContractionOptions::new(),
                    )?;
                }
            }
            None => {
                let mut carried = carried.into_iter();
                let mut product = carried
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("structured delta has no scale factor"))?;
                for factor in carried {
                    product = contract_pair_on_session(
                        session,
                        &factor,
                        &product,
                        PairwiseContractionOptions::new(),
                    )?;
                }
                factors[delta] = product;
                removed.clear();
            }
        }
        removed.sort_unstable();
        for position in removed.into_iter().rev() {
            factors.remove(position);
        }
    }
    let refs: Vec<&IdxTensor> = factors.iter().collect();
    contract(session, &refs)
}

/// Contract two factors a delta joined, keeping every retained leg both carry.
///
/// A pairwise contraction sums over every shared leg, so a retained (batch)
/// leg shared by both factors is kept through the retained-index contraction
/// instead. Without one, the factors share at most legs a dense contraction
/// would also sum over, and the pairwise contraction is used.
fn join_keeping_retained(
    session: &mut Session<'_>,
    left: &IdxTensor,
    right: &IdxTensor,
    retained: &[DynIndex],
) -> Result<IdxTensor> {
    let (left_legs, right_legs) = (left.external_indices(), right.external_indices());
    let shared: Vec<DynIndex> = retained
        .iter()
        .filter(|&leg| left_legs.contains(leg) && right_legs.contains(leg))
        .cloned()
        .collect();
    if shared.is_empty() {
        return Ok(contract_pair_on_session(
            session,
            left,
            right,
            PairwiseContractionOptions::new(),
        )?);
    }
    Ok(contract_with_options_on_session(
        session,
        &[left, right],
        ContractionOptions::new().with_retain_indices(&shared),
    )?)
}

/// How one two-leg class of a delta is applied.
enum DeltaClassAction {
    /// Rename `from` to `to` on the dense factor at `target`.
    Rename {
        target: usize,
        from: DynIndex,
        to: DynIndex,
    },
    /// Neither leg meets another factor: a dense identity over `u` and `v`.
    Bridge { u: DynIndex, v: DynIndex },
}

struct DeltaPlan {
    actions: Vec<DeltaClassAction>,
    single_legs: Vec<DynIndex>,
    scale: StructuredDeltaScale,
}

/// The first uniform structured factor of `factors` whose every class can be
/// applied, with its position and the plan.
fn applicable_delta(factors: &[IdxTensor], retained: &[DynIndex]) -> Option<(usize, DeltaPlan)> {
    factors.iter().enumerate().find_map(|(position, factor)| {
        let (classes, scale) = idx_tensor_uniform_structured_delta(factor)?;
        let holders = |leg: &DynIndex| -> Vec<usize> {
            factors
                .iter()
                .enumerate()
                .filter(|&(other, tensor)| {
                    other != position && tensor.external_indices().contains(leg)
                })
                .map(|(other, _)| other)
                .collect()
        };
        let dense_without = |target: usize, leg: &DynIndex| {
            factors[target].storage_kind() == StorageKind::Dense
                && !factors[target].external_indices().contains(leg)
        };
        let mut actions = Vec::new();
        let mut single_legs = Vec::new();
        for group in &classes {
            if group.iter().any(|leg| retained.contains(leg)) {
                return None;
            }
            match group.as_slice() {
                [u, v] if u.dim() == v.dim() => {
                    let (on_u, on_v) = (holders(u), holders(v));
                    if on_u.len() > 1 || on_v.len() > 1 {
                        return None;
                    }
                    let action = match (on_u.first(), on_v.first()) {
                        (Some(&target), _) if dense_without(target, v) => {
                            DeltaClassAction::Rename {
                                target,
                                from: u.clone(),
                                to: v.clone(),
                            }
                        }
                        (_, Some(&target)) if dense_without(target, u) => {
                            DeltaClassAction::Rename {
                                target,
                                from: v.clone(),
                                to: u.clone(),
                            }
                        }
                        (None, None) => DeltaClassAction::Bridge {
                            u: u.clone(),
                            v: v.clone(),
                        },
                        _ => return None,
                    };
                    actions.push(action);
                }
                [leg] if leg.dim() == 1 && holders(leg).len() <= 1 => single_legs.push(leg.clone()),
                _ => return None,
            }
        }
        // A bridge densifies its class. That is the exact outer product only
        // when the delta also meets the network through a renamed leg, as a
        // gap identity does; a delta met by no renamed leg (for example a
        // factor absorbed into a user's compact operator tensor) is refused,
        // not silently densified.
        let renames = actions
            .iter()
            .any(|action| matches!(action, DeltaClassAction::Rename { .. }));
        if !renames
            && actions
                .iter()
                .any(|action| matches!(action, DeltaClassAction::Bridge { .. }))
        {
            return None;
        }
        Some((
            position,
            DeltaPlan {
                actions,
                single_legs,
                scale,
            },
        ))
    })
}
