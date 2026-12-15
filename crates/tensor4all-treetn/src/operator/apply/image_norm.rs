//! `||A x||^2 = <x | A^H A | x>` for an operator applied to selected state
//! indices, contracted leaf to root without forming the image `A x` (#1797).
//!
//! The four layers `x`, `A`, `conj(A)` and `conj(x)` are contracted node by
//! node in a fixed pairwise order: the ket tensor, then each child
//! environment, then the operator, its conjugate and the bra tensor. An
//! environment carries the four bonds towards the parent, so it holds
//! `chi_x^2 chi_A^2` entries on a chain; the largest intermediate is about
//! `d` times that. Before any contraction the same order is replayed on the
//! index sets alone, which gives the peak memory exactly for this order.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use tensor4all_core::{
    contract_pair_on_session, DynIndex, IdxTensor, IndexLike, PairwiseContractionOptions,
    TensorConstructionLike,
};
use tensor4all_tensorbackend::explicit::Session;

use super::{
    bind_linear_operator_indices, prepare_session_application, PreparedSessionApplication,
};
use crate::error::{format_anyhow_error, LinearOperatorIndexApplyError, TreeTNOperationError};
use crate::operator::linear_operator::LinearOperator;
use crate::treetn::contraction::ContractionMethod;
use crate::TreeTN;

const OPERATION: &str = "linear_operator_image_norm_squared_on_session";

/// Bytes per entry assumed by the memory estimate: complex double precision,
/// the larger of the two scalar kinds.
const ENTRY_BYTES: u128 = 16;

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
        message: format_anyhow_error(error),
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
    let layers = Layers::new(&full_operator, &transformed_state).map_err(failed)?;
    let order = layers.order(&transformed_state).map_err(failed)?;
    // `usize` always fits in `u128`; an estimate that overflows `u128` is
    // `u128::MAX` and therefore refused too.
    if layers.estimated_peak(&order).map_err(failed)? > memory_limit as u128 {
        return Ok(None);
    }
    let (real, imag) = layers.contract(&order, session).map_err(failed)?;
    // Checked before the clamp below: `f64::max` would turn NaN and -inf
    // into 0.0.
    if !real.is_finite() || !imag.is_finite() {
        return Err(failed(anyhow::anyhow!(
            "{OPERATION}: the contraction is not finite ({real} + {imag}i)"
        )));
    }
    // <x|A^H A|x> is real and nonnegative; the imaginary part and a negative
    // value near zero are rounding only.
    Ok(Some(real.max(0.0)))
}

/// The four layers of `<x | A^H A | x>`, with bonds that no two layers share.
struct Layers<V> {
    ket: HashMap<V, IdxTensor>,
    operator: HashMap<V, IdxTensor>,
    /// `A` with fresh bonds and fresh input indices, not yet conjugated.
    operator_bra: HashMap<V, IdxTensor>,
    /// `x` with fresh bonds and the fresh input indices, not yet conjugated.
    ket_bra: HashMap<V, IdxTensor>,
}

/// The post-order traversal and each node's children, in a fixed order.
struct Order<V> {
    post_order: Vec<V>,
    children: HashMap<V, Vec<V>>,
}

impl<V> Layers<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    fn new(
        operator: &LinearOperator<IdxTensor, V>,
        state: &TreeTN<IdxTensor, V>,
    ) -> anyhow::Result<Self> {
        let mpo = operator.mpo();
        // Fresh bonds for every layer, so no two layers share a bond.
        let ket_tn = state.sim_internal_inds();
        let operator_tn = mpo.sim_internal_inds();
        let operator_bra_tn = mpo.sim_internal_inds();
        let ket_bra_tn = state.sim_internal_inds();
        let mut layers = Self {
            ket: HashMap::new(),
            operator: HashMap::new(),
            operator_bra: HashMap::new(),
            ket_bra: HashMap::new(),
        };
        for name in state.node_names() {
            let tensor_of = |tn: &TreeTN<IdxTensor, V>, layer: &str| {
                tn.node_index(&name)
                    .and_then(|node| tn.tensor(node))
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!("{OPERATION}: the {layer} has no tensor at node {name:?}")
                    })
            };
            let mut operator_bra = tensor_of(&operator_bra_tn, "operator")?;
            let mut ket_bra = tensor_of(&ket_bra_tn, "state")?;
            // The bra side gets fresh input indices: conj(A) and conj(x) meet
            // there, while A and conj(A) share the output indices.
            for mapping in operator.input_mappings().get(&name).into_iter().flatten() {
                let primed = mapping.internal_index.sim();
                operator_bra = operator_bra.replaceind(&mapping.internal_index, &primed)?;
                ket_bra = ket_bra.replaceind(&mapping.internal_index, &primed)?;
            }
            layers
                .ket
                .insert(name.clone(), tensor_of(&ket_tn, "state")?);
            layers
                .operator
                .insert(name.clone(), tensor_of(&operator_tn, "operator")?);
            layers.operator_bra.insert(name.clone(), operator_bra);
            layers.ket_bra.insert(name, ket_bra);
        }
        Ok(layers)
    }

    /// A post-order traversal from the smallest node name, with every
    /// node's children sorted, so the order depends neither on the graph's
    /// edge insertion order nor on the host. Refuses a state that is not a
    /// connected tree: a traversal of one component would silently drop the
    /// others.
    fn order(&self, state: &TreeTN<IdxTensor, V>) -> anyhow::Result<Order<V>> {
        state
            .validate_tree()
            .map_err(|error| anyhow::anyhow!("{OPERATION}: the state is not a tree: {error}"))?;
        let root = state
            .node_names()
            .into_iter()
            .min()
            .ok_or_else(|| anyhow::anyhow!("{OPERATION}: empty state"))?;
        let network = state.site_index_network();
        let mut children: HashMap<V, Vec<V>> = HashMap::new();
        let mut seen = HashSet::from([root.clone()]);
        let mut stack = vec![root.clone()];
        while let Some(node) = stack.pop() {
            let mut below: Vec<V> = network
                .neighbors(&node)
                .filter(|neighbor| !seen.contains(neighbor))
                .collect();
            below.sort();
            for child in &below {
                seen.insert(child.clone());
                stack.push(child.clone());
            }
            children.insert(node, below);
        }
        let mut post_order = Vec::with_capacity(seen.len());
        let mut pending = vec![(root, 0_usize)];
        while let Some((node, next)) = pending.pop() {
            match children.get(&node).and_then(|list| list.get(next)) {
                Some(child) => {
                    let child = child.clone();
                    pending.push((node, next + 1));
                    pending.push((child, 0));
                }
                None => post_order.push(node),
            }
        }
        if post_order.len() != state.node_count() {
            anyhow::bail!(
                "{OPERATION}: the traversal reached {} of {} nodes",
                post_order.len(),
                state.node_count()
            );
        }
        Ok(Order {
            post_order,
            children,
        })
    }

    /// The local operands of `node` after its child environments, in
    /// contraction order.
    fn local(&self, node: &V) -> anyhow::Result<[&IdxTensor; 3]> {
        Ok([
            tensor_at(&self.operator, node)?,
            tensor_at(&self.operator_bra, node)?,
            tensor_at(&self.ket_bra, node)?,
        ])
    }

    /// The peak memory of [`Self::contract`] in bytes, replayed on index
    /// sets: `u128::MAX` when it does not fit in `u128`.
    fn estimated_peak(&self, order: &Order<V>) -> anyhow::Result<u128> {
        Ok(self.checked_peak(order)?.unwrap_or(u128::MAX))
    }

    /// [`Self::estimated_peak`], or `None` when a size overflows `u128`.
    fn checked_peak(&self, order: &Order<V>) -> anyhow::Result<Option<u128>> {
        let mut envs: HashMap<V, (Vec<DynIndex>, u128)> = HashMap::new();
        let mut live = 0_u128;
        let mut peak = 0_u128;
        for node in &order.post_order {
            let mut current = tensor_at(&self.ket, node)?.indices().to_vec();
            let Some(mut current_bytes) = bytes(&current) else {
                return Ok(None);
            };
            for child in order.children.get(node).into_iter().flatten() {
                let (indices, size) = envs
                    .remove(child)
                    .ok_or_else(|| anyhow::anyhow!("{OPERATION}: missing environment"))?;
                // This environment leaves the live set as it is absorbed;
                // its later siblings are still live, as in `contract`.
                live -= size;
                let Some(next) = step(live, &current, current_bytes, &indices, size, &mut peak)
                else {
                    return Ok(None);
                };
                (current, current_bytes) = next;
            }
            for tensor in self.local(node)? {
                let indices = tensor.indices();
                let Some(size) = bytes(indices) else {
                    return Ok(None);
                };
                let Some(next) = step(live, &current, current_bytes, indices, size, &mut peak)
                else {
                    return Ok(None);
                };
                (current, current_bytes) = next;
            }
            let Some(total) = live.checked_add(current_bytes) else {
                return Ok(None);
            };
            live = total;
            envs.insert(node.clone(), (current, current_bytes));
        }
        Ok(Some(peak))
    }

    /// Contract the four layers in `order`; see the module documentation.
    /// Returns the real and imaginary parts of `<x|A^H A|x>`, unchecked.
    fn contract(&self, order: &Order<V>, session: &mut Session<'_>) -> anyhow::Result<(f64, f64)> {
        let mut envs: HashMap<V, IdxTensor> = HashMap::new();
        // Conjugation is an operand option of the pairwise contraction, which
        // also covers structured payloads such as the identity extension and
        // the bridge deltas of a partial operator.
        let pair = |session: &mut Session<'_>, lhs: &IdxTensor, rhs: &IdxTensor, conj: bool| {
            let options = PairwiseContractionOptions::new().with_rhs_conj(conj);
            contract_pair_on_session(session, lhs, rhs, options)
                .map_err(|error| anyhow::anyhow!("{OPERATION}: contraction failed: {error}"))
        };
        for node in &order.post_order {
            let mut current = tensor_at(&self.ket, node)?.clone();
            for child in order.children.get(node).into_iter().flatten() {
                let env = envs
                    .remove(child)
                    .ok_or_else(|| anyhow::anyhow!("{OPERATION}: missing environment"))?;
                current = pair(session, &current, &env, false)?;
            }
            let [operator, operator_bra, ket_bra] = self.local(node)?;
            current = pair(session, &current, operator, false)?;
            current = pair(session, &current, operator_bra, operator_bra.is_complex())?;
            current = pair(session, &current, ket_bra, ket_bra.is_complex())?;
            envs.insert(node.clone(), current);
        }
        let root = order
            .post_order
            .last()
            .ok_or_else(|| anyhow::anyhow!("{OPERATION}: empty traversal"))?;
        let total = envs
            .remove(root)
            .ok_or_else(|| anyhow::anyhow!("{OPERATION}: no root environment"))?;
        if !envs.is_empty() {
            anyhow::bail!(
                "{OPERATION}: {} environments were not absorbed by the root",
                envs.len()
            );
        }
        let value = total
            .to_scalar()
            .map_err(|error| anyhow::anyhow!("{OPERATION}: {error}"))?;
        Ok((value.real(), value.imag()))
    }
}

/// One pairwise step of the estimate: the live environments, both operands
/// twice and the result. Updates `peak` and returns the result's indices and
/// bytes, or `None` on overflow.
fn step(
    live: u128,
    current: &[DynIndex],
    current_bytes: u128,
    operand: &[DynIndex],
    operand_bytes: u128,
    peak: &mut u128,
) -> Option<(Vec<DynIndex>, u128)> {
    let result = contracted(current, operand);
    let result_bytes = bytes(&result)?;
    let total = live
        .checked_add(current_bytes.checked_mul(2)?)?
        .checked_add(operand_bytes.checked_mul(2)?)?
        .checked_add(result_bytes)?;
    *peak = (*peak).max(total);
    Some((result, result_bytes))
}

fn tensor_at<'a, V: Hash + Eq + std::fmt::Debug>(
    layer: &'a HashMap<V, IdxTensor>,
    node: &V,
) -> anyhow::Result<&'a IdxTensor> {
    layer
        .get(node)
        .ok_or_else(|| anyhow::anyhow!("{OPERATION}: missing tensor at node {node:?}"))
}

/// The indices left after contracting `lhs` with `rhs`.
fn contracted(lhs: &[DynIndex], rhs: &[DynIndex]) -> Vec<DynIndex> {
    lhs.iter()
        .filter(|index| !rhs.iter().any(|other| index.is_contractable(other)))
        .chain(
            rhs.iter()
                .filter(|index| !lhs.iter().any(|other| index.is_contractable(other))),
        )
        .cloned()
        .collect()
}

/// Bytes of a dense tensor over `indices`, or `None` when they overflow
/// `u128`.
fn bytes(indices: &[DynIndex]) -> Option<u128> {
    indices.iter().try_fold(ENTRY_BYTES, |total, index| {
        total.checked_mul(index.dim() as u128)
    })
}

#[cfg(test)]
mod tests;
