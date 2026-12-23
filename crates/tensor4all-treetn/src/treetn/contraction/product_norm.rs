//! `||A x||^2 = <x | A^H A | x>` for the product of two networks, contracted
//! leaf to root without forming the product `A x`.
//!
//! The four layers `x`, `A`, `conj(A)` and `conj(x)` are contracted node by
//! node in a fixed pairwise order: the ket tensor, then each child
//! environment, then the operator, its conjugate and the bra tensor. An
//! environment carries the four bonds towards the parent, so it holds
//! `chi_x^2 chi_A^2` entries on a chain; the largest intermediate is about
//! `d` times that. Before any contraction the same order is replayed on the
//! index sets alone, which gives the peak memory exactly for this order.
//!
//! Shared by `linear_operator_image_norm_squared_on_session` (#1797) and the
//! SRC error check (#1872).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use anyhow::Result;
use tensor4all_core::index_ops::common_inds;
use tensor4all_core::{IndexLike, TensorLike};

use super::TreeTN;

/// Bytes per entry assumed by the memory estimate: complex double precision,
/// the larger of the two scalar kinds.
pub(crate) const ENTRY_BYTES: u128 = 16;

/// The four layers of `<x | A^H A | x>`, with bonds that no two layers share.
pub(crate) struct Layers<T, V> {
    pub(crate) ket: HashMap<V, T>,
    pub(crate) operator: HashMap<V, T>,
    /// `A` with fresh bonds and fresh input indices, not yet conjugated.
    pub(crate) operator_bra: HashMap<V, T>,
    /// `x` with fresh bonds and the fresh input indices, not yet conjugated.
    pub(crate) ket_bra: HashMap<V, T>,
}

/// The post-order traversal and each node's children, in a fixed order.
pub(crate) struct Order<V> {
    pub(crate) post_order: Vec<V>,
    children: HashMap<V, Vec<V>>,
}

impl<T, V> Layers<T, V>
where
    T: TensorLike,
    <T::Index as IndexLike>::Id: Clone + Hash + Eq + Ord + std::fmt::Debug + Send + Sync,
    V: Clone + Hash + Eq + Ord + Send + Sync + std::fmt::Debug,
{
    /// The layers of `||A x||^2` for the product of `state` (`x`) and
    /// `operator` (`A`), which share site indices node by node. Every site
    /// index that only one of them carries is an index of the product.
    pub(crate) fn new(operator: &TreeTN<T, V>, state: &TreeTN<T, V>) -> Result<Self> {
        // Fresh bonds for every layer, so no two layers share a bond.
        let ket_tn = state.sim_internal_inds();
        let operator_tn = operator.sim_internal_inds();
        let operator_bra_tn = operator.sim_internal_inds();
        let ket_bra_tn = state.sim_internal_inds();
        let mut layers = Self {
            ket: HashMap::new(),
            operator: HashMap::new(),
            operator_bra: HashMap::new(),
            ket_bra: HashMap::new(),
        };
        for name in state.node_names() {
            let tensor_of = |tn: &TreeTN<T, V>, layer: &str| {
                tn.node_index(&name)
                    .and_then(|node| tn.tensor(node))
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("the {layer} has no tensor at node {name:?}"))
            };
            let mut operator_bra = tensor_of(&operator_bra_tn, "operator")?;
            let mut ket_bra = tensor_of(&ket_bra_tn, "state")?;
            // The bra side gets fresh input indices: conj(A) and conj(x) meet
            // there, while A and conj(A) share the output indices.
            for shared in common_inds(
                &operator_bra.external_indices(),
                &ket_bra.external_indices(),
            ) {
                let primed = shared.sim();
                operator_bra = operator_bra.replaceind(&shared, &primed)?;
                ket_bra = ket_bra.replaceind(&shared, &primed)?;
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
    pub(crate) fn order(&self, state: &TreeTN<T, V>) -> Result<Order<V>> {
        state
            .validate_tree()
            .map_err(|error| anyhow::anyhow!("the state is not a tree: {error}"))?;
        let root = state
            .node_names()
            .into_iter()
            .min()
            .ok_or_else(|| anyhow::anyhow!("empty state"))?;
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
                "the traversal reached {} of {} nodes",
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
    fn local(&self, node: &V) -> Result<[&T; 3]> {
        Ok([
            tensor_at(&self.operator, node)?,
            tensor_at(&self.operator_bra, node)?,
            tensor_at(&self.ket_bra, node)?,
        ])
    }

    /// The peak memory of [`Self::contract`] in bytes, replayed on index
    /// sets: `u128::MAX` when it does not fit in `u128`.
    pub(crate) fn estimated_peak(&self, order: &Order<V>) -> Result<u128> {
        Ok(self.checked_peak(order)?.unwrap_or(u128::MAX))
    }

    /// [`Self::estimated_peak`], or `None` when a size overflows `u128`.
    fn checked_peak(&self, order: &Order<V>) -> Result<Option<u128>> {
        let mut envs: HashMap<V, (Vec<T::Index>, u128)> = HashMap::new();
        let mut live = 0_u128;
        let mut peak = 0_u128;
        for node in &order.post_order {
            let mut current = tensor_at(&self.ket, node)?.external_indices();
            let Some(mut current_bytes) = bytes(&current) else {
                return Ok(None);
            };
            for child in order.children.get(node).into_iter().flatten() {
                let (indices, size) = envs
                    .remove(child)
                    .ok_or_else(|| anyhow::anyhow!("missing environment"))?;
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
                let indices = tensor.external_indices();
                let Some(size) = bytes(&indices) else {
                    return Ok(None);
                };
                let Some(next) = step(live, &current, current_bytes, &indices, size, &mut peak)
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
    ///
    /// `pair(lhs, rhs, conj)` contracts two tensors, with `rhs` conjugated when
    /// `conj` is set. Returns the scalar tensor `<x|A^H A|x>`, unchecked.
    pub(crate) fn contract(
        &self,
        order: &Order<V>,
        mut pair: impl FnMut(&T, &T, bool) -> Result<T>,
    ) -> Result<T> {
        let mut envs: HashMap<V, T> = HashMap::new();
        for node in &order.post_order {
            let mut current = tensor_at(&self.ket, node)?.clone();
            for child in order.children.get(node).into_iter().flatten() {
                let env = envs
                    .remove(child)
                    .ok_or_else(|| anyhow::anyhow!("missing environment"))?;
                current = pair(&current, &env, false)?;
            }
            let [operator, operator_bra, ket_bra] = self.local(node)?;
            current = pair(&current, operator, false)?;
            current = pair(&current, operator_bra, operator_bra.is_complex())?;
            current = pair(&current, ket_bra, ket_bra.is_complex())?;
            envs.insert(node.clone(), current);
        }
        let root = order
            .post_order
            .last()
            .ok_or_else(|| anyhow::anyhow!("empty traversal"))?;
        let total = envs
            .remove(root)
            .ok_or_else(|| anyhow::anyhow!("no root environment"))?;
        if !envs.is_empty() {
            anyhow::bail!("{} environments were not absorbed by the root", envs.len());
        }
        Ok(total)
    }
}

/// One pairwise step of the estimate: the live environments, both operands
/// twice and the result. Updates `peak` and returns the result's indices and
/// bytes, or `None` on overflow.
pub(crate) fn step<I: IndexLike>(
    live: u128,
    current: &[I],
    current_bytes: u128,
    operand: &[I],
    operand_bytes: u128,
    peak: &mut u128,
) -> Option<(Vec<I>, u128)> {
    let result = contracted(current, operand);
    let result_bytes = bytes(&result)?;
    let total = live
        .checked_add(current_bytes.checked_mul(2)?)?
        .checked_add(operand_bytes.checked_mul(2)?)?
        .checked_add(result_bytes)?;
    *peak = (*peak).max(total);
    Some((result, result_bytes))
}

fn tensor_at<'a, T, V: Hash + Eq + std::fmt::Debug>(
    layer: &'a HashMap<V, T>,
    node: &V,
) -> Result<&'a T> {
    layer
        .get(node)
        .ok_or_else(|| anyhow::anyhow!("missing tensor at node {node:?}"))
}

/// The indices left after contracting `lhs` with `rhs`.
fn contracted<I: IndexLike>(lhs: &[I], rhs: &[I]) -> Vec<I> {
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
pub(crate) fn bytes<I: IndexLike>(indices: &[I]) -> Option<u128> {
    indices.iter().try_fold(ENTRY_BYTES, |total, index| {
        total.checked_mul(index.dim() as u128)
    })
}
