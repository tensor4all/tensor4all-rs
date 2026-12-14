//! Longest-processing-time-first (LPT) work-item ordering for multi-lane
//! dispatchers (#1700).
//!
//! When a `*_on_lanes` dispatcher fans independent work items across more than
//! one scheduler lane, sorting items heaviest-first before dispatch reduces
//! straggler tails while preserving deterministic, canonical output assembly
//! and first-error ordering. Single-lane calls (`lane_count <= 1`) bypass
//! reordering and follow the existing canonical path unchanged.

use rustc_hash::FxHashMap;
use std::fmt::Debug;
use std::hash::Hash;

use crate::error::{PartitionedTreeTNError, Result};
use crate::projector::index::ProjectorIndex;
use crate::projector::Projector;
use crate::subdomain_tree_tn::SubDomainTreeTN;

/// Cheap pre-dispatch cost estimate for one lane work item.
///
/// Ordered descending by `max_bond_dim` first and total tensor `param_count`
/// second (fallback when bond dimensions tie or trees are bondless).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct WorkCost {
    max_bond_dim: usize,
    param_count: usize,
}

impl WorkCost {
    /// Zero work cost.
    pub(crate) const ZERO: Self = Self {
        max_bond_dim: 0,
        param_count: 0,
    };

    /// Cheap cost estimate for a single patch: its largest internal bond
    /// dimension and total logical tensor parameter count across all nodes.
    pub(crate) fn of_subdomain<V>(subdomain: &SubDomainTreeTN<V>) -> Self
    where
        V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let max_bond_dim = subdomain.max_bond_dim();
        let data = subdomain.data();
        let mut param_count = 0usize;
        for node in data.node_indices() {
            if let Some(tensor) = data.tensor(node) {
                let local = tensor
                    .indices()
                    .iter()
                    .fold(1usize, |acc, idx| acc.saturating_mul(idx.dim));
                param_count = param_count.saturating_add(local);
            }
        }
        Self {
            max_bond_dim,
            param_count,
        }
    }

    /// Combine two work costs with saturating addition.
    pub(crate) fn add(self, other: Self) -> Self {
        Self {
            max_bond_dim: self.max_bond_dim.saturating_add(other.max_bond_dim),
            param_count: self.param_count.saturating_add(other.param_count),
        }
    }

    /// Scale a work cost by a repetition/point-count factor with saturating
    /// multiplication.
    pub(crate) fn scale(self, factor: usize) -> Self {
        Self {
            max_bond_dim: self.max_bond_dim.saturating_mul(factor),
            param_count: self.param_count.saturating_mul(factor),
        }
    }

    /// Sum the work costs of an iterator of patches.
    pub(crate) fn sum_subdomains<'a, V, I>(subdomains: I) -> Self
    where
        V: Clone + Hash + Eq + Ord + Send + Sync + Debug + 'a,
        I: IntoIterator<Item = &'a SubDomainTreeTN<V>>,
    {
        subdomains
            .into_iter()
            .fold(Self::ZERO, |acc, patch| acc.add(Self::of_subdomain(patch)))
    }
}

/// Lookup helper for estimating patch costs against a partition's stored map,
/// falling back to a `ProjectorIndex` only when a target projector is a refined
/// sub-patch rather than an exact stored key.
pub(crate) struct PartitionCostLookup<'a, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    data: &'a FxHashMap<Projector, SubDomainTreeTN<V>>,
    fallback: Option<(Vec<&'a SubDomainTreeTN<V>>, ProjectorIndex)>,
}

impl<'a, V> PartitionCostLookup<'a, V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    pub(crate) fn new(
        data: &'a FxHashMap<Projector, SubDomainTreeTN<V>>,
        needs_index: bool,
    ) -> Self {
        let fallback = if needs_index {
            let patches: Vec<&'a SubDomainTreeTN<V>> = data.values().collect();
            let projectors: Vec<&Projector> = patches.iter().map(|p| p.projector()).collect();
            let index = ProjectorIndex::new(&projectors);
            Some((patches, index))
        } else {
            None
        };
        Self { data, fallback }
    }

    pub(crate) fn cost_of(&self, projector: &Projector) -> WorkCost {
        if let Some(exact) = self.data.get(projector) {
            return WorkCost::of_subdomain(exact);
        }
        if let Some((patches, index)) = &self.fallback {
            for pos in index.overlapping(projector) {
                if let Some(patch) = patches.get(pos)
                    && patch.projector().intersection(projector).is_some()
                {
                    return WorkCost::of_subdomain(patch);
                }
            }
        }
        WorkCost::ZERO
    }
}

#[cfg(test)]
mod dispatch_trace {
    use std::cell::RefCell;

    thread_local! {
        static TRACE: RefCell<Option<Vec<Vec<usize>>>> = const { RefCell::new(None) };
    }

    pub(super) fn record(order: Vec<usize>) {
        TRACE.with(|cell| {
            if let Some(log) = cell.borrow_mut().as_mut() {
                log.push(order);
            }
        });
    }

    pub(super) fn capture<R>(f: impl FnOnce() -> R) -> (R, Vec<Vec<usize>>) {
        TRACE.with(|cell| {
            *cell.borrow_mut() = Some(Vec::new());
        });
        let result = f();
        let recorded = TRACE.with(|cell| cell.borrow_mut().take().unwrap_or_default());
        (result, recorded)
    }
}

/// Reorder canonical work items into descending-cost (LPT) dispatch order when
/// running across multiple lanes.
///
/// Ties are broken by ascending canonical index so dispatch order is
/// deterministic and stable. When `lane_count <= 1` or `items.len() <= 1`, the
/// items stay in their existing canonical order and `None` is returned as the
/// permutation.
pub(crate) fn reorder_for_lpt<Item>(
    lane_count: usize,
    items: Vec<Item>,
    mut cost_fn: impl FnMut(&Item) -> WorkCost,
) -> (Vec<Item>, Option<Vec<usize>>) {
    if lane_count <= 1 || items.len() <= 1 {
        #[cfg(test)]
        dispatch_trace::record((0..items.len()).collect());
        return (items, None);
    }

    let mut scheduled: Vec<(usize, WorkCost, Item)> = items
        .into_iter()
        .enumerate()
        .map(|(canonical_idx, item)| {
            let cost = cost_fn(&item);
            (canonical_idx, cost, item)
        })
        .collect();
    scheduled.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let order: Vec<usize> = scheduled
        .iter()
        .map(|(canonical_idx, _, _)| *canonical_idx)
        .collect();
    #[cfg(test)]
    dispatch_trace::record(order.clone());

    let dispatch_items: Vec<Item> = scheduled.into_iter().map(|(_, _, item)| item).collect();
    (dispatch_items, Some(order))
}

/// Restore lane results returned in LPT dispatch order back to their original
/// canonical item order.
pub(crate) fn restore_canonical_order<T>(
    order: Option<Vec<usize>>,
    results: Vec<T>,
) -> Result<Vec<T>> {
    restore_canonical_order_with_err(order, results, |message| {
        PartitionedTreeTNError::LaneFanOut { message }
    })
}

/// Restore lane results returned in LPT dispatch order back to their original
/// canonical item order, constructing a caller-chosen error if lengths or
/// indices are inconsistent.
pub(crate) fn restore_canonical_order_with_err<T, E>(
    order: Option<Vec<usize>>,
    results: Vec<T>,
    make_err: impl FnOnce(String) -> E,
) -> std::result::Result<Vec<T>, E> {
    let Some(order) = order else {
        return Ok(results);
    };
    let n = results.len();
    if order.len() != n {
        return Err(make_err(format!(
            "LPT order length ({}) does not match lane result count ({n})",
            order.len()
        )));
    }
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (canonical_idx, value) in order.into_iter().zip(results) {
        let Some(slot) = slots.get_mut(canonical_idx) else {
            return Err(make_err(format!(
                "LPT canonical index {canonical_idx} out of bounds for {n} items"
            )));
        };
        *slot = Some(value);
    }
    let mut restored = Vec::with_capacity(n);
    for (idx, opt) in slots.into_iter().enumerate() {
        let Some(value) = opt else {
            return Err(make_err(format!(
                "missing LPT lane result at canonical index {idx}"
            )));
        };
        restored.push(value);
    }
    Ok(restored)
}

#[cfg(test)]
mod tests;
