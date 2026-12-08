//! How the subset-operator preparation applies the operator to each patch.

use tensor4all_treetn::{ApplyOptions, CertifiedApplyError, CertifiedApplyOptions};

use super::{absolute_allowance, finite, ReconstructionTolerance};
use crate::{PartitionedTreeTNError, Result};

/// How [`ReconstructionTarget::prepare_subset_images`](super::ReconstructionTarget) applies the operator to
/// each preimage patch.
#[derive(Debug)]
pub(super) enum LeafApplication<'a, V> {
    /// Exact zip-up; the image carries only backend roundoff.
    Exact,
    /// The caller's truncating options, measured against the exact image.
    Measured(&'a ApplyOptions<V>),
    /// Certified truncation: `share` of the absolute allowance at `tolerance`
    /// is split equally over the patches, and each image's proved bound is its
    /// error. The exact image is never formed.
    Certified {
        share: f64,
        memory_limit: usize,
        tolerance: ReconstructionTolerance,
    },
}

// Manual impls: the variants hold only references and plain values, so the
// enum is `Copy` whether or not `V` is.
impl<V> Clone for LeafApplication<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for LeafApplication<'_, V> {}

pub(super) enum PreparedLeafApplication<'a, V> {
    Exact,
    Measured(&'a ApplyOptions<V>),
    Certified(CertifiedApplyOptions),
}

impl<'a, V> LeafApplication<'a, V> {
    pub(super) fn prepare(
        self,
        scale: f64,
        term_count: usize,
    ) -> Result<PreparedLeafApplication<'a, V>> {
        Ok(match self {
            Self::Exact => PreparedLeafApplication::Exact,
            Self::Measured(options) => PreparedLeafApplication::Measured(options),
            Self::Certified {
                share,
                memory_limit,
                tolerance,
            } => {
                let allowance = absolute_allowance(tolerance, scale)?;
                // The images overlap. Their per-leaf certificates add.
                let budget = finite(share * allowance / term_count.max(1) as f64)?;
                PreparedLeafApplication::Certified(
                    CertifiedApplyOptions::new(budget).with_memory_limit(memory_limit),
                )
            }
        })
    }
}

/// A conservative remainder for distributing an absolute error budget.
pub(super) fn remaining_budget(budget: f64, spent: f64) -> f64 {
    if spent == 0.0 {
        return budget;
    }
    let remaining = (budget - spent).max(0.0);
    if remaining == 0.0 {
        0.0
    } else {
        // INVARIANT: both inputs are finite and nonnegative. One representable
        // step down prevents a rounded-up subtraction from overspending.
        f64::from_bits(remaining.to_bits() - 1)
    }
}

/// Map a certified-application failure to the scheduler's error kinds.
pub(super) fn certified_failure(error: CertifiedApplyError) -> PartitionedTreeTNError {
    const OPERATION: &str = "certified operator application";
    match error {
        CertifiedApplyError::MemoryLimit {
            estimated_bytes,
            limit_bytes,
        } => PartitionedTreeTNError::CertifiedMemoryLimit {
            operation: OPERATION,
            estimated_bytes,
            limit_bytes,
        },
        CertifiedApplyError::BudgetUnreachable { .. } => PartitionedTreeTNError::InvalidOptions {
            operation: OPERATION,
            reason: "a patch cannot be certified within its share of the allowance, which is at roundoff level; raise the share or the tolerance",
        },
        CertifiedApplyError::UnsupportedTopology { .. } => PartitionedTreeTNError::InvalidOptions {
            operation: OPERATION,
            reason: "certified application supports chain-shaped states only; use the exact or measured application on other trees",
        },
        other => PartitionedTreeTNError::tree(format!("{OPERATION}: {other}")),
    }
}

#[cfg(test)]
mod tests;
