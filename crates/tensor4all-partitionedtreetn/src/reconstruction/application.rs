//! How the subset-operator preparation applies the operator to each patch.

use tensor4all_treetn::{
    contraction::ContractionMethod, ApplyOptions, CertifiedApplyError, CertifiedApplyOptions,
};

use super::{absolute_allowance, finite, IsometricNorm, ReconstructionTolerance};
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
    /// Fit with an error measured from the overlap `<y | A | x>` of an operator
    /// the caller asserts is an isometry up to `defect >= ||A^H A - I||_2`:
    /// `share` of the absolute allowance at `tolerance` is split equally over
    /// the patches. The exact image is never formed.
    Isometric {
        options: &'a ApplyOptions<V>,
        share: f64,
        defect: f64,
        norm: IsometricNorm,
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
    /// Fit options, the per-leaf error budget, the caller's isometry
    /// defect bound, and how the charge accounts for it.
    Isometric {
        options: &'a ApplyOptions<V>,
        budget: f64,
        defect: f64,
        norm: IsometricNorm,
    },
}

impl<V> Clone for PreparedLeafApplication<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for PreparedLeafApplication<'_, V> {}

impl<'a, V> LeafApplication<'a, V> {
    /// Whether the application forms the exact image of a leaf, so its zip-up
    /// blocks must be gated before any work.
    pub(super) fn forms_exact_image(&self) -> bool {
        matches!(self, Self::Exact | Self::Measured(_))
    }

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
            Self::Isometric {
                options,
                share,
                defect,
                norm,
                tolerance,
            } => {
                validate_isometric_options(options, defect)?;
                let allowance = absolute_allowance(tolerance, scale)?;
                // As for certified leaves, the per-leaf errors add.
                let budget = finite(share * allowance / term_count.max(1) as f64)?;
                PreparedLeafApplication::Isometric {
                    options,
                    budget,
                    defect,
                    norm,
                }
            }
        })
    }
}

/// Check that isometric application options select the Fit method and hold
/// valid truncation settings, and that the isometry defect bound is finite
/// and nonnegative.
pub(super) fn validate_isometric_options<V>(options: &ApplyOptions<V>, defect: f64) -> Result<()> {
    if options.method != ContractionMethod::Fit {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "isometric operator application",
            reason: "OperatorApplication::Isometric requires ApplyOptions::fit()",
        });
    }
    if !(defect.is_finite() && defect >= 0.0) {
        return Err(PartitionedTreeTNError::InvalidOptions {
            operation: "isometric operator application",
            reason: "OperatorApplication::Isometric requires a finite, nonnegative defect",
        });
    }
    // The retries rewrite `initial_max_bond_dim` and `svd_policy`, so check
    // the caller's values here, before an empty preimage or a rewrite can
    // hide them.
    options.validate()?;
    Ok(())
}

/// A conservative remainder for distributing an absolute error budget.
pub(super) fn remaining_budget(budget: f64, spent: f64) -> f64 {
    if spent == 0.0 {
        return budget;
    }
    let mut remaining = (budget - spent).max(0.0);
    if remaining == 0.0 {
        return 0.0;
    }
    // INVARIANT: both inputs are finite and nonnegative. Step down by one
    // representable `f64` and ensure `spent + remaining <= budget` even when
    // `budget - spent` has a smaller exponent than `budget`.
    remaining = f64::from_bits(remaining.to_bits() - 1);
    while remaining > 0.0 && spent + remaining > budget {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    remaining
}

/// Conservatively scale a nonnegative remaining final-output target down into
/// a factor's local budget so `weight * local_budget <= target`.
pub(super) fn scale_down_budget(target: f64, weight: f64) -> f64 {
    if target <= 0.0 {
        return 0.0;
    }
    if weight == 0.0 || weight == 1.0 {
        return target;
    }
    let mut local = target / weight;
    if !local.is_finite() || local <= 0.0 {
        return if local == f64::INFINITY {
            f64::MAX
        } else {
            0.0
        };
    }
    // Step down one ULP so rounding in `target / weight` never overshoots.
    local = f64::from_bits(local.to_bits() - 1);
    local
}

/// Conservatively round `weight * bound` up by one ULP when `weight != 1.0`.
pub(super) fn scaled_product_upper(weight: f64, bound: f64) -> f64 {
    if weight == 0.0 || bound == 0.0 {
        return 0.0;
    }
    if weight == 1.0 {
        return bound;
    }
    let product = weight * bound;
    if product.is_finite() && product > 0.0 {
        f64::from_bits(product.to_bits() + 1)
    } else {
        product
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
