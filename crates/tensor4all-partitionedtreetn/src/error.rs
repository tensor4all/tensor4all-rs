//! Errors returned by partitioned TreeTN operations.

use crate::partitioned_tree_tn::{DerivationKind, DerivedTag};
use crate::projector::Projector;
use tensor4all_core::{DynIndex, IdxTensorError, TensorStorageError};
use tensor4all_treetn::TreeTNOperationError;
use thiserror::Error;

/// The result type used by this crate.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::Result;
///
/// let result: Result<usize> = Ok(3);
/// assert_eq!(result.unwrap(), 3);
/// ```
pub type Result<T> = std::result::Result<T, PartitionedTreeTNError>;

/// Errors raised while validating or operating on partitioned TreeTNs.
///
/// `Projector` validation errors are explicit so callers can repair input
/// coordinates and full index identities. Backend and TreeTN failures retain
/// their typed source errors for diagnostics.
///
/// The enum is `#[non_exhaustive]`: variants are added as new failure modes are
/// found, so a caller matching on it must keep a wildcard arm.
///
/// # Examples
///
/// ```
/// use tensor4all_core::DynIndex;
/// use tensor4all_partitionedtreetn::{PartitionedTreeTNError, Projector};
///
/// let index = DynIndex::new_dyn(2);
/// let error = Projector::from_pairs([(index, 2)]).unwrap_err();
/// assert!(matches!(
///     error,
///     PartitionedTreeTNError::ProjectorCoordinateOutOfBounds { value: 2, dim: 2, .. }
/// ));
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PartitionedTreeTNError {
    /// A different projector overlaps an existing partition patch.
    #[error("projectors overlap; use disjoint projector keys or replace the exact key")]
    OverlappingProjectors,

    /// Two projector entries assign different coordinates to one full index.
    #[error("projector entries conflict; use compatible coordinates")]
    ProjectorConflict,

    /// Two TreeTNs do not have the same named node-and-edge topology.
    #[error("TreeTNs have different named topologies; use the same node names and edges")]
    TopologyMismatch,

    /// Two TreeTNs assign site indices differently or use different full site spaces.
    #[error(
        "TreeTNs have different site-index assignments; reindex explicitly before the operation"
    )]
    SiteIndexMismatch,

    /// Two subdomains do not use the same projector key for strict addition.
    #[error("strict subdomain addition requires identical projector keys")]
    ProjectorMismatch,

    /// Two partitions do not have the same set of projector keys.
    #[error(
        "patch layouts differ at projector {projector:?}; refine both partitions onto a common layout first"
    )]
    LayoutMismatch {
        /// The first projector key in canonical order present in one partition
        /// and absent from the other.
        projector: Projector,
    },

    /// An explicit TreeTN center is absent from the network.
    #[error("the requested TreeTN center is absent; choose an existing node name")]
    InvalidCenter,

    /// An `item_sites` entry is not projected by every patch in a lanes operation.
    ///
    /// Every site named in `item_sites` must belong to the layout and be
    /// projected by every patch that the operation runs on.
    #[error(
        "item_sites index {index:?} is not projected by every patch; \
         choose a subset of the projected sites carried by all patches or pass None"
    )]
    InvalidItemSites {
        /// First offending site index in `item_sites`.
        index: DynIndex,
    },

    /// An `item_sites` entry is a transformed-axis (selected) site rather than
    /// a spectator projected site in a uniform merge-refine lanes operation.
    ///
    /// A transformed-axis site does not name a fixed set of work across
    /// butterfly levels, so it cannot define one parallel item; only spectator
    /// projected sites may appear in `item_sites`.
    #[error(
        "item_sites index {index:?} is a transformed-axis site, not a spectator; \
         choose a subset of spectator projected sites carried by all patches or pass None"
    )]
    ItemSitesNotSpectators {
        /// First offending transformed-axis site index in `item_sites`.
        index: DynIndex,
    },

    /// The lane executor failed to run, join, or clean up a lane.
    #[error("lane executor failed: {message}; check the lane pool configuration")]
    LaneFanOut {
        /// Diagnostic message reported by the lane executor.
        message: String,
    },

    /// The supplied operation options are invalid or select a forbidden path.
    #[error("invalid {operation} options: {reason}")]
    InvalidOptions {
        /// Operation whose options were rejected.
        operation: &'static str,
        /// Repair guidance for the rejected option combination.
        reason: &'static str,
    },

    /// `LinsolveOptions::residual_check` holds invalid `RandomProbe` parameters.
    ///
    /// The typed cause is the `source`: match on it for `ZeroRank`,
    /// `ZeroSamples` or `InvalidTol { tol }` (the rejected value is kept).
    /// Rejected before routing, so every route gives the same diagnosis as
    /// `square_linsolve`.
    #[error("invalid {operation} options: {source}")]
    InvalidResidualCheck {
        /// Operation whose options were rejected.
        operation: &'static str,
        /// Why the residual check was rejected.
        #[source]
        source: tensor4all_treetn::ResidualCheckError,
    },

    /// An operation is not supported on a patch with implicit-identity nodes.
    #[error("{operation} does not support implicit-identity patches: {reason}")]
    ImplicitIdentityUnsupported {
        /// Operation that refused the implicit-identity patch.
        operation: &'static str,
        /// Explanation and repair guidance.
        reason: &'static str,
    },

    /// A scheduling resource limit was reached before a valid result existed.
    #[error(
        "{operation} reached its {limit} limit of {value}; raise the limit or reduce the request"
    )]
    ResourceLimit {
        /// Operation whose budget was exhausted.
        operation: &'static str,
        /// Name of the exhausted option.
        limit: &'static str,
        /// Observed value when the limit was crossed.
        value: usize,
    },

    /// The exact sum of one group of patches would exceed the configured limit.
    ///
    /// Returned before the sum is formed by
    /// [`PartitionedTreeTN::contract`](crate::PartitionedTreeTN::contract) and
    /// [`PartitionedTreeTN::contract_selected`](crate::PartitionedTreeTN::contract_selected)
    /// using [`PartitionedContractionOptions::group_sum_limit_bytes`](crate::PartitionedContractionOptions::group_sum_limit_bytes).
    /// [`contract_adaptive`](crate::contract_adaptive), its variants, and
    /// [`add_with_patching`](crate::add_with_patching) use
    /// [`PatchingOptions::group_sum_limit_bytes`](crate::PatchingOptions::group_sum_limit_bytes).
    /// The size is the estimate of
    /// [`TreeTN::estimate_exact_sum_bytes`](tensor4all_treetn::TreeTN::estimate_exact_sum_bytes).
    ///
    /// # Remedy
    /// A group holds every contribution to one output: in a contraction, the
    /// compatible patch pairs with one output projector; in
    /// `add_with_patching`, the input patches with one key. Its summed bond is
    /// the sum of the contribution bonds.
    ///
    /// - An operator that mixes every value of the indices the patches fix,
    ///   such as a Fourier transform on patches of the transformed variable,
    ///   puts every patch pair into one group. Apply such an operator with
    ///   [`schedule_merge_refine`](crate::reconstruction::schedule_merge_refine)
    ///   (or the patched Fourier transform of `tensor4all-quanticstransform`,
    ///   built on it) instead of `contract` or `contract_adaptive`.
    /// - [`PartitionedTreeTN::contract_selected`](crate::PartitionedTreeTN::contract_selected)
    ///   and [`contract_adaptive_selected`](crate::contract_adaptive_selected)
    ///   check and build only the groups of the wanted outputs, so an output
    ///   that is not needed costs nothing.
    /// - Otherwise raise the limit if the memory is available, leaving room for
    ///   the truncation that follows the sum; see
    ///   [`DEFAULT_GROUP_SUM_LIMIT_BYTES`](crate::DEFAULT_GROUP_SUM_LIMIT_BYTES)
    ///   for a rule relating the limit to a memory budget.
    #[error(
        "{operation}: the exact sum of {terms} patches would take an estimated {estimated_bytes} \
         bytes, above group_sum_limit_bytes = {limit_bytes}; raise the limit, form only the \
         outputs you need, or, for an operator that mixes every value of the patched indices, \
         apply it with schedule_merge_refine"
    )]
    GroupSumLimit {
        /// Operation that would have formed the sum.
        operation: &'static str,
        /// Number of patches in the sum.
        terms: usize,
        /// Estimated size of the built sum, in bytes.
        estimated_bytes: usize,
        /// The limit it exceeds, in bytes.
        limit_bytes: usize,
    },

    /// A certified operator application on one patch was refused because its
    /// memory estimate exceeds the configured limit.
    ///
    /// Returned by
    /// [`schedule_merge_refine`](crate::reconstruction::schedule_merge_refine)
    /// under
    /// [`OperatorApplication::Certified`](crate::reconstruction::OperatorApplication::Certified),
    /// mapped from
    /// [`CertifiedApplyError::MemoryLimit`](tensor4all_treetn::CertifiedApplyError::MemoryLimit),
    /// which documents when each estimate is checked. Both numbers are kept, so
    /// the estimate is never reported as the limit.
    ///
    /// # Remedy
    /// Split the input into finer patches, whose bonds are smaller, or raise
    /// `memory_limit` if the machine has the memory.
    #[error(
        "{operation} needs an estimated {estimated_bytes} bytes for one patch, above \
         memory_limit = {limit_bytes} bytes; apply it to finer patches or raise the limit"
    )]
    CertifiedMemoryLimit {
        /// Operation whose application was refused.
        operation: &'static str,
        /// The estimate that exceeded the limit, in bytes.
        estimated_bytes: usize,
        /// The configured `memory_limit`, in bytes.
        limit_bytes: usize,
    },

    /// An [`OperatorApplication::Isometric`](crate::reconstruction::OperatorApplication::Isometric)
    /// leaf application could not bring its charged error within its share
    /// of the allowance, even after its retries tightened the truncation and
    /// raised the zip-up start cap.
    ///
    /// The charged error is `sqrt(||x||^2 + ||y||^2 - 2 Re <y|A|x> +
    /// defect ||x||^2)` plus a roundoff term, so it cannot resolve errors
    /// below about `sqrt(f64::EPSILON) * ||x||`; a share near that floor fails
    /// here. When the defect term `sqrt(defect) ||x||` alone exceeds the
    /// budget, no fit is attempted (`attempts == 0`). Under
    /// [`IsometricNorm::Measured`](crate::reconstruction::IsometricNorm::Measured)
    /// the charge is `sqrt(||A x||^2 + ||y||^2 - 2 Re <y|A|x>)` with
    /// `||A x||^2` measured, plus the roundoff term; there is no defect term
    /// unless the measurement exceeded its memory limit.
    ///
    /// # Remedy
    /// Raise the application share or the tolerance, use a finer input
    /// partition, whose leaves have smaller norms, supply a tighter `defect`
    /// bound, or measure `||A x||^2` with
    /// [`OperatorApplication::isometric_measured`](crate::reconstruction::OperatorApplication::isometric_measured).
    #[error(
        "{operation}: a leaf's charged error {residual:e} stays above its budget {budget:e} \
         after {attempts} attempts; raise the share or the tolerance, use finer patches, or \
         supply a tighter defect bound"
    )]
    IsometricBudgetUnreachable {
        /// Operation whose application was refused.
        operation: &'static str,
        /// Charged error of the last attempt, or the defect term alone when
        /// no fit was attempted.
        residual: f64,
        /// The leaf's (or pass's) error budget.
        budget: f64,
        /// Number of fit attempts made.
        attempts: usize,
    },

    /// The automatic refinement of differing patch layouts in
    /// [`PartitionedTreeTN::add`](crate::PartitionedTreeTN::add),
    /// [`PartitionedTreeTN::add_truncated`](crate::PartitionedTreeTN::add_truncated),
    /// [`PartitionedTreeTN::contract`](crate::PartitionedTreeTN::contract),
    /// [`contract_adaptive`](crate::contract_adaptive), or
    /// [`contract_adaptive_selected`](crate::contract_adaptive_selected)
    /// needs more layout projectors than
    /// [`AUTOMATIC_REFINEMENT_LIMIT`](crate::AUTOMATIC_REFINEMENT_LIMIT).
    ///
    /// Nothing has been refined when this is returned. To refine beyond the
    /// limit, call
    /// [`PartitionedTreeTN::refine_to`](crate::PartitionedTreeTN::refine_to)
    /// explicitly, which is not limited.
    #[error(
        "automatic refinement needs {atoms} atoms, above the limit of {limit}; \
         refine the operands explicitly with refine_to or use fewer projected indices"
    )]
    RefinementTooLarge {
        /// Number of layout projectors the refinement needs (or a lower bound
        /// already above `limit` when splitting stops early to avoid unbounded
        /// allocation), saturating at `usize::MAX`. For `contract` this is the
        /// per-operand common refinement; for adaptive contraction it is the
        /// common refinement of the selected overlapping output projectors.
        atoms: usize,
        /// The limit that `atoms` exceeds.
        limit: usize,
    },

    /// A partition volume is unrepresentable: the `f64` patch-volume product
    /// overflowed to infinity, or a dense materialization element count or
    /// fused bond dimension overflowed `usize`.
    #[error("partition volume overflowed the representable range; use smaller site dimensions")]
    VolumeOverflow,

    /// A checked logical local-tensor element count overflowed `usize`.
    #[error(
        "logical tensor parameter count overflowed usize; use smaller tensors or bond dimensions"
    )]
    LogicalParameterCountOverflow,

    /// A norm, budget, or volume sum required by adaptive patching was not
    /// finite.
    #[error("adaptive patching encountered a non-finite norm, truncation budget, or volume sum")]
    NonFiniteAdaptiveValue,

    /// The partition has no patches.
    #[error("partitioned TreeTN is empty; add at least one patch")]
    Empty,

    /// An operation required a region outside a partition's defined coverage.
    ///
    /// Inside a partition's coverage, an absent patch is an exact zero; outside
    /// it, the value is unknown (uncomputed). Operations that read or depend on
    /// an uncovered region fail with this error and leave all inputs untouched.
    #[error(
        "region {projector:?} lies outside the partition's defined coverage; \
         restrict the operation to the covered region or compute the missing patches first"
    )]
    OutsideCoverage {
        /// First offending projector that lies outside the defined coverage.
        projector: Projector,
    },

    /// A mapping changed the site space so the partition's explicit coverage can
    /// no longer be transported.
    ///
    /// Coverage is never dropped silently (dropping it would turn unknown
    /// regions into exact zeros). Call
    /// [`PartitionedTreeTN::clear_coverage`](crate::PartitionedTreeTN::clear_coverage)
    /// before mapping, then re-attach a coverage with
    /// [`PartitionedTreeTN::with_coverage`](crate::PartitionedTreeTN::with_coverage)
    /// if needed.
    #[error(
        "the mapping changed the site space so the partition's explicit coverage cannot be \
         transported; call clear_coverage() first and re-attach coverage with with_coverage()"
    )]
    CoverageSiteSpaceChanged,

    /// An operation read a region recorded as derived rather than stored.
    ///
    /// A derived region is not stored as a patch and must not be silently read
    /// as zero. Store or recompute the patch data for the region before
    /// retrying; removing its tag with
    /// [`PartitionedTreeTN::without_derived_tag`](crate::PartitionedTreeTN::without_derived_tag)
    /// without storing patch data drops the mark and makes the region read as
    /// zero.
    #[error(
        "region {projector:?} is a derived region (tag {tag_name:?}, {tag:?}, {kind:?}); \
         store or recompute the patch data before reading (without_derived_tag drops the mark and reads zero)"
    )]
    DerivedRegion {
        /// First offending derived-region target projector in canonical order.
        projector: Projector,
        /// Opaque tag of the conflicting derived region.
        tag: DerivedTag,
        /// Human-readable tag name of the conflicting derived region.
        tag_name: String,
        /// Caller metadata classifying the derivation rule as exact or approximate.
        kind: DerivationKind,
    },

    /// A projector refers to a site index absent by full identity.
    #[error("projector index {index:?} is absent from the TreeTN site space")]
    ProjectorIndexNotFound {
        /// The full index supplied by the caller.
        index: DynIndex,
    },

    /// A projector coordinate is outside the matched TreeTN site dimension.
    #[error(
        "projector coordinate {value} is out of range for index {index:?} with dimension {dim}"
    )]
    ProjectorCoordinateOutOfBounds {
        /// The full index supplied by the caller.
        index: DynIndex,
        /// The invalid zero-based coordinate.
        value: usize,
        /// The dimension of the matching TreeTN site index.
        dim: usize,
    },

    /// The input TreeTN is not one connected acyclic tree.
    #[error("invalid TreeTN topology: {source}")]
    InvalidTopology {
        /// The underlying topology diagnostic.
        #[source]
        source: TreeTNOperationError,
    },

    /// The TreeTN tensors have incompatible scalar dtypes.
    #[error("TreeTN tensors have mixed scalar dtypes: expected {expected}, found {actual}")]
    DTypeMismatch {
        /// The dtype established by the first node.
        expected: String,
        /// The incompatible dtype found at a later node.
        actual: String,
    },

    /// An IdxTensor dtype is not supported by this crate's masking path.
    #[error("unsupported IdxTensor scalar dtype: {dtype}")]
    UnsupportedDType {
        /// A diagnostic name for the unsupported dtype.
        dtype: String,
    },

    /// The residual check of the Fit that forms one output patch failed.
    ///
    /// Raised when [`ContractionOptions::residual_check`](tensor4all_treetn::contraction::ContractionOptions::residual_check)
    /// asks for a check and a pair's Fit estimates a residual at or above its
    /// tolerance. `source` is the
    /// [`TreeTNOperationError::FitResidualCheckFailed`] with the estimate and
    /// the tolerance. Only pairs that run a Fit are checked: pairs contracted
    /// exactly and the sums of several pairs into one patch are not.
    #[error("Fit residual check failed for output patch {output:?}: {source}")]
    FitResidualCheckFailed {
        /// The projector of the output patch whose Fit failed the check, boxed
        /// to keep the error type small.
        output: Box<Projector>,
        /// The failed check, with its estimate and tolerance.
        #[source]
        source: TreeTNOperationError,
    },

    /// An operation on the underlying TreeTN failed.
    #[error("TreeTN operation failed: {source}")]
    TreeTN {
        /// The original TreeTN diagnostic.
        #[source]
        source: TreeTNOperationError,
    },

    /// Tensor storage materialization or access failed.
    #[error("tensor storage operation failed: {source}")]
    TensorStorage {
        /// The original storage diagnostic.
        #[source]
        source: TensorStorageError,
    },

    /// Tensor construction or backend execution failed.
    #[error("tensor construction or backend operation failed: {source}")]
    TensorConstruction {
        /// The original tensor diagnostic and source chain.
        #[source]
        source: anyhow::Error,
    },
}

impl From<TreeTNOperationError> for PartitionedTreeTNError {
    fn from(source: TreeTNOperationError) -> Self {
        Self::TreeTN { source }
    }
}

impl From<IdxTensorError> for PartitionedTreeTNError {
    fn from(source: IdxTensorError) -> Self {
        match source {
            IdxTensorError::Storage { source } => Self::TensorStorage { source },
            source => Self::TensorConstruction {
                source: anyhow::Error::new(source),
            },
        }
    }
}

impl PartitionedTreeTNError {
    /// Name `output` in a failed Fit residual check; any other error is returned unchanged.
    pub(crate) fn naming_output(self, output: &Projector) -> Self {
        match self {
            Self::TreeTN {
                source: source @ TreeTNOperationError::FitResidualCheckFailed { .. },
            } => Self::FitResidualCheckFailed {
                output: Box::new(output.clone()),
                source,
            },
            error => error,
        }
    }

    pub(crate) fn tree(message: impl Into<String>) -> Self {
        Self::TreeTN {
            source: anyhow::anyhow!(message.into()).into(),
        }
    }

    pub(crate) fn invalid_topology(source: TreeTNOperationError) -> Self {
        Self::InvalidTopology { source }
    }
}

#[cfg(test)]
mod tests;
