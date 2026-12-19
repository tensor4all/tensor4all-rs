//! Fixed-output-layout uniform butterfly merge-refine scheduler.
//!
//! Unlike the adaptive [`super::schedule_merge_refine`] path (which probes
//! unsplit candidates and per-axis splits under [`super::MergePolicy`]), this
//! module executes a deterministic uniform butterfly schedule:
//!
//! - **Stage 0** applies the subset operator once per input patch independently
//!   and restricts each image to its disjoint spectator cells.
//! - **Levels `1..=output_depth`** deterministically drop one input bit and fix
//!   one output bit per active axis at every level (filtered by
//!   `options.merge_refine.output_regions` or
//!   `options.output_regions_by_spectator` when set). Because every active axis
//!   advances by exactly one input bit and one output bit per level, the
//!   butterfly plan and target output layout are unique. Nothing is ever sized
//!   to an unsplit network (`stopped_regions == 0`), and every
//!   `(spectator_cell, output_prefix, input_parent_key)` butterfly group is an
//!   independent job that runs in parallel on caller-owned [`TenferroLanes`]
//!   with zero process-global backend re-entry.

use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    fmt::Debug,
    hash::Hash,
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use hataori::{map_in_lanes, MapInError};
use hataori_tenferro::TenferroLanes;
use tensor4all_core::{IdxTensor, SvdTruncationPolicy};
use tensor4all_tensorbackend::{explicit::Session, CpuEngine};
use tensor4all_treetn::{
    apply_linear_operator_certified_to_indices_on_session, CertifiedApplyError,
    CertifiedApplyOptions, LinearOperator, SiteIndexNetwork, TruncationOptions,
};

use super::super::application::{certified_failure, remaining_budget, scale_down_budget};
use super::super::engine::{checked_add, MergeExecution};
use super::super::lanes::ensure_serial_cpu_lanes;
use super::super::target::{
    apply_subset_term_with_truncation_on_session, PreparedSubsetOperator, SubsetOperatorPlan,
    SubsetTermBinding,
};
use super::super::{
    absolute_allowance, finite, invalid, validate_tolerance, ReconstructionTarget,
    ReconstructionTolerance, SubsetOperatorOptions,
};
use super::{
    spectators, InputKey, MergeCounters, MergePolicy, MergeRefineLevelReport, MergeRefineOptions,
    MergeRefineRegion, MergeRefineReport, MergeRefineResult, OperatorApplication, OutputKey,
    OutputRegion, ScheduleGeometry,
};
use crate::lpt::{reorder_for_lpt, restore_canonical_order, WorkCost};
use crate::partitioned_tree_tn::{resolve_item_sites, LogicalKey};
use crate::patching::logical_parameter_count;
use crate::subdomain_tree_tn::{validate_contraction_options, validate_truncation_options};
use crate::{
    DynIndex, PartitionedContractionOptions, PartitionedTreeTNError, Projector, Result,
    SubDomainTreeTN,
};

/// Multi-axis execution order for uniform merge-refine transforms.
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{AxisOrder, UniformMergeRefineOptions};
///
/// let options = UniformMergeRefineOptions::<usize>::default();
/// assert_eq!(options.axis_order, AxisOrder::Fused);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AxisOrder {
    /// Apply a single fused multi-axis operator in one uniform schedule.
    #[default]
    Fused,
    /// Apply one per-axis operator at a time in the order of `axes`, with
    /// the remaining axes treated as spectators during each pass.
    ///
    /// Supported by the patched-Fourier uniform front ends with
    /// [`OperatorApplication::Exact`] only; [`OperatorApplication::Certified`]
    /// is rejected with [`PartitionedTreeTNError::InvalidOptions`], and the
    /// lower-level [`schedule_merge_refine_uniform`] and
    /// [`schedule_merge_refine_uniform_on_lanes`] entry points reject
    /// `Sequential` outright because they execute a single supplied operator.
    ///
    /// Under multi-axis `Sequential`, `report().error_bound` accumulates
    /// per-pass butterfly merge truncation error across passes, while
    /// `application_error_bound` (`None` when Stage 0 truncates unmeasured on
    /// the final pass, `Some(0.0)` otherwise),
    /// `application_error_bound.unwrap_or(0.0) + Σ levels[*].error_bound`, and
    /// other `MergeRefineReport` counters reflect the final pass only.
    Sequential,
}

/// How the butterfly merges of the uniform schedule truncate each merged tree
/// under [`OperatorApplication::Exact`].
///
/// [`MergeBudget::Norm`] (the default) applies the `svd_policy` of
/// [`UniformMergeRefineOptions::truncation`] to every merged tree, judging each
/// tree on its own singular values. [`MergeBudget::Volume`] instead gives each
/// child output region `r` of a level the absolute squared discarded-weight
/// budget `B_r = cutoff · ‖F‖² · V_r / V` — the rule
/// [`BudgetAllocation::Volume`](crate::BudgetAllocation::Volume) applies to
/// assembled outputs — where `V_r` is the region's volume, `V` the total
/// volume of the level's planned regions, and `‖F‖²` an a-priori reference:
/// the caller-supplied `reference_norm_squared`, or the pinned
/// [`MergeRefineReport::reference_scale`] squared (the preimage's reference
/// scale times the operator amplification factor) when `None`. The regions of
/// a level are disjoint, so their budgets sum to `cutoff · ‖F‖²` per level.
///
/// A region is built by one merged tree per parent sibling group, `J` of them;
/// each truncates with the equal share `B_r / J` as its absolute discarded-tail
/// squared threshold at every local SVD, with `max_bond_dim` as the hard cap
/// applied after the budget, so a level's merged-tree budgets also sum to
/// `cutoff · ‖F‖²`. The region is then dropped as negligible when the squared
/// norm of the sum of its `J` truncated trees is at most `B_r`; a region whose
/// trees each fit `B_r` but whose sum does not is kept. Like
/// [`truncate_adaptive`](crate::truncate_adaptive), the rule is best effort:
/// reusing the whole threshold across bonds bounds no global error.
///
/// One reference for the whole output lets strong output cells set the scale
/// of weak ones, so a weak but nonzero cell can fall below its volume share and
/// be dropped. [`UniformMergeRefineOptions::merge_budget_sites`] splits the
/// output into budget groups instead, each with its own a-priori reference
/// `‖F_g‖` and its own volume total `V_g`:
/// `B_r = cutoff · ‖F_g‖² · V_r / V_g`, the rule
/// [`truncate_adaptive_with_budget_sites`](crate::truncate_adaptive_with_budget_sites)
/// applies to assembled outputs.
///
/// Valid only with [`OperatorApplication::Exact`]; combining it with
/// [`OperatorApplication::Certified`] is rejected with
/// [`PartitionedTreeTNError::InvalidOptions`], because a certified run
/// already carries its own absolute allowance split. Under
/// [`AxisOrder::Sequential`] every per-axis pass applies the same rule to its
/// own merges.
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{
///     MergeBudget, UniformMergeRefineOptions,
/// };
///
/// let options = UniformMergeRefineOptions::<usize>::default();
/// assert_eq!(options.merge_budget, MergeBudget::Norm);
/// assert!(options.merge_budget_sites.is_none());
/// let volume = MergeBudget::Volume {
///     cutoff: 1.0e-12,
///     reference_norm_squared: Some(4.0),
/// };
/// assert!(matches!(volume, MergeBudget::Volume { .. }));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum MergeBudget {
    /// Every merged tree truncates under the `svd_policy` of
    /// [`UniformMergeRefineOptions::truncation`] judged on its own singular
    /// values (today's behavior; the analogue of
    /// [`BudgetAllocation::Norm`](crate::BudgetAllocation::Norm) for assembled
    /// outputs).
    #[default]
    Norm,
    /// Every output region `r` of a level gets the volume-weighted absolute
    /// squared discarded-weight budget
    /// `B_r = cutoff · reference_norm_squared · V_r / V`, split equally over
    /// the merged trees that build it and judged on their sum; when
    /// [`UniformMergeRefineOptions::merge_budget_sites`] is set, each group
    /// uses its own reference with no absolute floor relative to the whole
    /// output (see the no-floor contract bullet on
    /// [`UniformMergeRefineOptions::merge_budget_sites`]).
    Volume {
        /// Finite non-negative dimensionless discarded-weight cutoff
        /// distributed over the output regions of each level by volume share.
        cutoff: f64,
        /// A-priori reference squared norm `‖F‖²` of the total output, finite
        /// and positive; `None` pins
        /// `reference_scale² = (amplification · preimage reference scale)²`,
        /// or one such reference per budget group when
        /// [`UniformMergeRefineOptions::merge_budget_sites`] is set (which
        /// requires `None`).
        reference_norm_squared: Option<f64>,
    },
}

/// Configuration for the fixed-output-layout uniform butterfly schedulers
/// [`schedule_merge_refine_uniform`] and
/// [`schedule_merge_refine_uniform_on_lanes`].
///
/// Composes [`MergeRefineOptions`], [`PartitionedContractionOptions`], and
/// [`TruncationOptions`] directly rather than re-declaring their fields. Each
/// butterfly level deterministically drops one input bit and fixes one output
/// bit per active coordinate axis, so no adaptive rank probing or unsplit
/// baseline is constructed.
///
/// # Defaults and exact vs. truncated mode
///
/// - Under [`OperatorApplication::Exact`], [`TruncationOptions::default()`]
///   (`svd_policy().is_none() && max_bond_dim().is_none()`) keeps exact sums
///   without SVD truncation, so [`MergeRefineReport::error_bound`] stays `0.0`
///   and [`MergeRefineReport::application_error_bound`] is `Some(0.0)`.
/// - Under [`OperatorApplication::Exact`], setting `.with_svd_policy(...)`
///   and/or `.with_max_bond_dim(...)` on `truncation` bounds both Stage 0 leaf
///   operator application and each butterfly merge towards `center` on the
///   lane's explicit session. [`MergeRefineReport::error_bound`] covers the
///   butterfly merges only: it records the accumulated butterfly merge-level
///   truncation error `‖sum − truncated‖_F` (combined in L2 across disjoint
///   output regions within each level and summed across levels by the triangle
///   inequality). Stage 0 leaf application truncation is unmeasured, so
///   [`MergeRefineReport::application_error_bound`] is `None` whenever Stage 0
///   applies at least one leaf under active `truncation`, and `error_bound` can
///   be `0.0` at `output_depth = Some(0)` even when Stage 0 truncates.
///   Under [`OperatorApplication::Certified`], Stage 0 is governed by its
///   certified leaf budget instead of `truncation`, and
///   [`MergeRefineReport::application_error_bound`] (`Some(bound)`) is
///   included in `error_bound` (see below).
/// - `merge_budget` selects how the butterfly merges truncate each merged tree
///   under [`OperatorApplication::Exact`]: [`MergeBudget::Norm`] (the default)
///   applies `truncation`'s `svd_policy` per tree, while [`MergeBudget::Volume`]
///   applies the volume-weighted absolute budget `cutoff · ‖F‖² · V_r / V` per
///   output region, split equally over the merged trees that build it, drops
///   regions whose assembled sum is negligible, and keeps
///   `truncation.max_bond_dim` as the hard cap (see [`MergeBudget`]). The
///   per-level budget total `cutoff · ‖F‖²` is visible in
///   [`MergeRefineLevelReport::allocated_error_squared`].
/// - `contraction.group_sum` (must be [`GroupSum::Exact`](crate::GroupSum::Exact))
///   and `contraction.group_sum_limit_bytes` govern exact sibling summation in
///   each butterfly group. `contraction.contraction` is validated upfront and
///   otherwise unused because Stage 0 uses zip-up application bounded by
///   `truncation` and butterfly merges use `contraction.group_sum` and
///   `truncation`.
/// - `merge_refine.merge_policy` is accepted for API uniformity; only
///   [`MergePolicy::Exact`] is valid and it means no adaptive merge policy
///   here (truncation is controlled by `truncation` or the certified budget).
/// - `merge_refine.application` accepts [`OperatorApplication::Exact`] (with
///   `tolerance: None`; no adaptive application-error budget here, Stage 0
///   truncation is controlled by `truncation`) or
///   [`OperatorApplication::Certified`] (with `tolerance: Some(tolerance)` and
///   `axis_order: AxisOrder::Fused`, on chain-shaped preimages only; rejected
///   with [`PartitionedTreeTNError::InvalidOptions`] under
///   [`AxisOrder::Sequential`]); [`OperatorApplication::Measured`] is rejected
///   as invalid configuration.
///
/// # Allowance split under [`OperatorApplication::Certified`]
///
/// When `merge_refine.application` is
/// [`OperatorApplication::Certified { share, memory_limit }`](OperatorApplication::Certified),
/// `axis_order` must be [`AxisOrder::Fused`] and `tolerance` must be
/// `Some(tolerance)`, setting the pinned global L2 allowance
/// `A = max(atol, rtol * reference_scale)`:
///
/// 1. **Stage 0 (per-leaf certified application):** `share * A` is divided
///    equally across the `N` executed Stage 0 leaves (`leaf_budget <= share * A / N`,
///    rounded down conservatively so the canonical sum of `N` leaf bounds cannot
///    overshoot `share * A`). Each leaf runs independently on its lane with
///    `CertifiedApplyOptions::new(leaf_budget).with_memory_limit(memory_limit)`
///    (ignoring `truncation` in Stage 0). Per-leaf proved bounds are summed in
///    canonical preimage patch order into
///    [`MergeRefineReport::application_error_bound`] as `Some(app_bound)`,
///    independent of lane count or LPT completion order.
/// 2. **Butterfly merges (Levels `1..=output_depth`):** the remaining allowance
///    `M = remaining_budget(A, app_bound) >= (1 - share) * A` (carrying forward
///    any unspent Stage 0 allowance) is split statically before spectator
///    batching begins:
///    - equally in L1 across the `K` active merge levels (`level_budget <= M / K`),
///    - equally in L2 across the `R_t` planned disjoint output regions at level
///      `t` (`region_budget <= level_budget / sqrt(R_t)`),
///    - equally in L1 across the `J_{t,s}` planned `parent_input` sibling groups
///      within each output region of spectator `s`
///      (`job_budget <= region_budget / J_{t,s}`).
///
///    Because every per-leaf and per-job budget is fixed solely from the global
///    allowance, canonical Stage 0 sum, and static schedule geometry (never from
///    lane count or spectator batching), serial and `_on_lanes` runs produce
///    bit-identical tensors and reports. When `truncation` is default, butterfly
///    merges remain exact (`level.error_bound == 0.0`); when `truncation` sets a
///    policy or bond cap (`compute_error_bound` must be `true`), each merge
///    truncation is checked against `job_budget` and falls back to
///    allowance-bounded truncation if `truncation` would exceed `job_budget`.
///    [`MergeRefineReport::error_bound`] reports
///    `app_bound + sum_t levels[t].error_bound <= absolute_tolerance` (where
///    `application_error_bound == Some(app_bound)`).
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::{
///     reconstruction::{
///         CoverageContract, MergeBudget, MergePolicy, OperatorApplication,
///         UniformMergeRefineOptions,
///     },
///     GroupSum, SumEngine, DEFAULT_GROUP_SUM_LIMIT_BYTES,
/// };
///
/// let options = UniformMergeRefineOptions::<usize>::default();
/// assert_eq!(options.merge_refine.output_depth, None);
/// assert_eq!(options.merge_refine.output_split_depth, None);
/// assert_eq!(options.merge_refine.merge_policy, MergePolicy::Exact);
/// assert!(matches!(
///     options.merge_refine.application,
///     OperatorApplication::Exact
/// ));
/// assert_eq!(options.merge_refine.coverage, CoverageContract::Complete);
/// assert_eq!(
///     options.contraction.group_sum,
///     GroupSum::Exact(SumEngine::Binary)
/// );
/// assert_eq!(
///     options.contraction.group_sum_limit_bytes,
///     DEFAULT_GROUP_SUM_LIMIT_BYTES
/// );
/// assert!(options.truncation.svd_policy().is_none());
/// assert!(options.truncation.max_bond_dim().is_none());
/// assert!(options.compute_error_bound);
/// assert_eq!(options.merge_budget, MergeBudget::Norm);
/// assert!(options.output_regions_by_spectator.is_none());
/// assert!(options.tolerance.is_none());
/// assert!(options.max_parallel_merges.is_none());
/// ```
#[derive(Debug, Clone)]
pub struct UniformMergeRefineOptions<V> {
    /// Scheduler geometry, depth, output-region filter, coverage, and work/term
    /// limits. `output_split_depth`, when present, caps how far output axes
    /// split while input siblings continue merging through `output_depth`.
    /// `merge_policy` is accepted for API uniformity (only
    /// [`MergePolicy::Exact`] is valid and means no adaptive merge policy
    /// here); `application` accepts [`OperatorApplication::Exact`] or
    /// [`OperatorApplication::Certified`] (chain preimages only).
    pub merge_refine: MergeRefineOptions<V>,
    /// Group-summation controls (`group_sum` and `group_sum_limit_bytes`).
    /// `group_sum` must be [`GroupSum::Exact`](crate::GroupSum::Exact);
    /// `contraction.contraction` is validated upfront and otherwise unused.
    pub contraction: PartitionedContractionOptions,
    /// SVD truncation applied during Stage 0 leaf operator application (in
    /// [`OperatorApplication::Exact`] mode) and once at `center` after summing
    /// butterfly siblings.
    /// [`TruncationOptions::default()`] means exact application (in `Exact`
    /// mode) and exact butterfly sums (no merge SVD truncation). Under
    /// [`OperatorApplication::Certified`], Stage 0 is governed by the certified
    /// leaf budget instead of `truncation`, while merge truncation respects
    /// each job's share of the remaining merge allowance.
    pub truncation: TruncationOptions,
    /// Whether to compute the local truncation residual `‖before − value‖_F`
    /// after each truncated butterfly merge and accumulate it into
    /// [`MergeRefineReport::error_bound`] (and per-level
    /// [`MergeRefineLevelReport::error_bound`]).
    ///
    /// Defaults to `true`. Setting this to `false` skips cloning the
    /// uncompressed summed `TreeTN` before truncation and skips the
    /// `difference_norm` contraction, reducing transient memory and compute
    /// when callers do not inspect `error_bound` (which then stays `0.0`).
    /// Must remain `true` when both [`OperatorApplication::Certified`] and
    /// merge `truncation` are active so each merge job can enforce its budget.
    pub compute_error_bound: bool,
    /// How the butterfly merges truncate each merged tree under
    /// [`OperatorApplication::Exact`]: the `svd_policy` of `truncation` judged
    /// per tree ([`MergeBudget::Norm`], the default), or the volume-weighted
    /// absolute budget `cutoff · ‖F‖² · V_r / V` per output region, split over
    /// the merged trees that build it ([`MergeBudget::Volume`]); see
    /// [`MergeBudget`]. Stage 0 always keeps `truncation`, and
    /// `truncation.max_bond_dim` stays the hard cap of every budgeted merge.
    /// Dropped negligible regions are counted in
    /// [`MergeRefineReport::dropped_terms`] and charged to
    /// [`MergeRefineReport::error_bound`] only when `compute_error_bound` is
    /// `true`.
    pub merge_budget: MergeBudget,
    /// Budget groups of a [`MergeBudget::Volume`] run, named by spectator
    /// sites; `None` (the default) keeps one reference for the whole output.
    ///
    /// With `Some(sites)`, the preimage patches that share their coordinates
    /// on `sites` form one budget group `g` (for example one component and
    /// time-region cell of a matrix-valued function), and each group pins its own a-priori
    /// reference `‖F_g‖ = amplification · ‖preimage_g‖`, the Euclidean norm of
    /// its measured preimage patch norms times the operator's amplification
    /// factor (the whole-output reference is the same rule over all patches).
    /// A level then gives region `r` of group `g` the budget
    /// `B_r = cutoff · ‖F_g‖² · V_r / V_g`, where `V_g` is the total volume of
    /// the group's planned regions at that level, so each group's region
    /// budgets sum to `cutoff · ‖F_g‖²` per level and
    /// [`MergeRefineLevelReport::allocated_error_squared`] reports their sum.
    ///
    /// - Budget groups are independent of job grouping: every butterfly job of
    ///   every group stays one job of the same schedule, and the lane bundling
    ///   chosen by `item_sites` of
    ///   [`schedule_merge_refine_uniform_on_lanes`] does not change any budget.
    /// - `sites` need not name every projected spectator site: a projected
    ///   spectator site left out (for example the bits of a spatial axis that
    ///   this pass does not transform) varies inside a group, whose volume
    ///   total covers it.
    /// - Output selection (`merge_refine.output_regions` or
    ///   `output_regions_by_spectator`) keeps the a-priori reference of the
    ///   whole group and splits its budget over the planned regions only, as
    ///   the whole-output reference does.
    /// - A group whose preimage is exactly zero gets budget zero; its merges
    ///   keep every nonzero singular value and its zero regions are dropped.
    ///   Groups without a planned region need no budget.
    /// - Each group's reference is its own `amplification · ‖preimage_g‖`;
    ///   there is **no absolute floor** relative to the whole output, so a weak
    ///   but nonzero group keeps its own scale and can keep regions that a
    ///   whole-output reference would drop (in the probe on #1749 a cell at
    ///   `1e-15` relative scale kept 15 of 16 regions, and one at `1e-30` kept
    ///   4). A floor built from the whole output's `‖F‖²` would couple each
    ///   group's truncation to every other cell's scale, breaking the locality
    ///   per-group budgets exist for. Keeping the reference purely group-local
    ///   is what makes the default bit-identical. A caller that knows its noise
    ///   scale zeroes or floors those cells upstream in the preimage. An opt-in
    ///   floor is deliberately not implemented, deferred until a real workload
    ///   shows `1e-15`-level cells spending bond dimension after upstream
    ///   truncation.
    /// - `Some(vec![])` is one group for the whole output, whose reference
    ///   equals the whole-output one up to the order of the norm
    ///   accumulation (bit for bit for a preimage built by
    ///   [`ReconstructionTarget::from_partition`]). One difference remains: a
    ///   preimage of norm zero is rejected under `None` (the pinned reference
    ///   scale is zero), while under `Some(sites)` every group gets budget
    ///   zero and the run drops all of its exactly-zero regions.
    ///
    /// Requires [`MergeBudget::Volume`] with `reference_norm_squared: None`
    /// (a single caller-supplied reference cannot serve every group) and a
    /// preimage with measured patch norms (built by
    /// [`ReconstructionTarget::from_partition`],
    /// [`ReconstructionTarget::from_partition_on_lanes`] or
    /// [`ReconstructionTarget::from_tensor_products`]). Every site must be a
    /// spectator site projected by every preimage patch, as `item_sites` must.
    pub merge_budget_sites: Option<Vec<DynIndex>>,
    /// Optional per-spectator output-region filter.
    ///
    /// When `Some(map)`, each disjoint spectator cell is looked up in `map` by
    /// its exact spectator [`Projector`]. Only output branches overlapping one
    /// of that spectator's [`OutputRegion`] entries are materialized at every
    /// merge level. Spectators absent from `map` or mapped to an empty `Vec`
    /// are pruned completely (including in Stage 0).
    ///
    /// Mutually exclusive with `merge_refine.output_regions`: setting both
    /// returns [`PartitionedTreeTNError::InvalidOptions`]. Every key must
    /// constrain only spectator indices and match one of the realized disjoint
    /// spectator cells of the preimage; unknown or selected-axis keys return
    /// [`PartitionedTreeTNError::InvalidOptions`].
    pub output_regions_by_spectator:
        Option<std::collections::HashMap<Projector, Vec<OutputRegion>>>,
    /// Global L2 error tolerance (`max(atol, rtol * reference_scale)`), used
    /// when `merge_refine.application` is [`OperatorApplication::Certified`].
    ///
    /// Defaults to `None`. Must be `Some(tolerance)` for
    /// [`OperatorApplication::Certified`] and `None` for
    /// [`OperatorApplication::Exact`].
    pub tolerance: Option<ReconstructionTolerance>,
    /// When `true`, each output branch stops splitting an axis as soon as no
    /// overlapping target region in `merge_refine.output_regions` or
    /// `output_regions_by_spectator` fixes a deeper prefix on that axis, while
    /// input-bit merges continue through `merge_refine.output_depth`.
    ///
    /// Defaults to `false` (filter mode: `output_regions` and
    /// `output_regions_by_spectator` prune branches that do not overlap any
    /// requested region, while surviving branches still split uniformly down to
    /// `output_depth` / `output_split_depth`).
    ///
    /// Setting `true` enables static variable-depth (for example dyadic graded)
    /// output tilings in a single deterministic butterfly pass. Requires
    /// `merge_refine.output_regions` or `output_regions_by_spectator` to be set
    /// with pairwise-disjoint target regions, requires
    /// `merge_refine.output_split_depth` to be `None`, and requires
    /// `merge_refine.output_depth` (when `Some`) to be at least the maximum
    /// per-axis depth of any target region. When transforming heterogeneous or
    /// deeper inputs into coarser output regions (`max_input_depth >
    /// max_target_depth`), set `merge_refine.output_depth` to at least
    /// `max_input_depth` (or `None`) so input-bit merges finish and
    /// `into_partition()` sees a single merged term per output region.
    pub stop_at_output_regions: bool,
    /// Multi-axis execution order for uniform patched transforms.
    ///
    /// Defaults to [`AxisOrder::Fused`]. Supported by the two patched-Fourier
    /// front ends (`patched_fourier_transform_uniform` and
    /// `patched_fourier_transform_uniform_on_lanes`) with
    /// [`OperatorApplication::Exact`] only; combining [`AxisOrder::Sequential`]
    /// with [`OperatorApplication::Certified`] is rejected with
    /// [`PartitionedTreeTNError::InvalidOptions`]. The lower-level
    /// [`schedule_merge_refine_uniform`] and
    /// [`schedule_merge_refine_uniform_on_lanes`] entry points execute a single
    /// supplied operator and reject [`AxisOrder::Sequential`] with
    /// [`PartitionedTreeTNError::InvalidOptions`].
    pub axis_order: AxisOrder,
    /// Maximum simultaneous butterfly-level jobs on scheduler lanes, default
    /// `None` (all supplied lanes, today's behavior).
    ///
    /// The bound covers every lane fan-out after Stage 0: the butterfly merge
    /// jobs of each level, and under [`MergeBudget::Volume`] the drop judge's
    /// term-norm, pairwise inner-product and exact-sum fallback jobs. Set a
    /// smaller nonzero value to fit concurrent merge workspaces into the
    /// caller's memory budget; a value at or above the lane count changes
    /// nothing. Stage 0 leaf applications are bounded separately by
    /// [`MergeRefineOptions::max_parallel_leaf_applications`], because a leaf
    /// application and a merge have different memory profiles, so the two
    /// caps compose: neither bounds the other's jobs.
    ///
    /// The cap also sizes the spectator batches the butterfly streams through:
    /// a batch packs enough spectator groups to keep `min(cap, lane count)`
    /// jobs busy rather than every lane, so a smaller cap also keeps fewer
    /// intermediate trees resident at once.
    ///
    /// The cap changes only how many jobs run at once, never which jobs run or
    /// in which order their results combine, so results are bit-for-bit
    /// identical for every value. The serial entries
    /// ([`schedule_merge_refine_uniform`] and the patched-Fourier front end
    /// without lanes) run one job at a time and ignore it. Under
    /// [`AxisOrder::Sequential`] every per-axis pass applies the same bound.
    pub max_parallel_merges: Option<NonZeroUsize>,
}

impl<V> Default for UniformMergeRefineOptions<V> {
    fn default() -> Self {
        Self {
            merge_refine: MergeRefineOptions::default(),
            contraction: PartitionedContractionOptions::default(),
            truncation: TruncationOptions::default(),
            compute_error_bound: true,
            merge_budget: MergeBudget::Norm,
            merge_budget_sites: None,
            output_regions_by_spectator: None,
            stop_at_output_regions: false,
            tolerance: None,
            axis_order: AxisOrder::Fused,
            max_parallel_merges: None,
        }
    }
}

impl<V> UniformMergeRefineOptions<V> {
    fn is_truncating(&self) -> bool {
        self.truncation.svd_policy().is_some() || self.truncation.max_bond_dim().is_some()
    }

    /// Validate uniform-schedule options that depend only on `self` and the
    /// per-axis bit lengths `axis_lengths`.
    ///
    /// Checks `merge_refine.merge_policy`, `merge_refine.application` /
    /// `tolerance` / `compute_error_bound`, `merge_budget` and whether
    /// `merge_budget_sites` may be set with it, `contraction`, `truncation`,
    /// `merge_refine.output_depth`, and `merge_refine.output_regions`
    /// (including mutual exclusion with `output_regions_by_spectator`). Does
    /// not inspect `axis_order`, the sites of `merge_budget_sites`, or any
    /// preimage/spectator geometry.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when `axis_lengths`
    /// is empty or any uniform-schedule option is invalid for `axis_lengths`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_partitionedtreetn::reconstruction::UniformMergeRefineOptions;
    ///
    /// let mut options = UniformMergeRefineOptions::<usize>::default();
    /// options.merge_refine.output_depth = Some(3);
    /// assert!(options.validate_for_axes(&[3, 2]).is_ok());
    /// assert!(options.validate_for_axes(&[2, 2]).is_err());
    /// ```
    pub fn validate_for_axes(&self, axis_lengths: &[usize]) -> Result<()> {
        let _ = validate_uniform_knobs(self)?;
        validate_uniform_depth_and_regions(self, axis_lengths)
    }
}

/// Resolved output-region filter for a uniform butterfly run.
enum OutputFilter {
    All,
    Uniform(Vec<InputKey>),
    BySpectator(Vec<Vec<InputKey>>),
}

impl OutputFilter {
    fn wanted_for(&self, spectator: usize) -> Option<&[InputKey]> {
        match self {
            Self::All => None,
            Self::Uniform(wanted) => Some(wanted.as_slice()),
            Self::BySpectator(by_spectator) => Some(by_spectator[spectator].as_slice()),
        }
    }

    fn spectator_is_wanted(&self, spectator: usize) -> bool {
        match self {
            Self::All | Self::Uniform(_) => true,
            Self::BySpectator(by_spectator) => !by_spectator[spectator].is_empty(),
        }
    }

    fn max_target_depth(&self) -> usize {
        match self {
            Self::All => 0,
            Self::Uniform(wanted) => wanted
                .iter()
                .flat_map(|key| key.iter().map(|&(depth, _)| depth))
                .max()
                .unwrap_or(0),
            Self::BySpectator(by_spectator) => by_spectator
                .iter()
                .flat_map(|wanted| wanted.iter())
                .flat_map(|key| key.iter().map(|&(depth, _)| depth))
                .max()
                .unwrap_or(0),
        }
    }
}

/// Level-count and per-level output depth cap for the butterfly loop.
///
/// In uniform mode (`stop_at_output_regions == false`) or when input and
/// target output depths match, each level advances both input merges and
/// output splits by one bit (`output_cap(level) = level`).
///
/// When `stop_at_output_regions == true` and input/output depths differ:
/// - **Deep-to-shallow (`effective_input_depth > max_target_output_depth`):**
///   runs `pre_merge_levels = effective_input_depth - max_target_output_depth`
///   levels with `output_cap == 0` so excess deep input bits merge at root
///   output depth `0` before refining the output regions.
/// - **Shallow-to-deep (`effective_input_depth < max_target_output_depth`):**
///   runs `total_levels = effective_input_depth.max(1)` levels with a
///   proportional multi-bit cap `ceil(level * max_target_output_depth /
///   effective_input_depth)` (or `max_target_output_depth` when
///   `effective_input_depth == 0`), reaching target output regions on the
///   final merge level without post-merge slicing levels.
#[derive(Clone, Copy, Debug)]
struct LevelSchedule {
    total_levels: usize,
    pre_merge_levels: usize,
    effective_input_depth: usize,
    max_target_output_depth: usize,
    asymmetric_stop_at: bool,
}

impl LevelSchedule {
    fn new(
        output_depth: usize,
        stop_at_output_regions: bool,
        max_input_depth: usize,
        max_target_output_depth: usize,
    ) -> Self {
        let effective_input_depth = max_input_depth.min(output_depth);
        if !stop_at_output_regions || output_depth == 0 {
            return Self {
                total_levels: output_depth,
                pre_merge_levels: 0,
                effective_input_depth,
                max_target_output_depth,
                asymmetric_stop_at: false,
            };
        }
        if effective_input_depth == max_target_output_depth {
            return Self {
                total_levels: effective_input_depth.max(1).min(output_depth),
                pre_merge_levels: 0,
                effective_input_depth,
                max_target_output_depth,
                asymmetric_stop_at: false,
            };
        }
        if effective_input_depth > max_target_output_depth {
            Self {
                total_levels: effective_input_depth,
                pre_merge_levels: effective_input_depth - max_target_output_depth,
                effective_input_depth,
                max_target_output_depth,
                asymmetric_stop_at: true,
            }
        } else {
            Self {
                total_levels: effective_input_depth.max(1).min(output_depth),
                pre_merge_levels: 0,
                effective_input_depth,
                max_target_output_depth,
                asymmetric_stop_at: true,
            }
        }
    }

    /// 1-based level index at which output refinement begins (or the final
    /// level when `max_target_output_depth == 0`).
    fn first_refine_level(&self) -> usize {
        (self.pre_merge_levels + 1).min(self.total_levels)
    }

    /// Output prefix depth cap for 1-based `level_index` (`1..=self.total_levels`).
    fn output_cap(&self, level_index: usize) -> usize {
        if !self.asymmetric_stop_at {
            return level_index;
        }
        if self.pre_merge_levels > 0 {
            level_index.saturating_sub(self.pre_merge_levels)
        } else if self.effective_input_depth == 0 {
            self.max_target_output_depth
        } else {
            level_index
                .saturating_mul(self.max_target_output_depth)
                .div_ceil(self.effective_input_depth)
                .min(self.max_target_output_depth)
        }
    }
}

/// Expand `region` into its child output keys at `level_index`.
///
/// Returns `(children, did_refine, pruned_children)` where `did_refine` is
/// `true` when `region` split along at least one axis and `pruned_children` is
/// the exact count of discarded child branches (for refinement accounting).
///
/// In filter mode (`stop_at_output_regions == false`), every axis with an
/// available output bit at `level_index` (and within `output_split_depth`, when
/// set) splits uniformly via [`ScheduleGeometry::child_keys`].
///
/// When `stop_at_output_regions` is `true`, each intermediate key is split one
/// axis at a time along eligible axes (`level_index <= axis.outputs.len()` and
/// `key.prefix[axis].0 < level_index`) where **every** overlapping target
/// region in `wanted` fixes a strictly deeper prefix (`target[axis].0 >
/// key.prefix[axis].0`). This prevents over-splitting non-Cartesian
/// pairwise-disjoint multi-axis tilings; if overlapping targets form a
/// non-guillotine cycle that cannot be bisected cleanly on any eligible axis,
/// returns [`PartitionedTreeTNError::InvalidOptions`].
fn branch_child_keys(
    geometry: &ScheduleGeometry,
    region: &OutputKey,
    output_cap: usize,
    output_split_depth: Option<usize>,
    wanted: Option<&[InputKey]>,
    stop_at_output_regions: bool,
) -> Result<(Vec<OutputKey>, bool, usize)> {
    if stop_at_output_regions && output_cap == 0 {
        let Some(targets) = wanted else {
            return Ok((Vec::new(), false, 0));
        };
        if !targets
            .iter()
            .any(|target| super::prefixes_overlap(&region.prefix, target))
        {
            return Ok((Vec::new(), false, 0));
        }
        return Ok((vec![region.clone()], false, 0));
    }
    let eligible_axes: Vec<usize> = geometry
        .axes
        .iter()
        .enumerate()
        .filter(|(axis_index, axis)| {
            let cur_depth = region.prefix[*axis_index].0;
            if stop_at_output_regions {
                cur_depth < axis.outputs.len().min(output_cap)
                    && output_split_depth.is_none_or(|cap| cur_depth < cap)
            } else {
                output_cap <= axis.outputs.len()
                    && output_split_depth.is_none_or(|cap| output_cap <= cap)
                    && cur_depth < output_cap
            }
        })
        .map(|(axis_index, _)| axis_index)
        .collect();
    if !stop_at_output_regions {
        let children = geometry.child_keys(
            region,
            &eligible_axes,
            wanted,
            (usize::MAX, "max_work_items"),
        )?;
        let did_refine = !eligible_axes.is_empty();
        // INVARIANT: ScheduleGeometry::new accepts fewer than usize::BITS
        // selected bits, and child_keys only filters that split's binary grid.
        let pruned = if did_refine {
            (1usize << eligible_axes.len()) - children.len()
        } else {
            0
        };
        return Ok((children, did_refine, pruned));
    }
    let Some(targets) = wanted else {
        return Ok((Vec::new(), false, 0));
    };
    if !targets
        .iter()
        .any(|target| super::prefixes_overlap(&region.prefix, target))
    {
        return Ok((Vec::new(), false, 0));
    }

    let mut pending = vec![region.clone()];
    let mut finished = Vec::new();
    let mut did_refine = false;
    let mut pruned = 0usize;
    while let Some(current) = pending.pop() {
        let overlapping: Vec<&InputKey> = targets
            .iter()
            .filter(|target| super::prefixes_overlap(&current.prefix, target))
            .collect();
        if overlapping.is_empty() {
            continue;
        }
        let mut clean_axis = None;
        let mut any_needs_split = false;
        for &axis_index in &eligible_axes {
            let cur_depth = current.prefix[axis_index].0;
            if cur_depth >= output_cap {
                continue;
            }
            let all_deeper = overlapping.iter().all(|t| t[axis_index].0 > cur_depth);
            let some_deeper = overlapping.iter().any(|t| t[axis_index].0 > cur_depth);
            if some_deeper {
                any_needs_split = true;
            }
            if all_deeper {
                clean_axis = Some(axis_index);
                break;
            }
        }
        if let Some(axis_index) = clean_axis {
            let children = geometry.child_keys(
                &current,
                &[axis_index],
                wanted,
                (usize::MAX, "max_work_items"),
            )?;
            did_refine = true;
            pruned = checked_add(pruned, 2usize.saturating_sub(children.len()))?;
            // Push in reverse so `pop()` visits children in canonical order.
            for child in children.into_iter().rev() {
                pending.push(child);
            }
        } else if any_needs_split {
            let can_bisect_at_deeper_level =
                geometry.axes.iter().enumerate().any(|(axis_index, axis)| {
                    let cur_depth = current.prefix[axis_index].0;
                    cur_depth < axis.outputs.len()
                        && overlapping.iter().all(|t| t[axis_index].0 > cur_depth)
                });
            if can_bisect_at_deeper_level {
                finished.push(current);
            } else {
                return Err(invalid(
                    "stop_at_output_regions target OutputRegions cannot be bisected cleanly without over-splitting; provide a guillotine tiling or use AxisOrder::Sequential",
                ));
            }
        } else {
            finished.push(current);
        }
    }
    Ok((finished, did_refine, pruned))
}

/// Estimate the number of live butterfly work items at each level
/// `1..=output_depth` for a single spectator group under `filter`.
fn estimate_spectator_level_work<'a>(
    geometry: &ScheduleGeometry,
    level_schedule: LevelSchedule,
    output_split_depth: Option<usize>,
    stop_at_output_regions: bool,
    filter: &OutputFilter,
    spectator: usize,
    stage0_input_keys: impl IntoIterator<Item = &'a InputKey>,
) -> Vec<usize> {
    let mut per_level = Vec::with_capacity(level_schedule.total_levels);
    let wanted = filter.wanted_for(spectator);
    let mut keys = vec![geometry.root_output(spectator)];
    let mut input_keys: BTreeSet<InputKey> = stage0_input_keys.into_iter().cloned().collect();
    for level_index in 1..=level_schedule.total_levels {
        let output_cap = level_schedule.output_cap(level_index);
        let mut next_keys = Vec::new();
        for key in &keys {
            if let Ok((children, _, _)) = branch_child_keys(
                geometry,
                key,
                output_cap,
                output_split_depth,
                wanted,
                stop_at_output_regions,
            ) {
                next_keys.extend(children);
            }
        }
        input_keys = input_keys
            .iter()
            .map(ScheduleGeometry::input_parent)
            .collect();
        per_level.push(next_keys.len().saturating_mul(input_keys.len()));
        keys = next_keys;
    }
    per_level
}

/// Estimated work items per lane a spectator batch packs before sealing it.
///
/// "Lane" here means one unit of the lane budget from
/// [`spectator_batch_lane_budget`]: the butterfly jobs that can run at once.
///
/// The previous rule sealed a batch as soon as every level reached *one* job
/// per lane, capped at `2 * lane_budget` items per level. With one job per lane
/// LPT cannot hide duration variance and a single straggler sets the barrier
/// time at every level of every batch (#1794). Two is the smallest target that
/// gives LPT a second job to overlap the straggler with. The ceiling below
/// bounds a batch's accumulated estimated butterfly jobs per level.
const SPECTATOR_BATCH_ITEMS_PER_LANE: usize = 2;

/// Ceiling on a batch's accumulated estimated work per level, as a multiple of
/// the lane budget, so a batch stops growing once one level is saturated and
/// further spectators only enlarge that level's transient tree set. It bounds
/// estimated butterfly jobs, not bytes, and does not count the Gram pair jobs or
/// the retained Stage 0 and output trees.
const SPECTATOR_BATCH_CEILING_PER_LANE: usize = 4;

/// Return how many contiguous spectators from the front of `work_per_spectator`
/// to pack into the next batch (always at least 1 when non-empty).
///
/// Invariant: the first spectator is always admitted, packing continues while
/// some level's accumulated work is still below
/// `SPECTATOR_BATCH_ITEMS_PER_LANE * lane_budget.max(1)`, and packing stops
/// before adding a spectator that would push any level above
/// `SPECTATOR_BATCH_CEILING_PER_LANE * lane_budget.max(1)` (a single spectator
/// may already exceed that ceiling on its own).
fn next_spectator_batch_len(work_per_spectator: &[Vec<usize>], lane_budget: usize) -> usize {
    if work_per_spectator.is_empty() {
        return 0;
    }
    let budget = lane_budget.max(1);
    let target = budget.saturating_mul(SPECTATOR_BATCH_ITEMS_PER_LANE);
    let cap = budget.saturating_mul(SPECTATOR_BATCH_CEILING_PER_LANE);
    let mut count = 1usize;
    let mut batch_levels = work_per_spectator[0].clone();
    while count < work_per_spectator.len() && batch_levels.iter().any(|&w| w < target) {
        let next_levels = &work_per_spectator[count];
        if !batch_levels
            .iter()
            .zip(next_levels)
            .all(|(&a, &b)| a.saturating_add(b) <= cap)
        {
            break;
        }
        for (acc, &next) in batch_levels.iter_mut().zip(next_levels) {
            *acc = acc.saturating_add(next);
        }
        count += 1;
    }
    count
}

/// Lane budget that spectator batches are sized for: the butterfly jobs that
/// can run at once, `min(max_parallel_merges, lane_count)`, and at least 1.
///
/// Sizing a batch for more jobs than can run at once would only keep more
/// intermediate trees resident. `None`, or a cap at or above the lane count,
/// gives the lane count.
fn spectator_batch_lane_budget(
    lane_count: usize,
    max_parallel_merges: Option<NonZeroUsize>,
) -> usize {
    max_parallel_merges
        .map_or(lane_count, |cap| cap.get().min(lane_count))
        .max(1)
}

/// Whether level `slot` (0-based) passes multi-term intermediate regions
/// through unjudged under `stop_at_output_regions`.
///
/// The probe gate computes this once per level and passes the result to
/// `drop_negligible_regions_on_lanes`. A region is either passed through
/// untouched or judged; on a skipped level only its multi-term regions skip the
/// probe, so a judged single-term region still gets its norm from the Stage-1
/// fan-out. A probe on a pass-through tree would canonicalize it and fail on a
/// value the pass-through has to hand on intact (#1794).
fn skips_multiterm_intermediate(
    stop_at_output_regions: bool,
    slot: usize,
    output_depth: usize,
) -> bool {
    stop_at_output_regions && slot + 1 < output_depth
}

/// Validated Stage 0 operator-application mode for a uniform butterfly run.
#[derive(Debug, Clone, Copy)]
enum UniformApplication {
    Exact,
    Certified {
        share: f64,
        memory_limit: usize,
        tolerance: ReconstructionTolerance,
    },
}

/// Prepared Stage 0 execution mode shared by all Stage 0 lane jobs.
#[derive(Debug, Clone, Copy)]
enum Stage0Mode<'a> {
    Exact(&'a TruncationOptions),
    Certified(CertifiedApplyOptions),
}

/// Return true when `network` is a single chain (at most one connected path,
/// every node having degree at most 2).
fn is_chain_network<V>(network: &SiteIndexNetwork<V, DynIndex>) -> bool
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let nodes = network.node_names();
    let node_count = nodes.len();
    if node_count <= 1 {
        return true;
    }
    if network.edges().count() != node_count - 1 {
        return false;
    }
    let mut first_endpoint: Option<&V> = None;
    let mut endpoints = 0usize;
    for &node in &nodes {
        let degree = network.neighbors(node).count();
        if degree == 0 || degree > 2 {
            return false;
        }
        if degree == 1 {
            endpoints += 1;
            if first_endpoint.is_none() {
                first_endpoint = Some(node);
            }
        }
    }
    if endpoints != 2 {
        return false;
    }
    let Some(start) = first_endpoint else {
        return false;
    };
    let mut visited = 1usize;
    let mut prev: Option<V> = None;
    let mut current = start.clone();
    while visited < node_count {
        let Some(next) = network
            .neighbors(&current)
            .find(|neighbor| prev.as_ref() != Some(neighbor))
        else {
            return false;
        };
        prev = Some(current);
        current = next;
        visited += 1;
    }
    true
}

/// Equal per-item L1 budget rounded down so the canonical left-to-right sum of
/// `count` items each bounded by the returned share never exceeds `budget`.
fn equal_l1_share(budget: f64, count: usize) -> f64 {
    if !budget.is_finite() || budget <= 0.0 || count == 0 {
        return 0.0;
    }
    if count == 1 {
        return budget;
    }
    let mut share = scale_down_budget(budget, count as f64);
    while share > 0.0 {
        let mut sum = 0.0_f64;
        for _ in 0..count {
            sum += share;
        }
        if sum <= budget {
            break;
        }
        let next = f64::from_bits(share.to_bits() - 1);
        if sum.is_finite() {
            let ratio = sum / budget;
            if ratio.is_finite() && ratio > 1.0 {
                let scaled = scale_down_budget(share, ratio);
                if scaled > 0.0 {
                    share = next.min(scaled);
                    continue;
                }
            }
        }
        share = next;
    }
    share
}

/// Equal per-region L2 budget rounded down so folding `hypot` over `count`
/// disjoint regions each bounded by the returned share never exceeds `budget`.
fn equal_l2_share(budget: f64, count: usize) -> f64 {
    if !budget.is_finite() || budget <= 0.0 || count == 0 {
        return 0.0;
    }
    if count == 1 {
        return budget;
    }
    let mut share = scale_down_budget(budget, (count as f64).sqrt());
    while share > 0.0 {
        let mut acc = 0.0_f64;
        for _ in 0..count {
            acc = acc.hypot(share);
        }
        if acc <= budget {
            break;
        }
        let next = f64::from_bits(share.to_bits() - 1);
        if acc.is_finite() {
            let ratio = acc / budget;
            if ratio.is_finite() && ratio > 1.0 {
                let scaled = scale_down_budget(share, ratio);
                if scaled > 0.0 {
                    share = next.min(scaled);
                    continue;
                }
            }
        }
        share = next;
    }
    share
}

/// Merge-truncation error-budget mode for one butterfly job.
///
/// Separates unbudgeted [`OperatorApplication::Exact`] runs from budgeted
/// [`OperatorApplication::Certified`] runs at the type level so a certified
/// butterfly job can never bypass the budget check via a missing (`None`)
/// allowance.
#[derive(Debug, Clone, Copy)]
enum MergeBudgetMode {
    /// `OperatorApplication::Exact`: apply `options.truncation` directly and
    /// measure the residual when `options.compute_error_bound` is `true`.
    Exact,
    /// `OperatorApplication::Certified`: every executed job carries a
    /// non-negative budget guaranteed by [`MergeAllowancePlan`]; any truncation
    /// whose measured residual exceeds `budget` falls back to
    /// [`MergeExecution::truncate_toward_allowance`].
    Certified { budget: f64 },
    /// `OperatorApplication::Exact` with
    /// [`MergeBudget::Volume`](super::MergeBudget::Volume): every executed job
    /// carries its share `budget_squared = B_r / J` of its region's
    /// volume-weighted absolute squared discarded-weight budget, and truncates
    /// with it as the absolute discarded-tail squared threshold at every local
    /// SVD, under `options.truncation.max_bond_dim` as the hard cap. The drop
    /// of a negligible region is decided after assembly, on the region sum.
    Volume { budget_squared: f64 },
}

/// Static, lane-independent merge-allowance split across levels, disjoint
/// output regions, and per-region sibling groups.
struct MergeAllowancePlan {
    merge_allowance: f64,
    level_allocations: Vec<f64>,
    region_allocations: Vec<f64>,
    planned_spectators: BTreeSet<usize>,
    planned_regions: Vec<BTreeSet<OutputKey>>,
    planned_parent_inputs: FxHashMap<usize, Vec<BTreeSet<InputKey>>>,
    planned_job_counts: Vec<usize>,
}

impl MergeAllowancePlan {
    fn job_allowance(
        &self,
        slot: usize,
        child_key: &OutputKey,
        parent_input: &InputKey,
    ) -> Result<f64> {
        let Some(planned_regions) = self.planned_regions.get(slot) else {
            return Err(invalid(
                "executed butterfly merge level exceeds the certified merge allowance plan",
            ));
        };
        if !planned_regions.contains(child_key) {
            return Err(invalid(
                "executed butterfly output region was not planned in the certified merge allowance",
            ));
        }
        let Some(parents) = self
            .planned_parent_inputs
            .get(&child_key.spectator)
            .and_then(|per_slot| per_slot.get(slot))
        else {
            return Err(invalid(
                "executed butterfly spectator was not planned in the certified merge allowance",
            ));
        };
        if !parents.contains(parent_input) {
            return Err(invalid(
                "executed butterfly sibling group was not planned in the certified merge allowance",
            ));
        }
        let region_budget = self.region_allocations.get(slot).copied().ok_or_else(|| {
            invalid("missing certified merge region allowance for executed level")
        })?;
        Ok(equal_l1_share(region_budget, parents.len()))
    }
}

/// Runtime correspondence verifier ensuring that executed spectator batches,
/// butterfly jobs, and summed output regions match [`MergeAllowancePlan`]
/// without dropping, duplicating, or exceeding any planned unit.
struct MergePlanVerifier<'a> {
    plan: &'a MergeAllowancePlan,
    visited_spectators: BTreeSet<usize>,
    executed_jobs: Vec<BTreeSet<(OutputKey, InputKey)>>,
    executed_regions: Vec<BTreeSet<OutputKey>>,
    summed_regions: Vec<BTreeSet<OutputKey>>,
    first_empty_projection_slot: Option<usize>,
}

impl<'a> MergePlanVerifier<'a> {
    fn new(plan: &'a MergeAllowancePlan) -> Self {
        let depth = plan.planned_regions.len();
        Self {
            plan,
            visited_spectators: BTreeSet::new(),
            executed_jobs: vec![BTreeSet::new(); depth],
            executed_regions: vec![BTreeSet::new(); depth],
            summed_regions: vec![BTreeSet::new(); depth],
            first_empty_projection_slot: None,
        }
    }

    fn record_spectator_batch(
        &mut self,
        spectators: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        for spectator in spectators {
            if !self.plan.planned_spectators.contains(&spectator) {
                return Err(invalid(
                    "spectator batch contained an unplanned spectator under certified merge allowance",
                ));
            }
            if !self.visited_spectators.insert(spectator) {
                return Err(invalid(
                    "spectator batch processed a planned spectator more than once under certified merge allowance",
                ));
            }
        }
        Ok(())
    }

    fn prepare_level_budgets<V>(
        &mut self,
        slot: usize,
        jobs: &[ButterflyJob<V>],
    ) -> Result<Vec<f64>>
    where
        V: Clone + Hash + Eq + Send + Sync + Debug,
    {
        let mut budgets = Vec::with_capacity(jobs.len());
        for job in jobs {
            let budget = self
                .plan
                .job_allowance(slot, &job.child_key, &job.parent_input)?;
            self.record_planned_unit(slot, job.child_key.clone(), job.parent_input.clone())?;
            budgets.push(budget);
        }
        Ok(budgets)
    }

    fn record_planned_unit(
        &mut self,
        slot: usize,
        child_key: OutputKey,
        parent_input: InputKey,
    ) -> Result<()> {
        let executed_slot = self.executed_jobs.get_mut(slot).ok_or_else(|| {
            invalid("executed butterfly merge level exceeds the certified merge allowance plan")
        })?;
        if !executed_slot.insert((child_key.clone(), parent_input)) {
            return Err(invalid(
                "planned butterfly merge unit was executed more than once",
            ));
        }
        self.executed_regions[slot].insert(child_key);
        Ok(())
    }

    fn record_level_regions(
        &mut self,
        slot: usize,
        batch_regions: &BTreeSet<OutputKey>,
        region_errors: &[(OutputKey, f64)],
        had_empty_projection: bool,
    ) -> Result<()> {
        let Some(planned_regions) = self.plan.planned_regions.get(slot) else {
            return Err(invalid(
                "assembled butterfly merge level exceeds the certified merge allowance plan",
            ));
        };
        let region_budget = self
            .plan
            .region_allocations
            .get(slot)
            .copied()
            .ok_or_else(|| {
                invalid("missing certified merge region allowance for assembled level")
            })?;
        for child_key in batch_regions {
            if !planned_regions.contains(child_key) {
                return Err(invalid(
                    "assembled butterfly output region was not planned in the certified merge allowance",
                ));
            }
            if !self.summed_regions[slot].insert(child_key.clone()) {
                return Err(invalid(
                    "planned butterfly output region was summed more than once across spectator batches",
                ));
            }
        }
        for (child_key, region_err) in region_errors {
            if !planned_regions.contains(child_key) {
                return Err(invalid(
                    "charged butterfly output region was not planned in the certified merge allowance",
                ));
            }
            if *region_err > region_budget {
                return Err(invalid(
                    "assembled butterfly output region error exceeded its planned certified region allowance",
                ));
            }
        }
        if had_empty_projection {
            self.first_empty_projection_slot = Some(
                self.first_empty_projection_slot
                    .map_or(slot, |first| first.min(slot)),
            );
        }
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        if self.visited_spectators != self.plan.planned_spectators {
            return Err(invalid(
                "spectator batching dropped or altered planned spectators under certified merge allowance",
            ));
        }
        for slot in 0..self.plan.planned_regions.len() {
            let executed_count = self.executed_jobs[slot].len();
            let planned_count = self.plan.planned_job_counts[slot];
            if executed_count > planned_count {
                return Err(invalid(
                    "executed butterfly merge jobs exceeded planned certified merge units",
                ));
            }
            if self
                .first_empty_projection_slot
                .is_none_or(|first| slot <= first)
                && executed_count != planned_count
            {
                return Err(invalid(
                    "spectator batching dropped planned butterfly merge units under certified merge allowance",
                ));
            }
            if self.executed_regions[slot].len() > self.plan.planned_regions[slot].len()
                || self.summed_regions[slot].len() > self.plan.planned_regions[slot].len()
            {
                return Err(invalid(
                    "executed or summed butterfly output regions exceeded planned certified regions",
                ));
            }
        }
        Ok(())
    }
}

/// Static, lane-independent record of the planned butterfly regions, sibling
/// groups, and job counts of every level, walked from `geometry`, `filter`, and
/// the Stage 0 level map before any tensor operation.
struct PlannedRegionWalk {
    planned_spectators: BTreeSet<usize>,
    planned_regions: Vec<BTreeSet<OutputKey>>,
    planned_job_counts: Vec<usize>,
    planned_parent_inputs: FxHashMap<usize, Vec<BTreeSet<InputKey>>>,
}

/// Walk every planned child output region, per-region sibling group, and job
/// count of the schedule purely from `geometry`, `filter`, and the Stage 0
/// level map, independent of lane count and spectator batching.
fn walk_planned_regions<V>(
    geometry: &ScheduleGeometry,
    level_schedule: LevelSchedule,
    output_split_depth: Option<usize>,
    stop_at_output_regions: bool,
    filter: &OutputFilter,
    stage0_level: &BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
) -> Result<PlannedRegionWalk>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let total_levels = level_schedule.total_levels;
    let mut planned_spectators = BTreeSet::new();
    let mut planned_regions = vec![BTreeSet::new(); total_levels];
    let mut planned_job_counts = vec![0usize; total_levels];
    let mut planned_parent_inputs: FxHashMap<usize, Vec<BTreeSet<InputKey>>> =
        FxHashMap::with_capacity_and_hasher(stage0_level.len(), Default::default());

    for (root_key, items) in stage0_level {
        let spectator = root_key.spectator;
        planned_spectators.insert(spectator);
        let wanted = filter.wanted_for(spectator);
        let mut keys = vec![root_key.clone()];
        let mut input_keys: BTreeSet<InputKey> = items.keys().cloned().collect();
        let mut per_slot_parents = Vec::with_capacity(total_levels);
        for slot in 0..total_levels {
            let output_cap = level_schedule.output_cap(slot + 1);
            let mut next_keys = Vec::new();
            for key in &keys {
                let (children, _, _) = branch_child_keys(
                    geometry,
                    key,
                    output_cap,
                    output_split_depth,
                    wanted,
                    stop_at_output_regions,
                )?;
                next_keys.extend(children);
            }
            let parent_inputs: BTreeSet<InputKey> = input_keys
                .iter()
                .map(ScheduleGeometry::input_parent)
                .collect();
            if !next_keys.is_empty() && !parent_inputs.is_empty() {
                for child_key in &next_keys {
                    planned_regions[slot].insert(child_key.clone());
                }
                let added_jobs = next_keys
                    .len()
                    .checked_mul(parent_inputs.len())
                    .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
                planned_job_counts[slot] = checked_add(planned_job_counts[slot], added_jobs)?;
            }
            per_slot_parents.push(parent_inputs.clone());
            keys = next_keys;
            input_keys = parent_inputs;
        }
        planned_parent_inputs.insert(spectator, per_slot_parents);
    }

    Ok(PlannedRegionWalk {
        planned_spectators,
        planned_regions,
        planned_job_counts,
        planned_parent_inputs,
    })
}

/// Plan static per-level (L1), per-output-region (L2), and per-job (L1) merge
/// allowances purely from `geometry`, `filter`, and Stage 0 keys, independent
/// of lane count and spectator batching.
fn plan_merge_allowances<V>(
    geometry: &ScheduleGeometry,
    level_schedule: LevelSchedule,
    output_split_depth: Option<usize>,
    stop_at_output_regions: bool,
    filter: &OutputFilter,
    stage0_level: &BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    merge_allowance: f64,
) -> Result<MergeAllowancePlan>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let walk = walk_planned_regions(
        geometry,
        level_schedule,
        output_split_depth,
        stop_at_output_regions,
        filter,
        stage0_level,
    )?;
    let PlannedRegionWalk {
        planned_spectators,
        planned_regions,
        planned_job_counts,
        planned_parent_inputs,
    } = walk;

    let active_levels = planned_regions.iter().filter(|r| !r.is_empty()).count();
    let mut level_allocations = Vec::with_capacity(level_schedule.total_levels);
    let mut region_allocations = Vec::with_capacity(level_schedule.total_levels);
    for regions in &planned_regions {
        let region_count = regions.len();
        if region_count > 0 {
            let level_budget = equal_l1_share(merge_allowance, active_levels);
            let region_budget = equal_l2_share(level_budget, region_count);
            level_allocations.push(level_budget);
            region_allocations.push(region_budget);
        } else {
            level_allocations.push(0.0);
            region_allocations.push(0.0);
        }
    }

    Ok(MergeAllowancePlan {
        merge_allowance,
        level_allocations,
        region_allocations,
        planned_spectators,
        planned_regions,
        planned_parent_inputs,
        planned_job_counts,
    })
}

/// Static, lane-independent volume-weighted merge budget plan for
/// [`MergeBudget::Volume`] runs.
///
/// Every spectator cell belongs to one budget group `g` with its own budget
/// `cutoff · ‖F_g‖²` per level ([`VolumeBudgetGroups`]); without
/// [`UniformMergeRefineOptions::merge_budget_sites`] the whole output is one
/// group. Each planned output region `r` in spectator cell `s` of group `g` is
/// weighted by `V_r = vol_s · 2^(-Σ_a depth_{r,a})`, so variable-depth tilings
/// (such as dyadic graded partitions under
/// [`UniformMergeRefineOptions::stop_at_output_regions`]) assign every region
/// its exact volume share `V_r / V_g = V_r / Σ_{r' ∈ g} V_{r'}`. The regions
/// at a level are disjoint, so the region budgets
/// `B_r = cutoff · ‖F_g‖² · V_r / V_g` of a group sum to its level total
/// `cutoff · ‖F_g‖²`. Region `r` is built by one job per planned parent
/// sibling group, and each of its `J` jobs gets the equal share `B_r / J`, the
/// split the certified allowance uses, so the job budgets of a group's level
/// also sum to `cutoff · ‖F_g‖²`.
struct MergeVolumePlan {
    /// Per level, the total budget its regions share: the sum of
    /// `cutoff · ‖F_g‖²` over the budget groups with a planned region there.
    level_budgets_squared: Vec<f64>,
    /// Per level, the region budget `B_r` of each planned output region `r`,
    /// weighted by `vol_spectator(r) · 2^(-Σ_a depth_{r,a})` so variable-depth
    /// tilings assign each region its exact volume share; empty when the level
    /// plans no region.
    region_budgets_squared: Vec<BTreeMap<OutputKey, f64>>,
    planned_regions: Vec<BTreeSet<OutputKey>>,
    /// Per spectator cell and level, the planned parent sibling groups whose
    /// jobs build each child region.
    planned_parent_inputs: FxHashMap<usize, Vec<BTreeSet<InputKey>>>,
}

impl MergeVolumePlan {
    /// The absolute squared discarded-weight budget `B_r` of the assembled
    /// output region `child_key` at level `slot`, against which the region's
    /// summed jobs are judged negligible.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when the level or
    /// child region was not planned, which cannot happen when the run and the
    /// plan walk the same geometry and filter.
    fn region_budget_squared(&self, slot: usize, child_key: &OutputKey) -> Result<f64> {
        let Some(planned) = self.planned_regions.get(slot) else {
            return Err(invalid(
                "executed butterfly merge level exceeds the volume merge budget plan",
            ));
        };
        if !planned.contains(child_key) {
            return Err(invalid(
                "executed butterfly output region was not planned in the volume merge budget",
            ));
        }
        self.region_budgets_squared[slot]
            .get(child_key)
            .copied()
            .ok_or_else(|| {
                invalid("executed butterfly region was not planned in the volume merge budget")
            })
    }

    /// The truncation budget `B_r / J` of the job that builds region
    /// `child_key` at level `slot` from parent sibling group `parent_input`,
    /// where `J` is the number of planned parent sibling groups of the region.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when the level, child
    /// region, or parent sibling group was not planned.
    fn job_budget_squared(
        &self,
        slot: usize,
        child_key: &OutputKey,
        parent_input: &InputKey,
    ) -> Result<f64> {
        let region_budget = self.region_budget_squared(slot, child_key)?;
        let Some(parents) = self
            .planned_parent_inputs
            .get(&child_key.spectator)
            .and_then(|per_slot| per_slot.get(slot))
        else {
            return Err(invalid(
                "executed butterfly spectator was not planned in the volume merge budget",
            ));
        };
        if !parents.contains(parent_input) {
            return Err(invalid(
                "executed butterfly sibling group was not planned in the volume merge budget",
            ));
        }
        Ok(equal_l1_share(region_budget, parents.len()))
    }
}

/// Free-spectator volume of spectator cell `cell`, in floating point: the
/// product of the dimensions of `image`'s site indices that are neither
/// selected (an input or output index of any axis) nor fixed by `cell`.
///
/// The count is purely combinatorial, so a cell with more free binary sites
/// than a machine word has bits needs no checked integer product; it fails only
/// when the product leaves the finite `f64` range (beyond about 1023 free binary
/// sites).
fn free_spectator_volume<V>(
    geometry: &ScheduleGeometry,
    cell: &Projector,
    image: &SubDomainTreeTN<V>,
) -> Result<f64>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let selected: FxHashSet<&DynIndex> = geometry
        .axes
        .iter()
        .flat_map(|axis| axis.inputs.iter().chain(axis.outputs.iter()))
        .collect();
    let mut volume = 1.0_f64;
    for index in image.all_indices() {
        if selected.contains(&index) || cell.is_projected_at(&index) {
            continue;
        }
        if index.dim == 0 {
            return Err(invalid(
                "every spectator site index must have a positive dimension; cannot derive the volume share of the volume merge budget",
            ));
        }
        volume = finite(volume * index.dim as f64)?;
    }
    Ok(volume)
}

/// The budget groups of a [`MergeBudget::Volume`] run: the group of every
/// spectator cell of the schedule geometry, and each group's a-priori squared
/// budget per level `cutoff · ‖F_g‖²`.
struct VolumeBudgetGroups {
    /// Budget group of each spectator cell, indexed like
    /// `ScheduleGeometry::spectators`.
    group_of_spectator: Vec<usize>,
    /// `cutoff · ‖F_g‖²` of each budget group `g`.
    budgets_squared: Vec<f64>,
}

impl VolumeBudgetGroups {
    /// One group for the whole output, with the per-level budget
    /// `budget_squared = cutoff · ‖F‖²`.
    fn whole_output(spectator_count: usize, budget_squared: f64) -> Self {
        Self {
            group_of_spectator: vec![0; spectator_count],
            budgets_squared: vec![budget_squared],
        }
    }

    /// One group per distinct coordinate of the preimage patches on the
    /// resolved [`UniformMergeRefineOptions::merge_budget_sites`], each with
    /// its own a-priori reference: the Euclidean norm of the group's preimage
    /// patch norms (accumulated in canonical patch order) times the operator
    /// `amplification`, as the whole-output reference pins
    /// `amplification · preimage.reference_scale()`. A group whose preimage is
    /// zero gets budget zero, so its merges keep every nonzero singular value
    /// and its exactly-zero regions are dropped.
    ///
    /// # Errors
    ///
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when the preimage
    /// carries no measured patch norms or a spectator cell matches no group,
    /// [`PartitionedTreeTNError::InvalidItemSites`] when a patch or spectator
    /// cell leaves a budget site free, and
    /// [`PartitionedTreeTNError::NonFiniteAdaptiveValue`] when a reference or
    /// budget is not finite.
    fn per_budget_site_cell<V>(
        preimage: &ReconstructionTarget<V>,
        geometry: &ScheduleGeometry,
        resolved_budget_sites: &[(V, usize, DynIndex)],
        amplification: f64,
        cutoff: f64,
    ) -> Result<Self>
    where
        V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    {
        let patch_norms = preimage.patch_norms().ok_or_else(|| {
            invalid(
                "merge_budget_sites needs a preimage with measured patch norms; build it with from_partition, from_partition_on_lanes or from_tensor_products",
            )
        })?;
        let mut group_scales: BTreeMap<LogicalKey<V>, f64> = BTreeMap::new();
        for (projector, &norm) in preimage.patch_projectors().zip(patch_norms) {
            let scale = group_scales
                .entry(item_group_key(projector, resolved_budget_sites)?)
                .or_insert(0.0);
            *scale = finite(scale.hypot(norm))?;
        }
        let keys: Vec<LogicalKey<V>> = group_scales.keys().cloned().collect();
        let budgets_squared = group_scales
            .values()
            .map(|&preimage_scale| {
                let scale = finite(amplification * preimage_scale)?;
                finite(cutoff * finite(scale * scale)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let group_of_spectator = geometry
            .spectators
            .iter()
            .map(|cell| {
                let key = item_group_key(cell, resolved_budget_sites)?;
                keys.binary_search(&key).map_err(|_| {
                    invalid(
                        "a spectator cell matches no budget group of merge_budget_sites; pass sites every preimage patch projects",
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            group_of_spectator,
            budgets_squared,
        })
    }
}

/// Plan the per-region and per-job volume-weighted budgets of a
/// [`MergeBudget::Volume`] run from `geometry`, `filter`, the Stage 0 level
/// map, and the budget groups with their a-priori squared budgets,
/// independent of lane count, spectator batching and job grouping.
///
/// A spectator cell's free-spectator volume is measured once from the site
/// indices of any of its Stage 0 images and the cell projector
/// ([`free_spectator_volume`]). No pass over any assembled output happens.
fn plan_merge_volume_budgets<V>(
    geometry: &ScheduleGeometry,
    level_schedule: LevelSchedule,
    output_split_depth: Option<usize>,
    stop_at_output_regions: bool,
    filter: &OutputFilter,
    stage0_level: &BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    groups: &VolumeBudgetGroups,
) -> Result<MergeVolumePlan>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let walk = walk_planned_regions(
        geometry,
        level_schedule,
        output_split_depth,
        stop_at_output_regions,
        filter,
        stage0_level,
    )?;
    let mut spectator_volumes: FxHashMap<usize, f64> =
        FxHashMap::with_capacity_and_hasher(stage0_level.len(), Default::default());
    for (root_key, items) in stage0_level {
        if let Some(image) = items.values().next() {
            let cell = geometry.spectators.get(root_key.spectator).ok_or_else(|| {
                invalid("a Stage 0 spectator cell is missing from the schedule geometry")
            })?;
            spectator_volumes.insert(
                root_key.spectator,
                free_spectator_volume(geometry, cell, image)?,
            );
        }
    }
    let group_of = |spectator: usize| {
        groups
            .group_of_spectator
            .get(spectator)
            .copied()
            .ok_or_else(|| invalid("a planned butterfly spectator has no volume budget group"))
    };
    let mut region_budgets_squared = Vec::with_capacity(level_schedule.total_levels);
    let mut level_budgets_squared = Vec::with_capacity(level_schedule.total_levels);
    for regions in &walk.planned_regions {
        let mut region_entries: Vec<(&OutputKey, usize, f64)> = Vec::with_capacity(regions.len());
        let mut group_totals = vec![0.0_f64; groups.budgets_squared.len()];
        for region in regions {
            let spectator_vol = spectator_volumes
                .get(&region.spectator)
                .copied()
                .ok_or_else(|| {
                    invalid(
                        "a planned butterfly spectator has no Stage 0 volume in the volume merge budget",
                    )
                })?;
            let total_depth: usize = region.prefix.iter().map(|&(depth, _)| depth).sum();
            let depth_i32 = i32::try_from(total_depth)
                .map_err(|_| PartitionedTreeTNError::LogicalParameterCountOverflow)?;
            let output_vol = 2.0_f64.powi(-depth_i32);
            let region_vol = finite(spectator_vol * output_vol)?;
            let group = group_of(region.spectator)?;
            group_totals[group] = finite(group_totals[group] + region_vol)?;
            region_entries.push((region, group, region_vol));
        }
        let mut budgets = BTreeMap::new();
        for &(region, group, region_vol) in &region_entries {
            let total = group_totals[group];
            if total > 0.0 {
                budgets.insert(
                    region.clone(),
                    finite(groups.budgets_squared[group] * region_vol / total)?,
                );
            }
        }
        let mut level_budget_squared = 0.0_f64;
        for (group, &total) in group_totals.iter().enumerate() {
            if total > 0.0 {
                level_budget_squared =
                    finite(level_budget_squared + groups.budgets_squared[group])?;
            }
        }
        region_budgets_squared.push(budgets);
        level_budgets_squared.push(level_budget_squared);
    }
    Ok(MergeVolumePlan {
        level_budgets_squared,
        region_budgets_squared,
        planned_regions: walk.planned_regions,
        planned_parent_inputs: walk.planned_parent_inputs,
    })
}

/// Validated metadata shared by serial and lane-parallel uniform butterfly runs.
struct ValidatedUniformPlan<V> {
    geometry: ScheduleGeometry,
    output_depth: usize,
    filter: OutputFilter,
    application: UniformApplication,
    is_empty: bool,
    resolved_item_sites: Option<Vec<(V, usize, DynIndex)>>,
    /// Resolved [`UniformMergeRefineOptions::merge_budget_sites`].
    resolved_budget_sites: Option<Vec<(V, usize, DynIndex)>>,
}

/// One independent butterfly job at a given level: restrict `siblings` (already
/// in canonical `InputKey` order) to `child_projector`, sum them using the
/// resolved [`GroupSum::Exact`] engine in `contraction` within
/// `contraction.group_sum_limit_bytes`, and optionally truncate once at `center`.
struct ButterflyJob<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    child_key: OutputKey,
    child_projector: Projector,
    parent_input: InputKey,
    siblings: Arc<[SubDomainTreeTN<V>]>,
    /// True when this job's output key did not split on any axis at this level
    /// (`child_key == parent_region`), so a 1-sibling job is an untouched
    /// pass-through that needs no re-projection or SVD sweep.
    is_output_frozen: bool,
}

/// Per-job output and counters merged in canonical job order after a level.
struct ButterflyOutcome<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    child_key: OutputKey,
    parent_input: InputKey,
    value: Option<SubDomainTreeTN<V>>,
    projections: usize,
    additions: usize,
    max_transient_bond_dim: usize,
    compression_attempts: usize,
    compressions: usize,
    residual: f64,
    /// Squared norm of `value` after its own truncation, filled in by
    /// [`execute_butterfly_job_on_session`] when a volume budget is active and
    /// the level judges its regions, so the volume drop judge reuses it instead
    /// of dispatching a second lane fan-out over the same trees (#1794). `None`
    /// when no volume budget was active, or when the level passes multi-term
    /// intermediate regions through unjudged and therefore never reads it.
    norm_squared: Option<f64>,
    /// Certified upper bound on the norm (or exact norm when evaluated
    /// directly) of the output region the volume merge budget dropped as
    /// negligible, carried by the region's first outcome; `None` when nothing
    /// was dropped.
    dropped_region_norm: Option<f64>,
}

/// Per-patch Stage 0 job: apply the operator to one preimage patch and restrict
/// its image to its disjoint spectator cells.
struct Stage0Job<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    term: SubDomainTreeTN<V>,
    term_center: Option<V>,
    leaf_key: InputKey,
    spectator_groups: Vec<usize>,
}

/// Per-patch Stage 0 output collected in canonical patch order.
struct Stage0Outcome<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    entries: Vec<(OutputKey, InputKey, SubDomainTreeTN<V>)>,
    normalization_projections: usize,
    application_error: f64,
}

fn validate_uniform_item_sites<V>(
    preimage: &ReconstructionTarget<V>,
    selection: &[DynIndex],
    item_sites: Option<&[DynIndex]>,
) -> Result<Option<Vec<(V, usize, DynIndex)>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let Some(sites) = item_sites else {
        return Ok(None);
    };
    let site_positions = preimage.site_positions();
    if site_positions.is_empty() {
        if let Some(site) = sites.first() {
            if selection.contains(site) {
                return Err(PartitionedTreeTNError::ItemSitesNotSpectators {
                    index: site.clone(),
                });
            }
            return Err(PartitionedTreeTNError::InvalidItemSites {
                index: site.clone(),
            });
        }
        return Ok(Some(Vec::new()));
    }
    let resolved = resolve_item_sites(&site_positions, sites)?;
    for site in sites {
        if selection.contains(site) {
            return Err(PartitionedTreeTNError::ItemSitesNotSpectators {
                index: site.clone(),
            });
        }
    }
    for projector in preimage.patch_projectors() {
        for site in sites {
            if projector.get(site).is_none() {
                return Err(PartitionedTreeTNError::InvalidItemSites {
                    index: site.clone(),
                });
            }
        }
    }
    Ok(Some(resolved))
}

fn item_group_key<V>(
    projector: &Projector,
    resolved_item_sites: &[(V, usize, DynIndex)],
) -> Result<LogicalKey<V>>
where
    V: Clone + Ord,
{
    let mut key = Vec::with_capacity(resolved_item_sites.len());
    for (node, axis, site) in resolved_item_sites {
        let Some(coord) = projector.get(site) else {
            return Err(PartitionedTreeTNError::InvalidItemSites {
                index: site.clone(),
            });
        };
        key.push((node.clone(), *axis, coord));
    }
    Ok(key)
}

fn group_jobs_by_item_sites<V, Job, KeyFn>(
    jobs: Vec<Job>,
    resolved_item_sites: Option<&[(V, usize, DynIndex)]>,
    mut key_of: KeyFn,
) -> Result<Vec<Vec<Job>>>
where
    V: Clone + Ord,
    KeyFn: FnMut(&Job, &[(V, usize, DynIndex)]) -> Result<LogicalKey<V>>,
{
    let Some(resolved) = resolved_item_sites else {
        return Ok(jobs.into_iter().map(|job| vec![job]).collect());
    };
    let mut groups: BTreeMap<LogicalKey<V>, Vec<Job>> = BTreeMap::new();
    for job in jobs {
        let key = key_of(&job, resolved)?;
        groups.entry(key).or_default().push(job);
    }
    Ok(groups.into_values().collect())
}

fn validate_uniform_knobs<V>(options: &UniformMergeRefineOptions<V>) -> Result<UniformApplication> {
    if options.merge_refine.merge_policy != MergePolicy::Exact {
        return Err(invalid(
            "uniform merge-refine requires MergePolicy::Exact; use schedule_merge_refine for adaptive merge policies",
        ));
    }
    let application = match &options.merge_refine.application {
        OperatorApplication::Exact => {
            if options.tolerance.is_some() {
                return Err(invalid(
                    "UniformMergeRefineOptions::tolerance is only used with OperatorApplication::Certified; use truncation for OperatorApplication::Exact",
                ));
            }
            UniformApplication::Exact
        }
        OperatorApplication::Certified {
            share,
            memory_limit,
        } => {
            if !(*share > 0.0 && *share <= 1.0) {
                return Err(invalid(
                    "the certified application's share of the allowance must lie in (0, 1]",
                ));
            }
            let Some(tolerance) = options.tolerance else {
                return Err(invalid(
                    "uniform merge-refine with OperatorApplication::Certified requires UniformMergeRefineOptions::tolerance",
                ));
            };
            validate_tolerance(tolerance)?;
            if options.is_truncating() && !options.compute_error_bound {
                return Err(invalid(
                    "uniform merge-refine with OperatorApplication::Certified and merge truncation requires compute_error_bound = true",
                ));
            }
            UniformApplication::Certified {
                share: *share,
                memory_limit: *memory_limit,
                tolerance,
            }
        }
        OperatorApplication::Measured(_) => {
            return Err(invalid(
                "uniform merge-refine supports OperatorApplication::Exact and OperatorApplication::Certified; use schedule_merge_refine for OperatorApplication::Measured",
            ));
        }
        OperatorApplication::Isometric { .. } => {
            return Err(invalid(
                "uniform merge-refine supports OperatorApplication::Exact and OperatorApplication::Certified; use schedule_merge_refine for OperatorApplication::Isometric",
            ));
        }
    };
    validate_merge_budget(application, options)?;
    if !matches!(
        options.contraction.resolved_group_sum(),
        crate::GroupSum::Exact(_)
    ) {
        return Err(invalid(
            "uniform merge-refine requires GroupSum::Exact; approximate group sums are not supported",
        ));
    }
    validate_contraction_options(&options.contraction.contraction)?;
    validate_truncation_options(&options.truncation)?;
    Ok(application)
}

/// Validate [`UniformMergeRefineOptions::merge_budget`] against the resolved
/// `application`: the volume budget is exact-application only, and its
/// caller-supplied numbers must mirror `truncate_adaptive_with_reference`
/// (finite non-negative `cutoff`, finite positive `reference_norm_squared`).
fn validate_merge_budget<V>(
    application: UniformApplication,
    options: &UniformMergeRefineOptions<V>,
) -> Result<()> {
    if options.merge_budget_sites.is_some() {
        match options.merge_budget {
            MergeBudget::Norm => {
                return Err(invalid(
                    "merge_budget_sites groups the budgets of MergeBudget::Volume only; set merge_budget to MergeBudget::Volume or pass merge_budget_sites: None",
                ));
            }
            MergeBudget::Volume {
                reference_norm_squared: Some(_),
                ..
            } => {
                return Err(invalid(
                    "merge_budget_sites pins one reference per budget group, so a whole-output reference_norm_squared cannot apply; pass reference_norm_squared: None",
                ));
            }
            MergeBudget::Volume { .. } => {}
        }
    }
    let MergeBudget::Volume {
        cutoff,
        reference_norm_squared,
    } = options.merge_budget
    else {
        return Ok(());
    };
    if !matches!(application, UniformApplication::Exact) {
        return Err(invalid(
            "MergeBudget::Volume requires OperatorApplication::Exact; the certified application already carries its own absolute merge allowance",
        ));
    }
    if !cutoff.is_finite() || cutoff < 0.0 {
        return Err(invalid(
            "MergeBudget::Volume cutoff must be finite and non-negative; pass a cutoff >= 0",
        ));
    }
    if let Some(reference) = reference_norm_squared
        && (!reference.is_finite() || reference <= 0.0)
    {
        return Err(invalid(
            "MergeBudget::Volume reference_norm_squared must be finite and positive; pass the a-priori squared norm of the total output",
        ));
    }
    Ok(())
}

fn validate_stop_at_target_regions(
    regions: &[OutputRegion],
    output_depth: Option<usize>,
) -> Result<()> {
    if let Some(depth) = output_depth {
        for region in regions {
            if region
                .axes()
                .iter()
                .any(|&(axis_depth, _)| axis_depth > depth)
            {
                return Err(invalid(
                    "output_depth must be at least the maximum depth of any target OutputRegion when stop_at_output_regions is true",
                ));
            }
        }
    }
    for (i, left) in regions.iter().enumerate() {
        for right in &regions[i + 1..] {
            if super::prefixes_overlap(left.axes(), right.axes()) {
                return Err(invalid(
                    "stop_at_output_regions requires pairwise disjoint target OutputRegions",
                ));
            }
        }
    }
    Ok(())
}

fn validate_region_list_for_axes(
    regions: &[OutputRegion],
    axis_lengths: &[usize],
    output_depth: Option<usize>,
    stop_at_output_regions: bool,
) -> Result<()> {
    for region in regions {
        if region.axes().len() != axis_lengths.len() {
            return Err(invalid(
                "a requested output region must give one (depth, prefix) pair per coordinate group",
            ));
        }
        for (&axis_len, &(depth, prefix)) in axis_lengths.iter().zip(region.axes()) {
            if depth > axis_len {
                return Err(invalid(
                    "a requested output region must not fix more bits than its coordinate group has output indices",
                ));
            }
            if depth < usize::BITS as usize && (prefix >> depth) != 0 {
                return Err(invalid(
                    "a requested output region's prefix must be smaller than 2^depth",
                ));
            }
        }
    }
    if stop_at_output_regions {
        validate_stop_at_target_regions(regions, output_depth)?;
    }
    Ok(())
}

fn validate_uniform_depth_and_regions<V>(
    options: &UniformMergeRefineOptions<V>,
    axis_lengths: &[usize],
) -> Result<()> {
    if axis_lengths.is_empty() {
        return Err(invalid(
            "the merge-refine schedule needs at least one coordinate group",
        ));
    }
    let max_axis_len = axis_lengths.iter().copied().max().unwrap_or(0);
    if let Some(depth) = options.merge_refine.output_depth
        && depth > max_axis_len
    {
        return Err(invalid(
            "output_depth must not exceed the longest coordinate group",
        ));
    }
    if let Some(depth) = options.merge_refine.output_split_depth
        && depth > max_axis_len
    {
        return Err(invalid(
            "output_split_depth must not exceed the longest coordinate group",
        ));
    }
    if options.stop_at_output_regions && options.merge_refine.output_split_depth.is_some() {
        return Err(invalid(
            "stop_at_output_regions cannot be combined with output_split_depth; each target OutputRegion specifies its own per-axis depth",
        ));
    }
    match (
        options.merge_refine.output_regions.as_deref(),
        &options.output_regions_by_spectator,
    ) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "cannot set both merge_refine.output_regions and output_regions_by_spectator",
            ));
        }
        (Some([]), None) => {
            return Err(invalid(
                "output_regions must name at least one region when specified",
            ));
        }
        (Some(regions), None) => {
            validate_region_list_for_axes(
                regions,
                axis_lengths,
                options.merge_refine.output_depth,
                options.stop_at_output_regions,
            )?;
        }
        (None, Some(by_spectator)) => {
            let mut entries: Vec<(&Projector, &Vec<OutputRegion>)> = by_spectator.iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));
            for (_, regions) in entries {
                validate_region_list_for_axes(
                    regions,
                    axis_lengths,
                    options.merge_refine.output_depth,
                    options.stop_at_output_regions,
                )?;
            }
        }
        (None, None) => {
            if options.stop_at_output_regions {
                return Err(invalid(
                    "stop_at_output_regions requires merge_refine.output_regions or output_regions_by_spectator",
                ));
            }
        }
    }
    Ok(())
}

fn validate_uniform_plan<V>(
    preimage: &ReconstructionTarget<V>,
    selection: &[DynIndex],
    options: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
) -> Result<ValidatedUniformPlan<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if options.axis_order != AxisOrder::Fused {
        return Err(invalid(
            "AxisOrder::Sequential is not supported by schedule_merge_refine_uniform; use AxisOrder::Fused or patched_fourier_transform_uniform",
        ));
    }
    let application = validate_uniform_knobs(options)?;

    let mut geometry =
        ScheduleGeometry::new(selection, options.merge_refine.coordinate_groups.as_deref())?;
    let axis_lengths: Vec<usize> = geometry
        .axes
        .iter()
        .map(|axis| axis.outputs.len())
        .collect();
    validate_uniform_depth_and_regions(options, &axis_lengths)?;
    let levels = geometry.level_count();
    let output_depth = options.merge_refine.output_depth.unwrap_or(levels);
    enum RawFilter {
        All,
        Uniform(Vec<InputKey>),
        BySpectator(FxHashMap<Projector, Vec<InputKey>>),
    }
    let raw_filter = if let Some(regions) = options.merge_refine.output_regions.as_deref() {
        RawFilter::Uniform(
            regions
                .iter()
                .map(|region| geometry.output_prefix(region))
                .collect::<Result<Vec<_>>>()?,
        )
    } else if let Some(map) = &options.output_regions_by_spectator {
        let mut entries: Vec<(&Projector, &Vec<OutputRegion>)> = map.iter().collect();
        entries.sort_by(|(left, _), (right, _)| left.canonical_cmp(right));
        let mut validated = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for (spectator_proj, regions) in entries {
            if geometry.spectator_part(spectator_proj) != *spectator_proj {
                return Err(invalid(
                    "spectator keys in output_regions_by_spectator must not constrain selected axes",
                ));
            }
            let prefixes = regions
                .iter()
                .map(|region| geometry.output_prefix(region))
                .collect::<Result<Vec<_>>>()?;
            if options.stop_at_output_regions {
                validate_stop_at_target_regions(regions, options.merge_refine.output_depth)?;
            }
            validated.insert(spectator_proj.clone(), prefixes);
        }
        RawFilter::BySpectator(validated)
    } else {
        RawFilter::All
    };
    let input_count = preimage.patch_projectors().count();
    if input_count > options.merge_refine.max_work_items {
        return Err(invalid(
            "max_work_items must cover every present input leaf; raise the limit or reduce the selection",
        ));
    }
    let _leaf_count = spectators::prepare(
        preimage.patch_projectors(),
        &mut geometry,
        options.merge_refine.coverage,
        options.merge_refine.max_work_items,
        options.merge_refine.max_terms,
    )?;
    let filter = match raw_filter {
        RawFilter::All => OutputFilter::All,
        RawFilter::Uniform(wanted) => OutputFilter::Uniform(wanted),
        RawFilter::BySpectator(map) => {
            let mut keys: Vec<&Projector> = map.keys().collect();
            keys.sort_by(|left, right| left.canonical_cmp(right));
            for key in keys {
                if !geometry.spectators.contains(key) {
                    return Err(invalid(
                        "every key in output_regions_by_spectator must match a realized spectator cell of the preimage",
                    ));
                }
            }
            let by_spectator = geometry
                .spectators
                .iter()
                .map(|cell| map.get(cell).cloned().unwrap_or_default())
                .collect();
            OutputFilter::BySpectator(by_spectator)
        }
    };
    let is_empty = preimage.patch_projectors().next().is_none();
    let resolved_item_sites = validate_uniform_item_sites(preimage, selection, item_sites)?;
    let resolved_budget_sites =
        validate_uniform_item_sites(preimage, selection, options.merge_budget_sites.as_deref())?;
    if resolved_budget_sites.is_some() && preimage.patch_norms().is_none() {
        return Err(invalid(
            "merge_budget_sites pins each budget group's reference from measured patch norms, which a target built by ReconstructionTarget::from_subset_operator does not carry; build the preimage with from_partition, from_partition_on_lanes or from_tensor_products",
        ));
    }
    Ok(ValidatedUniformPlan {
        geometry,
        output_depth,
        filter,
        application,
        is_empty,
        resolved_item_sites,
        resolved_budget_sites,
    })
}

fn empty_uniform_result<V>(reference_scale: f64, absolute_tolerance: f64) -> MergeRefineResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    MergeRefineResult {
        regions: Vec::new(),
        report: MergeRefineReport {
            reference_scale,
            absolute_tolerance,
            error_bound: 0.0,
            merge_policy: MergePolicy::Exact,
            application_error_bound: Some(0.0),
            levels: Vec::new(),
            level_count: 0,
            applied_operator_count: 0,
            additions: 0,
            projections: 0,
            dropped_terms: 0,
            dropped_error: 0.0,
            compression_attempts: 0,
            compressions: 0,
            work_items_per_level: vec![0],
            peak_work_items: 0,
            refined_regions: 0,
            stopped_regions: 0,
            pruned_regions: 0,
            region_count: 0,
            term_count: 0,
            max_bond_dim: 0,
            max_transient_bond_dim: 0,
            logical_parameters: 0,
        },
    }
}

/// Run `jobs` in parallel across `lanes`, reporting the **first** typed error
/// in canonical job order while cooperatively cancelling any job with index
/// greater than the lowest failing index observed so far.
fn run_jobs_on_lanes<Job, Out, F>(
    lanes: &mut TenferroLanes,
    jobs: Vec<Job>,
    f: F,
) -> Result<Vec<Out>>
where
    Job: Send,
    Out: Send,
    F: Fn(Job, &mut Session<'_>) -> Result<Out> + Sync,
{
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_jobs = jobs.len();
    let indexed_jobs: Vec<(usize, Job)> = jobs.into_iter().enumerate().collect();
    let first_failed = AtomicUsize::new(usize::MAX);
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..n_jobs).map(|_| None).collect());

    let outcome = map_in_lanes(lanes, indexed_jobs, |(job_idx, job), lane| {
        tensor4all_tensorbackend::with_lane_scope(|| {
            // Cooperative cancellation: skip any job strictly after an already
            // failed canonical index, while letting earlier indices finish so the
            // first error in canonical order always wins.
            if job_idx > first_failed.load(Ordering::Relaxed) {
                return Ok::<Option<Out>, String>(None);
            }
            let mut session = Session::new(lane);
            match f(job, &mut session) {
                Ok(out) => Ok(Some(out)),
                Err(err) => {
                    first_failed.fetch_min(job_idx, Ordering::Relaxed);
                    if let Ok(mut slots) = errors.lock()
                        && let Some(slot) = slots.get_mut(job_idx)
                    {
                        *slot = Some(err);
                    }
                    Ok(None)
                }
            }
        })
    });

    let results = match outcome {
        Ok(results) => results,
        Err(MapInError::Callback(error)) => {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: format!("a lane callback failed unexpectedly: {error}"),
            });
        }
        Err(error) => {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: format!("the lane executor failed: {error}"),
            });
        }
    };

    if first_failed.load(Ordering::Relaxed) != usize::MAX {
        let first_err = errors
            .into_inner()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .next();
        return match first_err {
            Some(err) => Err(err),
            None => Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job failed without a recorded error".to_string(),
            }),
        };
    }

    let mut collected = Vec::with_capacity(n_jobs);
    for item in results {
        let Some(value) = item else {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job produced no output without recording an error".to_string(),
            });
        };
        collected.push(value);
    }
    Ok(collected)
}

/// Run `jobs` in parallel across `lanes` in LPT order when more than one lane
/// is available, returning outputs in canonical job order and reporting the
/// **first** typed error in canonical job order while cooperatively cancelling
/// any job with canonical index greater than the lowest failing index observed.
fn run_jobs_on_lanes_lpt<Job, Out, CostFn, F>(
    lanes: &mut TenferroLanes,
    jobs: Vec<Job>,
    max_parallel: Option<NonZeroUsize>,
    mut cost_fn: CostFn,
    f: F,
) -> Result<Vec<Out>>
where
    Job: Send,
    Out: Send,
    CostFn: FnMut(&Job) -> WorkCost,
    F: Fn(Job, &mut Session<'_>) -> Result<Out> + Sync,
{
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let n_jobs = jobs.len();
    let dispatch_workers = max_parallel
        .map_or(lanes.lane_count(), |limit| {
            limit.get().min(lanes.lane_count())
        })
        .max(1);
    let indexed_jobs: Vec<(usize, Job)> = jobs.into_iter().enumerate().collect();
    let (dispatch_jobs, dispatch_order) =
        reorder_for_lpt(dispatch_workers, indexed_jobs, |(_, job)| cost_fn(job));
    let first_failed = AtomicUsize::new(usize::MAX);
    let errors: Mutex<Vec<Option<PartitionedTreeTNError>>> =
        Mutex::new((0..n_jobs).map(|_| None).collect());
    let mut dispatch_results = Vec::with_capacity(n_jobs);
    let batch_size = if max_parallel.is_some() {
        dispatch_workers
    } else {
        n_jobs.max(1)
    };
    let mut pending = dispatch_jobs.into_iter();
    loop {
        let batch: Vec<_> = pending.by_ref().take(batch_size).collect();
        if batch.is_empty() {
            break;
        }
        let outcome = map_in_lanes(lanes, batch, |(job_idx, job), lane| {
            tensor4all_tensorbackend::with_lane_scope(|| {
                if job_idx > first_failed.load(Ordering::Relaxed) {
                    return Ok::<Option<Out>, String>(None);
                }
                let mut session = Session::new(lane);
                match f(job, &mut session) {
                    Ok(out) => Ok(Some(out)),
                    Err(err) => {
                        first_failed.fetch_min(job_idx, Ordering::Relaxed);
                        if let Ok(mut slots) = errors.lock()
                            && let Some(slot) = slots.get_mut(job_idx)
                        {
                            *slot = Some(err);
                        }
                        Ok(None)
                    }
                }
            })
        });
        let results = match outcome {
            Ok(results) => results,
            Err(MapInError::Callback(error)) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("a lane callback failed unexpectedly: {error}"),
                });
            }
            Err(error) => {
                return Err(PartitionedTreeTNError::LaneFanOut {
                    message: format!("the lane executor failed: {error}"),
                });
            }
        };
        dispatch_results.extend(results);
    }

    if first_failed.load(Ordering::Relaxed) != usize::MAX {
        let first_err = errors
            .into_inner()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .next();
        return match first_err {
            Some(err) => Err(err),
            None => Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job failed without a recorded error".to_string(),
            }),
        };
    }

    let results = restore_canonical_order(dispatch_order, dispatch_results)?;
    let mut collected = Vec::with_capacity(n_jobs);
    for item in results {
        let Some(value) = item else {
            return Err(PartitionedTreeTNError::LaneFanOut {
                message: "a lane job produced no output without recording an error".to_string(),
            });
        };
        collected.push(value);
    }
    Ok(collected)
}

fn build_stage0_jobs<V>(
    terms: Vec<SubDomainTreeTN<V>>,
    centers: Vec<Option<V>>,
    geometry: &ScheduleGeometry,
    filter: &OutputFilter,
) -> Result<Vec<Stage0Job<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut jobs = Vec::with_capacity(terms.len());
    for ((term, term_center), groups) in terms.into_iter().zip(centers).zip(&geometry.source_groups)
    {
        let spectator_groups: Vec<usize> = groups
            .iter()
            .copied()
            .filter(|&group| filter.spectator_is_wanted(group))
            .collect();
        if spectator_groups.is_empty() {
            continue;
        }
        let leaf_key = geometry.input_prefix(term.projector()).ok_or_else(|| {
            invalid(
                "every preimage patch must fix a contiguous prefix of the selected indices and leave the trailing selected indices free",
            )
        })?;
        jobs.push(Stage0Job {
            term,
            term_center,
            leaf_key,
            spectator_groups,
        });
    }
    Ok(jobs)
}

fn execute_stage0_job_on_session<V>(
    job: Stage0Job<V>,
    binding: &SubsetTermBinding<'_, V>,
    geometry: &ScheduleGeometry,
    mode: Stage0Mode<'_>,
    session: &mut Session<'_>,
) -> Result<Stage0Outcome<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let (image, application_error) = match mode {
        Stage0Mode::Exact(truncation) => (
            apply_subset_term_with_truncation_on_session(
                &job.term,
                job.term_center,
                binding,
                truncation,
                session,
            )?,
            0.0,
        ),
        Stage0Mode::Certified(certified_options) => {
            let certified = apply_linear_operator_certified_to_indices_on_session(
                binding.operator,
                job.term.data(),
                binding.input_pairs,
                binding.output_pairs,
                certified_options,
                session,
            )
            .map_err(certified_failure)?;
            let bound = finite(certified.bound())?;
            let image = SubDomainTreeTN::new_on_session(
                certified.into_network(),
                geometry.spectator_part(job.term.projector()),
                session,
            )?;
            (image, bound)
        }
    };

    let mut entries = Vec::with_capacity(job.spectator_groups.len());
    let mut normalization_projections = 0usize;
    for group in job.spectator_groups {
        let cell = &geometry.spectators[group];
        let value = if image.projector() == cell {
            image.clone()
        } else {
            normalization_projections = checked_add(normalization_projections, 1)?;
            image
                .project_on_session(cell, session)?
                .ok_or_else(|| invalid("spectator cell must intersect its source image"))?
        };
        entries.push((geometry.root_output(group), job.leaf_key.clone(), value));
    }
    Ok(Stage0Outcome {
        entries,
        normalization_projections,
        application_error,
    })
}

// INVARIANT: private helper taking level_index and level_schedule for output_cap and first_refine_level.
#[allow(clippy::too_many_arguments)]
fn build_level_jobs<V>(
    level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    geometry: &ScheduleGeometry,
    level_index: usize,
    level_schedule: LevelSchedule,
    output_split_depth: Option<usize>,
    stop_at_output_regions: bool,
    filter: &OutputFilter,
    counters: &mut MergeCounters,
) -> Result<Vec<ButterflyJob<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let output_cap = level_schedule.output_cap(level_index);
    let first_refine_level = level_schedule.first_refine_level();
    let mut jobs = Vec::new();
    for (region, items) in level {
        let wanted = filter.wanted_for(region.spectator);
        let (child_keys, did_refine, pruned) = branch_child_keys(
            geometry,
            &region,
            output_cap,
            output_split_depth,
            wanted,
            stop_at_output_regions,
        )?;
        if did_refine {
            counters.record_refinement_pruned(pruned)?;
        }

        // Group sibling input items by their parent input key. Because `items`
        // is a `BTreeMap<InputKey, _>`, siblings inside each group are in
        // canonical `InputKey` order. Share each immutable sibling slice via
        // `Arc` across all child output jobs instead of cloning subdomains.
        let mut grouped_inputs: BTreeMap<InputKey, Vec<SubDomainTreeTN<V>>> = BTreeMap::new();
        for (input_key, term) in items {
            grouped_inputs
                .entry(ScheduleGeometry::input_parent(&input_key))
                .or_default()
                .push(term);
        }
        let shared_inputs: Vec<(InputKey, Arc<[SubDomainTreeTN<V>]>)> = grouped_inputs
            .into_iter()
            .map(|(parent_input, siblings)| (parent_input, Arc::from(siblings)))
            .collect();

        for child_key in child_keys {
            let is_output_frozen =
                stop_at_output_regions && level_index != first_refine_level && child_key == region;
            let child_projector = geometry.output_projector(&child_key)?;
            for (parent_input, siblings) in &shared_inputs {
                jobs.push(ButterflyJob {
                    child_key: child_key.clone(),
                    child_projector: child_projector.clone(),
                    parent_input: parent_input.clone(),
                    siblings: Arc::clone(siblings),
                    is_output_frozen,
                });
            }
        }
    }
    Ok(jobs)
}

fn execute_butterfly_job_on_session<V>(
    job: ButterflyJob<V>,
    center: &V,
    options: &UniformMergeRefineOptions<V>,
    budget_mode: MergeBudgetMode,
    probe_volume_norm: bool,
    session: &mut Session<'_>,
) -> Result<ButterflyOutcome<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    // Untouched pass-through: when output splitting is frozen on all axes and
    // only a single input term is present, its projector already equals
    // `child_projector` and no addition occurs, so skip redundant re-projection
    // and SVD sweeps.
    if job.is_output_frozen && job.siblings.len() == 1 {
        let mut value = job.siblings[0].clone();
        let transient = value.max_bond_dim();
        let norm_squared =
            volume_norm_squared_on_session(&mut value, budget_mode, probe_volume_norm, session)?;
        return Ok(ButterflyOutcome {
            child_key: job.child_key,
            parent_input: job.parent_input,
            value: Some(value),
            projections: 0,
            additions: 0,
            max_transient_bond_dim: transient,
            compression_attempts: 0,
            compressions: 0,
            residual: 0.0,
            norm_squared,
            dropped_region_norm: None,
        });
    }
    let projections = job.siblings.len();
    let mut restricted = Vec::with_capacity(job.siblings.len());
    for sibling in job.siblings.iter() {
        if let Some(projected) = sibling.project_on_session(&job.child_projector, session)? {
            restricted.push(projected);
        }
    }
    let Some(first) = restricted.first() else {
        return Ok(ButterflyOutcome {
            child_key: job.child_key,
            parent_input: job.parent_input,
            value: None,
            projections,
            additions: 0,
            max_transient_bond_dim: 0,
            compression_attempts: 0,
            compressions: 0,
            residual: 0.0,
            norm_squared: None,
            dropped_region_norm: None,
        });
    };
    let additions = restricted.len().saturating_sub(1);
    let mut value = if restricted.len() == 1 {
        first.clone()
    } else {
        let refs: Vec<&SubDomainTreeTN<V>> = restricted.iter().collect();
        SubDomainTreeTN::ensure_exact_sum_within(
            &refs,
            options.contraction.group_sum_limit_bytes,
            "uniform merge-refine",
        )?;
        let engine = match options.contraction.resolved_group_sum() {
            crate::GroupSum::Exact(engine) => engine,
            _ => crate::SumEngine::default(),
        };
        SubDomainTreeTN::exact_sum_checked_on_session(&refs, engine, session)?
    };
    let transient = value.max_bond_dim();
    let mut compression_attempts = 0usize;
    let mut compressions = 0usize;
    let mut residual = 0.0_f64;
    if options.is_truncating() || matches!(budget_mode, MergeBudgetMode::Volume { .. }) {
        compression_attempts = 1;
        match budget_mode {
            MergeBudgetMode::Certified { budget } => {
                let before = value.clone();
                value.truncate_on_session(center, options.truncation, session)?;
                let measured = MergeExecution::Session(session)
                    .difference_norm(before.data(), value.data())?;
                if measured <= budget {
                    residual = measured;
                } else {
                    let (fallback, fallback_residual) = MergeExecution::Session(session)
                        .truncate_toward_allowance(&before, center, budget)?;
                    value = fallback;
                    residual = fallback_residual;
                }
                if value.max_bond_dim() < transient {
                    compressions = 1;
                }
            }
            MergeBudgetMode::Volume { budget_squared } => {
                // The job spends its share `B_r / J` of the region budget at
                // every local SVD (best effort, no per-edge split). Whether the
                // region is negligible is judged later on the assembled region
                // sum, by `drop_negligible_region_on_session`.
                let policy = SvdTruncationPolicy::new(budget_squared)
                    .with_absolute()
                    .with_squared_values()
                    .with_discarded_tail_sum();
                let mut budget_truncation = TruncationOptions::default().with_svd_policy(policy);
                if let Some(max_bond_dim) = options.truncation.max_bond_dim() {
                    budget_truncation = budget_truncation.with_max_bond_dim(max_bond_dim);
                }
                let before = options.compute_error_bound.then(|| value.clone());
                value.truncate_on_session(center, budget_truncation, session)?;
                if value.max_bond_dim() < transient {
                    compressions = 1;
                }
                if let Some(before) = before {
                    // Measure the exact local truncation residual `‖before − value‖_F` on
                    // the lane's explicit session so `report().error_bound` reports a
                    // genuine finite L2 bound whenever truncation ran.
                    residual = MergeExecution::Session(session)
                        .difference_norm(before.data(), value.data())?;
                }
            }
            MergeBudgetMode::Exact => {
                let before = options.compute_error_bound.then(|| value.clone());
                value.truncate_on_session(center, options.truncation, session)?;
                if value.max_bond_dim() < transient {
                    compressions = 1;
                }
                if let Some(before) = before {
                    // Measure the exact local truncation residual `‖before − value‖_F` on
                    // the lane's explicit session so `report().error_bound` reports a
                    // genuine finite L2 bound whenever truncation ran.
                    residual = MergeExecution::Session(session)
                        .difference_norm(before.data(), value.data())?;
                }
            }
        }
    }
    let norm_squared =
        volume_norm_squared_on_session(&mut value, budget_mode, probe_volume_norm, session)?;
    Ok(ButterflyOutcome {
        child_key: job.child_key,
        parent_input: job.parent_input,
        value: Some(value),
        projections,
        additions,
        max_transient_bond_dim: transient,
        compression_attempts,
        compressions,
        residual,
        norm_squared,
        dropped_region_norm: None,
    })
}

/// Inline Stage-1 volume norm: the squared norm of a freshly produced butterfly
/// tree, evaluated on the same lane session that just truncated it.
///
/// Under [`MergeBudgetMode::Volume`] the volume drop judge needs each term's
/// squared norm. Measuring it here keeps the tree hot on the lane and removes
/// the second lane fan-out over the very trees the butterfly level produced
/// (#1794).
///
/// `probe` is false when the level's regions are passed through unjudged (an
/// intermediate level with [`stop_at_output_regions`] merging several terms),
/// and for every non-volume budget: the measured norm would never be read, and
/// measuring it canonicalizes the tree and can fail on a value the unjudged
/// pass-through must hand on untouched.
///
/// [`stop_at_output_regions`]: UniformMergeRefineOptions::stop_at_output_regions
fn volume_norm_squared_on_session<V>(
    value: &mut SubDomainTreeTN<V>,
    budget_mode: MergeBudgetMode,
    probe: bool,
    session: &mut Session<'_>,
) -> Result<Option<f64>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    match budget_mode {
        MergeBudgetMode::Volume { .. } if probe => {
            Ok(Some(finite(value.norm_squared_on_session(session)?)?))
        }
        _ => Ok(None),
    }
}

/// Multiplier on machine epsilon per term when judging a multi-term region's
/// squared norm from its pairwise Gram matrix (~1e-12 for `f64`/`c64`,
/// ~5.4e-4 for `f32`/`c32`).
const VOLUME_GRAM_TOL_MULTIPLIER: f64 = 4.5e3;

/// Maximum number of live terms in a single undecided region before routing
/// directly to the exact-sum fallback instead of dispatching `k * (k - 1) / 2`
/// pairwise inner-product jobs.
const MAX_PAIRWISE_GRAM_TERMS: usize = 64;

#[cfg(test)]
thread_local! {
    static STAGE2_GRAM_INNERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Live terms whose squared norm had to be dispatched to a Stage-1 lane
    /// fan-out because the butterfly job had not stored it inline.
    static STAGE1_TERM_JOBS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// `(lane budget, spectator count)` of every spectator batch the uniform
    /// butterfly ran on this thread, in order.
    static SPECTATOR_BATCHES: std::cell::RefCell<Vec<(usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

enum Stage1DropDecision {
    Drop(f64),
    Keep,
    Undecided { sum_norm: f64 },
}

enum Stage2DropDecision {
    Drop(f64),
    Keep,
    Fallback,
}

fn decide_stage1_drop(norm_sqs: &[f64], budget_squared: f64, eps: f64) -> Stage1DropDecision {
    match norm_sqs {
        [] => Stage1DropDecision::Keep,
        [single] => {
            if *single <= budget_squared {
                Stage1DropDecision::Drop(single.max(0.0).sqrt())
            } else {
                Stage1DropDecision::Keep
            }
        }
        several => {
            let mut sum_norm = 0.0_f64;
            let mut max_norm = 0.0_f64;
            let mut max_idx = 0usize;
            for (idx, &norm_sq) in several.iter().enumerate() {
                let norm = norm_sq.max(0.0).sqrt();
                sum_norm += norm;
                if norm > max_norm {
                    max_norm = norm;
                    max_idx = idx;
                }
            }
            if sum_norm * sum_norm <= budget_squared {
                return Stage1DropDecision::Drop(sum_norm);
            }
            let rest_norm: f64 = several
                .iter()
                .enumerate()
                .filter_map(|(idx, &norm_sq)| {
                    if idx == max_idx {
                        None
                    } else {
                        Some(norm_sq.max(0.0).sqrt())
                    }
                })
                .sum();
            let margin = (max_norm - rest_norm) - (several.len() as f64) * eps * sum_norm;
            if margin > 0.0 && margin * margin > budget_squared {
                return Stage1DropDecision::Keep;
            }
            Stage1DropDecision::Undecided { sum_norm }
        }
    }
}

fn decide_stage2_drop(
    norm_sqs: &[f64],
    cross_re: &[f64],
    sum_norm: f64,
    budget_squared: f64,
    eps: f64,
) -> Stage2DropDecision {
    let diag_sum: f64 = norm_sqs.iter().copied().sum();
    let cross_sum: f64 = cross_re.iter().copied().sum();
    let gram = diag_sum + 2.0 * cross_sum;
    let tol = (norm_sqs.len() as f64) * VOLUME_GRAM_TOL_MULTIPLIER * eps * sum_norm * sum_norm;
    if !gram.is_finite() || gram <= tol {
        Stage2DropDecision::Fallback
    } else if gram + tol <= budget_squared {
        let dropped_norm = (gram + tol).sqrt().min(budget_squared.max(0.0).sqrt());
        Stage2DropDecision::Drop(dropped_norm)
    } else if gram - tol > budget_squared {
        Stage2DropDecision::Keep
    } else {
        Stage2DropDecision::Fallback
    }
}

fn exact_sum_norm_squared_on_session<V>(
    refs: &[&SubDomainTreeTN<V>],
    options: &UniformMergeRefineOptions<V>,
    session: &mut Session<'_>,
) -> Result<f64>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    SubDomainTreeTN::ensure_exact_sum_within(
        refs,
        options.contraction.group_sum_limit_bytes,
        "uniform merge-refine volume budget",
    )?;
    let engine = match options.contraction.resolved_group_sum() {
        crate::GroupSum::Exact(engine) => engine,
        _ => crate::SumEngine::default(),
    };
    let mut sum = SubDomainTreeTN::exact_sum_checked_on_session(refs, engine, session)?;
    finite(sum.norm_squared_on_session(session)?)
}

fn apply_region_drop<V>(
    outcomes: &mut [ButterflyOutcome<V>],
    dropped_norm: f64,
    compute_error_bound: bool,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let dropped_norm = finite(dropped_norm)?;
    for outcome in outcomes.iter_mut() {
        outcome.value = None;
    }
    if let Some(first) = outcomes.first_mut() {
        first.dropped_region_norm = Some(dropped_norm);
        if compute_error_bound {
            first.residual = finite(first.residual + dropped_norm)?;
        }
    }
    Ok(())
}

/// Drop the output region assembled from `outcomes` when it is negligible
/// under its volume budget `budget_squared` (`B_r`).
///
/// `outcomes` are the executed jobs of one child region, one per parent sibling
/// group. The region is negligible when the squared norm of their sum, the
/// region's contribution to the assembled output, is at most `B_r`: the rule
/// [`BudgetAllocation::Volume`](crate::BudgetAllocation::Volume) applies to an
/// assembled output, so a region whose parents each fit `B_r` but whose sum
/// does not survives. The sum is measured after the jobs truncated; a dropped
/// region's norm (or certified upper bound from Stage 1 / Stage 2, preserving
/// `actual_error <= error_bound`) is carried by its first outcome (counted even
/// when zero), and with `options.compute_error_bound` it is added to that
/// outcome's residual, which then together with the jobs' truncation residuals
/// bounds the norm of the untruncated region sum.
///
/// For multi-term regions, the squared norm is decided in two stages to avoid
/// forming an exact direct sum unless needed:
/// 1. Individual term norms with both the triangle inequality (certified drop)
///    and the reverse triangle inequality (certified keep). When the caller
///    already stored a term's squared norm on the outcome (the butterfly jobs
///    do this inline, see [`volume_norm_squared_on_session`]), it is reused
///    instead of measuring the tree again.
/// 2. Pairwise inner products `Re(<T_i, T_j>)` accumulated in canonical `(i, j)`
///    order with a dtype-scaled cancellation tolerance, falling back to an
///    exact sum when `gram <= tol`, when `gram` lies within `tol` of
///    `budget_squared`, or when `k > MAX_PAIRWISE_GRAM_TERMS`.
fn drop_negligible_region_on_session<V>(
    outcomes: &mut [ButterflyOutcome<V>],
    budget_squared: f64,
    options: &UniformMergeRefineOptions<V>,
    session: &mut Session<'_>,
) -> Result<()>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let live_indices: Vec<usize> = outcomes
        .iter()
        .enumerate()
        .filter(|(_, outcome)| outcome.value.is_some())
        .map(|(idx, _)| idx)
        .collect();
    if live_indices.is_empty() {
        return Ok(());
    }
    let mut eps = f64::EPSILON;
    let mut norm_sqs = Vec::with_capacity(live_indices.len());
    for (position, &outcome_idx) in live_indices.iter().enumerate() {
        let outcome = &mut outcomes[outcome_idx];
        let Some(value) = outcome.value.as_mut() else {
            continue;
        };
        if position == 0 {
            eps = value
                .scalar_kind()?
                .map_or(f64::EPSILON, crate::subdomain_tree_tn::ScalarKind::epsilon);
        }
        let norm_squared = match outcome.norm_squared.take() {
            Some(stored) => finite(stored)?,
            None => finite(value.norm_squared_on_session(session)?)?,
        };
        norm_sqs.push(norm_squared);
    }
    let sum_norm = match decide_stage1_drop(&norm_sqs, budget_squared, eps) {
        Stage1DropDecision::Drop(dropped_norm) => {
            return apply_region_drop(outcomes, dropped_norm, options.compute_error_bound);
        }
        Stage1DropDecision::Keep => return Ok(()),
        Stage1DropDecision::Undecided { sum_norm } => sum_norm,
    };

    let refs: Vec<&SubDomainTreeTN<V>> = live_indices
        .iter()
        .filter_map(|&outcome_idx| outcomes[outcome_idx].value.as_ref())
        .collect();
    let k = refs.len();
    let decision = if k > MAX_PAIRWISE_GRAM_TERMS {
        Stage2DropDecision::Fallback
    } else {
        let mut cross_re = Vec::with_capacity(k * (k - 1) / 2);
        for i in 0..k {
            for j in (i + 1)..k {
                #[cfg(test)]
                STAGE2_GRAM_INNERS.with(|count| count.set(count.get() + 1));
                let re = refs[i].inner_real_on_session(refs[j], session)?;
                if !re.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                cross_re.push(re);
            }
        }
        decide_stage2_drop(&norm_sqs, &cross_re, sum_norm, budget_squared, eps)
    };
    match decision {
        Stage2DropDecision::Drop(dropped_norm) => {
            apply_region_drop(outcomes, dropped_norm, options.compute_error_bound)
        }
        Stage2DropDecision::Keep => Ok(()),
        Stage2DropDecision::Fallback => {
            let norm_squared = exact_sum_norm_squared_on_session(&refs, options, session)?;
            if norm_squared <= budget_squared {
                apply_region_drop(
                    outcomes,
                    norm_squared.max(0.0).sqrt(),
                    options.compute_error_bound,
                )
            } else {
                Ok(())
            }
        }
    }
}

/// Apply the two-stage volume-budget drop decision to every child region of one
/// executed level across `lanes`, keeping `outcomes` in canonical order.
///
/// Stage 1 uses each live term's squared norm, preferring the norm the
/// butterfly job measured inline and dispatching one job per live term only
/// for terms that lack one; Stage 2 dispatches one job per `(i, j)` pair across
/// all undecided multi-term regions in the batch (up to
/// `MAX_PAIRWISE_GRAM_TERMS` terms); regions with `gram <= tol`, within `tol` of
/// `budget_squared`, or with `k > MAX_PAIRWISE_GRAM_TERMS` fall back to an
/// exact sum on lanes.
fn drop_negligible_regions_on_lanes<V>(
    lanes: &mut TenferroLanes,
    outcomes: Vec<ButterflyOutcome<V>>,
    volume: &MergeVolumePlan,
    slot: usize,
    skip_multiterm_intermediate: bool,
    options: &UniformMergeRefineOptions<V>,
) -> Result<Vec<ButterflyOutcome<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    struct RegionDropState<V>
    where
        V: Clone + Hash + Eq + Send + Sync + Debug,
    {
        outcomes: Vec<ButterflyOutcome<V>>,
        budget_squared: f64,
        eps: f64,
        live_outcome_indices: Vec<usize>,
        term_costs: Vec<WorkCost>,
        /// Squared norm per live term, in `live_outcome_indices` order; `None`
        /// until the term's Stage-1 job fills it in.
        norm_sqs: Vec<Option<f64>>,
    }

    /// One squared norm per live term, in `live_outcome_indices` order.
    ///
    /// Stage 1 and Stage 2 both need a norm for *every* live term: silently
    /// dropping an unfilled one would shorten the vector and under-estimate the
    /// term sum, which could certify a drop too eagerly. The inline butterfly
    /// norm and the Stage-1 fan-out fill every live term, so a hole here is a
    /// bug; debug builds catch it, and a hole degrades to the exact-sum
    /// fallback instead of a wrong drop.
    fn live_norm_sqs<V>(region: &RegionDropState<V>) -> Vec<f64>
    where
        V: Clone + Hash + Eq + Send + Sync + Debug,
    {
        region
            .norm_sqs
            .iter()
            .map(|norm_sq| {
                debug_assert!(
                    norm_sq.is_some(),
                    "live term without a norm at the drop judge"
                );
                norm_sq.unwrap_or(f64::INFINITY)
            })
            .collect()
    }

    /// Whether this region is passed through unjudged on a skipped level: a
    /// multi-term intermediate region is, a single-term one is still judged.
    fn region_is_skipped(skip_multiterm_intermediate: bool, live_count: usize) -> bool {
        skip_multiterm_intermediate && live_count > 1
    }

    let mut grouped: BTreeMap<OutputKey, Vec<ButterflyOutcome<V>>> = BTreeMap::new();
    for outcome in outcomes {
        grouped
            .entry(outcome.child_key.clone())
            .or_default()
            .push(outcome);
    }
    let mut regions: Vec<RegionDropState<V>> = grouped
        .into_iter()
        .map(|(child_key, outcomes)| {
            Ok(RegionDropState {
                outcomes,
                budget_squared: volume.region_budget_squared(slot, &child_key)?,
                eps: f64::EPSILON,
                live_outcome_indices: Vec::new(),
                term_costs: Vec::new(),
                norm_sqs: Vec::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    if lanes.lane_count() <= 1 {
        let region_jobs: Vec<(Vec<ButterflyOutcome<V>>, f64)> = regions
            .into_iter()
            .map(|region| (region.outcomes, region.budget_squared))
            .collect();
        let judged = run_jobs_on_lanes(
            lanes,
            region_jobs,
            |(mut outcomes, budget_squared), session| {
                let live_count = outcomes.iter().filter(|o| o.value.is_some()).count();
                if !region_is_skipped(skip_multiterm_intermediate, live_count) {
                    drop_negligible_region_on_session(
                        &mut outcomes,
                        budget_squared,
                        options,
                        session,
                    )?;
                }
                Ok(outcomes)
            },
        )?;
        return Ok(judged.into_iter().flatten().collect());
    }

    // Stage 1: collect each live term's squared norm. Butterfly jobs already
    // measured it inline while the tree was hot on their lane
    // (`volume_norm_squared_on_session`), so only terms without a stored norm
    // need one dispatched here — typically none, which removes the second lane
    // fan-out over the trees this level just produced (#1794).
    // Each dispatched job carries the term's position in
    // `live_outcome_indices`, so a cached and a dispatched norm for the same
    // region land in the same canonical order.
    let mut term_jobs: Vec<(usize, usize, WorkCost, SubDomainTreeTN<V>)> = Vec::new();
    for (region_idx, region) in regions.iter_mut().enumerate() {
        let live_count = region.outcomes.iter().filter(|o| o.value.is_some()).count();
        if region_is_skipped(skip_multiterm_intermediate, live_count) {
            continue;
        }
        for outcome_idx in 0..region.outcomes.len() {
            let outcome = &mut region.outcomes[outcome_idx];
            let Some(value) = outcome.value.as_ref() else {
                continue;
            };
            if region.live_outcome_indices.is_empty() {
                region.eps = value
                    .scalar_kind()?
                    .map_or(f64::EPSILON, crate::subdomain_tree_tn::ScalarKind::epsilon);
            }
            let cost = WorkCost::of_subdomain(value);
            let stored_norm_squared = outcome.norm_squared.take();
            let position = region.live_outcome_indices.len();
            region.live_outcome_indices.push(outcome_idx);
            region.term_costs.push(cost);
            match stored_norm_squared {
                Some(norm_squared) => region.norm_sqs.push(Some(finite(norm_squared)?)),
                None => {
                    let Some(value) = outcome.value.take() else {
                        continue;
                    };
                    region.norm_sqs.push(None);
                    #[cfg(test)]
                    STAGE1_TERM_JOBS.with(|count| count.set(count.get() + 1));
                    term_jobs.push((region_idx, position, cost, value));
                }
            }
        }
    }
    if !term_jobs.is_empty() {
        let term_results = run_jobs_on_lanes_lpt(
            lanes,
            term_jobs,
            options.max_parallel_merges,
            |(_, _, cost, _)| *cost,
            |(region_idx, position, _, mut value), session| {
                let norm_sq = finite(value.norm_squared_on_session(session)?)?;
                Ok((region_idx, position, value, norm_sq))
            },
        )?;
        for (region_idx, position, value, norm_sq) in term_results {
            let region = &mut regions[region_idx];
            let Some(&outcome_idx) = region.live_outcome_indices.get(position) else {
                continue;
            };
            region.outcomes[outcome_idx].value = Some(value);
            region.norm_sqs[position] = Some(norm_sq);
        }
    }

    let mut undecided: Vec<(usize, f64)> = Vec::new();
    let mut pair_jobs: Vec<(usize, usize, usize)> = Vec::new();
    let mut fallback_regions: Vec<usize> = Vec::new();
    for (region_idx, region) in regions.iter_mut().enumerate() {
        // Every live term of a judged region holds a norm by now: it was either
        // cached inline by the butterfly job or filled in by the fan-out above.
        let norm_sqs = live_norm_sqs(region);
        match decide_stage1_drop(&norm_sqs, region.budget_squared, region.eps) {
            Stage1DropDecision::Drop(dropped_norm) => {
                apply_region_drop(
                    &mut region.outcomes,
                    dropped_norm,
                    options.compute_error_bound,
                )?;
            }
            Stage1DropDecision::Keep => {}
            Stage1DropDecision::Undecided { sum_norm } => {
                let k = region.live_outcome_indices.len();
                if k > MAX_PAIRWISE_GRAM_TERMS {
                    fallback_regions.push(region_idx);
                } else {
                    undecided.push((region_idx, sum_norm));
                    for i in 0..k {
                        for j in (i + 1)..k {
                            pair_jobs.push((region_idx, i, j));
                        }
                    }
                }
            }
        }
    }

    // Stage 2: evaluate pairwise inner products across all undecided regions in one LPT fan-out.
    if !pair_jobs.is_empty() {
        let pair_results = run_jobs_on_lanes_lpt(
            lanes,
            pair_jobs,
            options.max_parallel_merges,
            |&(region_idx, i, j)| {
                let region = &regions[region_idx];
                region.term_costs[i].add(region.term_costs[j])
            },
            |(region_idx, i, j), session| {
                let region = &regions[region_idx];
                let left = region.outcomes[region.live_outcome_indices[i]]
                    .value
                    .as_ref()
                    .ok_or_else(|| PartitionedTreeTNError::LaneFanOut {
                        message: "missing left term during pairwise volume-budget norm".to_string(),
                    })?;
                let right = region.outcomes[region.live_outcome_indices[j]]
                    .value
                    .as_ref()
                    .ok_or_else(|| PartitionedTreeTNError::LaneFanOut {
                        message: "missing right term during pairwise volume-budget norm"
                            .to_string(),
                    })?;
                #[cfg(test)]
                STAGE2_GRAM_INNERS.with(|count| count.set(count.get() + 1));
                let re = left.inner_real_on_session(right, session)?;
                if !re.is_finite() {
                    return Err(PartitionedTreeTNError::NonFiniteAdaptiveValue);
                }
                Ok(re)
            },
        )?;
        let mut offset = 0usize;
        for (region_idx, sum_norm) in undecided {
            let k = regions[region_idx].live_outcome_indices.len();
            let n_pairs = k * (k - 1) / 2;
            let cross_re = &pair_results[offset..offset + n_pairs];
            offset += n_pairs;
            let region = &mut regions[region_idx];
            let norm_sqs = live_norm_sqs(region);
            match decide_stage2_drop(
                &norm_sqs,
                cross_re,
                sum_norm,
                region.budget_squared,
                region.eps,
            ) {
                Stage2DropDecision::Drop(dropped_norm) => {
                    apply_region_drop(
                        &mut region.outcomes,
                        dropped_norm,
                        options.compute_error_bound,
                    )?;
                }
                Stage2DropDecision::Keep => {}
                Stage2DropDecision::Fallback => {
                    fallback_regions.push(region_idx);
                }
            }
        }
    }

    // Boundary fallback: exact sum + norm only for regions with `gram <= tol`,
    // within `tol` of `budget_squared`, or with `k > MAX_PAIRWISE_GRAM_TERMS`.
    if !fallback_regions.is_empty() {
        fallback_regions.sort_unstable();
        let fallback_norms = run_jobs_on_lanes_lpt(
            lanes,
            fallback_regions.clone(),
            options.max_parallel_merges,
            |&region_idx| {
                regions[region_idx]
                    .term_costs
                    .iter()
                    .copied()
                    .fold(WorkCost::ZERO, WorkCost::add)
            },
            |region_idx, session| {
                let refs: Vec<&SubDomainTreeTN<V>> = regions[region_idx]
                    .outcomes
                    .iter()
                    .filter_map(|outcome| outcome.value.as_ref())
                    .collect();
                exact_sum_norm_squared_on_session(&refs, options, session)
            },
        )?;
        for (region_idx, norm_squared) in fallback_regions.into_iter().zip(fallback_norms) {
            let region = &mut regions[region_idx];
            if norm_squared <= region.budget_squared {
                apply_region_drop(
                    &mut region.outcomes,
                    norm_squared.max(0.0).sqrt(),
                    options.compute_error_bound,
                )?;
            }
        }
    }

    Ok(regions
        .into_iter()
        .flat_map(|region| region.outcomes)
        .collect())
}

struct LevelAssembly<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    next: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    live_items: usize,
    additions: usize,
    compression_attempts: usize,
    compressions: usize,
    batch_regions: BTreeSet<OutputKey>,
    region_errors: Vec<(OutputKey, f64)>,
    had_empty_projection: bool,
    dropped_terms: usize,
}

fn assemble_level<V>(
    outcomes: Vec<ButterflyOutcome<V>>,
    counters: &mut MergeCounters,
) -> Result<LevelAssembly<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut next: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> = BTreeMap::new();
    let mut batch_regions: BTreeSet<OutputKey> = BTreeSet::new();
    let mut region_errors: BTreeMap<OutputKey, f64> = BTreeMap::new();
    let mut level_additions = 0usize;
    let mut level_compression_attempts = 0usize;
    let mut level_compressions = 0usize;
    let mut level_dropped_terms = 0usize;
    let mut had_empty_projection = false;
    for outcome in outcomes {
        counters.projections = checked_add(counters.projections, outcome.projections)?;
        counters.additions = checked_add(counters.additions, outcome.additions)?;
        counters.compression_attempts =
            checked_add(counters.compression_attempts, outcome.compression_attempts)?;
        counters.compressions = checked_add(counters.compressions, outcome.compressions)?;
        counters.max_transient_bond_dim = counters
            .max_transient_bond_dim
            .max(outcome.max_transient_bond_dim);
        level_additions = checked_add(level_additions, outcome.additions)?;
        level_compression_attempts =
            checked_add(level_compression_attempts, outcome.compression_attempts)?;
        level_compressions = checked_add(level_compressions, outcome.compressions)?;
        if let Some(dropped_norm) = outcome.dropped_region_norm {
            counters.dropped_terms = checked_add(counters.dropped_terms, 1)?;
            counters.dropped_error = finite(counters.dropped_error.hypot(dropped_norm))?;
            level_dropped_terms = checked_add(level_dropped_terms, 1)?;
        }
        batch_regions.insert(outcome.child_key.clone());
        if outcome.residual > 0.0 {
            let entry = region_errors
                .entry(outcome.child_key.clone())
                .or_insert(0.0);
            *entry = finite(*entry + outcome.residual)?;
        }
        if let Some(value) = outcome.value {
            next.entry(outcome.child_key)
                .or_default()
                .insert(outcome.parent_input, value);
        } else {
            had_empty_projection = true;
        }
    }
    let live_items: usize = next.values().map(BTreeMap::len).sum();
    Ok(LevelAssembly {
        next,
        live_items,
        additions: level_additions,
        compression_attempts: level_compression_attempts,
        compressions: level_compressions,
        batch_regions,
        region_errors: region_errors.into_iter().collect(),
        had_empty_projection,
        dropped_terms: level_dropped_terms,
    })
}

struct UniformRunSummary {
    scale: f64,
    absolute_tolerance: f64,
    application_error_bound: Option<f64>,
    error_bound: f64,
    output_depth: usize,
    applied_operator_count: usize,
    counters: MergeCounters,
    work_items_per_level: Vec<usize>,
    level_reports: Vec<MergeRefineLevelReport>,
}

fn finalize_uniform_result<V>(
    level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>>,
    geometry: &ScheduleGeometry,
    summary: UniformRunSummary,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let UniformRunSummary {
        scale,
        absolute_tolerance,
        application_error_bound,
        error_bound,
        output_depth,
        applied_operator_count,
        counters,
        work_items_per_level,
        level_reports,
    } = summary;
    let mut max_bond_dim = 0usize;
    let mut logical_parameters = 0usize;
    let mut grouped: BTreeMap<OutputKey, MergeRefineRegion<V>> = BTreeMap::new();
    for (region, items) in level {
        let output = geometry.output_projector(&region)?;
        for (input_key, value) in items {
            let input = geometry.input_projector(&input_key)?;
            max_bond_dim = max_bond_dim.max(value.max_bond_dim());
            logical_parameters = logical_parameters
                .checked_add(logical_parameter_count(&value)?)
                .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
            match grouped.entry(region.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(MergeRefineRegion::new(output.clone(), input, value));
                }
                Entry::Occupied(mut slot) => slot.get_mut().push(input, value),
            }
        }
    }
    let regions: Vec<MergeRefineRegion<V>> = grouped.into_values().collect();
    let term_count = regions.iter().map(|region| region.terms.len()).sum();
    let report = MergeRefineReport {
        reference_scale: scale,
        absolute_tolerance,
        error_bound,
        merge_policy: MergePolicy::Exact,
        application_error_bound,
        levels: level_reports,
        level_count: output_depth,
        applied_operator_count,
        additions: counters.additions,
        projections: counters.projections,
        dropped_terms: counters.dropped_terms,
        dropped_error: counters.dropped_error,
        compression_attempts: counters.compression_attempts,
        compressions: counters.compressions,
        work_items_per_level,
        peak_work_items: counters.peak_work_items,
        refined_regions: counters.refined_regions,
        stopped_regions: 0,
        pruned_regions: counters.pruned_regions,
        region_count: regions.len(),
        term_count,
        max_bond_dim,
        max_transient_bond_dim: counters.max_transient_bond_dim,
        logical_parameters,
    };
    Ok(MergeRefineResult { regions, report })
}

/// Schedule `operator` on `selection` as a fixed-output-layout uniform
/// butterfly transform (single-lane convenience wrapper).
///
/// Thin wrapper over [`schedule_merge_refine_uniform_on_lanes`] using a single
/// serial lane (`CpuEngine::serial()`), so serial and multi-lane runs share one
/// implementation and produce bit-identical results.
///
/// Stage 0 applies `operator` once per input patch and restricts each image to
/// its disjoint spectator cells. Levels `1..=output_depth` deterministically
/// drop one input bit and fix one output bit per active coordinate axis
/// (filtered by `options.merge_refine.output_regions` or
/// `options.output_regions_by_spectator` when set), so the
/// butterfly plan and target layout are unique and nothing is ever sized to an
/// unsplit network (`stopped_regions == 0`). Each butterfly sibling group is
/// summed in canonical `InputKey` order using the resolved
/// [`GroupSum::Exact`](crate::GroupSum::Exact) engine in `options.contraction`
/// within `options.contraction.group_sum_limit_bytes`.
///
/// Under [`OperatorApplication::Exact`] (`options.tolerance == None`), when
/// `options.truncation` sets a policy or bond cap, it bounds both Stage 0 leaf
/// operator application and each butterfly merge at `center`;
/// [`MergeRefineReport::error_bound`] reports only the accumulated butterfly
/// merge-level truncation error (`0.0` when no butterfly truncation runs or
/// when `options.compute_error_bound` is `false`), leaving Stage 0 leaf
/// truncation unmeasured (`application_error_bound == None` when Stage 0
/// truncates, `Some(0.0)` when untruncated). With
/// [`options.merge_budget`](UniformMergeRefineOptions::merge_budget) set to
/// [`MergeBudget::Volume`] the butterfly merges instead truncate against their
/// volume-weighted absolute budgets, drop negligible output regions, and leave
/// Stage 0 and the `max_bond_dim` cap of `options.truncation` unchanged; see
/// [`MergeBudget`].
///
/// Under [`OperatorApplication::Certified { share, memory_limit }`](OperatorApplication::Certified)
/// (chain preimages only, with `options.tolerance = Some(tolerance)`), the
/// global L2 allowance `A = max(atol, rtol * reference_scale)` is split
/// deterministically between Stage 0 and the butterfly merges:
///
/// - **Stage 0:** `share * A` is divided equally across the `N` executed leaves
///   (`leaf_budget <= share * A / N`, rounded down conservatively). Each leaf
///   runs certified application independently with `leaf_budget` and
///   `memory_limit`, and per-leaf proved bounds are summed in canonical patch
///   order into [`MergeRefineReport::application_error_bound`] as
///   `Some(app_bound)`.
/// - **Butterfly merges:** the remaining allowance
///   `M = remaining_budget(A, app_bound)` (carrying forward any unspent Stage 0
///   allowance) is split statically across active merge levels in L1, disjoint
///   output regions per level in L2, and `parent_input` sibling groups per
///   region in L1. When `options.truncation` is default, merges stay exact;
///   when `options.truncation` is set, each merge is checked against its job
///   allowance and falls back to allowance-bounded truncation if needed, so
///   `report().error_bound = app_bound + sum_t levels[t].error_bound <= A`
///   (with `application_error_bound == Some(app_bound)`).
///
/// For caller-owned parallel lanes, call
/// [`schedule_merge_refine_uniform_on_lanes`]. For adaptive error-budgeted
/// refinement, call [`super::schedule_merge_refine`].
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for
/// `options.axis_order != AxisOrder::Fused` ([`AxisOrder::Sequential`] is not
/// supported here), unsupported adaptive knobs
/// (`merge_policy != MergePolicy::Exact`, [`OperatorApplication::Measured`]),
/// invalid `Certified` options (`share` outside `(0, 1]`, missing/invalid
/// `tolerance`, `tolerance` set with `Exact`, `compute_error_bound == false`
/// with `Certified` merge truncation, non-chain preimage, or unreachable leaf
/// budget), invalid truncation/contraction/depth/region/coverage options, an
/// invalid `merge_budget` or `merge_budget_sites` combination,
/// [`PartitionedTreeTNError::ItemSitesNotSpectators`] or
/// [`PartitionedTreeTNError::InvalidItemSites`] when `merge_budget_sites`
/// names a selected site or one not projected by every preimage patch,
/// [`PartitionedTreeTNError::InvalidCenter`] when `center` is absent,
/// [`PartitionedTreeTNError::CertifiedMemoryLimit`] when a certified leaf
/// exceeds `memory_limit`,
/// [`PartitionedTreeTNError::RefinementTooLarge`] or
/// [`PartitionedTreeTNError::ResourceLimit`] when spectator or live item/term
/// limits are exceeded, [`PartitionedTreeTNError::GroupSumLimit`] when a
/// butterfly group sum exceeds `group_sum_limit_bytes`,
/// [`PartitionedTreeTNError::LaneFanOut`] when the single-lane executor fails,
/// and typed TreeTN or backend errors; see
/// [`schedule_merge_refine_uniform_on_lanes`] for the full list.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::{
///         schedule_merge_refine_uniform, ReconstructionTarget, SubsetOperatorOptions,
///         UniformMergeRefineOptions,
///     },
///     PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
/// use tensor4all_tensorbackend::CpuEngine;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let site = DynIndex::new_dyn(2);
/// let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense_compact(vec![site.clone()], vec![3.0, 4.0])?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), value)])?)?)
/// };
/// let preimage = ReconstructionTarget::from_partition(
///     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?, &mut CpuEngine::serial(),
/// )?;
/// let (internal_in, internal_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let mpo = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense_compact(
///         vec![internal_in.clone(), internal_out.clone()],
///         vec![1.0, 0.0, 0.0, 1.0],
///     )?],
///     vec![0usize],
/// )?;
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_in });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_out });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = schedule_merge_refine_uniform(
///     &preimage,
///     &0,
///     &operator,
///     std::slice::from_ref(&site),
///     &SubsetOperatorOptions { unitary: true },
///     &UniformMergeRefineOptions::default(),
/// )?;
/// assert_eq!(result.report().stopped_regions, 0);
/// assert_eq!(result.report().region_count, 2);
/// assert_eq!(result.report().error_bound, 0.0);
/// assert!((result.into_partition()?.norm()? - 5.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub fn schedule_merge_refine_uniform<V, OperatorV>(
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operator: &LinearOperator<IdxTensor, OperatorV>,
    selection: &[DynIndex],
    operator_options: &SubsetOperatorOptions,
    options: &UniformMergeRefineOptions<V>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut lanes = TenferroLanes::new(vec![CpuEngine::serial()]).map_err(|error| {
        PartitionedTreeTNError::LaneFanOut {
            message: format!("failed to create single-lane executor: {error}"),
        }
    })?;
    schedule_merge_refine_uniform_on_lanes(
        &mut lanes,
        preimage,
        center,
        operator,
        selection,
        operator_options,
        options,
        None,
    )
}

/// Schedule `operator` on `selection` as a fixed-output-layout uniform
/// butterfly transform in parallel on caller-owned scheduler `lanes`.
///
/// Stage 0 applies `operator` to every input patch independently in parallel on
/// `lanes` via explicit `Session` handles and restricts each image to its
/// disjoint spectator cells. Levels `1..=output_depth` deterministically drop
/// one input bit and fix one output bit per active axis (filtered by
/// `options.merge_refine.output_regions` or
/// `options.output_regions_by_spectator` when set), running every
/// `(spectator_cell, output_prefix, input_parent_key)` butterfly group as an
/// independent lane job with zero process-global backend re-entry.
///
/// The shared lane-engine precondition is documented on
/// [`MergeRefineOptions::max_parallel_leaf_applications`].
///
/// Results are bit-for-bit identical across lane counts (and identical to
/// [`schedule_merge_refine_uniform`]) when every lane runs a deterministic
/// serial engine (such as `CpuEngine::serial()`), and errors are reported in
/// canonical job order with cooperative cancellation of later jobs.
///
/// Under [`OperatorApplication::Exact`] (`options.tolerance == None`),
/// [`MergeRefineReport::error_bound`] reports only the accumulated butterfly
/// merge-level truncation error (`0.0` when no butterfly truncation runs or
/// when `options.compute_error_bound` is `false`); Stage 0 leaf application
/// truncation is unmeasured (`application_error_bound == None` when Stage 0
/// truncates, `Some(0.0)` when untruncated), so
/// `error_bound` can be `0.0` at `output_depth = Some(0)` even when Stage 0
/// truncates. With [`MergeBudget::Volume`] the butterfly merges truncate
/// against volume-weighted absolute budgets and drop negligible output regions;
/// see [`MergeBudget`] and
/// [`UniformMergeRefineOptions::merge_budget`].
///
/// Under [`OperatorApplication::Certified { share, memory_limit }`](OperatorApplication::Certified)
/// (chain preimages only, with `options.tolerance = Some(tolerance)`), the
/// global L2 allowance `A = max(atol, rtol * reference_scale)` is split
/// deterministically and independently of lane count or completion order:
///
/// - **Stage 0:** each of the `N` executed leaves is pre-assigned an equal
///   budget `leaf_budget <= share * A / N` (rounded down so the canonical sum
///   of `N` leaf bounds cannot overshoot `share * A`) and runs certified
///   application independently on its lane. Outcomes are restored to canonical
///   preimage patch order before summing per-leaf proved bounds into
///   [`MergeRefineReport::application_error_bound`] as `Some(app_bound)`.
/// - **Butterfly merges:** the remaining allowance
///   `M = remaining_budget(A, app_bound)` (carrying forward any unspent Stage 0
///   allowance) is split statically before spectator batching: equally in L1
///   across the `K` active merge levels, equally in L2 across the `R_t` planned
///   disjoint output regions per level, and equally in L1 across the `J_{t,s}`
///   planned `parent_input` sibling groups per output region. Because this
///   split depends only on `A`, canonical Stage 0 bounds, and static schedule
///   geometry (never on lane count or spectator batch sizes), serial and
///   multi-lane runs produce bit-identical results and reports. When
///   `options.truncation` is default, merges remain exact; when
///   `options.truncation` is set (`options.compute_error_bound` must be
///   `true`), each butterfly merge is bounded by its job budget (falling back
///   to allowance-bounded truncation when `options.truncation` would exceed
///   it), so `report().error_bound = app_bound + sum_t levels[t].error_bound <= A`
///   (with `application_error_bound == Some(app_bound)`).
///
/// `item_sites` controls how Stage 0 patches and butterfly jobs are bundled
/// into lane items:
/// - `None` keeps the routine's own grouping (one Stage 0 patch or butterfly
///   group per lane item), bit-identical to [`schedule_merge_refine_uniform`]
///   for any lane count.
/// - `Some(sites)` restricts `sites` to spectator projected sites carried by
///   every preimage patch and bundles jobs sharing the same projected values on
///   `sites` into one lane item, enumerated in deterministic sorted logical
///   order while preserving canonical job order within each item.
///
/// # Errors
///
/// Returns [`PartitionedTreeTNError::ItemSitesNotSpectators`] when `item_sites`
/// or `options.merge_budget_sites` names a transformed-axis (`selection`) site;
/// [`PartitionedTreeTNError::InvalidItemSites`] when either names a site
/// outside the layout or not projected by every preimage patch;
/// [`PartitionedTreeTNError::SiteIndexMismatch`] when an index of either has
/// a dimension different from the layout;
/// [`PartitionedTreeTNError::InvalidOptions`] when
/// `options.axis_order != AxisOrder::Fused` ([`AxisOrder::Sequential`] is not
/// supported here), when the shared lane-engine precondition is violated,
/// when `options.merge_refine.merge_policy` is not
/// [`MergePolicy::Exact`], when
/// `options.merge_refine.application` is [`OperatorApplication::Measured`],
/// when `options.tolerance` is set with [`OperatorApplication::Exact`] or
/// omitted/invalid with [`OperatorApplication::Certified`], for a `Certified`
/// `share` outside `(0, 1]`, when `compute_error_bound` is `false` with
/// `Certified` merge truncation, when `Certified` is requested on a non-chain
/// preimage or a leaf cannot meet its budget at full rank,
/// for invalid truncation or contraction options, an invalid
/// [`MergeBudget::Volume`] (with [`OperatorApplication::Certified`], or a
/// negative or non-finite `cutoff` or `reference_norm_squared`, or a zero
/// whole-output reference), `options.merge_budget_sites` set without
/// [`MergeBudget::Volume`], with `reference_norm_squared`, or on a preimage
/// built by [`ReconstructionTarget::from_subset_operator`], a non-binary or
/// empty selection, an `output_depth` above the longest coordinate group, invalid
/// `coordinate_groups`, `output_regions`, or `output_regions_by_spectator`
/// (including setting both `output_regions` and `output_regions_by_spectator`,
/// or a spectator key constraining selected axes), `max_work_items` below the
/// input-leaf count, or a preimage whose leaves do not satisfy
/// `options.merge_refine.coverage`; [`PartitionedTreeTNError::InvalidCenter`]
/// when `center` is absent from the preimage topology;
/// [`PartitionedTreeTNError::CertifiedMemoryLimit`] when a certified leaf
/// exceeds `memory_limit`;
/// [`PartitionedTreeTNError::RefinementTooLarge`] when spectator refinement
/// exceeds `max_work_items` or `max_terms`;
/// [`PartitionedTreeTNError::ResourceLimit`] when live work items or retained
/// terms exceed their limits (under spectator-group batching, `value` is the
/// accumulated per-level count at the batch that tripped the limit; batches
/// are sized for `min(max_parallel_merges, lane count)` concurrent jobs, so
/// `value` can differ between lane counts and caps), or when an
/// exact zip-up block on a non-chain tree
/// exceeds `2^28` elements; [`PartitionedTreeTNError::GroupSumLimit`] when a
/// butterfly group's estimated exact sum exceeds
/// `options.contraction.group_sum_limit_bytes`;
/// [`PartitionedTreeTNError::LaneFanOut`] when the lane executor fails; and
/// typed TreeTN or backend errors from operator binding, fusion, application,
/// projection, summation, truncation, or residual norm evaluation.
///
/// # Examples
///
/// ```
/// use std::{collections::HashMap, num::NonZeroUsize};
/// use hataori_tenferro::TenferroLanes;
/// use tenferro_cpu::CpuEngine;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::{
///         schedule_merge_refine_uniform_on_lanes, MergeRefineResult, ReconstructionTarget,
///         SubsetOperatorOptions, UniformMergeRefineOptions,
///     },
///     PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let site = DynIndex::new_dyn(2);
/// let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense_compact(vec![site.clone()], vec![3.0, 4.0])?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), value)])?)?)
/// };
/// let preimage = ReconstructionTarget::from_partition(
///     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?, &mut CpuEngine::serial(),
/// )?;
/// let (internal_in, internal_out) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// let mpo = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense_compact(
///         vec![internal_in.clone(), internal_out.clone()],
///         vec![1.0, 0.0, 0.0, 1.0],
///     )?],
///     vec![0usize],
/// )?;
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_in });
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_out });
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
/// let mut lanes = TenferroLanes::new(vec![CpuEngine::serial(), CpuEngine::serial()])?;
///
/// let mut run = |options: &UniformMergeRefineOptions<usize>| {
///     schedule_merge_refine_uniform_on_lanes(
///         &mut lanes,
///         &preimage,
///         &0,
///         &operator,
///         std::slice::from_ref(&site),
///         &SubsetOperatorOptions { unitary: true },
///         options,
///         None,
///     )
/// };
/// let result = run(&UniformMergeRefineOptions::default())?;
/// assert_eq!(result.report().stopped_regions, 0);
/// assert_eq!(result.report().region_count, 2);
/// assert_eq!(result.report().error_bound, 0.0);
///
/// // One butterfly merge at a time: the same tensors, bit for bit.
/// let capped = run(&UniformMergeRefineOptions {
///     max_parallel_merges: NonZeroUsize::new(1),
///     ..Default::default()
/// })?;
/// let dense = |result: &MergeRefineResult<usize>| -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
///     let mut values = Vec::new();
///     for (_, terms) in result.regions() {
///         for term in terms {
///             values.push(term.data().to_dense()?.dense_host_values::<f64>()?);
///         }
///     }
///     Ok(values)
/// };
/// assert_eq!(dense(&capped)?, dense(&result)?);
/// assert_eq!(format!("{:?}", capped.report()), format!("{:?}", result.report()));
/// assert!((result.into_partition()?.norm()? - 5.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // INVARIANT: mirrors schedule_merge_refine_uniform with lanes and item_sites added.
pub fn schedule_merge_refine_uniform_on_lanes<V, OperatorV>(
    lanes: &mut TenferroLanes,
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operator: &LinearOperator<IdxTensor, OperatorV>,
    selection: &[DynIndex],
    operator_options: &SubsetOperatorOptions,
    options: &UniformMergeRefineOptions<V>,
    item_sites: Option<&[DynIndex]>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    ensure_serial_cpu_lanes(lanes, "schedule_merge_refine_uniform_on_lanes")?;
    let plan = validate_uniform_plan(preimage, selection, options, item_sites)?;
    if plan.is_empty {
        let absolute_tolerance = match plan.application {
            UniformApplication::Exact => 0.0,
            UniformApplication::Certified { tolerance, .. } => {
                absolute_allowance(tolerance, preimage.reference_scale())?
            }
        };
        return Ok(empty_uniform_result(
            preimage.reference_scale(),
            absolute_tolerance,
        ));
    }
    let SubsetOperatorPlan {
        target,
        input_pairs,
        output_pairs,
    } = ReconstructionTarget::plan_subset_operator(preimage, operator, selection)?;
    // Run term materialization, operator node fusion, and optional norm on
    // lane 0's explicit session so no call ever enters the process-global
    // backend.
    let mut prep_outcomes = run_jobs_on_lanes(lanes, vec![()], |(), session| {
        preimage.prepare_subset_operator_on_session(
            center,
            operator,
            &target,
            operator_options,
            session,
        )
    })?;
    let Some(PreparedSubsetOperator {
        terms,
        operator: fused_operator,
        amplification,
    }) = prep_outcomes.pop()
    else {
        return Err(PartitionedTreeTNError::LaneFanOut {
            message: "operator preparation on lane 0 produced no result".to_string(),
        });
    };
    let centers = match plan.application {
        UniformApplication::Exact => {
            ReconstructionTarget::validate_exact_zipup_centers(&terms, &fused_operator)?
        }
        UniformApplication::Certified { .. } => {
            // INVARIANT: validate chain topology on every materialized leaf's
            // `term.data().site_index_network()` — the exact `TreeTN` topology
            // passed to `apply_linear_operator_certified_to_indices_on_session`
            // in Stage 0 — rather than only `preimage.network`, so every leaf
            // (including leaves pruned by `output_regions_by_spectator`) is
            // validated on the exact object that certified apply checks.
            for term in &terms {
                if !is_chain_network(term.data().site_index_network()) {
                    return Err(certified_failure(
                        CertifiedApplyError::UnsupportedTopology {
                            reason:
                                "the state is not a chain; certified application supports chains only"
                                    .into(),
                        },
                    ));
                }
            }
            vec![None; terms.len()]
        }
    };
    let scale = finite(amplification * preimage.reference_scale())?;

    let stage0_jobs = build_stage0_jobs(terms, centers, &plan.geometry, &plan.filter)?;
    let applied_operator_count = stage0_jobs.len();
    let (allowance, stage0_mode) = match plan.application {
        UniformApplication::Exact => (0.0, Stage0Mode::Exact(&options.truncation)),
        UniformApplication::Certified {
            share,
            memory_limit,
            tolerance,
        } => {
            let allowance = absolute_allowance(tolerance, scale)?;
            let stage0_allowance = finite(share * allowance)?;
            let leaf_budget = equal_l1_share(stage0_allowance, applied_operator_count);
            (
                allowance,
                Stage0Mode::Certified(
                    CertifiedApplyOptions::new(leaf_budget).with_memory_limit(memory_limit),
                ),
            )
        }
    };
    let stage0_binding = SubsetTermBinding {
        operator: &fused_operator,
        input_pairs: &input_pairs,
        output_pairs: &output_pairs,
        selection,
    };
    let stage0_groups = group_jobs_by_item_sites(
        stage0_jobs,
        plan.resolved_item_sites.as_deref(),
        |job, resolved| item_group_key(job.term.projector(), resolved),
    )?;
    let stage0_outcomes: Vec<Stage0Outcome<V>> = run_jobs_on_lanes_lpt(
        lanes,
        stage0_groups,
        options.merge_refine.max_parallel_leaf_applications,
        |group| {
            group.iter().fold(WorkCost::ZERO, |acc, job| {
                acc.add(WorkCost::of_subdomain(&job.term))
            })
        },
        |group, session| {
            group
                .into_iter()
                .map(|job| {
                    execute_stage0_job_on_session(
                        job,
                        &stage0_binding,
                        &plan.geometry,
                        stage0_mode,
                        session,
                    )
                })
                .collect::<Result<Vec<_>>>()
        },
    )?
    .into_iter()
    .flatten()
    .collect();

    let mut level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> = BTreeMap::new();
    let mut normalization_projections = 0usize;
    let mut application_error = 0.0_f64;
    // INVARIANT: `run_jobs_on_lanes_lpt` restores `stage0_outcomes` into
    // canonical preimage patch order, so summing per-leaf bounds here is
    // independent of lane count and LPT dispatch order.
    for out in stage0_outcomes {
        application_error = finite(application_error + out.application_error)?;
        normalization_projections =
            checked_add(normalization_projections, out.normalization_projections)?;
        for (output_key, input_key, value) in out.entries {
            level
                .entry(output_key)
                .or_default()
                .insert(input_key, value);
        }
    }
    if matches!(plan.application, UniformApplication::Certified { .. })
        && application_error > allowance
    {
        return Err(invalid(
            "the certified application error exceeds the global allowance; relax the tolerance or reduce the number of patches",
        ));
    }
    let max_input_depth = level
        .values()
        .flat_map(|items| items.keys())
        .flat_map(|key| key.iter().map(|&(depth, _)| depth))
        .max()
        .unwrap_or(0);
    let max_target_output_depth = plan.filter.max_target_depth();
    let level_schedule = LevelSchedule::new(
        plan.output_depth,
        options.stop_at_output_regions,
        max_input_depth,
        max_target_output_depth,
    );
    let total_levels = level_schedule.total_levels;
    let merge_allowance_plan = match plan.application {
        UniformApplication::Exact => None,
        UniformApplication::Certified { .. } => {
            let merge_allowance = remaining_budget(allowance, application_error);
            Some(plan_merge_allowances(
                &plan.geometry,
                level_schedule,
                options.merge_refine.output_split_depth,
                options.stop_at_output_regions,
                &plan.filter,
                &level,
                merge_allowance,
            )?)
        }
    };
    // Volume merge budgets need only a-priori references: the caller-supplied
    // reference squared norm, or the pinned reference scale squared. No pass
    // over the total output happens mid-schedule; the volume shares come from
    // the schedule geometry and the Stage 0 trees.
    let volume_plan = match (&plan.application, options.merge_budget) {
        (
            UniformApplication::Exact,
            MergeBudget::Volume {
                cutoff,
                reference_norm_squared,
            },
        ) => {
            let groups = match &plan.resolved_budget_sites {
                None => {
                    let reference = match reference_norm_squared {
                        Some(value) => value,
                        None => {
                            let pinned = finite(scale * scale)?;
                            if !pinned.is_finite() || pinned <= 0.0 {
                                return Err(invalid(
                                    "MergeBudget::Volume needs a positive reference squared norm, but the pinned reference scale is zero; pass reference_norm_squared explicitly",
                                ));
                            }
                            pinned
                        }
                    };
                    VolumeBudgetGroups::whole_output(
                        plan.geometry.spectators.len(),
                        finite(cutoff * reference)?,
                    )
                }
                Some(resolved) => VolumeBudgetGroups::per_budget_site_cell(
                    preimage,
                    &plan.geometry,
                    resolved,
                    amplification,
                    cutoff,
                )?,
            };
            Some(plan_merge_volume_budgets(
                &plan.geometry,
                level_schedule,
                options.merge_refine.output_split_depth,
                options.stop_at_output_regions,
                &plan.filter,
                &level,
                &groups,
            )?)
        }
        _ => None,
    };

    let stage0_live_items: usize = level.values().map(BTreeMap::len).sum();
    let stage0_pruned_spectators = (0..plan.geometry.spectators.len())
        .filter(|&group| !plan.filter.spectator_is_wanted(group))
        .count();
    let mut counters = MergeCounters {
        peak_work_items: stage0_live_items,
        projections: normalization_projections,
        pruned_regions: stage0_pruned_spectators,
        ..MergeCounters::default()
    };
    let mut work_items_per_level = vec![0usize; total_levels + 1];
    work_items_per_level[0] = stage0_live_items;
    let mut level_additions = vec![0usize; total_levels];
    let mut level_compression_attempts = vec![0usize; total_levels];
    let mut level_compressions = vec![0usize; total_levels];
    let mut level_dropped_terms = vec![0usize; total_levels];
    let mut level_region_errors: Vec<Vec<f64>> = vec![Vec::new(); total_levels];

    let final_level = if total_levels == 0 {
        level
    } else {
        // Stream independent spectator groups in contiguous batches sized by
        // each spectator's estimated peak filtered work across levels, so
        // non-uniform filters (such as triangular regions) pack small
        // spectators together until every level feeds each lane several
        // independent butterfly jobs, while the per-level ceiling keeps one
        // level from growing unbounded. "Each lane" counts only the jobs that
        // can run at once, so `max_parallel_merges` shrinks the batches too.
        let mut pending_spectators: Vec<(OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>)> =
            level.into_iter().collect();
        let mut pending_work: Vec<Vec<usize>> = pending_spectators
            .iter()
            .map(|(key, items)| {
                estimate_spectator_level_work(
                    &plan.geometry,
                    level_schedule,
                    options.merge_refine.output_split_depth,
                    options.stop_at_output_regions,
                    &plan.filter,
                    key.spectator,
                    items.keys(),
                )
            })
            .collect();
        let lane_budget =
            spectator_batch_lane_budget(lanes.lane_count(), options.max_parallel_merges);

        let mut merge_plan_verifier = merge_allowance_plan.as_ref().map(MergePlanVerifier::new);
        let mut assembled_final: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> =
            BTreeMap::new();
        while !pending_spectators.is_empty() {
            let take = next_spectator_batch_len(&pending_work, lane_budget);
            #[cfg(test)]
            SPECTATOR_BATCHES.with(|batches| batches.borrow_mut().push((lane_budget, take)));
            pending_work.drain(..take);
            let mut batch_level: BTreeMap<OutputKey, BTreeMap<InputKey, SubDomainTreeTN<V>>> =
                pending_spectators.drain(..take).collect();
            if let Some(verifier) = &mut merge_plan_verifier {
                verifier.record_spectator_batch(batch_level.keys().map(|key| key.spectator))?;
            }

            for (level_index, level_work_items) in
                work_items_per_level.iter_mut().enumerate().skip(1)
            {
                let slot = level_index - 1;
                // Intermediate multi-term regions are passed through unjudged, so
                // they must not be probed for a volume norm either: measuring one
                // canonicalizes the tree and can fail (e.g. a non-finite value that
                // the final merge would cancel), which the unjudged pass-through
                // never did.
                let skip_multiterm_intermediate = skips_multiterm_intermediate(
                    options.stop_at_output_regions,
                    slot,
                    total_levels,
                );
                let probe_volume_norm = volume_plan.is_some() && !skip_multiterm_intermediate;
                let jobs = build_level_jobs(
                    std::mem::take(&mut batch_level),
                    &plan.geometry,
                    level_index,
                    level_schedule,
                    options.merge_refine.output_split_depth,
                    options.stop_at_output_regions,
                    &plan.filter,
                    &mut counters,
                )?;
                let budgeted_jobs: Vec<(ButterflyJob<V>, MergeBudgetMode)> =
                    if let Some(verifier) = &mut merge_plan_verifier {
                        let budgets = verifier.prepare_level_budgets(slot, &jobs)?;
                        jobs.into_iter()
                            .zip(budgets)
                            .map(|(job, budget)| (job, MergeBudgetMode::Certified { budget }))
                            .collect()
                    } else if let Some(volume) = &volume_plan {
                        jobs.into_iter()
                            .map(|job| {
                                let budget_squared = volume.job_budget_squared(
                                    slot,
                                    &job.child_key,
                                    &job.parent_input,
                                )?;
                                Ok((job, MergeBudgetMode::Volume { budget_squared }))
                            })
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        jobs.into_iter()
                            .map(|job| (job, MergeBudgetMode::Exact))
                            .collect()
                    };
                let level_groups = group_jobs_by_item_sites(
                    budgeted_jobs,
                    plan.resolved_item_sites.as_deref(),
                    |(job, _), resolved| {
                        item_group_key(&plan.geometry.spectators[job.child_key.spectator], resolved)
                    },
                )?;
                let outcomes: Vec<ButterflyOutcome<V>> = run_jobs_on_lanes_lpt(
                    lanes,
                    level_groups,
                    options.max_parallel_merges,
                    |group| {
                        group.iter().fold(WorkCost::ZERO, |acc, (job, _)| {
                            acc.add(WorkCost::sum_subdomains(job.siblings.iter()))
                        })
                    },
                    |group, session| {
                        group
                            .into_iter()
                            .map(|(job, budget_mode)| {
                                execute_butterfly_job_on_session(
                                    job,
                                    center,
                                    options,
                                    budget_mode,
                                    probe_volume_norm,
                                    session,
                                )
                            })
                            .collect::<Result<Vec<_>>>()
                    },
                )?
                .into_iter()
                .flatten()
                .collect();
                let outcomes = match &volume_plan {
                    Some(volume) => drop_negligible_regions_on_lanes(
                        lanes,
                        outcomes,
                        volume,
                        slot,
                        skip_multiterm_intermediate,
                        options,
                    )?,
                    None => outcomes,
                };
                let assembled = assemble_level(outcomes, &mut counters)?;
                if let Some(verifier) = &mut merge_plan_verifier {
                    verifier.record_level_regions(
                        slot,
                        &assembled.batch_regions,
                        &assembled.region_errors,
                        assembled.had_empty_projection,
                    )?;
                }
                *level_work_items = checked_add(*level_work_items, assembled.live_items)?;
                let total_live = *level_work_items;
                if total_live > options.merge_refine.max_work_items {
                    return Err(PartitionedTreeTNError::ResourceLimit {
                        operation: "uniform merge-refine scheduling",
                        limit: "max_work_items",
                        value: total_live,
                    });
                }
                if total_live > options.merge_refine.max_terms {
                    return Err(PartitionedTreeTNError::ResourceLimit {
                        operation: "uniform merge-refine scheduling",
                        limit: "max_terms",
                        value: total_live,
                    });
                }
                counters.peak_work_items = counters.peak_work_items.max(total_live);
                level_additions[slot] = checked_add(level_additions[slot], assembled.additions)?;
                level_compression_attempts[slot] = checked_add(
                    level_compression_attempts[slot],
                    assembled.compression_attempts,
                )?;
                level_compressions[slot] =
                    checked_add(level_compressions[slot], assembled.compressions)?;
                level_dropped_terms[slot] =
                    checked_add(level_dropped_terms[slot], assembled.dropped_terms)?;
                level_region_errors[slot]
                    .extend(assembled.region_errors.into_iter().map(|(_, err)| err));
                batch_level = assembled.next;
            }
            assembled_final.extend(batch_level);
        }
        if let Some(verifier) = &merge_plan_verifier {
            verifier.finish()?;
        }
        assembled_final
    };

    let mut level_reports = Vec::with_capacity(total_levels);
    let mut merge_error_bound = 0.0_f64;
    let mut remaining = merge_allowance_plan
        .as_ref()
        .map_or(0.0, |allowance_plan| allowance_plan.merge_allowance);
    for slot in 0..total_levels {
        let level_error_bound = level_region_errors[slot]
            .iter()
            .try_fold(0.0_f64, |total, &region_err| {
                finite(total.hypot(region_err))
            })?;
        merge_error_bound = finite(merge_error_bound + level_error_bound)?;
        let (allocated_error, remaining_before, remaining_after, budget_spent, unused_allocation) =
            if let Some(allowance_plan) = &merge_allowance_plan {
                let allocated = allowance_plan
                    .level_allocations
                    .get(slot)
                    .copied()
                    .ok_or_else(|| {
                        invalid("missing certified merge level allocation for executed level")
                    })?;
                if level_error_bound > allocated {
                    return Err(invalid(
                        "certified butterfly merge level error exceeded its planned level allowance",
                    ));
                }
                let before = remaining;
                let spent = level_error_bound;
                remaining = finite((before - spent).max(0.0))?;
                let unused = finite((allocated - level_error_bound).max(0.0))?;
                (allocated, before, remaining, spent, unused)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };
        // The volume budget splits each budget group's per-level total
        // `cutoff · ‖F_g‖²` over the group's planned regions of the level. It
        // is a squared discarded-weight quantity, so it is reported apart from
        // the L2 allowance fields.
        let allocated_error_squared = volume_plan
            .as_ref()
            .and_then(|volume| volume.level_budgets_squared.get(slot).copied())
            .unwrap_or(0.0);
        level_reports.push(MergeRefineLevelReport {
            level: slot + 1,
            merging_levels_left: None,
            allocated_error,
            allocated_error_squared,
            error_bound: level_error_bound,
            remaining_before,
            remaining_after,
            budget_spent,
            unused_allocation,
            additions: level_additions[slot],
            compression_attempts: level_compression_attempts[slot],
            compressions: level_compressions[slot],
            dropped_terms: level_dropped_terms[slot],
            ..Default::default()
        });
    }
    let total_error_bound = finite(application_error + merge_error_bound)?;
    if let Some(allowance_plan) = &merge_allowance_plan {
        if merge_error_bound > allowance_plan.merge_allowance || total_error_bound > allowance {
            return Err(invalid(
                "certified uniform merge-refine error bound exceeded the global allowance",
            ));
        }
    }

    finalize_uniform_result(
        final_level,
        &plan.geometry,
        UniformRunSummary {
            scale,
            absolute_tolerance: allowance,
            application_error_bound: if matches!(
                options.merge_refine.application,
                OperatorApplication::Certified { .. }
            ) {
                Some(application_error)
            } else if options.is_truncating() && applied_operator_count > 0 {
                None
            } else {
                Some(0.0)
            },
            error_bound: total_error_bound,
            output_depth: total_levels,
            applied_operator_count,
            counters,
            work_items_per_level,
            level_reports,
        },
    )
}

#[cfg(test)]
mod tests;
