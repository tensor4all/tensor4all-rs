//! Level-coupled input merging and output refinement for patched subset QFT.
//!
//! The greedy [`reconstruct`](super::reconstruct) engine reduces a whole output
//! domain before it considers splitting it. The Fourier-specific schedule here
//! interleaves the two complementary directions instead: it merges input dyadic
//! siblings one bit at a time while it fixes output prefix bits, and it restricts
//! every contribution to its child region *before* adding, so a sum over the whole
//! output domain is never assembled on a refining trajectory. A rank goal also merges
//! a region at its own prefix to decide whether to split at all, so a region that
//! stops can consolidate the whole output domain there.
//!
//! A work item represents `P_B F_selected P_A w` for one input dyadic region `A`
//! and one output prefix region `B`. The input regions form a dyadic prefix code
//! over the selected indices, so their depths may differ. The deepest regions
//! merge first: after level `t` no item fixes more than `D - t` input bits on an
//! axis whose deepest leaf fixes `D`, and a shallower item waits unchanged until
//! its neighbours have merged up to its depth. A genuine sibling pair is summed,
//! and a leaf whose sibling is absent keeps its own region, which is already the
//! union of its subtree. For a uniform input partition of depth `d`, level `t`
//! merges the constraint on `k_(d-t+1)` and fixes `r_t`.
//! Input significance is `[k1, ..., kd]` in the operator's node order, while
//! frequency significance `r_j` is carried by the selected position that
//! previously carried `k_(d+1-j)`, matching the subset-operator output placement
//! (no bit-reversal permutation is applied). Spectator indices are unchanged.
//!
//! The trajectory is deterministic. Its leaf applications may run on caller-owned
//! lanes. With a lane executor, a [`MergePolicy::Tolerance`] level whose regions
//! need no adaptive probe (every eligible axis is forced by `output_split_depth`,
//! or no axis is left to refine) also batches its sibling-pair jobs across the
//! level. In a `Tolerance` level with an adaptive probe the regions run in order,
//! and the candidates of one region share the lanes; other merge-refine work
//! remains serial on one lane. It applies the complete transform
//! once per input leaf, keeps each region's retained terms as an explicit
//! superposition, compresses a merged item only against a measured residual that
//! fits that item's share of the global allowance, and drops a contribution only
//! when its measured norm also fits that share. Every component is recorded once, at
//! the level and region where it was measured, so the reported bound does not grow
//! with the number of refined regions.
//!
//! [`MergeRefineOptions::output_regions`] names the output regions the caller
//! needs, as a static list of [`OutputRegion`] bit prefixes. `None` (the default)
//! computes every region at the requested output
//! depth, and `Some(regions)` prunes a child prefix that intersects none of them
//! before it is restricted, merged or kept, mirroring how
//! [`MergeRefineOptions::coverage`] decides which input leaves are present. The
//! retained output is then limited to those regions, and the reported bound
//! covers the computed regions only; [`MergeRefineReport::pruned_regions`] counts
//! the children the selection cut, separately from the bound. The counters do not shrink the same way:
//! they count the work that is executed, and the operator is still applied over
//! the whole output domain once per input leaf (and, with a rank goal, probes are
//! accumulated before a child is discarded), so `applied_operator_count` and the
//! first `work_items_per_level` entries stay at the unselected schedule's values.
//!
//! With [`MergePolicy::Exact`] the trajectory is uniform
//! and exact: every region is refined down to the requested depth and
//! [`MergeRefineReport::error_bound`] stays zero. With a rank goal it becomes
//! adaptive and decides each axis of a region on its own. A region is first merged
//! without splitting, and it stops on every axis as soon as that candidate fits the
//! goal. A candidate above the goal refines an axis only when that axis' children
//! store no more parameters in total than the candidate they replace, because a split
//! keeps one region per output child and a projected child still keeps every output
//! site axis, so a rank drop by one is not a gain. A stopped axis keeps its shorter
//! prefix for good while the region's other axes keep refining and its input siblings
//! keep merging on every axis, so a level splits into `2^(refining axes)` children
//! instead of `2^(coordinate axes)`. A region whose axes have all stopped keeps its
//! output key and continues merging its input siblings on every later level, so it
//! still consolidates the input prefixes it held instead of freezing them. A merged
//! pair is combined whenever the result fits the goal or lowers the
//! bond dimension, so a rank-one object is not forced into a preset output tiling.
//! [`MergePolicy::Tolerance`] probes every eligible axis without a rank gate,
//! choosing minimum logical storage among the unsplit, single-axis, and joint
//! candidates. Its absolute allocations combine disjoint regions in L2 and
//! carry unused allowance between potentially merging levels; see
//! [`MergeRefineLevelReport`]. The session API processes candidates serially. With
//! caller-owned lanes, a level without adaptive probes batches its candidates'
//! sibling-pair jobs across the level while preserving the canonical fold and
//! accounting order. A level with an adaptive single-axis or joint probe takes its
//! regions in order and merges the candidates of one region together: first the
//! unsplit one, then all single-axis probes, then the joint probe if it is needed.
//! The single-axis probes of a region are then live at the same time.
//! A merged or unpaired contribution is dropped only when
//! its measured norm fits its share of the global allowance, and that norm stays in
//! the report. One or more coordinate axes may be transformed in one synchronized
//! level, and the input and output of a selection are always the same indices: this
//! module never pads a space or changes a transform length.

use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    fmt::Debug,
    hash::Hash,
    num::NonZeroUsize,
};

use tensor4all_core::IdxTensor;
use tensor4all_tensorbackend::{explicit::Session, ExecutionEngine};
use tensor4all_treetn::{ApplyOptions, CertifiedApplyOptions, LinearOperator};

use super::application::{validate_isometric_options, LeafApplication};
use super::engine::{
    checked_add, ensure_untracked_tree, host_session, parameter_count, MergeExecution,
};
use super::{
    absolute_allowance, finite, invalid, single_term_partition, validate_tolerance,
    ReconstructionTarget, ReconstructionTolerance, SubsetOperatorOptions,
};
use crate::patching::logical_parameter_count;
use crate::projector::index::has_overlapping_pair;
use crate::{
    DynIndex, PartitionedTreeTN, PartitionedTreeTNError, Projector, Result, SubDomainTreeTN,
};

/// Pair-merging policy for [`schedule_merge_refine`].
///
/// `Exact` preserves direct sums; `RankGoal` uses a soft rank target, while
/// `Tolerance` chooses ranks and output splits from the global error allowance.
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::MergePolicy;
/// let goal = MergePolicy::RankGoal(8_usize.try_into()?);
/// assert_ne!(goal, MergePolicy::Exact);
/// assert_eq!(MergePolicy::default(), MergePolicy::Exact);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MergePolicy {
    /// Preserve exact sums and refine uniformly to the requested output depth.
    #[default]
    Exact,
    /// Adapt output refinement toward this positive, soft maximum bond dimension.
    /// Accuracy takes precedence; retained bonds may exceed the goal.
    RankGoal(NonZeroUsize),
    /// Compress within absolute shares of the global tolerance and choose the
    /// smallest-storage affordable split, without a rank target.
    /// Split probes that exceed work, term or child-planning limits are rejected;
    /// the unsplit baseline must fit. Other probe errors are returned to the caller.
    Tolerance,
}

impl MergePolicy {
    fn rank_goal(self) -> Option<usize> {
        match self {
            Self::RankGoal(goal) => Some(goal.get()),
            Self::Exact | Self::Tolerance => None,
        }
    }
}

/// Output-refinement depth, resource limits, and pair-merging policy for
/// [`schedule_merge_refine`].
///
/// This type selects no numerical accuracy of its own: [`ReconstructionTolerance`]
/// carries the global L2 allowance, and the rank goal is soft, so it never
/// overrides that allowance.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{
///     CoverageContract, MergePolicy, MergeRefineOptions, OperatorApplication,
/// };
/// let options = MergeRefineOptions::<usize>::default();
/// assert_eq!(options.output_depth, None);
/// assert_eq!(options.output_split_depth, None);
/// assert_eq!(options.max_work_items, 4096);
/// assert_eq!(options.max_terms, 1 << 20);
/// assert_eq!(options.merge_policy, MergePolicy::Exact);
/// assert_eq!(options.coverage, CoverageContract::Complete);
/// assert!(options.output_regions.is_none());
/// assert!(matches!(options.application, OperatorApplication::Exact));
/// ```
#[derive(Debug, Clone)]
pub struct MergeRefineOptions<V> {
    /// Maximum executed level, at most the longest coordinate group. `None`
    /// (default) executes that full depth. `Exact` refines every selected bit;
    /// the other policies may stop output axes earlier while input merges continue.
    /// An explicit early stop can retain overlapping input-prefix terms in a region.
    pub output_depth: Option<usize>,
    /// Maximum live work items, default `4096`. A limit below the number of
    /// present input leaves is rejected before any operator is applied, and every
    /// level is checked as well, because unequal leaf depths let the live item
    /// count grow with the number of refined regions. Differing spectator
    /// constraints are refined into disjoint cells before tensor operations; both
    /// the varying-coordinate grid and the refined leaf count obey this limit.
    /// In tolerance mode this also bounds the output-key metadata of any one
    /// candidate before tensor work. Its retained work-item count is checked
    /// after restriction, so empty input contributions consume no retained slots.
    pub max_work_items: usize,
    /// Pair compression and output refinement, default [`MergePolicy::Exact`].
    ///
    /// `RankGoal` preserves the soft-goal schedule. Choose `Tolerance` when the
    /// required rank is unknown: every eligible axis is probed and the smallest
    /// affordable representation wins. Each accepted residual is measured against
    /// an absolute share of [`ReconstructionTolerance`]. The approximation bound
    /// never overrides work/term limits. When in doubt, use `Exact` for reference
    /// calculations and `Tolerance` with an explicit nonzero tolerance for compression.
    pub merge_policy: MergePolicy,
    /// Maximum retained terms across live regions, default `1 << 20`. The
    /// adaptive merge policy can keep operands separate, so this bounds that
    /// growth and returns a resource-limit error instead of exceeding the budget.
    /// Tolerance candidates count actual terms after restriction and merging;
    /// empty children do not reserve terms merely because their keys were planned.
    pub max_terms: usize,
    /// Explicit coordinate axes, default `None`.
    ///
    /// `None` treats `selection` as one axis whose output placement reverses its
    /// input order, which is the one-axis subset-operator convention. `Some(groups)`
    /// supplies the axes explicitly: the groups must assign every selected index
    /// exactly once, each group must list the same indices as its inputs and
    /// outputs, and a level advances every non-exhausted axis by one bit, so two
    /// axes combine four input children. Without a rank goal they also produce four
    /// output children; with one, only the axes that still refine contribute an
    /// output bit.
    pub coordinate_groups: Option<Vec<CoordinateGroup>>,
    /// Which input leaves the preimage must supply, default
    /// [`CoverageContract::Complete`].
    ///
    /// Leaves must form a dyadic prefix code over the selected binary indices:
    /// their depths may differ, but no leaf may fix a prefix of another leaf's
    /// indices, because the two would then cover overlapping coordinates.
    ///
    /// The contract is explicit because an absent leaf is only a zero when the
    /// caller says so: under [`CoverageContract::ZeroForMissingLeaves`] a preimage
    /// that omits dyadic input leaves is accepted and every omitted coordinate
    /// assignment contributes exactly zero, while [`CoverageContract::Complete`]
    /// rejects such a preimage with repair guidance.
    pub coverage: CoverageContract,
    /// Which output regions the caller needs, default `None`.
    ///
    /// `None` computes every region at [`Self::output_depth`]. `Some(regions)`
    /// computes only the regions that intersect one of `regions`, and a region
    /// that intersects none of them is never restricted, merged, retained, or
    /// counted as a result, so both the work and the result shrink with the selection. Each
    /// [`OutputRegion`] is a static bit prefix per coordinate group: it fixes the
    /// leading output bits of that group and leaves the rest free, so a region at
    /// the full output depth names one single output coordinate and a shallower
    /// region names every coordinate below it. The list is plain data (no
    /// predicate, no caller-implemented trait), so a run is reproducible from the
    /// options alone. Listing no region is invalid.
    ///
    /// # Coverage
    ///
    /// Under a selection the result is not the full transform.
    /// [`MergeRefineReport::error_bound`] is a promise about *accuracy* of the
    /// computed regions only; [`MergeRefineReport::pruned_regions`] is the separate
    /// promise about *coverage*: it counts the child regions the selection cut
    /// from the kept refinements. A region that was never computed is not a region
    /// with zero error, so read both fields: `pruned_regions == 0` means the
    /// selection skipped nothing (a region whose terms were all dropped as
    /// negligible is omitted from the result separately, see `dropped_terms`).
    ///
    /// The trajectory refines prefixes, so this option filters whole work items
    /// instead of re-tiling the output: a region that only partially overlaps a
    /// requested one is still computed, and a request deeper than
    /// [`Self::output_depth`] yields the schedule cell that contains it, or the
    /// several cells that intersect it when the requested per-axis depths differ.
    /// The input side is selected by [`Self::coverage`]; the two selections
    /// compose. The field is owned (`Vec`) rather than a borrowed slice so the
    /// options stay a lifetime-free, `Clone` value.
    pub output_regions: Option<Vec<OutputRegion>>,
    /// How the operator is applied to each input leaf, default
    /// [`OperatorApplication::Exact`]. See [`OperatorApplication`] for what each
    /// choice charges to the error budget.
    pub application: OperatorApplication<V>,
    /// Maximum simultaneous leaf applications on scheduler lanes.
    /// `None` (default) uses all supplied lanes. Set this to a smaller nonzero
    /// value to fit concurrent leaf workspaces into the caller's memory budget.
    /// For certified applications, `memory_limit` applies separately to each
    /// leaf; it is not an aggregate limit. The same bound applies to the
    /// sibling-pair merges that run on lanes (see
    /// [`schedule_merge_refine_on_lanes`]). Serial schedules ignore this field.
    /// All merge-refine `_on_lanes` entries require serial CPU engines
    /// (`num_threads() == 1`) on every lane when more than one lane is supplied,
    /// regardless of this limit. A single lane may use a threaded engine.
    pub max_parallel_leaf_applications: Option<NonZeroUsize>,
    /// Optional maximum output-prefix depth per coordinate group, default `None`.
    ///
    /// Input sibling merges continue through `output_depth`; after an axis
    /// reaches this cap, later levels merge its input siblings within the same
    /// output region. In [`MergePolicy::Tolerance`] mode, every eligible axis
    /// is forced through the cap, even if an adaptive probe would keep it
    /// unsplit. For two coordinate groups, `Some(2)` creates at most sixteen
    /// depth-two regions (or fewer when `output_regions` filters them), then
    /// continues merging inside those regions.
    pub output_split_depth: Option<usize>,
}

/// How [`schedule_merge_refine`] applies the operator to each input leaf, and
/// which application error it charges.
///
/// The choice is explicit because the charged error means different things:
/// nothing (exact), a measured difference (measured), a proved bound
/// (certified), or an error measured from an overlap under the caller's
/// isometry assertion (isometric). The schedule never switches between them on
/// its own.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{IsometricNorm, OperatorApplication};
/// use tensor4all_treetn::ApplyOptions;
///
/// let exact = OperatorApplication::<usize>::default();
/// assert!(matches!(exact, OperatorApplication::Exact));
///
/// // Half of the global allowance for the application, 4 GiB of factors.
/// let certified = OperatorApplication::<usize>::certified(0.5);
/// assert!(matches!(
///     certified,
///     OperatorApplication::Certified { share, memory_limit }
///         if share == 0.5 && memory_limit == 4 << 30
/// ));
///
/// let measured = OperatorApplication::Measured(ApplyOptions::<usize>::zipup().with_max_bond_dim(32));
/// assert!(matches!(measured, OperatorApplication::Measured(_)));
///
/// // Fit started from a zip-up capped at bond 8, half of the allowance.
/// let isometric = OperatorApplication::isometric(
///     ApplyOptions::<usize>::fit().with_initial_max_bond_dim(8),
///     0.5,
/// );
/// assert!(matches!(
///     isometric,
///     OperatorApplication::Isometric { ref options, share, defect, norm }
///         if share == 0.5
///             && options.initial_max_bond_dim == Some(8)
///             && defect == 0.0
///             && norm == IsometricNorm::Defect
/// ));
///
/// // The same, for an operator whose `||A^H A - I||_2` is at most 1e-12.
/// let defective =
///     OperatorApplication::<usize>::isometric_with_defect(ApplyOptions::fit(), 0.5, 1e-12);
/// assert!(matches!(
///     defective,
///     OperatorApplication::Isometric { defect, .. } if defect == 1e-12
/// ));
///
/// // Opt-in: measure ||A x||^2 per leaf, so the leaf charge has no defect
/// // term; the defect then only bounds the amplification between factors.
/// let measured_norm =
///     OperatorApplication::<usize>::isometric_measured(ApplyOptions::fit(), 0.5, 1e-12);
/// assert!(matches!(
///     measured_norm,
///     OperatorApplication::Isometric {
///         norm: IsometricNorm::Measured { memory_limit },
///         ..
///     } if memory_limit == 4 << 30
/// ));
/// ```
#[derive(Debug, Clone, Default)]
pub enum OperatorApplication<V> {
    /// Exact zip-up (zero SVD threshold, no cap). Nothing is charged; the image
    /// carries only backend roundoff. The exact image of every leaf must fit in
    /// memory.
    #[default]
    Exact,
    /// Truncating application with a certified bound, through
    /// [`apply_linear_operator_certified`](tensor4all_treetn::apply_linear_operator_certified).
    /// The exact image is never formed. `share` of the global absolute
    /// allowance is split equally over the input leaves as their budgets, and
    /// each leaf's proved bound is charged as its application error. Supported
    /// on chain-shaped states only.
    Certified {
        /// Fraction of the global allowance given to the application, in
        /// `(0, 1]`. Required: what is left is all the merges may spend.
        share: f64,
        /// Memory limit of each leaf's application, in bytes; see
        /// [`CertifiedApplyOptions::memory_limit`].
        memory_limit: usize,
    },
    /// The caller's truncating options. Every leaf is also applied exactly as
    /// the reference, and the measured difference is charged, so this costs a
    /// second application per leaf and needs the exact image in memory.
    Measured(ApplyOptions<V>),
    /// Fit each leaf, and charge the error measured from the overlap
    /// `<y | A | x>` plus, by default, the caller's bound on the operator's
    /// isometry defect.
    ///
    /// With `m^2 = ||x||^2 + ||y||^2 - 2 Re <y|A|x>`, the error satisfies
    /// `||A x - y||^2 = m^2 - (||x||^2 - ||A x||^2) <= m^2 + defect ||x||^2`
    /// whenever `defect >= ||A^H A - I||_2`. Each leaf is charged
    /// `sqrt(m^2 + defect ||x||^2)` ([`IsometricNorm::Defect`]). With
    /// [`IsometricNorm::Measured`] (see [`Self::isometric_measured`]), each
    /// leaf and pass measures `||A x||^2 = <x|A^H A|x>` instead and is
    /// charged `sqrt(||A x||^2 + ||y||^2 - 2 Re <y|A|x>)`, which equals
    /// `||A x - y||` for the stored operator: no defect term. In an operator
    /// product, each pass is charged the same way on its own input, and every
    /// later factor amplifies an earlier pass's error by at most
    /// `sqrt(1 + defect)`, in both modes.
    ///
    /// The exact image is never formed: one fit and one overlap contraction
    /// per attempt, with memory for one block and its environments. `share` of
    /// the global absolute allowance is split equally over the input leaves as
    /// their budgets. A leaf that misses its budget is fitted again with a
    /// doubled zip-up start cap, up to six times, before
    /// [`PartitionedTreeTNError::IsometricBudgetUnreachable`](crate::PartitionedTreeTNError::IsometricBudgetUnreachable)
    /// is returned. The SVD threshold is tightened tenfold on a retry only
    /// when a larger start cannot change the fit: the failed image stayed below
    /// its start cap, or the start cap reached `max_bond_dim`. A fit that misses
    /// because its sweeps did not converge from a small start therefore keeps
    /// the rank its budget needs (#1845).
    ///
    /// Requires `SubsetOperatorOptions::unitary = true`, which asserts that
    /// the operator keeps the state's scale (amplification 1); `defect` is
    /// the only error term that assertion does not cover. `options.method`
    /// must be
    /// [`ContractionMethod::Fit`](tensor4all_treetn::contraction::ContractionMethod::Fit).
    /// The options must also pass
    /// [`ApplyOptions::validate`](tensor4all_treetn::ApplyOptions::validate),
    /// checked before any application.
    /// The charged error is a measurement, not a proved bound:
    ///
    /// - it is exact for the stored operator up to roundoff, but `defect` is
    ///   the caller's claim: the schedule neither computes nor checks
    ///   `||A^H A - I||_2`. With `defect = 0` (as from [`Self::isometric`]),
    ///   how far a compressed operator is from an isometry is not included.
    ///   For the Fourier MPO, `tensor4all-quanticstransform`'s
    ///   `fourier_operator_error_bound` gives a proved defect; passing it
    ///   here makes `patched_fourier_transform` charge it (the default charges
    ///   none);
    /// - the subtraction cancels, so errors below about
    ///   `sqrt(f64::EPSILON) * ||x||` are not resolved. A roundoff term is
    ///   charged instead, so a leaf budget near that floor fails rather than
    ///   passing unmeasured.
    ///
    /// Not supported by the uniform scheduler.
    Isometric {
        /// Fit options. `initial_max_bond_dim` caps the zip-up start (default
        /// 8 when neither it nor `max_bond_dim` is set); `svd_policy` defaults
        /// to a discarded-tail threshold derived from the leaf budget.
        options: ApplyOptions<V>,
        /// Fraction of the global allowance given to the application, in
        /// `(0, 1]`. What is left is all the merges may spend.
        share: f64,
        /// The caller's upper bound on `||A^H A - I||_2` for every factor,
        /// finite and nonnegative; 0 asserts an exact isometry.
        defect: f64,
        /// How the leaf charge accounts for `||A x|| != ||x||`.
        norm: IsometricNorm,
    },
}

/// How [`OperatorApplication::Isometric`] accounts for an operator that is
/// not exactly an isometry, `||A x|| != ||x||`.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::IsometricNorm;
///
/// assert_eq!(IsometricNorm::default(), IsometricNorm::Defect);
/// assert_eq!(
///     IsometricNorm::measured(),
///     IsometricNorm::Measured { memory_limit: IsometricNorm::DEFAULT_MEMORY_LIMIT }
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IsometricNorm {
    /// Charge `defect ||x||^2` on every leaf and pass (the default).
    #[default]
    Defect,
    /// Measure `||A x||^2 = <x|A^H A|x>` on every leaf and pass, with
    /// [`linear_operator_image_norm_squared_on_session`](tensor4all_treetn::linear_operator_image_norm_squared_on_session),
    /// and charge no defect term. One extra contraction per leaf and pass,
    /// shared by its fit retries; its environment holds
    /// `chi_x^2 chi_A^2` entries on a chain. A leaf or pass whose estimated
    /// peak exceeds `memory_limit` bytes falls back to the defect charge.
    ///
    /// The measured norm is a floating-point contraction; its rounding is
    /// covered only by the same roundoff charge as the overlap, taken on
    /// `max(||x||^2, ||A x||^2)`.
    Measured {
        /// Largest estimated peak memory of one measurement, in bytes.
        memory_limit: usize,
    },
}

impl IsometricNorm {
    /// Default memory limit of one measurement: 4 GiB, as for certified
    /// application.
    pub const DEFAULT_MEMORY_LIMIT: usize = CertifiedApplyOptions::DEFAULT_MEMORY_LIMIT;

    /// [`Self::Measured`] with [`Self::DEFAULT_MEMORY_LIMIT`].
    pub fn measured() -> Self {
        Self::Measured {
            memory_limit: Self::DEFAULT_MEMORY_LIMIT,
        }
    }
}

impl<V> OperatorApplication<V> {
    /// Certified application with `share` of the allowance and the default
    /// memory limit ([`CertifiedApplyOptions::DEFAULT_MEMORY_LIMIT`]).
    pub fn certified(share: f64) -> Self {
        Self::Certified {
            share,
            memory_limit: CertifiedApplyOptions::DEFAULT_MEMORY_LIMIT,
        }
    }

    /// Fit application with an overlap-measured error and `share` of the
    /// allowance, for an exact isometry (`defect = 0`); see
    /// [`Self::Isometric`] for the isometry assertion it needs.
    pub fn isometric(options: ApplyOptions<V>, share: f64) -> Self {
        Self::isometric_with_defect(options, share, 0.0)
    }

    /// Fit application with an overlap-measured error and `share` of the
    /// allowance, charging `defect` as the caller's upper bound on
    /// `||A^H A - I||_2`; see [`Self::Isometric`].
    pub fn isometric_with_defect(options: ApplyOptions<V>, share: f64, defect: f64) -> Self {
        Self::Isometric {
            options,
            share,
            defect,
            norm: IsometricNorm::Defect,
        }
    }

    /// Fit application that measures `||A x||^2` for every leaf and pass
    /// ([`IsometricNorm::measured`]), so the leaf charge has no defect term.
    /// `defect`, the caller's upper bound on `||A^H A - I||_2`, still bounds
    /// the amplification `sqrt(1 + defect)` between the factors of a
    /// product, and is charged on a leaf that exceeds the measurement's
    /// memory limit; see [`Self::Isometric`].
    pub fn isometric_measured(options: ApplyOptions<V>, share: f64, defect: f64) -> Self {
        Self::Isometric {
            options,
            share,
            defect,
            norm: IsometricNorm::measured(),
        }
    }

    /// The application's share of the allowance, for the truncating
    /// applications that take one.
    fn share(&self) -> Option<f64> {
        match self {
            Self::Certified { share, .. } | Self::Isometric { share, .. } => Some(*share),
            Self::Exact | Self::Measured(_) => None,
        }
    }
}

/// How much of the dyadic input tree the preimage must cover.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::CoverageContract;
/// assert_eq!(CoverageContract::default(), CoverageContract::Complete);
/// assert_ne!(
///     CoverageContract::ZeroForMissingLeaves,
///     CoverageContract::Complete
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoverageContract {
    /// The dyadic input leaves must cover the whole input domain: their Kraft sum
    /// is exactly one, so every coordinate assignment belongs to exactly one leaf.
    /// A preimage that omits or repeats an assignment is rejected. In
    /// [`schedule_merge_refine_uniform`](super::schedule_merge_refine_uniform)
    /// with `UniformMergeRefineOptions::output_regions_by_spectator`, input
    /// coverage is still validated against the preimage before Stage 0 skips
    /// leaves whose spectator cells are all pruned.
    #[default]
    Complete,
    /// Present dyadic input leaves must still fix every selected index exactly
    /// once, but an omitted coordinate assignment is accepted as an exact zero
    /// contribution instead of being rejected.
    ZeroForMissingLeaves,
}

impl<V> Default for MergeRefineOptions<V> {
    fn default() -> Self {
        Self {
            output_depth: None,
            max_work_items: 4096,
            coordinate_groups: None,
            output_regions: None,
            merge_policy: MergePolicy::Exact,
            max_terms: 1 << 20,
            coverage: CoverageContract::default(),
            application: OperatorApplication::Exact,
            max_parallel_leaf_applications: None,
            output_split_depth: None,
        }
    }
}

/// Allocation, retained error, and executed work for one scheduler level.
///
/// Tolerance mode carries unspent allowance only between levels. Rank-goal mode
/// retains its historical conservative charge for discarded probes as well;
/// `budget_spent` distinguishes that reservation cost from retained error.
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::MergeRefineLevelReport;
/// let level = MergeRefineLevelReport {
///     level: 1, allocated_error: 0.25, error_bound: 0.125,
///     remaining_before: 1.0, remaining_after: 0.875,
///     budget_spent: 0.125, unused_allocation: 0.125,
///     merging_levels_left: Some(4), ..Default::default()
/// };
/// assert_eq!(level.remaining_after, level.remaining_before - level.budget_spent);
/// assert_eq!(level.unused_allocation, level.allocated_error - level.error_bound);
/// ```
#[derive(Debug, Clone, Default)]
pub struct MergeRefineLevelReport {
    /// One-based executed level number.
    pub level: usize,
    /// `L_t`: the number of potentially merging levels at or after this level,
    /// up to the last executed level. A level potentially merges when the
    /// tensor-free forecast finds an input sibling pair there; this level counts
    /// only if it is one of them. A potentially merging level reserves
    /// `allocated_error = remaining_before / merging_levels_left`. Any other level
    /// reserves zero and reports the count of the potentially merging levels
    /// after it, so a value above zero on such a level is not a divisor it used.
    /// `Some` only in tolerance mode; other policies do not use this forecast.
    pub merging_levels_left: Option<usize>,
    /// Absolute error allowance reserved for this level; zero in exact mode,
    /// including the uniform scheduler's volume merge budget, which reserves no
    /// L2 allowance (its budget is in `allocated_error_squared`).
    pub allocated_error: f64,
    /// Absolute squared discarded-weight budget of this level, `cutoff · ‖F‖²`,
    /// under the uniform scheduler's volume merge budget
    /// ([`MergeBudget::Volume`]): with
    /// [`UniformMergeRefineOptions::merge_budget_sites`], the sum of
    /// `cutoff · ‖F_g‖²` over the budget groups with a planned region at this
    /// level. Zero for every other policy. It is in squared
    /// norm units and its rule is best effort, so it bounds neither
    /// `error_bound` nor `error_bound²`.
    pub allocated_error_squared: f64,
    /// Retained measured components combined over disjoint output regions in L2.
    pub error_bound: f64,
    /// Allocator's remaining absolute allowance before this level.
    pub remaining_before: f64,
    /// Allocator's remaining allowance after subtracting `budget_spent`.
    pub remaining_after: f64,
    /// Reservation cost: equals `error_bound` in tolerance mode. Rank-goal mode
    /// also charges discarded probes, preserving its existing allocation policy.
    pub budget_spent: f64,
    /// `allocated_error - error_bound`. This is an accounting view, not an extra
    /// credit. In tolerance mode it carries forward in `remaining_after`; in
    /// rank-goal mode some may be unavailable because discarded probes were charged.
    pub unused_allocation: f64,
    /// Pairwise additions executed, including discarded probes.
    pub additions: usize,
    /// Truncation attempts executed, including discarded probes.
    pub compression_attempts: usize,
    /// Storage-reducing truncations accepted in executed candidates, including
    /// candidates not finally retained. Only kept residuals enter `error_bound`.
    pub compressions: usize,
    /// Negligible contributions dropped in executed candidates, including probes.
    /// Under the uniform scheduler's volume merge budget this counts the output
    /// regions whose assembled sum had a squared norm within the region's
    /// volume budget and was dropped as negligible, zero-norm sums included.
    pub dropped_terms: usize,
    /// Largest bond dimension of a pairwise sum formed during this level,
    /// before its compression, discarded probes included. Filled by the
    /// adaptive schedulers ([`schedule_merge_refine`] and its lane variant);
    /// zero in the uniform scheduler.
    pub max_transient_bond_dim: usize,
    /// The output regions alive after this level, in output-key order, with
    /// what each retains. Filled by the adaptive schedulers; empty in the
    /// uniform scheduler. A diagnostic for how the output tree and the retained
    /// ranks evolve level by level.
    pub live_regions: Vec<MergeRefineLiveRegion>,
}

/// One output region alive after a merge-refine level, and what it retains.
///
/// `prefix` lists, per coordinate group, how many leading output bits the
/// region fixes and their value (most significant first), as
/// [`OutputRegion::per_axis`] does. `spectator` numbers the spectator cell.
///
/// # Examples
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::MergeRefineLiveRegion;
/// let region = MergeRefineLiveRegion {
///     prefix: vec![(2, 3)],
///     items: 1,
///     terms: 1,
///     max_bond_dim: 4,
///     bond_cube_sum: 64.0,
///     ..Default::default()
/// };
/// assert_eq!(region.bond_cube_sum, (region.max_bond_dim as f64).powi(3));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MergeRefineLiveRegion {
    /// Spectator cell of the region.
    pub spectator: usize,
    /// Per coordinate group: `(fixed output bits, their value)`.
    pub prefix: Vec<(usize, usize)>,
    /// Input prefixes not yet merged away in this region.
    pub items: usize,
    /// Retained terms over those items.
    pub terms: usize,
    /// Largest retained bond dimension over the terms.
    pub max_bond_dim: usize,
    /// Stored parameters over the terms.
    pub parameters: usize,
    /// Sum over the terms of the cube of each term's largest bond dimension,
    /// a proxy for the cost of the next merge of this region.
    pub bond_cube_sum: f64,
}

/// Snapshot of the live output regions of one level, for its level report.
fn live_regions<V>(
    level: &BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>>,
) -> Result<Vec<MergeRefineLiveRegion>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    level
        .iter()
        .map(|(key, items)| {
            let terms = items.values().map(|item| item.terms.len()).sum();
            let bond_cube_sum = items
                .values()
                .flat_map(|item| item.terms.iter())
                .map(|term| (term.max_bond_dim() as f64).powi(3))
                .sum();
            Ok(MergeRefineLiveRegion {
                spectator: key.spectator,
                prefix: key.prefix.clone(),
                items: items.len(),
                terms,
                max_bond_dim: max_rank(items),
                parameters: region_parameters(items)?,
                bond_cube_sum,
            })
        })
        .collect()
}

/// Structural counters of one merge-refine schedule run.
///
/// These are schedule-shape counters, not runtime costs: they let a caller or a
/// test verify the level count, the pairwise-addition count, and the live-item
/// trajectory of the uniform reference mode. Bond dimensions, term counts, and
/// stored parameters describe the returned representation. Numerically the
/// trajectory starts from one exact transform per input leaf, so
/// [`Self::error_bound`] measures only truncation accepted against the global
/// allowance; see the module documentation.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{MergePolicy, MergeRefineLevelReport, MergeRefineReport};
/// let report = MergeRefineReport {
///     reference_scale: 5.0,
///     absolute_tolerance: 0.0,
///     error_bound: 0.0,
///     merge_policy: MergePolicy::Exact,
///     application_error_bound: Some(0.0),
///     levels: vec![MergeRefineLevelReport { level: 1, ..Default::default() }],
///     level_count: 1,
///     applied_operator_count: 2,
///     additions: 2,
///     projections: 4,
///     dropped_terms: 0,
///     dropped_error: 0.0,
///     compression_attempts: 0,
///     compressions: 0,
///     work_items_per_level: vec![2, 2],
///     peak_work_items: 2,
///     refined_regions: 1,
///     stopped_regions: 0,
///     region_count: 2,
///     pruned_regions: 0,
///     term_count: 2,
///     max_bond_dim: 1,
///     max_transient_bond_dim: 1,
///     logical_parameters: 4,
/// };
/// assert_eq!(report.work_items_per_level.len(), report.level_count + 1);
/// ```
#[derive(Debug, Clone)]
pub struct MergeRefineReport {
    /// Pinned reference scale: the preimage's reference scale times the
    /// operator amplification factor of [`SubsetOperatorOptions`].
    pub reference_scale: f64,
    /// `max(atol, rtol * reference_scale)`.
    pub absolute_tolerance: f64,
    /// Measured bound assembled from the components this run measured: the
    /// original application errors at level zero (counted once before spectator
    /// restriction), and the truncation residuals and dropped
    /// norms at the level and region where each was measured. Components of one
    /// level live in disjoint regions and combine by the Euclidean norm; components
    /// of different levels can be nested and add by the triangle inequality. Each
    /// component is therefore counted once, however many regions it later spreads
    /// into. It is an a posteriori numerical bound that excludes backend roundoff,
    /// and it excludes construction error in the caller's operator. It bounds the
    /// computed output regions: under [`MergeRefineOptions::output_regions`] the
    /// unrequested regions are not part of the result, and their truncation
    /// residuals and dropped norms are not measured. The level-zero application
    /// error of [`MergeRefineOptions::application`] is measured on the whole
    /// output domain before any restriction and is included unchanged, so the
    /// bound stays conservative. For [`OperatorApplication::Certified`] the
    /// application error is the sum of the leaves' certified bounds, so it is
    /// proved rather than measured; the rest of the bound is still measured.
    /// For [`OperatorApplication::Isometric`] it is the sum of the leaves'
    /// overlap-measured errors, each with its defect term; with `defect = 0`
    /// they exclude the operator's own isometry defect (for the patched
    /// Fourier transform, a proved one is charged only when the caller passes
    /// a positive defect).
    /// Under [`OperatorApplication::Exact`], the uniform scheduler leaves
    /// Stage 0 leaf operator truncation unmeasured
    /// (`application_error_bound == None` when Stage 0 truncates, `Some(0.0)`
    /// when untruncated), so `error_bound` tracks only butterfly merge-level
    /// truncation error there; under [`OperatorApplication::Certified`], the
    /// uniform scheduler charges the canonical sum of per-leaf certified
    /// bounds in `application_error_bound` (`Some(bound)`) and includes it in
    /// `error_bound`.
    pub error_bound: f64,
    /// Policy selected for this run.
    pub merge_policy: MergePolicy,
    /// Original leaf-application bound, charged once before output restriction.
    ///
    /// - `Some(bound)` when the application error is measured, certified, or
    ///   exact/untruncated (`Some(0.0)`). Together with the sum of
    ///   `levels[*].error_bound`, this gives `error_bound`.
    /// - `None` when Stage 0 truncates without measuring its application error
    ///   (the uniform scheduler with active [`UniformMergeRefineOptions::truncation`]).
    pub application_error_bound: Option<f64>,
    /// One record per executed level, in execution order. Exact mode records
    /// zero allocations; tolerance mode exposes unused allowance carried forward.
    pub levels: Vec<MergeRefineLevelReport>,
    /// Number of executed level transitions.
    pub level_count: usize,
    /// Complete-transform applications, one per original input patch, before
    /// restricting images into disjoint spectator cells. Under
    /// [`UniformMergeRefineOptions::output_regions_by_spectator`], input patches
    /// whose spectator cells are all pruned are skipped in Stage 0 and not
    /// counted.
    pub applied_operator_count: usize,
    /// Pairwise additions performed by level transitions.
    pub additions: usize,
    /// Region restrictions, including the initial spectator restrictions and
    /// those performed by level transitions.
    pub projections: usize,
    /// Contributions dropped in executed candidates, including discarded probes.
    /// Only the retained candidate's dropped norms enter `error_bound`.
    pub dropped_terms: usize,
    /// Norms dropped in executed work, including discarded probes, summed;
    /// under the uniform scheduler's volume merge budget the dropped output
    /// regions are disjoint, so each region's exact norm or certified upper
    /// bound combines in quadrature (`sqrt(Σ norm²)`), preserving
    /// `actual_error <= error_bound`. This diagnostic is not added directly to
    /// `error_bound`.
    pub dropped_error: f64,
    /// Merged items that probed truncation under the selected policy.
    pub compression_attempts: usize,
    /// Truncations that lowered storage and fit their share; rank-goal mode
    /// requires a smaller maximum bond. Includes discarded candidates.
    pub compressions: usize,
    /// Live work items across all spectator cells after each level, starting
    /// with level zero after spectator restriction.
    pub work_items_per_level: Vec<usize>,
    /// Largest number of live work items.
    pub peak_work_items: usize,
    /// Output-region refinement decisions: selected split decisions, not a count
    /// of nonempty output regions retained in the result. A selection counts even
    /// when all of its children are empty after exact cancellation or are cut by
    /// [`MergeRefineOptions::output_regions`], including a candidate with no
    /// child key left at all, so it can exceed the number of regions the run
    /// keeps; read [`Self::region_count`] for the returned representation.
    /// Counted once per region and level in which at least one axis refined,
    /// because refining is a decision made per axis at one level.
    pub refined_regions: usize,
    /// Region-axis refinement decisions that stopped: the region's merged candidate
    /// already fit the goal (which stops every axis still refining), or splitting
    /// that axis would have stored more parameters than that candidate. Tolerance
    /// also stops an axis whose split exceeds candidate resource limits. Counted
    /// once per region and axis, not once per remaining level, so a single-axis run counts
    /// one per stopping region. A stopped axis keeps the region's output prefix on
    /// that axis for good, and a region whose axes have all stopped keeps its output
    /// key and continues merging its input siblings at every later level, so its
    /// terms are not frozen at the stop level; they report through
    /// [`MergeRefineResult::regions`].
    pub stopped_regions: usize,
    /// Child regions of the refinements this run carried out that
    /// [`MergeRefineOptions::output_regions`] or
    /// [`UniformMergeRefineOptions::output_regions_by_spectator`] excluded, so
    /// they were never computed. Each pruned child is counted once, at the level
    /// where it was cut, not once per descendant. It is `2^(refined axes)` minus
    /// the children the selected split kept, per counted [`Self::refined_regions`]
    /// decision, so a counted decision whose child keys the selection cut entirely
    /// contributes all `2^(refined axes)` of them. Under
    /// [`UniformMergeRefineOptions::output_regions_by_spectator`], whole spectator
    /// cells pruned at Stage 0 (before any refinement decision) are also counted
    /// once each. Only refinements that were kept count: a rank-goal
    /// probe that was discarded, or an axis that stopped, refined nothing and cuts
    /// nothing, and a region that stopped refining keeps its unsplit prefix. This is a coverage count and is kept apart from
    /// [`Self::error_bound`], which says nothing about regions that were never
    /// computed: `0` means the selection skipped nothing (always the case without
    /// a selection), and a positive value means the result covers only part of the
    /// output domain.
    pub pruned_regions: usize,
    /// Disjoint output regions in the result.
    pub region_count: usize,
    /// Terms across all regions; terms inside one region overlap and must not be
    /// combined by adding norm squares.
    pub term_count: usize,
    /// Largest retained bond dimension.
    pub max_bond_dim: usize,
    /// Largest bond dimension of a merged sum before any compression.
    pub max_transient_bond_dim: usize,
    /// Stored logical parameters of the retained terms.
    pub logical_parameters: usize,
}

#[derive(Debug, Clone)]
struct MergeRefineRegion<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    output: Projector,
    inputs: Vec<Projector>,
    terms: Vec<SubDomainTreeTN<V>>,
}

impl<V> MergeRefineRegion<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Start a region entry with its first retained term and input prefix.
    fn new(output: Projector, input: Projector, value: SubDomainTreeTN<V>) -> Self {
        Self {
            output,
            inputs: vec![input],
            terms: vec![value],
        }
    }

    /// Add another retained term of the same output region.
    fn push(&mut self, input: Projector, value: SubDomainTreeTN<V>) {
        self.inputs.push(input);
        self.terms.push(value);
    }
}

/// Disjoint output regions of a merge-refine schedule run, with provenance.
///
/// Terms inside one region overlap: they are the contributions of different
/// input dyadic regions, or the retained operands of a merge that did not pay
/// off, to the same output prefix region, so their norm squares must not simply
/// be added. [`Self::items`] exposes each term's input region.
/// [`Self::into_partition`] succeeds only when every region holds one term: the
/// uniform exact trajectory at the full output depth always does, while an
/// adaptive stop or a retained superposition does not. A region whose terms were
/// all dropped as negligible is omitted, because it has nothing to expose, while
/// its measured bound stays inside [`MergeRefineReport::error_bound`].
///
/// # Examples
///
/// ```
/// # use std::collections::HashMap;
/// # use tensor4all_core::{DynIndex, IdxTensor};
/// # use tensor4all_partitionedtreetn::{
/// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// # };
/// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
/// # use tensor4all_tensorbackend::CpuEngine;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let result = one_bit_identity_result()?;
/// assert_eq!(result.report().region_count, 2);
/// assert_eq!(result.regions().count(), 2);
/// assert_eq!(result.items().count(), 2);
/// assert!((result.into_partition()?.norm()? - 5.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// #
/// # fn one_bit_identity_result(
/// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
/// # let site = DynIndex::new_dyn(2);
/// # let tree = TreeTN::from_tensors(
/// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
/// #     vec![0usize],
/// # )?;
/// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
/// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
/// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
/// #         .ok_or("zero leaf")?)
/// # };
/// # let preimage = ReconstructionTarget::from_partition(
/// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
/// #     &mut CpuEngine::serial(),
/// # )?;
/// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
/// # let mpo = TreeTN::from_tensors(
/// #     vec![IdxTensor::from_dense(
/// #         vec![internal_input.clone(), internal_output.clone()],
/// #         vec![1.0, 0.0, 0.0, 1.0],
/// #     )?],
/// #     vec![0usize],
/// # )?;
/// # let mut input = HashMap::new();
/// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
/// # let mut output = HashMap::new();
/// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
/// # Ok(schedule_merge_refine(
/// #     &preimage,
/// #     &0,
/// #     &LinearOperator::new(mpo, input, output)?,
/// #     std::slice::from_ref(&site),
/// #     &SubsetOperatorOptions { unitary: true },
/// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
/// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
/// # )?)
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MergeRefineResult<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    regions: Vec<MergeRefineRegion<V>>,
    report: MergeRefineReport,
}

impl<V> MergeRefineResult<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    /// Borrow each output region's projector and its overlapping terms.
    ///
    /// Only the regions this run computed are present, so a run with
    /// [`MergeRefineOptions::output_regions`] exposes the selected part of the
    /// output and says nothing about the regions it was not asked for.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use tensor4all_core::{DynIndex, IdxTensor};
    /// # use tensor4all_partitionedtreetn::{
    /// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// # };
    /// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// # use tensor4all_tensorbackend::CpuEngine;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let result = one_bit_identity_result()?;
    /// assert_eq!(result.regions().count(), 2);
    /// # Ok(())
    /// # }
    /// #
    /// # fn one_bit_identity_result(
    /// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
    /// # let site = DynIndex::new_dyn(2);
    /// # let tree = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
    /// #     vec![0usize],
    /// # )?;
    /// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    /// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
    /// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
    /// #         .ok_or("zero leaf")?)
    /// # };
    /// # let preimage = ReconstructionTarget::from_partition(
    /// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
    /// #     &mut CpuEngine::serial(),
    /// # )?;
    /// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// # let mpo = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(
    /// #         vec![internal_input.clone(), internal_output.clone()],
    /// #         vec![1.0, 0.0, 0.0, 1.0],
    /// #     )?],
    /// #     vec![0usize],
    /// # )?;
    /// # let mut input = HashMap::new();
    /// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
    /// # let mut output = HashMap::new();
    /// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
    /// # Ok(schedule_merge_refine(
    /// #     &preimage,
    /// #     &0,
    /// #     &LinearOperator::new(mpo, input, output)?,
    /// #     std::slice::from_ref(&site),
    /// #     &SubsetOperatorOptions { unitary: true },
    /// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
    /// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
    /// # )?)
    /// # }
    /// ```
    pub fn regions(&self) -> impl Iterator<Item = (&Projector, &[SubDomainTreeTN<V>])> {
        self.regions
            .iter()
            .map(|region| (&region.output, region.terms.as_slice()))
    }

    /// Borrow every retained work item as its input region, output region, and term.
    ///
    /// The input region is the dyadic input prefix the term came from, so a
    /// caller can verify or recombine intermediate `P_B F P_A w` objects without
    /// re-deriving the geometry.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use tensor4all_core::{DynIndex, IdxTensor};
    /// # use tensor4all_partitionedtreetn::{
    /// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// # };
    /// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// # use tensor4all_tensorbackend::CpuEngine;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let result = one_bit_identity_result()?;
    /// let (inputs, outputs): (Vec<_>, Vec<_>) = result
    ///     .items()
    ///     .map(|(input, output, _)| (input.len(), output.len()))
    ///     .unzip();
    /// // The final level merged the whole input domain and fixed one output bit.
    /// assert_eq!(inputs, vec![0, 0]);
    /// assert_eq!(outputs, vec![1, 1]);
    /// # Ok(())
    /// # }
    /// #
    /// # fn one_bit_identity_result(
    /// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
    /// # let site = DynIndex::new_dyn(2);
    /// # let tree = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
    /// #     vec![0usize],
    /// # )?;
    /// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    /// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
    /// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
    /// #         .ok_or("zero leaf")?)
    /// # };
    /// # let preimage = ReconstructionTarget::from_partition(
    /// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
    /// #     &mut CpuEngine::serial(),
    /// # )?;
    /// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// # let mpo = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(
    /// #         vec![internal_input.clone(), internal_output.clone()],
    /// #         vec![1.0, 0.0, 0.0, 1.0],
    /// #     )?],
    /// #     vec![0usize],
    /// # )?;
    /// # let mut input = HashMap::new();
    /// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
    /// # let mut output = HashMap::new();
    /// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
    /// # Ok(schedule_merge_refine(
    /// #     &preimage,
    /// #     &0,
    /// #     &LinearOperator::new(mpo, input, output)?,
    /// #     std::slice::from_ref(&site),
    /// #     &SubsetOperatorOptions { unitary: true },
    /// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
    /// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
    /// # )?)
    /// # }
    /// ```
    pub fn items(&self) -> impl Iterator<Item = (&Projector, &Projector, &SubDomainTreeTN<V>)> {
        self.regions.iter().flat_map(|region| {
            region
                .inputs
                .iter()
                .zip(region.terms.iter())
                .map(move |(input, term)| (input, &region.output, term))
        })
    }

    /// Borrow the pinned scale, allowance, and structural counters.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use tensor4all_core::{DynIndex, IdxTensor};
    /// # use tensor4all_partitionedtreetn::{
    /// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// # };
    /// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// # use tensor4all_tensorbackend::CpuEngine;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let result = one_bit_identity_result()?;
    /// let report = result.report();
    /// assert_eq!(report.applied_operator_count, 2);
    /// assert_eq!(report.additions, 2);
    /// assert_eq!(report.error_bound, 0.0);
    /// # Ok(())
    /// # }
    /// #
    /// # fn one_bit_identity_result(
    /// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
    /// # let site = DynIndex::new_dyn(2);
    /// # let tree = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
    /// #     vec![0usize],
    /// # )?;
    /// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    /// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
    /// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
    /// #         .ok_or("zero leaf")?)
    /// # };
    /// # let preimage = ReconstructionTarget::from_partition(
    /// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
    /// #     &mut CpuEngine::serial(),
    /// # )?;
    /// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// # let mpo = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(
    /// #         vec![internal_input.clone(), internal_output.clone()],
    /// #         vec![1.0, 0.0, 0.0, 1.0],
    /// #     )?],
    /// #     vec![0usize],
    /// # )?;
    /// # let mut input = HashMap::new();
    /// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
    /// # let mut output = HashMap::new();
    /// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
    /// # Ok(schedule_merge_refine(
    /// #     &preimage,
    /// #     &0,
    /// #     &LinearOperator::new(mpo, input, output)?,
    /// #     std::slice::from_ref(&site),
    /// #     &SubsetOperatorOptions { unitary: true },
    /// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
    /// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
    /// # )?)
    /// # }
    /// ```
    pub fn report(&self) -> &MergeRefineReport {
        &self.report
    }

    /// Set the reported accumulated error bound (for example, when combining
    /// per-pass bounds across sequential uniform transform passes).
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use tensor4all_core::{DynIndex, IdxTensor};
    /// # use tensor4all_partitionedtreetn::{
    /// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// # };
    /// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// # use tensor4all_tensorbackend::CpuEngine;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let mut result = one_bit_identity_result()?;
    /// result.set_error_bound(1e-6);
    /// assert_eq!(result.report().error_bound, 1e-6);
    /// # Ok(())
    /// # }
    /// #
    /// # fn one_bit_identity_result(
    /// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
    /// # let site = DynIndex::new_dyn(2);
    /// # let tree = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
    /// #     vec![0usize],
    /// # )?;
    /// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    /// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
    /// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
    /// #         .ok_or("zero leaf")?)
    /// # };
    /// # let preimage = ReconstructionTarget::from_partition(
    /// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
    /// #     &mut CpuEngine::serial(),
    /// # )?;
    /// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// # let mpo = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(
    /// #         vec![internal_input.clone(), internal_output.clone()],
    /// #         vec![1.0, 0.0, 0.0, 1.0],
    /// #     )?],
    /// #     vec![0usize],
    /// # )?;
    /// # let mut input = HashMap::new();
    /// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
    /// # let mut output = HashMap::new();
    /// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
    /// # Ok(schedule_merge_refine(
    /// #     &preimage,
    /// #     &0,
    /// #     &LinearOperator::new(mpo, input, output)?,
    /// #     std::slice::from_ref(&site),
    /// #     &SubsetOperatorOptions { unitary: true },
    /// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
    /// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
    /// # )?)
    /// # }
    /// ```
    pub fn set_error_bound(&mut self, error_bound: f64) {
        self.report.error_bound = error_bound;
    }

    /// Consume a fully refined result as a strict partition.
    ///
    /// # Errors
    /// Returns [`PartitionedTreeTNError::InvalidOptions`] when a region retains
    /// several overlapping terms; inspect [`Self::regions`] instead, or refine to
    /// the full output depth. A run with
    /// [`MergeRefineOptions::output_regions`] partitions the selected part of the
    /// output only. Propagates partition site, dtype, and projector
    /// validation errors.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::collections::HashMap;
    /// # use tensor4all_core::{DynIndex, IdxTensor};
    /// # use tensor4all_partitionedtreetn::{
    /// #     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
    /// # };
    /// # use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
    /// # use tensor4all_tensorbackend::CpuEngine;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let result = one_bit_identity_result()?;
    /// assert_eq!(result.into_partition()?.len(), 2);
    /// # Ok(())
    /// # }
    /// #
    /// # fn one_bit_identity_result(
    /// # ) -> Result<MergeRefineResult<usize>, Box<dyn std::error::Error>> {
    /// # let site = DynIndex::new_dyn(2);
    /// # let tree = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
    /// #     vec![0usize],
    /// # )?;
    /// # let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
    /// #     Ok(SubDomainTreeTN::from_treetn(tree.clone())?
    /// #         .project(&Projector::from_pairs([(site.clone(), value)])?)?
    /// #         .ok_or("zero leaf")?)
    /// # };
    /// # let preimage = ReconstructionTarget::from_partition(
    /// #     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
    /// #     &mut CpuEngine::serial(),
    /// # )?;
    /// # let (internal_input, internal_output) = (DynIndex::new_dyn(2), DynIndex::new_dyn(2));
    /// # let mpo = TreeTN::from_tensors(
    /// #     vec![IdxTensor::from_dense(
    /// #         vec![internal_input.clone(), internal_output.clone()],
    /// #         vec![1.0, 0.0, 0.0, 1.0],
    /// #     )?],
    /// #     vec![0usize],
    /// # )?;
    /// # let mut input = HashMap::new();
    /// # input.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_input });
    /// # let mut output = HashMap::new();
    /// # output.insert(0usize, IndexMapping { true_index: site.clone(), internal_index: internal_output });
    /// # Ok(schedule_merge_refine(
    /// #     &preimage,
    /// #     &0,
    /// #     &LinearOperator::new(mpo, input, output)?,
    /// #     std::slice::from_ref(&site),
    /// #     &SubsetOperatorOptions { unitary: true },
    /// #     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
    /// #     &MergeRefineOptions::default(), &mut CpuEngine::serial(),
    /// # )?)
    /// # }
    /// ```
    pub fn into_partition(self) -> Result<PartitionedTreeTN<V>> {
        single_term_partition(
            self.regions
                .into_iter()
                .map(|region| (region.output, region.terms)),
        )
    }
}

/// One coordinate axis of the schedule.
///
/// Several axes are transformed in one synchronized level: every axis with input
/// bits left merges its next input bit, and every axis that still refines also fixes
/// its next output bit, so two axes combine four input children and produce four
/// output children unless a rank goal stops one of the axes. Both orders are supplied
/// by the caller, because the one-axis placement convention (reversing the whole
/// selected node order) does not define a multi-axis schedule on its own.
///
/// # Examples
///
/// ```
/// use tensor4all_core::DynIndex;
/// use tensor4all_partitionedtreetn::reconstruction::CoordinateGroup;
///
/// let bits: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
/// let group = CoordinateGroup::new(bits.clone());
/// assert_eq!(group.inputs, bits);
/// assert_eq!(group.outputs, bits.iter().rev().cloned().collect::<Vec<_>>());
/// ```
#[derive(Debug, Clone)]
pub struct CoordinateGroup {
    /// This axis' selected indices in input significance order, most significant
    /// first. The scheduler requires at least one index per group and fewer than
    /// `usize::BITS` indices across all groups together (at most 63 on a 64-bit
    /// target), because it counts the coordinates of the whole selection in one
    /// word; a larger selection is rejected with
    /// [`PartitionedTreeTNError::InvalidOptions`] before any operator is applied.
    pub inputs: Vec<DynIndex>,
    /// This axis' selected indices in output significance order: `outputs[0]`
    /// carries this axis' most significant frequency bit.
    pub outputs: Vec<DynIndex>,
}

impl CoordinateGroup {
    /// One axis whose output placement reverses its input order.
    ///
    /// This matches how a one-dimensional subset transform places its frequency
    /// bits, so a caller composing per-axis transforms can state each axis this way.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DynIndex;
    /// use tensor4all_partitionedtreetn::reconstruction::CoordinateGroup;
    ///
    /// let bits: Vec<DynIndex> = (0..3).map(|_| DynIndex::new_dyn(2)).collect();
    /// let group = CoordinateGroup::new(bits);
    /// assert_eq!(group.inputs.len(), group.outputs.len());
    /// ```
    pub fn new(inputs: Vec<DynIndex>) -> Self {
        let outputs = inputs.iter().rev().cloned().collect();
        Self { inputs, outputs }
    }

    /// One axis with an explicit output significance order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor4all_core::DynIndex;
    /// use tensor4all_partitionedtreetn::reconstruction::CoordinateGroup;
    ///
    /// let inputs: Vec<DynIndex> = (0..2).map(|_| DynIndex::new_dyn(2)).collect();
    /// let outputs = inputs.clone();
    /// let group = CoordinateGroup::with_outputs(inputs, outputs);
    /// assert_eq!(group.inputs, group.outputs);
    /// ```
    pub fn with_outputs(inputs: Vec<DynIndex>, outputs: Vec<DynIndex>) -> Self {
        Self { inputs, outputs }
    }
}

/// One requested output region: a static bit prefix per coordinate axis.
///
/// This is the public selection key of [`MergeRefineOptions::output_regions`].
/// It is plain data, so two callers can compare, hash, log and replay it, and it
/// names no tensor index: the placement convention that carries output bit `r_j`
/// on a selected position stays inside the scheduler. A region is
/// `(depth, prefix)` per axis: the `depth` most significant output bits of that
/// axis are fixed, and `prefix` holds their value with the most significant bit
/// first, so `prefix < 2^depth`. `depth == 0` fixes nothing on that axis.
///
/// With the default single coordinate axis, use [`OutputRegion::new`]. With
/// explicit [`MergeRefineOptions::coordinate_groups`], use
/// [`OutputRegion::per_axis`] with one `(depth, prefix)` pair per group, in the
/// order of the groups.
///
/// # Examples
///
/// ```
/// use tensor4all_partitionedtreetn::reconstruction::{MergeRefineOptions, OutputRegion};
/// // The two most significant output bits are `10`.
/// let region = OutputRegion::new(2, 0b10);
/// assert_eq!(region.axes(), &[(2, 0b10)]);
/// let options = MergeRefineOptions::<usize> {
///     output_regions: Some(vec![region.clone()]),
///     ..Default::default()
/// };
/// assert_eq!(options.output_regions.as_deref(), Some(&[region][..]));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OutputRegion {
    axes: Vec<(usize, usize)>,
}

impl OutputRegion {
    /// A region on the single default coordinate axis: the `depth` most
    /// significant output bits equal `prefix`.
    pub fn new(depth: usize, prefix: usize) -> Self {
        Self {
            axes: vec![(depth, prefix)],
        }
    }

    /// A region on explicit coordinate groups: one `(depth, prefix)` pair per
    /// group, in the order of [`MergeRefineOptions::coordinate_groups`].
    pub fn per_axis(axes: impl IntoIterator<Item = (usize, usize)>) -> Self {
        Self {
            axes: axes.into_iter().collect(),
        }
    }

    /// The `(depth, prefix)` pair of every axis.
    pub fn axes(&self) -> &[(usize, usize)] {
        &self.axes
    }
}

/// An input region: per axis, how many leading input bits it fixes and their value.
type InputKey = Vec<(usize, usize)>;

/// An output region: per axis, how many leading output bits it fixes and their value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct OutputKey {
    spectator: usize,
    prefix: InputKey,
}

/// True when two index lists contain the same full indices with the same counts.
///
/// `DynIndex` is hashed by full identity (id, tags, prime level) but is not `Ord`,
/// so the comparison counts occurrences in a map instead of sorting.
fn same_index_multiset(left: &[DynIndex], right: &[DynIndex]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut counts: rustc_hash::FxHashMap<&DynIndex, isize> = rustc_hash::FxHashMap::default();
    for index in left {
        *counts.entry(index).or_insert(0) += 1;
    }
    for index in right {
        match counts.get_mut(index) {
            Some(count) => {
                *count -= 1;
                if *count < 0 {
                    return false;
                }
            }
            None => return false,
        }
    }
    counts.values().all(|count| *count == 0)
}

/// Prefix geometry of the merge-refine trajectory, one entry per coordinate axis.
struct ScheduleGeometry {
    axes: Vec<CoordinateGroup>,
    spectators: Vec<Projector>,
    source_groups: Vec<Vec<usize>>,
    /// Per axis, the largest number of leading bits any input leaf fixes.
    input_depths: Vec<usize>,
}

impl ScheduleGeometry {
    /// Build the geometry from the ordered selection and optional explicit axes.
    ///
    /// Without `groups` the selection forms one axis whose output placement reverses
    /// its input order, which is the one-axis subset-operator convention.
    fn new(selection: &[DynIndex], groups: Option<&[CoordinateGroup]>) -> Result<Self> {
        if selection.is_empty() {
            return Err(invalid(
                "the merge-refine schedule needs at least one selected index",
            ));
        }
        if selection.iter().any(|index| index.dim != 2) {
            return Err(invalid(
                "the merge-refine schedule needs binary selected indices of dimension two",
            ));
        }
        let axes = match groups {
            None => vec![CoordinateGroup::new(selection.to_vec())],
            Some(groups) => groups.to_vec(),
        };
        if axes.is_empty() {
            return Err(invalid(
                "the merge-refine schedule needs at least one coordinate group",
            ));
        }
        for axis in &axes {
            if axis.inputs.is_empty() {
                return Err(invalid(
                    "every coordinate group needs at least one selected index",
                ));
            }
            if axis.inputs.len() != axis.outputs.len() {
                return Err(invalid(
                    "every coordinate group needs one output index per input index",
                ));
            }
            if !same_index_multiset(&axis.inputs, &axis.outputs) {
                return Err(invalid(
                    "a coordinate group's inputs and outputs must be the same full indices",
                ));
            }
        }
        // The dyadic input-leaf check counts coordinates of the whole selection in
        // one word (its Kraft sum is `2^total`), so the total, not only each group,
        // must stay below `usize::BITS`. Rejecting it here keeps the documented
        // capacity and the schedulable capacity the same.
        let total_bits = axes
            .iter()
            .try_fold(0usize, |total, axis| total.checked_add(axis.inputs.len()));
        if total_bits.is_none_or(|total| total >= usize::BITS as usize) {
            return Err(invalid(
                "the coordinate groups exceed usize coordinate capacity; use fewer than usize::BITS selected indices across all groups",
            ));
        }
        let assigned: Vec<DynIndex> = axes
            .iter()
            .flat_map(|axis| axis.inputs.iter().cloned())
            .collect();
        if !same_index_multiset(&assigned, selection) {
            return Err(invalid(
                "coordinate groups must assign every selected index exactly once",
            ));
        }
        let input_depths = axes.iter().map(|axis| axis.inputs.len()).collect();
        Ok(Self {
            axes,
            spectators: vec![Projector::new()],
            source_groups: Vec::new(),
            input_depths,
        })
    }

    /// Longest axis, which is the number of level transitions available.
    fn level_count(&self) -> usize {
        self.axes
            .iter()
            .map(|axis| axis.inputs.len())
            .max()
            .unwrap_or(0)
    }

    /// The input region fixing the per-axis prefix encoded by `key`.
    fn input_projector(&self, key: &InputKey) -> Result<Projector> {
        let mut projector = Projector::new();
        for (axis, (depth, value)) in self.axes.iter().zip(key) {
            for (position, site) in axis.inputs[..*depth].iter().enumerate() {
                let bit = (value >> (depth - 1 - position)) & 1;
                projector.insert(site.clone(), bit)?;
            }
        }
        Ok(projector)
    }

    /// The output region fixing the per-axis frequency prefix encoded by `key`.
    fn output_projector(&self, key: &OutputKey) -> Result<Projector> {
        let mut projector = self.spectators[key.spectator].clone();
        for (axis, (depth, value)) in self.axes.iter().zip(&key.prefix) {
            for (position, site) in axis.outputs[..*depth].iter().enumerate() {
                let bit = (value >> (depth - 1 - position)) & 1;
                projector.insert(site.clone(), bit)?;
            }
        }
        Ok(projector)
    }

    /// Read the per-axis input prefix a patch support fixes.
    ///
    /// Returns `None` when any axis is not a contiguous prefix: a free index
    /// followed by a fixed one on that axis would describe a region the level
    /// structure cannot merge.
    fn input_prefix(&self, projector: &Projector) -> Option<InputKey> {
        let mut key = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let mut depth = 0usize;
            let mut value = 0usize;
            let mut free_seen = false;
            for index in &axis.inputs {
                match projector.get(index) {
                    Some(bit) => {
                        if free_seen {
                            return None;
                        }
                        depth += 1;
                        value = (value << 1) | bit;
                    }
                    None => free_seen = true,
                }
            }
            key.push((depth, value));
        }
        Some(key)
    }

    /// The parent input region: one bit less on every axis that still fixes one.
    ///
    /// Every axis advances one bit per level, so the `2^axes` grandchildren of one
    /// region all reach this key and are merged pairwise as they arrive. Only the
    /// uniform schedule uses this rule; the adaptive one uses
    /// [`Self::merged_input`].
    fn input_parent(key: &InputKey) -> InputKey {
        key.iter()
            .map(|(depth, value)| {
                if *depth == 0 {
                    (0, 0)
                } else {
                    (depth - 1, value >> 1)
                }
            })
            .collect()
    }

    /// The input region that `key` belongs to after `level_index` levels of the
    /// adaptive schedule, which merges the deepest input regions first.
    ///
    /// After level `t` no item fixes more than `D - t` bits on an axis whose
    /// deepest leaf fixes `D`. A shallower item keeps its key until the deeper
    /// items around it have merged up to its depth. Removing one bit from every
    /// item at every level instead would bring a shallow leaf to the root while
    /// its neighbours are still split, and so sum input regions that do not
    /// touch; such a union has holes, and its transform needs a much larger
    /// rank than the transform of a full region.
    ///
    /// A uniform input partition has one depth per axis, so both rules agree.
    fn merged_input(&self, key: &InputKey, level_index: usize) -> InputKey {
        key.iter()
            .zip(&self.input_depths)
            .map(|(&(depth, value), &deepest)| {
                let kept = depth.min(deepest.saturating_sub(level_index));
                (kept, value >> (depth - kept))
            })
            .collect()
    }

    /// The root output region: no axis fixes an output bit yet.
    fn root_output(&self, spectator: usize) -> OutputKey {
        OutputKey {
            spectator,
            prefix: vec![(0, 0); self.axes.len()],
        }
    }

    /// Read the per-axis output prefix a requested output region fixes.
    ///
    /// Fails when the region lists a different number of axes than the geometry,
    /// when an axis fixes more bits than it has output indices, or when a prefix
    /// does not fit its depth, because such a region names no output prefix.
    fn output_prefix(&self, region: &OutputRegion) -> Result<InputKey> {
        if region.axes.len() != self.axes.len() {
            return Err(invalid(
                "a requested output region must give one (depth, prefix) pair per coordinate group",
            ));
        }
        let mut key = Vec::with_capacity(self.axes.len());
        for (axis, &(depth, value)) in self.axes.iter().zip(&region.axes) {
            if depth > axis.outputs.len() {
                return Err(invalid(
                    "a requested output region must not fix more bits than its coordinate group has output indices",
                ));
            }
            // INVARIANT: depth <= outputs.len() < usize::BITS, because
            // ScheduleGeometry::new bounds the total selection, so this shift
            // cannot overflow.
            if value >> depth != 0 {
                return Err(invalid(
                    "a requested output region's prefix must be smaller than 2^depth",
                ));
            }
            key.push((depth, value));
        }
        Ok(key)
    }

    /// The axes that still have an output bit to fix at `level`.
    ///
    /// A region refines an axis only while that axis' prefix is one bit short of
    /// `level`, so an axis that stopped refining keeps its shorter prefix and can
    /// never become active again. The stop is therefore one-way and needs no state
    /// of its own: the region key carries it. An axis whose output bits are all
    /// fixed is exhausted rather than stopped, and the length test skips it.
    fn refining_axes(&self, key: &OutputKey, level: usize) -> Vec<usize> {
        self.refining_axes_with_cap(key, level, None)
    }

    /// The axes that still have an output bit to fix at `level`, optionally
    /// capped by the requested output split depth.
    fn refining_axes_with_cap(
        &self,
        key: &OutputKey,
        level: usize,
        split_cap: Option<usize>,
    ) -> Vec<usize> {
        self.axes
            .iter()
            .enumerate()
            .filter(|(axis_index, axis)| {
                let depth = key.prefix[*axis_index].0;
                level <= axis.outputs.len()
                    && depth + 1 == level
                    && split_cap.is_none_or(|cap| depth < cap)
            })
            .map(|(axis_index, _)| axis_index)
            .collect()
    }

    /// The child output regions of `key` that extend the given `axes`.
    ///
    /// Each listed axis contributes one output bit, so a level over `n` axes
    /// produces up to `2^n` children while every unlisted axis keeps its prefix.
    /// `wanted` filters the children: `None` keeps every child, and with a selection
    /// a child is kept exactly when its region intersects one of the requested
    /// regions; two prefix regions intersect when they agree on the shorter of their
    /// per-axis prefix lengths, so a requested region at the full depth keeps one
    /// path of children and a shallower one keeps every child below it. At least one
    /// child survives when the parent region intersects a requested one, because the
    /// two children of one axis partition the parent's region.
    fn child_keys(
        &self,
        key: &OutputKey,
        axes: &[usize],
        wanted: Option<&[InputKey]>,
        child_limit: (usize, &'static str),
    ) -> Result<Vec<OutputKey>> {
        let (max_children, limit) = child_limit;
        let intersects = |child: &OutputKey| {
            wanted.is_none_or(|wanted| {
                wanted
                    .iter()
                    .any(|region| prefixes_overlap(&child.prefix, region))
            })
        };
        let mut children = if intersects(key) {
            vec![key.clone()]
        } else {
            Vec::new()
        };
        if children.len() > max_children {
            return Err(PartitionedTreeTNError::ResourceLimit {
                operation: "merge-refine child planning",
                limit,
                value: children.len(),
            });
        }
        for &axis_index in axes {
            // INVARIANT: axes come from refining_axes for this validated key.
            let depth = checked_add(key.prefix[axis_index].0, 1)?;
            let mut next = Vec::new();
            for child in children {
                for bit in 0..2usize {
                    let mut extended = child.clone();
                    extended.prefix[axis_index] = (
                        depth,
                        child.prefix[axis_index]
                            .1
                            .checked_mul(2)
                            .and_then(|value| value.checked_add(bit))
                            .ok_or_else(|| {
                                invalid("output prefix exceeds usize coordinate capacity")
                            })?,
                    );
                    if !intersects(&extended) {
                        continue;
                    }
                    if next.len() >= max_children {
                        return Err(PartitionedTreeTNError::ResourceLimit {
                            operation: "merge-refine child planning",
                            limit,
                            value: checked_add(next.len(), 1)?,
                        });
                    }
                    next.push(extended);
                }
            }
            children = next;
        }
        Ok(children)
    }

    /// Total number of selected bits across every axis.
    fn bit_count(&self) -> usize {
        self.axes.iter().map(|axis| axis.inputs.len()).sum()
    }

    /// The spectator-only part of a patch support.
    fn spectator_part(&self, projector: &Projector) -> Projector {
        let mut projector = projector.clone();
        for axis in &self.axes {
            for index in axis.inputs.iter().chain(axis.outputs.iter()) {
                projector.remove(index);
            }
        }
        projector
    }
}

/// Validate the input leaves and return their per-axis prefix keys.
///
/// Runs on patch supports only, so an unsupported partition is rejected before the
/// operator is applied to any patch. The caller supplies only projectors whose
/// spectator constraints are compatible with the same disjoint spectator cell.
fn validate_leaf_geometry<'a>(
    projectors: impl Iterator<Item = &'a Projector>,
    geometry: &ScheduleGeometry,
    coverage: CoverageContract,
) -> Result<BTreeSet<InputKey>> {
    let projectors: Vec<&Projector> = projectors.collect();
    let bits = geometry.bit_count();
    let shift =
        u32::try_from(bits).map_err(|_| PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    let full = 1usize
        .checked_shl(shift)
        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    let mut leaves: BTreeSet<InputKey> = BTreeSet::new();
    // The Kraft sum of the total prefix lengths, in units of `2^-bits`: a
    // prefix-free set has sum at most `full`, and exactly `full` when it covers the
    // whole input domain.
    let mut kraft = 0usize;
    for projector in &projectors {
        let key = geometry.input_prefix(projector).ok_or_else(|| {
            invalid(
                "every preimage patch must fix a contiguous prefix of each coordinate group and leave the trailing selected indices free",
            )
        })?;
        if !leaves.insert(key.clone()) {
            return Err(invalid(
                "input leaves must not repeat a selected-coordinate assignment",
            ));
        }
        let depth: usize = key.iter().map(|(depth, _)| *depth).sum();
        if depth > bits {
            return Err(invalid(
                "an input leaf must not fix more selected bits than the schedule has",
            ));
        }
        let weight = 1usize
            .checked_shl(
                u32::try_from(bits - depth)
                    .map_err(|_| PartitionedTreeTNError::LogicalParameterCountOverflow)?,
            )
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
        kraft = checked_add(kraft, weight)?;
    }
    // Prefix-free: two leaves whose prefixes nest on every axis would cover part
    // of the same region, so they would overlap. All supplied spectators are
    // compatible with the same disjoint cell, so they agree wherever both fix an
    // index. Two original patch projectors therefore overlap exactly when their
    // selected prefixes nest. Keep #1329's trie path rather than scanning pairs.
    if has_overlapping_pair(&projectors, false) {
        return Err(invalid(
            "input leaves must not overlap: on every axis one leaf's prefix must not be a prefix of the other's selected indices, because the two would cover the same coordinates",
        ));
    }
    if coverage == CoverageContract::Complete && kraft != full {
        return Err(invalid(
            "input leaves must cover every selected-coordinate assignment of the binary selection, or select CoverageContract::ZeroForMissingLeaves",
        ));
    }
    Ok(leaves)
}

/// Whether two per-axis prefix keys overlap, in the sense that their per-axis
/// prefixes nest on every axis.
///
/// Nesting is tested per axis in either direction: axis 0 may have `key` shorter
/// than `other` while axis 1 has it longer. Two regions overlap exactly when every
/// axis overlaps, because then they share a sub-rectangle of the coordinates.
/// Output requests use the same selected-coordinate prefix representation.
fn prefixes_overlap(key: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    key.iter()
        .zip(other)
        .all(|(&(depth, value), &(other_depth, other_value))| {
            if depth <= other_depth {
                u32::try_from(other_depth - depth)
                    .ok()
                    .and_then(|shift| other_value.checked_shr(shift))
                    .unwrap_or(0)
                    == value
            } else {
                u32::try_from(depth - other_depth)
                    .ok()
                    .and_then(|shift| value.checked_shr(shift))
                    .unwrap_or(0)
                    == other_value
            }
        })
}

/// Schedule `operator` on `selection` as a level-coupled merge-refine trajectory.
///
/// `preimage` must already be partitioned into dyadic input leaves of the `d`
/// selected binary indices. Spectator constraints may differ: the scheduler
/// prepares disjoint spectator cells and validates the selected leaves in each
/// cell before applying the operator. A leaf fixes a contiguous prefix of those
/// indices, so leaf depths may differ, but the leaves must form a prefix code:
/// no leaf may fix a prefix of
/// another leaf's indices. By default they must cover all `2^d` coordinate
/// assignments; with [`MergeRefineOptions::coverage`] set to
/// [`CoverageContract::ZeroForMissingLeaves`] omitted assignments are accepted and
/// contribute exactly zero. Complete coverage is required separately in each
/// represented spectator cell; unrepresented spectator space is outside the input
/// support. Level zero applies the complete transform once per original patch;
/// level `t` merges the input siblings by removing the constraint on
/// `k_(d-t+1)` and restricts the sum to each child output prefix fixing `r_t`.
/// Overlapping spectator constraints use a common grid of only their varying
/// indices, bounded by `max_work_items` and `max_terms`; already disjoint
/// spectator groups need no grid. Images are then restricted exactly to those
/// cells without repeating the transform. Output projectors retain the cell's
/// spectator constraints, so the output regions stay disjoint.
/// Restriction happens before addition, so no sum over the whole output domain
/// is assembled and every computed object is reused level by level.
///
/// Operator node names may have a different type from the state node names;
/// sorted operator nodes bind positionally to `selection` before owner grouping.
/// `center` is an existing node used by local operator application. `subset`
/// pins the reference scale exactly as in
/// [`ReconstructionTarget::from_subset_operator`]: `unitary = true` uses the
/// preimage scale, otherwise it is multiplied by the selected-space operator's
/// Frobenius norm. `tolerance` supplies `max(atol, rtol * reference_scale)`.
/// `options` selects the output depth, the work limit, the soft rank goal, the
/// covered input leaves, and the output regions the caller needs.
///
/// With [`MergeRefineOptions::output_regions`] set, only the output regions that
/// intersect one of the requested regions are restricted, merged and returned, so
/// the counters, the reported bound and [`MergeRefineResult::regions`] describe
/// the selected part of the output and not the whole transform. A requested region
/// that only partially overlaps a refined region, or that has per-axis depths the
/// refined level cannot reproduce, yields the schedule cells that intersect it.
///
/// With [`MergePolicy::Exact`] and the exact
/// [`MergeRefineOptions::application`], nothing is truncated and the reported
/// bound is exactly zero. With a goal the trajectory is adaptive and the decision
/// is made per axis: an output region is merged without splitting first and stops on
/// every axis as soon as that candidate fits the goal; otherwise the region probes
/// each axis that still has an output bit on its own, refines that axis only when its
/// children store no more parameters in total than the merged candidate, and fixes
/// output bits only on the axes that pass. An axis that stops keeps the region's
/// prefix on that axis for good, while the other axes keep refining and the input
/// siblings keep merging on every axis; a region whose axes have all stopped keeps
/// its output key and still merges its input siblings on every later level. A merged
/// pair is combined into one term whenever that fits the goal or lowers the bond
/// dimension, otherwise both operands stay as separate terms of the region's
/// superposition.
///
/// Every approximation is measured where it happens and recorded once in the
/// report: an application error belongs to level zero, and a truncation residual or
/// dropped norm belongs to the level and region that measured it. Components of one
/// level live in disjoint regions and combine by the Euclidean norm; components of
/// different levels can be nested and add by the triangle inequality, so a component
/// is never counted once per region it later spreads into. The result never exceeds
/// the allowance: the level shares are allocated from what the application error
/// leaves, and a level spends only what it measures. A rejected probe contributes no
/// reported component, and a region whose terms were all dropped is omitted from the
/// result, because it has nothing to expose, while its measured norm stays in the
/// report. Reaching [`MergeRefineOptions::max_terms`] returns a resource-limit error
/// instead of silently relaxing accuracy.
///
/// Output placement follows the subset-operator convention: `r_j` lands on the
/// selected index that carried `k_(d+1-j)`, so a contiguous output prefix fixes
/// the most significant frequency bits without an extra reversal.
///
/// Sibling terms are merged pairwise at every level, and each merge decides on
/// its own whether to keep the pair combined. No sum of more than two terms is
/// formed, so this routine takes no
/// [`SumEngine`](tensor4all_treetn::SumEngine): for two terms the binary add
/// and the N-ary direct sum do the same work.
///
/// Every leaf application, projection, addition, truncation, and norm runs on
/// `exec`, which must be a host engine; the schedule never enters the
/// process-global backend. The preimage and the operator must contain
/// untracked tensors. Use [`ReconstructionTarget::from_partition`] with the same
/// engine to pin a partition's reference scale. All merge policies and
/// application modes are supported; [`OperatorApplication::Measured`] supports
/// the Naive, Zip-up, Fit, and SRC methods.
///
/// The subset plan requires one input and one output mapping per operator
/// node. It assigns each operator node to its preimage owner and builds a
/// quotient topology from the selected owner nodes. The application extends
/// the operator over spectator nodes.
///
/// # Errors
/// Returns [`PartitionedTreeTNError::InvalidOptions`] for a non-host `exec`,
/// tracked tensors in the preimage or the operator, invalid subset-operator
/// mappings, a non-binary or empty
/// selection, an `output_depth` above the selection depth, an empty
/// coordinate group, `usize::BITS` or more selected indices across all
/// coordinate groups (or in the selection without groups), an empty
/// [`MergeRefineOptions::output_regions`], an [`OutputRegion`] that lists a
/// different number of axes than the coordinate groups, fixes more bits than
/// its group has output indices, or has a prefix
/// that does not fit its depth, a `max_work_items`
/// limit below the present input-leaf count, a preimage
/// whose leaves do not form a valid dyadic prefix code or do not cover the
/// requested contract, non-finite tolerances, and non-finite or non-positive
/// checked counts; [`PartitionedTreeTNError::ResourceLimit`] when a level holds
/// more than `max_work_items` items or the retained term count exceeds
/// `max_terms`, and before any application when the state is a tree that is
/// not a chain and the exact application of some leaf is estimated to form a
/// zip-up block above `2^28` elements (as for
/// [`ReconstructionTarget::from_subset_operator`]);
/// [`PartitionedTreeTNError::InvalidOptions`]
/// again when the measured application error of
/// [`OperatorApplication::Measured`] already exceeds the allowance, for a
/// [`OperatorApplication::Certified`] or [`OperatorApplication::Isometric`]
/// share outside `(0, 1]`, for a certified application on a state that is not a
/// chain, for a certified leaf that cannot meet its budget even at full rank,
/// and for an isometric application whose options are not Fit, whose
/// `defect` is negative or not finite, or whose subset is not declared unitary;
/// [`PartitionedTreeTNError::TreeTN`], before any application, when an
/// isometric application's [`ApplyOptions`] fail
/// [`ApplyOptions::validate`] (a zero bond cap or an invalid SVD threshold);
/// [`PartitionedTreeTNError::IsometricBudgetUnreachable`] when an isometric
/// leaf misses its budget after its retries, or before any fit when its
/// defect term alone exceeds that budget;
/// [`PartitionedTreeTNError::RefinementTooLarge`] when the varying spectator
/// coordinate grid exceeds the work or term limit (before tensor operations);
/// [`PartitionedTreeTNError::ResourceLimit`] when its refined leaf count exceeds
/// those limits; [`PartitionedTreeTNError::CertifiedMemoryLimit`], with the
/// estimate and the limit, when a certified leaf's memory estimate exceeds its
/// `memory_limit`, before that leaf is applied; and the operator-mapping,
/// node-merging, application, projection, addition, and backend errors reported
/// by the underlying TreeTN operations. Among these, the host session refuses
/// compact (diagonal or structured) operator tensors rather than densifying
/// them; only the uniform identity that fills a spectator node is applied in
/// compact form, so build operator tensors densely.
///
/// # Examples
///
/// ```
/// use std::collections::HashMap;
/// use tensor4all_core::{DynIndex, IdxTensor};
/// use tensor4all_partitionedtreetn::{
///     reconstruction::*, PartitionedTreeTN, Projector, SubDomainTreeTN,
/// };
/// use tensor4all_tensorbackend::CpuEngine;
/// use tensor4all_treetn::{IndexMapping, LinearOperator, TreeTN};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut engine = CpuEngine::serial();
/// let site = DynIndex::new_dyn(2);
/// // The preimage is split into the two dyadic input leaves x = 0 and x = 1.
/// let leaf = |value: usize| -> Result<SubDomainTreeTN, Box<dyn std::error::Error>> {
///     let tree = TreeTN::from_tensors(
///         vec![IdxTensor::from_dense(vec![site.clone()], vec![3.0, 4.0])?],
///         vec![0usize],
///     )?;
///     Ok(SubDomainTreeTN::new(tree, Projector::from_pairs([(site.clone(), value)])?)?)
/// };
/// let preimage = ReconstructionTarget::from_partition(
///     &PartitionedTreeTN::from_subdomains(vec![leaf(0)?, leaf(1)?])?,
///     &mut engine,
/// )?;
///
/// // A 2x2 identity operator written as a one-node MPO.
/// let internal_input = DynIndex::new_dyn(2);
/// let internal_output = DynIndex::new_dyn(2);
/// let mpo = TreeTN::from_tensors(
///     vec![IdxTensor::from_dense(
///         vec![internal_input.clone(), internal_output.clone()],
///         vec![1.0, 0.0, 0.0, 1.0],
///     )?],
///     vec![0usize],
/// )?;
/// let mut input_mapping = HashMap::new();
/// input_mapping.insert(
///     0usize,
///     IndexMapping { true_index: site.clone(), internal_index: internal_input },
/// );
/// let mut output_mapping = HashMap::new();
/// output_mapping.insert(
///     0usize,
///     IndexMapping { true_index: site.clone(), internal_index: internal_output },
/// );
/// let operator = LinearOperator::new(mpo, input_mapping, output_mapping)?;
///
/// let result = schedule_merge_refine(
///     &preimage,
///     &0,
///     &operator,
///     std::slice::from_ref(&site),
///     &SubsetOperatorOptions { unitary: true },
///     ReconstructionTolerance { rtol: 1e-12, atol: 0.0 },
///     &MergeRefineOptions::default(),
///     &mut engine,
/// )?;
///
/// // One complete transform per leaf, one level, one addition per output child.
/// assert_eq!(result.report().applied_operator_count, 2);
/// assert_eq!(result.report().additions, 2);
/// assert_eq!(result.report().work_items_per_level, vec![2, 2]);
/// assert_eq!(result.report().region_count, 2);
/// assert_eq!(result.report().error_bound, 0.0);
/// assert!((result.report().reference_scale - 5.0).abs() < 1e-12);
/// // The fully refined result is the original state, split by output coordinate.
/// assert!((result.into_partition()?.norm()? - 5.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[allow(clippy::too_many_arguments)] // `exec` follows the schedule arguments.
pub fn schedule_merge_refine<V, OperatorV>(
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operator: &LinearOperator<IdxTensor, OperatorV>,
    selection: &[DynIndex],
    subset: &SubsetOperatorOptions,
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
    exec: &mut dyn ExecutionEngine,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut session = host_session(exec)?;
    preimage.ensure_untracked()?;
    ensure_untracked_tree(operator.mpo())?;
    schedule_merge_refine_on_session(
        preimage,
        center,
        SubsetOperators::Single(operator, subset),
        selection,
        tolerance,
        options,
        &mut session,
    )
}

enum SubsetOperators<'a, OperatorV>
where
    OperatorV: Clone + Hash + Eq + Send + Sync + Debug,
{
    Single(
        &'a LinearOperator<IdxTensor, OperatorV>,
        &'a SubsetOperatorOptions,
    ),
    Product(
        &'a [(&'a LinearOperator<IdxTensor, OperatorV>, &'a [DynIndex])],
        &'a SubsetOperatorOptions,
    ),
}

#[allow(clippy::too_many_arguments)] // The session follows the schedule arguments.
fn schedule_merge_refine_on_session<V, OperatorV>(
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operators: SubsetOperators<'_, OperatorV>,
    selection: &[DynIndex],
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
    session: &mut Session<'_>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    schedule_merge_refine_with_execution(
        preimage,
        center,
        operators,
        selection,
        tolerance,
        options,
        &mut ScheduleExecution::Session(session),
    )
}

// INVARIANT: serial and lane routes share this single scheduler implementation.
#[allow(clippy::too_many_arguments)]
fn schedule_merge_refine_with_execution<V, OperatorV>(
    preimage: &ReconstructionTarget<V>,
    center: &V,
    operators: SubsetOperators<'_, OperatorV>,
    selection: &[DynIndex],
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
    execution_route: &mut ScheduleExecution<'_, '_>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
    OperatorV: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    validate_tolerance(tolerance)?;
    if let Some(share) = options.application.share() {
        if !(share > 0.0 && share <= 1.0) {
            return Err(invalid(
                "the certified or isometric application's share of the allowance must lie in (0, 1]",
            ));
        }
    }
    if let OperatorApplication::Isometric {
        options: apply_options,
        defect,
        ..
    } = &options.application
    {
        validate_isometric_options(apply_options, *defect)?;
        let subset = match &operators {
            SubsetOperators::Single(_, subset) | SubsetOperators::Product(_, subset) => subset,
        };
        if !subset.unitary {
            return Err(invalid(
                "OperatorApplication::Isometric requires SubsetOperatorOptions::unitary = true, which asserts the isometry",
            ));
        }
    }
    let mut geometry = ScheduleGeometry::new(selection, options.coordinate_groups.as_deref())?;
    let levels = geometry.level_count();
    let output_depth = options.output_depth.unwrap_or(levels);
    if output_depth > levels {
        return Err(invalid(
            "output_depth must not exceed the longest coordinate group",
        ));
    }
    if options
        .output_split_depth
        .is_some_and(|split_depth| split_depth > levels)
    {
        return Err(invalid(
            "output_split_depth must not exceed the longest coordinate group",
        ));
    }
    // A requested output region is a prefix key. `None` computes every region, so
    // the unselected trajectory is untouched.
    let wanted: Option<Vec<InputKey>> = match options.output_regions.as_deref() {
        None => None,
        Some([]) => {
            return Err(invalid(
                "output_regions must name at least one region when specified",
            ))
        }
        Some(regions) => Some(
            regions
                .iter()
                .map(|region| geometry.output_prefix(region))
                .collect::<Result<Vec<_>>>()?,
        ),
    };
    // Validate the dyadic input geometry before applying any operator, so an
    // unsupported partition costs no transform work.
    let input_count = preimage.patch_projectors().count();
    if input_count > options.max_work_items {
        return Err(invalid(
            "max_work_items must cover every present input leaf; raise the limit or reduce the selection",
        ));
    }
    let leaf_count = spectators::prepare(
        preimage.patch_projectors(),
        &mut geometry,
        options.coverage,
        options.max_work_items,
        options.max_terms,
    )?;
    if preimage.patch_projectors().next().is_none() {
        // An empty preimage has no site topology to apply the operator to. Under
        // the zero-for-missing coverage contract every leaf is missing, so the
        // target is exactly zero and the schedule returns no region.
        let reference_scale = preimage.reference_scale();
        return Ok(MergeRefineResult {
            regions: Vec::new(),
            report: MergeRefineReport {
                reference_scale,
                absolute_tolerance: absolute_allowance(tolerance, reference_scale)?,
                error_bound: 0.0,
                merge_policy: options.merge_policy,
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
        });
    }

    let tolerance_plans = if options.merge_policy == MergePolicy::Tolerance {
        Some(tolerance::plan(preimage, &geometry, output_depth)?)
    } else {
        None
    };

    let application = match &options.application {
        OperatorApplication::Exact => LeafApplication::Exact,
        OperatorApplication::Measured(requested) => LeafApplication::Measured(requested),
        OperatorApplication::Certified {
            share,
            memory_limit,
        } => LeafApplication::Certified {
            share: *share,
            memory_limit: *memory_limit,
            tolerance,
        },
        OperatorApplication::Isometric {
            options: apply_options,
            share,
            defect,
            norm,
        } => LeafApplication::Isometric {
            options: apply_options,
            share: *share,
            defect: *defect,
            norm: *norm,
            tolerance,
        },
    };
    let prepared = match (&mut *execution_route, operators) {
        (ScheduleExecution::Session(session), SubsetOperators::Single(operator, subset)) => {
            preimage.prepare_subset_images_on_session(
                center,
                operator,
                selection,
                subset,
                application,
                session,
            )?
        }
        (ScheduleExecution::Session(session), SubsetOperators::Product(factors, subset)) => {
            preimage.prepare_product_images_on_session(
                center,
                factors,
                selection,
                subset,
                application,
                session,
            )?
        }
        (ScheduleExecution::Lanes(lanes), SubsetOperators::Single(operator, subset)) => preimage
            .prepare_subset_images_on_lanes(
                center,
                operator,
                selection,
                subset,
                application,
                options.max_parallel_leaf_applications,
                lanes,
            )?,
        (ScheduleExecution::Lanes(lanes), SubsetOperators::Product(factors, subset)) => preimage
            .prepare_product_images_on_lanes(
                center,
                factors,
                selection,
                subset,
                application,
                options.max_parallel_leaf_applications,
                lanes,
            )?,
    };
    let finish = ScheduleFinish {
        prepared,
        geometry,
        wanted,
        leaf_count,
        output_depth,
        tolerance_plans,
    };
    match execution_route {
        ScheduleExecution::Session(session) => {
            let mut execution = MergeExecution::Session(session);
            finish_merge_refine(finish, center, tolerance, options, &mut execution)
        }
        ScheduleExecution::Lanes(lanes) => {
            let mut execution = MergeExecution::Lanes(lanes);
            finish_merge_refine(finish, center, tolerance, options, &mut execution)
        }
    }
}

struct ScheduleFinish<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    prepared: super::target::PreparedImages<V>,
    geometry: ScheduleGeometry,
    wanted: Option<Vec<InputKey>>,
    leaf_count: usize,
    output_depth: usize,
    tolerance_plans: Option<Vec<tolerance::Plan>>,
}

fn finish_merge_refine<V>(
    finish: ScheduleFinish<V>,
    center: &V,
    tolerance: ReconstructionTolerance,
    options: &MergeRefineOptions<V>,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<MergeRefineResult<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let ScheduleFinish {
        prepared,
        geometry,
        wanted,
        leaf_count,
        output_depth,
        tolerance_plans,
    } = finish;
    let super::target::PreparedImages { images, scale } = prepared;
    let allowance = absolute_allowance(tolerance, scale)?;
    // Live output regions, keyed by their prefix value, each holding one item per
    // input prefix that has not been merged away yet.
    let mut level: BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>> = BTreeMap::new();
    let applied_operator_count = images.len();
    let mut normalization_projections = 0usize;
    let mut application_error = 0.0_f64;
    // INVARIANT: prepared images and source_groups both follow the preimage's
    // canonical patch order. Each recorded membership was validated before any
    // tensor operation, so initialization visits only actual source/cell pairs.
    for (prepared, groups) in images.into_iter().zip(&geometry.source_groups) {
        // `validate_leaf_geometry` already accepted this support, so its selected
        // prefix is present and contiguous.
        let leaf = geometry.input_prefix(&prepared.source).ok_or_else(|| {
            invalid(
                "every preimage patch must fix a contiguous prefix of the selected indices and leave the trailing selected indices free",
            )
        })?;
        // Level zero: one complete transform per leaf over the whole output
        // domain, carrying only the measured application error of that leaf.
        application_error = finite(application_error + prepared.error)?;
        for &group in groups {
            let cell = &geometry.spectators[group];
            let value = if prepared.image.projector() == cell {
                prepared.image.clone()
            } else {
                normalization_projections = checked_add(normalization_projections, 1)?;
                execution
                    .project(&prepared.image, cell)?
                    .ok_or_else(|| invalid("spectator cell must intersect its source image"))?
            };
            level
                .entry(geometry.root_output(group))
                .or_default()
                .insert(leaf.clone(), Item::single(value));
        }
    }
    if application_error > allowance {
        return Err(invalid(
            "the measured application error exceeds the global allowance; relax the tolerance or the measured application's options",
        ));
    }
    // The legacy rank-goal allocator conservatively reserves probe costs in L1.
    // Tolerance mode instead spends only each retained level component in L2.
    // In either mode the measured application
    // error is charged first, and what is left is split over the levels that are
    // still to come and over the share-sized charges the current level can make.
    // A charge is one dropped norm or one accepted truncation residual, so it is
    // bounded by the sum of the operand term counts of every merge that level
    // performs. A restriction is nonexpansive and therefore carries no new cost, and
    // a rejected truncation candidate costs nothing, while a discarded region probe
    // (an unkept merged candidate or an axis' unkept children) is charged to its
    // level only for what its own merges measured, without a reported component.
    let mut remaining = finite(allowance - application_error)?;
    // Measured components, grouped by the level and the region where they were
    // measured. A component is confined to the region that measured it, so two
    // components of one level live in disjoint regions and combine by the Euclidean
    // norm, while components of different levels can be nested and combine by the
    // triangle inequality. Original application errors are charged globally,
    // before their images spread into selected-prefix or spectator regions.
    let mut components: Vec<BTreeMap<OutputKey, f64>> = Vec::with_capacity(output_depth + 1);
    // The original full-domain application errors are charged once globally.
    // Restricting the same image into several disjoint spectator cells does not
    // repeat that error; subsequent level components have disjoint cell supports.
    components.push(BTreeMap::new());

    let mut counters = MergeCounters {
        peak_work_items: leaf_count,
        projections: normalization_projections,
        ..MergeCounters::default()
    };
    let mut work_items_per_level = Vec::with_capacity(output_depth + 1);
    work_items_per_level.push(leaf_count);
    check_term_budget(&level, options.max_terms)?;
    let mut level_reports = Vec::with_capacity(output_depth);
    for level_index in 1..=output_depth {
        let before = (
            counters.additions,
            counters.compression_attempts,
            counters.compressions,
            counters.dropped_terms,
        );
        let remaining_before = remaining;
        // Track this level's own transient peak; the run-wide peak is restored below.
        let transient_before = std::mem::take(&mut counters.max_transient_bond_dim);
        let tolerance_plan = tolerance_plans
            .as_ref()
            .and_then(|plans| plans.get(level_index - 1));
        let levels_left = output_depth - level_index + 1;
        let charges = if tolerance_plan.is_some() {
            0
        } else {
            level_charge_bound(
                &level,
                &geometry,
                level_index,
                wanted.as_deref(),
                usize::MAX,
            )?
        };
        // The legacy exact path uses zero share: it can drop exact cancellation
        // but never a small nonzero contribution. Tolerance mode computes its
        // separate region/child shares inside tolerance::advance.
        let share = if options.merge_policy.rank_goal().is_none() {
            0.0
        } else {
            level_share(remaining, levels_left, charges)?
        };
        let allocated_error = if let Some(plan) = tolerance_plan {
            if plan.active {
                finite(remaining / plan.merging_levels_left as f64)?
            } else {
                0.0
            }
        } else if options.merge_policy.rank_goal().is_some() && charges > 0 {
            finite(remaining / levels_left as f64)?
        } else {
            0.0
        };
        let mut level_components: BTreeMap<OutputKey, f64> = BTreeMap::new();
        let mut spent = 0.0_f64;
        let mut next: BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>> = BTreeMap::new();
        if tolerance_plan.is_some() {
            let context = ProbeContext {
                geometry: &geometry,
                center,
                options,
                level_index,
                share: 0.0,
            };
            (next, level_components) = tolerance::advance(
                &context,
                std::mem::take(&mut level),
                level_index,
                wanted.as_deref(),
                allocated_error,
                &mut counters,
                execution,
            )?;
        } else {
            for (region, items) in std::mem::take(&mut level) {
                let context = ProbeContext {
                    geometry: &geometry,
                    center,
                    options,
                    level_index,
                    share,
                };
                let axes = geometry.refining_axes_with_cap(
                    &region,
                    level_index,
                    options.output_split_depth,
                );
                if axes.is_empty() {
                    // Every axis has stopped refining or fixed all of its output bits,
                    // so the region keeps its output key and runs the merge half of the
                    // level: it consolidates its input siblings there for the remaining
                    // levels instead of freezing one term per leaf.
                    let (merged, incurred) =
                        merge_own_region(&context, &region, &items, &mut counters, execution)?;
                    spent = finite(spent + incurred)?;
                    if incurred > 0.0 {
                        level_components.insert(region.clone(), incurred);
                    }
                    next.insert(region, merged);
                    continue;
                }
                // Refine each axis on its own decision and fix output bits only on the
                // axes that pass, so an axis that does not pay off keeps the region's
                // prefix and stops for good while its siblings keep refining. Without a
                // rank goal every axis refines, which is the uniform exact trajectory
                // and needs no probe.
                let mut passing: Vec<usize> = Vec::with_capacity(axes.len());
                // Probe children of each passing axis, in `passing` order.
                let mut probes: Vec<Vec<ChildRegion<V>>> = Vec::new();
                if let Some(goal) = options.merge_policy.rank_goal() {
                    // Merge this region's own input siblings first: that candidate is
                    // exactly what a region that stops keeps, so it is the baseline the
                    // decision and every axis' split guard compare against.
                    let (merged, incurred) =
                        merge_own_region(&context, &region, &items, &mut counters, execution)?;
                    spent = finite(spent + incurred)?;
                    if max_rank(&merged) <= goal {
                        // The merge this region would keep already fits the goal, so no
                        // axis is split and no child is probed. Every refining axis stops
                        // here: the key keeps its prefix, so none of them refines again.
                        counters.stopped_regions =
                            checked_add(counters.stopped_regions, axes.len())?;
                        if incurred > 0.0 {
                            level_components.insert(region.clone(), incurred);
                        }
                        next.insert(region, merged);
                        continue;
                    }
                    let unsplit_parameters = region_parameters(&merged)?;
                    for &axis in &axes {
                        let mut children = Vec::with_capacity(2);
                        let mut child_parameters = 0usize;
                        for child in geometry.child_keys(
                            &region,
                            &[axis],
                            wanted.as_deref(),
                            (usize::MAX, "max_work_items"),
                        )? {
                            let projector = geometry.output_projector(&child)?;
                            let mut child_incurred = 0.0_f64;
                            let child_items = restrict_and_merge(
                                &context,
                                &items,
                                &projector,
                                &mut counters,
                                &mut child_incurred,
                                execution,
                            )?;
                            // The probe costs its measured components even when this
                            // axis stops, but only a kept child is reported as a
                            // component of the level.
                            spent = finite(spent + child_incurred)?;
                            child_parameters =
                                checked_add(child_parameters, region_parameters(&child_items)?)?;
                            children.push((child, child_items, child_incurred));
                        }
                        // Splitting one axis must pay for its extra region: one split keeps
                        // one region per output child and a projected child still keeps
                        // every output site axis, so that axis' children may store no more
                        // parameters in total than the merged candidate they replace.
                        if split_pays(unsplit_parameters, child_parameters) {
                            passing.push(axis);
                            probes.push(children);
                        } else {
                            counters.stopped_regions = checked_add(counters.stopped_regions, 1)?;
                        }
                    }
                    if passing.is_empty() {
                        // Every refining axis stopped here. The discarded child probes were
                        // charged above and stay out of the reported bound; the merged
                        // candidate this region keeps is not.
                        if incurred > 0.0 {
                            level_components.insert(region.clone(), incurred);
                        }
                        next.insert(region, merged);
                        continue;
                    }
                    // The merged candidate was a probe as well: it was charged above and
                    // stays out of the reported bound because the children are kept.
                } else {
                    passing = axes;
                }
                // One passing axis already has its children from the probe, so its split
                // costs its two probes and nothing more. Two or more passing axes need
                // the joint children over exactly those axes.
                let children = if passing.len() == 1 && options.merge_policy.rank_goal().is_some() {
                    probes.pop().unwrap_or_default()
                } else {
                    // Only a single passing axis can reuse its probes, so the others are
                    // released before the joint children are materialized.
                    probes.clear();
                    let child_keys = geometry.child_keys(
                        &region,
                        &passing,
                        wanted.as_deref(),
                        (usize::MAX, "max_work_items"),
                    )?;
                    let mut children = Vec::with_capacity(child_keys.len());
                    for child in child_keys {
                        let projector = geometry.output_projector(&child)?;
                        let mut incurred = 0.0_f64;
                        let child_items = restrict_and_merge(
                            &context,
                            &items,
                            &projector,
                            &mut counters,
                            &mut incurred,
                            execution,
                        )?;
                        spent = finite(spent + incurred)?;
                        children.push((child, child_items, incurred));
                    }
                    children
                };
                counters.record_refinement(passing.len(), children.len())?;
                for (child, child_items, incurred) in children {
                    if incurred > 0.0 {
                        level_components.insert(child.clone(), incurred);
                    }
                    next.insert(child, child_items);
                }
            }
        }
        let live_items: usize = next.values().map(|items| items.len()).sum();
        // Nonuniform input leaves can hold more items than the initial leaf count,
        // because each refined region keeps its own copy of the unmerged prefixes,
        // so the work limit is enforced on every level.
        if live_items > options.max_work_items {
            return Err(PartitionedTreeTNError::ResourceLimit {
                operation: "merge-refine scheduling",
                limit: "max_work_items",
                value: live_items,
            });
        }
        counters.peak_work_items = counters.peak_work_items.max(live_items);
        work_items_per_level.push(live_items);
        level = next;
        check_term_budget(&level, options.max_terms)?;
        let retained_bound = level_components
            .values()
            .try_fold(0.0_f64, |total, bound| finite(total.hypot(*bound)))?;
        if tolerance_plan.is_some() {
            spent = retained_bound;
        }
        components.push(level_components);
        remaining = finite((remaining - spent).max(0.0))?;
        // INVARIANT: checked work counters only increase during a level.
        level_reports.push(MergeRefineLevelReport {
            level: level_index,
            merging_levels_left: tolerance_plan.map(|plan| plan.merging_levels_left),
            allocated_error,
            allocated_error_squared: 0.0,
            error_bound: retained_bound,
            remaining_before,
            remaining_after: remaining,
            budget_spent: spent,
            unused_allocation: finite((allocated_error - retained_bound).max(0.0))?,
            additions: counters.additions - before.0,
            compression_attempts: counters.compression_attempts - before.1,
            compressions: counters.compressions - before.2,
            dropped_terms: counters.dropped_terms - before.3,
            max_transient_bond_dim: counters.max_transient_bond_dim,
            live_regions: live_regions(&level)?,
        });
        counters.max_transient_bond_dim = counters.max_transient_bond_dim.max(transient_before);
    }
    // Regions that survived the last level keep the input prefixes they hold at
    // that depth, including the regions that stopped refining early and kept
    // merging their siblings. The caller consumes their terms through `regions()`.

    let mut max_bond_dim = 0usize;
    let mut logical_parameters = 0usize;
    // Group retained terms by output region: terms of one output prefix region
    // overlap, so they stay in one region entry that `regions()` exposes as a
    // superposition and `into_partition()` rejects.
    let mut grouped: BTreeMap<OutputKey, MergeRefineRegion<V>> = BTreeMap::new();
    for (region, items) in level {
        let output = geometry.output_projector(&region)?;
        for (input_key, item) in items {
            let input = geometry.input_projector(&input_key)?;
            for value in item.terms {
                max_bond_dim = max_bond_dim.max(value.max_bond_dim());
                logical_parameters = logical_parameters
                    .checked_add(logical_parameter_count(&value)?)
                    .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
                match grouped.entry(region.clone()) {
                    Entry::Vacant(slot) => {
                        slot.insert(MergeRefineRegion::new(output.clone(), input.clone(), value));
                    }
                    Entry::Occupied(mut slot) => slot.get_mut().push(input.clone(), value),
                }
            }
        }
    }
    let regions: Vec<MergeRefineRegion<V>> = grouped.into_values().collect();
    // Components of different levels can be nested, so they add by the triangle
    // inequality, while the components of one level live in disjoint regions and
    // therefore combine by the Euclidean norm.
    let mut error_bound = application_error;
    for level_components in &components {
        let level_bound = level_components
            .values()
            .try_fold(0.0_f64, |total, bound| finite(total.hypot(*bound)))?;
        error_bound = finite(error_bound + level_bound)?;
    }
    let term_count = regions.iter().map(|region| region.terms.len()).sum();
    let reference_scale = scale;
    let report = MergeRefineReport {
        reference_scale,
        absolute_tolerance: allowance,
        error_bound,
        merge_policy: options.merge_policy,
        application_error_bound: Some(application_error),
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
        stopped_regions: counters.stopped_regions,
        pruned_regions: counters.pruned_regions,
        region_count: regions.len(),
        term_count,
        max_bond_dim,
        max_transient_bond_dim: counters.max_transient_bond_dim,
        logical_parameters,
    };
    Ok(MergeRefineResult { regions, report })
}

/// Everything one level's region probes share: the geometry, the compression center,
/// the options, and this level's share of the remaining allowance.
#[derive(Clone, Copy)]
struct ProbeContext<'a, V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    geometry: &'a ScheduleGeometry,
    center: &'a V,
    options: &'a MergeRefineOptions<V>,
    level_index: usize,
    share: f64,
}

/// One work item: the superposition of its terms for one input prefix region.
#[derive(Debug, Clone)]
struct Item<V>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    /// Retained terms of the superposition. The measured components that bound
    /// them are recorded once, in the ledger of the region where they were measured.
    terms: Vec<SubDomainTreeTN<V>>,
}

impl<V> Item<V>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    fn single(value: SubDomainTreeTN<V>) -> Self {
        Self { terms: vec![value] }
    }

    /// Largest retained bond dimension over the item's terms.
    fn max_rank(&self) -> usize {
        self.terms
            .iter()
            .map(SubDomainTreeTN::max_bond_dim)
            .max()
            .unwrap_or(0)
    }

    /// Restrict every term to `projector`, dropping terms that vanish there.
    ///
    /// Restriction is nonexpansive and consumes no budget: a measured component is
    /// recorded once in the ledger of the region where it was measured, not copied
    /// into the children that restrict it.
    fn restrict(
        &self,
        projector: &Projector,
        execution: &mut MergeExecution<'_, '_>,
    ) -> Result<Self> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for value in &self.terms {
            if let Some(value) = execution.project(value, projector)? {
                terms.push(value);
            }
        }
        Ok(Self { terms })
    }
}

/// Largest retained rank over a region's items.
fn max_rank<V>(items: &BTreeMap<InputKey, Item<V>>) -> usize
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    items.values().map(Item::max_rank).max().unwrap_or(0)
}

/// Total stored parameters over a region's items.
fn region_parameters<V>(items: &BTreeMap<InputKey, Item<V>>) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    items.values().try_fold(0usize, |total, item| {
        checked_add(total, parameter_count(&item.terms)?)
    })
}

/// Whether a split is worth the regions it keeps.
///
/// One split keeps one region per output child and a projected child still keeps
/// every output site axis, so the children may store no more parameters in total
/// than the merged candidate they replace: a rank drop by one is not a gain.
fn split_pays(unsplit_parameters: usize, child_parameters: usize) -> bool {
    child_parameters <= unsplit_parameters
}

/// Split one level's share of the remaining allowance over the charges it can make.
///
/// `levels_left` levels still have to spend from `remaining`, and this level can
/// make at most `charges` share-sized charges, so no amount allocated here can
/// starve a later level (the old `remaining / (2 * live_items)` gave level `t` at
/// most `remaining / 2^t`). Each charge is one dropped norm or one accepted
/// truncation residual, both measured against `share`, so `charges * share` never
/// exceeds `remaining / levels_left`.
fn level_share(remaining: f64, levels_left: usize, charges: usize) -> Result<f64> {
    if charges == 0 || levels_left == 0 {
        return Ok(0.0);
    }
    let per_level = finite(remaining / levels_left as f64)?;
    finite(per_level / charges as f64)
}

/// Upper bound on the share-sized charges this level's merges can make.
///
/// A region with a rank goal first merges its own items at its output key (the
/// candidate it keeps if it stops), then probes each refining axis on its own and
/// keeps the joint children of the axes that pass. With one refining axis the probe
/// children are the kept children, so the bound is that child count plus the merge
/// at the region's own key. With several, the joint children are an extra worst case
/// that only shrinks this level's share of the allowance. A region with no refining
/// axis only merges at its own key. Only children the caller actually keeps can
/// charge this level, so a pruned child reserves no share of the allowance.
fn level_charge_bound<V>(
    level: &BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>>,
    geometry: &ScheduleGeometry,
    level_index: usize,
    wanted: Option<&[InputKey]>,
    max_children: usize,
) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut charges = 0usize;
    for (region, items) in level {
        let own = merge_charge_bound(geometry, level_index, items)?;
        let axes = geometry.refining_axes(region, level_index);
        if axes.is_empty() {
            charges = checked_add(charges, own)?;
            continue;
        }
        let mut per_own = 0usize;
        for &axis in &axes {
            per_own = checked_add(
                per_own,
                geometry
                    .child_keys(region, &[axis], wanted, (max_children, "max_work_items"))?
                    .len(),
            )?;
        }
        if axes.len() >= 2 {
            // The joint children are materialized only when more than one axis
            // passes, so only that case reserves their worst case here.
            per_own = checked_add(
                per_own,
                geometry
                    .child_keys(region, &axes, wanted, (max_children, "max_work_items"))?
                    .len(),
            )?;
        }
        let probes = own
            .checked_mul(per_own)
            .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
        charges = checked_add(charges, checked_add(probes, own)?)?;
    }
    Ok(charges)
}

/// Upper bound on the charges of one `restrict_and_merge` call for `items`.
///
/// Items that ascend to the same parent key are merged in key order. A merge of
/// two superpositions charges one share for `drop_negligible` and one for
/// `compress_item` per paired term index, and one for every single-sided term,
/// which is exactly the summed term count of its operands. A merged result never
/// holds more terms than that sum.
fn merge_charge_bound<V>(
    geometry: &ScheduleGeometry,
    level_index: usize,
    items: &BTreeMap<InputKey, Item<V>>,
) -> Result<usize>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut groups: BTreeMap<InputKey, Vec<usize>> = BTreeMap::new();
    for (input_key, item) in items {
        groups
            .entry(geometry.merged_input(input_key, level_index))
            .or_default()
            .push(item.terms.len());
    }
    let mut charges = 0usize;
    for term_counts in groups.values() {
        charges = checked_add(charges, merge_group_charge_bound(term_counts)?)?;
    }
    Ok(charges)
}

/// Charges of merging one sibling group whose items hold these term counts.
///
/// The first item is inserted unchanged; every later item is merged into the
/// accumulated superposition, charging the summed term count of the operands and
/// growing the accumulator by at most that sum.
fn merge_group_charge_bound(term_counts: &[usize]) -> Result<usize> {
    let mut accumulated: Option<usize> = None;
    let mut charges = 0usize;
    for &terms in term_counts {
        match accumulated {
            None => accumulated = Some(terms),
            Some(left) => {
                let sum = checked_add(left, terms)?;
                charges = checked_add(charges, sum)?;
                accumulated = Some(sum);
            }
        }
    }
    Ok(charges)
}

/// Restrict a region's items to a child region and merge each input sibling pair.
fn restrict_and_merge<V>(
    context: &ProbeContext<'_, V>,
    items: &BTreeMap<InputKey, Item<V>>,
    projector: &Projector,
    counters: &mut MergeCounters,
    incurred: &mut f64,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<BTreeMap<InputKey, Item<V>>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut children: BTreeMap<InputKey, Item<V>> = BTreeMap::new();
    for (input_key, item) in items {
        let restricted = item.restrict(projector, execution)?;
        // Only the deepest items ascend (`ScheduleGeometry::merged_input`). Genuine
        // siblings are summed pairwise as they arrive; a leaf whose sibling is absent keeps
        // its own region, which is already the union of its subtree, so ascending
        // is exact and free.
        match children.entry(
            context
                .geometry
                .merged_input(input_key, context.level_index),
        ) {
            Entry::Vacant(slot) => {
                slot.insert(restricted);
            }
            Entry::Occupied(mut slot) => {
                // Both siblings carry the same spectator constraints, so strict
                // subdomain addition applies.
                let combined = merge_items(
                    slot.get(),
                    &restricted,
                    context,
                    counters,
                    incurred,
                    execution,
                )?;
                counters.additions = checked_add(counters.additions, 1)?;
                slot.insert(combined);
            }
        }
    }
    let projections = items
        .len()
        .checked_mul(2)
        .ok_or(PartitionedTreeTNError::LogicalParameterCountOverflow)?;
    counters.projections = checked_add(counters.projections, projections)?;
    Ok(children)
}

/// One kept output region of a level: its prefix, its merged items, and the
/// accuracy component its merges measured.
type ChildRegion<V> = (OutputKey, BTreeMap<InputKey, Item<V>>, f64);

/// Merge a region's input siblings at its own output key.
///
/// The restriction to the region itself is a no-op, so this is the merge half of a
/// level for a region that no longer refines any axis, and the kept result of a
/// level in which every refining axis stopped. Returns the merged items and the
/// measured component they carry.
fn merge_own_region<V>(
    context: &ProbeContext<'_, V>,
    region: &OutputKey,
    items: &BTreeMap<InputKey, Item<V>>,
    counters: &mut MergeCounters,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<(BTreeMap<InputKey, Item<V>>, f64)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let projector = context.geometry.output_projector(region)?;
    let mut incurred = 0.0_f64;
    let merged = restrict_and_merge(
        context,
        items,
        &projector,
        counters,
        &mut incurred,
        execution,
    )?;
    Ok((merged, incurred))
}

/// Combine two sibling contributions to one region.
///
/// Exact mode keeps the direct sum as one term. Tolerance mode accepts storage-
/// reducing compression within its share and consolidates every pair. With a goal, each
/// paired sum is compressed toward the goal first; the single combined term is
/// kept when it already fits the goal or strictly lowers the bond dimension
/// against the naive sum, otherwise the operands stay separate terms so the
/// retained ranks stay small.
fn merge_items<V>(
    left: &Item<V>,
    right: &Item<V>,
    context: &ProbeContext<'_, V>,
    counters: &mut MergeCounters,
    incurred: &mut f64,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<Item<V>>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let mut terms = Vec::with_capacity(left.terms.len() + right.terms.len());
    for index in 0..left.terms.len().max(right.terms.len()) {
        match (left.terms.get(index), right.terms.get(index)) {
            (Some(left), Some(right)) => {
                let sum = execution.add(left, right)?;
                counters.max_transient_bond_dim =
                    counters.max_transient_bond_dim.max(sum.max_bond_dim());
                // A contribution whose measured norm fits its share of the
                // allowance is dropped, charging that norm to this region.
                if drop_negligible(&sum, context.share, counters, incurred, execution)? {
                    continue;
                }
                match context.options.merge_policy {
                    MergePolicy::Tolerance => {
                        let (candidate, residual) = compress_item(
                            &sum,
                            context.center,
                            None,
                            context.share,
                            counters,
                            execution,
                        )?;
                        *incurred = finite(*incurred + residual)?;
                        terms.push(candidate);
                    }
                    MergePolicy::Exact => terms.push(sum),
                    MergePolicy::RankGoal(goal) => {
                        let goal = goal.get();
                        let (candidate, residual) = compress_item(
                            &sum,
                            context.center,
                            Some(goal),
                            context.share,
                            counters,
                            execution,
                        )?;
                        let naive_rank = checked_add(left.max_bond_dim(), right.max_bond_dim())?;
                        let candidate_rank = candidate.max_bond_dim();
                        // `compress_item` returns an already-within-goal sum
                        // unchanged, so the goal test is what consolidates those
                        // pairs; the naive-rank test covers a compression that
                        // lowered the rank. Otherwise keep both operands.
                        if candidate_rank <= goal || candidate_rank < naive_rank {
                            if residual > 0.0 {
                                *incurred = finite(*incurred + residual)?;
                            }
                            terms.push(candidate);
                        } else {
                            terms.push(left.clone());
                            terms.push(right.clone());
                        }
                    }
                }
            }
            (Some(only), None) | (None, Some(only)) => {
                if drop_negligible(only, context.share, counters, incurred, execution)? {
                    continue;
                }
                terms.push(only.clone());
            }
            (None, None) => {}
        }
    }
    Ok(Item { terms })
}

/// Drop a contribution whose measured norm fits its share of the allowance.
///
/// Returns `true` when the contribution was dropped, in which case its measured
/// norm is charged to the region that measured it.
fn drop_negligible<V>(
    value: &SubDomainTreeTN<V>,
    share: f64,
    counters: &mut MergeCounters,
    incurred: &mut f64,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<bool>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    let norm = finite(execution.norm(value)?)?;
    if norm > share {
        return Ok(false);
    }
    *incurred = finite(*incurred + norm)?;
    counters.dropped_terms = checked_add(counters.dropped_terms, 1)?;
    counters.dropped_error = finite(counters.dropped_error + norm)?;
    Ok(true)
}

/// Fail before the retained term count exceeds the caller's budget.
fn check_term_budget<V>(
    live: &BTreeMap<OutputKey, BTreeMap<InputKey, Item<V>>>,
    max_terms: usize,
) -> Result<()>
where
    V: Clone + Hash + Eq + Send + Sync + Debug,
{
    let mut retained = 0usize;
    for items in live.values() {
        for item in items.values() {
            retained = checked_add(retained, item.terms.len())?;
        }
    }
    if retained > max_terms {
        return Err(PartitionedTreeTNError::ResourceLimit {
            operation: "merge-refine scheduling",
            limit: "max_terms",
            value: retained,
        });
    }
    Ok(())
}

/// Live schedule counters, so the level loop stays readable.
#[derive(Debug, Default)]
struct MergeCounters {
    additions: usize,
    /// Contributions dropped as negligible, and their measured norm.
    dropped_terms: usize,
    dropped_error: f64,
    projections: usize,
    compression_attempts: usize,
    compressions: usize,
    peak_work_items: usize,
    max_transient_bond_dim: usize,
    refined_regions: usize,
    stopped_regions: usize,
    pruned_regions: usize,
}

impl MergeCounters {
    /// Combine one independently executed candidate in canonical order.
    fn merge_parallel(&mut self, other: Self) -> Result<()> {
        self.additions = checked_add(self.additions, other.additions)?;
        self.dropped_terms = checked_add(self.dropped_terms, other.dropped_terms)?;
        self.dropped_error = finite(self.dropped_error + other.dropped_error)?;
        self.projections = checked_add(self.projections, other.projections)?;
        self.compression_attempts =
            checked_add(self.compression_attempts, other.compression_attempts)?;
        self.compressions = checked_add(self.compressions, other.compressions)?;
        self.peak_work_items = self.peak_work_items.max(other.peak_work_items);
        self.max_transient_bond_dim = self
            .max_transient_bond_dim
            .max(other.max_transient_bond_dim);
        self.refined_regions = checked_add(self.refined_regions, other.refined_regions)?;
        self.stopped_regions = checked_add(self.stopped_regions, other.stopped_regions)?;
        self.pruned_regions = checked_add(self.pruned_regions, other.pruned_regions)?;
        Ok(())
    }

    /// Count only the selected refinement, never its discarded probes.
    fn record_refinement(&mut self, axes: usize, kept_children: usize) -> Result<()> {
        // INVARIANT: ScheduleGeometry::new accepts fewer than usize::BITS
        // selected bits, and child_keys only filters that split's binary grid.
        let pruned = (1usize << axes) - kept_children;
        self.record_refinement_pruned(pruned)
    }

    /// Record a refinement with an already-counted number of pruned child branches.
    fn record_refinement_pruned(&mut self, pruned: usize) -> Result<()> {
        self.refined_regions = checked_add(self.refined_regions, 1)?;
        self.pruned_regions = checked_add(self.pruned_regions, pruned)?;
        Ok(())
    }
}

/// Compress a merged sum within `share`, optionally gated by a soft rank goal.
///
/// Returns the retained value and its measured residual against `sum`. A
/// truncation candidate is accepted only when it lowers storage (maximum bond
/// in goal mode) and its measured residual fits `share`; an unaffordable or gainless
/// candidate is rejected at zero cost, so a soft rank goal never forces an
/// accuracy violation.
fn compress_item<V>(
    sum: &SubDomainTreeTN<V>,
    center: &V,
    goal: Option<usize>,
    share: f64,
    counters: &mut MergeCounters,
    execution: &mut MergeExecution<'_, '_>,
) -> Result<(SubDomainTreeTN<V>, f64)>
where
    V: Clone + Hash + Eq + Ord + Send + Sync + Debug,
{
    if goal.is_some_and(|goal| sum.max_bond_dim() <= goal) {
        return Ok((sum.clone(), 0.0));
    }
    counters.compression_attempts = checked_add(counters.compression_attempts, 1)?;
    let (candidate, residual) = execution.truncate_toward_allowance(sum, center, share)?;
    let reduces_storage = if goal.is_some() {
        candidate.max_bond_dim() < sum.max_bond_dim()
    } else {
        logical_parameter_count(&candidate)? < logical_parameter_count(sum)?
    };
    if reduces_storage {
        counters.compressions = checked_add(counters.compressions, 1)?;
        Ok((candidate, residual))
    } else {
        Ok((sum.clone(), 0.0))
    }
}

mod parallel;
mod product;
mod spectators;
mod tolerance;
mod uniform;

pub use parallel::schedule_merge_refine_on_lanes;
use parallel::ScheduleExecution;

pub use product::{schedule_merge_refine_product, schedule_merge_refine_product_on_lanes};

pub use uniform::{
    schedule_merge_refine_uniform, schedule_merge_refine_uniform_on_lanes, AxisOrder, MergeBudget,
    UniformMergeRefineOptions,
};

#[cfg(test)]
mod tests;
